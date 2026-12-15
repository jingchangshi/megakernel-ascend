# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Ascend UDMA MoE Combine implementation and correctness check.

Expert-major buckets are sent to a symmetric ring buffer of ``MOE_BUFFER_NUM``
compact wave slots (default ``4``, saving 50%--75% peak symmetric memory at
``WAVES=8..16``) via a fused single-kernel multi-wave path that overlaps
multi-QP UDMA exchange with local scatter-sum reduction while preserving the
exact mathematical Combine contract. Performance timing is provided by
``python/triton_dist/test/ascend/moe-combine-udma.py``.

Multi-buffer & multi-QP environment variables:
  MOE_BUFFER_NUM         Ring buffer wave slots in symmetric peer_mem (default 4;
                         set 0 to allocate WAVES slots without ring reuse).
  QP_NUM                 Allocated UDMA QPs per peer (default 2).
  QP_SET_NET_LAYER       0 (default, SHMEM default) or 1 (explicit per-QP layer).
  QP_NET_LAYERS          Comma-separated 0/1 layer IDs per allocated QP when
                         QP_SET_NET_LAYER=1 (defaults to all 0s if unset).
  INTRA_NODE_QP_NUM      Active QPs for intra-node peers (default QP_NUM).
  INTER_NODE_QP_NUM      Active QPs for intra-frame inter-node peers (default QP_NUM).
  INTER_FRAME_QP_NUM     Active QPs for inter-frame peers (default QP_NUM).
  NODES_PER_FRAME        Nodes per frame (default: all nodes in one frame).
  UDMA_CORES             Sender vector lanes; remaining vector cores copy/reduce.
  INTER_NODE_QP_CHUNK0/1, INTER_FRAME_QP_CHUNK0/1
                         Per-window QP pair bucket ratios (defaults 3:1, 3:1).
"""

import math
import os
import random

import shmem as ash
import torch
import torch.distributed as dist
import torch_npu
import triton
import triton.language as tl
import triton_dist.language as dl
from triton.runtime import driver
from triton_dist.language.extra import libshmem_device
from utils import (
    ACLSHMEM_MAX_LOCAL_SIZE,
    SHMEM_PAGE_SIZE,
    configure_udma_qps,
    init_aclshmem,
)


_DEFAULT_N_LIST = (
    list(range(2040, 2049))
    + list(range(4088, 4097))
    + list(range(8184, 8193))
    + list(range(16376, 16385))
    + list(range(32760, 32769))
)
N_LIST = [
    int(x)
    for x in os.environ.get(
        "MOE_N_LIST", ",".join(str(x) for x in _DEFAULT_N_LIST)
    ).split(",")
    if x
]
TOPK_LIST = [int(x) for x in os.environ.get("MOE_TOPK_LIST", "8").split(",") if x]
ROUTE_MODES = [x for x in os.environ.get("MOE_ROUTE_MODES", "random").split(",") if x]
HIDDEN_SIZE_LIST = [
    int(x)
    for x in os.environ.get("MOE_D", "4096,12288").split(",")
    if x
]
SEED = int(os.environ.get("MOE_ROUTE_SEED", "2026"))
# 64-byte cache-line spacing between adjacent int64 signal slots (8 * 8B = 64B).
SIGNAL_STRIDE = tl.constexpr(8)
# Scatter-sum reduction tile dimensions (D_TILES_PER_PROGRAM=2 -> 1024 cols/task).
REDUCE_BLOCK_N = tl.constexpr(16)
REDUCE_BLOCK_D = tl.constexpr(512)
# Hardware UDMA single-PUT byte limit (256 MiB) and BF16 element byte size.
UDMA_MAX_PUT_BYTES = tl.constexpr(256 * 1024 * 1024)
BF16_BYTES = tl.constexpr(torch.bfloat16.itemsize)

MAX_WAVES = 16
BUFFER_NUM = int(os.environ.get("MOE_BUFFER_NUM", "4"))

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"


def resolve_wave_slots(
    n: int, topk: int, waves: int, buffer_num: int = BUFFER_NUM
) -> tuple[int, int]:
    """Return ``(slots, slot_rows)`` for wave-compacted ``peer_mem`` allocation."""
    if buffer_num < 0:
        raise ValueError(f"MOE_BUFFER_NUM must be >= 0, got {buffer_num}")
    if waves < 2:
        return 1, max(1, n * topk)
    slots = waves if (buffer_num == 0 or buffer_num >= waves) else buffer_num
    block_n = REDUCE_BLOCK_N.value
    wave_step = ((n // waves) // block_n) * block_n
    last_wave_n = n - (waves - 1) * wave_step
    slot_rows = max(1, max(wave_step, last_wave_n) * topk)
    return slots, slot_rows


def symmetric_memory_size(
    cases=None,
    world_size: int = 1,
    local_ranks: int = 1,
    wave_fn=None,
    buffer_num: int = BUFFER_NUM,
) -> int:
    """Return the aligned ACLSHMEM heap capacity needed for ``cases``."""
    if not cases:
        rows = max(1, max(N_LIST) * max(TOPK_LIST))
        required = rows * max(HIDDEN_SIZE_LIST) * BF16_BYTES.value
        return -(-required // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
    max_bytes = SHMEM_PAGE_SIZE
    for _, n, topk, experts, hidden_size in cases:
        raw_waves = (
            1
            if (world_size < 2 or n < 256)
            else (
                wave_fn(n, hidden_size, experts, world_size, local_ranks)
                if wave_fn is not None
                else 4
            )
        )
        max_w = min(MAX_WAVES, n // REDUCE_BLOCK_N.value)
        waves = 1 if (raw_waves <= 1 or max_w < 2) else min(int(raw_waves), max_w)
        slots, slot_rows = resolve_wave_slots(n, topk, waves, buffer_num)
        max_bytes = max(max_bytes, slots * slot_rows * hidden_size * BF16_BYTES.value)
    return -(-max_bytes // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE


def _ash_pool_size(required_bytes: int | None = None) -> int:
    """Symmetric heap: MOE_ASH_SIZE_GB override, else ``required_bytes``."""
    override = os.environ.get("MOE_ASH_SIZE_GB")
    pool_bytes = (
        int(override) * 1024 * 1024 * 1024
        if override is not None
        else (
            required_bytes
            if required_bytes is not None
            else symmetric_memory_size()
        )
    )
    if pool_bytes > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(
            f"symmetric heap of {pool_bytes / 2**30:.2f} GB exceeds the "
            "40 GB ACLSHMEM_MAX_LOCAL_SIZE cap; shrink the sweep or lower "
            "the MOE_ASH_SIZE_GB override"
        )
    return pool_bytes


@triton.jit
def _scatter_sum_tile(
    pid,
    returned_ptr,
    scatter_index_ptr,
    output_ptr,
    N: tl.constexpr,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    D_TILES_PER_PROGRAM: tl.constexpr = 2
    EVEN_D: tl.constexpr = (D % (BLOCK_D * D_TILES_PER_PROGRAM)) == 0
    block_groups_d = tl.cdiv(D, BLOCK_D * D_TILES_PER_PROGRAM)
    block_n = pid // block_groups_d
    block_group_d = pid % block_groups_d
    ns = (block_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    ds0 = (block_group_d * D_TILES_PER_PROGRAM) * BLOCK_D + tl.arange(0, BLOCK_D)
    ds1 = (block_group_d * D_TILES_PER_PROGRAM + 1) * BLOCK_D + tl.arange(0, BLOCK_D)
    nmask = ns < N
    dmask0 = ds0 < D
    dmask1 = ds1 < D
    has_ds1 = (
        True
        if EVEN_D
        else ((block_group_d * D_TILES_PER_PROGRAM + 1) * BLOCK_D < D)
    )
    acc0 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    for k in range(TOPK):
        idx = tl.load(
            scatter_index_ptr + ns * TOPK + k,
            mask=nmask,
            other=0,
        ).to(tl.int64)
        offs0 = idx[:, None] * D + ds0[None, :]
        acc0 += tl.load(
            returned_ptr + offs0,
            mask=nmask[:, None] & dmask0[None, :],
            other=0.0,
        )
        if has_ds1:
            offs1 = idx[:, None] * D + ds1[None, :]
            acc1 += tl.load(
                returned_ptr + offs1,
                mask=nmask[:, None] & dmask1[None, :],
                other=0.0,
            )
    out_offs0 = ns[:, None] * D + ds0[None, :]
    tl.store(
        output_ptr + out_offs0,
        acc0.to(output_ptr.dtype.element_ty),
        mask=nmask[:, None] & dmask0[None, :],
    )
    if has_ds1:
        out_offs1 = ns[:, None] * D + ds1[None, :]
        tl.store(
            output_ptr + out_offs1,
            acc1.to(output_ptr.dtype.element_ty),
            mask=nmask[:, None] & dmask1[None, :],
        )


@triton.jit
def _peer_source_offsets(recv_splits, peer, R: tl.constexpr, E: tl.constexpr):
    owners = tl.arange(0, R)
    experts = tl.arange(0, triton.next_power_of_2(E))
    counts = tl.load(
        recv_splits + owners[:, None] * E + experts[None, :],
        experts[None, :] < E,
        other=0,
    )
    expert_sizes = tl.sum(counts, 0)
    starts = tl.cumsum(expert_sizes, 0) - expert_sizes
    return starts + tl.sum(tl.where(owners[:, None] < peer, counts, 0), 0)


def _resolve_send_workers(
    world_size: int, local_ranks: int, aiv_num: int, qp_cfg: dict
) -> tuple[int, int]:
    """Resolve ``(send_workers, send_qp_lanes)`` (override total sender cores via UDMA_CORES)."""
    if world_size <= 1:
        return 0, 1
    if aiv_num < 2:
        raise ValueError(
            f"Need at least 2 AIV cores for multi-rank Combine, got {aiv_num}"
        )
    max_active_qp = (
        qp_cfg["intra_qp_num"]
        if world_size == local_ranks
        else max(
            qp_cfg["intra_qp_num"],
            qp_cfg["inter_node_qp_num"],
            qp_cfg["inter_frame_qp_num"],
        )
    )
    min_self = max(16, aiv_num // 4) if aiv_num >= 32 else max(1, aiv_num // 4)
    udma_cores_env = os.environ.get("UDMA_CORES")

    if udma_cores_env is not None:
        req = int(udma_cores_env)
        if 1 <= req <= world_size - 1 and req < aiv_num:
            send_workers = req
            send_qp_lanes = 1
        elif (
            req < aiv_num
            and req % (world_size - 1) == 0
            and 1 <= req // (world_size - 1) <= qp_cfg["qp_num"]
        ):
            send_workers = req
            send_qp_lanes = req // (world_size - 1)
        else:
            raise ValueError(
                f"UDMA_CORES must be in [1, {min(world_size - 1, aiv_num - 1)}] or a "
                f"multiple of (R - 1)={world_size - 1} up to QP_NUM={qp_cfg['qp_num']} "
                f"lanes (< aiv={aiv_num}), got {req}"
            )
    else:
        cand_lanes = min(max_active_qp, 2)
        send_qp_lanes = (
            cand_lanes
            if (
                cand_lanes >= 2
                and (world_size - 1) * cand_lanes <= aiv_num - min_self
            )
            else 1
        )
        max_peer_workers = max(1, (aiv_num - min_self) // send_qp_lanes)
        peer_workers = min(world_size - 1, max_peer_workers)
        send_workers = peer_workers * send_qp_lanes

    return send_workers, send_qp_lanes


def _resolve_qp_config(world_size: int, local_ranks: int) -> dict:
    """Validate and package 3-tier UDMA QP routing parameters."""
    if world_size % local_ranks != 0:
        raise ValueError(
            f"ranks per node ({local_ranks}) must divide world_size ({world_size})"
        )
    qp_num = int(os.environ.get("QP_NUM", "2"))
    if not 1 <= qp_num <= 31:
        raise ValueError(f"QP_NUM must be in [1, 31], got {qp_num}")
    intra_qp_num = int(os.environ.get("INTRA_NODE_QP_NUM", str(qp_num)))
    inter_node_qp_num = int(os.environ.get("INTER_NODE_QP_NUM", str(qp_num)))
    inter_frame_qp_num = int(os.environ.get("INTER_FRAME_QP_NUM", str(qp_num)))
    for name, val in (
        ("INTRA_NODE_QP_NUM", intra_qp_num),
        ("INTER_NODE_QP_NUM", inter_node_qp_num),
        ("INTER_FRAME_QP_NUM", inter_frame_qp_num),
    ):
        if not 1 <= val <= qp_num:
            raise ValueError(f"{name} must be in [1, QP_NUM={qp_num}], got {val}")

    num_nodes = max(1, world_size // local_ranks)
    nodes_per_frame_env = os.environ.get("NODES_PER_FRAME")
    nodes_per_frame = (
        int(nodes_per_frame_env) if nodes_per_frame_env is not None else num_nodes
    )
    return {
        "qp_num": qp_num,
        "intra_qp_num": intra_qp_num,
        "inter_node_qp_num": inter_node_qp_num,
        "inter_frame_qp_num": inter_frame_qp_num,
        "nodes_per_frame": nodes_per_frame,
        "frame_ranks": local_ranks * nodes_per_frame,
        "inter_node_chunk0": int(os.environ.get("INTER_NODE_QP_CHUNK0", "3")),
        "inter_node_chunk1": int(os.environ.get("INTER_NODE_QP_CHUNK1", "1")),
        "inter_frame_chunk0": int(os.environ.get("INTER_FRAME_QP_CHUNK0", "3")),
        "inter_frame_chunk1": int(os.environ.get("INTER_FRAME_QP_CHUNK1", "1")),
    }


@triton.jit
def _select_qp(
    peer,
    rank,
    e,
    LOCAL_RANKS: tl.constexpr,
    FRAME_RANKS: tl.constexpr,
    INTRA_QP_NUM: tl.constexpr,
    INTER_NODE_QP_NUM: tl.constexpr,
    INTER_FRAME_QP_NUM: tl.constexpr,
    INTER_NODE_CHUNK0: tl.constexpr,
    INTER_NODE_CHUNK1: tl.constexpr,
    INTER_FRAME_CHUNK0: tl.constexpr,
    INTER_FRAME_CHUNK1: tl.constexpr,
):
    """Select UDMA QP for expert bucket ``e`` across intra-node / inter-node / inter-frame."""
    # Each weighted scheduling window pairs 2 routes (even route 0 and odd route 1)
    # with CHUNK0 : CHUNK1 buckets, then advances by QPS_PER_WINDOW to the next pair.
    QPS_PER_WINDOW: tl.constexpr = 2
    inter_node_chunk: tl.constexpr = INTER_NODE_CHUNK0 + INTER_NODE_CHUNK1
    inter_frame_chunk: tl.constexpr = INTER_FRAME_CHUNK0 + INTER_FRAME_CHUNK1
    # Stagger starting QP phase per (rank, peer) pair so early/hot buckets do not all hit QP 0.
    phase = rank + peer - (peer > rank).to(tl.int32)
    idx = e + phase
    intra_qp = idx % INTRA_QP_NUM
    inter_node_qp = (
        (idx // inter_node_chunk) * QPS_PER_WINDOW
        + ((idx % inter_node_chunk) >= INTER_NODE_CHUNK0).to(tl.int32)
    ) % INTER_NODE_QP_NUM
    inter_frame_qp = (
        (idx // inter_frame_chunk) * QPS_PER_WINDOW
        + ((idx % inter_frame_chunk) >= INTER_FRAME_CHUNK0).to(tl.int32)
    ) % INTER_FRAME_QP_NUM
    same_node = (peer // LOCAL_RANKS) == (rank // LOCAL_RANKS)
    same_frame = (peer // FRAME_RANKS) == (rank // FRAME_RANKS)
    return tl.where(same_node, intra_qp, tl.where(same_frame, inter_node_qp, inter_frame_qp))


@triton.jit
def _prepare_wave_cuts(
    scatter,
    splits,
    recv_splits,
    is_first,
    cut_packet,
    cut_flags,
    rank,
    worker,
    workers,
    N: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    WAVES: tl.constexpr,
    WAVE_STEP: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    SLOTS: tl.constexpr,
    SLOT_ROWS: tl.constexpr,
    OVERLAP: tl.constexpr,
):
    """Prepare wave cuts and scalar-cacheable bucket offset tables in ``cut_packet``.

    ``cut_packet`` layout (rows of ``R * E`` int32 values):
    - rows ``0 .. WAVES-1``: ``splits`` (row 0) and per-wave bucket cut starts
      (sent over UDMA to peers).
    - rows ``WAVES .. 2*WAVES-1``: compact wave destination starts inside
      ``peer_mem`` slot ``(wave % SLOTS) * SLOT_ROWS``.
    - row ``2*WAVES``: uncompacted bucket prefix starts ``cut_base``.
    - row ``2*WAVES + 1``: ``src_starts [R, E]`` in ``send`` for all peers ``0..R-1``
      so ``_send_peer_wave`` and ``_copy_local_wave`` use pure scalar loads.
    """
    nk: tl.constexpr = N * TOPK
    step_k: tl.constexpr = WAVE_STEP * TOPK
    BLOCK_RE: tl.constexpr = triton.next_power_of_2(R * E)
    BLOCK_E: tl.constexpr = triton.next_power_of_2(E)
    ACTIVE_CUT_WORKERS: tl.constexpr = WAVES if OVERLAP else 1
    cut_search_flags = cut_flags + workers * SIGNAL_STRIDE
    cut_dst_flags = cut_search_flags + WAVES * SIGNAL_STRIDE
    num_active = tl.minimum(workers, ACTIVE_CUT_WORKERS)
    experts = tl.arange(0, BLOCK_E)
    if OVERLAP:
        for cut_tile in range(worker, tl.cdiv(nk, 1024), workers):
            cut_ix = cut_tile * 1024 + tl.arange(0, 1024)
            cut_valid = cut_ix < nk
            cut_pos = tl.load(scatter + cut_ix, mask=cut_valid, other=0)
            cut_tag = tl.minimum(cut_ix // step_k, WAVES - 1).to(tl.int32)
            tl.store(is_first + cut_pos, cut_tag, mask=cut_valid)
    src_starts_base = cut_packet + (2 * WAVES + 1) * R * E
    for p in range(worker, R, workers):
        p_starts = _peer_source_offsets(recv_splits, p, R, E)
        tl.store(src_starts_base + p * E + experts, p_starts, mask=experts < E)
    libshmem_device.quiet_lowlevel(transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE)
    dl.notify(cut_flags + worker * SIGNAL_STRIDE, rank, 1)
    if worker < ACTIVE_CUT_WORKERS:
        is_first_off = tl.full((), 0, tl.int64)
        for cut_w in range(workers):
            cut_tok = dl.wait(
                cut_flags + cut_w * SIGNAL_STRIDE, 1, "sys", "acquire", waitValue=1
            )
            is_first_off = dl.consume_token(is_first_off, cut_tok)
        is_first_acq = is_first + is_first_off
        indices = tl.arange(0, BLOCK_RE)
        cut_valid_b = indices < R * E
        cut_count = tl.load(splits + indices, cut_valid_b, other=0)
        cut_base = tl.cumsum(cut_count, 0) - cut_count
        for cut_k in range(worker, ACTIVE_CUT_WORKERS, workers):
            if cut_k == 0:
                tl.store(cut_packet + indices, cut_count, cut_valid_b)
                tl.store(
                    cut_packet + (2 * WAVES) * R * E + indices, cut_base, cut_valid_b
                )
            else:
                cut_lo = tl.full((BLOCK_RE,), 0, tl.int32)
                cut_hi = cut_count
                for _ in range(SEARCH_STEPS):
                    cut_mid = (cut_lo + cut_hi) // 2
                    cut_live = cut_lo < cut_hi
                    cut_tval = tl.load(
                        is_first_acq + cut_base + cut_mid, cut_live, other=WAVES
                    )
                    cut_lo = tl.where(
                        cut_live & (cut_tval < cut_k), cut_mid + 1, cut_lo
                    )
                    cut_hi = tl.where(
                        cut_live & (cut_tval >= cut_k), cut_mid, cut_hi
                    )
                tl.store(cut_packet + cut_k * R * E + indices, cut_lo, cut_valid_b)
        libshmem_device.quiet_lowlevel(
            transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
        )
        dl.notify(cut_search_flags + worker * SIGNAL_STRIDE, rank, 1)
        search_off = tl.full((), 0, tl.int64)
        for cw in range(num_active):
            s_tok = dl.wait(
                cut_search_flags + cw * SIGNAL_STRIDE,
                1,
                "sys",
                "acquire",
                waitValue=1,
            )
            search_off = dl.consume_token(search_off, s_tok)
        cut_pkt_acq = cut_packet + search_off
        for w in range(worker, WAVES, workers):
            w_start = tl.full((BLOCK_RE,), 0, tl.int32)
            if w > 0:
                w_start = tl.load(
                    cut_pkt_acq + w * R * E + indices, cut_valid_b, other=0
                )
            w_end = tl.load(
                cut_pkt_acq + ((w + 1) % WAVES) * R * E + indices,
                cut_valid_b,
                other=0,
            )
            w_len = w_end - w_start
            w_dst = (w % SLOTS) * SLOT_ROWS + tl.cumsum(w_len, 0) - w_len
            tl.store(
                cut_packet + (WAVES + w) * R * E + indices, w_dst, cut_valid_b
            )
        libshmem_device.quiet_lowlevel(
            transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
        )
        dl.notify(cut_dst_flags + worker * SIGNAL_STRIDE, rank, 1)
    pkt_off = tl.full((), 0, tl.int64)
    for cw in range(num_active):
        pkt_tok = dl.wait(
            cut_dst_flags + cw * SIGNAL_STRIDE, 1, "sys", "acquire", waitValue=1
        )
        pkt_off = dl.consume_token(pkt_off, pkt_tok)
    return cut_packet + pkt_off


@triton.jit
def _send_peer_wave(
    send,
    writable,
    peer_row,
    src_starts_ptr,
    rank_start,
    peer,
    rank,
    qp_lane,
    wave,
    D: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    CHUNK: tl.constexpr,
    LOCAL_RANKS: tl.constexpr,
    FRAME_RANKS: tl.constexpr,
    INTRA_QP_NUM: tl.constexpr,
    INTER_NODE_QP_NUM: tl.constexpr,
    INTER_FRAME_QP_NUM: tl.constexpr,
    INTER_NODE_CHUNK0: tl.constexpr,
    INTER_NODE_CHUNK1: tl.constexpr,
    INTER_FRAME_CHUNK0: tl.constexpr,
    INTER_FRAME_CHUNK1: tl.constexpr,
    WAVES: tl.constexpr,
    SEND_QP_LANES: tl.constexpr,
):
    """Issue NBI UDMA PUTs purely on Scalar Unit and return active QP bitmask."""
    dst = rank_start.to(tl.int64)
    used_qps = tl.full((), 0, tl.int32)
    for e in range(E):
        src_bucket = peer * E + e
        dst_bucket = rank * E + e
        start = tl.full((), 0, tl.int32)
        if wave > 0:
            start = tl.load(peer_row + wave * R * E + dst_bucket)
        end = tl.load(peer_row + ((wave + 1) % WAVES) * R * E + dst_bucket)
        qp = _select_qp(
            peer,
            rank,
            e,
            LOCAL_RANKS,
            FRAME_RANKS,
            INTRA_QP_NUM,
            INTER_NODE_QP_NUM,
            INTER_FRAME_QP_NUM,
            INTER_NODE_CHUNK0,
            INTER_NODE_CHUNK1,
            INTER_FRAME_CHUNK0,
            INTER_FRAME_CHUNK1,
        )
        lane_owns = True if SEND_QP_LANES == 1 else ((qp % SEND_QP_LANES) == qp_lane)
        if lane_owns & (end > start):
            used_qps = used_qps | (1 << qp)
            src = tl.load(src_starts_ptr + src_bucket).to(tl.int64)
            for begin in range(start, end, CHUNK):
                size = tl.minimum(end - begin, CHUNK)
                dst_off = dst + (begin - start).to(tl.int64)
                libshmem_device.putmem_nbi_lowlevel(
                    writable + dst_off * D,
                    send + (src + begin) * D,
                    size * D * BF16_BYTES,
                    peer,
                    qp_id=qp,
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
                )
        dst += (end - start).to(tl.int64)
    return used_qps


@triton.jit
def _finish_peer_wave(
    progress,
    peer,
    rank,
    qp_lane,
    wave,
    progress_stride,
    used_qps,
    QP_NUM: tl.constexpr,
    SEND_QP_LANES: tl.constexpr,
):
    """Quiet only active UDMA QPs owned by ``qp_lane`` and publish wave completion."""
    for q in range(qp_lane, QP_NUM, SEND_QP_LANES):
        if (used_qps & (1 << q)) != 0:
            libshmem_device.quiet_lowlevel(
                peer, qp_id=q, transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA
            )
    sig_slot = wave * progress_stride + rank * SEND_QP_LANES + qp_lane
    dl.notify(progress + sig_slot * SIGNAL_STRIDE, peer, 1)


@triton.jit
def _copy_local_wave(
    send,
    returned,
    split_src,
    rank,
    wave,
    lane,
    stride,
    D: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    WAVES: tl.constexpr,
):
    """Copy one wave of local buckets into ``returned`` and fence MTE writes."""
    src_starts_ptr = split_src + (2 * WAVES + 1) * R * E
    for e in range(lane, E, stride):
        bucket = rank * E + e
        start = tl.full((), 0, tl.int32)
        if wave > 0:
            start = tl.load(split_src + wave * R * E + bucket)
        end = tl.load(split_src + ((wave + 1) % WAVES) * R * E + bucket)
        src = tl.load(src_starts_ptr + bucket).to(tl.int64)
        dst_row = tl.load(split_src + (WAVES + wave) * R * E + bucket).to(tl.int64)
        elements = (end - start).to(tl.int64) * D
        for tile in range(tl.cdiv(elements, 8192)):
            ix = tile.to(tl.int64) * 8192 + tl.arange(0, 8192)
            value = tl.load(send + (src + start) * D + ix, ix < elements, other=0.0)
            tl.store(returned + dst_row * D + ix, value, ix < elements)
    libshmem_device.quiet_lowlevel(transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE)


@triton.jit(do_not_specialize=["rank"])
def kernel_combine_single(
    send,
    returned,
    scatter,
    pos_remap,
    compact_scatter,
    output,
    splits,
    recv_splits,
    gather_data,
    gather_flags,
    is_first,
    cut_packet,
    rank,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    LOCAL_RANKS: tl.constexpr,
    FRAME_RANKS: tl.constexpr,
    QP_NUM: tl.constexpr,
    INTRA_QP_NUM: tl.constexpr,
    INTER_NODE_QP_NUM: tl.constexpr,
    INTER_FRAME_QP_NUM: tl.constexpr,
    INTER_NODE_CHUNK0: tl.constexpr,
    INTER_NODE_CHUNK1: tl.constexpr,
    INTER_FRAME_CHUNK0: tl.constexpr,
    INTER_FRAME_CHUNK1: tl.constexpr,
    SEND_WORKERS: tl.constexpr,
    SEND_QP_LANES: tl.constexpr = 1,
    WAVES: tl.constexpr = 4,
    SLOTS: tl.constexpr = 4,
    SLOT_ROWS: tl.constexpr = 1,
    SEARCH_STEPS: tl.constexpr = 20,
):
    """Fused UDMA Combine with multi-wave overlap and GM ring multi-buffering.

    Core partitioning:
    - Phase 1: all workers tag ``scatter`` by wave (when ``WAVES >= 2``) and
      precompute scalar-cacheable ``src_starts``; ``WAVES`` cores then run the
      per-wave bucket cut binary searches and compact slot offsets in parallel.
    - Phase 2: ``worker 0..SEND_WORKERS-1`` split across ``(peer, qp_lane)``
      send to their assigned remote peers and quiet only active QPs; ``worker
      SEND_WORKERS..workers-1`` pre-materialize ``compact_scatter``, copy local
      buckets, reduce waves ``0..WAVES-2``, and release recycled ring slots
      when ``SLOTS < WAVES``.
    - Phase 3: wait for final-wave peer/local completion signals, then all
      workers reduce the final wave and any ``N % 16`` remainder.
    """
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    chunk: tl.constexpr = UDMA_MAX_PUT_BYTES // (D * BF16_BYTES)
    OVERLAP: tl.constexpr = WAVES >= 2
    wave_step: tl.constexpr = (
        0 if not OVERLAP else ((N // WAVES) // REDUCE_BLOCK_N) * REDUCE_BLOCK_N
    )
    tl.static_assert(WAVES >= 1 and WAVES <= 16)
    tl.static_assert(SLOTS >= 1 and SLOTS <= WAVES)
    if OVERLAP:
        tl.static_assert(
            wave_step > 0
            and wave_step * (WAVES - 1) < N
            and wave_step % REDUCE_BLOCK_N == 0
        )

    BLOCK_RE: tl.constexpr = triton.next_power_of_2(R * E)
    PEER_WORKERS: tl.constexpr = SEND_WORKERS // SEND_QP_LANES
    MAX_PEER_STEPS: tl.constexpr = triton.next_power_of_2(
        (R - 1 + PEER_WORKERS - 1) // PEER_WORKERS
    )
    row_size: tl.constexpr = R * E * WAVES
    d_groups: tl.constexpr = (D + 2 * REDUCE_BLOCK_D - 1) // (2 * REDUCE_BLOCK_D)
    indices = tl.arange(0, BLOCK_RE)
    self_workers = workers - SEND_WORKERS
    remote_progress_slots: tl.constexpr = R * SEND_QP_LANES
    progress_stride = remote_progress_slots + self_workers
    flags = gather_flags
    progress = gather_flags + R * SIGNAL_STRIDE
    cut_flags = progress + (WAVES * progress_stride) * SIGNAL_STRIDE
    remote_consumed = cut_flags + (workers + 2 * WAVES) * SIGNAL_STRIDE
    local_consumed = remote_consumed + (WAVES * R) * SIGNAL_STRIDE
    local_slot_free = local_consumed + (WAVES * self_workers) * SIGNAL_STRIDE
    remap_flags = local_slot_free + WAVES * SIGNAL_STRIDE

    split_src = _prepare_wave_cuts(
        scatter,
        splits,
        recv_splits,
        is_first,
        cut_packet,
        cut_flags,
        rank,
        worker,
        workers,
        N,
        R,
        E,
        TOPK,
        WAVES,
        wave_step,
        SEARCH_STEPS,
        SLOTS,
        SLOT_ROWS,
        OVERLAP,
    )
    src_starts_ptr = split_src + (2 * WAVES + 1) * R * E

    if worker < SEND_WORKERS:
        peer_worker = worker // SEND_QP_LANES
        qp_lane = worker % SEND_QP_LANES
        # Phase 2a-1: only qp_lane 0 owns qp_id=0 to exchange split metadata.
        if qp_lane == 0:
            for step in range(peer_worker + 1, R, PEER_WORKERS):
                peer = rank ^ step
                libshmem_device.putmem_signal_nbi_lowlevel(
                    gather_data + rank * row_size,
                    split_src,
                    row_size * 4,
                    (flags + rank * SIGNAL_STRIDE).to(tl.pointer_type(tl.uint64)),
                    tl.full((), 1, tl.uint64),
                    libshmem_device.ACLSHMEM_SIGNAL_SET,
                    peer,
                    qp_id=0,
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
                )
            for step in range(peer_worker + 1, R, PEER_WORKERS):
                peer = rank ^ step
                libshmem_device.quiet_lowlevel(
                    peer, qp_id=0, transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA
                )
        # Phase 2a-2: wait once for assigned peers' split metadata, then per wave
        # wait for slot availability (when wave >= SLOTS), post NBI PUTs, and quiet active QPs.
        meta_off = tl.full((), 0, tl.int64)
        for step in range(peer_worker + 1, R, PEER_WORKERS):
            token = dl.wait(
                flags + (rank ^ step) * SIGNAL_STRIDE, 1, "sys", "acquire", waitValue=1
            )
            meta_off = dl.consume_token(meta_off, token)
        gather_ready = gather_data + meta_off
        base_writable = returned + meta_off

        prior_b = indices < rank * E
        step_ids = tl.arange(0, MAX_PEER_STEPS)
        for wave in range(WAVES):
            last_used_qps = tl.full((), 0, tl.int32)
            used_vec = tl.full((MAX_PEER_STEPS,), 0, tl.int32)
            s_idx = 0
            for step in range(peer_worker + 1, R, PEER_WORKERS):
                peer = rank ^ step
                peer_row = gather_ready + peer * row_size
                rel_off = tl.full((), 0, tl.int64)
                if wave >= SLOTS:
                    rel_tok = dl.wait(
                        remote_consumed
                        + ((wave - SLOTS) * R + peer) * SIGNAL_STRIDE,
                        1,
                        "sys",
                        "acquire",
                        waitValue=1,
                    )
                    rel_off = dl.consume_token(rel_off, rel_tok)
                writable = base_writable + rel_off
                w_starts = tl.full((BLOCK_RE,), 0, tl.int32)
                if wave > 0:
                    w_starts = tl.load(
                        peer_row + wave * R * E + indices, prior_b, other=0
                    )
                w_ends = tl.load(
                    peer_row + ((wave + 1) % WAVES) * R * E + indices,
                    prior_b,
                    other=0,
                )
                slot_base = (wave % SLOTS).to(tl.int64) * SLOT_ROWS
                rank_start = slot_base + tl.sum(w_ends - w_starts, 0).to(tl.int64)
                used_qps = _send_peer_wave(
                    send,
                    writable,
                    peer_row,
                    src_starts_ptr,
                    rank_start,
                    peer,
                    rank,
                    qp_lane,
                    wave,
                    D,
                    R,
                    E,
                    chunk,
                    LOCAL_RANKS,
                    FRAME_RANKS,
                    INTRA_QP_NUM,
                    INTER_NODE_QP_NUM,
                    INTER_FRAME_QP_NUM,
                    INTER_NODE_CHUNK0,
                    INTER_NODE_CHUNK1,
                    INTER_FRAME_CHUNK0,
                    INTER_FRAME_CHUNK1,
                    WAVES,
                    SEND_QP_LANES,
                )
                if MAX_PEER_STEPS == 1:
                    last_used_qps = used_qps
                else:
                    used_vec = tl.where(step_ids == s_idx, used_qps, used_vec)
                    s_idx += 1
            s_idx = 0
            for step in range(peer_worker + 1, R, PEER_WORKERS):
                if MAX_PEER_STEPS == 1:
                    used_qps = last_used_qps
                else:
                    used_qps = tl.sum(tl.where(step_ids == s_idx, used_vec, 0), 0)
                    s_idx += 1
                _finish_peer_wave(
                    progress,
                    rank ^ step,
                    rank,
                    qp_lane,
                    wave,
                    progress_stride,
                    used_qps,
                    QP_NUM,
                    SEND_QP_LANES,
                )

    if worker >= SEND_WORKERS:
        lane = worker - SEND_WORKERS

        # 1) Build pos_remap by bucket, then pre-materialize flat compact_scatter [N, TOPK]
        #    while remote Wave 0 UDMA is still in flight.
        wave_dst_ptr = split_src + WAVES * R * E
        cut_base_ptr = split_src + (2 * WAVES) * R * E
        for b in range(lane, R * E, self_workers):
            b_base = tl.load(cut_base_ptr + b).to(tl.int64)
            for w in range(WAVES):
                w_s = tl.full((), 0, tl.int32)
                if w > 0:
                    w_s = tl.load(split_src + w * R * E + b)
                w_e = tl.load(split_src + ((w + 1) % WAVES) * R * E + b)
                w_n = w_e - w_s
                w_d = tl.load(wave_dst_ptr + w * R * E + b)
                for t in range(tl.cdiv(w_n, 1024)):
                    ix = t * 1024 + tl.arange(0, 1024)
                    tl.store(
                        pos_remap + b_base + w_s.to(tl.int64) + ix.to(tl.int64),
                        w_d + ix,
                        mask=ix < w_n,
                    )
        libshmem_device.quiet_lowlevel(
            transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
        )
        dl.notify(remap_flags + lane * SIGNAL_STRIDE, rank, 1)
        if lane == 0:
            rm_acc = tl.full((), 0, tl.int64)
            for r_lane in range(self_workers):
                rm_tok = dl.wait(
                    remap_flags + r_lane * SIGNAL_STRIDE,
                    1,
                    "sys",
                    "acquire",
                    waitValue=1,
                )
                rm_acc = dl.consume_token(rm_acc, rm_tok)
            dl.notify(
                remap_flags + rm_acc + self_workers * SIGNAL_STRIDE, rank, 1
            )
        cs_tok = dl.wait(
            remap_flags + self_workers * SIGNAL_STRIDE,
            1,
            "sys",
            "acquire",
            waitValue=1,
        )
        pos_remap_acq = dl.consume_token(pos_remap, cs_tok)
        nk: tl.constexpr = N * TOPK
        for cs_tile in range(lane, tl.cdiv(nk, 1024), self_workers):
            cs_ix = cs_tile * 1024 + tl.arange(0, 1024)
            cs_valid = cs_ix < nk
            raw_pos = tl.load(scatter + cs_ix, mask=cs_valid, other=0)
            mapped_pos = tl.load(pos_remap_acq + raw_pos, mask=cs_valid, other=0)
            tl.store(compact_scatter + cs_ix, mapped_pos, mask=cs_valid)

        # 2) Per wave: copy local buckets into this wave's slot, reduce waves
        #    0..WAVES-2, and release the slot when wave + SLOTS < WAVES will reuse it
        #    (Wave 0's _copy_local_wave MTE quiet also fences compact_scatter writes).
        slot_off = tl.full((), 0, tl.int64)
        for wave in range(WAVES):
            _copy_local_wave(
                send,
                returned + slot_off,
                split_src,
                rank,
                wave,
                lane,
                self_workers,
                D,
                R,
                E,
                WAVES,
            )
            local_slot = wave * progress_stride + remote_progress_slots + lane
            dl.notify(progress + local_slot * SIGNAL_STRIDE, rank, 1)
            if wave < WAVES - 1:
                acquired_offset = tl.full((), 0, tl.int64)
                for writer in range(progress_stride):
                    if (writer // SEND_QP_LANES) != rank:
                        ticket = dl.wait(
                            progress
                            + (wave * progress_stride + writer) * SIGNAL_STRIDE,
                            1,
                            "sys",
                            "acquire",
                            waitValue=1,
                        )
                        acquired_offset = dl.consume_token(acquired_offset, ticket)
                w_start_n = wave * wave_step
                w_end_n = (wave + 1) * wave_step
                for task in range(
                    (w_start_n // REDUCE_BLOCK_N) * d_groups + lane,
                    (w_end_n // REDUCE_BLOCK_N) * d_groups,
                    self_workers,
                ):
                    _scatter_sum_tile(
                        task,
                        returned + acquired_offset,
                        compact_scatter + acquired_offset,
                        output,
                        N,
                        D,
                        TOPK,
                        REDUCE_BLOCK_N,
                        REDUCE_BLOCK_D,
                    )
                if wave + SLOTS < WAVES:
                    libshmem_device.quiet_lowlevel(
                        transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                    )
                    dl.notify(
                        local_consumed + (wave * self_workers + lane) * SIGNAL_STRIDE,
                        rank,
                        1,
                    )
                    if lane == 0:
                        rel_acc = tl.full((), 0, tl.int64)
                        for c_lane in range(self_workers):
                            c_tok = dl.wait(
                                local_consumed
                                + (wave * self_workers + c_lane) * SIGNAL_STRIDE,
                                1,
                                "sys",
                                "acquire",
                                waitValue=1,
                            )
                            rel_acc = dl.consume_token(rel_acc, c_tok)
                        dl.notify(
                            local_slot_free + rel_acc + wave * SIGNAL_STRIDE, rank, 1
                        )
                    free_tok = dl.wait(
                        local_slot_free + wave * SIGNAL_STRIDE,
                        1,
                        "sys",
                        "acquire",
                        waitValue=1,
                    )
                    slot_off = dl.consume_token(slot_off, free_tok)
                    for step in range(lane + 1, R, self_workers):
                        dl.notify(
                            remote_consumed
                            + slot_off
                            + (wave * R + rank) * SIGNAL_STRIDE,
                            rank ^ step,
                            1,
                        )

    final_offset = tl.full((), 0, tl.int64)
    for writer in range(progress_stride):
        if (writer // SEND_QP_LANES) != rank:
            ticket = dl.wait(
                progress + ((WAVES - 1) * progress_stride + writer) * SIGNAL_STRIDE,
                1,
                "sys",
                "acquire",
                waitValue=1,
            )
            final_offset = dl.consume_token(final_offset, ticket)
    returned_ready = returned + final_offset
    scatter_ready = compact_scatter + final_offset

    last_wave_start_n: tl.constexpr = (WAVES - 1) * wave_step
    first_task = (last_wave_start_n // REDUCE_BLOCK_N) * d_groups
    for task in range(first_task + worker, (N // REDUCE_BLOCK_N) * d_groups, workers):
        _scatter_sum_tile(
            task,
            returned_ready,
            scatter_ready,
            output,
            N,
            D,
            TOPK,
            REDUCE_BLOCK_N,
            REDUCE_BLOCK_D,
        )
    if N % REDUCE_BLOCK_N:
        full = (N // REDUCE_BLOCK_N) * REDUCE_BLOCK_N
        for task in range(worker, (N % REDUCE_BLOCK_N) * d_groups, workers):
            _scatter_sum_tile(
                task,
                returned_ready,
                scatter_ready + full * TOPK,
                output + full * D,
                N % REDUCE_BLOCK_N,
                D,
                TOPK,
                1,
                REDUCE_BLOCK_D,
            )


def torch_golden_combine(
    start_idx,
    end_idx,
    splits_cpu,
    a2a_splits_cpu,
    permute_a2a_expert_output,
    scatter_index,
    ep_size,
    ep_group,
    num_local_experts,
    *,
    return_rows=False,
):
    """Exact Combine contract from dispatch_and_combine_docs/torch_golden.py."""
    expert_major_splits = (
        a2a_splits_cpu.reshape(-1, num_local_experts).permute(-1, -2).flatten()
    )
    chunks = torch.split(permute_a2a_expert_output, expert_major_splits.tolist())
    rank_major = []
    for source_rank in range(ep_size):
        for local_expert in range(num_local_experts):
            rank_major.append(chunks[local_expert * ep_size + source_rank])
    a2a_expert_output = torch.cat(rank_major, dim=0)
    expert_output = torch.empty(
        (int(splits_cpu.sum()), a2a_expert_output.shape[-1]),
        device=a2a_expert_output.device,
        dtype=a2a_expert_output.dtype,
    )
    dist.all_to_all_single(
        expert_output,
        a2a_expert_output,
        output_split_sizes=splits_cpu.reshape(ep_size, -1).sum(-1).tolist(),
        input_split_sizes=a2a_splits_cpu.reshape(ep_size, -1).sum(-1).tolist(),
        group=ep_group,
    )
    # Release the packed send buffer before gathering the top-k values.
    del a2a_expert_output
    if return_rows:
        return expert_output
    if start_idx == end_idx:
        return torch.zeros(
            (scatter_index.shape[0], expert_output.shape[-1]),
            device=expert_output.device,
            dtype=expert_output.dtype,
        )
    valid = (scatter_index >= start_idx) & (scatter_index < end_idx)
    safe = torch.where(valid, scatter_index, torch.zeros_like(scatter_index))
    values = expert_output[safe.flatten()].reshape(
        scatter_index.shape[0], scatter_index.shape[1], -1
    )
    del expert_output
    return (values * valid.unsqueeze(-1).to(values.dtype)).sum(1)


def make_routing(n, total_experts, topk, mode, rank, seed):
    rng = random.Random(seed + rank)
    rows = []
    for _ in range(n):
        if mode == "hot":
            choices = [0]
            remaining = [x for x in range(1, total_experts)]
            rng.shuffle(remaining)
            choices.extend(remaining[: topk - 1])
        else:
            choices = rng.sample(range(total_experts), topk)
        rows.append(choices)
    return torch.tensor(rows, dtype=torch.int64)


def make_metadata(n, topk, experts, rank, world_size, mode, seed):
    routing = make_routing(n, world_size * experts, topk, mode, rank, seed)
    splits_cpu = torch.bincount(routing.flatten(), minlength=world_size * experts).to(
        torch.int32
    )
    _, sorted_original = routing.flatten().sort(stable=True)
    inverse = torch.empty(n * topk, dtype=torch.int64)
    inverse[sorted_original] = torch.arange(n * topk, dtype=torch.int64)
    scatter_index = inverse.reshape(n, topk).npu()

    splits = splits_cpu.npu()
    gathered = [torch.empty_like(splits) for _ in range(world_size)]
    dist.all_gather(gathered, splits)
    counts = torch.stack(gathered).reshape(world_size, world_size, experts)
    recv_splits = counts[:, rank, :].contiguous().reshape(-1)
    return splits_cpu, splits, recv_splits, scatter_index


def _check_cpu_reference(
    actual: torch.Tensor,
    expected: torch.Tensor,
    chunks,
    small_threshold: float,
    error_threshold: float,
) -> tuple[bool, str]:
    """Compare full-output error metrics with golden against CPU FP64 truth."""
    statistics = [
        dict(max_relative=0.0, sum_relative=0.0, sum_squared=0.0, small_errors=0)
        for _ in range(2)
    ]
    normal_count = small_count = covered_rows = 0
    finite = True
    for start, truth in chunks:
        end = start + truth.shape[0]
        covered_rows += truth.shape[0]
        values = [result[start:end].detach().cpu().double() for result in (actual, expected)]
        if not torch.isfinite(truth).all() or any(
            not torch.isfinite(value).all() for value in values
        ):
            # Keep draining the reference iterator so every rank completes the
            # weight broadcasts, even after detecting invalid output.
            finite = False
            continue
        small = truth.abs() < small_threshold
        normal = ~small
        normal_count += int(normal.sum())
        small_count += int(small.sum())
        for value, stats in zip(values, statistics):
            difference = value - truth
            relative = difference[normal].abs() / (truth[normal].abs() + 1e-7)
            if relative.numel():
                stats["max_relative"] = max(stats["max_relative"], float(relative.max()))
                stats["sum_relative"] += float(relative.sum())
                stats["sum_squared"] += float(difference[normal].square().sum())
            stats["small_errors"] += int((difference[small].abs() > error_threshold).sum())
    if not finite or covered_rows != actual.shape[0]:
        return False, "CPU FP64 check failed: non-finite values or incomplete reference"

    def ratio(custom, reference):
        return custom / reference if reference else (1.0 if custom == 0 else float("inf"))

    def within(value, limit):
        return value <= limit or math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-12)

    metrics = [
        dict(
            mare=stats["max_relative"],
            mere=stats["sum_relative"] / max(normal_count, 1),
            rmse=math.sqrt(stats["sum_squared"] / max(normal_count, 1)),
        )
        for stats in statistics
    ]
    ratios = {name: ratio(metrics[0][name], metrics[1][name]) for name in metrics[0]}
    small_ratio = statistics[0]["small_errors"] / max(statistics[1]["small_errors"], 1)
    passed = (
        all(
            within(ratios[name], limit)
            for name, limit in (("mare", 2.0), ("mere", 1.2), ("rmse", 1.2))
        )
        and within(small_ratio, 2.0)
    )
    return passed, (
        f"CPU FP64: normal_count={normal_count}, small_count={small_count}, "
        f"small_threshold={small_threshold}, error_threshold={error_threshold}, "
        f"kernel_metrics={metrics[0]}, torch_metrics={metrics[1]}, ratios={ratios} "
        f"(limits: mare=2.0, mere=1.2, rmse=1.2), "
        f"small_errors={statistics[0]['small_errors']}/{statistics[1]['small_errors']}, "
        f"small_count_ratio={small_ratio} (limit=2.0)"
    )


def _combine_cpu_chunks(returned, scatter):
    # make_metadata creates a permutation of all N*topk returned rows.
    for start in range(0, scatter.shape[0], 64):
        indices = scatter[start:start + 64]
        values = returned.index_select(0, indices.flatten()).detach().cpu()
        yield start, values.reshape(*indices.shape, returned.shape[1]).sum(1, dtype=torch.float64)


def verify_all_ranks(expected, actual, rank, world_size, replay, scatter):
    passed = torch.ones(1, dtype=torch.int32, device=actual.device)
    detail = ""
    try:
        torch.testing.assert_close(expected, actual, rtol=1e-3, atol=1e-3)
    except AssertionError as exc:
        passed.zero_()
        detail = str(exc)
    all_passed = [torch.empty_like(passed) for _ in range(world_size)]
    dist.all_gather(all_passed, passed)
    success = all(x.item() == 1 for x in all_passed)
    if not success:
        # All ranks exchange the original BF16 expert rows independently of UDMA.
        # Finish the collective before any rank starts its local CPU replay.
        returned = replay(return_rows=True)
        direct_failed = not passed.item()
        if direct_failed:
            try:
                if actual.shape != expected.shape or actual.dtype != expected.dtype:
                    raise ValueError("kernel and Golden output shapes or dtypes differ")
                ok, detail = _check_cpu_reference(
                    actual, expected, _combine_cpu_chunks(returned, scatter),
                    small_threshold=2.0**-8, error_threshold=2.0**-16,
                )
                passed.fill_(int(ok))
            except (ValueError, RuntimeError, MemoryError) as exc:
                detail = f"CPU FP64 check failed: {exc}"
        del returned
        final = passed.clone()
        dist.all_reduce(final, op=dist.ReduceOp.MIN)
        success = bool(final.item())
    for current in range(world_size):
        if rank == current:
            label = f"{GREEN}[PASS]{RESET}" if passed.item() else f"{RED}[FAIL]{RESET}"
            print(f"  {label} rank {rank}: {detail or 'matches golden'}", flush=True)
        dist.barrier()
    return success


def init_shmem(rank, world_size, pool_bytes=None, extra_bytes=0, qp_num=None):
    if qp_num is None:
        qp_num = int(os.environ.get("QP_NUM", "2"))
    layer_mode = configure_udma_qps(qp_num)
    extra_aligned = -(-extra_bytes // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
    init_aclshmem(
        rank,
        world_size,
        _ash_pool_size(pool_bytes) + extra_aligned,
        ash.OpEngineType.UDMA,
    )
    return layer_mode


def run(case_executor=None, *, case_selector=None, verify=True, wave_selector=None):
    """Run cases, optionally delegating timing and selection to the perf script.

    Standalone calls run all cases with verification enabled.
    """
    rank = dist.get_rank()
    local_pe = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    aiv_num = driver.active.utils.get_aivector_core_num()
    qp_cfg = _resolve_qp_config(world_size, local_ranks)
    send_workers, send_qp_lanes = _resolve_send_workers(
        world_size, local_ranks, aiv_num, qp_cfg
    )
    self_workers = aiv_num - send_workers
    progress_stride = world_size * send_qp_lanes + self_workers

    default_local_experts = f"{max(1, 640 // world_size)},{max(1, 1024 // world_size)}"
    local_experts = [
        int(x)
        for x in os.environ.get("MOE_NLE_LIST", default_local_experts).split(",")
        if x
    ]
    max_e = max(local_experts)
    gather_flags_slots = (
        world_size
        + MAX_WAVES * progress_stride
        + (aiv_num + 2 * MAX_WAVES)
        + MAX_WAVES * world_size
        + MAX_WAVES * self_workers
        + MAX_WAVES
        + (self_workers + 1)
    )
    gather_flags_words = gather_flags_slots * SIGNAL_STRIDE.value
    gather_data_bytes = world_size * (world_size * max_e * MAX_WAVES) * 4
    gather_flags_bytes = gather_flags_words * torch.int64.itemsize
    extra_bytes = max(2 * SHMEM_PAGE_SIZE, gather_data_bytes + gather_flags_bytes)

    cases = [
        (mode, n, topk, experts, hidden_size)
        for mode in ROUTE_MODES
        for n in N_LIST
        for topk in TOPK_LIST
        for experts in local_experts
        for hidden_size in HIDDEN_SIZE_LIST
        if topk <= world_size * experts
    ]
    if case_selector is not None:
        cases = case_selector(cases)

    pool_bytes = symmetric_memory_size(
        cases, world_size, local_ranks, wave_selector, BUFFER_NUM
    )
    layer_mode = init_shmem(
        rank,
        world_size,
        pool_bytes=pool_bytes,
        extra_bytes=extra_bytes,
        qp_num=qp_cfg["qp_num"],
    )

    if rank == 0:
        print(
            f"{BOLD}[START]{RESET} common-input UDMA Combine: "
            f"{len(cases)} cases, R={world_size}, aiv={aiv_num}, "
            f"send_workers={send_workers} (qp_lanes={send_qp_lanes}), "
            f"buffer_num={BUFFER_NUM}, ash_pool={pool_bytes / 2**20:.1f}MiB, "
            f"local_ranks={local_ranks}, nodes_per_frame={qp_cfg['nodes_per_frame']}, "
            f"qp_num={qp_cfg['qp_num']} "
            f"(intra:{qp_cfg['intra_qp_num']}/node:{qp_cfg['inter_node_qp_num']}/frame:{qp_cfg['inter_frame_qp_num']}, "
            f"node_ratio={qp_cfg['inter_node_chunk0']}:{qp_cfg['inter_node_chunk1']}, "
            f"frame_ratio={qp_cfg['inter_frame_chunk0']}:{qp_cfg['inter_frame_chunk1']}), "
            f"net_layer={layer_mode}, "
            f"hidden_sizes={HIDDEN_SIZE_LIST}, "
            f"mode={'perf' if case_executor else 'correctness'}",
            flush=True,
        )

    try:
        gather_data = ash.aclshmem_create_tensor(
            [world_size, world_size * max_e * MAX_WAVES],
            dtype=torch.int32,
            device_id=local_pe,
        )
        gather_flags = ash.aclshmem_create_tensor(
            [gather_flags_words],
            dtype=torch.int64,
            device_id=local_pe,
        )
        cut_packet = torch.empty(
            (2 * MAX_WAVES + 2) * world_size * max_e,
            dtype=torch.int32,
            device="npu",
        )
        max_n_topk = max((n * topk for _, n, topk, _, _ in cases), default=1)
        cut_is_first = torch.empty(max_n_topk, dtype=torch.int32, device="npu")
        pos_remap = torch.empty(max_n_topk, dtype=torch.int32, device="npu")
        compact_scatter = torch.empty(max_n_topk, dtype=torch.int32, device="npu")
        for case_id, (mode, n, topk, experts, hidden_size) in enumerate(cases):
            dist.barrier()
            splits_cpu, splits, recv_splits, scatter_index = make_metadata(
                n, topk, experts, rank, world_size, mode, SEED
            )
            recv_splits_cpu = recv_splits.cpu()
            start_idx = 0
            end_idx = int(splits_cpu.sum())
            max_bucket = int(recv_splits.max().item())
            send_rows = int(recv_splits.sum().item())

            raw_waves = (
                1
                if (world_size < 2 or n < 256)
                else (
                    wave_selector(n, hidden_size, experts, world_size, local_ranks)
                    if wave_selector is not None
                    else 4
                )
            )
            max_w = min(MAX_WAVES, n // REDUCE_BLOCK_N.value)
            waves = 1 if (raw_waves <= 1 or max_w < 2) else min(int(raw_waves), max_w)
            slots, slot_rows = resolve_wave_slots(n, topk, waves, BUFFER_NUM)
            peer_mem_rows = slots * slot_rows

            gather_flags.zero_()

            # Use one deterministic stream across adjacent N values so the
            # boundary sweep changes shape, not shape and data together.
            torch.manual_seed(SEED + rank)
            send = torch.randn((send_rows, hidden_size), dtype=torch.bfloat16).npu()
            output = torch.empty((n, hidden_size), dtype=torch.bfloat16).npu()
            dist.barrier()
            peer_mem = ash.aclshmem_create_tensor(
                [peer_mem_rows * hidden_size],
                dtype=torch.bfloat16,
                device_id=local_pe,
            )
            peer_mem.fill_(float("nan"))
            output.fill_(float("nan"))
            torch.npu.synchronize()
            dist.barrier()

            if rank == 0:
                print(
                    f"\nCase {case_id + 1}/{len(cases)}: mode={mode}, "
                    f"N={n}, K={topk}, E={experts}, D={hidden_size}, "
                    f"waves={waves}, slots={slots}, max_bucket={max_bucket}",
                    flush=True,
                )

            def run_golden(*, return_rows=False):
                return torch_golden_combine(
                    start_idx,
                    end_idx,
                    splits_cpu,
                    recv_splits_cpu,
                    send,
                    scatter_index,
                    world_size,
                    None,
                    experts,
                    return_rows=return_rows,
                )

            search_steps = max(1, (n * topk).bit_length())

            def run_candidate():
                kernel_combine_single[(aiv_num,)](
                    send,
                    peer_mem,
                    scatter_index,
                    pos_remap,
                    compact_scatter,
                    output,
                    splits,
                    recv_splits,
                    gather_data,
                    gather_flags,
                    cut_is_first,
                    cut_packet,
                    rank,
                    N=n,
                    D=hidden_size,
                    R=world_size,
                    E=experts,
                    TOPK=topk,
                    LOCAL_RANKS=local_ranks,
                    FRAME_RANKS=qp_cfg["frame_ranks"],
                    QP_NUM=qp_cfg["qp_num"],
                    INTRA_QP_NUM=qp_cfg["intra_qp_num"],
                    INTER_NODE_QP_NUM=qp_cfg["inter_node_qp_num"],
                    INTER_FRAME_QP_NUM=qp_cfg["inter_frame_qp_num"],
                    INTER_NODE_CHUNK0=qp_cfg["inter_node_chunk0"],
                    INTER_NODE_CHUNK1=qp_cfg["inter_node_chunk1"],
                    INTER_FRAME_CHUNK0=qp_cfg["inter_frame_chunk0"],
                    INTER_FRAME_CHUNK1=qp_cfg["inter_frame_chunk1"],
                    SEND_WORKERS=send_workers,
                    SEND_QP_LANES=send_qp_lanes,
                    WAVES=waves,
                    SLOTS=slots,
                    SLOT_ROWS=slot_rows,
                    SEARCH_STEPS=search_steps,
                    disable_auto_inject_block_sync=True,
                    multibuffer=False,
                )

            run_candidate.prepare = gather_flags.zero_

            case_info = {
                "route": mode,
                "n": n,
                "d": hidden_size,
                "topk": topk,
                "local_experts": experts,
                "ranks": world_size,
            }
            if case_executor is None:
                dist.barrier()
                torch.npu.synchronize()
                golden = run_golden()
                torch.npu.synchronize()
                dist.barrier()
                torch.npu.synchronize()
                run_candidate()
                torch.npu.synchronize()
            else:
                golden = case_executor(run_golden, run_candidate, case_info)
            assert golden is not None

            dist.barrier()
            if verify and not verify_all_ranks(golden, output, rank, world_size, run_golden, scatter_index):
                raise AssertionError(
                    f"Combine failed: mode={mode}, N={n}, D={hidden_size}, "
                    f"K={topk}, E={experts}"
                )
            torch.npu.synchronize()
            dist.barrier()
            ash.aclshmem_free_tensor(peer_mem)
            dist.barrier()
            del run_candidate, send, output, golden
    finally:
        ash.aclshmem_free_tensor(gather_flags)
        ash.aclshmem_free_tensor(gather_data)
        ash.aclshmem_finialize()

    if rank == 0:
        print(
            f"{GREEN}[SUCCESS]{RESET} all {len(cases)} Combine cases "
            f"{'verified' if verify else 'completed'}.",
            flush=True,
        )


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    pe = int(os.environ["RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", rank=pe)
    print(f"[INFO] rank {local_rank}/{dist.get_world_size()} initialized", flush=True)
    dist.barrier()
    run()
