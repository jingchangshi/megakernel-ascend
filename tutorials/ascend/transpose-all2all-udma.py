# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Transpose All2All with blockwise GET and four reusable source staging slots.

Input [S, P*H, 128] is packed into symmetric [slot, peer, block_rows, H, 128]
staging; output [P*S, H, 128] is ordinary device memory. Packing and GET
run concurrently on separate vector lanes. Within a node, whole blocks rotate
across active QPs (1:1 by default). Across nodes and frames, scheduling windows
weight QP pairs by INTER_NODE_QP_CHUNK0/1 and INTER_FRAME_QP_CHUNK0/1 (default
3:1) and rotate across pairs. Packing uses 512-row tiles and staging has at most
four reusable slots.

Multi-QP / multilink environment variables (call set_udma_qp_num() before SHMEM
initialization):
  QP_NUM                 Allocated UDMA QPs per peer (default 2).
  QP_SET_NET_LAYER       0 (default, SHMEM default) or 1 (explicit per-QP layer).
  QP_NET_LAYERS          Comma-separated 0/1 layer IDs per allocated QP when
                         QP_SET_NET_LAYER=1 (defaults to all 0s if unset).
  INTRA_NODE_QP_NUM      Active QPs for intra-node peers (default QP_NUM).
  INTER_NODE_QP_NUM      Active QPs for intra-frame inter-node peers (default QP_NUM).
  INTER_FRAME_QP_NUM     Active QPs for inter-frame peers (default QP_NUM).
  NODES_PER_FRAME        Nodes per frame (default: all nodes in one frame).
  INTRA_NODE_UDMA_CORES / INTER_NODE_UDMA_CORES / INTER_FRAME_UDMA_CORES
                         GET lanes per tier; remaining vector cores pack.
  INTRA_NODE_QP_CHUNK0/1, INTER_NODE_QP_CHUNK0/1, INTER_FRAME_QP_CHUNK0/1
                         Per-window QP pair block ratios (defaults 1:1, 3:1, 3:1).

All ranks must finish an invocation before its ready/consumed signals are
reset, then synchronize those resets across ranks before launching again. The
launcher is asynchronous and does not insert host barriers or reset signals.
Staging and signals must be symmetric allocations in identical order on every rank.
"""
import os
import torch
import torch_npu  # noqa: F401
import shmem as ash
import torch.distributed as dist
import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton.runtime import driver
from triton.language.extra.cann.extension import sub_vec_id
from utils import (
    ACLSHMEM_MAX_LOCAL_SIZE,
    SHMEM_PAGE_SIZE,
    configure_udma_qps,
    init_aclshmem,
)

HEAD_DIM = 128
DEFAULT_BLOCK_ROWS = 512
COMM_BLOCK_D = HEAD_DIM
BUFFER_NUM = 4
SIGNAL_STRIDE = 8
INTRA_NODE_QP_NUM = os.environ.get("INTRA_NODE_QP_NUM")

S_RANGES = (
    list(range(2040, 2049))  # 2040 to 2048 (9 values)
    + list(range(4088, 4097))  # 4088 to 4096 (9 values)
    + list(range(8184, 8193))  # 8184 to 8192 (9 values)
    + list(range(32760, 32769))  # 32760 to 32768 (9 values)
)
H_LIST = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16]


def _parse_int_list(name, default_values):
    raw = os.environ.get(name)
    if raw is None:
        return list(default_values)
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def bench_shapes():
    return _parse_int_list("A2A_BENCH_S", S_RANGES), _parse_int_list("A2A_BENCH_H", H_LIST)


def staging_slots(sequence_length, comm_block_s=DEFAULT_BLOCK_ROWS):
    return min(BUFFER_NUM, triton.cdiv(sequence_length, comm_block_s))


def workspace_sizes(sequence_length, heads_per_rank, ranks, *, comm_block_s=DEFAULT_BLOCK_ROWS):
    """Element counts for BF16 staging and int64 ready/consumed signals."""
    slots = staging_slots(sequence_length, comm_block_s)
    return (
        slots * ranks * comm_block_s * heads_per_rank * COMM_BLOCK_D,
        2 * slots * ranks * SIGNAL_STRIDE,
    )


def ash_pool_bytes(world_size, s_values, h_values, *, block_rows_fn=None):
    sizes = (
        workspace_sizes(
            s,
            h,
            world_size,
            comm_block_s=block_rows_fn(h, s) if block_rows_fn is not None else DEFAULT_BLOCK_ROWS,
        )
        for s in s_values
        for h in h_values
    )
    size = max(
        triton.cdiv(staging * 2, SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
        + triton.cdiv(signals * 8, SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
        for staging, signals in sizes
    )
    if size > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(f"Required symmetric heap exceeds the SHMEM limit: {size} bytes")
    return size


def set_udma_qp_num():
    qp_num = int(os.environ.get("QP_NUM", "2"))
    if not 1 <= qp_num <= 31:
        raise ValueError(f"QP_NUM must be between 1 and 31, got {qp_num}")
    return qp_num, configure_udma_qps(qp_num)


def torch_transpose_a2a(tensor, dsp_size, group=None, *, packed, recv):
    """Transpose and HCCL All2All into caller-owned buffers (no allocation)."""
    s, heads, d = tensor.shape
    packed.copy_(tensor.view(s, dsp_size, heads // dsp_size, d).permute(1, 0, 2, 3))
    send = packed.view(dsp_size * s, heads // dsp_size, d)
    dist.all_to_all_single(recv, send, group=group)
    return recv


@triton.jit
def _udma_tier_peers(rank, P: tl.constexpr, RANKS_PER_NODE: tl.constexpr, NODES_PER_FRAME: tl.constexpr):
    first_node = rank // RANKS_PER_NODE // NODES_PER_FRAME * NODES_PER_FRAME
    frame_nodes = tl.minimum(NODES_PER_FRAME, P // RANKS_PER_NODE - first_node)
    intra = RANKS_PER_NODE - 1
    node = (frame_nodes - 1) * RANKS_PER_NODE
    frame = P - frame_nodes * RANKS_PER_NODE
    return intra, node, frame


@triton.jit
def _transpose_source_rank(peer_idx, rank, P: tl.constexpr, RANKS_PER_NODE: tl.constexpr,
                           NODES_PER_FRAME: tl.constexpr, TIER_ID: tl.constexpr):
    my_node = rank // RANKS_PER_NODE
    frame_first_node = my_node // NODES_PER_FRAME * NODES_PER_FRAME
    nodes_in_frame = tl.minimum(NODES_PER_FRAME, P // RANKS_PER_NODE - frame_first_node)
    if TIER_ID == 0:
        src_rank = (
            my_node * RANKS_PER_NODE
            + peer_idx
            + (peer_idx >= rank % RANKS_PER_NODE)
        )
    elif TIER_ID == 1:
        node_off = peer_idx // RANKS_PER_NODE
        node_off = node_off + (node_off >= my_node - frame_first_node)
        src_rank = (
            frame_first_node + node_off
        ) * RANKS_PER_NODE + peer_idx % RANKS_PER_NODE
    else:
        frame_lo = frame_first_node * RANKS_PER_NODE
        frame_span = nodes_in_frame * RANKS_PER_NODE
        src_rank = peer_idx + (peer_idx >= frame_lo) * frame_span
    return src_rank


@triton.jit
def _transpose_get_tier(
    output,
    staging,
    ready,
    rank,
    S,
    tier_lane,
    P: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SLOTS: tl.constexpr,
    SIG_STRIDE: tl.constexpr,
    RANKS_PER_NODE: tl.constexpr,
    NODES_PER_FRAME: tl.constexpr,
    TIER_ID: tl.constexpr,
    tier_lanes,
    tier_peers,
    COMM_BLOCK_S: tl.constexpr,
    QP_COUNT: tl.constexpr = 2,
    QP_CHUNK0: tl.constexpr = 1,
    QP_CHUNK1: tl.constexpr = 1,
):
    READY_ELEMENTS: tl.constexpr = SLOTS * P * SIG_STRIDE
    QPS_PER_WINDOW: tl.constexpr = 2
    QP_CHUNK: tl.constexpr = QP_CHUNK0 + QP_CHUNK1
    blocks = tl.cdiv(S, COMM_BLOCK_S)
    output_peer_elements = tl.cast(S, tl.int64) * H * D
    for block in range(blocks):
        qp_id = (
            (block // QP_CHUNK) * QPS_PER_WINDOW
            + ((block % QP_CHUNK) >= QP_CHUNK0).to(tl.int32)
        ) % QP_COUNT
        buffer_id = block % SLOTS
        generation = tl.cast(block // SLOTS, tl.int64)
        start = tl.cast(block, tl.int64) * COMM_BLOCK_S * H * D
        count = tl.minimum(COMM_BLOCK_S, S - block * COMM_BLOCK_S) * H * D
        # Submit this block to every matching peer owned by the lane.
        for owner in range(tier_lane, QP_COUNT * tier_peers, tl.maximum(1, tier_lanes)):
            if owner % QP_COUNT == qp_id:
                src_rank = _transpose_source_rank(
                    owner // QP_COUNT, rank, P, RANKS_PER_NODE, NODES_PER_FRAME, TIER_ID
                )
                flag_index = (buffer_id * P + src_rank) * SIG_STRIDE
                token = dl.wait(
                    ready + flag_index, 1, "gpu", "acquire", waitValue=generation + 1
                )
                source = dl.consume_token(staging, token)
                libshmem_device.getmem_nbi_lowlevel(
                    output + tl.cast(src_rank, tl.int64) * output_peer_elements + start,
                    source
                    + tl.cast(buffer_id * P + rank, tl.int64) * COMM_BLOCK_S * H * D,
                    count * 2,
                    src_rank,
                    qp_id=qp_id,
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
                )
        # Complete each GET before releasing its staging slot.
        for owner in range(tier_lane, QP_COUNT * tier_peers, tl.maximum(1, tier_lanes)):
            if owner % QP_COUNT == qp_id:
                src_rank = _transpose_source_rank(
                    owner // QP_COUNT, rank, P, RANKS_PER_NODE, NODES_PER_FRAME, TIER_ID
                )
                libshmem_device.quiet_lowlevel(
                    src_rank, qp_id=qp_id,
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
                )
                consumed_index = (buffer_id * P + rank) * SIG_STRIDE
                dl.notify(ready + READY_ELEMENTS + consumed_index,
                          tl.cast(src_rank, tl.int32), generation + 1)


@triton.jit
def kernel_transpose_get_double_buffer(
    x,
    output,
    staging,
    ready,
    rank,
    S,
    STRIDE_S: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_D: tl.constexpr,
    P: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    VEC_CORES: tl.constexpr,
    SLOTS: tl.constexpr,
    SIG_STRIDE: tl.constexpr,
    COMM_BLOCK_S: tl.constexpr,
    PACK_BLOCK_S: tl.constexpr,
    RANKS_PER_NODE: tl.constexpr = 8,
    NODES_PER_FRAME: tl.constexpr = 1,
    INTRA_LANES: tl.constexpr = 7,
    NODE_LANES: tl.constexpr = 0,
    FRAME_LANES: tl.constexpr = 0,
    INTRA_QP_NUM: tl.constexpr = 1,
    INTER_NODE_QP_NUM: tl.constexpr = 2,
    INTER_FRAME_QP_NUM: tl.constexpr = 2,
    INTRA_QP_CHUNK0: tl.constexpr = 1,
    INTRA_QP_CHUNK1: tl.constexpr = 1,
    INTER_NODE_QP_CHUNK0: tl.constexpr = 3,
    INTER_NODE_QP_CHUNK1: tl.constexpr = 1,
    INTER_FRAME_QP_CHUNK0: tl.constexpr = 3,
    INTER_FRAME_QP_CHUNK1: tl.constexpr = 1,
):
    READY_ELEMENTS: tl.constexpr = SLOTS * P * SIG_STRIDE
    intra_peers, node_peers, frame_peers = _udma_tier_peers(rank, P, RANKS_PER_NODE, NODES_PER_FRAME)
    UDMA_CORES: tl.constexpr = INTRA_LANES + NODE_LANES + FRAME_LANES
    MTE_CORES: tl.constexpr = VEC_CORES - UDMA_CORES
    tl.static_assert(MTE_CORES > 0, "Insufficient vector cores for transpose packing")
    global_vec_id = tl.program_id(axis=0) + sub_vec_id()
    s64 = tl.cast(S, tl.int64)
    blocks = tl.cdiv(S, COMM_BLOCK_S)
    output_peer_elements = s64 * H * D

    if global_vec_id >= UDMA_CORES and global_vec_id < UDMA_CORES + MTE_CORES:
        packer_id = global_vec_id - UDMA_CORES
        # One task packs all heads of one (block, destination).
        for task in range(packer_id, blocks * P, MTE_CORES):
            block = task // P
            dst_rank = task % P
            buffer_id = block % SLOTS
            generation = tl.cast(block // SLOTS, tl.int64)
            cols = tl.arange(0, D)
            if dst_rank == rank:
                destination = output + tl.cast(rank, tl.int64) * output_peer_elements
            else:
                consumed_index = (buffer_id * P + dst_rank) * SIG_STRIDE
                token = dl.wait(
                    ready + READY_ELEMENTS + consumed_index,
                    1,
                    "gpu",
                    "acquire",
                    waitValue=generation,
                )
                safe_staging = dl.consume_token(staging, token)
                destination = (
                    safe_staging
                    + tl.cast(buffer_id * P + dst_rank, tl.int64) * COMM_BLOCK_S * H * D
                )
                # Keep the same global rows in load/mask/store, and correct
                # only the scalar base to address the reusable source slot.
                destination = (
                    destination - tl.cast(block, tl.int64) * COMM_BLOCK_S * H * D
                )
            # Keep each UB tile bounded while filling a larger GM slot.
            # Publish ready only after every tile is stored and MTE is quiet.
            for part in range(tl.cdiv(COMM_BLOCK_S, PACK_BLOCK_S)):
                rows = (tl.cast(block, tl.int64) * COMM_BLOCK_S
                        + part * PACK_BLOCK_S + tl.arange(0, PACK_BLOCK_S))
                for head in range(H):
                    values = tl.load(
                        x
                        + rows[:, None] * STRIDE_S
                        + (dst_rank * H + head) * STRIDE_H
                        + cols[None, :] * STRIDE_D,
                        mask=rows[:, None] < s64,
                        other=0,
                    )
                    tl.store(
                        destination + rows[:, None] * (H * D) + head * D + cols[None, :],
                        values,
                        mask=rows[:, None] < s64,
                    )
            if dst_rank != rank:
                libshmem_device.quiet_lowlevel(
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                )
                packed_flag = (buffer_id * P + rank) * SIG_STRIDE
                dl.notify(
                    ready + packed_flag, tl.cast(dst_rank, tl.int32), generation + 1
                )

    elif global_vec_id < INTRA_LANES:
        _transpose_get_tier(
            output,
            staging,
            ready,
            rank,
            S,
            tier_lane=global_vec_id,
            P=P,
            H=H,
            D=D,
            SLOTS=SLOTS,
            SIG_STRIDE=SIG_STRIDE,
            RANKS_PER_NODE=RANKS_PER_NODE,
            NODES_PER_FRAME=NODES_PER_FRAME,
            TIER_ID=0,
            tier_lanes=INTRA_LANES,
            tier_peers=intra_peers,
            COMM_BLOCK_S=COMM_BLOCK_S,
            QP_COUNT=INTRA_QP_NUM,
            QP_CHUNK0=INTRA_QP_CHUNK0,
            QP_CHUNK1=INTRA_QP_CHUNK1,
        )
    elif global_vec_id < INTRA_LANES + NODE_LANES:
        _transpose_get_tier(
            output,
            staging,
            ready,
            rank,
            S,
            tier_lane=global_vec_id - INTRA_LANES,
            P=P,
            H=H,
            D=D,
            SLOTS=SLOTS,
            SIG_STRIDE=SIG_STRIDE,
            RANKS_PER_NODE=RANKS_PER_NODE,
            NODES_PER_FRAME=NODES_PER_FRAME,
            TIER_ID=1,
            tier_lanes=NODE_LANES,
            tier_peers=node_peers,
            COMM_BLOCK_S=COMM_BLOCK_S,
            QP_COUNT=INTER_NODE_QP_NUM,
            QP_CHUNK0=INTER_NODE_QP_CHUNK0,
            QP_CHUNK1=INTER_NODE_QP_CHUNK1,
        )
    elif global_vec_id < UDMA_CORES:
        _transpose_get_tier(
            output,
            staging,
            ready,
            rank,
            S,
            tier_lane=global_vec_id - INTRA_LANES - NODE_LANES,
            P=P,
            H=H,
            D=D,
            SLOTS=SLOTS,
            SIG_STRIDE=SIG_STRIDE,
            RANKS_PER_NODE=RANKS_PER_NODE,
            NODES_PER_FRAME=NODES_PER_FRAME,
            TIER_ID=2,
            tier_lanes=FRAME_LANES,
            tier_peers=frame_peers,
            COMM_BLOCK_S=COMM_BLOCK_S,
            QP_COUNT=INTER_FRAME_QP_NUM,
            QP_CHUNK0=INTER_FRAME_QP_CHUNK0,
            QP_CHUNK1=INTER_FRAME_QP_CHUNK1,
        )


def _topology(rank_size):
    ranks_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", rank_size))
    if rank_size % ranks_per_node:
        raise ValueError("LOCAL_WORLD_SIZE must divide the world size")
    nodes_per_frame_env = os.environ.get("NODES_PER_FRAME")
    nodes_per_frame = (
        int(nodes_per_frame_env)
        if nodes_per_frame_env is not None
        else rank_size // ranks_per_node
    )
    return ranks_per_node, nodes_per_frame


def _resolve_udma_config(ranks, vec_cores, *, intra_qp_num=None):
    qp_num = int(os.environ.get("QP_NUM", "2"))
    if not 1 <= qp_num <= 31:
        raise ValueError(f"QP_NUM must be between 1 and 31, got {qp_num}")
    ranks_per_node, nodes_per_frame = _topology(ranks)
    intra_qp_env = os.environ.get("INTRA_NODE_QP_NUM")
    intra_qp = (
        int(intra_qp_env)
        if intra_qp_env is not None
        else (intra_qp_num if intra_qp_num is not None else qp_num)
    )
    inter_node_qp = int(os.environ.get("INTER_NODE_QP_NUM", str(qp_num)))
    inter_frame_qp = int(os.environ.get("INTER_FRAME_QP_NUM", str(qp_num)))
    for name, val in (
        ("INTRA_NODE_QP_NUM", intra_qp),
        ("INTER_NODE_QP_NUM", inter_node_qp),
        ("INTER_FRAME_QP_NUM", inter_frame_qp),
    ):
        if not 1 <= val <= qp_num:
            raise ValueError(f"{name}={val} must satisfy 1 <= {name} <= QP_NUM={qp_num}")

    intra_peers = ranks_per_node - 1
    node_peers = max(0, min(ranks, ranks_per_node * nodes_per_frame) - ranks_per_node)
    frame_peers = max(0, ranks - ranks_per_node * nodes_per_frame)

    intra_default = min(14 if ranks <= 16 else 8, intra_peers * intra_qp) if intra_peers > 0 else 0
    node_default = min(16, node_peers * inter_node_qp) if node_peers > 0 else 0
    frame_default = min(16, frame_peers * inter_frame_qp) if frame_peers > 0 else 0
    if ranks == ranks_per_node:
        intra_default = min(vec_cores - 8, intra_peers * intra_qp) if intra_peers > 0 else 0

    intra_cores_env = os.environ.get("INTRA_NODE_UDMA_CORES")
    node_cores_env = os.environ.get("INTER_NODE_UDMA_CORES")
    frame_cores_env = os.environ.get("INTER_FRAME_UDMA_CORES")
    intra_lanes = int(intra_cores_env) if intra_cores_env is not None else intra_default
    node_lanes = int(node_cores_env) if node_cores_env is not None else node_default
    frame_lanes = int(frame_cores_env) if frame_cores_env is not None else frame_default
    for tier_name, tier_peers, tier_lanes in (
        ("INTRA_NODE", intra_peers, intra_lanes),
        ("INTER_NODE", node_peers, node_lanes),
        ("INTER_FRAME", frame_peers, frame_lanes),
    ):
        if tier_peers > 0 and tier_lanes == 0:
            raise ValueError(
                f"{tier_name}_UDMA_CORES={tier_lanes} cannot serve {tier_peers} peers"
            )
    if intra_lanes + node_lanes + frame_lanes >= vec_cores:
        raise ValueError("UDMA cores must leave at least 1 vector core for packing")
    return dict(
        RANKS_PER_NODE=ranks_per_node,
        NODES_PER_FRAME=nodes_per_frame,
        INTRA_LANES=intra_lanes,
        NODE_LANES=node_lanes,
        FRAME_LANES=frame_lanes,
        INTRA_QP_NUM=intra_qp,
        INTER_NODE_QP_NUM=inter_node_qp,
        INTER_FRAME_QP_NUM=inter_frame_qp,
        INTRA_QP_CHUNK0=int(os.environ.get("INTRA_NODE_QP_CHUNK0", "1")),
        INTRA_QP_CHUNK1=int(os.environ.get("INTRA_NODE_QP_CHUNK1", "1")),
        INTER_NODE_QP_CHUNK0=int(os.environ.get("INTER_NODE_QP_CHUNK0", "3")),
        INTER_NODE_QP_CHUNK1=int(os.environ.get("INTER_NODE_QP_CHUNK1", "1")),
        INTER_FRAME_QP_CHUNK0=int(os.environ.get("INTER_FRAME_QP_CHUNK0", "3")),
        INTER_FRAME_QP_CHUNK1=int(os.environ.get("INTER_FRAME_QP_CHUNK1", "1")),
    )


def hccl_transpose_a2a_kernel_launcher(
    x, output, staging, rank, ranks, ready, *, comm_block_s=DEFAULT_BLOCK_ROWS, intra_qp_num=None
):
    """One communication block per GET; caller supplies workspaces and resets."""
    cores = driver.active.utils.get_aivector_core_num()
    s, heads, d = x.shape
    h = heads // ranks
    udma_cfg = _resolve_udma_config(ranks, cores, intra_qp_num=intra_qp_num)
    kernel_transpose_get_double_buffer[(cores,)](
        x,
        output,
        staging,
        ready,
        rank,
        s,
        STRIDE_S=x.stride(0),
        STRIDE_H=x.stride(1),
        STRIDE_D=x.stride(2),
        P=ranks,
        COMM_BLOCK_S=comm_block_s,
        PACK_BLOCK_S=DEFAULT_BLOCK_ROWS,
        H=h,
        D=d,
        VEC_CORES=cores,
        SLOTS=staging_slots(s, comm_block_s),
        SIG_STRIDE=SIGNAL_STRIDE,
        **udma_cfg,
        multibuffer=False,
    )
    return cores


def _check_accuracy(C_golden, C_local, rank, S, H):
    """Compare the final benchmark outputs collectively on every rank."""
    passed = torch.tensor([1], dtype=torch.int32, device=C_local.device)
    try:
        torch.testing.assert_close(C_local, C_golden, rtol=5e-3, atol=5e-3)
    except AssertionError as error:
        passed.zero_()
        print(f"[FAIL] rank={rank} S={S} H={H}: {error}", flush=True)
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    if not passed.item():
        raise AssertionError(f"Transpose All2All verification failed at S={S}, H={H}")


def run_test_distributed():
    pe = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()

    bench_s, bench_h = bench_shapes()
    pool_bytes = ash_pool_bytes(world_size, bench_s, bench_h)

    vec_num = driver.active.utils.get_aivector_core_num()
    qp_num, layer_mode = set_udma_qp_num()
    cfg = _resolve_udma_config(world_size, vec_num)
    total_cases = len(bench_s) * len(bench_h)
    if pe == 0:
        print(
            f"CONFIG engine=transpose-a2a ranks={world_size} "
            f"pool={pool_bytes >> 20}MB vector_cores={vec_num} "
            f"ranks_per_node={cfg['RANKS_PER_NODE']} nodes_per_frame={cfg['NODES_PER_FRAME']} "
            f"qp_num={qp_num} "
            f"tier_qp_num=intra:{cfg['INTRA_QP_NUM']}"
            f"/node:{cfg['INTER_NODE_QP_NUM']}"
            f"/frame:{cfg['INTER_FRAME_QP_NUM']} "
            f"net_layer={layer_mode} "
            f"buffer_num={BUFFER_NUM} "
            f"cases={total_cases}",
            flush=True,
        )
    dist.barrier()
    init_aclshmem(pe, world_size, pool_bytes, ash.OpEngineType.UDMA)

    case_idx = 0
    try:
        for S in bench_s:
            for H in bench_h:
                dist.barrier()
                if pe == 0:
                    print(
                        f"\nTest Case {case_idx + 1}/{total_cases}: "
                        f"S={S}, H={H}, D={COMM_BLOCK_D}",
                        flush=True,
                    )

                dtype = torch.bfloat16
                n_head = H * world_size
                D = COMM_BLOCK_D

                C_local = torch.empty((world_size * S, H, D), dtype=dtype).npu()
                staging_elements, signal_elements = workspace_sizes(S, H, world_size)
                staging = ash.aclshmem_create_tensor(
                    [staging_elements], dtype=dtype, device_id=local_rank
                )
                ready = ash.aclshmem_create_tensor(
                    [signal_elements], dtype=torch.int64, device_id=local_rank
                )
                torch.npu.synchronize()
                dist.barrier()
                try:
                    packed = torch.empty((world_size, S, H, D), dtype=dtype).npu()
                    recv = torch.empty_like(C_local)

                    # Create input tensor with seeded data
                    torch.manual_seed(42 + case_idx * world_size + pe)
                    A_local = torch.randn([S, n_head, D], dtype=dtype).npu()

                    # Golden reference.
                    C_golden = torch_transpose_a2a(
                        A_local, world_size, packed=packed, recv=recv
                    )

                    C_local.fill_(float("nan"))
                    staging.fill_(float("nan"))
                    ready.zero_()
                    torch.npu.synchronize()
                    dist.barrier()
                    hccl_transpose_a2a_kernel_launcher(
                        A_local, C_local, staging, pe, world_size, ready
                    )
                    torch.npu.synchronize()
                    dist.barrier()

                    _check_accuracy(C_golden, C_local, pe, S, H)

                finally:
                    ash.aclshmem_free_tensor(staging)
                    ash.aclshmem_free_tensor(ready)
                    dist.barrier()

                case_idx += 1
    finally:
        ash.aclshmem_finalize()
        dist.destroy_process_group()


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl")
    dist.barrier()
    run_test_distributed()
    if local_pe == 0:
        print("\n[SUCCESS] four-slot GET transpose All2All sweep verified.")
