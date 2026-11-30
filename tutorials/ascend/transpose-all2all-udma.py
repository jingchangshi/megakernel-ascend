# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Transpose All2All with blockwise GET and four reusable source slots.

Input [S, P*H, 128] is packed into symmetric [slot, peer, block_rows, H, 128]
staging; output [P*S, H, 128] is ordinary device memory. Packing and GET
run concurrently on separate vector lanes. Within a node, whole blocks rotate
across all QPs. Across nodes, each four-block group uses one QP pair in 3:1
order and consecutive groups rotate through the pairs.
H=1 uses 4096-row communication blocks by default; other H use 512 rows.
Packing uses 512-row tiles and staging has at most four reusable slots.

Select 1, 2 (default), 4 or 8 QPs per peer with --qp-num.
Call set_udma_qp_num() before SHMEM initialization. Pass the same qp_count
to the kernel launcher. One QP uses QP0. On a single eight-rank node, blocks
rotate across the configured QPs. Each (peer, QP) owns a GET lane: 7, 14,
28 or 56 lanes for 1, 2, 4 or 8 QPs. The remaining cores pack.
All ranks must finish an invocation before its ready/consumed signals are
reset, then synchronize those resets across ranks before launching again. The launcher is asynchronous
and does not insert host barriers or reset signals. Staging and signals must
be symmetric allocations in identical order on every rank.
For 64 vector cores and two QPs, the intra-node/inter-node/pack splits are
14/0/50 on one eight-rank node, 16/16/32 on 16 ranks and 8/24/32 on 32 ranks in one frame.
LOCAL_WORLD_SIZE and NODES_PER_FRAME describe contiguous node/frame boundaries.
"""
import os
import argparse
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
from utils import ACLSHMEM_MAX_LOCAL_SIZE, SHMEM_PAGE_SIZE, init_aclshmem

HEAD_DIM = 128
DEFAULT_BLOCK_ROWS = 512
COMM_BLOCK_D = HEAD_DIM
BUFFER_NUM = 4
SIGNAL_STRIDE = 8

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
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values or min(values) < 1:
        raise ValueError(f"{name} must contain positive integers")
    return values


def bench_shapes():
    return _parse_int_list("A2A_BENCH_S", S_RANGES), _parse_int_list("A2A_BENCH_H", H_LIST)


def comm_block_rows(heads_per_rank):
    return 4096 if heads_per_rank == 1 else DEFAULT_BLOCK_ROWS


def staging_slots(sequence_length, heads_per_rank):
    return min(BUFFER_NUM, triton.cdiv(sequence_length, comm_block_rows(heads_per_rank)))


def workspace_sizes(sequence_length, heads_per_rank, ranks):
    """Element counts for BF16 staging and int64 ready/consumed signals."""
    if min(sequence_length, heads_per_rank, ranks) <= 0:
        raise ValueError("S, H and ranks must be positive")
    slots = staging_slots(sequence_length, heads_per_rank)
    return (
        slots * ranks * comm_block_rows(heads_per_rank) * heads_per_rank * COMM_BLOCK_D,
        2 * slots * ranks * SIGNAL_STRIDE,
    )


def ash_pool_bytes(world_size, s_values, h_values):
    sizes = (workspace_sizes(s, h, world_size) for s in s_values for h in h_values)
    required = max(staging * 2 + signals * 8 for staging, signals in sizes)
    size = triton.cdiv(required, SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
    if size > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(f"Required symmetric heap exceeds the SHMEM limit: {size} bytes")
    return size


def parse_qp_num():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--qp-num", "--qp_num", type=int, choices=(1, 2, 4, 8), default=2)
    return parser.parse_known_args()[0].qp_num


def set_udma_qp_num(qp_count=2):
    if qp_count not in (1, 2, 4, 8):
        raise ValueError("qp_count must be 1, 2, 4 or 8")
    if ash.aclshmemx_set_qp_num(ash.OpEngineType.UDMA, qp_count) != 0:
        raise RuntimeError(f"Failed to allocate {qp_count} UDMA QP(s) per peer")


def torch_transpose_pack(tensor, dsp_size, packed):
    s, heads, d = tensor.shape
    packed.copy_(tensor.view(s, dsp_size, heads // dsp_size, d).permute(1, 0, 2, 3))
    return packed.view(dsp_size * s, heads // dsp_size, d)


def torch_transpose_a2a(tensor, dsp_size, group=None, *, packed, recv):
    """Transpose and HCCL All2All into caller-owned buffers (no allocation)."""
    send = torch_transpose_pack(tensor, dsp_size, packed)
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
):
    READY_ELEMENTS: tl.constexpr = SLOTS * P * SIG_STRIDE
    blocks = tl.cdiv(S, COMM_BLOCK_S)
    output_peer_elements = tl.cast(S, tl.int64) * H * D
    for block in range(blocks):
        if QP_COUNT == 1:
            qp_id = 0
        elif TIER_ID == 0:
            qp_id = block % QP_COUNT
        else:
            pair = (block // 4) % (QP_COUNT // 2)
            qp_id = 2 * pair + (block % 4 == 3).to(tl.int32)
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
    QP_COUNT: tl.constexpr = 2,
):
    READY_ELEMENTS: tl.constexpr = SLOTS * P * SIG_STRIDE
    tl.static_assert(QP_COUNT == 1 or QP_COUNT == 2 or QP_COUNT == 4 or QP_COUNT == 8)
    intra_peers, node_peers, frame_peers = _udma_tier_peers(rank, P, RANKS_PER_NODE, NODES_PER_FRAME)
    # Only the split between same-frame and cross-frame lanes depends on rank.
    if P == 8 and RANKS_PER_NODE == 8:
        INTRA_LANES: tl.constexpr = 7 * QP_COUNT
    else:
        INTRA_LANES: tl.constexpr = (16 if P <= 16 else 8) if RANKS_PER_NODE > 1 else 0
    REMOTE_PEERS: tl.constexpr = P - RANKS_PER_NODE
    REMOTE_LANES: tl.constexpr = min(24, max(2, QP_COUNT) * REMOTE_PEERS)
    UDMA_CORES: tl.constexpr = INTRA_LANES + REMOTE_LANES
    MTE_CORES: tl.constexpr = VEC_CORES - UDMA_CORES
    tl.static_assert(MTE_CORES > 0, "Insufficient vector cores for transpose packing")
    node_lanes = REMOTE_LANES * node_peers // max(1, REMOTE_PEERS)
    node_lanes = tl.where((node_peers > 0) & (frame_peers > 0),
                          tl.maximum(1, tl.minimum(REMOTE_LANES - 1, node_lanes)), node_lanes)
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
            QP_COUNT=QP_COUNT,
        )
    elif global_vec_id < INTRA_LANES + node_lanes:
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
            tier_lanes=node_lanes,
            tier_peers=node_peers,
            COMM_BLOCK_S=COMM_BLOCK_S,
            QP_COUNT=QP_COUNT,
        )
    elif global_vec_id < UDMA_CORES:
        _transpose_get_tier(
            output,
            staging,
            ready,
            rank,
            S,
            tier_lane=global_vec_id - INTRA_LANES - node_lanes,
            P=P,
            H=H,
            D=D,
            SLOTS=SLOTS,
            SIG_STRIDE=SIG_STRIDE,
            RANKS_PER_NODE=RANKS_PER_NODE,
            NODES_PER_FRAME=NODES_PER_FRAME,
            TIER_ID=2,
            tier_lanes=REMOTE_LANES - node_lanes,
            tier_peers=frame_peers,
            COMM_BLOCK_S=COMM_BLOCK_S,
            QP_COUNT=QP_COUNT,
        )


def _topology(rank_size):
    ranks_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", rank_size))
    if ranks_per_node < 1 or rank_size % ranks_per_node:
        raise ValueError("LOCAL_WORLD_SIZE must be positive and divide the world size")
    nodes_per_frame = int(os.environ.get("NODES_PER_FRAME", rank_size // ranks_per_node))
    if nodes_per_frame < 1:
        raise ValueError("NODES_PER_FRAME must be positive")

    return ranks_per_node, nodes_per_frame


def hccl_transpose_a2a_kernel_launcher(x, output, staging, rank, ranks, ready, *, qp_count=2):
    """One communication block per GET; caller supplies workspaces and resets."""
    cores = driver.active.utils.get_aivector_core_num()
    ranks_per_node, nodes_per_frame = _topology(ranks)
    s, heads, d = x.shape
    h = heads // ranks
    block_rows = comm_block_rows(h)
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
        COMM_BLOCK_S=block_rows,
        PACK_BLOCK_S=DEFAULT_BLOCK_ROWS,
        H=h,
        D=d,
        VEC_CORES=cores,
        SLOTS=staging_slots(s, h),
        SIG_STRIDE=SIGNAL_STRIDE,
        RANKS_PER_NODE=ranks_per_node,
        NODES_PER_FRAME=nodes_per_frame,
        QP_COUNT=qp_count,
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


def run_test_distributed(qp_num=2):
    pe = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()

    bench_s, bench_h = bench_shapes()
    pool_bytes = ash_pool_bytes(world_size, bench_s, bench_h)

    vec_num = driver.active.utils.get_aivector_core_num()
    set_udma_qp_num(qp_num)
    ranks_per_node, nodes_per_frame = _topology(world_size)
    total_cases = len(bench_s) * len(bench_h)
    if pe == 0:
        print(
            f"CONFIG engine=transpose-a2a ranks={world_size} "
            f"pool={pool_bytes >> 20}MB vector_cores={vec_num} "
            f"ranks_per_node={ranks_per_node} nodes_per_frame={nodes_per_frame} "
            f"qp_num={qp_num} "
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
                        A_local, C_local, staging, pe, world_size, ready, qp_count=qp_num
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
    run_test_distributed(parse_qp_num())
    if local_pe == 0:
        print("\n[SUCCESS] four-slot GET transpose All2All sweep verified.")
