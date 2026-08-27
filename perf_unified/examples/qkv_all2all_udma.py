# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Self-contained QKV All2All UDMA s32k-chunk example.

The Golden, workspace calculation, Triton kernel, and launcher are copied
directly from ``07-ascend-qkv-all2all-udma-event-s32k-chunk.py``. The original
timing, correctness, CSV, aclshmem lifecycle, and standalone main harness are
omitted because perf_unified owns those responsibilities.
"""

import math
import os

import torch
import torch_npu  # noqa: F401  # Register the torch.npu backend.
import torch.distributed as dist
import triton
import triton.language as tl
from triton.backends.ascend.driver import NPUUtils
from triton.language.extra.cann.extension import sub_vec_id, sub_vec_num
from triton_dist.language.extra import libshmem_device

from operator_api import LaunchPlan, OperatorCase, ShmemConfig, ShmemEngine


# =============================================================================
# BEGIN PERF_UNIFIED EXAMPLE CODE
# Everything in this block connects the copied operator to the shared runner.
# =============================================================================

OPERATOR_NAME = "qkv_all2all_udma_event_s32k_chunk"
DTYPE = torch.bfloat16

SHMEM = ShmemConfig(
    engine=ShmemEngine.UDMA,
    local_mem_size=8 * 1024 * 1024 * 1024,
)

_ADAPTER_SEQUENCE_LENGTHS = tuple(
    list(range(2040, 2049))
    + list(range(4088, 4097))
    + list(range(8184, 8193))
    + list(range(32760, 32769))
    + list(range(131064, 131073))
)


def make_cases(runtime):
    if runtime.world_size not in (2, 4):
        raise ValueError(
            f"qkv_all2all_udma supports 2 or 4 cards, got {runtime.world_size}"
        )
    cases = []
    for sequence_length in _ADAPTER_SEQUENCE_LENGTHS:
        for heads_per_rank in range(1, 8):
            global_heads = heads_per_rank * runtime.world_size
            input_shape = (sequence_length, global_heads, COMM_BLOCK_D)
            cases.append(
                OperatorCase(
                    input_shapes=(input_shape, input_shape, input_shape),
                    labels={
                        "S": sequence_length,
                        "H": heads_per_rank,
                        "D": COMM_BLOCK_D,
                    },
                )
            )
    return tuple(cases)


def golden(q, k, v):
    return qkv_fuse_a2a_golden(q, k, v, dist.get_world_size())


def build_plan(context):
    q, k, v = context.inputs.args
    sequence_length = int(context.label("S"))
    heads_per_rank = int(context.label("H"))
    global_heads = heads_per_rank * context.world_size
    head_dim = int(context.label("D"))
    block_s = COMM_BLOCK_S
    peer_elements = workspace_size(
        sequence_length,
        global_heads,
        context.world_size,
        head_dim=head_dim,
        comm_block_s=block_s,
    )
    peer_mem = context.shmem_tensor(
        (peer_elements,),
        dtype=q.dtype,
    )
    qkv_out = context.empty(
        (
            sequence_length * context.world_size,
            3 * heads_per_rank,
            head_dim,
        ),
        dtype=q.dtype,
    )
    q_out, k_out, v_out = qkv_out.split([heads_per_rank] * 3, dim=1)
    launcher = _prepare_qkv_fuse_a2a(
        q,
        k,
        v,
        q_out,
        k_out,
        v_out,
        peer_mem,
        context.rank,
        context.world_size,
        comm_block_s=block_s,
    )
    return LaunchPlan(
        launch=launcher,
        outputs=(q_out, k_out, v_out),
        metadata={
            "block_s": block_s,
            "head_group": launcher.heads_per_group,
            "launch_ai_cores": launcher.launch_ai_cores,
        },
    )


# =============================================================================
# END PERF_UNIFIED EXAMPLE CODE
# Original Golden, workspace, kernel, and launcher implementation follows.
# =============================================================================


MAX_GET_BYTES = 128 * 1024 * 1024
COMM_BLOCK_S = 112
COMM_BLOCK_D = 128
COMM_HEAD_GROUP_OVERRIDE = int(os.environ.get("QKV_UDMA_HEAD_GROUP", "0"))
if COMM_HEAD_GROUP_OVERRIDE not in (0, 1, 2):
    raise ValueError("QKV_UDMA_HEAD_GROUP must be 0 (auto), 1, or 2")


def qkv_fuse_a2a_golden(q, k, v, rank_size, group=None):
    """Return the standard Torch QKV All2All reference result."""
    q_transposed = torch.cat(torch.chunk(q, rank_size, dim=1), dim=0)
    k_transposed = torch.cat(torch.chunk(k, rank_size, dim=1), dim=0)
    v_transposed = torch.cat(torch.chunk(v, rank_size, dim=1), dim=0)
    heads_per_rank = q_transposed.shape[1]
    qkv = torch.cat([q_transposed, k_transposed, v_transposed], dim=1).contiguous()
    recv = torch.empty_like(qkv)
    dist.all_to_all_single(recv, qkv, group=group)
    return recv.split([heads_per_rank] * 3, dim=1)


def workspace_size(
    sequence_length,
    n_head,
    rank_size,
    head_dim=COMM_BLOCK_D,
    comm_block_s=COMM_BLOCK_S,
):
    """Return the number of elements required in the symmetric workspace."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if rank_size <= 0:
        raise ValueError("rank_size must be positive")
    if n_head <= 0 or n_head % rank_size != 0:
        raise ValueError("n_head must be positive and divisible by rank_size")
    if head_dim != COMM_BLOCK_D:
        raise ValueError(f"head_dim must be {COMM_BLOCK_D}")
    if comm_block_s <= 0:
        raise ValueError("comm_block_s must be positive")

    heads_per_rank = n_head // rank_size
    rank_payload_elements = 3 * heads_per_rank * sequence_length * head_dim
    return 2 * rank_size * rank_payload_elements


def _select_launch_ai_cores(
    sequence_length,
    heads_per_rank,
    rank_size,
    ai_cores,
    remote_pack_tasks,
    heads_per_group,
    comm_block_s,
):
    """Select the measured winner for each coarse S/head region."""
    launch_ai_cores = min(
        ai_cores,
        max(rank_size, math.ceil(remote_pack_tasks / 2)),
    )
    if comm_block_s != 112 or heads_per_group != 1:
        tuned_cores = None
    elif sequence_length < 3000:
        tuned_cores = {4: 24, 5: 32, 6: 32}.get(heads_per_rank)
    elif sequence_length < 6000:
        tuned_cores = {1: 32, 3: 32, 4: 24, 6: 32}.get(heads_per_rank)
    else:
        tuned_cores = {1: 32, 2: 32, 5: 32}.get(heads_per_rank)
    if tuned_cores is not None:
        launch_ai_cores = min(ai_cores, max(rank_size, tuned_cores))

    # Retain an explicit profiling override without changing normal dispatch.
    core_override = int(os.environ.get("QKV_UDMA_CORES", "0"))
    if core_override > 0:
        launch_ai_cores = min(ai_cores, max(rank_size, core_override))
    return launch_ai_cores


def _select_heads_per_group(sequence_length, heads_per_rank):
    """Select measured contiguous-head packing width for this shape."""
    if COMM_HEAD_GROUP_OVERRIDE > 0:
        return COMM_HEAD_GROUP_OVERRIDE
    if sequence_length < 3000:
        return 2 if heads_per_rank in (3, 6) else 1
    if sequence_length < 6000:
        return 2 if heads_per_rank in (2, 3, 4) else 1
    return 2 if heads_per_rank == 5 else 1


def _select_blocks_per_get(
    heads_per_rank,
    element_bytes,
    comm_block_s=COMM_BLOCK_S,
    comm_block_d=COMM_BLOCK_D,
):
    """Return how many S-blocks fit in one UDMA get under MAX_GET_BYTES."""
    bytes_per_block = (
        comm_block_s * 3 * heads_per_rank * comm_block_d * element_bytes
    )
    return max(1, MAX_GET_BYTES // bytes_per_block)


@triton.jit
def kernel_qkv_fuse_a2a_udma_get(
    q_ptr,
    k_ptr,
    v_ptr,
    qkv_out_ptr,
    peer_mem_ptr,
    rank,
    rank_size,
    buffer_id,
    sequence_length,
    stride_a_s,
    stride_a_h,
    stride_a_d,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEADS_PER_RANK: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    rank_payload_elements,
    ELEMENT_BYTES: tl.constexpr,
    BLOCKS_PER_GET: tl.constexpr,
):
    """Pack remote data and get once per PE directly into QKV output."""
    rank_payload_elements = rank_payload_elements.to(tl.int64)
    vec_num_per_aicore = 2
    actual_sub_vec_num = sub_vec_num()
    physical_ncores = (
        tl.num_programs(axis=0) * actual_sub_vec_num // vec_num_per_aicore
    )
    physical_pid = (
        tl.program_id(axis=0) * actual_sub_vec_num // vec_num_per_aicore
    )
    global_vec_id = physical_pid * actual_sub_vec_num + sub_vec_id()
    vector_ncores = tl.num_programs(axis=0) * actual_sub_vec_num
    num_blocks = tl.cdiv(sequence_length, BLOCK_S)
    head_groups = tl.cdiv(HEADS_PER_RANK, HEADS_PER_GROUP)
    qkv_row_stride = 3 * HEADS_PER_RANK * BLOCK_D
    qkv_group_stride = HEADS_PER_RANK * BLOCK_D
    send_buffer_base = buffer_id * rank_size * rank_payload_elements

    # Phase 1: flatten (remote rank, S block, head group).  Grouping adjacent
    # heads makes both the ordinary-GM load and symmetric-GM store contiguous
    # over a wider row while preserving the single contiguous PE payload.
    remote_pack_tasks = (
        (rank_size - 1) * num_blocks * head_groups
    )
    for task_idx in range(
        global_vec_id, remote_pack_tasks, vector_ncores
    ):
        head_group = task_idx % head_groups
        rank_block_idx = task_idx // head_groups
        block_id = rank_block_idx % num_blocks
        remote_index = rank_block_idx // num_blocks
        target_rank = remote_index
        if remote_index >= rank:
            target_rank += 1

        offs_s = block_id * BLOCK_S + tl.arange(0, BLOCK_S)
        if HEADS_PER_GROUP == 1:
            offs_d = tl.arange(0, BLOCK_D)
            local_head = head_group
            peer_head_offset = local_head * BLOCK_D
            mask = (offs_s < sequence_length)[:, None]
        else:
            offs_hd = tl.arange(0, HEADS_PER_GROUP * BLOCK_D)
            head_in_group = offs_hd // BLOCK_D
            offs_d = offs_hd % BLOCK_D
            local_head = head_group * HEADS_PER_GROUP + head_in_group
            peer_head_offset = local_head[None, :] * BLOCK_D
            mask = (offs_s < sequence_length)[:, None] & (
                local_head < HEADS_PER_RANK
            )[None, :]

        global_head = target_rank * HEADS_PER_RANK + local_head
        input_offs = (
            offs_s[:, None] * stride_a_s
            + global_head * stride_a_h
            + offs_d[None, :] * stride_a_d
        )
        peer_base = (
            send_buffer_base
            + target_rank * rank_payload_elements
            + offs_s[:, None] * qkv_row_stride
            + peer_head_offset
            + offs_d[None, :]
        )
        q_data = tl.load(q_ptr + input_offs, mask=mask, other=0.0)
        k_data = tl.load(k_ptr + input_offs, mask=mask, other=0.0)
        v_data = tl.load(v_ptr + input_offs, mask=mask, other=0.0)
        tl.store(peer_mem_ptr + peer_base, q_data, mask=mask)
        tl.store(
            peer_mem_ptr + peer_base + qkv_group_stride,
            k_data,
            mask=mask,
        )
        tl.store(
            peer_mem_ptr + peer_base + 2 * qkv_group_stride,
            v_data,
            mask=mask,
        )

    if rank_size > 1:
        # The SHMEM barrier synchronizes all local vector cores and all PEs,
        # making every MTE store above visible before any UDMA source is read.
        libshmem_device.barrier_all()

    # Phase 2a: exactly one physical core owns each source PE.  getmem writes
    # directly to ordinary GM and is blocking (including per-PE quiet), so no
    # source can consume multiple quiet slots concurrently and no unpack pass
    # is required after communication.
    if global_vec_id % vec_num_per_aicore == 0:
        for source_rank in range(
            physical_pid, rank_size, physical_ncores
        ):
            if source_rank != rank:
                # On source_rank, slot `rank` contains the payload packed for
                # this PE.  The destination slot is the final output rows for
                # source_rank, in the same QKV-interleaved layout as Golden.
                # UDMA imposes a maximum message length, so batch several
                # S-blocks per getmem while staying safely below that limit.
                # Large-S/small-H cases especially benefit from fewer, larger
                # getmem calls instead of one call per 112-row block.
                for block_start in range(0, num_blocks, BLOCKS_PER_GET):
                    block_end = tl.minimum(
                        block_start + BLOCKS_PER_GET, num_blocks
                    )
                    chunk_blocks = block_end - block_start
                    last_block_id = block_end - 1
                    last_block_s = tl.minimum(
                        BLOCK_S,
                        sequence_length - last_block_id * BLOCK_S,
                    )
                    chunk_s_elements = (
                        (chunk_blocks - 1) * BLOCK_S + last_block_s
                    )
                    source = (
                        peer_mem_ptr
                        + send_buffer_base
                        + rank * rank_payload_elements
                        + block_start * BLOCK_S * qkv_row_stride
                    )
                    destination = (
                        qkv_out_ptr
                        + source_rank * rank_payload_elements
                        + block_start * BLOCK_S * qkv_row_stride
                    )
                    libshmem_device.getmem(
                        destination,
                        source,
                        chunk_s_elements * qkv_row_stride * ELEMENT_BYTES,
                        source_rank,
                    )

    # Phase 2b: odd vector sub-cores copy the local-rank slice directly from
    # ordinary GM to ordinary GM via MTE while the even UDMA lane is busy.
    # This removes the former self pack+unpack round trip through SHMEM.
    if global_vec_id % vec_num_per_aicore == 1:
        local_copy_tasks = num_blocks * head_groups
        for local_task_idx in range(
            physical_pid, local_copy_tasks, physical_ncores
        ):
            head_group = local_task_idx % head_groups
            block_id = local_task_idx // head_groups
            offs_s = block_id * BLOCK_S + tl.arange(0, BLOCK_S)
            if HEADS_PER_GROUP == 1:
                offs_d = tl.arange(0, BLOCK_D)
                local_head = head_group
                output_head_offset = local_head * BLOCK_D
                mask = (offs_s < sequence_length)[:, None]
            else:
                offs_hd = tl.arange(0, HEADS_PER_GROUP * BLOCK_D)
                head_in_group = offs_hd // BLOCK_D
                offs_d = offs_hd % BLOCK_D
                local_head = head_group * HEADS_PER_GROUP + head_in_group
                output_head_offset = local_head[None, :] * BLOCK_D
                mask = (offs_s < sequence_length)[:, None] & (
                    local_head < HEADS_PER_RANK
                )[None, :]
            output_base = (
                rank * rank_payload_elements
                + offs_s[:, None] * qkv_row_stride
                + offs_d[None, :]
            )

            global_head = rank * HEADS_PER_RANK + local_head
            input_offs = (
                offs_s[:, None] * stride_a_s
                + global_head * stride_a_h
                + offs_d[None, :] * stride_a_d
            )
            output_offs = output_base + output_head_offset
            q_data = tl.load(q_ptr + input_offs, mask=mask, other=0.0)
            k_data = tl.load(k_ptr + input_offs, mask=mask, other=0.0)
            v_data = tl.load(v_ptr + input_offs, mask=mask, other=0.0)
            tl.store(qkv_out_ptr + output_offs, q_data, mask=mask)
            tl.store(
                qkv_out_ptr + output_offs + qkv_group_stride,
                k_data,
                mask=mask,
            )
            tl.store(
                qkv_out_ptr + output_offs + 2 * qkv_group_stride,
                v_data,
                mask=mask,
            )

    # getmem is blocking, hence local output is complete at kernel return.  No
    # trailing world barrier is needed: the next invocation packs the other
    # send buffer, and its pre-get barrier proves that every PE has finished
    # the preceding get before that old buffer can be reused two calls later.


def _validate_tensors(
    q,
    k,
    v,
    q_out,
    k_out,
    v_out,
    peer_mem,
    rank,
    rank_size,
    comm_block_s,
    comm_block_d,
):
    if rank_size <= 0:
        raise ValueError("rank_size must be positive")
    if rank < 0 or rank >= rank_size:
        raise ValueError(f"rank={rank} is outside [0, {rank_size})")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have identical shapes")
    if q.stride() != k.stride() or q.stride() != v.stride():
        raise ValueError("q, k, and v must have identical strides")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have identical dtypes")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")
    if q.ndim != 3:
        raise ValueError("q, k, and v must have shape (S, n_head, head_dim)")

    sequence_length, n_head, head_dim = q.shape
    if n_head % rank_size != 0:
        raise ValueError("n_head must be divisible by rank_size")
    if comm_block_s <= 0 or comm_block_d != COMM_BLOCK_D:
        raise ValueError(
            f"this implementation requires positive block_s and "
            f"block_d={COMM_BLOCK_D}"
        )
    required_elements = workspace_size(
        sequence_length,
        n_head,
        rank_size,
        head_dim,
        comm_block_s,
    )
    if peer_mem.numel() < required_elements:
        raise ValueError(
            f"peer_mem has {peer_mem.numel()} elements; "
            f"{required_elements} required"
        )
    if peer_mem.dtype != q.dtype or peer_mem.device != q.device:
        raise ValueError("peer_mem must match the input dtype and device")
    if not peer_mem.is_contiguous():
        raise ValueError("peer_mem must be contiguous")
    heads_per_rank = n_head // rank_size
    expected_output_shape = (
        sequence_length * rank_size,
        heads_per_rank,
        head_dim,
    )
    for name, output in (("q_out", q_out), ("k_out", k_out), ("v_out", v_out)):
        if tuple(output.shape) != expected_output_shape:
            raise ValueError(
                f"{name} has shape {tuple(output.shape)}; "
                f"expected {expected_output_shape}"
            )
        if output.dtype != q.dtype or output.device != q.device:
            raise ValueError(f"{name} must match the input dtype and device")
    if q_out.stride() != k_out.stride() or q_out.stride() != v_out.stride():
        raise ValueError("q_out, k_out, and v_out must have identical strides")
    expected_output_stride = (
        3 * heads_per_rank * head_dim,
        head_dim,
        1,
    )
    if q_out.stride() != expected_output_stride:
        raise ValueError(
            "outputs must be Q/K/V views of a contiguous "
            f"(rank_size*S, 3*H, D) tensor; got stride={q_out.stride()}, "
            f"expected {expected_output_stride}"
        )
    element_bytes = q.element_size()
    q_address = q_out.data_ptr()
    group_bytes = heads_per_rank * head_dim * element_bytes
    if (
        k_out.data_ptr() != q_address + group_bytes
        or v_out.data_ptr() != q_address + 2 * group_bytes
    ):
        raise ValueError(
            "q_out, k_out, and v_out must be adjacent views of one "
            "QKV-interleaved output tensor"
        )
    return sequence_length, heads_per_rank, head_dim, required_elements


def qkv_fuse_a2a(
    q,
    k,
    v,
    q_out,
    k_out,
    v_out,
    peer_mem,
    rank,
    rank_size,
    comm_block_s=COMM_BLOCK_S,
    comm_block_d=COMM_BLOCK_D,
):
    """Launch the fused remote-pack/UDMA-get QKV All2All kernel."""
    sequence_length, heads_per_rank, _, _ = _validate_tensors(
        q,
        k,
        v,
        q_out,
        k_out,
        v_out,
        peer_mem,
        rank,
        rank_size,
        comm_block_s,
        comm_block_d,
    )
    rank_payload_elements = (
        3 * heads_per_rank * sequence_length * comm_block_d
    )
    ai_cores = NPUUtils().get_aicore_num()
    if ai_cores <= 0:
        raise RuntimeError(f"invalid AI Core count: {ai_cores}")
    num_blocks = math.ceil(sequence_length / comm_block_s)
    heads_per_group = _select_heads_per_group(
        sequence_length, heads_per_rank
    )
    head_groups = math.ceil(heads_per_rank / heads_per_group)
    remote_pack_tasks = (rank_size - 1) * num_blocks * head_groups
    launch_ai_cores = _select_launch_ai_cores(
        sequence_length,
        heads_per_rank,
        rank_size,
        ai_cores,
        remote_pack_tasks,
        heads_per_group,
        comm_block_s,
    )
    buffer_id = getattr(peer_mem, "_qkv_udma_next_buffer", 0)
    peer_mem._qkv_udma_next_buffer = 1 - buffer_id
    kernel_qkv_fuse_a2a_udma_get[launch_ai_cores, 1, 1](
        q,
        k,
        v,
        q_out,
        peer_mem,
        rank,
        rank_size,
        buffer_id,
        sequence_length,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        BLOCK_S=comm_block_s,
        BLOCK_D=comm_block_d,
        HEADS_PER_RANK=heads_per_rank,
        HEADS_PER_GROUP=heads_per_group,
        rank_payload_elements=rank_payload_elements,
        ELEMENT_BYTES=q.element_size(),
        BLOCKS_PER_GET=_select_blocks_per_get(
            heads_per_rank,
            q.element_size(),
            comm_block_s,
            comm_block_d,
        ),
    )


def _prepare_qkv_fuse_a2a(
    q,
    k,
    v,
    q_out,
    k_out,
    v_out,
    peer_mem,
    rank,
    rank_size,
    comm_block_s=COMM_BLOCK_S,
    comm_block_d=COMM_BLOCK_D,
):
    """Validate once and return the low-overhead timed kernel launcher."""
    sequence_length, heads_per_rank, _, _ = _validate_tensors(
        q,
        k,
        v,
        q_out,
        k_out,
        v_out,
        peer_mem,
        rank,
        rank_size,
        comm_block_s,
        comm_block_d,
    )
    rank_payload_elements = (
        3 * heads_per_rank * sequence_length * comm_block_d
    )
    ai_cores = NPUUtils().get_aicore_num()
    if ai_cores <= 0:
        raise RuntimeError(f"invalid AI Core count: {ai_cores}")
    num_blocks = math.ceil(sequence_length / comm_block_s)
    heads_per_group = _select_heads_per_group(
        sequence_length, heads_per_rank
    )
    head_groups = math.ceil(heads_per_rank / heads_per_group)
    remote_pack_tasks = (rank_size - 1) * num_blocks * head_groups
    launch_ai_cores = _select_launch_ai_cores(
        sequence_length,
        heads_per_rank,
        rank_size,
        ai_cores,
        remote_pack_tasks,
        heads_per_group,
        comm_block_s,
    )
    input_strides = q.stride()
    element_bytes = q.element_size()
    next_buffer = 0

    def launch():
        nonlocal next_buffer
        buffer_id = next_buffer
        next_buffer = 1 - next_buffer
        kernel_qkv_fuse_a2a_udma_get[launch_ai_cores, 1, 1](
            q,
            k,
            v,
            q_out,
            peer_mem,
            rank,
            rank_size,
            buffer_id,
            sequence_length,
            input_strides[0],
            input_strides[1],
            input_strides[2],
            BLOCK_S=comm_block_s,
            BLOCK_D=comm_block_d,
            HEADS_PER_RANK=heads_per_rank,
            HEADS_PER_GROUP=heads_per_group,
            rank_payload_elements=rank_payload_elements,
            ELEMENT_BYTES=element_bytes,
            BLOCKS_PER_GET=_select_blocks_per_get(
                heads_per_rank,
                element_bytes,
                comm_block_s,
                comm_block_d,
            ),
        )

    launch.heads_per_group = heads_per_group
    launch.launch_ai_cores = launch_ai_cores
    launch.block_s = comm_block_s
    return launch
