# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named elementwise compute kernels for Blade megakernel (no scheduling).
# Constexpr params are filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks``; keep the two in sync.

import triton
import triton.language as tl


@triton.jit
def add_compute(ios, args, tileid, tilecnt, n_elements: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """Blade add tile compute, mirroring ``add_task_compute`` on the
    mega_triton_kernel side: 1D contiguous tiles of BLOCK_SIZE elements."""
    x1_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    x2_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

    block_start = tileid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x1_ptr + offsets, mask=mask)
    y = tl.load(x2_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def add_2d_compute(ios, args, tileid, tilecnt, M: tl.constexpr, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Blade add tile compute, 2D blocks: one tile == one BLOCK_M x BLOCK_N
    output block, the same mapping ``matmul_compute`` uses. Excess tiles
    (tileid >= tilecnt) are fully masked out."""
    x1_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    x2_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
    out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = tileid // num_pid_n
    pid_n = tileid % num_pid_n

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row_offs[:, None] < M) & (col_offs[None, :] < N)

    offs = row_offs[:, None] * N + col_offs[None, :]
    x1 = tl.load(x1_ptr + offs, mask=mask)
    x2 = tl.load(x2_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x1 + x2, mask=mask)


@triton.jit
def silu_mul_up_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr):
    """Blade silu*up tile compute. Body placeholder until tiling is wired."""
    _ = tileid + tilecnt

