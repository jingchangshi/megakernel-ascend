# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named elementwise compute kernels for Blade megakernel (no scheduling).
# Runtime shape/geometry values are loaded from ``args``. Only inner block
# sizes remain compile-time parameters filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

@triton.jit
def add_1d_compute(ios, args, tileid, tilecnt, BLOCK_N: tl.constexpr):
    """Add one runtime TILE_N segment in BLOCK_N-wide column chunks."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        N = tl.load(arg_ptr + 0)
        TILE_N = tl.load(arg_ptr + 1)
        x1_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        x2_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        num_tiles_n = (N + TILE_N - 1) // TILE_N
        row_id = tileid // num_tiles_n
        n_tile_id = tileid % num_tiles_n
        n_start = n_tile_id * TILE_N
        for col in tl.range(0, TILE_N, BLOCK_N):
            cols = n_start + col + tl.arange(0, BLOCK_N)
            # A non-multiple TILE_N needs both the tensor tail and the outer-tile
            # bound: the final BLOCK_N vector must not spill into its neighbour.
            mask = (tileid < tilecnt) & (cols < N) & (cols < n_start + TILE_N)
            offsets = row_id * N + cols
            x = tl.load(x1_ptr + offsets, mask=mask, other=0.0)
            y = tl.load(x2_ptr + offsets, mask=mask, other=0.0)
            tl.store(out_ptr + offsets, x + y, mask=mask)

@triton.jit
def add_compute(ios, args, tileid, tilecnt, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Blade add tile compute, mirroring ``add_task_compute`` on the
    mega_triton_kernel side: 1D contiguous tiles of BLOCK_SIZE elements."""
    with al.scope(core_mode="vector"):
        x1_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        x2_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        out_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)

        row_start = tileid * TILE_ROWS
        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (rows < M) & (rows < row_start + TILE_ROWS)
            for col in tl.range(0, N, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < N)
                offsets = rows[:, None] * N + cols[None, :]
                x = tl.load(x1_ptr + offsets, mask=mask, other=0.0)
                y = tl.load(x2_ptr + offsets, mask=mask, other=0.0)
                tl.store(out_ptr + offsets, x + y, mask=mask)

@triton.jit
def abs_compute(ios, args, tileid, tilecnt,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                DTYPE: tl.constexpr, VECTOR_N: tl.constexpr = 0):
    """Compute abs over one runtime row window."""
    with al.scope(core_mode="vector"):
        input_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))
        output_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))

        if VECTOR_N:
            lanes = tl.arange(0, VECTOR_N)
            values = tl.load(input_ptr + lanes)
            tl.store(output_ptr + lanes, tl.abs(values))
        else:
            arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
            M = tl.load(arg_ptr + 0)
            N = tl.load(arg_ptr + 1)
            TILE_ROWS = tl.load(arg_ptr + 2)
            row_start = tileid * TILE_ROWS
            for row in tl.range(0, TILE_ROWS, BLOCK_M):
                rows = row_start + row + tl.arange(0, BLOCK_M)
                row_mask = (rows < M) & (rows < row_start + TILE_ROWS)
                for col in tl.range(0, N, BLOCK_N):
                    cols = col + tl.arange(0, BLOCK_N)
                    mask = row_mask[:, None] & (cols[None, :] < N)
                    offsets = rows[:, None] * N + cols[None, :]
                    values = tl.load(input_ptr + offsets, mask=mask)
                    absolute = tl.abs(values)
                    tl.store(output_ptr + offsets, absolute, mask=mask)


@triton.jit
def concat_d_compute(ios, args, tileid, tilecnt,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Concatenate two BF16 matrices along columns over one row window."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N1 = tl.load(arg_ptr + 1)
        N2 = tl.load(arg_ptr + 2)
        TILE_ROWS = tl.load(arg_ptr + 3)
        x1_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        x2_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))
        output_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.bfloat16))

        output_width = N1 + N2
        row_start = tileid * TILE_ROWS
        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (rows < M) & (rows < row_start + TILE_ROWS)
            for col in tl.range(0, N1, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < N1)
                values = tl.load(x1_ptr + rows[:, None] * N1 + cols[None, :], mask=mask)
                tl.store(output_ptr + rows[:, None] * output_width + cols[None, :], values, mask=mask)
            for col in tl.range(0, N2, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < N2)
                values = tl.load(x2_ptr + rows[:, None] * N2 + cols[None, :], mask=mask)
                tl.store(output_ptr + rows[:, None] * output_width + N1 + cols[None, :], values, mask=mask)


@triton.jit
def zeros_like_compute(ios, args, tileid, tilecnt, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       DTYPE: tl.constexpr = tl.int32):
    """Zero one runtime row window in compiled BLOCK_M x BLOCK_N chunks.

    The IO array follows the Ascend C ZerosLike ABI: ios[0] is the input and
    ios[1] is the output. The input is never loaded -- it carries shape and
    dtype only. N counts logical elements of DTYPE, including a partial tail."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)
        out_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(DTYPE))

        row_start = tileid * TILE_ROWS
        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (rows < M) & (rows < row_start + TILE_ROWS)
            for col in tl.range(0, N, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < N)
                offsets = rows[:, None].to(tl.int64) * N + cols[None, :]
                tl.store(out_ptr + offsets, tl.zeros([BLOCK_M, BLOCK_N], DTYPE), mask=mask)


@triton.jit
def silu_mul_up_compute(ios, args, tileid, tilecnt, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Compute ``silu(gate) * up`` over one runtime row window."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)
        input_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))
        output_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(tl.pointer_type(tl.bfloat16))

        row_start = tileid * TILE_ROWS
        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (rows < M) & (rows < row_start + TILE_ROWS)
            for col in tl.range(0, N, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < N)
                input_row = rows[:, None] * (2 * N)
                gate = tl.load(input_ptr + input_row + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                up = tl.load(input_ptr + input_row + N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                value = gate * tl.sigmoid(gate) * up
                output_offs = rows[:, None] * N + cols[None, :]
                tl.store(output_ptr + output_offs, value.to(tl.bfloat16), mask=mask)

