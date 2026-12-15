# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named elementwise compute kernels for Blade megakernel (no scheduling).
# Runtime shape/geometry values are loaded from ``args``. Only inner block
# sizes remain compile-time parameters filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks``; keep the two in sync.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.language.extra.tla as tla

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
                ROWS: tl.constexpr, COLS: tl.constexpr, BLOCK: tl.constexpr,
                DTYPE: tl.constexpr):
    """Process the tile's contiguous row window in vector-sized chunks."""
    with al.scope(core_mode="vector"):
        input_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))
        output_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))

        if ROWS == 1:
            start = 0
            count = COLS
        else:
            arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
            tile_rows = tl.load(arg_ptr + 2)
            first_row = tileid.to(tl.int64) * tile_rows
            start = first_row * COLS
            count = tl.minimum(tile_rows, ROWS - first_row) * COLS

        lanes = tl.arange(0, BLOCK)
        for offset in range(0, count, BLOCK):
            indices = offset + lanes
            values = tl.load(input_ptr + start + indices, mask=indices < count, other=0)
            tl.store(output_ptr + start + indices, tl.abs(values), mask=indices < count)


@tla.jit
def concat_d_compute(ios, args, tileid, tilecnt,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Copy BF16 row segments directly through two independent UB buffers."""
    with tla.scope.vector():
        params = args.to(tl.pointer_type(tl.int32))
        rows = tla.load_scalar(tla.view(params, (1,)))
        n1 = tla.load_scalar(tla.view(params + 1, (1,)))
        n2 = tla.load_scalar(tla.view(params + 2, (1,)))
        tile_rows = tla.load_scalar(tla.view(params + 3, (1,)))
        table = ios.to(tl.pointer_type(tl.int64))
        x1 = tla.load_scalar(tla.view(table, (1,))).to(tl.pointer_type(tl.bfloat16))
        x2 = tla.load_scalar(tla.view(table + 1, (1,))).to(tl.pointer_type(tl.bfloat16))
        out = tla.load_scalar(tla.view(table + 2, (1,))).to(tl.pointer_type(tl.bfloat16))
        left = tla.alloc((BLOCK_M, BLOCK_N), tl.bfloat16)
        right = tla.alloc((BLOCK_M, BLOCK_N), tl.bfloat16)
        start = tileid.to(tl.int32) * tile_rows
        end = tl.minimum(start + tile_rows, rows)
        # A single live row can use the entire contiguous UB allocation per
        # input, including when it is the tail of a wider row window.
        capacity: tl.constexpr = BLOCK_M * BLOCK_N
        if (end - start == 1) & (n1 > 0) & (n2 > 0) & (n1 <= capacity) & (n2 <= capacity):
            off1 = start.to(tl.int64) * n1
            off2 = start.to(tl.int64) * n2
            row_out = out + off1 + off2
            part_left = tla.subview(tla.reshape(left, (capacity,)), (0,), (n1,))
            part_right = tla.subview(tla.reshape(right, (capacity,)), (0,), (n2,))
            tla.load_gm_to_ub(tla.view(x1 + off1, (n1,)), part_left)
            tla.load_gm_to_ub(tla.view(x2 + off2, (n2,)), part_right)
            tla.store_ub_to_gm(part_left, tla.view(row_out, (n1,)))
            tla.store_ub_to_gm(part_right, tla.view(row_out + n1, (n2,)))
            start = end

        width = n1 + n2
        paired = tl.minimum(n1, n2) // BLOCK_N
        for row in range(start, end, BLOCK_M):
            a = row.to(tl.int64) * n1
            b = row.to(tl.int64) * n2
            dst = a + b
            # Batch independent row bursts within this tile into a single
            # strided DMA per input, preserving the 2048-element burst width.
            live = tl.minimum(end - row, BLOCK_M)
            lhs = tla.subview(left, (0, 0), (live, BLOCK_N))
            rhs = tla.subview(right, (0, 0), (live, BLOCK_N))
            for block in range(paired):
                col = block * BLOCK_N
                tla.load_gm_to_ub(tla.view(x1 + a + col, (live, BLOCK_N), strides=(n1, 1)), lhs)
                tla.load_gm_to_ub(tla.view(x2 + b + col, (live, BLOCK_N), strides=(n2, 1)), rhs)
                tla.store_ub_to_gm(lhs, tla.view(out + dst + col, (live, BLOCK_N), strides=(width, 1)))
                tla.store_ub_to_gm(rhs, tla.view(out + dst + n1 + col, (live, BLOCK_N), strides=(width, 1)))
            # The two tails may have different lengths, including zero.
            for col1 in range(paired * BLOCK_N, n1, BLOCK_N):
                count1 = tl.minimum(n1 - col1, BLOCK_N)
                part1 = tla.subview(left, (0, 0), (live, count1))
                tla.load_gm_to_ub(tla.view(x1 + a + col1, (live, count1), strides=(n1, 1)), part1)
                tla.store_ub_to_gm(part1, tla.view(out + dst + col1, (live, count1), strides=(width, 1)))
            for col2 in range(paired * BLOCK_N, n2, BLOCK_N):
                count2 = tl.minimum(n2 - col2, BLOCK_N)
                part2 = tla.subview(right, (0, 0), (live, count2))
                tla.load_gm_to_ub(tla.view(x2 + b + col2, (live, count2), strides=(n2, 1)), part2)
                tla.store_ub_to_gm(part2, tla.view(out + dst + n1 + col2, (live, count2), strides=(width, 1)))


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

