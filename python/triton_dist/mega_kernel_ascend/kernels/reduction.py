# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Reduction kernels use runtime row geometry from ``args`` and compile-time
# dtype/vector widths emitted by ``models_blade/tasks/reduction.py``.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def cumsum_compute(ios, args, tileid, tilecnt,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                   DTYPE: tl.constexpr):
    """Compute inclusive cumsum for one runtime window of complete rows."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        ROWS = tl.load(arg_ptr + 0)
        N = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)
        input_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))
        output_ptr = tl.load((ios.to(tl.uint64) + 8).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))

        row_start = tileid * TILE_ROWS
        for row in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row + tl.arange(0, BLOCK_M)
            row_mask = (
                (tileid < tilecnt)
                & (rows < ROWS)
                & (rows < row_start + TILE_ROWS)
            )
            accumulator = tl.zeros([BLOCK_M], dtype=DTYPE)

            for col in tl.range(0, N, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                col_mask = cols < N
                mask = row_mask[:, None] & col_mask[None, :]
                offsets = rows[:, None] * N + cols[None, :]
                values = tl.load(input_ptr + offsets, mask=mask, other=0)
                # Use the backend scan primitive. The previous hand-written
                # two-dimensional gather scan could generate out-of-range UB
                # accesses on Ascend vector cores.
                local_prefix = tl.cumsum(values, axis=1)
                tl.store(
                    output_ptr + offsets,
                    accumulator[:, None] + local_prefix,
                    mask=mask,
                )
                accumulator += tl.sum(values, axis=1)


@triton.jit
def arg_max_v2_compute(ios, args, tileid, tilecnt,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       DTYPE: tl.constexpr):
    """Return the left-most maximum index for each runtime row window."""
    with al.scope(core_mode="vector"):
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        BATCH = tl.load(arg_ptr + 0)
        VOCAB_SIZE = tl.load(arg_ptr + 1)
        TILE_ROWS = tl.load(arg_ptr + 2)
        logits_ptr = tl.load(ios.to(tl.uint64).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(DTYPE))
        token_ids_ptr = tl.load((ios.to(tl.uint64) + 16).to(tl.pointer_type(tl.int64))).to(
            tl.pointer_type(tl.int32))

        row_start = tileid * TILE_ROWS
        for row_offset in tl.range(0, TILE_ROWS, BLOCK_M):
            rows = row_start + row_offset + tl.arange(0, BLOCK_M)
            row_mask = (
                (tileid < tilecnt)
                & (rows < BATCH)
                & (rows < row_start + TILE_ROWS)
            )
            cols = tl.arange(0, BLOCK_N)
            first_mask = row_mask[:, None] & (cols[None, :] < VOCAB_SIZE)
            first_loaded = tl.load(
                logits_ptr + rows[:, None] * VOCAB_SIZE + cols[None, :],
                mask=first_mask, other=0.0).to(tl.float32)
            first_values = tl.where(
                first_mask, first_loaded, -float("inf"))
            best_value = tl.max(first_values, axis=1)
            first_index = tl.argmax(
                first_values, axis=1, tie_break_left=True).to(tl.int32)
            # An all-negative-infinity row has no value greater than the
            # sentinel. Match torch.argmax by choosing its first index.
            best_index = tl.where(
                best_value == -float("inf"), 0, first_index)

            for col in tl.range(BLOCK_N, VOCAB_SIZE, BLOCK_N):
                cols = col + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < VOCAB_SIZE)
                loaded = tl.load(
                    logits_ptr + rows[:, None] * VOCAB_SIZE + cols[None, :],
                    mask=mask, other=0.0).to(tl.float32)
                values = tl.where(mask, loaded, -float("inf"))
                block_value = tl.max(values, axis=1)
                block_index = (
                    col + tl.argmax(values, axis=1, tie_break_left=True)
                ).to(tl.int32)
                # Ascending column blocks and strict comparison preserve
                # the left-most index when maxima tie across blocks.
                take_block = block_value > best_value
                best_value = tl.where(take_block, block_value, best_value)
                best_index = tl.where(take_block, block_index, best_index)
            best_index = tl.where(
                best_value == -float("inf"), 0, best_index)
            tl.store(token_ids_ptr + rows, best_index, mask=row_mask)
