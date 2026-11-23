# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# MoE finalize routing compute for blade megakernel (one Graph node ->
# one op_id branch).  Constexpr params are filled in by the matching
# ``codegen_moe_finalize_routing_v2`` in
# ``models_blade/tasks/moe_finalize_routing_v2.py``; keep the two in sync.
#
# Mirrors the AscendC ``moe_finalize_routing_v2`` kernel:
#   y = skip1 (+ skip2)  +  sum_k scales[k] * (expanded[src_to_dst[k]] + bias)
# for each token, accumulated in FP32.  A per-expert ``src_to_dst`` row index
# of ``-1`` (INVALID_ROW_INDEX) marks a dropped token whose whole routed
# term (expanded *and* bias) is skipped; the AscendC drop_pad_mode 1/3
# kernels still add ``scale * bias`` for dropped rows, so those modes are
# deliberately not supported here.  The GLM decode path
# (round_routed_before_skip) rounds the routed accumulation to the output
# dtype before adding the skips, matches the Ascend reference exactly, and
# is gated off by default.

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def moe_finalize_routing_v2_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    DTYPE: tl.constexpr,
    SCALE_DTYPE: tl.constexpr,
    SKIP1_NULL: tl.constexpr,
    SKIP2_NULL: tl.constexpr,
    BIAS_NULL: tl.constexpr,
    SCALES_NULL: tl.constexpr,
    ROUND_ROUTED: tl.constexpr,
    DROP_PAD_MODE: tl.constexpr,
    MOE_SCALE: tl.constexpr,
):
    """Finalize MoE routing for a row window of tokens.

    ios: [expanded_permuted_rows, expanded_src_to_dst_row, skip1, skip2,
          bias, scales, expert_for_source_row, out]
    args: int32 [M, H, K, TILE_ROWS, SKIP1_NULL, SKIP2_NULL, BIAS_NULL,
                 SCALES_NULL, ROUND_ROUTED].
    DTYPE is the activation/output dtype; SCALE_DTYPE is the routing-weight
    dtype (GLM uses BF16 activations with FP32 scales).  M is the token count,
    H the hidden width, K the number of routed experts per token.

    Hidden columns are processed in BLOCK_H chunks (any H is supported):
    each chunk runs the full expert accumulation and the rounding chain
    before storing, mirroring the per-(token, h-slice) tasks of the AscendC
    CutH kernel.  All math is element-wise in H, so chunking is bit-exact.
    """
    with al.scope(core_mode="vector"):
        ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        M = tl.load(ptr + 0)
        H = tl.load(ptr + 1)
        K = tl.load(ptr + 2)
        TILE_ROWS = tl.load(ptr + 3)

        ioptr = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        expanded_ptr = tl.load(ioptr + 0).to(tl.pointer_type(DTYPE))
        row_idx_ptr = tl.load(ioptr + 1).to(tl.pointer_type(tl.int32))
        if not SKIP1_NULL:
            skip1_ptr = tl.load(ioptr + 2).to(tl.pointer_type(DTYPE))
        if not SKIP2_NULL:
            skip2_ptr = tl.load(ioptr + 3).to(tl.pointer_type(DTYPE))
        if not BIAS_NULL:
            bias_ptr = tl.load(ioptr + 4).to(tl.pointer_type(DTYPE))
        if not SCALES_NULL:
            scales_ptr = tl.load(ioptr + 5).to(tl.pointer_type(SCALE_DTYPE))
        if not BIAS_NULL:
            expert_ptr = tl.load(ioptr + 6).to(tl.pointer_type(tl.int32))
        out_ptr = tl.load(ioptr + 7).to(tl.pointer_type(DTYPE))

        # Row-window tiles cover all columns. Column-split tiles own a BLOCK_H stripe.
        column_tiles = 1
        if BLOCK_M == 1 and (BLOCK_H == 1024 or BLOCK_H == 2048):
            column_tiles = tl.maximum(1, tl.cdiv(H.to(tl.int64), BLOCK_H))
        tl.device_assert((M == 0) | (tilecnt == tl.cdiv(M.to(tl.int64), TILE_ROWS) * column_tiles),
                         "moe_finalize_routing_v2: tile count disagrees with row/column geometry")
        first_row = (tileid // column_tiles).to(tl.int64) * TILE_ROWS
        first_col = (tileid % column_tiles) * BLOCK_H
        lanes = tl.arange(0, BLOCK_H)
        for row in tl.range(first_row, tl.minimum(first_row + TILE_ROWS, M)):
            for col_start in tl.range(first_col, H, column_tiles * BLOCK_H):
                cols = col_start + lanes
                valid_cols = cols < H
                output_offsets = row * H + cols
                acc = tl.full((BLOCK_H,), 0, tl.float32)
                if not ROUND_ROUTED:
                    if not SKIP1_NULL:
                        acc += tl.load(skip1_ptr + output_offsets, valid_cols, other=0).to(tl.float32)
                    if not SKIP2_NULL:
                        acc += tl.load(skip2_ptr + output_offsets, valid_cols, other=0).to(tl.float32)
                for k in tl.range(0, K):
                    if DROP_PAD_MODE == 0:
                        route_offset = k * M.to(tl.int64) + row
                    else:
                        route_offset = row * K + k
                    source = tl.load(row_idx_ptr + route_offset)
                    src_offsets = tl.maximum(source, 0).to(tl.int64) * H + cols
                    routed = tl.load(expanded_ptr + src_offsets, valid_cols, other=0).to(tl.float32)
                    if not BIAS_NULL:
                        expert = tl.load(expert_ptr + row * K + k)
                        bias_offsets = tl.maximum(expert, 0).to(tl.int64) * H + cols
                        routed += tl.load(bias_ptr + bias_offsets, valid_cols, other=0).to(tl.float32)
                    routed = tl.where(source >= 0, routed, 0.0)
                    if not SCALES_NULL:
                        routed *= tl.load(scales_ptr + row * K + k).to(tl.float32)
                    acc += routed
                if ROUND_ROUTED:
                    acc = (acc.to(DTYPE).to(tl.float32) * MOE_SCALE).to(DTYPE).to(tl.float32)
                    if not SKIP1_NULL:
                        acc += tl.load(skip1_ptr + output_offsets, valid_cols, other=0).to(tl.float32)
                    if not SKIP2_NULL:
                        acc += tl.load(skip2_ptr + output_offsets, valid_cols, other=0).to(tl.float32)
                tl.store(out_ptr + output_offsets, acc.to(DTYPE), valid_cols)
