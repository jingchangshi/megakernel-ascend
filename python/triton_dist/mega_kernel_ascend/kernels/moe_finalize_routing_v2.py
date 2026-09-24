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

        row_start = tileid.to(tl.int64) * TILE_ROWS
        row_end = tl.minimum(row_start + TILE_ROWS, M)
        lanes_h = tl.arange(0, BLOCK_H)

        for row_base in tl.range(row_start, row_end, BLOCK_M):
            rows = row_base + tl.arange(0, BLOCK_M)
            row_mask = rows < row_end
            row_offsets = rows[:, None] * H

            for hb in tl.range(0, H, BLOCK_H):
                hv = hb + lanes_h
                hmask = (hv < H)[None, :] & row_mask[:, None]

                acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
                # Skips seed the accumulator in the plain path; the round-routed
                # path adds them after the routed sum has been rounded (GLM).
                if not ROUND_ROUTED:
                    if not SKIP1_NULL:
                        acc += tl.load(
                            skip1_ptr + row_offsets + hv[None, :],
                            mask=hmask,
                            other=0.0,
                        ).to(tl.float32)
                    if not SKIP2_NULL:
                        acc += tl.load(
                            skip2_ptr + row_offsets + hv[None, :],
                            mask=hmask,
                            other=0.0,
                        ).to(tl.float32)

                for k in tl.range(0, K):
                    if DROP_PAD_MODE == 0:
                        # src_to_dst is column-major [K, tokens] (reference
                        # layout): entry k * tokens + n.
                        src_offsets = rows + M.to(tl.int64) * k
                    else:
                        # DROP_PAD_MODE == 2: row-major [tokens, K], i.e. the
                        # flattened output of the routing Permutation pass.
                        src_offsets = rows * K + k
                    src_rows = tl.load(
                        row_idx_ptr + src_offsets, mask=row_mask, other=0
                    )
                    valid = row_mask & (src_rows >= 0)
                    # Clamp dropped/negative row ids to a safe index so the
                    # 2-D gathered load can use a column-only mask (no
                    # per-lane discrete mask); any garbage read for dropped
                    # slots is zeroed through ``valid`` below. The numerical
                    # result is identical: dropped slots contribute nothing.
                    safe_rows = tl.maximum(src_rows, 0)
                    if not BIAS_NULL:
                        expert_rows = tl.load(
                            expert_ptr + rows * K + k, mask=row_mask, other=0
                        )
                        safe_experts = tl.maximum(expert_rows, 0)
                    if SCALES_NULL:
                        scale = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
                    else:
                        scale = tl.load(
                            scales_ptr + rows * K + k, mask=row_mask, other=0.0
                        ).to(tl.float32)

                    hmask_k = (hv < H)[None, :]
                    # Row indices arrive as int32; widen before the * H stride
                    # so large expanded buffers cannot overflow int32.
                    routed = tl.load(
                        expanded_ptr + safe_rows[:, None].to(tl.int64) * H + hv[None, :],
                        mask=hmask_k,
                        other=0.0,
                    ).to(tl.float32)
                    if not BIAS_NULL:
                        bias_row = tl.load(
                            bias_ptr + safe_experts[:, None].to(tl.int64) * H + hv[None, :],
                            mask=hmask_k,
                            other=0.0,
                        ).to(tl.float32)
                        routed = routed + bias_row
                    acc += scale[:, None] * tl.where(valid[:, None], routed, 0.0)

                if ROUND_ROUTED:
                    # Reference order: round routed sum to output dtype, scale by
                    # MOE_SCALE, round again, then add the skips and round once
                    # more.
                    acc = acc.to(DTYPE).to(tl.float32)
                    acc = acc * MOE_SCALE
                    acc = acc.to(DTYPE).to(tl.float32)
                    if not SKIP1_NULL:
                        acc += tl.load(
                            skip1_ptr + row_offsets + hv[None, :],
                            mask=hmask,
                            other=0.0,
                        ).to(tl.float32)
                    if not SKIP2_NULL:
                        acc += tl.load(
                            skip2_ptr + row_offsets + hv[None, :],
                            mask=hmask,
                            other=0.0,
                        ).to(tl.float32)
                out = acc.to(DTYPE)

                tl.store(out_ptr + row_offsets + hv[None, :], out, mask=hmask)
