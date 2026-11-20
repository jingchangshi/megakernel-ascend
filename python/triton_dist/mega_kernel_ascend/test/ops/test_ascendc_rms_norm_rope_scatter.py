# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for rms_norm_rope_scatter: codegen
# (ascendc_rms_norm_rope_scatter_compute) + RmsNormRopeSctterTilingData packing (field-parity against the ext's own
# struct), then NPU checks following the upstream blade test structure
# (uint8 cache from birth, poisoned, scattered slots, in-place): ideal
# quantized values vs device with one E4M3 mantissa step of relative
# tolerance; scales vs amax/448 reference; rope [lo | hi] bf16.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_rms_norm_rope_scatter

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_rms_norm_rope_scatter.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("row", "rmsNormHeadSize", "ropeHeadSize", "TILE_ROWS", "epsilon", "reciprocal"))
    assert spec.contract.packed_size == 24
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_rms_norm_rope_scatter_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    T, KV, KR, EPS = 64, 512, 64, 1e-5
    BLOCKS, BLOCK_SIZE, D = 32, 128, 656
    SLOTS = BLOCKS * BLOCK_SIZE
    torch.manual_seed(0)
    x = torch.randn(T, KV + KR, dtype=torch.float32, device="npu")
    x_ref = x.clone()
    gamma = torch.randn(KV, dtype=torch.bfloat16, device="npu")
    sin = torch.randn(T, KR, dtype=torch.bfloat16, device="npu")
    cos = torch.randn(T, KR, dtype=torch.bfloat16, device="npu")

    cache = torch.full((BLOCKS, BLOCK_SIZE, 1, D), 0xCD,
                       dtype=torch.uint8, device="npu")
    poisoned = cache.clone()
    cache_index = torch.randperm(SLOTS, device="npu")[:T].to(torch.int64)

    builder = ModelBuilder()
    builder.make_ascendc_rms_norm_rope_scatter(
        x, gamma, sin, cos, cache, cache_index, rms_eps=EPS)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == T * 2  # even=rms+quant, odd=rope
    assert (args["row"], args["rmsNormHeadSize"], args["ropeHeadSize"]) == (
        T, KV, KR)
    assert args["TILE_ROWS"] == 1
    assert len(resolved.packed_args) == 24
    print("[OK] ascendc_rms_norm_rope_scatter codegen+tiling_data")

    builder.run(device_id=device_id)
    got = cache.view(-1, D)[cache_index]

    # Poison discrimination: high ratio -> the kernel never wrote these
    # slots (dispatch bug); written-but-wrong -> semantics bug.
    poison = (got == 0xCD).float().mean().item()
    print(f"[DIAG] poison ratio in touched rows: {poison:.4f}")

    # latent half.
    kv = x_ref[:, :KV].float().to(torch.bfloat16).float()
    denom = torch.sqrt((kv * kv).mean(-1, keepdim=True) + EPS)
    y = ((kv / denom) * gamma.float().unsqueeze(0)).to(
        torch.bfloat16).float()
    tiled = y.view(T, 4, 128)
    amax = tiled.abs().amax(-1).clamp_min(1e-4)
    scale_ref = amax / 448.0
    quant_ref = (tiled / scale_ref[..., None]).view(T, KV)
    got_kv = got[:, :KV].contiguous().view(torch.float8_e4m3fn).float()
    bad = (got_kv - quant_ref).abs() > (1.0 / 8) * quant_ref.abs()
    if bad.any():
        print(f"[DIAG] latent bad {int(bad.sum())}/{bad.numel()} "
              f"({bad.float().mean().item():.1%}), "
              f"scale got={got[:, KV + 2 * KR:].contiguous().view(torch.float32)[0, :4].tolist()} "
              f"ref={scale_ref[0, :4].tolist()}, "
              f"y got={got_kv[0, :4].tolist()} ref={quant_ref[0, :4].tolist()}")
    # Complete floating-format error model: rtol covers the normal-range
    # half-step (one E4M3 mantissa step); atol covers the SUBNORMAL floor
    # -- values the hardware rounds to fp8-zero differ from the fp32
    # ideal by up to half the smallest subnormal (2^-10 in ideal-quant
    # units), and no relative tolerance can cover got == 0.
    torch.testing.assert_close(got_kv, quant_ref, atol=1e-3,
                               rtol=1.0 / 8)
    got_scale = got[:, KV + 2 * KR:].contiguous().view(torch.float32)
    torch.testing.assert_close(got_scale, scale_ref, atol=0.0, rtol=1e-4)

    # -- rope half. AscendC kernel semantics (rope_scatter_impl.h): the
    # input tail crosses a BF16 boundary ("kv_a_proj is BF16 at the
    # Native npu_quant_matmul boundary"); RotaryPosEmb computes [lo|hi]
    # internally but SplitHalfToInterleavedBf16 RE-INTERLEAVES the halves
    # before the store -- the output layout is INTERLEAVED. (The vendor
    # golden and the Triton blade test both model [lo|hi]: the golden is
    # stale, and the Triton kernel simply lacks the final pass -- the
    # kernel source is the only authority for the kernel under test.)
    rope = x_ref[:, KV:].float().to(torch.bfloat16).float()
    even, odd = rope[:, 0::2], rope[:, 1::2]
    half = KR // 2
    cos_f, sin_f = cos.float(), sin.float()
    lo = even * cos_f[:, :half] - odd * sin_f[:, :half]
    hi = odd * cos_f[:, half:] + even * sin_f[:, half:]
    kr_ref = torch.empty_like(rope)
    kr_ref[:, 0::2] = lo
    kr_ref[:, 1::2] = hi
    got_kr = got[:, KV:KV + 2 * KR].contiguous().view(torch.bfloat16)
    torch.testing.assert_close(got_kr.float(), kr_ref, atol=1e-2,
                               rtol=1e-2)

    # Untouched slots must keep their poison (catches a wrong pitch or a
    # kernel that scatters beyond the index), and the activation is
    # read-only.
    touched = torch.zeros(SLOTS, dtype=torch.bool, device="npu")
    touched[cache_index] = True
    assert torch.equal(cache.view(-1, D)[~touched],
                       poisoned.view(-1, D)[~touched])
    torch.testing.assert_close(x, x_ref, atol=0, rtol=0)
    print(f"[PASS] ascendc_rms_norm_rope_scatter ({T} rows into "
          f"{SLOTS} cache slots, pitch={D}B)")


if __name__ == "__main__":
    main()
