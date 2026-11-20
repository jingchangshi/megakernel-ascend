# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for layer_norm_v4_a5 (the A5 two-pass
# kernel): codegen (ascendc_layer_norm_v4_a5_compute) + LayerNormV4A5TilingData
# packing (field-parity against the ext's own struct), then NPU numerical
# checks (tolerant vs fp32 torch reference (y/mean/rstd)).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_layer_norm_v4_a5

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_layer_norm_v4_a5.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("a:i64", "aBlockFactor:i64", "aUbFactor", "aUbFactorAlignB32", "r", "rAlign",
                       "formerBlockUbLoops", "tailBlockUbLoops", "powerOfTwoForR", "epsilon",
                       "nullptrGamma:u8", "nullptrBeta:u8", "reserved:u16", "tilingKey"))
    assert spec.contract.packed_size == 56
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_layer_norm_v4_a5_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N, EPS = 64, 512, 1e-6
    x = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    normalized_shape = torch.tensor([N], dtype=torch.int64, device="npu")
    gamma = torch.randn(N, dtype=torch.float32, device="npu")
    beta = torch.randn(N, dtype=torch.float32, device="npu")
    y = torch.empty_like(x)
    mean = torch.empty(M, 1, dtype=torch.float32, device="npu")
    rstd = torch.empty(M, 1, dtype=torch.float32, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_layer_norm_v4_a5(x, normalized_shape, gamma, beta, y,
                                          mean, rstd, eps=EPS)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    # vendor split: aBlockFactor = ceil(M/24) = 3 -> blockNum = ceil(64/3) = 22
    assert resolved.tilecnt == 22
    assert (args["a"], args["r"], args["aBlockFactor"]) == (M, N, 3)
    assert args["tilingKey"] == 520  # BF16 x + FP32 weight
    assert len(resolved.packed_args) == 56
    print("[OK] ascendc_layer_norm_v4_a5 codegen+tiling_data registered")

    builder.run(device_id=device_id)
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    var = xf.var(-1, unbiased=False, keepdim=True)
    ref_rstd = torch.rsqrt(var + EPS)
    ref_y = ((xf - mu) * ref_rstd * gamma + beta).to(torch.bfloat16)
    torch.testing.assert_close(ref_y, y, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(mu, mean, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(ref_rstd, rstd, atol=1e-2, rtol=1e-2)
    print(f"[PASS] ascendc_layer_norm_v4_a5 ({M}x{N}, bf16+F32 weight)")


if __name__ == "__main__":
    main()
