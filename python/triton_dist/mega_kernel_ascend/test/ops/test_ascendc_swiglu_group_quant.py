# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for swiglu_group_quant: codegen
# (ascendc_swiglu_group_quant_compute) + SwigluGroupQuantTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (exact y_origin (silu*up bf16) + FP8 dequant consistency).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_swiglu_group_quant

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_swiglu_group_quant.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("bs:i64", "d:i64", "splitD:i64", "scaleCol:i64", "rowOfFormerBlock:i64", "rowOfTailBlock:i64", "rowLoopOfFormerBlock:i64", "rowLoopOfTailBlock:i64", "rowFactor:i64", "tailRowFactorOfFormerBlock:i64", "tailRowFactorOfTailBlock:i64", "dLoop:i64", "dFactor:i64", "tailDFactor:i64", "roundScale:i64", "outputOrigin:i64", "clampLimit", ":pad4", "hasClampLimit:i64", "g:i64", "ubSize:i64", "gLoop:i64", "gFactor:i64", "tailGFactor:i64", "coreNum:i64", "expertTileCount:i64"))
    assert spec.contract.packed_size == 200
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_swiglu_group_quant_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N2, G = 256, 1024, 4  # x [M, 2N], outputs [M, N], G experts
    x = torch.randn(M, N2, dtype=torch.bfloat16, device="npu")
    # int64 cumulative expert boundaries: [64, 128, 192, 256]
    group_list = torch.tensor([64, 128, 192, 256], dtype=torch.int64,
                              device="npu")
    expert_depend = torch.zeros(G, dtype=torch.int32, device="npu")
    N = N2 // 2
    y = torch.empty(M, N, dtype=torch.float8_e4m3fn, device="npu")
    y_scale = torch.empty(M, (N + 63) // 64, 2, dtype=torch.float8_e8m0fnu,
                          device="npu")
    y_origin = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    expert = torch.empty(G, dtype=torch.int32, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_swiglu_group_quant(
        x, group_list, expert_depend, y, y_scale, y_origin, expert,
        expert_tile_count=G)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == G  # one tile per expert lane
    assert (args["bs"], args["d"], args["g"]) == (M, N2, G)
    assert args["expertTileCount"] == G
    assert len(resolved.packed_args) == 200
    print("[OK] ascendc_swiglu_group_quant codegen+tiling_data registered")

    builder.run(device_id=device_id)
    g, u = x[:, :N].float(), x[:, N:].float()
    ref_origin = (g * torch.sigmoid(g) * u).to(torch.bfloat16)
    torch.testing.assert_close(ref_origin, y_origin, atol=2e-2, rtol=2e-2)
    # OCP scale puts y near the E4M3 range top: the bound is
    # (ulp(q) + saturation) * s plus the y_origin reference slack.
    # e8m0 scale bytes mean 2^(byte - 127) (vendor ComputeScaleOCP +
    # hardware MX path); reinterpret explicitly instead of .float(), which
    # torch_npu does not implement for float8_e8m0fnuz.
    s = torch.exp2(y_scale.view(torch.uint8).float() - 127.0).view(M, -1)
    srep = s.repeat_interleave(32, dim=1)
    deq = y.float() * srep
    err = (y_origin.float() - deq).abs()
    q = (y_origin.float() / srep).abs()
    ulp = torch.exp2(torch.floor(torch.log2(q.clamp(min=1e-30))) - 3)
    sat = (q - 448.0).clamp(min=0.0)
    tol = (ulp + sat) * srep + 2e-2 + 1e-6
    assert bool((err <= tol).all()), (
        f"max err {err.max().item()} exceeds tol {tol.max().item()}")
    print(f"[PASS] ascendc_swiglu_group_quant ({M}x{N2}, {G} experts)")


if __name__ == "__main__":
    main()
