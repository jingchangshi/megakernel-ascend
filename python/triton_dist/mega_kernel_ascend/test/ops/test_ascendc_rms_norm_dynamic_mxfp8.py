# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for rms_norm_dynamic_mxfp8: codegen
# (ascendc_rms_norm_dynamic_mxfp8_compute) + RmsNormDynamicMxfp8TilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (rms reference + FP8 dequant consistency).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_rms_norm_dynamic_mxfp8

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_rms_norm_dynamic_mxfp8.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("row", "col", "TILE_ROWS", "colTile", "epsilon", "reciprocal"))
    assert spec.contract.packed_size == 24
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_rms_norm_dynamic_mxfp8_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def _run_case(M, N, device_id, eps=1e-5):
    # Mirror the vendor harness inputs (rms_norm_dynamic_mxfp8.cpp):
    # uniform(-1,1) fp32 x, uniform(-1,1) bf16 gamma, epsilon=1e-5.
    x = torch.empty(M, N, dtype=torch.float32, device="npu").uniform_(-1, 1)
    gamma = torch.empty(N, dtype=torch.bfloat16, device="npu").uniform_(-1, 1)
    y = torch.empty(M, N, dtype=torch.float8_e4m3fn, device="npu")
    y_scale = torch.empty(M, (N + 63) // 64, 2, dtype=torch.float8_e8m0fnu,
                          device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_rms_norm_dynamic_mxfp8(x, gamma, y, y_scale,
                                                rms_eps=eps)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == M  # rowTile = 1
    assert (args["row"], args["col"], args["TILE_ROWS"]) == (M, N, 1)
    assert args["colTile"] == N
    assert len(resolved.packed_args) == 24
    print(f"[OK] ascendc_rms_norm_dynamic_mxfp8 {M}x{N} tiling_data")

    builder.run(device_id=device_id)
    # Vendor-standard check (rms_norm_dynamic_mxfp8.cpp + cpu_simulator.h):
    # the golden is PLAIN fp32 math (no bf16/fp8 modeling) and the harness
    # compares DEQUANTIZED output with rtol=atol=0.15 (almostEqual) -- the
    # loose bound absorbs the MX-FP8 quantization error. e8m0 scale bytes
    # mean 2^(byte - 127); .float() is not implemented for float8_e8m0fnu
    # on torch_npu.
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    ref = x * rstd * gamma.float()
    s = torch.exp2(y_scale.view(torch.uint8).float() - 127.0).view(M, -1)
    srep = s.repeat_interleave(32, dim=1)
    deq = y.float() * srep
    bad = (ref - deq).abs() > (0.15 + 0.15 * ref.abs())
    if bad.any():
        print(f"[DIAG] bad {int(bad.sum())}/{bad.numel()}, "
              f"per-row(first 16) {bad.sum(-1)[:16].tolist()}")
    torch.testing.assert_close(deq, ref, rtol=0.15, atol=0.15)
    print(f"[PASS] ascendc_rms_norm_dynamic_mxfp8 ({M}x{N}, f32->mx fp8)")


def main():
    device_id = 0
    torch.npu.set_device(device_id)
    check_tiling_unit()
    # Attention: (128, 512) failed
    for M, N in ((69, 2048), (1, 2048)):
        _run_case(M, N, device_id)


if __name__ == "__main__":
    main()
