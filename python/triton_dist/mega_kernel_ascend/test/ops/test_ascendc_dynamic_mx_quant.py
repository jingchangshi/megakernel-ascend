# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for dynamic_mx_quant: codegen
# (ascendc_dynamic_mx_quant_compute) + DynamicMxQuantTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (dequant self-consistency (MX 32-block FP8)).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_dynamic_mx_quant

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_dynamic_mx_quant.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("totalTiles:i64", "tilingKey:i64", "ubSize:i64", "roundMode:i64", "blockSize:i64", "totalCoreNum:i64", "usedCoreNum:i64", "rowTileNum:i64", "colTileNum:i64", "rowNum:i64", "colNum:i64", "colNormalBlockNum:i64", "colTailLen:i64", "TILE_ROWS:i64", "rowTailLen:i64", "maxUbBlockNum:i64", "dstTypeMax", "invDstTypeMax"))
    assert spec.contract.packed_size == 136
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_dynamic_mx_quant_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N = 128, 1024
    x = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    y = torch.empty(M, N, dtype=torch.float8_e4m3fn, device="npu")
    scale = torch.empty(M, (N + 63) // 64, 2, dtype=torch.float8_e8m0fnu,
                        device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_dynamic_mx_quant(x, y, scale)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == args["usedCoreNum"] >= 1
    assert (args["rowNum"], args["colNum"], args["blockSize"]) == (M, N, 32)
    assert args["tilingKey"] == 20
    assert len(resolved.packed_args) == 136
    print("[OK] ascendc_dynamic_mx_quant codegen+tiling_data registered")

    builder.run(device_id=device_id)
    # MX round-trip: scale [M, N/32/2, 2] pairs cover blocks b -> [b//2, b%2].
    # OCP scale = 2^(blockMaxExp - 8) puts y near the E4M3 range top, so the
    # per-element bound is (ulp(q) + saturation) * s, not a fraction of s.
    # e8m0 scale bytes mean 2^(byte - 127) (vendor ComputeScaleOCP +
    # hardware MX path); .float() is not implemented for float8_e8m0fnu.
    s = torch.exp2(scale.view(torch.uint8).float() - 127.0).view(M, -1)
    assert s.shape[1] == N // 32
    srep = s.repeat_interleave(32, dim=1)
    deq = y.float() * srep
    err = (x.float() - deq).abs()
    q = (x.float() / srep).abs()
    ulp = torch.exp2(torch.floor(torch.log2(q.clamp(min=1e-30))) - 3)
    sat = (q - 448.0).clamp(min=0.0)
    tol = (ulp + sat) * srep + 1e-6
    assert bool((err <= tol).all()), (
        f"max err {err.max().item()} exceeds tol {tol.max().item()}")
    print(f"[PASS] ascendc_dynamic_mx_quant ({M}x{N}, bf16->mx fp8)")


if __name__ == "__main__":
    main()
