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

    # Exact OCP MX reference: scale byte = max(block_exp_field, 8) - 8, the
    # reciprocal is the exact power of two 2^(127 - scale_byte), and E4M3FN
    # conversion is round-to-nearest-even with saturation to +/-448.
    x_cpu = x.cpu()
    bits = x_cpu.view(torch.int16).to(torch.int32) & 0xFFFF
    exp_fields = ((bits >> 7) & 0xFF).reshape(M, N // 32, 32).amax(dim=-1)
    scale_bytes = torch.where(
        exp_fields == 255,
        torch.full_like(exp_fields, 255),
        exp_fields.clamp(min=8) - 8,
    )
    actual_scale_bytes = scale.view(torch.uint8).cpu().to(torch.int32)
    expected_scale_bytes = scale_bytes.reshape(M, -1, 2)
    assert torch.equal(actual_scale_bytes, expected_scale_bytes), (
        "ascendc_dynamic_mx_quant scale bytes mismatch"
    )

    inverse = torch.zeros_like(exp_fields, dtype=torch.float32)
    normal = (exp_fields != 0) & (exp_fields != 255)
    inverse[normal] = torch.exp2((127 - scale_bytes[normal]).float())
    inverse[exp_fields == 255] = float("nan")
    scaled = x_cpu.float() * inverse.repeat_interleave(32, dim=1)
    expected_y = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    actual_y_bytes = y.view(torch.uint8).cpu()
    expected_y_bytes = expected_y.view(torch.uint8)
    assert torch.equal(actual_y_bytes, expected_y_bytes), (
        "ascendc_dynamic_mx_quant FP8 bytes mismatch"
    )
    print(f"[PASS] ascendc_dynamic_mx_quant ({M}x{N}, bf16->mx fp8 exact reference)")


if __name__ == "__main__":
    main()
