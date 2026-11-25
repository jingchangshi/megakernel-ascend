# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for dynamic_quant_v2: codegen
# (ascendc_dynamic_quant_v2_compute) + DynamicQuantV2TilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (dequant self-consistency (per-token FP8)).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_dynamic_quant_v2

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_dynamic_quant_v2.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("coreNum", "rowLen", "headCoreNum", "TILE_ROWS", "rowPerTailCore", "multiRowNumHeadCore", "multiRowNumTailCore", "totalRows", "ubSize", "isSymmetrical", "dtypeMax", "dtypeMin"))
    assert spec.contract.packed_size == 48
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_dynamic_quant_v2_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N = 128, 512
    x = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    y = torch.empty(M, N, dtype=torch.float8_e4m3fn, device="npu")
    scale = torch.empty(M, dtype=torch.float32, device="npu")
    offset = torch.empty(M, dtype=torch.float32, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_dynamic_quant_v2(x, y, scale, offset)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == args["coreNum"] == 24
    assert (args["totalRows"], args["rowLen"]) == (M, N)
    assert args["isSymmetrical"] == 0
    assert len(resolved.packed_args) == 48
    print("[OK] ascendc_dynamic_quant_v2 codegen+tiling_data registered")

    builder.run(device_id=device_id)
    # Vendor asym quant (op_kernel/dynamic_quant_v2.cpp): per row
    # scale = (max - min) / 896, offset = 448 - max / scale, and
    # y = x / scale + offset, so the round-trip is (y - offset) * scale.
    # E4M3 precision is relative: half-ulp reaches 16 quant units in the
    # top binade (256..448), hence the 16 * scale bound.
    deq = (y.float() - offset[:, None]) * scale[:, None]
    err = (x.float() - deq).abs()
    tol = scale.abs()[:, None] * 16.0 + 1e-5
    assert bool((err <= tol).all()), (
        f"max err {err.max().item()} exceeds tol {tol.max().item()}")
    print(f"[PASS] ascendc_dynamic_quant_v2 ({M}x{N}, bf16->fp8 asym)")


if __name__ == "__main__":
    main()
