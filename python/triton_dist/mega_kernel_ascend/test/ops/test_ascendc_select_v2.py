# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for select_v2: codegen
# (ascendc_select_v2_compute) + SelectV2TilingData packing, then NPU
# numerical checks (exact element select vs torch.where).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_select_v2

import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_select_v2.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("m", "inner", "TILE_ROWS", "numCore", "maxChunk",
                       "dtypeKey", "elementSize"))
    assert spec.contract.packed_size == 28
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_select_v2_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, INNER = 128, 512
    # Vendor geometry for M=128 (bf16): numCore = 24 -> rowBlock = 6;
    # maxChunk = inner (512) since 512 < both the UB and blockLen caps.
    TILE_ROWS, TILECNT, DTYPE_KEY, ELEM = 6, 24, 2, 2
    MAX_CHUNK = INNER
    cond = (torch.rand(M, device="npu") < 0.5).to(torch.uint8)
    true_val = torch.randn(M, INNER, device="npu").to(torch.bfloat16)
    false_val = torch.randn(M, INNER, device="npu").to(torch.bfloat16)
    y = torch.empty(M, INNER, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_select_v2(cond, true_val, false_val, y)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert (args["m"], args["inner"], args["TILE_ROWS"], args["numCore"],
            args["maxChunk"], args["dtypeKey"],
            args["elementSize"]) == (
        M, INNER, TILE_ROWS, TILECNT, MAX_CHUNK, DTYPE_KEY, ELEM)
    assert resolved.packed_args == struct.pack(
        "<7i", M, INNER, TILE_ROWS, TILECNT, MAX_CHUNK, DTYPE_KEY, ELEM)
    print("[OK] ascendc_select_v2 codegen+tiling_data registered")

    builder.run(device_id=device_id)
    ref = torch.where(cond.to(torch.bool).unsqueeze(1), true_val, false_val)
    torch.testing.assert_close(ref, y, atol=0, rtol=0)
    print(f"[PASS] ascendc_select_v2 ({M}x{INNER}, bf16)")


if __name__ == "__main__":
    main()
