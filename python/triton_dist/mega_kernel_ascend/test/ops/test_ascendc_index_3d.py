# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for index_3d: codegen
# (ascendc_index_3d_compute) + IndexTilingData packing (shared with the
# 2-D schema; inner = H * W), then an NPU copy check.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_index_3d

import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_index_3d.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("xSize:i64", "dimSize:i64", "inner:i64", "mSize:i64",
                       "numCore", ":pad4",
                       "TILE_ROWS:i64", "lastCoreElements:i64",
                       "maxChunk:i64", "indicesDtypeSize", "inputDtypeKey",
                       "supportNegative", ":pad4"))
    assert spec.contract.packed_size == 80
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_index_3d_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    D, H, W, M = 100, 8, 8, 50
    # Vendor geometry for M=50: numCore = 24, perCoreElements = 3,
    # tilecnt = 24; inner = H * W = 64.
    NUM_CORE, TILE_ROWS, TILECNT, INNER = 24, 3, 24, H * W
    x = torch.randn(D, H, W, device="npu").to(torch.bfloat16)
    indices = torch.randint(0, D, (M,), dtype=torch.int32, device="npu")
    y = torch.empty(M, H, W, dtype=torch.bfloat16, device="npu")
    y_before = torch.full((M, H, W), -1, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_index_3d(x, indices, y, y_before)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert (args["xSize"], args["dimSize"], args["inner"],
            args["mSize"]) == (D * H * W, D, INNER, M)
    assert (args["numCore"], args["TILE_ROWS"], args["lastCoreElements"],
            args["maxChunk"]) == (NUM_CORE, TILE_ROWS, 0, INNER)
    assert (args["indicesDtypeSize"], args["inputDtypeKey"],
            args["supportNegative"]) == (4, 2, 1)
    assert resolved.packed_args == struct.pack(
        "<4qi4x3q3i4x",
        D * H * W, D, INNER, M, NUM_CORE,
        TILE_ROWS, 0, INNER, 4, 2, 1)
    print("[OK] ascendc_index_3d codegen+tiling_data registered")

    builder.run(device_id=device_id)
    torch.testing.assert_close(x[indices], y, atol=0, rtol=0)
    print(f"[PASS] ascendc_index_3d ({M}x{H}x{W} from {D}, bf16)")


if __name__ == "__main__":
    main()
