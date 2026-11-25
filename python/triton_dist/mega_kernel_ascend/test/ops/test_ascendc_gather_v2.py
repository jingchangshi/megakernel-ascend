# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for gather_v2: codegen
# (ascendc_gather_v2_compute) + GatherV2TilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (exact vs torch embedding gather).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_gather_v2

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_gather_v2.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("needCoreNum", ":pad4", "batchSize:i64", "outerSize:i64", "gatherDimSize:i64", "gatherSize:i64", "innerSize:i64", "xSize:i64", "indicesSize:i64", "ySize:i64", "negativeIndexSupport:u8", ":pad7", "TILE_ROWS:i64", "lastCoreElements:i64", "maxElement:i64", "indiceUbSize:i64", "dtypeSize:i64", "supportOutOfBoundIndex:i64", "indicesDtypeSize:i64"))
    assert spec.contract.packed_size == 136
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_gather_v2_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    V, H, T = 1024, 64, 320
    x = torch.randn(V, H, dtype=torch.bfloat16, device="npu")
    indices = torch.randint(0, V, (1, T), dtype=torch.int64, device="npu")
    y = torch.empty(T, H, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_gather_v2(x, indices, y)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == 24  # min(T, 24) cores
    assert (args["indicesSize"], args["innerSize"], args["ySize"]) == (
        T, H, T * H)
    assert args["indicesDtypeSize"] == 8  # int64 indices
    assert len(resolved.packed_args) == 136
    print("[OK] ascendc_gather_v2 codegen+tiling_data registered")

    builder.run(device_id=device_id)
    torch.testing.assert_close(x[indices.flatten()], y, atol=0, rtol=0)
    print(f"[PASS] ascendc_gather_v2 ({T}x{H} from {V}x{H}, bf16)")


if __name__ == "__main__":
    main()
