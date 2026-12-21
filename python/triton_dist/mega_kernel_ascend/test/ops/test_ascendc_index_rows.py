# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for index: codegen
# (ascendc_index_compute) + IndexTilingData packing (80 B with C++
# alignment padding), then NPU numerical checks for both dtypes:
# INT32 (dual output: y = gathered + 1, yBefore = gathered) and BF16
# (pure copy, yBefore untouched by the kernel).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_index_rows

import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_index.rows"]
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
    assert "ascendc_index_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def _run_case(builder_cls, x, indices, dtype_key, elem_bytes):
    D, INNER, M = x.shape[0], x.shape[1], indices.shape[0]
    y = torch.empty(M, INNER, dtype=x.dtype, device="npu")
    y_before = torch.full((M, INNER), -1, dtype=x.dtype, device="npu")

    builder = builder_cls()
    builder.make_ascendc_index(x, indices, y, y_before)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    # Vendor geometry for M=50: numCore = min(50, 24) = 24 ->
    # perCoreElements = ceil(50/24) = 3, lastCoreElements = 0,
    # tilecnt = 24; maxChunk clamps to inner (64).
    num_core, tile_rows, tilecnt = 24, 3, 24
    max_chunk = min((192 * 1024 // 2) // elem_bytes, 65535 // elem_bytes,
                    INNER)
    assert resolved.tile_geometry == {"TILE_ROWS": tile_rows}
    assert resolved.tilecnt == tilecnt
    assert (args["xSize"], args["dimSize"], args["inner"],
            args["mSize"]) == (D * INNER, D, INNER, M)
    assert (args["numCore"], args["TILE_ROWS"], args["lastCoreElements"],
            args["maxChunk"]) == (num_core, tile_rows, 0, max_chunk)
    assert (args["indicesDtypeSize"], args["inputDtypeKey"],
            args["supportNegative"]) == (4, dtype_key, 1)
    assert resolved.packed_args == struct.pack(
        "<4qi4x3q3i4x",
        D * INNER, D, INNER, M, num_core,
        tile_rows, 0, max_chunk, 4, dtype_key, 1)
    builder.run(device_id=0)
    return y, y_before


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    D, INNER, M = 100, 64, 50

    # INT32: dual output -- y = x[indices] + 1, yBefore = x[indices].
    x = torch.randint(-1000, 1000, (D, INNER), dtype=torch.int32,
                      device="npu")
    indices = torch.randint(0, D, (M,), dtype=torch.int32, device="npu")
    y, y_before = _run_case(ModelBuilder, x, indices, dtype_key=1,
                            elem_bytes=4)
    ref = x[indices]
    torch.testing.assert_close(ref, y_before, atol=0, rtol=0)
    torch.testing.assert_close(ref + 1, y, atol=0, rtol=0)
    print(f"[PASS] ascendc_index int32 ({M}x{INNER} from {D}, dual output)")

    # BF16: pure copy -- y = x[indices], yBefore NOT written.
    x = torch.randn(D, INNER, device="npu").to(torch.bfloat16)
    y, _ = _run_case(ModelBuilder, x, indices, dtype_key=2, elem_bytes=2)
    torch.testing.assert_close(x[indices], y, atol=0, rtol=0)
    print(f"[PASS] ascendc_index bf16 ({M}x{INNER} from {D}, copy)")


if __name__ == "__main__":
    main()
