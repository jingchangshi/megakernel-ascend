# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for scatter_update_scalar: codegen
# (ascendc_scatter_update_scalar_compute) + ScatterUpdateScalarTilingData
# packing (32 B), then an in-place NPU check (y aliases data; the kernel
# copies every data row and replaces row `index`).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_scatter_update_scalar

import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_scatter_update_scalar.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("TILE_ROWS", "rowSize", "dtypeSize", "dtypeKey",
                       "isFp8", "numCores", "index:i64"))
    assert spec.contract.packed_size == 32
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_scatter_update_scalar_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N, INDEX = 3, 8, 1
    # Vendor geometry: single core (numCores = 1); I32 -> dtypeKey 4,
    # dtypeSize 4. The row index rides as an int64 tiling field.
    TILECNT, DTYPE_KEY, DTYPE_SIZE = 1, 4, 4
    data = torch.randint(0, 100, (M, N), dtype=torch.int32, device="npu")
    ref = data.clone()
    updates = torch.randint(0, 100, (1, N), dtype=torch.int32, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_scatter_update_scalar(data, INDEX, updates)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": M}
    assert resolved.tilecnt == TILECNT
    assert (args["TILE_ROWS"], args["rowSize"], args["dtypeSize"],
            args["dtypeKey"], args["isFp8"], args["numCores"],
            args["index"]) == (M, N, DTYPE_SIZE, DTYPE_KEY, 0, TILECNT,
                               INDEX)
    assert resolved.packed_args == struct.pack(
        "<6iq", M, N, DTYPE_SIZE, DTYPE_KEY, 0, TILECNT, INDEX)
    print("[OK] ascendc_scatter_update_scalar codegen+tiling_data registered")

    builder.run(device_id=device_id)
    ref[INDEX] = updates[0]
    # In-place convention: the output is an alias of data.
    torch.testing.assert_close(ref, data, atol=0, rtol=0)
    print(f"[PASS] ascendc_scatter_update_scalar ({M}x{N} int32, row {INDEX})")


if __name__ == "__main__":
    main()
