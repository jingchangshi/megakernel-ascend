# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for equal: codegen
# (ascendc_equal_compute) + EqualTilingData packing (field-parity against
# the ext's own struct), then NPU numerical checks (exact vs torch.equal).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_equal_scalar_1d

import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_equal.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("scalarValue", "numElement", "TILE_ROWS", "numCore"))
    assert spec.contract.packed_size == 16
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_equal_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    N = 256
    SCALAR = 7
    # Vendor geometry for N=256: numCore = min(256, 24) = 24 ->
    # blockSize = ceil(256 / 24) = 11, tilecnt = 24.
    TILE_ROWS, TILECNT = 11, 24
    x = torch.randint(-100, 100, (N,), dtype=torch.int32, device="npu")
    x[::37] = SCALAR  # deterministic hits
    y = torch.empty(N, dtype=torch.uint8, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_equal(x, SCALAR, y)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert (args["scalarValue"], args["numElement"], args["TILE_ROWS"],
            args["numCore"]) == (SCALAR, N, TILE_ROWS, TILECNT)
    assert resolved.packed_args == struct.pack(
        "<4i", SCALAR, N, TILE_ROWS, TILECNT)
    print("[OK] ascendc_equal codegen+tiling_data registered")

    builder.run(device_id=device_id)
    torch.testing.assert_close((x == SCALAR).to(torch.uint8), y,
                               atol=0, rtol=0)
    print(f"[PASS] ascendc_equal ({N}, int32 == {SCALAR})")

    # Negative scalar: the vendor tiling struct stores it as uint32, so
    # the plugin must reinterpret the bits back to signed before the
    # i32 packing (struct.pack would otherwise reject 2**32 + s).
    SCALAR_NEG = -5
    x[::37] = SCALAR_NEG
    y_neg = torch.empty(N, dtype=torch.uint8, device="npu")
    builder_neg = ModelBuilder()
    builder_neg.make_ascendc_equal(x, SCALAR_NEG, y_neg)
    builder_neg.compile()
    resolved_neg = builder_neg.tiling_table()[0]
    assert resolved_neg.runtime.args["scalarValue"] == SCALAR_NEG
    assert resolved_neg.packed_args == struct.pack(
        "<4i", SCALAR_NEG, N, TILE_ROWS, TILECNT)
    builder_neg.run(device_id=device_id)
    torch.testing.assert_close((x == SCALAR_NEG).to(torch.uint8), y_neg,
                               atol=0, rtol=0)
    print(f"[PASS] ascendc_equal negative scalar ({N}, int32 == {SCALAR_NEG})")


if __name__ == "__main__":
    main()
