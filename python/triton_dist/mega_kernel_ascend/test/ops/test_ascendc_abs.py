# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for abs: codegen
# (ascendc_abs_compute) + AbsTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (exact vs torch.abs).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_abs

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_abs.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("totalRows", "rowSize", "TILE_ROWS", "dtypeSize", "dtypeKey"))
    assert spec.contract.packed_size == 20
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_abs_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N = 128, 256
    # Vendor geometry for M=128: numCore = min(128, 24) -> blockRows = 6,
    # tilecnt = ceil(128 / 6) = 22. Vendor abs supports I32/F32 only; the
    # model's real use (glm5_2_layer.py:310) is the int32 expanded_row_idx.
    TILE_ROWS, TILECNT, DTYPE_KEY = 6, 22, 1
    x = torch.randint(-2**31, 2**31 - 1, (M, N), dtype=torch.int32,
                      device="npu")
    out = torch.empty_like(x)

    builder = ModelBuilder()
    builder.make_ascendc_abs(x, out)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert (args["totalRows"], args["rowSize"], args["TILE_ROWS"],
            args["dtypeSize"], args["dtypeKey"]) == (M, N, TILE_ROWS, 4,
                                                     DTYPE_KEY)
    assert resolved.packed_args == struct.pack(
        "<5i", M, N, TILE_ROWS, 4, DTYPE_KEY)
    print("[OK] ascendc_abs codegen+tiling_data registered")

    builder.run(device_id=device_id)
    torch.testing.assert_close(x.abs(), out, atol=0, rtol=0)
    print(f"[PASS] ascendc_abs ({M}x{N}, int32)")


if __name__ == "__main__":
    main()
