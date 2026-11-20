# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for zeros_like: codegen
# (ascendc_zeros_like_compute) + ZerosLikeTilingData packing, then an NPU
# fill check. INT32 only -- the vendor kernel's byte math is sizeof(int32).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_zeros_like

import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_zeros_like.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("numElement", "rows", "inner", "TILE_ROWS", "numCore"))
    assert spec.contract.packed_size == 20
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_zeros_like_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N = 128, 256
    # Vendor geometry for M=128: numCore = min(128, 24) = 24 ->
    # blockRows = ceil(128 / 24) = 6, tilecnt = 24.
    TILE_ROWS, TILECNT = 6, 24
    x = torch.randint(-100, 100, (M, N), dtype=torch.int32, device="npu")
    y = torch.full((M, N), -1, dtype=torch.int32, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_zeros_like(x, y)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert (args["numElement"], args["rows"], args["inner"],
            args["TILE_ROWS"], args["numCore"]) == (
        M * N, M, N, TILE_ROWS, TILECNT)
    assert resolved.packed_args == struct.pack(
        "<5i", M * N, M, N, TILE_ROWS, TILECNT)
    print("[OK] ascendc_zeros_like codegen+tiling_data registered")

    builder.run(device_id=device_id)
    torch.testing.assert_close(torch.zeros_like(y), y, atol=0, rtol=0)
    print(f"[PASS] ascendc_zeros_like ({M}x{N}, int32)")


if __name__ == "__main__":
    main()
