# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for concat_d (2-D schema): codegen
# (ascendc_concat_d_compute) + ConcatOpTilingData packing, then NPU
# numerical checks (exact byte concat vs torch.cat).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_concat_d

import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_concat_d.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("totalRows", "x1Col", "x2Col", "yCol", "TILE_ROWS"))
    assert spec.contract.packed_size == 20
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_concat_d_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, C1, C2 = 128, 256, 512
    # Vendor geometry for totalRows=128: numCore = 24 -> blockRows = 6;
    # the struct has no core member, so tilecnt = ceil(128/6) = 22.
    TILE_ROWS, TILECNT = 6, 22
    x1 = torch.randn(M, C1, device="npu").to(torch.bfloat16)
    x2 = torch.randn(M, C2, device="npu").to(torch.bfloat16)
    y = torch.empty(M, C1 + C2, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_concat_d(x1, x2, y)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert (args["totalRows"], args["x1Col"], args["x2Col"], args["yCol"],
            args["TILE_ROWS"]) == (M, C1, C2, C1 + C2, TILE_ROWS)
    assert resolved.packed_args == struct.pack(
        "<5i", M, C1, C2, C1 + C2, TILE_ROWS)
    print("[OK] ascendc_concat_d codegen+tiling_data registered")

    builder.run(device_id=device_id)
    torch.testing.assert_close(torch.cat([x1, x2], dim=1), y, atol=0, rtol=0)
    print(f"[PASS] ascendc_concat_d ({M}x{C1} + {M}x{C2}, bf16)")


if __name__ == "__main__":
    main()
