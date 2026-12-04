# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for swiglu_forward_2d: codegen
# (ascendc_swiglu_forward_2d_compute) + SwiGluForwardTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (tolerant vs fp32 silu*up reference).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_swiglu_forward_2d

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_swiglu_forward_2d.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("rowLen", "colLen", "TILE_ROWS", "colLenPerTile", "tileNumPerLine", "basicRowLen:u16", "basicColLen:u16", "dataType:u16", ":pad2"))
    assert spec.contract.packed_size == 28
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_swiglu_forward_2d_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def run_case(M, N2, device_id):
    x = torch.randn(M, N2, dtype=torch.bfloat16, device="npu")
    group_list = torch.zeros(1, dtype=torch.int32, device="npu")  # unused
    out = torch.full((M, N2 // 2), float("nan"), dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_swiglu_forward_2d(x, group_list, out)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == M
    assert resolved.tile_geometry["TILE_ROWS"] == 1
    assert (args["rowLen"], args["colLen"]) == (M, N2 // 2)
    assert args["TILE_ROWS"] == 1
    assert args["dataType"] == 1  # BF16
    assert args["basicColLen"] > 0
    assert len(resolved.packed_args) == 28
    from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
        load_op_tiling_ext, make_ctx,
    )
    td, tiles = load_op_tiling_ext("swiglu_forward_2d").swiglu_forward_2d_tiling(
        make_ctx("swiglu_forward_2d", [x, group_list], [out]))
    assert tiles[0]["sizes"] == [1, N2 // 2]
    assert resolved.packed_args == td.pack()
    print("[OK] ascendc_swiglu_forward_2d codegen+tiling_data registered")

    builder.run(device_id=device_id)
    g, u = x[:, :N2 // 2].float(), x[:, N2 // 2:].float()
    ref = (g * torch.sigmoid(g) * u).to(torch.bfloat16)
    torch.testing.assert_close(ref, out, atol=2e-2, rtol=2e-2)
    print(f"[PASS] ascendc_swiglu_forward_2d ({M}x{N2} -> {M}x{N2 // 2})")


def main():
    device_id = 0
    torch.npu.set_device(device_id)
    check_tiling_unit()
    for M, N2 in ((1, 24576), (8, 24576), (7, 1024), (128, 1024)):
        run_case(M, N2, device_id)


if __name__ == "__main__":
    main()
