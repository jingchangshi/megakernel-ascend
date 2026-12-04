# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for zeros_like: codegen
# (ascendc_zeros_like_compute) + ZerosLikeTilingData packing, then an NPU
# fill check. BF16 keeps its logical row geometry; the tiler counts INT32 words.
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


def run_case(M, N, dtype, device_id):
    TILECNT = min(M, 24)
    TILE_ROWS = (M + TILECNT - 1) // TILECNT
    inner = N // 2 if dtype == torch.bfloat16 else N
    x = torch.full((M, N), 3, dtype=dtype, device="npu")
    # Guard rows detect a BF16 word-count error without an out-of-bounds write.
    storage = torch.full((M + 2, N), -1, dtype=dtype, device="npu")
    y = storage[1:-1]

    builder = ModelBuilder()
    if dtype == torch.bfloat16:
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import (
            ReferenceModelBuilder,
        )
        builder = ReferenceModelBuilder()
        assert builder.make_zeros_like(x, y) is y
        task = builder._op_table[0]
        assert task.io_tensors[0][0] is x and task.io_tensors[1][0] is y
    else:
        builder.make_ascendc_zeros_like(x, y)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert (args["numElement"], args["rows"], args["inner"],
            args["TILE_ROWS"], args["numCore"]) == (
        M * inner, M, inner, TILE_ROWS, TILECNT)
    assert resolved.packed_args == struct.pack(
        "<5i", M * inner, M, inner, TILE_ROWS, TILECNT)
    print("[OK] ascendc_zeros_like codegen+tiling_data registered")

    builder.run(device_id=device_id)
    torch.testing.assert_close(torch.zeros_like(y), y, atol=0, rtol=0)
    assert torch.all(storage[[0, -1]] == -1)
    assert torch.all(x == 3)
    print(f"[PASS] ascendc_zeros_like ({M}x{N}, {dtype}, tiles={TILECNT})")


def main():
    device_id = 0
    torch.npu.set_device(device_id)
    check_tiling_unit()
    for M, N, dtype in ((128, 256, torch.int32), (8, 6144, torch.bfloat16),
                        (1, 6144, torch.bfloat16), (7, 1024, torch.bfloat16)):
        run_case(M, N, dtype, device_id)


if __name__ == "__main__":
    main()
