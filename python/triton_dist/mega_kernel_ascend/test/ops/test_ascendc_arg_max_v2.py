# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for arg_max_v2: codegen
# (ascendc_arg_max_v2_compute) + ArgMaxV2OpArgs packing (142 B, pragma
# pack(1)), then an NPU argmax check. Single task (realCoreNum = 1).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_arg_max_v2

import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_arg_max_v2.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("aSize:i64", "cutASize:u16", "rSize:i64",
                       "cutRSize:u16", "nextASize:i64", "cutNextASize:u16",
                       "realCoreNum:i64", "blkFactor:i64",
                       "blkTailFactor:i64", "tilingMode:i64", "aRaMode:i64",
                       "workspaceSize:i64", "TILE_ROWS:i64", "vocabSize:i64",
                       "dim:i64", "keepdim:i64", "strideBatch:i64",
                       "inputDtype:i64", "outputDtype:i64",
                       "elementSize:i64"))
    assert spec.contract.packed_size == 142
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_arg_max_v2_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    BATCH, VOCAB = 4, 1000
    # Vendor geometry: single task (realCoreNum = 1); blkFactor =
    # cutRSize = min(vocab, 16384); BF16 -> inputDtype 3, elementSize 2;
    # the memset-zeroed members (aSize/rSize/dim/... ) stay 0.
    TILECNT, BLK_FACTOR, IN_DTYPE, ELEM = 1, VOCAB, 3, 2
    x = torch.randn(BATCH, VOCAB, device="npu").to(torch.bfloat16)
    y = torch.full((BATCH,), -1, dtype=torch.int32, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_arg_max_v2(x, y)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tile_geometry == {"TILE_ROWS": BATCH}
    assert resolved.tilecnt == TILECNT
    assert (args["realCoreNum"], args["blkFactor"], args["TILE_ROWS"],
            args["vocabSize"], args["strideBatch"], args["inputDtype"],
            args["elementSize"]) == (TILECNT, BLK_FACTOR, BATCH, VOCAB,
                                     VOCAB, IN_DTYPE, ELEM)
    assert args["dim"] == 0 and args["keepdim"] == 0
    assert resolved.packed_args == struct.pack(
        "<qHqHqH14q",
        0, 0, 0, 0, 0, 0,          # aSize/cutASize/rSize/cutRSize/nextA/cutNext
        TILECNT, BLK_FACTOR, 0, 0, 0, 0,  # cores/blkFactor/tail/mode/aRa/ws
        BATCH, VOCAB, 0, 0,        # TILE_ROWS(batch)/vocab/dim/keepdim
        VOCAB, IN_DTYPE, 0, ELEM)  # stride/inputDtype/outputDtype/elementSize
    print("[OK] ascendc_arg_max_v2 codegen+tiling_data registered")

    builder.run(device_id=device_id)
    ref = x.argmax(dim=-1).to(torch.int32)
    torch.testing.assert_close(ref, y, atol=0, rtol=0)
    print(f"[PASS] ascendc_arg_max_v2 ({BATCH}x{VOCAB}, bf16)")


if __name__ == "__main__":
    main()
