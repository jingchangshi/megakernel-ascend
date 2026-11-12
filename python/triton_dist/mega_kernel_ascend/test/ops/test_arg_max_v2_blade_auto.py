# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_arg_max_v2_blade_auto
# CONDITION: ASCEND

import os
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)


BATCH, VOCAB_SIZE = 53, 257
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    if op_src is None:
        op_src = src
    assert "arg_max_v2_compute(ios, args, tileid, tilecnt" in op_src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert resolved.inner_block == {"BLOCK_M": 4, "BLOCK_N": 256}
    assert 0 < tile_rows <= BATCH
    assert resolved.tilecnt == cdiv(BATCH, tile_rows)
    assert struct.unpack("<3i", resolved.packed_args) == (
        BATCH, VOCAB_SIZE, tile_rows)
    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.hardware_source == "pinned"


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    logits = torch.randn(BATCH, VOCAB_SIZE, dtype=torch.float32, device="npu")
    logits[:, 17] = 100
    workspace = torch.empty(1, dtype=torch.uint8, device="npu")
    token_ids = torch.empty(BATCH, dtype=torch.int32, device="npu")

    builder = make_builder()
    builder.make_arg_max_v2(logits, workspace, token_ids)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)
    builder.run(device_id=device_id)
    builder.finalize()

    torch.testing.assert_close(
        token_ids, torch.argmax(logits, dim=-1).to(torch.int32), atol=0, rtol=0)


if __name__ == "__main__":
    main()
