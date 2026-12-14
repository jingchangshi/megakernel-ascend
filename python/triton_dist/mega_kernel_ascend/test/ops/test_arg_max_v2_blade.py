# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_arg_max_v2_blade
# CONDITION: ASCEND

import os
import struct
import torch
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingRequest


BLOCK_M, BLOCK_N = 1, 16384
BATCH, VOCAB_SIZE = 13, 2 * BLOCK_N + 1
ROW_TILES = (1, 4, 7, 12)


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Validate generated dispatch and the packed row-tiling ABI."""
    if op_src is None:
        op_src = src
    assert "arg_max_v2_compute(ios, args, tileid, tilecnt" in op_src
    assert f"BLOCK_N={BLOCK_N}" in op_src
    assert f"BLOCK_M={BLOCK_M}" in op_src
    assert "VOCAB_SIZE=" not in op_src
    assert "if dispatch_type == 0:" in src

    for resolved in builder.tiling_table().values():
        assert resolved.inner_block == {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N}
        tile_rows = resolved.tile_geometry["TILE_ROWS"]
        assert tile_rows in ROW_TILES
        assert resolved.tilecnt == (BATCH + tile_rows - 1) // tile_rows
        assert struct.unpack("<3i", resolved.packed_args) == (
            BATCH, VOCAB_SIZE, tile_rows
        )


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    empty_logits = torch.empty(
        BATCH, 0, dtype=torch.float32, device="npu")
    try:
        ModelBuilder().make_arg_max_v2(
            empty_logits,
            torch.empty(1, dtype=torch.uint8, device="npu"),
            torch.empty(BATCH, dtype=torch.int32, device="npu"),
        )
    except ValueError as exc:
        assert "non-empty vocabulary" in str(exc)
    else:
        raise AssertionError("make_arg_max_v2 must reject an empty vocabulary")

    cases = []
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        logits = torch.randn(BATCH, VOCAB_SIZE, dtype=dtype, device="npu")
        logits[:, 17] = 100
        logits[:, 3073] = 100
        logits[0, :] = -float("inf")
        logits[1, :] = 0
        logits[2, -1] = 200
        logits[3, 256] = 200
        logits[4, 255:257] = 200
        # The earlier maximum can be in a higher SIMD lane than the later one.
        logits[5, BLOCK_N - 1:BLOCK_N + 1] = 200
        logits[6, 17 + BLOCK_N] = 100
        logits[7, :] = -float("inf")
        logits[7, -1] = -1
        logits[8, 2 * BLOCK_N - 1:] = 200
        workspace = torch.empty(1, dtype=torch.uint8, device="npu")
        for tile_rows in ROW_TILES:
            token_ids = torch.full((BATCH,), -1, dtype=torch.int32, device="npu")
            cases.append((logits, workspace, token_ids, tile_rows))

    builder = ModelBuilder()
    for logits, workspace, token_ids, tile_rows in cases:
        builder.make_arg_max_v2(
            logits, workspace, token_ids,
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": tile_rows}))
    _, op_src = compile_exported(builder)
    check_codegen(builder, builder._dsl_src, op_src=op_src)
    builder.run(device_id=device_id)
    for logits, _, token_ids, _ in cases:
        expected = torch.argmax(logits, dim=-1).to(torch.int32)
        torch.testing.assert_close(token_ids, expected, atol=0, rtol=0)
        assert torch.all(token_ids[9:] == 17)
    print(f"[PASS] arg_max_v2 precision check passed ({BATCH}x{VOCAB_SIZE}, 3 dtypes)")


if __name__ == "__main__":
    main()
