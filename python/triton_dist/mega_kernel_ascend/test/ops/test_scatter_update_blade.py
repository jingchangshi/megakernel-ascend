# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_scatter_update -> static tiling -> codegen.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_scatter_update_blade
# CONDITION: ASCEND

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N, K = 543104, 128, 8
TILE_ROWS = 2
TILECNT = (K + TILE_ROWS - 1) // TILE_ROWS


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Check the call and update-row tiling without requiring an NPU."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert (
        "scatter_update_compute(ios, args, tileid, tilecnt, "
        "BLOCK_M=8, BLOCK_N=128, DATA_DTYPE=tl.bfloat16, "
        "INDEX_DTYPE=tl.int32)"
    ) in op_src
    assert "if dispatch_type == 0:" in src
    assert resolved.inner_block == {"BLOCK_M": 8, "BLOCK_N": 128}
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert struct.unpack("<3i", resolved.packed_args) == (K, N, TILE_ROWS)


def test_codegen_cpu():
    """Check registration, in-place IO, and packed tiling without a device."""
    data = torch.empty(32, N, dtype=torch.bfloat16)
    indices = torch.empty(K, 1, dtype=torch.int32)
    updates = torch.empty(K, N, dtype=torch.bfloat16)
    builder = ModelBuilder()
    builder.make_scatter_update(data, indices, updates, TILE_ROWS=TILE_ROWS)
    src = builder._code_generator.generate_code(builder._op_table)
    check_codegen(builder, src)
    assert builder._op_table[0].io_tensors == [[data, indices, updates], [data]]


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    data = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    data_before = data.clone()
    indices = torch.tensor([[0], [3], [127], [4096], [65535],
                            [131072], [400000], [M - 1]],
                           dtype=torch.int32, device="npu")
    updates = torch.randn(K, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_scatter_update(data, indices, updates, TILE_ROWS=TILE_ROWS)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)
    builder.run(device_id=device_id)

    ref = data_before.clone()
    ref[indices[:, 0].long(), :] = updates
    torch.testing.assert_close(data, ref, atol=0, rtol=0)
    print(f"[PASS] scatter_update in-place rows ({M}x{N}, K={K}, bf16)")


if __name__ == "__main__":
    main()
