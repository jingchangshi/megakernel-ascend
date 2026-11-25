# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_matmul -> automatic tiling -> codegen.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_blade_auto

import os

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_matmul_blade import M, K, N


HARDWARE = "950"


def _is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def make_builder() -> ModelBuilder:
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    block_m = resolved.inner_block["BLOCK_SIZE_M"]
    block_n = resolved.inner_block["BLOCK_SIZE_N"]
    block_k = resolved.inner_block["BLOCK_SIZE_K"]
    tile_m = resolved.tile_geometry["TILE_M"]
    tile_n = resolved.tile_geometry["TILE_N"]

    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "matmul_compute(ios, args, tileid, tilecnt," in op_src
    assert f"BLOCK_SIZE_M={block_m}" in op_src
    assert f"BLOCK_SIZE_N={block_n}" in op_src
    assert f"BLOCK_SIZE_K={block_k}" in op_src
    assert "if dispatch_type == 0:" in src

    assert all(_is_pow2(value) for value in (block_m, block_n, block_k))
    assert resolved.tilecnt == cdiv(M, tile_m) * cdiv(N, tile_n)

    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional", decision.origin
    assert decision.candidate_count > 1, decision.candidate_count
    assert decision.rationale
    assert decision.hardware_source == "pinned", decision.hardware_source


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    a = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    b = torch.randn(K, N, dtype=torch.bfloat16, device="npu")
    output = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = make_builder()
    builder.make_matmul(a, b, output)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    resolved = builder.tiling_table()[0]
    print(f"[OK] matmul auto tiling chose {resolved.selection} -> "
          f"{resolved.tilecnt} tiles")
    print(src)

    builder.run(device_id=device_id)
    builder.finalize()

    torch.testing.assert_close(torch.matmul(a, b), output, atol=0, rtol=0)
    print("[OK] matmul auto numerical check passed")


if __name__ == "__main__":
    main()
