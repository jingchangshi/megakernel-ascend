# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Automatic-tiling counterpart of test_matmul_colmajor_blade.py.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_colmajor_blade_auto

import os

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_matmul_colmajor_blade import (
    K, M, N,
)


HARDWARE = "950"


def _is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    a = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(N, K, dtype=torch.bfloat16, device="npu")
    output = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )
    builder.make_matmul_colmajor(a, weight, output)
    src, op_src = compile_exported(builder)

    resolved = builder.tiling_table()[0]
    block = resolved.inner_block
    assert "matmul_colmajor_compute(ios, args, tileid, tilecnt," in op_src
    assert "linear_compute(" not in op_src
    assert all(_is_pow2(block[name]) for name in (
        "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"))
    assert resolved.tilecnt == cdiv(M, resolved.tile_geometry["TILE_M"]) * cdiv(
        N, resolved.tile_geometry["TILE_N"])
    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.rationale
    assert decision.hardware_source == "pinned"

    builder.run(device_id=device_id)
    builder.finalize()
    torch.testing.assert_close(torch.matmul(a, weight.t()), output,
                               atol=2e-2, rtol=2e-2)
    print("[PASS] matmul_colmajor automatic tiling numerical check passed")


if __name__ == "__main__":
    main()
