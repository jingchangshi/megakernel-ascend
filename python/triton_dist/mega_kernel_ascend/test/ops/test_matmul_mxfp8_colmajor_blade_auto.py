# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Analytical auto-tiling NPU smoke for model-side MXFP8 weight."""

import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_matmul_mxfp8_colmajor_blade import (
    K,
    M,
    N,
    _inputs,
)


def check_auto(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Check analytical selection and the direct-model-layout specialization."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    decision = builder.tiling_report()[0]
    block_m = resolved.inner_block["BLOCK_SIZE_M"]
    block_n = resolved.inner_block["BLOCK_SIZE_N"]
    block_k = resolved.inner_block["BLOCK_SIZE_K"]
    tile_m = resolved.tile_geometry["TILE_M"]
    tile_n = resolved.tile_geometry["TILE_N"]
    assert "matmul_mxfp8_colmajor_compute(ios, args, tileid, tilecnt," in op_src
    assert "WEIGHT_NK=" not in op_src
    assert "WEIGHT_NZ=" not in op_src
    assert "OUTPUT_BF16=True" in op_src
    assert f"BLOCK_SIZE_M={block_m}" in op_src
    assert f"BLOCK_SIZE_N={block_n}" in op_src
    assert f"BLOCK_SIZE_K={block_k}" in op_src
    assert tile_m % block_m == 0 and tile_n % block_n == 0
    assert cdiv(M, tile_m) > 1 and cdiv(N, tile_n) > 1
    assert resolved.tilecnt == cdiv(M, tile_m) * cdiv(N, tile_n)
    assert struct.unpack("<6i", resolved.packed_args) == (
        M, N, K, tile_m, tile_n, cdiv(N, tile_n))
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.rationale


def main() -> None:
    """Select analytically, compile, launch, and compare the model layout."""
    device_id = 0
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    a, weight, a_scale, weight_scale, expected = _inputs(device)
    output = torch.empty((M, N), dtype=torch.bfloat16, device=device)
    builder = ModelBuilder(
        platform="950",
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned("950"),
    )
    builder.make_matmul_mxfp8_colmajor(
        a, weight, a_scale, weight_scale, output)
    src, op_src = compile_exported(builder)
    check_auto(builder, src, op_src=op_src)
    resolved = builder.tiling_table()[0]
    decision = builder.tiling_report()[0]
    print(
        f"[AUTO] matmul_mxfp8_colmajor selection={resolved.selection} "
        f"tiles={resolved.tilecnt} candidates={decision.candidate_count} "
        f"rejected={dict(decision.rejected_reasons)} "
        f"rationale={decision.rationale}",
        flush=True,
    )
    try:
        builder.run(device_id=device_id)
        torch.testing.assert_close(
            output, expected, atol=0.125, rtol=0.125, equal_nan=True)
    finally:
        builder.finalize()
    print("[PASS] matmul_mxfp8_colmajor analytical auto tiling", flush=True)


if __name__ == "__main__":
    main()
