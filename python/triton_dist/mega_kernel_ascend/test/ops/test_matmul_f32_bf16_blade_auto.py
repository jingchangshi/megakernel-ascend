# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Analytical auto-tiling smoke for BF16-input/FP32-output NK matmul."""

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_matmul_f32_bf16_blade import (
    K, M, N,
)


def main() -> None:
    """Select analytically, compile, launch, and compare the result."""
    device_id = 0
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    torch.manual_seed(20260930)
    a = torch.randn((M, K), dtype=torch.bfloat16, device=device)
    b = torch.randn((N, K), dtype=torch.bfloat16, device=device)
    expected = a.float() @ b.float().T
    output = torch.empty((M, N), dtype=torch.float32, device=device)

    builder = ModelBuilder(
        platform="950",
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned("950"),
    )
    builder.make_matmul_f32_bf16(a, b, output)
    src, op_src = compile_exported(builder)
    resolved = builder.tiling_table()[0]
    decision = builder.tiling_report()[0]
    block = resolved.inner_block
    tile = resolved.tile_geometry
    assert "matmul_f32_bf16_compute(ios, args, tileid, tilecnt," in op_src
    assert f"K={K})" in op_src
    assert f"BLOCK_SIZE_M={block['BLOCK_SIZE_M']}" in op_src
    assert f"BLOCK_SIZE_N={block['BLOCK_SIZE_N']}" in op_src
    assert f"BLOCK_SIZE_K={block['BLOCK_SIZE_K']}" in op_src
    assert tile["TILE_M"] % block["BLOCK_SIZE_M"] == 0
    assert tile["TILE_N"] % block["BLOCK_SIZE_N"] == 0
    assert resolved.tilecnt == cdiv(M, tile["TILE_M"]) * cdiv(N, tile["TILE_N"])
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.rationale
    print(
        f"[AUTO] matmul_f32_bf16 selection={resolved.selection} "
        f"tiles={resolved.tilecnt} candidates={decision.candidate_count} "
        f"rejected={dict(decision.rejected_reasons)} "
        f"rationale={decision.rationale}", flush=True)
    try:
        builder.run(device_id=device_id)
        torch.testing.assert_close(
            output, expected, atol=0.125, rtol=0.125, equal_nan=True)
    finally:
        builder.finalize()
    print("[PASS] matmul_f32_bf16 analytical auto tiling", flush=True)


if __name__ == "__main__":
    main()
