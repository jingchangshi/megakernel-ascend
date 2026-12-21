# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_add_rms_norm -> auto tiling -> codegen.
# The static counterpart is test_add_rms_norm_blade.py.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_add_rms_norm_blade_auto

import os

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops import test_add_rms_norm_blade
from triton_dist.mega_kernel_ascend.test.ops.test_add_rms_norm_blade import (
    BLOCK_N,
    M,
    N,
)


# Pinned so the device-free build path is deterministic.
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def _is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert auto's resolved row and column blocks without an NPU."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    block_n = resolved.inner_block["BLOCK_N"]

    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert (
        f"add_rms_norm_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M=32, BLOCK_N={BLOCK_N}, EPSILON={1e-6}, REDUCTION_MODE=0, "
        f"RESIDENT_GROUPS=0)"
    ) in op_src

    assert 0 < tile_rows <= M
    assert _is_pow2(block_n)
    assert block_n <= 1 << (N - 1).bit_length()
    assert resolved.inner_block == {"BLOCK_M": 32, "BLOCK_N": BLOCK_N}
    assert resolved.tilecnt == cdiv(M, tile_rows)
    assert (resolved.tilecnt - 1) * tile_rows < M

    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional", decision.origin
    assert decision.candidate_count > 1, decision.candidate_count
    assert decision.rationale
    assert decision.hardware_source == "pinned", decision.hardware_source

    # Auto must explore a finer row split than the pinned smoke test.
    assert resolved.tilecnt > test_add_rms_norm_blade.TILECNT, (
        f"auto chose {resolved.tilecnt} tiles, no better than the static "
        f"{test_add_rms_norm_blade.TILECNT} "
        f"(TILE_ROWS={test_add_rms_norm_blade.TILE_ROWS})")


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    x1 = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    x2 = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    gamma = torch.randn(N, dtype=torch.bfloat16, device="npu")
    y = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    x = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    rstd = torch.empty(M, 1, dtype=torch.float32, device="npu")

    builder = make_builder()
    builder.make_add_rms_norm(x1, x2, gamma, y, x, rstd, rms_eps=1e-6)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    resolved = builder.tiling_table()[0]
    print(f"[OK] megakernel add_rms_norm auto tiling chose "
          f"TILE_ROWS={resolved.tile_geometry['TILE_ROWS']}, "
          f"BLOCK_N={resolved.inner_block['BLOCK_N']} -> "
          f"{resolved.tilecnt} tiles ({M}x{N}, bf16)")
    print(src)

    builder.run(device_id=device_id)
    builder.finalize()

    x_fp32 = x1.float() + x2.float()
    x_ref = x_fp32.to(torch.bfloat16)
    mean_sq = (x_fp32 ** 2).mean(dim=-1, keepdim=True)
    rstd_ref = 1.0 / torch.sqrt(mean_sq + 1e-6)
    y_ref = (x_fp32 * rstd_ref * gamma.float().unsqueeze(0)).to(torch.bfloat16)
    torch.testing.assert_close(x_ref, x, atol=0, rtol=0)
    torch.testing.assert_close(rstd_ref, rstd, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_ref, y, atol=1e-2, rtol=1e-2)
    print("[OK] megakernel add_rms_norm auto numerical check passed")


if __name__ == "__main__":
    main()
