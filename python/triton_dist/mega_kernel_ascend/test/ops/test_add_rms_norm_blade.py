# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_add_rms_norm -> static tiling -> codegen.
# Tensors are auto-declared by ModelBuilder; no declare_tensor needed.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_add_rms_norm_blade

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N = 128, 256
TILE_ROWS, BLOCK_N = 32, 128
TILECNT = (M + TILE_ROWS - 1) // TILE_ROWS


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert the static norm path without requiring an NPU."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert (
        f"add_rms_norm_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M=32, BLOCK_N={BLOCK_N}, EPSILON={1e-6}, REDUCTION_MODE=0, "
        f"RESIDENT_GROUPS=0)"
    ) in op_src
    assert resolved.inner_block == {"BLOCK_M": 32, "BLOCK_N": BLOCK_N}
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert struct.unpack("<3i", resolved.packed_args) == (M, N, TILE_ROWS)
    from triton_dist.mega_kernel_ascend.core.registry import registry
    assert registry.get_op_mapping("add_rms_norm").compiler_options == {
        "enable_fp_fusion": False,
    }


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

    builder = ModelBuilder()
    builder.make_add_rms_norm(
        x1, x2, gamma, y, x, rstd, rms_eps=1e-6,
        TILE_ROWS=TILE_ROWS, BLOCK_N=BLOCK_N)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    print(f"[OK] megakernel add_rms_norm codegen registered add_rms_norm_compute ({M}x{N}, bf16)")
    print(src)

    builder.run(device_id=device_id)


    x_fp32 = x1.float() + x2.float()
    x_ref = x_fp32.to(torch.bfloat16)
    mean_sq = (x_fp32 ** 2).mean(dim=-1, keepdim=True)
    rstd_ref = 1.0 / torch.sqrt(mean_sq + 1e-6)
    y_ref = (x_fp32 * rstd_ref * gamma.float().unsqueeze(0)).to(torch.bfloat16)


    torch.testing.assert_close(x_ref, x, atol=0, rtol=0)
    torch.testing.assert_close(rstd_ref, rstd, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_ref, y, atol=1e-2, rtol=1e-2)

    print(f"[OK] megakernel add_rms_norm codegen registered add_rms_norm_compute ({M}x{N}, bf16)")

if __name__ == "__main__":
    main()
