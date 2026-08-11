# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Megakernel test: aicore.cpp logic ported to customOps.
#
#
# Run: python -m triton_dist.mega_kernel_ascend.test.test_add

import os
import torch
import triton
import triton.language as tl

from triton_dist.mega_kernel_ascend.kernels.elementwise import add_compute
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


@triton.jit
def mega_add_kernel(op_id, ios, args, tileid, tilecnt):
    """Dispatch function. op_id from ring buffer → runtime if/elif.
    ModelBuilder.compile() generates the full megakernel from this via code-gen.
    """
    if op_id == 0:
        add_compute(ios, args, tileid, tilecnt)


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(0)

    M, N = 128, 256
    numel = M * N

    lhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_add(mega_add_kernel, lhs, rhs, out, block=256)
    builder.compile()
    builder.run()

    expected = lhs + rhs
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
    print(f"[OK] megakernel add with customOp loop passed ({M}x{N}, bf16)")


if __name__ == "__main__":
    main()
