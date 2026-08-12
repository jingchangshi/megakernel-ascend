# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: declare_tensor + make_add -> codegen
# (op_id if/elif -> add_compute).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_add_blade

import os

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(0)

    M, N = 128, 256

    lhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.declare_tensor(lhs, "lhs", pool_hint=int(MemoryPool.Recyclable), external_addr=0)
    builder.declare_tensor(rhs, "rhs", pool_hint=int(MemoryPool.Persistent), external_addr=0)
    builder.declare_tensor(out, "out", pool_hint=int(MemoryPool.Recyclable), external_addr=0)
    builder.make_add(lhs, rhs, out, block=256)
    src = builder.compile()
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "add_compute(ios, args, tileid, tilecnt)" in src
    assert "if op_id == 0:" in src
    builder.run()

    # Numerical check requires blade launch in run(); keep shape wiring smoke for now.
    print(f"[OK] megakernel add codegen registered add_compute ({M}x{N}, bf16)")
    print(src)


if __name__ == "__main__":
    main()
