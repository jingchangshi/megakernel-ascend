# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_add -> codegen (op_id if/elif -> add_compute).
# Tensors are auto-declared by ModelBuilder; no declare_tensor needed.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_add_blade

import os

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    M, N = 128, 256

    lhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_add(lhs, rhs, out)
    builder.compile()
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in builder._dsl_src
    assert f"add_compute(ios, args, tileid, tilecnt, M={M}, N={N}, BLOCK_ROWS={(M+23)//24}, BLOCK_M=32, BLOCK_N=256)" in builder._dsl_src
    assert "if op_id == 0:" in builder._dsl_src

    # Numerical check requires blade launch in run(); keep shape wiring smoke for now.
    print(f"[OK] megakernel add codegen registered add_compute ({M}x{N}, bf16)")
    print(builder._dsl_src)

    builder.run(device_id=device_id)

    # torch reference
    add_out_ref = lhs + rhs
    torch.testing.assert_close(add_out_ref, out, atol=0, rtol=0)



if __name__ == "__main__":
    main()
