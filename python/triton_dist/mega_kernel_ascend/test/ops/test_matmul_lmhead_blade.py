# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# End-to-end NPU test: ModelBuilder.make_matmul_lmhead -> compile -> run, assert vs torch.
# Run: python test_matmul_lmhead.py

import os

import torch
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"

    device_id = 1
    torch.npu.set_device(device_id)
    print("torch.npu.set_device: success")

    dtype = torch.bfloat16
    M, K, N = 128, 256, 256

    print(f"Testing matmul_lmhead: M={M}, K={K}, N={N}")

    a = torch.randn(M, K, dtype=dtype, device="npu")
    b = torch.randn(K, N, dtype=dtype, device="npu")
    output = torch.empty(M, N, dtype=dtype, device="npu")

    builder = ModelBuilder()
    print("ModelBuilder: success")

    builder.make_matmul_lmhead(a, b, output)
    print("make_matmul_lmhead: success")

    builder.compile()
    print("compile: success")
    assert "if op_id == 0:" in builder._dsl_src
    print(builder._dsl_src)

    builder.run(device_id=device_id)
    print("run: success")

    output_ref = torch.matmul(a, b)
    torch.testing.assert_close(output_ref, output, atol=0, rtol=0)
    print(f"[PASS] add precision check passed ({M}x{N}, bf16)")
        
if __name__ == "__main__":
    main()