# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_add_rms_norm -> codegen -> add_rms_norm_compute.
# Tensors are auto-declared by ModelBuilder; no declare_tensor needed.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_add_rms_norm_blade

import os

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    M, N = 128, 256
    BLOCK_M, BLOCK_N  = 32, 256

    x1 = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    x2 = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    gamma = torch.randn(N, dtype=torch.bfloat16, device="npu")
    y = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    x = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    rstd = torch.empty(M, 1, dtype=torch.float32, device="npu")

    builder = ModelBuilder()
    builder.make_add_rms_norm(x1, x2, gamma, y, x, rstd, rms_eps=1e-6, block_m=BLOCK_M, block_n=BLOCK_N)
    builder.compile()
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in builder._dsl_src
    assert (
        f"add_rms_norm_compute(ios, args, tileid, tilecnt, M={M}, N={N}, BLOCK_ROWS={(M + 23) // 24}, BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N}, EPSILON={1e-6})"
        in builder._dsl_src
    )
    assert "if op_id == 0:" in builder._dsl_src

    print(f"[OK] megakernel add_rms_norm codegen registered add_rms_norm_compute ({M}x{N}, bf16)")
    print(builder._dsl_src)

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
