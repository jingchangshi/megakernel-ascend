# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_blade

import os

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tasks.linear import default_tiling_strategy


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    M, K, N = 128, 256, 256

    lhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(K, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_matmul(lhs, rhs, out)
    builder.compile()
    print(builder._dsl_src)

    _, _, tilesM, tilesN = default_tiling_strategy(M, N)
    block_dim = tilesM * tilesN
    print(f"[INFO] block_dim={block_dim} (tilesM={tilesM}, tilesN={tilesN})")
    builder.run(device_id=device_id, block_dim=block_dim)

    # torch reference
    out_ref = torch.matmul(lhs, rhs)
    torch.testing.assert_close(out_ref, out, atol=0, rtol=0)
    print(f"[PASS] add precision check passed ({M}x{N}, bf16)")



if __name__ == "__main__":
    main()
