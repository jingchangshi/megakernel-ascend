# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""LayerNorm NPU checks with automatic tiling by default."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_layer_norm_v4_blade

import argparse
import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)

# name: (rows, columns, input dtype, gamma/beta dtype)
CASES = {
    "mixed": (8, 128, torch.bfloat16, torch.float32),
    "bf16-midpoint": (1, 128, torch.bfloat16, torch.float32),
    "prefill": (120, 128, torch.bfloat16, torch.float32),
    "row-batch-tail": (4097, 128, torch.bfloat16, torch.float32),
    "fp32-tail": (10, 513, torch.float32, torch.float32),
    "bf16": (8, 128, torch.bfloat16, torch.bfloat16),
}


def _midpoint_input():
    # Preserve the BF16 bits of the Indexer LayerNorm row that exposed the
    # rounding difference in the GLM5.2 long-KV regression.
    bits = [
        0x4007, 0x3ff4, 0x3fb9, 0xbe4d, 0x3f12, 0x3f62, 0xbf8e, 0xbddb,
        0x3f5a, 0xbf9f, 0x4022, 0xbdd9, 0xc04b, 0x4025, 0xc096, 0x3ef1,
        0x3fc6, 0x403d, 0xbefb, 0x3f71, 0x3ffb, 0x3fec, 0xbef0, 0xbdd2,
        0x4038, 0x401c, 0x3fc8, 0x3f89, 0x3f34, 0xbec9, 0xbf0c, 0x3f2b,
        0x3f8b, 0x3f92, 0x400e, 0xbf06, 0x3f0a, 0xbe8c, 0x3f29, 0x3ec1,
        0xbf84, 0x400d, 0x3f1b, 0xbf88, 0xbfd9, 0x3fe6, 0xc02f, 0x3f0e,
        0xbefe, 0xbff3, 0xbf69, 0xbfd4, 0x3fae, 0x3f24, 0xbfeb, 0x3fcc,
        0x3ee7, 0xbfa2, 0x3f47, 0x3fe8, 0x3ea6, 0x3f17, 0x3ebe, 0x3fe8,
        0xbfd4, 0x4001, 0xc01d, 0x405b, 0x3f2f, 0x3eab, 0xbe06, 0x407a,
        0x3f92, 0xbfcf, 0x3f8a, 0x3e2d, 0xbf65, 0xbdf6, 0xbfa4, 0xbca6,
        0x3f5f, 0xc075, 0x3da4, 0x3fa1, 0xbf6d, 0x3fc3, 0x3fa5, 0x400e,
        0xbea8, 0xbe9c, 0x3fb4, 0xbf4b, 0xbe01, 0xc02a, 0xc009, 0x3ee0,
        0x3f81, 0xbf98, 0xc012, 0x3edf, 0xc038, 0x3f40, 0xbddc, 0x4011,
        0x3fd6, 0x3f91, 0x3f69, 0xbd98, 0x3f49, 0x4042, 0xbfa4, 0xc024,
        0x401d, 0xbf9a, 0xbf25, 0x3f8c, 0xbf62, 0xbf91, 0xbce3, 0xbd75,
        0x3f15, 0xbf63, 0x3f9e, 0xbed4, 0xbf37, 0xbfbc, 0x3fcd, 0xbf4c,
    ]
    return torch.tensor(bits, dtype=torch.uint16).view(torch.bfloat16).unsqueeze(0)


def run_case(case="mixed", device_id=0, *, use_auto_config=True):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    torch.manual_seed(0)
    device = f"npu:{device_id}"
    m, n, dtype, affine_dtype = CASES[case]
    epsilon = 1e-5

    # 1. Prepare inputs on the CPU, then copy them to the NPU.
    if case == "bf16-midpoint":
        x_cpu = _midpoint_input()
        gamma_cpu = torch.ones(n, dtype=affine_dtype)
        beta_cpu = torch.zeros(n, dtype=affine_dtype)
    else:
        x_cpu = torch.randn(m, n).to(dtype)
        gamma_cpu = torch.randn(n).to(affine_dtype)
        beta_cpu = torch.randn(n).to(affine_dtype)
    x = x_cpu.to(device)
    normalized_shape = torch.tensor([n], dtype=torch.int64, device=device)
    gamma = gamma_cpu.to(device)
    beta = beta_cpu.to(device)
    # default init
    y = torch.full_like(x, float("nan"))
    mean = torch.full((m, 1), float("nan"), dtype=torch.float32, device=device)
    rstd = torch.full_like(mean, float("nan"))

    # 2. Golden ref
    xf = x_cpu.double()
    mean_ref = xf.mean(dim=-1, keepdim=True)
    centered = xf - mean_ref
    variance_ref = centered.square().mean(dim=-1, keepdim=True)
    rstd_ref = (variance_ref + epsilon).rsqrt()
    y_ref = (centered * rstd_ref * gamma_cpu.double() + beta_cpu.double()).to(dtype)

    # 3. Register one LayerNorm op, compile the graph, and run it.
    if use_auto_config:
        builder = ModelBuilder(
            tiling_options=TilingOptions(prune=True),
            hardware=HardwareProfile.pinned("950"),
        )
    else:
        builder = ModelBuilder()
    # Leave TILE_ROWS unset so automatic tiling can choose it.
    tiling_fields = {} if use_auto_config else {"TILE_ROWS": 8}
    try:
        op_id = builder.make_layer_norm_v4(
            x,
            normalized_shape,
            gamma,
            beta,
            y,
            mean,
            rstd,
            epsilon=epsilon,
            **tiling_fields,
        )
        resolved = builder.tiling_table()[op_id]
        if use_auto_config:
            decision = builder.tiling_report()[op_id]
            print(f"[AUTO] considered {decision.candidate_count} candidates")
        tile_rows = resolved.tile_geometry["TILE_ROWS"]
        print(f"[TILING] TILE_ROWS={tile_rows}, tasks={resolved.tilecnt}")
        compile_exported(builder)
        # Blade launches on its own stream; finish input preparation first.
        torch.npu.synchronize()
        builder.run(device_id=device_id)

        # 4. Compare all three outputs. Tolerances match the original tests.
        y_tol = 2e-2 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(y.cpu(), y_ref, rtol=y_tol, atol=y_tol)
        torch.testing.assert_close(mean.cpu(), mean_ref.float(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(rstd.cpu(), rstd_ref.float(), rtol=1e-4, atol=1e-5)
        if case == "bf16-midpoint":
            torch.testing.assert_close(rstd.cpu()[0, 0], torch.tensor(0.6509809494018555), atol=0, rtol=0)
            torch.testing.assert_close(y.cpu()[0, 108], torch.tensor(0.369140625, dtype=dtype), atol=0, rtol=0)
        print(f"[PASS] {case}: {m}x{n}, y/mean/rstd match the CPU reference")
    finally:
        builder.finalize()


def main(use_auto_config=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), default="mixed")
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()
    run_case(
        options.case,
        options.device,
        use_auto_config=use_auto_config,
    )


if __name__ == "__main__":
    main()
