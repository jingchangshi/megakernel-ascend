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
    "prefill": (120, 128, torch.bfloat16, torch.float32),
    "row-batch-tail": (4097, 128, torch.bfloat16, torch.float32),
    "fp32-tail": (10, 513, torch.float32, torch.float32),
    "bf16": (8, 128, torch.bfloat16, torch.bfloat16),
}


def run_case(case="mixed", device_id=0, *, use_auto_config=True):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    torch.manual_seed(0)
    device = f"npu:{device_id}"
    m, n, dtype, affine_dtype = CASES[case]
    epsilon = 1e-5

    # 1. Prepare inputs on the CPU, then copy them to the NPU.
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
