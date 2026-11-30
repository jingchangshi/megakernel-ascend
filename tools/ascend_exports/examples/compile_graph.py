# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compile an add -> add graph using cached device libraries.

Run after sourcing the MK environment, including MEGA_KERNEL_HOME.
"""

import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"

    x_cpu = torch.randn(33, 256, dtype=torch.bfloat16)
    y_cpu = torch.randn_like(x_cpu)
    x, y = x_cpu.to(device), y_cpu.to(device)
    intermediate = torch.empty_like(x)
    output = torch.empty_like(x)

    builder = ModelBuilder()
    try:
        builder.make_add(x, y, intermediate, TILE_ROWS=16)
        builder.make_add(intermediate, y, output, TILE_ROWS=16)

        # Collect the graph's operators and compile them into this directory.
        # Both adds share one object, which later runs can reuse.
        builder.compile_ops(
            "build/add_graph/ops",
            options={"*": {"num_stages": 1}},
        )

        # Use the libraries prepared above when generating the MK calls.
        builder.compile()
        builder.run(device_id=device_id)
        torch.npu.synchronize()

        torch.testing.assert_close(
            output.cpu(), (x_cpu + y_cpu) + y_cpu, rtol=0, atol=0,
        )
        print("PASS: add -> add")
    finally:
        builder.finalize()


if __name__ == "__main__":
    main()
