# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Representative swiglu NPU cases with replay and output guards.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_blade
"""

import argparse
import importlib.util
import os
import subprocess
import sys

import pytest
import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions

MODULE = "triton_dist.mega_kernel_ascend.test.ops.test_swiglu_blade"
# case: (dtype, tiling mode); avoid a full shape/dtype/mode Cartesian product.
CASES = {
    "swiglu_range_fp16": ("float16", "baseline"),
    "swiglu_range_bf16": ("bfloat16", "prune"),
    "swiglu_range_fp32": ("float32", "prune"),
    "swiglu_dense": ("float16", "baseline"),
    "swiglu_groups": ("bfloat16", "prune"),
    "swiglu_wide": ("float32", "prune"),
}


def make_case(case, dtype, step=0):
    import torch

    g = torch.Generator().manual_seed(30191 + step)
    rand = lambda shape: (torch.randn(shape, generator=g) * 0.25).to(dtype)
    shape = {
        "swiglu_range_fp16": (2, 66),
        "swiglu_range_bf16": (2, 66),
        "swiglu_range_fp32": (2, 66),
        "swiglu_dense": (5, 34),
        "swiglu_groups": (3, 2, 258),
        "swiglu_wide": (2, 2050),
    }[case]
    x = rand(shape)
    if case.startswith("swiglu_range_"):
        gates = torch.tensor([-100.0, -80.0, -20.0, -1.0, -(2**-20), 0.0, 2**-20, 1.0, 20.0, 80.0, 100.0])
        x[:, :33] = gates.roll(step).repeat(3).to(dtype)
        x[:, 33:] = (
            torch.tensor([-2.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0, 16.0, 32.0, 64.0, -64.0])
            .roll(-step)
            .repeat(3)
            .to(dtype)
        )
    groups = (
        None
        if case == "swiglu_dense" or case.startswith("swiglu_range_")
        else torch.tensor(
            ([0, 0, 0], [17, -3, 1], [6, 2, 6])[step % 3]
            if case == "swiglu_groups"
            else ([0, 0], [17, -3], [2, 2])[step % 3],
            dtype=torch.int32,
        )
    )
    gate, up = x.float().chunk(2, -1)
    return (
        "swiglu",
        dict(input=x, group_list=groups),
        dict(output=(gate * torch.sigmoid(gate) * up).to(dtype)),
        {},
    )


def register_case(builder, inputs, outputs, attrs, **options):
    return builder.make_swiglu(**inputs, **outputs, **attrs, **options)


def run_case(case, *, device_id=0, mode=None):
    import torch_npu  # noqa: F401

    os.environ.update(TRITON_MEGAKERNEL="1", TRITON_ALL_BLOCKS_PARALLEL="0")
    torch.npu.set_device(device_id)
    dtype_name, default_mode = CASES[case]
    dtype = getattr(torch, dtype_name)
    _, cpu, references, attrs = make_case(case, dtype)
    device = f"npu:{device_id}"
    inputs = {name: value.to(device) if value is not None else None for name, value in cpu.items()}
    storage = {
        name: torch.full((value.numel() + 64,), 19, dtype=value.dtype, device=device)
        for name, value in references.items()
    }
    outputs = {name: storage[name][32:-32].view(value.shape) for name, value in references.items()}
    builder = ModelBuilder(
        intended_block_dim=24,
        tiling_options=TilingOptions(prune=(mode or default_mode) == "prune", fallback="error"),
    )
    try:
        register_case(builder, inputs, outputs, attrs)
        assert not builder.tile_dependency_gap()
        print(f"[TILING] {case}: {builder.tiling_report()}", flush=True)
        compile_exported(builder)
        for step in range(3):
            _, fresh, references, _ = make_case(case, dtype, step)
            for name, value in inputs.items():
                if value is not None:
                    value.copy_(fresh[name])
            for task in builder._op_table.values():
                for value in task.io_tensors[1]:
                    value.fill_(torch.nan if value.is_floating_point() else -313)
            torch.npu.synchronize()
            builder.run(device_id=device_id)
            torch.npu.synchronize()
            for name, actual in outputs.items():
                expected = references[name]
                actual = actual.cpu()
                exact = not expected.is_floating_point()
                atol, rtol = (
                    (0, 0)
                    if exact
                    else (0.002, 0.01)
                    if expected.dtype == torch.bfloat16
                    else (0.0002, 0.002)
                    if expected.dtype == torch.float16
                    else (2e-05, 0.0003)
                )
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, equal_nan=True)
                for guard in (storage[name][:32], storage[name][-32:]):
                    assert torch.all(guard.cpu() == 19)
            print(f"[PASS] {case}: replay {step}", flush=True)
    finally:
        builder.finalize()


def command(case, device_id=0, mode=None):
    result = [
        sys.executable,
        "-u",
        "-m",
        MODULE,
        "--case",
        case,
        "--device",
        str(device_id),
    ]
    return result if mode is None else [*result, "--mode", mode]


@pytest.mark.parametrize("case", CASES)
def test_precision_and_replay(case):
    if importlib.util.find_spec("torch_npu") is None:
        if os.getenv("MOE_PRIMITIVES_REQUIRE_NPU") == "1":
            pytest.fail("torch_npu is unavailable")
        pytest.skip("requires Ascend NPU and torch_npu")
    subprocess.run(command(case, int(os.getenv("DEVICE_ID", "0"))), check=True, timeout=1200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--device", type=int, default=int(os.getenv("DEVICE_ID", "0")))
    parser.add_argument("--mode", choices=("baseline", "prune"))
    options = parser.parse_args()
    if options.case == "all":
        for case in CASES:
            subprocess.run(command(case, options.device, options.mode), check=True, timeout=1200)
    else:
        run_case(options.case, device_id=options.device, mode=options.mode)


if __name__ == "__main__":
    main()
