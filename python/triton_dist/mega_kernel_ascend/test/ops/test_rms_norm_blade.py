# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Representative rms_norm NPU cases with replay and output guards.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_blade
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
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions, TilingRequest

MODULE = "triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_blade"
# case: (dtype, tiling mode); avoid a full shape/dtype/mode Cartesian product.
CASES = {
    "rms_cache_below": ("float16", "baseline"),
    "rms_cache_equal": ("bfloat16", "prune"),
    "rms_cache_above": ("float32", "prune"),
    "rms_offset": ("float32", "baseline"),
    "rms_stride": ("float16", "prune"),
    "rms_heads": ("bfloat16", "prune"),
    "rms_heads_3d": ("float16", "prune"),
    "rms_heads_cached": ("bfloat16", "baseline"),
    "rms_dense_heads": ("float32", "prune"),
    "rms_multi_tail": ("bfloat16", "prune"),
    "rms_split_head": ("bfloat16", "prune"),
    "rms_split_fp32": ("float32", "prune"),
    "rms_rounding": ("float16", "baseline"),
    "rms_tail": ("bfloat16", "prune"),
    "rms_y_only": ("float32", "prune"),
    "rms_large": ("float32", "prune"),
}


def rms_reference(x, gamma, epsilon):
    """High-precision norm, with the AscendC half-path rounding boundary."""
    import torch

    rstd = torch.rsqrt(x.double().square().mean(-1, keepdim=True) + epsilon)
    normalized = x.double() * rstd
    if x.dtype == torch.float16:
        normalized = normalized.half().double()
    return (normalized * gamma.double()).to(x.dtype), rstd.float()


def make_case(case, dtype, step=0):
    import torch

    g = torch.Generator().manual_seed(30191 + step)
    rand = lambda shape: (torch.randn(shape, generator=g) * 0.25).to(dtype)
    explicit = {
        "rms_offset": ((3, 69), 33, 1, 5, None, False),
        "rms_stride": ((4, 97), 65, 1, 7, 80, False),
        "rms_heads": ((5, 111), 33, 3, 4, None, False),
        "rms_heads_3d": ((3, 95), 17, 5, 5, 95, True),
        "rms_heads_cached": ((3, 5120), 128, 8, 1024, 5120, True),
        "rms_split_head": ((2, 24594), 12289, 2, 8, 24594, True),
    }
    if case in explicit:
        shape, n, heads, offset, stride, as_3d = explicit[case]
        x, gamma = rand(shape), rand((n,))
        # Independent CPU gather from the physical backing buffer; sentinel
        # gap values differ from normalized data and inputs are checked later.
        base = offset + torch.arange(shape[0])[:, None, None] * (stride or shape[1])
        positions = base + torch.arange(heads)[None, :, None] * n + torch.arange(n)
        logical = x.flatten()[positions]
        y, rstd = rms_reference(logical, gamma, 1e-6)
        if not as_3d:
            y = y.reshape(shape[0], heads * n)
        if heads == 1:
            rstd = rstd.reshape(shape[0], 1)
        if case == "rms_heads_3d":
            rstd = rstd.squeeze(-1)
        attrs = dict(rms_eps=1e-6, stride=stride, offset=offset)
        if heads > 1:
            attrs.update(head_dim=n, num_heads=heads)
        if case == "rms_heads":
            # Four logical rows cross a three-head token boundary and leave
            # a partial final tile (15 rows), exercising both address terms.
            attrs["TILE_ROWS"] = 4
        return ("rms_norm", dict(input=x, rms_weight=gamma), dict(output=y, rstd=rstd), attrs)
    shape = {
        "rms_cache_below": (53, 127),
        "rms_cache_equal": (53, 128),
        "rms_cache_above": (53, 129),
        "rms_tail": (5, 257),
        "rms_y_only": (3, 7168),
        "rms_rounding": (1, 1),
        "rms_large": (2, 1025),
        "rms_dense_heads": (3, 2, 33),
        "rms_multi_tail": (2, 3, 5, 7),
        "rms_split_fp32": (2, 10241),
    }[case]
    gamma_shape = shape[-2:] if case == "rms_multi_tail" else shape[-1:]
    x, gamma = rand(shape), rand(gamma_shape)
    if case == "rms_rounding":
        x.fill_(0.001)
        gamma.fill_(0.3)
    if case == "rms_large":
        x.fill_(256 if dtype == torch.float16 else 1e19)
        gamma.fill_(1)
    flat_y, flat_rstd = rms_reference(x.reshape(-1, gamma.numel()), gamma.flatten(), 1e-5)
    y = flat_y.reshape(shape)
    rstd = flat_rstd.reshape((*shape[: -len(gamma_shape)], *((1,) * len(gamma_shape))))
    outputs = dict(output=y)
    if case != "rms_y_only":
        outputs["rstd"] = rstd
    attrs = dict(rms_eps=1e-5)
    if case.startswith("rms_cache_"):
        attrs["tiling"] = TilingRequest(inner_block={"BLOCK_N": 128}, tile_geometry={"TILE_ROWS": 8})
    return ("rms_norm", dict(input=x, rms_weight=gamma), outputs, attrs)


def register_case(builder, inputs, outputs, attrs, **options):
    return builder.make_rms_norm(**inputs, **outputs, **attrs, **options)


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
                exact = not expected.is_floating_point() or (case == "rms_rounding" and name == "output")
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
            for name, actual in inputs.items():
                bits = torch.int16 if actual.element_size() == 2 else torch.int32
                torch.testing.assert_close(actual.cpu().view(bits), fresh[name].view(bits), atol=0, rtol=0)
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
@pytest.mark.parametrize("mode", ("baseline", "prune"))
def test_precision_and_replay(case, mode):
    if importlib.util.find_spec("torch_npu") is None:
        if os.getenv("MOE_PRIMITIVES_REQUIRE_NPU") == "1":
            pytest.fail("torch_npu is unavailable")
        pytest.skip("requires Ascend NPU and torch_npu")
    subprocess.run(command(case, int(os.getenv("DEVICE_ID", "0")), mode), check=True, timeout=1200)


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
