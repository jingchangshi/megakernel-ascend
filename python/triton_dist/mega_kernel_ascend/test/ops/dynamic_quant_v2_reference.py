# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU-only correctness oracle for the documented BF16-to-FP8 contract.

This module imports only PyTorch, so it can also be imported directly from this
directory without loading Triton, Blade, or an NPU runtime.
"""

import torch


SOURCE_EXAMPLE_SHAPES = ((8, 128), (69, 128), (256, 128), (2208, 128))
SOURCE_PYTHON_TEST_SHAPE = (256, 3072)


def source_example_input(shape):
    """Reproduce the source example's sine/ramp recipe on CPU.

    Shapes and recipe come from examples/operators/dynamic_quant_v2/
    dynamic_quant_v2.cpp in the GitCode open-source Megakernel repository.
    PyTorch sin need not be bit-identical to a particular C++ libm; consumers
    must compare using the same resulting BF16 input tensor.
    """
    m, n = shape
    indices = torch.arange(m * n, device="cpu", dtype=torch.int64)
    values = torch.sin(indices.float() * 0.03) * 5.0 + (indices % 7 - 3).float() * 0.8
    return values.reshape(m, n).to(torch.bfloat16)


def source_python_test_input():
    """Reproduce the upstream Python test's random BF16 input category on CPU.

    The active case in python/blockrt/ops_test/test_dynamic_quant_v2.py is
    [256, 3072] with torch.randn input. Use a private fixed-seed generator so
    device subprocesses compare the same input against the CPU oracle without
    advancing the process-global RNG. CPU and NPU RNG streams need not match.
    """
    generator = torch.Generator(device="cpu").manual_seed(0)
    return torch.randn(
        SOURCE_PYTHON_TEST_SHAPE, dtype=torch.bfloat16, device="cpu",
        generator=generator,
    )


def dynamic_quant_v2_reference(x, is_symmetrical=False):
    """Return fresh CPU (FP8 y, FP32 scale, FP32 offset) tensors.

    Input must be contiguous, finite BF16 with positive shape [M, N]. Mode is
    bool or integer 0/1. Operations deliberately retain the documented FP32
    order (multiply by reciprocal, divide, then add), without integer rounding.
    This is an allocating oracle, not the caller-owned-output builder API.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.device.type != "cpu":
        raise ValueError("x must be on CPU")
    if x.dtype != torch.bfloat16:
        raise ValueError("x must have dtype torch.bfloat16")
    if x.ndim != 2 or any(dim <= 0 for dim in x.shape):
        raise ValueError("x must have positive 2-D shape [M, N]")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if type(is_symmetrical) not in (bool, int) or is_symmetrical not in (0, 1):
        raise ValueError("is_symmetrical must be bool or integer 0/1")
    if not torch.isfinite(x).all().item():
        raise ValueError("x must contain only finite values")

    values = x.float()
    if is_symmetrical:
        absmax = values.abs().amax(dim=1)
        scale = absmax * (1.0 / 448.0)
        offset = torch.zeros_like(scale)
        # Report scale=0 for zero rows, but avoid 0/0 during conversion.
        divisor = torch.where(absmax == 0, 1.0, scale)
        quantized = values / divisor[:, None]
    else:
        xmax = values.amax(dim=1)
        xmin = values.amin(dim=1)
        constant = xmax == xmin
        scale = torch.where(constant, 1.0, (xmax - xmin) * (1.0 / 896.0))
        offset = 448.0 - xmax / scale
        quantized = values / scale[:, None] + offset[:, None]
        # Explicitly enforce the constant-row policy even when FP32 addition
        # would lose 448 through cancellation for a large BF16 constant.
        quantized = torch.where(constant[:, None], 448.0, quantized)
    y = quantized.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return y, scale, offset
