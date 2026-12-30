# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Checkpoint preprocessing into Ascend A5 physical parameter layouts."""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

import torch

WeightDeriver = Callable[..., Tuple[torch.Tensor, str]]

_WEIGHT_DERIVERS: dict[str, WeightDeriver] = {}
_DERIVER_SOURCE_CONSUMERS: dict[str, frozenset[str]] = {}


def register_weight_deriver(
    layout_name: str,
    fn: WeightDeriver,
    *,
    source_consumers: Optional[Sequence[str]] = None,
) -> None:
    """Register a model-supplied weight derivation hook for ``layout_name``.

    ``fn(weights, spec)`` returns ``(tensor, source_key)`` where ``source_key``
    is the canonical checkpoint key consumed by the derivation.  When multiple
    derived layouts share one source tensor, pass ``source_consumers`` with all
    layout names so runtime contexts retain the source until every consumer has
    been materialized.
    """
    if not isinstance(layout_name, str) or not layout_name:
        raise ValueError("layout_name must be a non-empty string")
    if not callable(fn):
        raise TypeError("weight deriver must be callable")
    _WEIGHT_DERIVERS[layout_name] = fn
    if source_consumers is not None:
        _DERIVER_SOURCE_CONSUMERS[layout_name] = frozenset(source_consumers)
    else:
        _DERIVER_SOURCE_CONSUMERS.pop(layout_name, None)


def get_weight_deriver(layout_name: str) -> Optional[WeightDeriver]:
    """Return the registered weight deriver for ``layout_name``, if any."""
    return _WEIGHT_DERIVERS.get(layout_name)


def deriver_source_consumers(layout_name: str) -> Optional[frozenset[str]]:
    """Return sibling layouts sharing the source checkpoint key, if registered."""
    return _DERIVER_SOURCE_CONSUMERS.get(layout_name)


def pack_mxfp8_nz(weight):
    """Pack logical FP8 ``[N,K]`` weights for the native MXFP8 matmul.

    The A5 cube entry consumes ``[N/32,K/16,16,32]``.  Checkpoints keep the
    same values in ordinary output-major ``[N,K]`` storage, so this conversion
    is deliberately performed once while binding the parameter.
    """
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
        raise ValueError("logical MXFP8 weight must be FP8 [N,K]")
    n, k = map(int, weight.shape)
    if n % 32 or k % 16:
        raise ValueError("MXFP8 NZ layout requires N%32=0 and K%16=0")
    return weight.reshape(n // 32, 32, k // 16, 16).permute(
        0, 2, 3, 1).contiguous()


def _source(weights, name):
    """Resolve exact canonical keys and the documented scale-inverse spelling."""
    if name in weights:
        return weights[name], name
    if name.endswith(".weight_scale") and name + "_inv" in weights:
        return weights[name + "_inv"], name + "_inv"
    raise KeyError(f"required checkpoint parameter is missing: {name}")


def _pack_reference_w4(value, shape, device):
    """Use the reference's dtype-aware FP4 ND-to-NZ device conversion."""
    if value.dtype not in (torch.uint8, torch.int8):
        raise ValueError("reference W4 requires packed nibble bytes")
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if value.ndim != 3:
        raise ValueError("reference W4 source must be packed ND [E,N,K/2]")
    groups, n, half_k = map(int, value.shape)
    if n % 16 or half_k % 32 or shape != (groups, half_k // 32, n // 16, 16, 32):
        raise ValueError(f"W4 checkpoint shape {tuple(value.shape)} disagrees with reference layout {shape}")
    if device is None or torch.device(device).type != "npu":
        raise NotImplementedError("reference W4 packing requires the dtype-aware NPU format cast")
    import torch_npu
    value = value.contiguous().view(torch.uint8).to(device)
    value = torch_npu.npu_format_cast(
        value, 29, customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2)
    # Preserve the opaque FP4 NZ storage descriptor, just as the reference
    # loader does. A generic contiguous/copy after this can repack its bytes.
    return value.reshape(shape)


def convert_parameter(weights, spec, *, device=None):
    """Convert a parameter using its declared layout; ambiguous representations fail."""
    name, shape, layout = spec.name, spec.shape, spec.layout
    deriver = _WEIGHT_DERIVERS.get(layout)
    if deriver is not None:
        value, source = deriver(weights, spec)
    else:
        value, source = _source(weights, name)
        if layout == "kn":
            if tuple(value.shape) != (shape[1], shape[0]):
                raise ValueError(f"{name}: expected checkpoint [N,K], got {tuple(value.shape)}")
            value = value.transpose(0, 1)
        elif layout == "mxfp8":
            if value.ndim == 2:
                value = pack_mxfp8_nz(value)
        elif layout == "reference_w4":
            value = _pack_reference_w4(value, shape, device)
            if tuple(value.shape) != shape or value.dtype != spec.dtype:
                raise ValueError(f"{name}: dtype-aware W4 conversion changed the packed byte contract")
            return value, source
        elif layout == "mxscale":
            # E8M0 is an encoding, never a numerically converted exponent byte.
            if value.dtype not in (torch.uint8, torch.int8, getattr(torch, "float8_e8m0fnu", None)):
                raise ValueError(f"{name}: expected encoded E8M0 bytes, got {value.dtype}")
            value = value.contiguous().view(torch.uint8)
            row_shape, width = shape[:-2], shape[-2] * shape[-1]
            logical_shapes = {row_shape + (width,), row_shape + (width - 1,), shape}
            if len(row_shape) > 1 and row_shape[0] == 1:
                logical_shapes.update((row_shape[1:] + (width,), row_shape[1:] + (width - 1,)))
            if tuple(value.shape) not in logical_shapes:
                raise ValueError(f"{name}: expected output-major scale rows, got {tuple(value.shape)}")
            if value.numel() != _numel(shape):
                rows, width = _numel(shape[:-2]), shape[-2] * shape[-1]
                if value.numel() != rows * (width - 1):
                    raise ValueError(f"{name}: scale byte count disagrees with kernel layout")
                value = torch.cat((value.reshape(rows, width - 1),
                                   torch.full((rows, 1), 127, dtype=torch.uint8, device=value.device)), dim=-1)
            value = value.reshape(shape)
    if tuple(value.shape) != shape:
        raise ValueError(f"{name}: expected reference shape {shape}, got {tuple(value.shape)}")
    if layout in ("reference_w4", "mxscale") and value.dtype != spec.dtype:
        raise ValueError(f"{name}: encoded bytes must not be numerically cast")
    if spec.dtype == torch.float8_e4m3fn and value.dtype != spec.dtype:
        raise ValueError(f"{name}: FP8 data needs its original quantization and scale")
    value = value.to(spec.dtype).contiguous()
    if device is not None:
        value = value.to(device).contiguous()
    return value, source


def _numel(shape):
    """Count expected physical scalar elements without allocating a tensor."""
    result = 1
    for extent in shape:
        result *= extent
    return result


__all__ = [
    "WeightDeriver",
    "register_weight_deriver",
    "get_weight_deriver",
    "deriver_source_consumers",
    "pack_mxfp8_nz",
    "convert_parameter",
    "_source",
    "_pack_reference_w4",
    "_numel",
]
