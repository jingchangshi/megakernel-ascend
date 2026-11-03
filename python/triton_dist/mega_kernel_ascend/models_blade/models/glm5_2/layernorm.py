# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Normalization wrappers used by the GLM5.2 graph."""
from __future__ import annotations

import torch

from .graph_builder import ShapeTensor, ReferenceModelBuilder, tensor
from .context import parameter


class RMSNorm:
    """Standalone or residual-fused RMSNorm wrapper."""

    def __init__(self, builder: ReferenceModelBuilder, hidden_size: int, eps: float, *, prefix=""):
        self.builder, self.hidden_size, self.eps = builder, int(hidden_size), eps
        self.weight = parameter(f"{prefix}.weight", (hidden_size,))

    def __call__(self, x: ShapeTensor, residual: ShapeTensor | None = None):
        """Register the selected RMSNorm form and return normalized metadata."""
        if residual is None:
            return self.builder.make_rms_norm(x, self.weight, self.eps), x
        y, r = tensor(x.shape, x.dtype), tensor(x.shape, x.dtype)
        rstd = tensor((x.shape[0], 1), torch.float32)
        self.builder.make_add_rms_norm(x, residual, self.weight, y, r, rstd,
                                       rms_eps=self.eps)
        return y, r


class RMSNormDynamicMxFp8:
    """Dynamic MXFP8 RMSNorm wrapper."""

    def __init__(self, builder: ReferenceModelBuilder, hidden_size: int, eps: float, *, prefix=""):
        self.builder, self.eps = builder, eps
        self.weight = parameter(f"{prefix}.weight", (hidden_size,))

    def __call__(self, x: ShapeTensor):
        """Register dynamic normalization and return values plus scale."""
        return self.builder.make_rms_norm_dynamic_mxfp8(x, self.weight, self.eps)


class RMSNormRopeScatter:
    """Fused KV normalization, RoPE, and cache scatter wrapper."""

    def __init__(self, builder: ReferenceModelBuilder, hidden_size: int, eps: float, *, prefix=""):
        self.builder, self.eps = builder, eps
        self.weight = parameter(f"{prefix}.weight", (hidden_size,))

    def __call__(self, x, sin_cache, cos_cache, k_cache, slot_mapping):
        """Register fused KV cache update."""
        return self.builder.make_rms_norm_rope_scatter(
            x, self.weight, sin_cache, cos_cache, k_cache, slot_mapping, self.eps)


class LayerNorm:
    """LayerNorm wrapper for the DSA indexer."""

    def __init__(self, builder: ReferenceModelBuilder, normalized_shape: int, *, prefix=""):
        self.builder = builder
        self.normalized_shape = tensor((1,), torch.int64, value=int(normalized_shape))
        self.weight = parameter(f"{prefix}.weight", (normalized_shape,), torch.float32)
        self.bias = parameter(f"{prefix}.bias", (normalized_shape,), torch.float32)

    def __call__(self, x: ShapeTensor, eps: float):
        """Register LayerNorm and return output, mean, and reciprocal std."""
        return self.builder.make_layer_norm_v4(
            x, self.normalized_shape, self.weight, self.bias, eps)
