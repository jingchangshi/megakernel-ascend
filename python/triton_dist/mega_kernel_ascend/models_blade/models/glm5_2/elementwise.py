# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Elementwise operators matching the reference model's module boundary."""
from __future__ import annotations

from .graph_builder import ShapeTensor, ReferenceModelBuilder, tensor


class Add:
    """Elementwise add wrapper using the builder's row tiling contract."""

    def __init__(self, builder: ReferenceModelBuilder):
        self.builder = builder

    def __call__(self, x1: ShapeTensor, x2: ShapeTensor) -> ShapeTensor:
        """Register add and return same-shaped output metadata."""
        out = tensor(x1.shape, x1.dtype)
        self.builder.make_add(x1, x2, out)
        return out


class Abs:
    """Absolute-value wrapper."""

    def __init__(self, builder: ReferenceModelBuilder):
        self.builder = builder

    def __call__(self, x: ShapeTensor) -> ShapeTensor:
        """Register abs and preserve shape and dtype."""
        out = tensor(x.shape, x.dtype)
        self.builder.make_abs(x, out)
        return out
