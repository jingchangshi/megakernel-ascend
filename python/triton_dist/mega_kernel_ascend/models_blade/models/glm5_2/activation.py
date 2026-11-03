# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""SwiGLU activation wrappers for the GLM5.2 graph."""
from __future__ import annotations

from .graph_builder import ShapeTensor, ReferenceModelBuilder


class SwigluGroupQuant:
    """Grouped SwiGLU quantization wrapper."""

    def __init__(self, builder: ReferenceModelBuilder, dim: int = -1, expert_num: int = 256):
        self.builder, self.dim, self.expert_num = builder, dim, expert_num

    def __call__(self, x: ShapeTensor, group_list=None, expert_depend=None):
        """Register grouped activation quantization."""
        return self.builder.make_swiglu_group_quant(x, group_list, expert_depend)
