# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Backward-compatible graph builder and shape metadata aliases for GLM5.2."""
from ...providers.builder import BladeGraphBuilder, MOE_FINALIZE_WORKSPACE_BYTES
from ...tensor_meta import (
    ShapeTensor,
    _dtype_size,
    _product,
    _reserve_storage,
    rows,
    tensor,
    workspace,
)
# Ensure GLM5.2 legacy ContextVar hook & weight derivers are active when
# legacy model code imports from glm5_2.graph_builder directly.
from . import context as _context  # noqa: F401

ReferenceModelBuilder = BladeGraphBuilder

__all__ = [
    "ShapeTensor",
    "tensor",
    "rows",
    "workspace",
    "MOE_FINALIZE_WORKSPACE_BYTES",
    "BladeGraphBuilder",
    "ReferenceModelBuilder",
    "_reserve_storage",
    "_product",
    "_dtype_size",
]
