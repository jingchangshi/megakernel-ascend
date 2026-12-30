# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L2 GraphIR: immutable GM-materialized semantic program, authoring, verification, and rewriting."""
from __future__ import annotations

from .builder import GraphBuilder
from .rewrite import rewrite
from .types import (
    Dim,
    OpNode,
    Program,
    SourceMap,
    StatePort,
    SymDim,
    TensorType,
    Value,
    ViewSpec,
    WeightSpec,
    resolve_dim,
    resolve_shape,
)
from .verify import IRVerificationError, specialize, verify

__all__ = [
    "Dim",
    "GraphBuilder",
    "IRVerificationError",
    "OpNode",
    "Program",
    "SourceMap",
    "StatePort",
    "SymDim",
    "TensorType",
    "Value",
    "ViewSpec",
    "WeightSpec",
    "resolve_dim",
    "resolve_shape",
    "rewrite",
    "specialize",
    "verify",
]
