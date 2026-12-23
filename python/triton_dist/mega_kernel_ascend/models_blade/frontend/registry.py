# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Plugin registry decoupling generic HF FX frontend/passes from model adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Type

import torch.fx as fx
import torch.nn as nn

from ..ir.graph import StageGraphIR
from ..ir.types import ExecutionSpec, StageKind
from .manifest import CheckpointManifest


class HFArchitectureAdapter(ABC):
    """Architecture-specific hooks for FX leaf capture and Tier-H/Tier-L lowering."""

    model_type: str = ""

    def prepare_config(
        self,
        config: Any,
        *,
        layers_override: Optional[int] = None,
    ) -> Any:
        """Clone/adjust an HF config prior to zero-memory meta instantiation."""
        return config

    @abstractmethod
    def is_leaf_module(self, module: nn.Module, qualname: str) -> bool:
        """Return True to freeze ``module`` as an FX call_module leaf node."""

    def trace_concrete_args(self, meta_model: nn.Module) -> dict[str, Any]:
        """Return concrete keyword arguments passed to torch.fx.Tracer.trace."""
        return {}

    @abstractmethod
    def lower_fx_to_stage_ir(
        self,
        gm: fx.GraphModule,
        meta_model: nn.Module,
        *,
        stage: StageKind,
        num_tokens: int,
        num_blocks: Optional[int],
        execution_spec: ExecutionSpec,
        manifest: Optional[CheckpointManifest],
    ) -> StageGraphIR:
        """Translate a leaf-frozen FX GraphModule into a Tier-H StageGraphIR."""

    @abstractmethod
    def expand_quantized_tier_h(
        self,
        graph: StageGraphIR,
        *,
        manifest: Optional[CheckpointManifest] = None,
    ) -> StageGraphIR:
        """Expand a rank-local Tier-H StageGraphIR into quantized Tier-L ops."""


_HF_ARCHITECTURES: dict[str, Type[HFArchitectureAdapter]] = {}


def register_hf_architecture(
    model_type: str,
    adapter_cls: Type[HFArchitectureAdapter],
) -> Type[HFArchitectureAdapter]:
    """Register an HFArchitectureAdapter plugin for ``model_type``."""
    if not isinstance(model_type, str) or not model_type:
        raise ValueError("model_type must be a non-empty string")
    if not isinstance(adapter_cls, type) or not issubclass(adapter_cls, HFArchitectureAdapter):
        raise TypeError("adapter_cls must be a subclass of HFArchitectureAdapter")
    _HF_ARCHITECTURES[model_type] = adapter_cls
    return adapter_cls


def get_hf_architecture(model_type: str) -> Type[HFArchitectureAdapter]:
    """Retrieve the registered HFArchitectureAdapter class for ``model_type``."""
    adapter_cls = _HF_ARCHITECTURES.get(model_type)
    if adapter_cls is None:
        available = sorted(_HF_ARCHITECTURES)
        raise KeyError(
            f"no HF architecture adapter registered for model_type={model_type!r}; "
            f"registered={available}"
        )
    return adapter_cls


def registered_hf_architectures() -> tuple[str, ...]:
    """Return sorted model_type keys currently registered."""
    return tuple(sorted(_HF_ARCHITECTURES))


__all__ = [
    "HFArchitectureAdapter",
    "register_hf_architecture",
    "get_hf_architecture",
    "registered_hf_architectures",
]
