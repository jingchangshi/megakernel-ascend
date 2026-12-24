# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Plugin registry decoupling generic HF FX frontend/passes from model adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence, Type

import torch.fx as fx
import torch.nn as nn

from ..ir.graph import StageGraphIR
from ..ir.types import ExecutionSpec, IROpNode, StageKind
from .manifest import CheckpointManifest


class HFArchitectureAdapter(ABC):
    """Architecture-specific hooks for FX leaf capture and Tier-H/Tier-L lowering."""

    model_type: str = ""
    architectures: tuple[str, ...] = ()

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

    def leaf_return_arity(self, module: nn.Module, qualname: str) -> Optional[int]:
        """Optional tuple arity for leaf modules unpacked by caller code during FX trace."""
        del module, qualname
        return None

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
        symbolic: bool = False,
    ) -> StageGraphIR:
        """Translate a leaf-frozen FX GraphModule into a Tier-H StageGraphIR."""

    def supports_custom_tier_h_op(self, node: IROpNode) -> bool:
        """Return True when this adapter owns parameter declaration and lowering for ``node``."""
        del node
        return False

    def declare_custom_tier_h_params(self, qctx: Any, node: IROpNode) -> None:
        """Declare architecture-private parameters for a custom Tier-H node."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement declare_custom_tier_h_params for {node.op!r}"
        )

    def lower_custom_tier_h_node(
        self,
        qctx: Any,
        node: IROpNode,
        inputs: Sequence[str],
    ) -> Sequence[str]:
        """Lower a custom Tier-H node to Tier-L ops on ``qctx.out``."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement lower_custom_tier_h_node for {node.op!r}"
        )

    def expand_quantized_tier_h(
        self,
        graph: StageGraphIR,
        *,
        manifest: Optional[CheckpointManifest] = None,
    ) -> Optional[StageGraphIR]:
        """Optional legacy full-graph override; return None to use generic QuantSpecializationPass."""
        del graph, manifest
        return None


_HF_ARCHITECTURES: dict[str, Type[HFArchitectureAdapter]] = {}
_ARCH_NAME_TO_MODEL_TYPE: dict[str, str] = {}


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
    for arch in getattr(adapter_cls, "architectures", ()) or ():
        _ARCH_NAME_TO_MODEL_TYPE[str(arch)] = model_type
    return adapter_cls


def resolve_model_type(raw_config: dict[str, Any]) -> str:
    """Resolve model_type from a config dict via explicit key or registered architecture."""
    model_type = raw_config.get("model_type")
    if isinstance(model_type, str) and model_type:
        return model_type
    for arch in raw_config.get("architectures") or ():
        mapped = _ARCH_NAME_TO_MODEL_TYPE.get(str(arch))
        if mapped:
            return mapped
    raise ValueError(
        "config.json lacks 'model_type' and none of its 'architectures' match a "
        f"registered HF adapter: architectures={raw_config.get('architectures')!r}"
    )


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
    "resolve_model_type",
    "get_hf_architecture",
    "registered_hf_architectures",
]
