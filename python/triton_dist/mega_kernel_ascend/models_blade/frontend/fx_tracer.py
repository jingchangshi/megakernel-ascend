# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Leaf-module torch.fx tracer and HuggingFace StageGraphIR export entrypoint."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

import torch
import torch.fx as fx
import torch.nn as nn

from ..ir.graph import StageGraphIR
from ..ir.types import ExecutionSpec, StageKind
from ..ir.verifier import IRVerifier
from .manifest import CheckpointManifest
from .registry import HFArchitectureAdapter, get_hf_architecture


class LeafModuleFXTracer(fx.Tracer):
    """FX tracer delegating leaf-module boundary selection to an adapter."""

    def __init__(self, adapter: HFArchitectureAdapter) -> None:
        super().__init__()
        self.adapter = adapter

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if self.adapter.is_leaf_module(m, module_qualified_name):
            return True
        return super().is_leaf_module(m, module_qualified_name)


def _load_meta_model(
    model_or_dir: Any,
    *,
    layers_override: Optional[int],
    manifest: Optional[CheckpointManifest],
) -> tuple[nn.Module, HFArchitectureAdapter, Optional[CheckpointManifest]]:
    if isinstance(model_or_dir, nn.Module):
        config = getattr(model_or_dir, "config", None)
        if config is None or not getattr(config, "model_type", None):
            raise ValueError("nn.Module input must expose config.model_type")
        adapter = get_hf_architecture(config.model_type)()
        return model_or_dir, adapter, manifest

    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedConfig

    if isinstance(model_or_dir, PreTrainedConfig):
        config = copy.deepcopy(model_or_dir)
    elif isinstance(model_or_dir, (str, Path)):
        model_dir = Path(model_or_dir)
        if manifest is None:
            manifest = CheckpointManifest.from_dir(model_dir, layers_override=layers_override)
        config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    else:
        raise TypeError(
            "model_or_dir must be a checkpoint path, PreTrainedConfig, or nn.Module"
        )

    model_type = getattr(config, "model_type", None)
    if not model_type:
        raise ValueError("HuggingFace config must define model_type")
    adapter = get_hf_architecture(model_type)()
    prepared_config = adapter.prepare_config(config, layers_override=layers_override)
    with torch.device("meta"):
        meta_model = AutoModelForCausalLM.from_config(prepared_config)
    meta_model.eval()
    return meta_model, adapter, manifest


def export_hf_stage_graph(
    model_or_dir: Any,
    *,
    stage: StageKind = "prefill",
    num_tokens: int = 1,
    num_blocks: Optional[int] = None,
    layers_override: Optional[int] = None,
    execution_spec: Optional[ExecutionSpec] = None,
    manifest: Optional[CheckpointManifest] = None,
) -> StageGraphIR:
    """Export a HuggingFace model to a verified Tier-H StageGraphIR via torch.fx."""
    spec = execution_spec or ExecutionSpec()
    meta_model, adapter, resolved_manifest = _load_meta_model(
        model_or_dir,
        layers_override=layers_override,
        manifest=manifest,
    )
    tracer = LeafModuleFXTracer(adapter)
    concrete_args = adapter.trace_concrete_args(meta_model)
    fx_graph = tracer.trace(meta_model, concrete_args=concrete_args)
    gm = fx.GraphModule(meta_model, fx_graph)

    stage_graph = adapter.lower_fx_to_stage_ir(
        gm,
        meta_model,
        stage=stage,
        num_tokens=int(num_tokens),
        num_blocks=num_blocks,
        execution_spec=spec,
        manifest=resolved_manifest,
    )
    stage_graph.metadata.setdefault(
        "fx_call_modules",
        tuple(node.target for node in gm.graph.nodes if node.op == "call_module"),
    )
    stage_graph.metadata["fx_graph_module"] = gm
    IRVerifier.verify(stage_graph)
    return stage_graph


__all__ = ["LeafModuleFXTracer", "export_hf_stage_graph"]
