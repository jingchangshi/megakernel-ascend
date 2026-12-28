# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Leaf-module torch.fx tracer and HuggingFace StageGraphIR export entrypoint."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any, Optional

import torch
import torch.fx as fx
import torch.nn as nn

from ..ir.graph import StageGraphIR
from ..ir.types import ExecutionSpec, StageKind
from ..ir.verifier import IRVerifier
from .manifest import CheckpointManifest
from .registry import HFArchitectureAdapter, get_hf_architecture, resolve_model_type


class LeafModuleFXTracer(fx.Tracer):
    """FX tracer delegating leaf-module boundary selection to an adapter."""

    def __init__(self, adapter: HFArchitectureAdapter) -> None:
        super().__init__()
        self.adapter = adapter

    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        if self.adapter.is_leaf_module(m, module_qualified_name):
            return True
        return super().is_leaf_module(m, module_qualified_name)

    def create_args_for_root(self, root_fn, is_module, concrete_args=None):
        # Unwrap functools.wraps decorators on forward() so torch.fx patches
        # the underlying code object whose co_varnames matches its signature.
        unwrapped = inspect.unwrap(root_fn)
        co = unwrapped.__code__
        resolved_concrete = dict(concrete_args or {})
        if co.co_flags & inspect.CO_VARKEYWORDS:
            kw_idx = co.co_argcount + co.co_kwonlyargcount + (
                1 if (co.co_flags & inspect.CO_VARARGS) else 0
            )
            kw_key = "**" + co.co_varnames[kw_idx]
            resolved_concrete.setdefault(kw_key, {})
        return super().create_args_for_root(
            unwrapped,
            is_module,
            resolved_concrete or None,
        )

    def call_module(self, m: nn.Module, forward, args, kwargs):
        ret = super().call_module(m, forward, args, kwargs)
        qualname = self.path_of_module(m)
        if self.is_leaf_module(m, qualname):
            arity = self.adapter.leaf_return_arity(m, qualname)
            if arity is not None:
                return tuple(ret[i] for i in range(int(arity)))
        return ret

    def trace(self, root, concrete_args=None):
        try:
            return super().trace(root, concrete_args=concrete_args)
        except Exception as exc:
            raise RuntimeError(
                f"LeafModuleFXTracer failed on {type(root).__name__}: "
                f"{type(exc).__name__}: {exc}"
            ) from None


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
        raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if raw_cfg.get("model_type"):
            config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        else:
            inferred_type = resolve_model_type(raw_cfg)
            cfg_kwargs = {k: v for k, v in raw_cfg.items() if v is not None}
            config = AutoConfig.for_model(inferred_type, **cfg_kwargs)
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
    symbolic: bool = False,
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
    # Normalize placeholder annotations/codegen so PyTorch 2.7 FX GraphModule
    # compilation handles PEP-604 unions and dict-typed concrete_args cleanly.
    for node in fx_graph.nodes:
        if node.op == "placeholder":
            node.type = None
    fx_graph._codegen = fx.graph.CodeGen()
    gm = fx.GraphModule(meta_model, fx_graph)

    stage_graph = adapter.lower_fx_to_stage_ir(
        gm,
        meta_model,
        stage=stage,
        num_tokens=int(num_tokens),
        num_blocks=num_blocks,
        execution_spec=spec,
        manifest=resolved_manifest,
        symbolic=bool(symbolic),
    )
    stage_graph.metadata.setdefault(
        "fx_call_modules",
        tuple(node.target for node in gm.graph.nodes if node.op == "call_module"),
    )
    stage_graph.metadata["fx_graph_module"] = gm
    IRVerifier.verify(stage_graph)
    return stage_graph


__all__ = ["LeafModuleFXTracer", "export_hf_stage_graph"]
