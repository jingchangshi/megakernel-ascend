# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""HuggingFace FX frontend, checkpoint header manifest, and adapter registry."""
from .fx_tracer import LeafModuleFXTracer, export_hf_stage_graph
from .manifest import (
    CheckpointFormatError,
    CheckpointManifest,
    TensorHeaderInfo,
    UnsupportedCheckpointQuantError,
    WeightQuantInfo,
)
from .registry import (
    HFArchitectureAdapter,
    get_hf_architecture,
    register_hf_architecture,
    registered_hf_architectures,
    resolve_model_type,
)

__all__ = [
    "CheckpointFormatError",
    "UnsupportedCheckpointQuantError",
    "TensorHeaderInfo",
    "WeightQuantInfo",
    "CheckpointManifest",
    "HFArchitectureAdapter",
    "register_hf_architecture",
    "resolve_model_type",
    "get_hf_architecture",
    "registered_hf_architectures",
    "LeafModuleFXTracer",
    "export_hf_stage_graph",
]
