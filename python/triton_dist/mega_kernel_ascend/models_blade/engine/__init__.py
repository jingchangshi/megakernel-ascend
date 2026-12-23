# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Model-agnostic execution engine: session builder, graph cache, SHMEM, visualize."""
from .cache import (
    GraphEntry,
    ModelCache,
    _CACHE_BINDING_FIELDS,
    _ReplayPlan,
    _cache_binding_pairs,
    _cache_binding_signature,
    _path_value,
    _replay_input,
    _snapshot_replay_tree,
    _tensor_signature,
    graph_cache_key,
)
from .distributed_shmem import SymmetricMemory
from .session import (
    CompiledSessionBuilder,
    RuntimePlan,
    _emit_atomic_stdout,
    _trace_pipeline_stage,
)
from .visualize import _jsonable, dump_model_visualizations, tiling_report_json

__all__ = [
    "RuntimePlan",
    "CompiledSessionBuilder",
    "_emit_atomic_stdout",
    "_trace_pipeline_stage",
    "_ReplayPlan",
    "GraphEntry",
    "ModelCache",
    "graph_cache_key",
    "_tensor_signature",
    "_CACHE_BINDING_FIELDS",
    "_cache_binding_signature",
    "_cache_binding_pairs",
    "_path_value",
    "_snapshot_replay_tree",
    "_replay_input",
    "SymmetricMemory",
    "_jsonable",
    "tiling_report_json",
    "dump_model_visualizations",
]
