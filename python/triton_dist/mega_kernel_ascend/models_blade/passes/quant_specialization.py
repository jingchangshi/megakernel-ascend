# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Generic quantization specialization pass (Tier-H -> quantized Tier-L ABI)."""
from __future__ import annotations

from typing import Optional

from ..frontend.manifest import CheckpointManifest
from ..frontend.registry import get_hf_architecture
from ..ir.graph import StageGraphIR
from ..ir.verifier import IRVerifier


class QuantSpecializationPass:
    """Expand rank-local Tier-H ops into quantized Tier-L ops via adapter hooks."""

    name = "quant_specialization"

    def __init__(self, manifest: Optional[CheckpointManifest] = None) -> None:
        self.manifest = manifest

    def run(self, graph: StageGraphIR) -> StageGraphIR:
        IRVerifier.verify(graph)
        if graph.quant_state == "quantized_abi":
            return graph
        if graph.sharding_state != "rank_local":
            raise ValueError(
                "QuantSpecializationPass requires sharding_state == 'rank_local'; "
                "run ParallelPartitionPass first"
            )
        adapter_cls = get_hf_architecture(graph.model_type)
        adapter = adapter_cls()
        expanded = adapter.expand_quantized_tier_h(graph, manifest=self.manifest)
        if expanded.quant_state != "quantized_abi":
            raise ValueError(
                f"adapter {adapter_cls.__name__}.expand_quantized_tier_h must set "
                f"quant_state='quantized_abi', got {expanded.quant_state!r}"
            )
        IRVerifier.verify(expanded)
        return expanded


__all__ = ["QuantSpecializationPass"]
