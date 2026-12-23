# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Verified pass pipeline orchestrating StageGraphIR transformations."""
from __future__ import annotations

from typing import Optional, Sequence

from ..frontend.manifest import CheckpointManifest
from ..ir.graph import StageGraphIR
from ..ir.verifier import IRVerifier
from .parallel_partition import ParallelPartitionPass
from .provider_selection import ProviderSelectionPass
from .quant_specialization import QuantSpecializationPass


def run_pass_pipeline(
    graph: StageGraphIR,
    *,
    manifest: Optional[CheckpointManifest] = None,
    passes: Optional[Sequence] = None,
) -> StageGraphIR:
    """Execute StageGraphIR passes with mandatory IRVerifier checks around every pass."""
    IRVerifier.verify(graph)
    active_passes = (
        list(passes)
        if passes is not None
        else [
            ParallelPartitionPass(),
            QuantSpecializationPass(manifest=manifest),
            ProviderSelectionPass(),
        ]
    )
    current = graph
    for pass_obj in active_passes:
        current = pass_obj.run(current)
        IRVerifier.verify(current)
    return current


__all__ = ["run_pass_pipeline"]
