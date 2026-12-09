# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared helper for MoE active-expert partition-scoped dependency edges."""
from __future__ import annotations

import os

from ...types import TileFootprint


def moe_partition_edges_enabled(execution_backend: str = "aicpu") -> bool:
    """Return whether MoE active-expert partition edges are enabled."""
    override = os.environ.get("MK_MOE_PARTITION_EDGES", "").strip()
    if override:
        return override != "0"
    return execution_backend == "decentralized"


def moe_partition_footprint(
    tensor,
    *,
    num_groups: int,
    num_partitions: int,
    partition_id: int,
) -> TileFootprint:
    """Scope a MoE tensor to ``moe_active_expert_mod`` when partition edges apply."""
    if (
        moe_partition_edges_enabled("decentralized")
        and num_groups > 1
        and num_partitions > 1
        and 0 <= partition_id < num_partitions
    ):
        return TileFootprint.partition(
            tensor, "moe_active_expert_mod", num_partitions, partition_id,
        )
    return TileFootprint.whole(tensor)
