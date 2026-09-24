# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for MoE finalize routing (row-window over tokens)."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    ResourceEstimate,
    RuntimeTiling,
    TilingContract,
    PackedLayout,
    TilingProblem,
    TilingSelection,
    WorkEstimate,
    cdiv,
)
from ._base import RowTilingSpec


def moe_finalize_routing_contract() -> TilingContract:
    """Create the MoE finalize-routing parameter-role and runtime ABI contract.

    The device reads the int32 args in exactly this order: token count, hidden
    width, routed-expert count, rows per tile, then the optional-input and
    rounded-routing mode flags.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=(
                "M", "H", "K", "TILE_ROWS",
                "SKIP1_NULL", "SKIP2_NULL", "BIAS_NULL", "SCALES_NULL",
                "ROUND_ROUTED",
            ),
        ),
        # Values compiled into the kernel's inner row/column loops.
        inner_block_fields=frozenset({"BLOCK_M", "BLOCK_H"}),
        # Runtime number of complete rows covered by one dispatched tile.
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def _semantic(problem: TilingProblem) -> dict:
    """Read the make_* flags off the tiling problem semantic attrs."""
    attrs = problem.semantic_attrs or {}
    return {
        "skip1_null": int(attrs.get("skip1_null", 0)),
        "skip2_null": int(attrs.get("skip2_null", 0)),
        "bias_null": int(attrs.get("bias_null", 0)),
        "scales_null": int(attrs.get("scales_null", 0)),
        "round_routed": int(attrs.get("round_routed_before_skip", 0)),
    }


@dataclass(frozen=True)
class MoeFinalizeRoutingSpec(RowTilingSpec):
    """Row-token scheduling and resident UB model for moe_finalize_routing_v2."""

    key = "moe_finalize_routing_v2.rows"
    policy_version = "v1"
    contract = moe_finalize_routing_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_H": 256})
    _row_tiles = (1, 2, 4, 8)
    _include_default_candidate = True

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """Return the token count and hidden width from the output tensor."""
        ref = problem.outputs[0]
        if ref.ndim < 2:
            raise ValueError(
                f"{self.key} expects a 2-D output, got {tuple(ref.shape)}")
        return int(ref.shape[0]), int(ref.shape[-1])

    def _route_k(self, problem: TilingProblem, tokens: int) -> int:
        """Derive the per-token routed-expert count from the input shapes.

        Mirrors the AscendC tiling: K comes from scales, else from
        expert_idx, else from src_to_dst.numel() / tokens (both supported
        layouts flatten to K * tokens entries).
        """
        sem = _semantic(problem)
        if not sem["scales_null"]:
            return int(problem.inputs[5].shape[1])
        if not sem["bias_null"]:
            return int(problem.inputs[6].shape[1])
        return max(1, int(problem.inputs[1].shape[0]) // tokens)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Derive the runtime args and tile count for the selected geometry."""
        tokens, hidden = self._shape(problem)
        k = self._route_k(problem, tokens)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        sem = _semantic(problem)
        return RuntimeTiling(
            args={
                "M": tokens,
                "H": hidden,
                "K": k,
                "TILE_ROWS": tile_rows,
                "SKIP1_NULL": sem["skip1_null"],
                "SKIP2_NULL": sem["skip2_null"],
                "BIAS_NULL": sem["bias_null"],
                "SCALES_NULL": sem["scales_null"],
                "ROUND_ROUTED": sem["round_routed"],
            },
            tilecnt=cdiv(tokens, tile_rows),
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate resident FP32 accumulator, routed/bias loads, metadata, state."""
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_H"])
        depth = int(self.buffer_depths["ub"])
        cells = rows * cols
        fp32_accumulator = cells * 4
        routed_loads = cells * 2 * 2  # expanded (+bias) resident per block
        cell_metadata = cells * (8 + 1)
        row_state = rows * (4 + 8 + 1)  # per-row scale/src/expert scalars
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=(fp32_accumulator + routed_loads + cell_metadata) * depth
                     + row_state,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(
        self, problem: TilingProblem, selection: TilingSelection,
        runtime: RuntimeTiling,
    ) -> WorkEstimate:
        """Estimate executed work using the kernel's BLOCK_M/BLOCK_H loops.

        The compute kernel walks ``TILE_ROWS``-wide row windows, each window in
        ``BLOCK_M`` row chunks, and every (row, col) slice in ``BLOCK_H``
        column chunks (the full expert accumulation runs per chunk).  A tail
        row window and a tail H block still execute their full
        BLOCK_M x BLOCK_H lanes (masked), so executed work must round each
        tile's row span up to ``BLOCK_M`` and the column width up to
        ``BLOCK_H`` before summing the tiles that actually run.
        """
        del runtime
        tokens, hidden = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_h = int(selection.inner_block["BLOCK_H"])

        full_tasks, tail_rows = divmod(tokens, tile_rows)
        row_blocks = (
            full_tasks * cdiv(tile_rows, block_m) + cdiv(tail_rows, block_m)
        )
        padded_cols = cdiv(hidden, block_h) * block_h
        logical = tokens * hidden
        executed = row_blocks * block_m * padded_cols
        largest_task_rows = cdiv(min(tokens, tile_rows), block_m) * block_m
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=largest_task_rows * padded_cols,
            padding=executed - logical,
        )


MOE_FINALIZE_ROUTING_V2 = MoeFinalizeRoutingSpec()
TILING_SPECS = (MOE_FINALIZE_ROUTING_V2,)
