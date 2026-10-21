# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Row tiling for column-concat all_gather over a symmetric local shard."""

from dataclasses import dataclass
from types import MappingProxyType

import torch

from ..types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    WorkEstimate,
    cdiv,
)
from ._base import RowTilingSpec
from ._contracts import row_contract


def _world_size(problem) -> int:
    attrs = problem.semantic_attrs or {}
    if "rank" not in attrs or "world_size" not in attrs:
        raise ValueError(
            "all_gather requires semantic_attrs['rank'] and "
            "semantic_attrs['world_size']"
        )
    rank = int(attrs["rank"])
    world_size = int(attrs["world_size"])
    if world_size <= 0:
        raise ValueError(f"all_gather world_size must be positive, got {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"all_gather rank must be in [0, {world_size}), got {rank}")
    return world_size


@dataclass(frozen=True)
class AllGatherSpec(RowTilingSpec):
    key = "all_gather.rows"
    policy_version = "v1"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 256})
    # Row splits are only for world_size=1. Multi-rank stays one tile: each
    # tile calls barrier_all() and tile ids are not synced across ranks.
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)
    _include_default_candidate = True

    def _shape(self, problem):
        if len(problem.inputs) != 1 or len(problem.outputs) != 1:
            raise ValueError("all_gather expects 1 input and 1 output")
        (local,) = problem.inputs
        (output,) = problem.outputs
        if local.ndim != 2 or output.ndim != 2:
            raise ValueError(
                "all_gather expects local[M, N] and output[M, N * WORLD_SIZE]"
            )
        m, n = map(int, local.shape)
        world_size = _world_size(problem)
        gathered = (m, n * world_size)
        if any(d <= 0 or d > 2**31 - 1 for d in (m, n, world_size)):
            raise ValueError("all_gather dimensions must be positive int32 values")
        if tuple(output.shape) != gathered:
            raise ValueError(
                "all_gather output must have shape " f"[M, N * WORLD_SIZE] = {gathered}"
            )
        if local.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("all_gather local must be BF16, FP16, or FP32")
        if output.dtype != local.dtype:
            raise ValueError("all_gather output dtype must match local")
        if local.device != output.device:
            raise ValueError("all_gather tensors must be on the same device")
        if local.device.type not in ("cpu", "npu"):
            raise ValueError("all_gather expects CPU metadata or NPU tensors")
        if not local.is_contiguous() or not output.is_contiguous():
            raise ValueError("all_gather tensors must be contiguous")
        return m, n

    def _default_geometry(self, problem):
        """One tile owns the full local row count so barrier_all runs once."""
        m, _ = self._shape(problem)
        return {"TILE_ROWS": max(m, 1)}

    def _geometry_candidates(self, problem, inner_block):
        """Multi-rank has no tile-level sync, so only TILE_ROWS=M is valid."""
        if _world_size(problem) > 1:
            return (self._default_geometry(problem),)
        return super()._geometry_candidates(problem, inner_block)

    def resolve(self, problem, selection):
        """Dispatch one tile when ranks must share a single barrier_all()."""
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        world_size = _world_size(problem)
        tilecnt = cdiv(m, tile_rows)
        if world_size > 1 and tilecnt != 1:
            raise ValueError(
                "multi-rank all_gather must use one tile (TILE_ROWS >= M) "
                "until tiles can synchronize across ranks; "
                f"got TILE_ROWS={tile_rows} for M={m}"
            )
        return RuntimeTiling(
            args={"M": m, "N": n, "TILE_ROWS": tile_rows},
            tilecnt=tilecnt,
        )

    def estimate_resources(self, problem, inner_block):
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        sizes = [int(t.element_size()) for t in (*problem.inputs, *problem.outputs)]
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=rows * cols * sum(sizes) * self.buffer_depths["ub"],
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        """Count BLOCK_M x BLOCK_N trips over each rank's column shard."""
        del runtime
        m, n = self._shape(problem)
        world_size = _world_size(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        tiles = cdiv(m, tile_rows)
        executed_rows = tiles * cdiv(tile_rows, block_m) * block_m
        executed_cols = cdiv(n, block_n) * block_n
        logical = world_size * m * n
        executed = executed_rows * executed_cols * world_size
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=cdiv(tile_rows, block_m) * block_m * executed_cols * world_size,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        """local is the row window; output is the same rows across world*N."""
        rows = int(resolved.runtime.args["TILE_ROWS"])
        start = int(tile_id) * rows
        n = int(resolved.runtime.args["N"])
        if role == "input" and index == 0:
            return TileFootprint((start, 0), (rows, n))
        if role == "output" and index == 0:
            return TileFootprint((start, 0), (rows, int(tensor.shape[1])))
        return None


ALL_GATHER = AllGatherSpec()
TILING_SPECS = (ALL_GATHER,)
