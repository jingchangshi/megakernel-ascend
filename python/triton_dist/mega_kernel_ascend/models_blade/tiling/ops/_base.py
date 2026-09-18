# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Reusable base behavior for Blade tiling plugins."""
from __future__ import annotations

from typing import Iterable, Mapping

from ..types import (
    RuntimeTiling,
    TileFootprint,
    TilingProblem,
    TilingRequest,
    TilingSelection,
    WorkEstimate,
    cdiv,
)
from ._selection import fixed_inner_candidates, fixed_selection, merge_geometry


class FixedInnerBlockSpec:
    """Provide the common selection flow for a fixed compiled InnerBlock."""

    def _default_geometry(
        self, problem: TilingProblem
    ) -> Mapping[str, int]:
        """Return the geometry used when the caller supplies no geometry pin."""
        raise NotImplementedError

    def _geometry_candidates(
        self,
        problem: TilingProblem,
        inner_block: Mapping[str, int],
    ) -> Iterable[Mapping[str, int]]:
        """Return ordered geometry candidates compatible with an InnerBlock."""
        raise NotImplementedError

    def baseline(
        self, problem: TilingProblem, request: TilingRequest
    ) -> TilingSelection:
        """Combine the fixed InnerBlock with the default or pinned geometry."""
        return fixed_selection(
            request,
            self.contract,
            self.fixed_inner_block,
            self._default_geometry(problem),
        )

    def generate_inner_blocks(
        self, problem: TilingProblem, request: TilingRequest
    ) -> tuple[Mapping[str, int], ...]:
        """Return the fixed InnerBlock after validating caller assertions."""
        del problem
        return fixed_inner_candidates(
            request, self.contract, self.fixed_inner_block)

    def generate_tile_geometries(
        self,
        problem: TilingProblem,
        inner_block: Mapping[str, int],
        request: TilingRequest,
    ) -> tuple[Mapping[str, int], ...]:
        """Apply caller pins to ordered geometry candidates and deduplicate them."""
        return merge_geometry(
            request,
            self.contract,
            self._geometry_candidates(problem, inner_block),
        )


class RowTilingSpec(FixedInnerBlockSpec):
    """Share shape, candidate, resolve, work, and footprint logic for row tiles."""

    default_cores = 24
    _row_tiles: tuple[int, ...] = ()
    _include_default_candidate = False

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """Return the leading row count and trailing column width."""
        ref = problem.outputs[0] if problem.outputs else problem.inputs[0]
        if ref.ndim < 2:
            raise ValueError(
                f"{self.key} expects a 2-D tensor, got {tuple(ref.shape)}")
        return int(ref.shape[0]), int(ref.shape[-1])

    def _default_geometry(
        self, problem: TilingProblem
    ) -> Mapping[str, int]:
        """Distribute rows across the default core count for baseline dispatch."""
        m, _ = self._shape(problem)
        tile_rows = cdiv(m, min(m, self.default_cores)) if m else 1
        return {"TILE_ROWS": tile_rows}

    def _geometry_candidates(
        self,
        problem: TilingProblem,
        inner_block: Mapping[str, int],
    ) -> Iterable[Mapping[str, int]]:
        """Generate row windows for one, two, and four waves plus fixed fallbacks."""
        del inner_block
        m, _ = self._shape(problem)
        active = max(min(
            problem.intended_block_dim,
            (problem.hardware.aiv_count if problem.hardware else None)
            or problem.intended_block_dim,
        ), 1)
        derived = [max(1, cdiv(m, waves * active)) for waves in (1, 2, 4)]
        baseline = (
            (int(self._default_geometry(problem)["TILE_ROWS"]),)
            if self._include_default_candidate else ()
        )
        return (
            {"TILE_ROWS": rows}
            for rows in (*baseline, *derived, *self._row_tiles)
        )

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Derive row runtime arguments and tile count from the selected geometry."""
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        return RuntimeTiling(
            args={"M": m, "N": n, "TILE_ROWS": tile_rows},
            tilecnt=cdiv(m, tile_rows),
        )

    def _work_tile_volume(
        self, selection: TilingSelection, tile_rows: int
    ) -> int:
        """Return the per-tile work volume used by analytical ordering."""
        del selection
        return tile_rows

    def estimate_work(
        self,
        problem: TilingProblem,
        selection: TilingSelection,
        runtime: RuntimeTiling,
    ) -> WorkEstimate:
        """Estimate logical work and padding introduced by the row window."""
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        padding_rows = cdiv(m, tile_rows) * tile_rows - m
        return WorkEstimate(
            logical_work=m * n,
            executed_work=(m + padding_rows) * n,
            tile_volume=self._work_tile_volume(selection, tile_rows),
            padding=padding_rows,
        )

    def tile_footprint(
        self,
        resolved,
        tile_id: int,
        tensor,
        *,
        role: str = "input",
        index: int = 0,
    ):
        """Describe the contiguous row window touched by one tile."""
        del role, index
        rows = int(resolved.runtime.args["TILE_ROWS"])
        shape = tuple(int(x) for x in tensor.shape)
        if len(shape) < 2:
            return TileFootprint.whole(tensor)
        if shape[0] != int(resolved.runtime.args["M"]):
            return None
        return TileFootprint(
            (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )
