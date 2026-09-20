# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the scalar-equality kernel.

Runtime ABI (four packed int32 args): args[0]=scalar (data path),
args[1]=element count, args[2]=per-tile block size, args[3]=core count.
Tile i owns the contiguous span
``[i * BLOCK_SIZE, min((i + 1) * BLOCK_SIZE, N))``.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingProblem,
    TilingSelection,
    WorkEstimate,
    cdiv,
)
from ._base import FixedInnerBlockSpec


EQUAL_1D_V1 = TilingContract(
    packed_layout=PackedLayout(
        # The kernel reads packed int32 args at offsets 0..3 in this order.
        fields=("SCALAR_VALUE", "NUM_ELEMENT", "BLOCK_SIZE", "NUM_CORE"),
    ),
    # BLOCK_N is the compiled vector chunk width.
    inner_block_fields=frozenset({"BLOCK_N"}),
    # BLOCK_SIZE is the runtime per-tile contiguous span.
    tile_geometry_fields=frozenset({"BLOCK_SIZE"}),
)


@dataclass(frozen=True)
class Equal1DSpec(FixedInnerBlockSpec):
    """Contiguous per-tile blocks for flat scalar equality."""

    key = "equal.1d"
    policy_version = "v1"
    contract = EQUAL_1D_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_N": 256})
    # Core budget fallback when no hardware profile is available.
    _fallback_cores = 24

    def _shape(self, problem: TilingProblem) -> int:
        """Return the flat element count of the 0/1 mask output."""
        ref = problem.outputs[0] if problem.outputs else problem.inputs[0]
        return int(ref.numel())

    def _max_core(self, problem: TilingProblem) -> int:
        """Derive the core budget from the hardware profile."""
        if problem.hardware is not None and problem.hardware.aiv_count:
            return max(min(int(problem.intended_block_dim),
                           int(problem.hardware.aiv_count)), 1)
        return self._fallback_cores

    def _block_size(self, problem: TilingProblem) -> int:
        """numCore = min(N, maxCore), block = ceil(N / numCore)."""
        n = self._shape(problem)
        num_core = min(n, self._max_core(problem)) or 1
        return max(cdiv(n, num_core), 1)

    def _default_geometry(
        self, problem: TilingProblem
    ) -> MappingProxyType:
        """Return the baseline per-tile block width."""
        return MappingProxyType({"BLOCK_SIZE": self._block_size(problem)})

    def _geometry_candidates(self, problem, inner_block):
        """Order the baseline mapping first, then 2x/4x block coarsening."""
        del inner_block
        baseline = self._block_size(problem)
        return ({"BLOCK_SIZE": baseline * waves} for waves in (1, 2, 4))

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Pack the runtime ABI and dispatch one tile per non-empty block."""
        scalar = (problem.semantic_attrs.get("scalar_value")
                  if problem.semantic_attrs else None)
        if scalar is None:
            raise ValueError(
                f"{self.key} requires semantic_attrs['scalar_value'] "
                "(the build-time scalar attribute)")
        n = self._shape(problem)
        block_size = int(selection.tile_geometry["BLOCK_SIZE"])
        if block_size <= 0:
            raise ValueError(f"BLOCK_SIZE must be positive, got {block_size}")
        # Trim trailing tiles that would own zero elements.
        num_core = max(cdiv(n, block_size), 1)
        return RuntimeTiling(
            args={
                "SCALAR_VALUE": int(scalar),
                "NUM_ELEMENT": n,
                "BLOCK_SIZE": block_size,
                "NUM_CORE": num_core,
            },
            tilecnt=num_core,
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate double-buffered x/y chunks (int32 in, int8 mask out)."""
        block_n = int(inner_block["BLOCK_N"])
        input_bytes = int(problem.inputs[0].element_size())
        ub_bytes = block_n * (input_bytes + 1) * self.buffer_depths["ub"]
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=ub_bytes,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Model BLOCK_N-rounded masked chunks per dispatched tile."""
        del runtime
        n = self._shape(problem)
        block_size = int(selection.tile_geometry["BLOCK_SIZE"])
        block_n = int(selection.inner_block["BLOCK_N"])
        num_core = cdiv(n, block_size)
        per_tile = cdiv(block_size, block_n) * block_n
        executed = num_core * per_tile
        return WorkEstimate(n, executed, per_tile, executed - n)

    def tile_footprint(
        self, resolved, tile_id: int, tensor, *, role: str = "input", index: int = 0
    ):
        """Describe the contiguous flat window owned by one tile."""
        del role, index
        n = int(resolved.runtime.args["NUM_ELEMENT"])
        block_size = int(resolved.runtime.args["BLOCK_SIZE"])
        shape = tuple(int(x) for x in tensor.shape)
        if not shape or int(tensor.numel()) != n:
            return None
        start = int(tile_id) * block_size
        size = min(block_size, n - start)
        if size <= 0:
            return None
        if len(shape) == 1:
            return TileFootprint((start,), (size,))
        # A flat contiguous window may cross higher-dimensional rows;
        # report the whole tensor for dependency analysis.
        return TileFootprint.whole(tensor)


EQUAL_1D = Equal1DSpec()
TILING_SPECS = (EQUAL_1D,)
