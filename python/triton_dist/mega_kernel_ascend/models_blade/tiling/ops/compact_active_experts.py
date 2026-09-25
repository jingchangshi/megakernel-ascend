# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single-tile expert compaction; packed ABI is int32 [NUM_EXPERTS]."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    WorkEstimate,
    cdiv,
)
from ._base import FixedInnerBlockSpec


COMPACT_ACTIVE_EXPERTS_CONTRACT = TilingContract(
    packed_layout=PackedLayout(fields=("NUM_EXPERTS",)),
    inner_block_fields=frozenset({"BLOCK_N"}),
    # Compaction owns the entire input; there is no outer tiling choice.
    tile_geometry_fields=frozenset(),
)


@dataclass(frozen=True)
class CompactActiveExpertsSpec(FixedInnerBlockSpec):
    """Keep stable compaction on tile zero with bounded local tensor buffers."""

    key = "compact_active_experts.single"
    policy_version = "v3"
    contract = COMPACT_ACTIVE_EXPERTS_CONTRACT
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_N": 128})

    def _shape(self, problem):
        counts = problem.inputs[0]
        if counts.ndim != 1:
            raise ValueError(f"{self.key} expects 1-D counts")
        n = int(counts.numel())
        if not 0 <= n <= 2**31 - 1:
            raise ValueError("NUM_EXPERTS must fit nonnegative int32")
        output = problem.outputs[0]
        if output.ndim != 1 or int(output.numel()) != n + 1:
            raise ValueError("active_experts must have shape (num_experts + 1,)")
        return n

    def _default_geometry(self, problem):
        del problem
        return {}

    def _geometry_candidates(self, problem, inner_block):
        del problem, inner_block
        return ({},)

    def resolve(self, problem, selection):
        del selection
        # An empty input still needs tile zero to write output[0] = 0.
        return RuntimeTiling(args={"NUM_EXPERTS": self._shape(problem)}, tilecnt=1)

    def estimate_resources(self, problem, inner_block):
        block_n = int(inner_block["BLOCK_N"])
        # Counts, packed int32 IDs, loop-carried buffer copies, and conservative
        # address/mask temporaries. Capacity is independent of num_experts.
        ub_bytes = block_n * (int(problem.inputs[0].element_size()) + 6 * 4 + 8 + 1) + 4
        return ResourceEstimate(engine=self.engine, ub_bytes=ub_bytes,
                                aiv_parallelism_limit=1)

    def estimate_work(self, problem, selection, runtime):
        del runtime
        n = self._shape(problem)
        block_n = int(selection.inner_block["BLOCK_N"])
        # Include the scalar count store even when there are no experts.
        logical = n + 1
        # Account for vector copy/initialization capacity in the final chunk;
        # the scalar scan itself only visits valid count elements.
        executed = cdiv(n, block_n) * block_n + 1
        return WorkEstimate(logical, executed, executed, executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        del resolved, role, index
        if tile_id != 0:
            return None
        # The output prefix length depends on values at runtime. Conservatively
        # cover its full capacity when constructing graph dependencies.
        return TileFootprint.whole(tensor)


COMPACT_ACTIVE_EXPERTS = CompactActiveExpertsSpec()
TILING_SPECS = (COMPACT_ACTIVE_EXPERTS,)
