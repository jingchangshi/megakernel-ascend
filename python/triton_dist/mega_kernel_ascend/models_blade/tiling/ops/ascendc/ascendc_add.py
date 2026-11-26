# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route add (bitcode add_impl entry)."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ...types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingProblem,
    TilingSelection,
    cdiv,
)
from .._base import RowTilingSpec
from ._contracts import ascendc_add_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_ADD_V1 = ascendc_add_contract()


@dataclass(frozen=True)
class AscendCAddRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are AddOpTilingData."""

    key = "ascendc_add.rows"
    policy_version = "v1"
    contract = ASCENDC_ADD_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC entry is vendor bitcode and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim and derive the tile count.
        """
        del selection  # geometry is vendor-owned; see class docstring
        ctx = make_ctx("add", list(problem.inputs), list(problem.outputs))
        ext = load_op_tiling_ext("add")
        td, _ = ext.add_tiling(ctx)
        return RuntimeTiling(
            args={
                "dtypeKey": int(td.dtypeKey),
                "M": int(td.numRow),
                "N": int(td.numCol),
                "TILE_ROWS": int(td.blockRows),
                "x2Broadcast": int(td.x2Broadcast),
            },
            tilecnt=cdiv(int(td.numRow), int(td.blockRows)),
        )

    def estimate_resources(self, problem, inner_block):
        """Model add_impl's UB: 3 queues (x1/x2/y) x depth 2 x one row.

        The device streams row by row (ubFactor = numCol), so per-tile UB is
        independent of the row window.
        """
        del inner_block
        _, n = self._shape(problem)
        elem = int(problem.inputs[0].element_size())
        row_bytes = (n * elem + 31) // 32 * 32
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=3 * self.buffer_depths["ub"] * row_bytes,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        # Source add schema deliberately reads all of x2, including the
        # non-broadcast case; only x1 and y use the output's row partition.
        if role == "input" and index == 1:
            return TileFootprint.whole(tensor)
        return super().tile_footprint(resolved, tile_id, tensor, role=role, index=index)


ASCENDC_ADD_ROWS = AscendCAddRowsSpec()
TILING_SPECS = (ASCENDC_ADD_ROWS,)
