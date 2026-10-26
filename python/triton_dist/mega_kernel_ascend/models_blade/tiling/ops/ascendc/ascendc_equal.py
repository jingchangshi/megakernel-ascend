# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route equal (bitcode entry).

Transparent-forward design (see ascendc_add_rms_norm): the vendor
tiling logic lives ONLY in the C++ tiling func; resolve() calls
the prebuilt ext and forwards its field values verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ...types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingProblem,
    TilingSelection,
)
from .._base import RowTilingSpec
from ._contracts import ascendc_equal_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_EQUAL_V1 = ascendc_equal_contract()


@dataclass(frozen=True)
class AscendCEqualRowsSpec(RowTilingSpec):
    """Element-window scheduling whose packed args are
    EqualTilingData (vendor-tiling passthrough)."""

    key = "ascendc_equal.rows"
    policy_version = "v1"
    contract = ASCENDC_EQUAL_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC entry is vendor bitcode and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """1-D [N] tensors: rows = dim 0, no column axis."""
        ref = problem.outputs[0] if problem.outputs else problem.inputs[0]
        return int(ref.shape[0]), 1

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the add_rms_norm spec for the pattern)."""
        del selection
        attrs = {"scalar_value": int(problem.semantic_attrs.get(
            "scalar_value", 0)) if problem.semantic_attrs else 0}
        ctx = make_ctx("equal", list(problem.inputs), list(problem.outputs),
                       attrs=attrs)
        ext = load_op_tiling_ext("equal")
        td, _ = ext.equal_tiling(ctx)
        # The vendor tiling struct stores the scalar as uint32 (int64 ->
        # uint32 cast): a negative scalar comes back as 2**32 + s, which
        # the signed i32 packing would reject. Reinterpret the bits.
        scalar = int(td.scalarValue)
        if scalar >= 2 ** 31:
            scalar -= 2 ** 32
        return RuntimeTiling(
            args={
                "scalarValue": scalar,
                "numElement": int(td.numElement),
                "TILE_ROWS": int(td.blockSize),
                "numCore": int(td.numCore),
            },
            tilecnt=int(td.numCore),
        )

    def estimate_resources(self, problem, inner_block):
        """Conservative UB bound; vendor modes vary."""
        del inner_block, problem
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=192 * 1024,
            aiv_parallelism_limit=None,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """x/y element windows (schema: reads x {dim n}); same dim-0
        window formula for the 1-D input and output."""
        del role, index
        args = resolved.runtime.args
        rows = int(args["TILE_ROWS"])
        shape = tuple(int(v) for v in tensor.shape)
        return TileFootprint(
            (int(tile_id) * rows,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


ASCENDC_EQUAL_ROWS = AscendCEqualRowsSpec()
TILING_SPECS = (ASCENDC_EQUAL_ROWS,)
