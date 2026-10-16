# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route arg_max_v2 (bitcode entry).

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
from ._contracts import ascendc_arg_max_v2_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_ARG_MAX_V2_V1 = ascendc_arg_max_v2_contract()


@dataclass(frozen=True)
class AscendCArgMaxV2RowsSpec(RowTilingSpec):
    """Single-task scheduling whose packed args are
    ArgMaxV2OpArgs (vendor-tiling passthrough)."""

    key = "ascendc_arg_max_v2.rows"
    policy_version = "v1"
    contract = ASCENDC_ARG_MAX_V2_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC entry is vendor bitcode and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """Output token_ids is 1-D [batch]: rows = dim 0."""
        ref = problem.outputs[0] if problem.outputs else problem.inputs[0]
        return int(ref.shape[0]), 1

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the add_rms_norm spec for the pattern).

        dim/keepdim ride as attrs for op-contract completeness; the
        current vendor tiling/kernel read neither (the kernel is
        hard-wired to the last dimension)."""
        del selection
        attrs = {}
        if problem.semantic_attrs:
            attrs["dim"] = int(problem.semantic_attrs.get("dim", -1))
            attrs["keepdim"] = int(problem.semantic_attrs.get("keepdim", 0))
        ctx = make_ctx("arg_max_v2", list(problem.inputs), list(problem.outputs),
                       attrs=attrs)
        ext = load_op_tiling_ext("arg_max_v2")
        td, _ = ext.arg_max_v2_tiling(ctx)
        return RuntimeTiling(
            args={
                "aSize": int(td.aSize),
                "cutASize": int(td.cutASize),
                "rSize": int(td.rSize),
                "cutRSize": int(td.cutRSize),
                "nextASize": int(td.nextASize),
                "cutNextASize": int(td.cutNextASize),
                "realCoreNum": int(td.realCoreNum),
                "blkFactor": int(td.blkFactor),
                "blkTailFactor": int(td.blkTailFactor),
                "tilingMode": int(td.tilingMode),
                "aRaMode": int(td.aRaMode),
                "workspaceSize": int(td.workspaceSize),
                "TILE_ROWS": int(td.batch),
                "vocabSize": int(td.vocabSize),
                "dim": int(td.dim),
                "keepdim": int(td.keepdim),
                "strideBatch": int(td.strideBatch),
                "inputDtype": int(td.inputDtype),
                "outputDtype": int(td.outputDtype),
                "elementSize": int(td.elementSize),
            },
            tilecnt=max(1, int(td.realCoreNum)),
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
        """Single task (realCoreNum = 1) covering the whole batch:
        whole-tensor footprint for logits and token_ids."""
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


ASCENDC_ARG_MAX_V2_ROWS = AscendCArgMaxV2RowsSpec()
TILING_SPECS = (ASCENDC_ARG_MAX_V2_ROWS,)
