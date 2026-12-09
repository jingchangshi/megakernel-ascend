# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route grouped_matmul_gateup_swiglu_w4a8.

Transparent-forward design (see ascendc_add_rms_norm): the vendor tiling
logic lives ONLY in the C++ tiling func; resolve() calls the prebuilt ext
and forwards its field values verbatim.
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
    cdiv,
)
from .._base import RowTilingSpec
from ._contracts import ascendc_grouped_matmul_gateup_swiglu_w4a8_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx
from ._moe_partition import moe_partition_footprint

V1 = ascendc_grouped_matmul_gateup_swiglu_w4a8_contract()


@dataclass(frozen=True)
class GroupedMatmulGateupSwigluW4a8Spec(RowTilingSpec):
    """Row/whole-tensor scheduling for grouped_matmul_gateup_swiglu_w4a8."""

    key = "tiled_grouped_matmul_gateup_swiglu_w4a8.rows"
    policy_version = "v1"
    contract = V1
    engine = "aic"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC helper is compiled separately and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)


    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim; geometry is
        vendor-owned (see the add_rms_norm spec for the pattern)."""
        del selection
        attrs = {"expert_tile_count": int(problem.semantic_attrs.get(
            "expert_tile_count", 32))}
        ctx = make_ctx("tiled_grouped_matmul_gateup_swiglu_w4a8",
                       list(problem.inputs), list(problem.outputs),
                       attrs=attrs)
        ext = load_op_tiling_ext("tiled_grouped_matmul_gateup_swiglu_w4a8")
        td, tiles = ext.tiled_grouped_matmul_gateup_swiglu_w4a8_tiling(ctx)
        return RuntimeTiling(
            args={
"M": int(td.M), "N": int(td.N), "K": int(td.K),
                "numGroups": int(td.numGroups),
                "matmul_expertTileCount": int(td.matmul_expertTileCount),
                "bs": int(td.bs), "d": int(td.d), "splitD": int(td.splitD),
                "scaleCol": int(td.scaleCol),
                "rowOfFormerBlock": int(td.rowOfFormerBlock),
                "rowOfTailBlock": int(td.rowOfTailBlock),
                "rowLoopOfFormerBlock": int(td.rowLoopOfFormerBlock),
                "rowLoopOfTailBlock": int(td.rowLoopOfTailBlock),
                "rowFactor": int(td.rowFactor),
                "tailRowFactorOfFormerBlock": int(td.tailRowFactorOfFormerBlock),
                "tailRowFactorOfTailBlock": int(td.tailRowFactorOfTailBlock),
                "dLoop": int(td.dLoop), "dFactor": int(td.dFactor),
                "tailDFactor": int(td.tailDFactor),
                "roundScale": int(td.roundScale),
                "outputOrigin": int(td.outputOrigin),
                "clampLimit": _f32_bits(td.clampLimit),
                "hasClampLimit": int(td.hasClampLimit),
                "g": int(td.g), "ubSize": int(td.ubSize),
                "gLoop": int(td.gLoop), "gFactor": int(td.gFactor),
                "tailGFactor": int(td.tailGFactor),
                "coreNum": int(td.coreNum),
                "expertTileCount": int(td.expertTileCount),
            },
            tilecnt=int(tiles[0]["repeat"]),
        )

    def estimate_resources(self, problem, inner_block):
        """Conservative bound; vendor cube/mix modes vary."""
        del inner_block, problem
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=192 * 1024,
            aiv_parallelism_limit=None,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Scope GateUp quantized outputs & ready signal by active-expert lane."""
        if role == "output" and index in (1, 2, 4):
            num_groups = int(resolved.runtime.args.get("numGroups", 0))
            lanes = int(resolved.runtime.args.get("matmul_expertTileCount", 0))
            return moe_partition_footprint(
                tensor,
                num_groups=num_groups,
                num_partitions=lanes,
                partition_id=int(tile_id),
            )
        return TileFootprint.whole(tensor)


ROWS = GroupedMatmulGateupSwigluW4a8Spec()
TILING_SPECS = (ROWS,)
