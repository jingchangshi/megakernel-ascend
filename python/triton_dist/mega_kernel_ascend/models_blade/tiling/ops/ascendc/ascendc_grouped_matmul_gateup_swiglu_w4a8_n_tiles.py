# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for AscendC grouped_matmul_gateup_swiglu_w4a8 with paired N-block partitioning."""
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
from ._contracts import ascendc_grouped_matmul_gateup_swiglu_w4a8_n_tiles_contract, _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx
from ._moe_partition import moe_partition_footprint

V1 = ascendc_grouped_matmul_gateup_swiglu_w4a8_n_tiles_contract()


@dataclass(frozen=True)
class GroupedMatmulGateupSwigluW4a8NTilesSpec(RowTilingSpec):
    """Fixed-worker active-expert x paired-N-tile scheduling for W4A8 GateUp+SwiGLU."""

    key = "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles.rows"
    policy_version = "v1.expert-n-tiles-v1"
    contract = V1
    engine = "aic"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        del selection
        dispatch_workers = problem.semantic_attrs.get("dispatch_workers")
        if dispatch_workers is None:
            raise ValueError(
                "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles requires explicit dispatch_workers"
            )
        block_n = int(problem.semantic_attrs.get("block_n", 256))
        num_partitions = int(problem.semantic_attrs.get("num_partitions", 1))
        attrs = {
            "dispatch_workers": int(dispatch_workers),
            "block_n": block_n,
            "num_partitions": num_partitions,
        }
        ctx = make_ctx(
            "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
            list(problem.inputs),
            list(problem.outputs),
            attrs=attrs,
        )
        ext = load_op_tiling_ext("tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles")
        td, tiles = ext.tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles_tiling(ctx)
        return RuntimeTiling(
            args={
                "M": int(td.M), "N": int(td.N), "K": int(td.K),
                "numGroups": int(td.numGroups),
                "dispatchWorkers": int(td.dispatchWorkers),
                "blockN": int(td.blockN),
                "numPartitions": int(td.numPartitions),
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
        del inner_block, problem
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=192 * 1024,
            aiv_parallelism_limit=None,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Partition GateUp quantized outputs & ready signal when numPartitions > 1."""
        if role == "output" and index in (1, 2, 4):
            num_groups = int(resolved.runtime.args.get("numGroups", 0))
            workers = int(resolved.runtime.args.get("dispatchWorkers", 0))
            parts = int(resolved.runtime.args.get("numPartitions", 1))
            if parts > 1 and workers >= parts and workers % parts == 0:
                return moe_partition_footprint(
                    tensor,
                    num_groups=num_groups,
                    num_partitions=parts,
                    partition_id=int(tile_id) // (workers // parts),
                )
        return TileFootprint.whole(tensor)


ROWS = GroupedMatmulGateupSwigluW4a8NTilesSpec()
TILING_SPECS = (ROWS,)
