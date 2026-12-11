# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Vendor UB-local MoE epilogues; lanes stripe runtime token/expert/N jobs."""
from dataclasses import dataclass
from types import MappingProxyType
import torch

from ...types import PackedLayout, ResourceEstimate, RuntimeTiling, TileFootprint, TilingContract
from .._base import RowTilingSpec
from ._contracts import _f32_bits
from ._ext_loader import load_op_tiling_ext, make_ctx


CONTRACT = TilingContract(
    packed_layout=PackedLayout(fields=(
        "m:i64", "n:i64", "k:i64", "numExperts:i64", "lanes:i64", "topk:i64",
        "hasSkip:i64", "dumpIntermediates:i64", "routedScale", "pipelineDepth", "tileN", ":pad4")),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


@dataclass(frozen=True)
class GroupedMatmulUbSpec(RowTilingSpec):
    key: str
    wire_name: str
    policy_version = "v1"
    contract = CONTRACT
    engine = "aic"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1,)

    def resolve(self, problem, selection):
        del selection
        gateup = "gateup" in self.wire_name
        if len(problem.inputs) != (7 if gateup else 11) or len(problem.outputs) != (5 if gateup else 2):
            raise ValueError("UB MoE input/output ports differ from the native kernel ABI")
        if (len(problem.inputs[0].shape) != 2 or len(problem.inputs[1].shape) != 5
                or problem.inputs[0].dtype != torch.float8_e4m3fn
                or problem.inputs[1].dtype != torch.uint8):
            raise ValueError("UB MoE requires FP8[M,K] activations and packed uint8 W4 weights")
        attrs = dict(problem.semantic_attrs)
        m, k = map(int, problem.inputs[0].shape)
        n = int(problem.inputs[1].shape[2]) * int(problem.inputs[1].shape[3])
        if gateup:
            attrs.setdefault("fused_tile_count", min(32, m * ((n // 2 + 255) // 256)))
        else:
            tokens = int(problem.inputs[9].shape[0])
            # Same balanced-wave N512 policy as the vendor model.
            wide_tasks = tokens * (n // 512)
            tile_n = 512 if n % 512 == 0 and k <= 256 and wide_tasks >= 32 and wide_tasks % 32 == 0 else 256
            attrs.setdefault("fused_tile_n", tile_n)
            attrs.setdefault("fused_tile_count", min(32, tokens * ((n + tile_n - 1) // tile_n)))
        ctx = make_ctx(self.wire_name, problem.inputs, problem.outputs, attrs=attrs)
        ext = load_op_tiling_ext(self.wire_name)
        td, tiles = getattr(ext, self.wire_name + "_tiling")(ctx)
        args = {name: int(getattr(td, name)) for name in (
            "m", "n", "k", "numExperts", "lanes", "topk", "hasSkip",
            "dumpIntermediates", "pipelineDepth", "tileN")}
        args["routedScale"] = _f32_bits(td.routedScale)
        assert int(tiles[0]["repeat"]) == args["lanes"]
        return RuntimeTiling(args=args, tilecnt=args["lanes"])

    def estimate_resources(self, problem, inner_block):
        del problem, inner_block
        return ResourceEstimate(engine=self.engine, ub_bytes=240 * 1024)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        # Active expert counts, group prefixes and inverse row maps are device
        # values. Mirror the vendor coarse schema, including every lane.
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


GATEUP = GroupedMatmulUbSpec("tiled_grouped_matmul_gateup_swiglu_ub_w4a8.rows",
                           "tiled_grouped_matmul_gateup_swiglu_ub_w4a8")
FINALIZE = GroupedMatmulUbSpec("tiled_grouped_matmul_finalize_ub_w4a8.rows",
                             "tiled_grouped_matmul_finalize_ub_w4a8")
TILING_SPECS = (GATEUP, FINALIZE)
