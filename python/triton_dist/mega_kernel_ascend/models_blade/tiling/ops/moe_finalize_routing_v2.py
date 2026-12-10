# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Native CutH tiling for the TD BF16 MoE finalize kernel."""
from dataclasses import dataclass, replace

import torch

from ..types import TileFootprint, TilingContract, TilingSelection, WorkEstimate
from ._selection import fixed_inner_candidates, fixed_selection
from .ascendc.ascendc_moe_finalize_routing_v2 import AscendCMoeFinalizeRoutingV2RowsSpec


@dataclass(frozen=True)
class MoeFinalizeRoutingSpec(AscendCMoeFinalizeRoutingV2RowsSpec):
    key = "moe_finalize_routing_v2.rows"
    policy_version = "native-cuth-v1"
    contract = TilingContract(
        packed_layout=AscendCMoeFinalizeRoutingV2RowsSpec.contract.packed_layout,
        inner_block_fields=frozenset({"BLOCK_H"}),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )

    def _plan(self, problem):
        tokens, hidden = self._shape(problem)
        attrs, inputs, out = problem.semantic_attrs, problem.inputs, problem.outputs[0]
        if not (tokens > 0 and out.dtype == torch.bfloat16 and hidden > 0 and hidden % 16 == 0 and out.data_ptr() % 32 == 0
                and attrs["skip2_null"] and attrs["bias_null"] and attrs["round_routed_before_skip"]
                and attrs["drop_pad_mode"] == 0 and attrs["moe_scale"] == 2.5
                and inputs[0].shape[0] == tokens * 8 and not attrs["scales_null"]
                and inputs[5].dtype == torch.float32 and tuple(inputs[5].shape) == (tokens, 8)):
            raise ValueError("TD finalize requires nonempty aligned BF16 Top-8 CutH with FP32 scales")
        # CutH uses skip1 geometry even when GLM has no residual. The
        # kernel adds zero for that case and never reads the placeholder.
        native_inputs = list(inputs)
        if attrs["skip1_null"]:
            native_inputs[2] = out  # Host descriptor only; CutH uses the output row shape.
        native_problem = replace(problem, inputs=tuple(native_inputs), semantic_attrs={
            **attrs, "skip2_is_null": 1, "bias_is_null": 1})
        native = super().resolve(native_problem, TilingSelection({}, {}))
        args = native.args
        if (native.tilecnt <= 0 or args["tilingKey"] != 20033 or args["K"] != 8
                or args["roundRoutedBeforeSkip"] != 1
                or max(args["normalCoreHandleNumPerLoop"], args["tailCoreHandleNumPerLoop"]) != 1):
            raise ValueError("TD moe_finalize_routing_v2 requires native BF16 Top-8 CutH key 20033, one row per loop")
        width = max(1, native.args["normalH"], native.args["unnormalH"])
        selection = TilingSelection({"BLOCK_H": 1 << (width - 1).bit_length()},
                                    {"TILE_ROWS": native.args["TILE_ROWS"]})
        return native, selection

    def baseline(self, problem, request):
        _, native = self._plan(problem)
        return fixed_selection(request, self.contract, native.inner_block, native.tile_geometry)

    def generate_inner_blocks(self, problem, request):
        _, native = self._plan(problem)
        return fixed_inner_candidates(request, self.contract, native.inner_block)

    def _geometry_candidates(self, problem, inner_block):
        _, native = self._plan(problem)
        return (native.tile_geometry,)

    def resolve(self, problem, selection):
        runtime, native = self._plan(problem)
        if selection != native:
            raise ValueError(f"TD CutH requires native tiling {native}, got {selection}")
        return runtime

    def estimate_work(self, problem, selection, runtime):
        if runtime.args["totalRowNum"] == 0:
            return WorkEstimate(0, 0, 0, 0)
        return super().estimate_work(problem, selection, runtime)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        if resolved.runtime.args["totalRowNum"] == 0:
            empty = (0,) * len(tensor.shape)
            return TileFootprint(empty, empty)
        return super().tile_footprint(resolved, tile_id, tensor, role=role, index=index)


MOE_FINALIZE_ROUTING_V2 = MoeFinalizeRoutingSpec()
TILING_SPECS = (MOE_FINALIZE_ROUTING_V2,)
