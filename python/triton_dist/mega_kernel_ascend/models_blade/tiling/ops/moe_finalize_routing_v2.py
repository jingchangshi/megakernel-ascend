# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Token-row and hidden-column tiling for MoE finalize routing."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..hardware import fits_hardware
from ..types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    PackedLayout,
    TilingProblem,
    TilingSelection,
    WorkEstimate,
    cdiv,
)
from ._base import RowTilingSpec
from ._selection import fixed_inner_candidates, fixed_selection


def moe_finalize_routing_contract() -> TilingContract:
    """Create the MoE finalize-routing parameter-role and runtime ABI contract.

    The device reads the int32 args in exactly this order: token count, hidden
    width, routed-expert count, rows per tile, then the optional-input and
    rounded-routing mode flags.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=(
                "M", "H", "K", "TILE_ROWS",
                "SKIP1_NULL", "SKIP2_NULL", "BIAS_NULL", "SCALES_NULL",
                "ROUND_ROUTED",
            ),
        ),
        # Values compiled into the kernel's inner row/column loops.
        inner_block_fields=frozenset({"BLOCK_M", "BLOCK_H"}),
        # Rows per window; its hidden columns can be distributed across tiles.
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def _semantic(problem: TilingProblem) -> dict:
    """Read the make_* flags off the tiling problem semantic attrs."""
    attrs = problem.semantic_attrs or {}
    return {
        "skip1_null": int(attrs.get("skip1_null", 0)),
        "skip2_null": int(attrs.get("skip2_null", 0)),
        "bias_null": int(attrs.get("bias_null", 0)),
        "scales_null": int(attrs.get("scales_null", 0)),
        "round_routed": int(attrs.get("round_routed_before_skip", 0)),
    }


def _column_tiles(hidden, tile_rows, inner_block):
    width = inner_block["BLOCK_H"]
    if inner_block["BLOCK_M"] != 1 or width not in (1024, 2048):
        return 1
    if tile_rows != 1 or hidden % 32 or hidden <= width:
        raise ValueError("column tiling requires a supported width and TILE_ROWS=1")
    return cdiv(hidden, width)


@dataclass(frozen=True)
class MoeFinalizeRoutingSpec(RowTilingSpec):
    """Row-token scheduling and resident UB model for moe_finalize_routing_v2."""

    key = "moe_finalize_routing_v2.rows"
    policy_version = "v1"
    contract = moe_finalize_routing_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_H": 256})
    _row_tiles = (1, 2, 4, 8)
    _include_default_candidate = True

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """Return the token count and hidden width from the output tensor."""
        ref = problem.outputs[0]
        if ref.ndim < 2:
            raise ValueError(
                f"{self.key} expects a 2-D output, got {tuple(ref.shape)}")
        return int(ref.shape[0]), int(ref.shape[-1])

    def _route_k(self, problem: TilingProblem, tokens: int) -> int:
        """Derive the per-token routed-expert count from the input shapes.

        Mirrors the AscendC tiling: K comes from scales, else from
        expert_idx, else from src_to_dst.numel() / tokens (both supported
        layouts flatten to K * tokens entries).
        """
        sem = _semantic(problem)
        if not sem["scales_null"]:
            return int(problem.inputs[5].shape[1])
        if not sem["bias_null"]:
            return int(problem.inputs[6].shape[1])
        return max(1, int(problem.inputs[1].shape[0]) // tokens) if tokens else 0

    def _inner_block(self, problem, request):
        tokens, hidden = self._shape(problem)
        width = request.get("BLOCK_H")
        workers = max(1, problem.intended_block_dim)
        if (hidden % 32 == 0 and request.get("TILE_ROWS") in (None, 1)
                and request.get("BLOCK_M") in (None, 1)
                and tokens > 0 and (tokens < workers or request.get("BLOCK_M") == 1 or width in (1024, 2048))):
            # Split a wide row if token parallelism alone leaves AIVs idle.
            if width is None:
                target = cdiv(hidden, max(1, workers // tokens))
                width = min(2048, max(1024, 1 << (target - 1).bit_length()))
            if width in (1024, 2048) and width < hidden:
                block = {"BLOCK_M": 1, "BLOCK_H": width}
                if problem.hardware is None or fits_hardware(problem.hardware, self.estimate_resources(problem, block))[0]:
                    return block
        return self.fixed_inner_block

    def baseline(self, problem, request):
        block = self._inner_block(problem, request)
        geometry = {"TILE_ROWS": 1} if block["BLOCK_M"] == 1 else self._default_geometry(problem)
        return fixed_selection(request, self.contract, block, geometry)

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self._inner_block(problem, request))

    def _geometry_candidates(self, problem, inner_block):
        if inner_block["BLOCK_M"] == 1:
            return ({"TILE_ROWS": 1},)
        return super()._geometry_candidates(problem, inner_block)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Derive the runtime args and tile count for the selected geometry."""
        tokens, hidden = self._shape(problem)
        k = self._route_k(problem, tokens)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        sem = _semantic(problem)
        columns = _column_tiles(hidden, tile_rows, selection.inner_block)
        return RuntimeTiling(
            args={
                "M": tokens,
                "H": hidden,
                "K": k,
                "TILE_ROWS": tile_rows,
                "SKIP1_NULL": sem["skip1_null"],
                "SKIP2_NULL": sem["skip2_null"],
                "BIAS_NULL": sem["bias_null"],
                "SCALES_NULL": sem["scales_null"],
                "ROUND_ROUTED": sem["round_routed"],
            },
            tilecnt=max(1, cdiv(tokens, tile_rows) * columns),
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        args = resolved.runtime.args
        if args["M"] == 0:
            empty = (0,) * len(tensor.shape)
            return TileFootprint(empty, empty)
        rows = args["TILE_ROWS"]
        column_tiles = _column_tiles(args["H"], rows, resolved.inner_block)
        row_tile, stripe = divmod(tile_id, column_tiles)
        row = row_tile * rows
        rows = min(rows, args["M"] - row)
        width = args["H"] if column_tiles == 1 else resolved.inner_block["BLOCK_H"]
        col = stripe * width
        width = min(width, args["H"] - col)
        if role == "output" or (index == 2 and not args["SKIP1_NULL"]) or (index == 3 and not args["SKIP2_NULL"]):
            return TileFootprint((row, col), (rows, width))
        if index == 0 or (index == 4 and not args["BIAS_NULL"]):
            # Permuted source and expert-bias rows are runtime data.
            return TileFootprint((0, col), (int(tensor.shape[0]), width))
        if (index == 5 and not args["SCALES_NULL"]) or (index == 6 and not args["BIAS_NULL"]):
            return TileFootprint((row, 0), (rows, args["K"]))
        return TileFootprint.whole(tensor)

    def estimate_resources(self, problem, inner_block):
        """Budget a single row stripe, including routed inputs and FP32 temporaries."""
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=64 * inner_block["BLOCK_H"] + 128,
            aiv_parallelism_limit=problem.hardware.aiv_count if problem.hardware else None,
        )

    def estimate_work(
        self, problem: TilingProblem, selection: TilingSelection,
        runtime: RuntimeTiling,
    ) -> WorkEstimate:
        """Count scalar rows and column lanes executed by each dispatch tile."""
        tokens, hidden = self._shape(problem)
        width = int(selection.inner_block["BLOCK_H"])
        padded = cdiv(hidden, width) * width
        rows = selection.tile_geometry["TILE_ROWS"]
        columns = _column_tiles(hidden, rows, selection.inner_block)
        volume = min(tokens, rows) * (width if columns > 1 else padded)
        return WorkEstimate(tokens * hidden, tokens * padded, volume, tokens * (padded - hidden))


MOE_FINALIZE_ROUTING_V2 = MoeFinalizeRoutingSpec()
TILING_SPECS = (MOE_FINALIZE_ROUTING_V2,)
