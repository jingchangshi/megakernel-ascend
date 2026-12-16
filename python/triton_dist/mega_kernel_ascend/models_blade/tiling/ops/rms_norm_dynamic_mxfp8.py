# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling for fused FP32 RMSNorm and dynamic MXFP8 quantization."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import ResourceEstimate, TileFootprint, WorkEstimate, cdiv, normalize_request
from ._base import RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_inner_candidates, fixed_selection


MX_BLOCK_SIZE = 32


@dataclass(frozen=True)
class RmsNormDynamicMxfp8Spec(RowTilingSpec):
    """Whole-row reduction scheduling with streamed column blocks."""

    key = "rms_norm_dynamic_mxfp8.rows"
    policy_version = "v6"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8, 16)
    _include_default_candidate = True

    def _requested_inner(self, problem, request):
        # Defaults belong in selection, after configs and explicit constraints
        # have been combined. They must not become builder-level assertions.
        request = normalize_request(request, self.contract)
        inner = dict(self.fixed_inner_block)
        if self._shape(problem)[1] == 2048:
            inner["BLOCK_M"] = 1
        block_m = int((request.inner_block or {}).get("BLOCK_M", inner["BLOCK_M"]))
        if block_m not in (1, 8):
            raise ValueError("rms_norm_dynamic_mxfp8 supports BLOCK_M=1 or 8")
        inner["BLOCK_M"] = block_m
        if self._shape(problem)[1] == 2048 and block_m == 1:
            inner["BLOCK_N"] = 2048
        block_n = int((request.inner_block or {}).get("BLOCK_N", inner["BLOCK_N"]))
        if block_n not in (256, 512, 1024, 2048):
            raise ValueError("rms_norm_dynamic_mxfp8 supports BLOCK_N=256, 512, 1024 or 2048")
        if block_n != 256 and block_m != 1:
            raise ValueError("larger RMSNorm column blocks require BLOCK_M=1")
        inner["BLOCK_N"] = block_n
        return inner

    def baseline(self, problem, request):
        return fixed_selection(request, self.contract, self._requested_inner(problem, request),
                               self._default_geometry(problem))

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self._requested_inner(problem, request))

    def estimate_resources(self, problem, inner_block):
        """Estimate the largest live pass-2 block and reduction state."""
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        cells = rows * cols

        # Conservative live set per cell:
        #   FP32 input                 4 bytes
        #   FP32 BF16-boundary value   4 bytes
        #   FP32 gamma                 4 bytes
        #   FP32 normalized value      4 bytes
        #   BF16 normalized value      2 bytes
        #   FP32 quantization value    4 bytes
        #   FP8 output                 1 byte
        #   INT64 offset               8 bytes
        #   Boolean mask               1 byte
        #   Total                     32 bytes
        per_cell = 4 + 4 + 4 + 4 + 2 + 4 + 1 + 8 + 1
        groups = rows * cdiv(cols, MX_BLOCK_SIZE)
        per_group = 4 + 4 + 1 + 4
        per_row = 4 * 3
        # Whole-row staging retains BF16 X across both passes. Include
        # the initial FP32 load as well for a conservative peak live bound.
        cache_bytes = (6 * rows * self._shape(problem)[1]
                       if self._shape(problem)[1] == 2048 and rows == 1 else 0)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=cells * per_cell + groups * per_group + rows * per_row + cache_bytes,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        """Element-stream proxy for X/Gamma reads, Y and scale writes."""
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])

        full_tasks, tail_rows = divmod(m, tile_rows)
        row_blocks = full_tasks * cdiv(tile_rows, block_m) + cdiv(
            tail_rows, block_m
        )
        padded_cols = cdiv(n, block_n) * block_n
        streams = 3 if n == 2048 and block_m == 1 else 4
        logical = streams * m * n + m * cdiv(n, MX_BLOCK_SIZE)
        executed_rows = row_blocks * block_m
        executed = (
            streams * executed_rows * padded_cols
            + executed_rows * cdiv(padded_cols, MX_BLOCK_SIZE)
        )
        largest_rows = cdiv(min(m, tile_rows), block_m) * block_m
        tile_volume = (
            streams * largest_rows * padded_cols
            + largest_rows * cdiv(padded_cols, MX_BLOCK_SIZE)
        )
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=tile_volume,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        """Describe the row window each device task actually touches."""
        del role, index
        args = resolved.runtime.args
        total_rows = int(args["M"])
        cols = int(args["N"])
        tile_rows = int(args["TILE_ROWS"])
        shape = tuple(int(extent) for extent in tensor.shape)
        # The TLA fallback assigns byte-unaligned output rows to tile 0
        # to avoid concurrent stores to a shared 32-byte DMA block.
        if cols % 32 or cdiv(cols, MX_BLOCK_SIZE) % 32:
            if tile_id == 0:
                return TileFootprint.whole(tensor)
            return TileFootprint((0,) * len(shape), (0,) * len(shape))

        row_start = int(tile_id) * tile_rows
        if row_start >= total_rows:
            return None

        if len(shape) < 2:
            return TileFootprint.whole(tensor)
        if shape[0] != total_rows:
            return None
        rows = min(tile_rows, total_rows - row_start)
        return TileFootprint(
            (row_start,) + (0,) * (len(shape) - 1),
            (rows,) + shape[1:],
        )


RMS_NORM_DYNAMIC_MXFP8 = RmsNormDynamicMxfp8Spec()
TILING_SPECS = (RMS_NORM_DYNAMIC_MXFP8,)
