# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Contract, row scheduling, and indirect-read footprints for GatherV2."""

from dataclasses import dataclass
from types import MappingProxyType

import torch

from ..types import ResourceEstimate, TileFootprint, WorkEstimate, cdiv
from ._base import RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_selection


@dataclass(frozen=True)
class GatherV2Spec(RowTilingSpec):
    key = "gather_v2.rows"
    policy_version = "v2"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 1, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8, 16, 32)
    _include_default_candidate = True

    def _shape(self, problem):
        if len(problem.inputs) != 2 or len(problem.outputs) != 1:
            raise ValueError("gather_v2 expects 2 inputs and 1 output")
        if problem.semantic_attrs:
            raise ValueError("gather_v2 is an axis-0 lookup with no attributes")
        weight, indices = problem.inputs
        (y,) = problem.outputs
        if weight.ndim != 2 or indices.ndim != 1:
            raise ValueError("gather_v2 expects weight[V, N] and indices[M]")
        v, n = map(int, weight.shape)
        m = int(indices.numel())
        if any(d <= 0 or d > 2**31 - 1 for d in (v, m, n)):
            raise ValueError("gather_v2 dimensions must be positive int32 values")
        if tuple(y.shape) != (m, n):
            raise ValueError("gather_v2 output must have shape [M, N]")
        if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("gather_v2 weight must be BF16, FP16, or FP32")
        if y.dtype != weight.dtype:
            raise ValueError("gather_v2 output dtype must match weight")
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("gather_v2 indices must be int32 or int64")
        tensors = (weight, indices, y)
        if any(t.device != weight.device for t in tensors):
            raise ValueError("gather_v2 tensors must be on the same device")
        if weight.device.type not in ("cpu", "npu"):
            raise ValueError("gather_v2 expects CPU metadata or NPU tensors")
        if any(not t.is_contiguous() for t in tensors):
            raise ValueError("gather_v2 tensors must be contiguous")
        return m, n

    def baseline(self, problem, request):
        _, width = self._shape(problem)
        # Cover one contiguous row per copy when it fits in the vector tile.
        cols = min(8192, max(256, 1 << (width - 1).bit_length()))
        block = {"BLOCK_M": 1, "BLOCK_N": cols}
        capacity = problem.hardware.ub_bytes if problem.hardware else None
        if request.get("BLOCK_N") == 256 or (
            capacity is not None and self.estimate_resources(problem, block).ub_bytes > capacity
        ):
            block = self.fixed_inner_block
        return fixed_selection(request, self.contract, block, self._default_geometry(problem))

    def generate_inner_blocks(self, problem, request):
        return (self.baseline(problem, request).inner_block,)

    def estimate_resources(self, problem, inner_block):
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=rows * cols * (problem.inputs[0].element_size() + 18)
            + rows * 32
            + 128,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        """Count column-block lanes over the rows visited by the kernel."""
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_n = int(selection.inner_block["BLOCK_N"])
        padded_cols = cdiv(n, block_n) * block_n
        logical = m * n
        # BLOCK_M=1 and row_end is clamped to M, so row padding is not executed.
        executed = m * padded_cols
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=min(m, tile_rows) * padded_cols,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        """
        Describe the data dependency
        y[i, j] = weight[indices[i], j]
        """
        # footprints on weight
        if role == "input" and index == 0:
            return TileFootprint.whole(tensor)
        rows = int(resolved.runtime.args["TILE_ROWS"])
        start = int(tile_id) * rows
        # footprints on indices
        if role == "input" and index == 1:
            return TileFootprint((start,), (rows,))
        # footprints on y
        if role == "output" and index == 0:
            return TileFootprint((start, 0), (rows, int(tensor.shape[1])))
        return None


GATHER_V2 = GatherV2Spec()
TILING_SPECS = (GATHER_V2,)
