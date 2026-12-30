# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Contract, row scheduling, and indirect-read footprints for Index3D."""

from dataclasses import dataclass
from types import MappingProxyType

import torch

from ..types import ResourceEstimate, TileFootprint, WorkEstimate, cdiv
from ._base import RowTilingSpec
from ._contracts import row_contract


@dataclass(frozen=True)
class Index3DSpec(RowTilingSpec):
    key = "index_3d.rows"
    policy_version = "v1"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 1, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8, 16, 32)
    _include_default_candidate = True

    def _shape(self, problem):
        if len(problem.inputs) != 3 or len(problem.outputs) != 1:
            raise ValueError("index_3d expects 3 inputs and 1 output")
        if problem.semantic_attrs:
            raise ValueError("index_3d is a 3-D lookup with no attributes")
        x, idx0, idx1 = problem.inputs
        (y,) = problem.outputs
        if x.ndim != 3 or idx0.ndim != 1 or idx1.ndim != 1:
            raise ValueError("index_3d expects x[D0, D1, N] and idx0[M], idx1[M]")
        d0, d1, n = map(int, x.shape)
        m = int(idx0.numel())
        if any(d <= 0 or d > 2**31 - 1 for d in (d0, d1, m, n)):
            raise ValueError("index_3d dimensions must be positive int32 values")
        if int(idx1.numel()) != m:
            raise ValueError("index_3d idx0 and idx1 must have the same length")
        if tuple(y.shape) != (m, n):
            raise ValueError("index_3d output must have shape [M, N]")
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.int32):
            raise ValueError("index_3d x must be BF16, FP16, FP32, or INT32")
        if y.dtype != x.dtype:
            raise ValueError("index_3d output dtype must match x")
        if idx0.dtype not in (torch.int32, torch.int64):
            raise ValueError("index_3d indices must be int32 or int64")
        if idx1.dtype != idx0.dtype:
            raise ValueError("index_3d idx0 and idx1 must have the same dtype")
        tensors = (x, idx0, idx1, y)
        if any(t.device != x.device for t in tensors):
            raise ValueError("index_3d tensors must be on the same device")
        if x.device.type not in ("cpu", "npu"):
            raise ValueError("index_3d expects CPU metadata or NPU tensors")
        if any(not t.is_contiguous() for t in tensors):
            raise ValueError("index_3d tensors must be contiguous")
        return m, n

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
        y[i, j] = x[idx0[i], idx1[i], j]
        """
        if role == "input" and index == 0:
            return TileFootprint.whole(tensor)
        rows = int(resolved.runtime.args["TILE_ROWS"])
        start = int(tile_id) * rows
        if role == "input" and index in (1, 2):
            return TileFootprint((start,), (rows,))
        if role == "output" and index == 0:
            return TileFootprint((start, 0), (rows, int(tensor.shape[1])))
        return None


INDEX_3D = Index3DSpec()
TILING_SPECS = (INDEX_3D,)
