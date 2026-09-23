# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Contract and row tiling for the Ascend SelectV2 specialization."""

from dataclasses import dataclass
from types import MappingProxyType

import torch

from ..types import ResourceEstimate, TileFootprint, WorkEstimate, cdiv
from ._base import RowTilingSpec
from ._contracts import row_contract


@dataclass(frozen=True)
class SelectV2Spec(RowTilingSpec):
    key = "select_v2.rows"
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
            raise ValueError("select_v2 expects 3 inputs and 1 output")
        if problem.semantic_attrs:
            raise ValueError("select_v2 is a row selection with no attributes")
        cond, true_val, false_val = problem.inputs
        (y,) = problem.outputs
        if cond.ndim != 1 or true_val.ndim != 2:
            raise ValueError("select_v2 expects cond[M] and values[M, N]")
        m, n = map(int, true_val.shape)
        if any(d <= 0 or d > 2**31 - 1 for d in (m, n)):
            raise ValueError("select_v2 dimensions must be positive int32 values")
        if tuple(cond.shape) != (m,):
            raise ValueError("select_v2 condition must have shape [M]")
        if tuple(false_val.shape) != (m, n) or tuple(y.shape) != (m, n):
            raise ValueError("select_v2 values and output must have shape [M, N]")
        if cond.dtype not in (torch.bool, torch.uint8):
            raise ValueError("select_v2 condition must be BOOL or UINT8")
        if true_val.dtype not in (torch.bfloat16, torch.int32):
            raise ValueError("select_v2 values must be BF16 or INT32")
        if false_val.dtype != true_val.dtype or y.dtype != true_val.dtype:
            raise ValueError("select_v2 values and output must have matching dtypes")
        tensors = (cond, true_val, false_val, y)
        if any(t.device != true_val.device for t in tensors):
            raise ValueError("select_v2 tensors must be on the same device")
        if true_val.device.type not in ("cpu", "npu"):
            raise ValueError("select_v2 expects CPU metadata or NPU tensors")
        if any(not t.is_contiguous() for t in tensors):
            raise ValueError("select_v2 tensors must be contiguous")
        return m, n

    def estimate_resources(self, problem, inner_block):
        cols = int(inner_block["BLOCK_N"])
        # One selected value vector, int64 addresses, masks, and scalar state.
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=cols * (problem.inputs[1].element_size() + 18) + 128,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_n = int(selection.inner_block["BLOCK_N"])
        padded_n = cdiv(n, block_n) * block_n
        logical = m * n
        executed = m * padded_n
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=min(m, tile_rows) * padded_n,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        # Inputs: 0=cond[M], 1=true_val[M, N], 2=false_val[M, N]. Output: 0=y.
        if role == "input" and index == 0:
            rows = int(resolved.runtime.args["TILE_ROWS"])
            return TileFootprint((int(tile_id) * rows,), (rows,))
        # Either value row may be selected at execution time.
        return super().tile_footprint(resolved, tile_id, tensor, role=role, index=index)


SELECT_V2 = SelectV2Spec()
TILING_SPECS = (SELECT_V2,)
