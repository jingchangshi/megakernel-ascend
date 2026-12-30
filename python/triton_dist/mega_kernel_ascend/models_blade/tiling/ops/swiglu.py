# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Use the C++ SwiGLU 2D tiler on the contiguous rows owned by the TD op."""
from dataclasses import dataclass, replace
from math import prod

import torch

from ...target.tensor_utils import InputShapeView
from ..types import TileFootprint, TilingContract
from ._selection import fixed_inner_candidates, fixed_selection
from ._primitive import FLOAT_DTYPES, tensors
from .ascendc.ascendc_swiglu_forward_2d import AscendCSwigluForward2dRowsSpec


def validate_swiglu(x, group_list, y):
    if x.ndim not in (2, 3) or x.shape[-1] % 2 or y.shape != (*x.shape[:-1], x.shape[-1] // 2):
        raise ValueError("swiglu requires x [M,2D] or [E,R,2D] and matching y [...,D]")
    if x.dtype not in FLOAT_DTYPES or y.dtype != x.dtype:
        raise TypeError("swiglu x and y require the same FP16/BF16/FP32 dtype")
    if group_list is not None:
        if group_list.ndim != 1 or group_list.dtype != torch.int32:
            raise ValueError("group_list requires a 1-D int32 tensor")
        if x.ndim == 3 and group_list.numel() != x.shape[0]:
            raise ValueError("3-D swiglu requires one group_list entry per expert")
    tensors([x] + ([] if group_list is None else [group_list]), [y])
    return dict(has_groups=group_list is not None)


def native_swiglu_tiling(problem):
    x, *groups = problem.inputs
    (y,) = problem.outputs
    rows, width = prod(y.shape[:-1]), int(y.shape[-1])
    if not (0 < rows <= 2**31 - 1 and 0 < width <= (2**32 - 1) // 2):
        raise ValueError("SwiGLU requires positive, representable row and column counts")
    if x.ndim == 3:
        # Only the tiler sees the flattened shapes; graph tensor identities
        # and their physical allocations still describe the caller's 3D views.
        problem = replace(
            problem, inputs=(InputShapeView(x, (rows, 2 * width)), *groups),
            outputs=(InputShapeView(y, (rows, width)),),
        )
    native = AscendCSwigluForward2dRowsSpec._vendor_tiling(problem)
    if int(native.rowLen) != rows or int(native.colLen) != width:
        raise ValueError("native SwiGLU plan does not cover the input rows and columns")
    if int(native.tileNumPerLine) != 1 or int(native.colLenPerTile) != width:
        raise ValueError("TD SwiGLU requires the native row split")
    return native


@dataclass(frozen=True)
class SwiGLUSpec(AscendCSwigluForward2dRowsSpec):
    key = "swiglu.rows"
    policy_version = "native-rows-v2"
    contract = TilingContract(AscendCSwigluForward2dRowsSpec.contract.packed_layout,
                              frozenset({"COLUMN_SPAN", "ROWS_PER_TASK"}), frozenset({"TILE_ROWS"}))
    _vendor_tiling = staticmethod(native_swiglu_tiling)

    def _kernel_block(self, problem):
        plan = self._vendor_tiling(problem)
        return {"COLUMN_SPAN": int(plan.basicColLen) or int(plan.colLen),
                "ROWS_PER_TASK": int(plan.rowLenPerTile)}

    def baseline(self, problem, request):
        block = self._kernel_block(problem)
        return fixed_selection(request, self.contract, block, {"TILE_ROWS": block["ROWS_PER_TASK"]})

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self._kernel_block(problem))

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        if role == "input" and index != 0:
            return None
        if tensor.ndim == 2:
            return super().tile_footprint(resolved, tile_id, tensor, role=role, index=index)
        rows = resolved.runtime.args["TILE_ROWS"]
        begin = tile_id * rows
        end = min(begin + rows, resolved.runtime.args["rowLen"])
        return TileFootprint.from_flat_interval(tensor.shape, begin * tensor.shape[-1], end * tensor.shape[-1])


SWIGLU = SwiGLUSpec()
TILING_SPECS = (SWIGLU,)
