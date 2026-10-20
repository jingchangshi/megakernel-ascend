# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling policies for swiglu."""

from dataclasses import dataclass
import torch
import math
from ..types import PackedLayout, TilingContract, cdiv
from ._primitive import BoundedPrimitiveSpec, FLOAT_DTYPES, tensors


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


@dataclass(frozen=True)
class SwiGLUSpec(BoundedPrimitiveSpec):
    def dims(self, problem):
        ins, outs, p = (problem.inputs, problem.outputs, problem.semantic_attrs)
        if len(ins) not in (1, 2) or len(outs) != 1:
            raise ValueError("swiglu IO arity")
        attrs = validate_swiglu(ins[0], ins[1] if len(ins) == 2 else None, outs[0])
        d = dict(
            M=math.prod(outs[0].shape[:-1]),
            N=outs[0].shape[-1],
        )
        if any((p.get(k) != value for k, value in attrs.items())):
            raise ValueError(f"{self.kind} semantic attributes disagree with tensor ports")
        if any((not 1 <= int(v) <= 2**31 - 1 for v in d.values())):
            raise ValueError("runtime dimensions must fit int32")
        return d

    def blocks(self, problem):
        self.dims(problem)
        return [dict(BLOCK_N=n) for n in (256, 128, 512)]

    def units(self, problem, inner):
        d = self.dims(problem)
        return d["M"] * cdiv(d["N"], inner["BLOCK_N"])

    def _ub_bytes(self, problem, inner):
        ub = inner["BLOCK_N"] * 80 + 2048
        return ub

    def _work(self, problem, selection, runtime):
        d, i = (self.dims(problem), selection.inner_block)
        logical = d["M"] * d["N"]
        executed = self.units(problem, i) * i["BLOCK_N"]
        return (logical, executed)


SWIGLU = SwiGLUSpec(
    "swiglu.rows",
    "swiglu",
    TilingContract(
        PackedLayout(("M", "N")),
        frozenset(("BLOCK_N",)),
        frozenset(("NUM_WORKERS",)),
    ),
    policy_version="swiglu-mn-v3",
)

TILING_SPECS = (SWIGLU,)
