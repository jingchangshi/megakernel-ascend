# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling and port contract for pre-sorted MXFP8 routing."""

from dataclasses import dataclass
from math import gcd
import torch
from .ascendc import load_op_tiling_ext, make_ctx
from ..types import PackedLayout, TilingContract, cdiv
from ._primitive import BoundedPrimitiveSpec, tensors


_NATIVE_FIELDS = ("CORE_COUNT", "INDEX_BATCH", "LAST_INDEX_BATCH", "COLUMN_SPAN", "LAST_COLUMN_SPAN", "NATIVE_WORKERS")


def routing_column_window(columns, last_columns):
    """Largest UB window up to 8192 elements dividing both native column spans."""
    groups = gcd(columns, last_columns) // 32
    return 32 * next(n for n in range(min(256, groups), 0, -1) if groups % n == 0)


def _native_block(problem):
    if problem.inputs[1].shape[1] != 8 or problem.inputs[0].shape[1] % 1024:
        raise ValueError("TD pre-sorted MXFP8 routing requires K=8 and H divisible by 1024")
    if any(t.data_ptr() % 32 for t in (*problem.inputs, *problem.outputs)):
        raise ValueError("TD pre-sorted MXFP8 routing requires 32-byte-aligned tensors")
    ext = load_op_tiling_ext("moe_init_routing_v3")
    ctx = make_ctx("moe_init_routing_v3", list(problem.inputs), list(problem.outputs),
                   attrs={"num_experts": 256})
    td, _ = ext.moe_init_routing_v3_tiling(ctx)
    cols, last = int(td.gor_perLoopCols), int(td.gor_lastLoopCols)
    hidden = problem.inputs[0].shape[1]
    dims = (int(td.coreNum), int(td.gor_perCorePerLoopIndicesElements),
            int(td.gor_lastCorePerLoopIndicesElements), cols, last, int(td.gor_needCoreNum))
    if (min(dims) <= 0 or cols % 32 or last % 32 or last > cols
            or cols * (int(td.gor_colsLoops) - 1) + last != hidden):
        raise ValueError("Invalid native routing row or column partition")
    window = routing_column_window(cols, last)
    return dict(zip(_NATIVE_FIELDS, dims), BLOCK_H=max(512, 1 << (window - 1).bit_length()))


def validate_quantized_routing(x, ids, inverse, order, y, scale):
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 64:
        raise ValueError("quantized routing requires BF16 [T,H], H divisible by 64")
    if ids.ndim != 2 or ids.shape[0] != x.shape[0] or ids.dtype != torch.int32:
        raise ValueError("expert IDs must be INT32 [T,K]")
    n, h = ids.numel(), x.shape[1]
    if min(x.shape[0], h, ids.shape[1]) <= 0 or n > 2**31 - 1:
        raise ValueError("routing dimensions must be positive and routes fit INT32")
    if inverse.shape != (n,) or inverse.dtype != torch.int32:
        raise ValueError("inverse map must be INT32 [T*K]")
    if order.ndim != 1 or order.dtype != torch.int32 or order.numel() < 2 * cdiv(n, 8) * 8 + 257:
        raise ValueError("sort/count workspace must contain aligned permutation and 256-expert metadata")
    if y.shape != (n, h) or y.dtype != torch.float8_e4m3fn:
        raise ValueError("expanded output must be FP8 E4M3FN [T*K,H]")
    if scale.shape != (n, h // 64, 2) or scale.dtype not in (torch.uint8, getattr(torch, 'float8_e8m0fnu', torch.uint8)):
        raise ValueError("scale must be E8M0 bytes [T*K,H/64,2]")
    tensors((x, ids, inverse, order), (y, scale))


@dataclass(frozen=True)
class MoEInitRoutingV3Spec(BoundedPrimitiveSpec):
    def dims(self, problem):
        ins, outs = problem.inputs, problem.outputs
        if len(ins) != 4 or len(outs) != 2:
            raise ValueError("moe_init_routing_v3 requires four inputs and two outputs")
        validate_quantized_routing(*ins, *outs)
        return dict(T=int(ins[0].shape[0]), H=int(ins[0].shape[1]), K=int(ins[1].shape[1]))

    def blocks(self, problem):
        self.dims(problem)
        return [_native_block(problem)]

    def geometry(self, problem, inner, waves=1):
        return {"NUM_WORKERS": inner["NATIVE_WORKERS"]}

    def resolve(self, problem, selection):
        if selection.tile_geometry != self.geometry(problem, selection.inner_block):
            raise ValueError("TD pre-sorted MXFP8 routing requires the native worker count")
        return super().resolve(problem, selection)

    def units(self, problem, inner):
        return inner["NATIVE_WORKERS"]

    def _ub_bytes(self, problem, inner):
        return 8 * inner["BLOCK_H"] + 4 * max(inner["INDEX_BATCH"], inner["LAST_INDEX_BATCH"]) + 4096

    def _work(self, problem, selection, runtime):
        d = self.dims(problem)
        capacity = d["T"] * d["K"]
        width = selection.inner_block["BLOCK_H"]
        window = routing_column_window(selection.inner_block["COLUMN_SPAN"], selection.inner_block["LAST_COLUMN_SPAN"])
        return capacity * d["H"], capacity * (d["H"] // window) * width


MOE_INIT_ROUTING_V3 = MoEInitRoutingV3Spec(
    "moe_init_routing_v3.rows",
    "moe_init_routing_v3",
    TilingContract(PackedLayout(("T", "H", "K")), frozenset(("BLOCK_H", *_NATIVE_FIELDS)), frozenset(("NUM_WORKERS",))),
    policy_version="routing-v3-simd-v2",
)

TILING_SPECS = (MOE_INIT_ROUTING_V3,)
