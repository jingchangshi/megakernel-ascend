# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling and port contract for pre-sorted MXFP8 routing."""

from dataclasses import dataclass
import torch
from ..types import PackedLayout, TilingContract, cdiv
from ._primitive import BoundedPrimitiveSpec, tensors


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
        return [dict(BLOCK_H=256)]

    def units(self, problem, inner):
        self.dims(problem)
        return problem.inputs[1].numel()

    def _ub_bytes(self, problem, inner):
        return 32 * inner["BLOCK_H"] + 1024

    def _work(self, problem, selection, runtime):
        d, i = self.dims(problem), selection.inner_block
        routes = d["T"] * d["K"]
        return routes * d["H"], routes * cdiv(d["H"], i["BLOCK_H"]) * i["BLOCK_H"]


MOE_INIT_ROUTING_V3 = MoEInitRoutingV3Spec(
    "moe_init_routing_v3.rows",
    "moe_init_routing_v3",
    TilingContract(PackedLayout(("T", "H", "K")), frozenset(("BLOCK_H",)), frozenset(("NUM_WORKERS",))),
    policy_version="routing-v3-mxfp8-v1",
)

TILING_SPECS = (MOE_INIT_ROUTING_V3,)
