# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling policies for moe_init_routing."""

from dataclasses import dataclass
import torch
from ..types import PackedLayout, TilingContract, cdiv
from ._primitive import BoundedPrimitiveSpec, FLOAT_DTYPES, integer, tensors


def validate_routing(
    x,
    row_idx,
    expert_idx,
    expanded_x,
    expanded_row_idx,
    expanded_expert_idx,
    *,
    num_experts,
):
    if x.ndim != 2 or x.dtype not in FLOAT_DTYPES or row_idx.ndim != 2 or row_idx.shape != expert_idx.shape:
        raise ValueError("routing requires floating x [T,H] and row/expert indices [T,K]")
    if row_idx.shape[0] != x.shape[0] or row_idx.dtype != torch.int32 or expert_idx.dtype != torch.int32:
        raise ValueError("routing indices require int32 [T,K]")
    n = integer(row_idx.numel(), "route count")
    integer(row_idx.shape[1], "top-k", high=64)
    e = integer(num_experts, "num_experts", high=4096)
    if expanded_x.shape != (n, x.shape[1]) or expanded_x.dtype != x.dtype:
        raise ValueError("expanded_x must match input dtype and have shape [T*K,H]")
    if any(t.shape != (n,) or t.dtype != torch.int32 for t in (expanded_row_idx, expanded_expert_idx)):
        raise ValueError("expanded indices require int32 [T*K]")
    tensors([x, row_idx, expert_idx], [expanded_x, expanded_row_idx, expanded_expert_idx])
    return dict(num_experts=e)


def routing_sort_width(routes):
    # Bound the full-UB sort explicitly. Large inputs need
    # a separately validated chunk/merge implementation; never truncate them.
    integer(routes, "sort route count", high=2048)
    # Small inputs use a fixed reduction-sort specialization (no al.sort).
    # Keep its geometry conservative while validating the replacement path.
    # Dummy routes preserve all real routes and keep outputs sized to T*K.
    return max(256, 1 << (routes - 1).bit_length())


@dataclass(frozen=True)
class MoEInitRoutingSpec(BoundedPrimitiveSpec):
    def dims(self, problem):
        ins, outs, p = problem.inputs, problem.outputs, problem.semantic_attrs
        if len(ins) != 3 or len(outs) != 4:
            raise ValueError("sort routing requires three inputs and four outputs including scratch")
        attrs = validate_routing(*ins, *outs[:3], num_experts=p.get("num_experts"))
        if p.get("num_experts") != attrs["num_experts"]:
            raise ValueError("routing expert count disagrees with tensor contract")
        width = routing_sort_width(ins[1].numel())
        if (attrs["num_experts"] + 1) * width > 2**31 - 1:
            raise ValueError("expert/route sort keys must fit INT32")
        if max((attrs["num_experts"] + 1) * width, width * width) > 2**24:
            raise ValueError("routing integer keys must be exactly representable in FP32")
        if outs[3].shape != (6, width) or outs[3].dtype != torch.int32:
            raise ValueError("routing sort scratch must be int32 [6,sort width]")
        tensors(ins, outs)
        return dict(
            T=integer(ins[0].shape[0], "T"), H=integer(ins[0].shape[1], "H"), K=integer(ins[1].shape[1], "K", high=64)
        )

    def blocks(self, problem):
        self.dims(problem)
        width = routing_sort_width(problem.inputs[1].numel())
        # Retain conservative geometry for the small-input reduction path.
        # Requalify smaller feature blocks separately before restoring them.
        # Larger native-sort widths keep their existing candidates.
        feature_blocks = (256,) if width == 256 else (256, 128, 64)
        return [dict(BLOCK_R=width, BLOCK_H=h) for h in feature_blocks]

    def units(self, problem, inner):
        self.dims(problem)
        return 1

    def _ub_bytes(self, problem, inner):
        # Conservative provisional budget, not a measured compiler allocation.
        return inner["BLOCK_R"] * 96 + inner["BLOCK_H"] * 8 + 16384

    def _work(self, problem, selection, runtime):
        d, i = self.dims(problem), selection.inner_block
        routes = d["T"] * d["K"]
        width = i["BLOCK_R"]
        levels = width.bit_length() - 1
        # Three full-width sorts: repeated max for small inputs, otherwise
        # a sorting-network estimate (actual al.sort lowering may differ).
        sort_work = 3 * width * width if width <= 256 else 3 * width * levels * (levels + 1) // 2
        # Include two exact dtype conversions for each of the three sorts.
        logical = sort_work + routes * (d["H"] + 14)
        executed = sort_work + routes * cdiv(d["H"], i["BLOCK_H"]) * i["BLOCK_H"] + width * 14
        return logical, executed


MOE_INIT_ROUTING = MoEInitRoutingSpec(
    "moe_init_routing.rows",
    "moe_init_routing",
    TilingContract(PackedLayout(("T", "H", "K")), frozenset(("BLOCK_R", "BLOCK_H")), frozenset(("NUM_WORKERS",))),
    policy_version="routing-hybrid-reduction-sort-v8",
)

TILING_SPECS = (MOE_INIT_ROUTING,)
