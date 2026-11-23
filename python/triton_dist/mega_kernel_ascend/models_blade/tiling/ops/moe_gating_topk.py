# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling policies for moe_gating_topk."""

from dataclasses import dataclass
import torch
from ..types import PackedLayout, TilingContract, cdiv
from ._primitive import BoundedPrimitiveSpec, FLOAT_DTYPES, integer, real, tensors


def validate_gating(
    x,
    bias,
    y,
    expert_idx,
    out=None,
    *,
    k,
    group_count=1,
    k_group=1,
    group_select_mode=0,
    norm_type=0,
    renorm=0,
    routed_scaling_factor=2.5,
    eps=1e-20,
    out_mode="all",
    out_flag=None,
    hash_flag=False,
):
    if not isinstance(hash_flag, bool):
        raise TypeError("hash_flag must be bool")
    if hash_flag:
        raise NotImplementedError("hash routing requires a defined hash-table contract")
    if x.ndim != 2 or x.dtype not in FLOAT_DTYPES:
        raise ValueError("moe_gating_topk requires floating logits [T,E]")
    t, e = x.shape
    e = integer(e, "expert count", high=2048)
    k = integer(k, "k", high=min(e, 64))
    groups = integer(group_count, "group_count", high=e)
    selected = integer(k_group, "k_group", high=groups)
    mode = integer(group_select_mode, "group_select_mode", low=0, high=1)
    # Validate the caller's groups before any equivalent simplification.
    # Singleton groups still limit the candidate pool to k_group experts.
    if e % groups or e // groups < mode + 1 or k > selected * (e // groups):
        raise ValueError("expert groups must evenly divide E and contain enough selected experts")
    if selected == groups:
        groups, selected, mode = 1, 1, 0
    if groups > 64:
        raise ValueError("effective group_count must not exceed 64")
    if y.shape != (t, k) or y.dtype != x.dtype or expert_idx.shape != (t, k) or expert_idx.dtype != torch.int32:
        raise ValueError("gating outputs require same-dtype weights [T,K] and int32 expert_idx [T,K]")
    if bias is not None and (bias.shape != (e,) or bias.dtype not in FLOAT_DTYPES):
        raise ValueError("bias requires FP16/BF16/FP32 [E]")
    if out_mode not in ("all", "selected"):
        raise ValueError("out_mode must be 'all' or 'selected'")
    if out_flag is not None and not isinstance(out_flag, bool):
        raise TypeError("out_flag must be bool or None")
    write_out = out is not None if out_flag is None else out_flag
    if write_out and out is None:
        raise ValueError("out_flag=True requires an out tensor")
    if out is not None and (out.dtype != x.dtype or out.shape != (t, e if out_mode == "all" else k)):
        raise ValueError("out requires input dtype and [T,E] for all or [T,K] for selected")
    inputs = [x] + ([] if bias is None else [bias])
    outputs = [y, expert_idx] + ([] if out is None else [out])
    tensors(inputs, outputs)
    return dict(
        k=k,
        group_count=groups,
        k_group=selected,
        group_select_mode=mode,
        norm_type=integer(norm_type, "norm_type", low=0, high=2),
        renorm=integer(renorm, "renorm", low=0, high=1),
        routed_scaling_factor=real(routed_scaling_factor, "routed_scaling_factor", positive=True),
        eps=real(eps, "eps", positive=True),
        has_bias=bias is not None,
        out_mode=0 if not write_out else 1 if out_mode == "all" else 2,
    )


def validate_gating_prepared(x, bias, prepared, *, group_count, group_stride):
    if x.ndim != 2 or x.dtype not in FLOAT_DTYPES:
        raise ValueError("gating preparation requires floating logits [T,E]")
    t, e = (
        integer(x.shape[0], "token count"),
        integer(x.shape[1], "expert count", high=2048),
    )
    groups = integer(group_count, "group_count", high=min(e, 64))
    group_stride = integer(group_stride, "group_stride", high=2048)
    if e % groups or group_stride != ((e // groups + 127) // 128) * 128:
        raise ValueError("gating physical group stride must cover complete 128-element blocks")
    if bias is not None and (bias.shape != (e,) or bias.dtype not in FLOAT_DTYPES):
        raise ValueError("gating bias requires floating [E]")
    shapes = [(t, groups, group_stride)] + ([] if bias is None else [(t, groups, group_stride)])
    if len(prepared) != len(shapes) or any(
        v.shape != shape or v.dtype != torch.float32 for v, shape in zip(prepared, shapes)
    ):
        raise ValueError("gating workspace requires row-owned padded FP32 logits and optional bias")
    tensors([x] + ([] if bias is None else [bias]), prepared)
    return dict(T=t, E=e)


@dataclass(frozen=True)
class MoEGatingTopKSpec(BoundedPrimitiveSpec):
    def dims(self, problem):
        ins, outs, p = problem.inputs, problem.outputs, problem.semantic_attrs
        has_bias = p.get("has_bias")
        out_mode = p.get("out_mode")
        if not isinstance(has_bias, bool) or out_mode not in (0, 1, 2):
            raise ValueError("gating flags are invalid")
        public_count = 2 + (out_mode != 0)
        if len(ins) != 1 + has_bias or len(outs) != public_count + 1 + has_bias:
            raise ValueError("single-compute gating IO arity")
        fields = (
            "k",
            "group_count",
            "k_group",
            "group_select_mode",
            "norm_type",
            "renorm",
            "routed_scaling_factor",
            "eps",
        )
        attrs = validate_gating(
            ins[0],
            ins[1] if has_bias else None,
            *outs[:public_count],
            **{key: p.get(key) for key in fields},
            out_mode="selected" if out_mode == 2 else "all",
            hash_flag=p.get("hash_flag", False),
        )
        d = validate_gating_prepared(
            ins[0],
            ins[1] if has_bias else None,
            outs[public_count:],
            group_count=p.get("group_count"),
            group_stride=p.get("group_stride"),
        )
        tensors(ins, outs)
        if any(p.get(key) != value for key, value in attrs.items()):
            raise ValueError("gating semantic attributes disagree with tensor ports")
        if any(not 1 <= int(value) <= 2**31 - 1 for value in d.values()):
            raise ValueError("runtime dimensions must fit int32")
        return d

    def blocks(self, problem):
        self.dims(problem)
        p = problem.semantic_attrs
        return [
            dict(
                BLOCK_E=n,
                BLOCK_K=1 << (p["k"] - 1).bit_length(),
                BLOCK_G=1 << (p["group_count"] - 1).bit_length(),
            )
            for n in (128, 64)
        ]

    def units(self, problem, inner):
        return self.dims(problem)["T"]

    def _ub_bytes(self, problem, inner):
        # Row-resident scores, indices and ping-pong pairs for the stable merge.
        experts = int(problem.inputs[0].shape[1])
        row_width = 1 << (experts - 1).bit_length()
        return row_width * 64 + inner["BLOCK_E"] * 24 + inner["BLOCK_K"] * 64 + inner["BLOCK_G"] * 64 + 8192

    def _work(self, problem, selection, runtime):
        d, i = self.dims(problem), selection.inner_block
        p = problem.semantic_attrs
        # Count useful versus padded lanes in the row, workspace and winners.
        row_width = 1 << (d["E"] - 1).bit_length()
        copies = 1 + int(p["has_bias"])
        logical = d["T"] * (d["E"] * (1 + copies) + p["k"])
        executed = d["T"] * (row_width + copies * p["group_count"] * p["group_stride"] + i["BLOCK_K"])
        if p["out_mode"] == 1:
            logical += d["T"] * d["E"]
            executed += cdiv(d["T"] * d["E"], i["BLOCK_E"]) * i["BLOCK_E"]
        return logical, executed


MOE_GATING_TOPK = MoEGatingTopKSpec(
    "moe_gating_topk.rows",
    "moe_gating_topk",
    TilingContract(
        PackedLayout(("T", "E")),
        frozenset(("BLOCK_E", "BLOCK_K", "BLOCK_G")),
        frozenset(("NUM_WORKERS",)),
    ),
    policy_version="gating-single-row-v1",
)

TILING_SPECS = (MOE_GATING_TOPK,)
