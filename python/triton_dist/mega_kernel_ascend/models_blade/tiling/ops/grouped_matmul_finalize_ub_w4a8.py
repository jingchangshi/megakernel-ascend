# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Token/N workers and the native GroupedMatmulFusedArgs layout."""
from dataclasses import dataclass
from types import MappingProxyType

import torch

from ...input_shapes import physical_tensor
from ...memory import tensors_overlap
from ..types import PackedLayout, ResourceEstimate, RuntimeTiling, TileFootprint, TilingContract, WorkEstimate, cdiv
from ._base import FixedInnerBlockSpec
from ._selection import fixed_inner_candidates, fixed_selection
from .ascendc._contracts import _f32_bits


def fused_down_tile_n(tokens, n, k):
    """N512 uses two K128 panels and requires balanced waves over 32 workers."""
    wide_jobs = tokens * (n // 512)
    return 512 if n % 512 == 0 and k <= 256 and wide_jobs >= 32 and wide_jobs % 32 == 0 else 256


@dataclass(frozen=True)
class GroupedMatmulFinalizeUbW4A8Spec(FixedInnerBlockSpec):
    key = "grouped_matmul_finalize_ub_w4a8.workers"
    policy_version = "v1"
    engine = "aic"
    contract = TilingContract(
        packed_layout=PackedLayout(("m:i64", "n:i64", "k:i64", "numExperts:i64", "lanes:i64",
                                    "topk:i64", "hasSkip:i64", "dumpIntermediates:i64", "routedScale",
                                    "pipelineDepth", "tileN", ":pad4")),
        inner_block_fields=frozenset({"BLOCK_SIZE_N", "BLOCK_SIZE_K"}),
    )
    default_configs = ()
    buffer_depths = MappingProxyType({"ub": 2, "l1": 2, "l0a": 2, "l0b": 2, "l0c": 2})

    def _shape(self, problem):
        if len(problem.inputs) != 11 or len(problem.outputs) != 2:
            raise ValueError("W4A8 finalize requires eleven input ports and two BF16 outputs")
        x, w, groups, sa, sb, active, _, rows, ids, weights, skip = problem.inputs
        down, y = problem.outputs
        w = physical_tensor(w)
        if x.ndim != 2 or w.ndim != 5 or weights.ndim != 2:
            raise ValueError("W4A8 finalize expects X[M,K], packed NZ W and routing weights[T,topk]")
        m, k = x.shape
        g, kb, nb, ni, ki = w.shape
        tokens, topk = weights.shape
        n = nb * ni
        if (min(tokens, g, n, k) <= 0 or not 1 <= topk <= 16 or m != tokens * topk
                or k % 64 or ni != 16 or (kb, ki) not in ((k // 32, 16), (k // 64, 32))):
            raise ValueError("W4A8 finalize requires K64-aligned packed NZ, N16 and M=T*topk, topk 1..16")
        if (groups.shape != (g,) or active.shape != (g + 1,) or rows.shape != (m,) or ids.shape != weights.shape
                or down.shape != (m, n) or y.shape != (tokens, n) or skip.shape not in ((0, n), (tokens, n))):
            raise ValueError("W4A8 finalize routing, skip or output shape does not match the projection")
        if (sa.shape not in ((m, k // 64, 2), (m, k // 32))
                or sb.shape not in ((g, n, k // 64, 2), (g, n, k // 32))):
            raise ValueError("W4A8 finalize requires one MX scale per K32 group")
        byte = (torch.uint8, torch.int8)
        scale = (*byte, getattr(torch, "float8_e8m0fnu", None))
        if (x.dtype not in (*byte, torch.float8_e4m3fn) or w.dtype not in byte or groups.dtype != torch.int64
                or sa.dtype not in scale or sb.dtype not in scale or weights.dtype != torch.float32
                or any(t.dtype != torch.int32 for t in (active, rows, ids))
                or any(t.dtype != torch.bfloat16 for t in (skip, down, y))):
            raise ValueError("W4A8 finalize requires MX data, int32 routing, FP32 weights and BF16 skip/outputs")
        tensors = (x, w, *problem.inputs[2:], down, y)
        if any(t.device != x.device or not t.is_contiguous() for t in tensors):
            raise ValueError("W4A8 finalize requires contiguous tensors on a common device")
        if any(tensors_overlap(out, t) for i, out in enumerate((down, y), 11) for t in tensors[:i]):
            raise ValueError("W4A8 finalize outputs must have disjoint storage")
        return tokens, topk, n, k, g

    def _inner_block(self, problem):
        tokens, _, n, k, _ = self._shape(problem)
        bn = int(problem.semantic_attrs.get("fused_tile_n", fused_down_tile_n(tokens, n, k)))
        if bn not in (128, 256, 512):
            raise ValueError("fused_tile_n must be 128, 256 or 512")
        return {"BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 128 if bn == 512 else 256}

    def baseline(self, problem, request):
        return fixed_selection(request, self.contract, self._inner_block(problem), {})

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self._inner_block(problem))

    def _geometry_candidates(self, problem, inner_block):
        return ({},)

    def resolve(self, problem, selection):
        tokens, topk, n, k, g = self._shape(problem)
        attrs = problem.semantic_attrs
        allowed = {"routed_scale", "num_experts", "pipeline_depth", "fused_tile_count", "fused_tile_n", "dump_intermediates"}
        if set(attrs) - allowed:
            raise ValueError(f"Unsupported W4A8 finalize attributes {sorted(set(attrs) - allowed)}")
        bn = selection.inner_block["BLOCK_SIZE_N"]
        lanes = int(attrs.get("fused_tile_count", min(32, tokens * cdiv(n, bn))))
        depth = int(attrs.get("pipeline_depth", 2))
        if depth not in (1, 2) or not 1 <= lanes <= 32:
            raise ValueError("W4A8 finalize requires pipeline depth 1 or 2 and 1..32 lanes")
        return RuntimeTiling(args=dict(m=tokens * topk, n=n, k=k, numExperts=g, lanes=lanes, topk=topk,
                                       hasSkip=int(problem.inputs[10].shape[0] != 0),
                                       dumpIntermediates=int(bool(attrs.get("dump_intermediates", False))),
                                       routedScale=_f32_bits(attrs.get("routed_scale", 1.0)),
                                       pipelineDepth=depth, tileN=bn), tilecnt=lanes)

    def estimate_resources(self, problem, inner_block):
        bn, bk = inner_block["BLOCK_SIZE_N"], inner_block["BLOCK_SIZE_K"]
        # All launches reserve two result slots with space for up to 16 routes each.
        return ResourceEstimate(engine="aic", l1_bytes=2 * (bn + 16) * (bk + bk // 32),
                                l0a_bytes=65536, l0b_bytes=65536, l0c_bytes=2 * 16 * bn * 4,
                                ub_bytes=3 * bk * bn // 2 + 2 * bn * (2 * 16 + 2) + 64,
                                aic_parallelism_limit=problem.hardware.aic_count if problem.hardware else None)

    def estimate_work(self, problem, selection, runtime):
        tokens, topk, n, k, _ = self._shape(problem)
        logical = tokens * topk * n * k
        executed = 16 * logical
        return WorkEstimate(logical_work=logical, executed_work=executed, padding=executed - logical,
                            tile_volume=cdiv(executed, runtime.tilecnt))

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        # Routing and inverse row mapping are supplied at execution time.
        return TileFootprint.whole(tensor)


TILING_SPECS = (GroupedMatmulFinalizeUbW4A8Spec(),)
