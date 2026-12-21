# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC-compatible expert-local M/N workers with the native UB-fused gate/up ABI."""
from dataclasses import dataclass
from types import MappingProxyType

import torch

from ...input_shapes import physical_tensor
from ...memory import tensors_overlap
from ..types import PackedLayout, ResourceEstimate, RuntimeTiling, TileFootprint, TilingContract, WorkEstimate, cdiv
from ._base import FixedInnerBlockSpec
from ._selection import fixed_inner_candidates, fixed_selection


def use_ub_scales(m, n, k, block):
    """Use the K384 scale gather only for GLM TP8 decode and fused extend."""
    return (m in (8, 64, 72) and n == 512 and k == 6144 and block["BLOCK_SIZE_M"] == 16
            and block["BLOCK_SIZE_N"] == 256 and block["BLOCK_SIZE_K"] == 192)


@dataclass(frozen=True)
class GroupedMatmulGateupSwigluUbW4A8Spec(FixedInnerBlockSpec):
    key = "grouped_matmul_gateup_swiglu_ub_w4a8.workers"
    policy_version = "v7"
    engine = "aic"
    contract = TilingContract(
        packed_layout=PackedLayout((
            "m:i64", "n:i64", "k:i64", "numExperts:i64", "lanes:i64", "topk:i64",
            "hasSkip:i64", "dumpIntermediates:i64", "routedScale", "pipelineDepth", "tileN", ":pad4")),
        inner_block_fields=frozenset({"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"}),
    )
    default_configs = ()
    buffer_depths = MappingProxyType({"ub": 2, "l1": 2, "l0a": 2, "l0b": 2, "l0c": 2})

    def _shape(self, problem):
        if len(problem.inputs) != 7 or len(problem.outputs) != 5:
            raise ValueError("UB gate/up requires seven inputs and five outputs")
        x, w, groups, sa, sb, active, depend = problem.inputs
        gate_up, y, scale, origin, ready = problem.outputs
        w = physical_tensor(w)
        if x.ndim != 2 or w.ndim != 5:
            raise ValueError("UB gate/up requires X[M,K] and packed NZ weights")
        m, k = map(int, x.shape)
        g, kb, nb, ni, ki = map(int, w.shape)
        n = nb * ni
        if (min(m, n, k, g) <= 0 or max(m, n, k) > 2**31 - 1 or g > 65535
                or k % 64 or n % 128 or ni != 16
                or (kb, ki) not in ((k // 32, 16), (k // 64, 32))):
            raise ValueError("UB gate/up requires positive int32 M/N/K, K64/N128 alignment and packed NZ bytes")
        if (groups.shape != (g,) or active.shape != (g + 1,)
                or gate_up.shape != (m, n) or y.shape != (m, n // 2)
                or scale.shape != (m, n // 128, 2) or origin.shape != y.shape or ready.shape != (g,)):
            raise ValueError("UB gate/up routing, scales or output shapes do not match M/N/K/G")
        if (sa.shape not in ((m, k // 64, 2), (m, k // 32))
                or sb.shape not in ((g, n, k // 64, 2), (g, n, k // 32))):
            raise ValueError("UB gate/up requires one MX scale per K32 group")
        # EP1 GLM routing returns its int32 active-expert list for both
        # active_experts and expert_depend. Other producers expose int64 ready
        # vectors. Port 6 only establishes graph ordering; device code never
        # reads its contents, so both native dependency representations apply.
        if not ((depend.dtype == torch.int32 and depend.shape == (g + 1,))
                or (depend.dtype == torch.int64 and depend.shape == (g,))):
            raise ValueError("UB gate/up dependency must be int32 active[G+1] or int64 ready[G]")
        byte = (torch.uint8, torch.int8)
        mx_scale = (*byte, getattr(torch, "float8_e8m0fnu", None))
        if (x.dtype not in (*byte, torch.float8_e4m3fn) or w.dtype not in byte
                or groups.dtype != torch.int64 or active.dtype != torch.int32
                or ready.dtype != torch.int64
                or sa.dtype not in mx_scale or sb.dtype not in mx_scale or scale.dtype not in mx_scale
                or y.dtype not in (*byte, torch.float8_e4m3fn)
                or gate_up.dtype != torch.bfloat16 or origin.dtype != torch.bfloat16):
            raise ValueError("UB gate/up requires FP8/FP4 MX data, int64 endpoints/ready, int32 active metadata and BF16 diagnostics")
        tensors = (x, w, *problem.inputs[2:], *problem.outputs)
        if any(t.device != x.device or not t.is_contiguous() for t in tensors):
            raise ValueError("UB gate/up requires contiguous tensors on one device")
        for index, output in enumerate(problem.outputs, 7):
            if any(tensors_overlap(output, t) for t in tensors[:index]):
                raise ValueError("UB gate/up outputs must have disjoint storage")
        return m, n, k, g

    def _inner_block(self, problem):
        m, n, k, _ = self._shape(problem)
        bn = problem.semantic_attrs.get("fused_tile_n", 256)
        if type(bn) is not int or bn not in (128, 256):
            raise ValueError("fused_tile_n must be 128 or 256")
        bk = 256 if k % 256 == 0 else (128 if k % 128 == 0 else 64)
        # In GLM TP8, reuse each unpacked weight panel for up to four M16 groups.
        bm = 32 if m >= 512 and n == 2 * bn and k % 256 == 0 else 16
        if m >= 512 and n == 512 and bn == 256 and k == 6144:
            bm = 64
        if n == 2 * bn and k % 384 == 0:
            bk = 192
        elif n == 2 * bn and k % 256 == 0:
            bk = 128
        return {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk}

    def baseline(self, problem, request):
        return fixed_selection(request, self.contract, self._inner_block(problem), {})

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self._inner_block(problem))

    def _geometry_candidates(self, problem, inner_block):
        return ({},)

    def resolve(self, problem, selection):
        m, n, k, g = self._shape(problem)
        attrs = problem.semantic_attrs
        if set(attrs) - {"fused_tile_n", "fused_tile_count", "pipeline_depth", "dump_intermediates"}:
            raise ValueError("Unsupported UB gate/up attributes")
        bn = selection.inner_block["BLOCK_SIZE_N"]
        lanes = attrs.get("fused_tile_count", min(32, m * cdiv(n // 2, 256)))
        depth = attrs.get("pipeline_depth", 2)
        dump = attrs.get("dump_intermediates", False)
        if type(lanes) is not int or not 1 <= lanes <= 32:
            raise ValueError("fused_tile_count must be an integer in 1..32")
        if type(depth) is not int or depth not in (1, 2):
            raise ValueError("pipeline_depth must be 1 or 2")
        if type(dump) not in (bool, int) or dump not in (False, True, 0, 1):
            raise ValueError("dump_intermediates must be boolean")
        if selection.inner_block["BLOCK_SIZE_M"] == 64:
            depth = 1
        return RuntimeTiling(args=dict(m=m, n=n, k=k, numExperts=g, lanes=lanes,
            topk=0, hasSkip=0, dumpIntermediates=int(dump), routedScale=0x3f800000,
            pipelineDepth=depth, tileN=bn), tilecnt=lanes)

    def estimate_resources(self, problem, inner_block):
        bn, bk = inner_block["BLOCK_SIZE_N"], inner_block["BLOCK_SIZE_K"]
        # Fuse adjacent gate/up panels when both fit one full-width NZ load.
        m, n, k, _ = self._shape(problem)
        width = n if n == 2 * bn else bn
        bm = inner_block["BLOCK_SIZE_M"]
        paired = n == 2 * bn
        batch = 2 if paired and k % (2 * bk) == 0 else 1
        # Short GLM jobs retain the entire X tile and its MX scales in L1.
        resident = bm == 16 and k == 6144 and paired and bk == 192
        a_k = k if resident else 2 * batch * bk
        l1 = 2 * batch * width * (bk + bk // 32) + bm * (a_k + a_k // 32)
        # M64 uses Fixpipe row splitting. Each Vector unit owns 32 result rows.
        ep_rows = bm // 2 if bm == 64 else bm
        result_slots = 1 if bm == 64 else 2
        ub_weights = 3 * bk * width // 2
        ub_outputs = ep_rows * ((4 * result_slots + 3) * bn + (bn // 32 if paired else 32))
        # Each AIV holds half the full weight scales and one staged panel.
        ub_scales = bn * (k + batch * bk) // 32 if use_ub_scales(m, n, k, inner_block) else 0
        return ResourceEstimate(engine="aic", l1_bytes=l1,
            l0a_bytes=65536, l0b_bytes=65536, l0c_bytes=(1 if paired else 2) * bm * width * 4,
            ub_bytes=ub_weights + ub_outputs + ub_scales,
            aic_parallelism_limit=problem.hardware.aic_count if problem.hardware else None)

    def estimate_work(self, problem, selection, runtime):
        m, n, k, g = self._shape(problem)
        bn, bk = selection.inner_block["BLOCK_SIZE_N"], selection.inner_block["BLOCK_SIZE_K"]
        bm = selection.inner_block["BLOCK_SIZE_M"]
        logical = m * n * k
        # Device-resident group sizes determine the exact number of row tiles.
        # Bound it using at most g-1 extra partial expert tiles.
        m_tiles = min(m, cdiv(m, bm) + g - 1)
        executed = m_tiles * cdiv(n // 2, bn) * 2 * bm * bn * cdiv(k, bk) * bk
        return WorkEstimate(logical_work=logical, executed_work=executed,
            padding=executed - logical, tile_volume=cdiv(executed, runtime.tilecnt))

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        # Device-resident endpoints select the expert and valid row capacity.
        # Use all-to-all producer dependencies, including expert-ready edges.
        return TileFootprint.whole(tensor)


TILING_SPECS = (GroupedMatmulGateupSwigluUbW4A8Spec(),)
