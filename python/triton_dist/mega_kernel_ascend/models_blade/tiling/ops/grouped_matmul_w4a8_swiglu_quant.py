# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""MX W4A8 SwiGLU quant ABI and workers over whole active experts."""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from types import MappingProxyType

import torch
from ...memory import tensors_overlap

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    WorkEstimate,
    cdiv,
)
from ._base import FixedInnerBlockSpec
from ._selection import fixed_inner_candidates, fixed_selection


_OP = "grouped_matmul_w4a8_swiglu_quant"


@dataclass(frozen=True)
class _GroupedArgsLayout(PackedLayout):
    """Match PR302's four uint64 grouped-matmul arguments."""

    @property
    def size(self):
        return struct.calcsize("<4Q")

    def pack(self, args):
        if set(args) != set(self.fields):
            raise ValueError(f"{_OP} runtime args must be exactly {self.fields}")
        return struct.pack("<4Q", *(int(args[name]) for name in self.fields))


@dataclass(frozen=True)
class GroupedMatmulW4A8SwigluQuantSpec(FixedInnerBlockSpec):
    """Schedule repeated workers without reading device-resident group data.

    Each worker owns strided active-expert ordinals. Cumulative row ends
    define the actual row ranges at runtime, so dependency footprints conservatively cover complete
    tensors. ``BLOCK_SIZE_N`` covers each gate/up half of the projection.
    The existing weight_layout attribute selects physical K32 or K64 packing.
    K32 bytes may also use AscendC's logical K/64 descriptor without repacking.
    """

    key = "grouped_matmul_w4a8_swiglu_quant.workers"
    policy_version = "v24-tla-k32-k64-tails"
    engine = "aic"
    contract = TilingContract(
        packed_layout=_GroupedArgsLayout(("M", "N", "K", "numGroups")),
        inner_block_fields=frozenset({
            "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "L0_K",
        }),
        tile_geometry_fields=frozenset(),
    )
    fixed_inner_block = MappingProxyType({
        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "L0_K": 128,
    })
    default_configs = ()
    buffer_depths = MappingProxyType({
        "l1": 2, "l0a": 2, "l0b": 2, "l0c": 2, "ub": 1,
    })

    def _shape(self, problem):
        if len(problem.inputs) != 7 or len(problem.outputs) != 5:
            raise ValueError(
                f"{_OP} expects X, weight, group_list, scale_a, scale_b, "
                "active_experts, expert_depend and outputs gate_up, Y, "
                "Y_scale, y_origin, expert")
        allowed = {"weight_layout", "expert_tile_count"}
        if set(problem.semantic_attrs) - allowed:
            raise ValueError(f"{_OP} unsupported attributes: {sorted(set(problem.semantic_attrs) - allowed)}")
        if "expert_tile_count" in problem.semantic_attrs:
            lanes = problem.semantic_attrs["expert_tile_count"]
            if isinstance(lanes, bool) or not isinstance(lanes, int) or lanes <= 0:
                raise ValueError(f"{_OP} expert_tile_count must be a positive integer")
        weight_layout = problem.semantic_attrs.get("weight_layout", "k32")
        if weight_layout not in ("k32", "k64"):
            raise ValueError(f"{_OP} weight_layout must be 'k32' or 'k64'")
        x, weight, group_list, scale_a, scale_b, active_experts, expert_depend = problem.inputs
        gate_up, y, y_scale, y_origin, expert = problem.outputs
        if (
            x.ndim not in (2, 3) or weight.ndim != 5
            or group_list.ndim != 1 or y.ndim != 2
        ):
            raise ValueError(
                f"{_OP} expects 2D/3D X, 5D Weight4BitnZ bytes, "
                "1D group_list and 2D Y")

        tensors = (
            ("X", x), ("weight", weight), ("group_list", group_list),
            ("scale_a", scale_a), ("scale_b", scale_b),
            ("active_experts", active_experts), ("expert_depend", expert_depend),
            ("gate_up", gate_up), ("Y", y), ("Y_scale", y_scale),
            ("y_origin", y_origin), ("expert", expert),
        )
        for name, tensor in tensors:
            if not tensor.is_contiguous():
                raise ValueError(
                    f"{_OP} {name} must be contiguous; the kernel uses "
                    "linear offsets")
        if any(tensor.device != x.device for _, tensor in tensors):
            raise ValueError(
                f"{_OP} all inputs and outputs must share the same device")

        raw_bytes = (torch.uint8, torch.int8)
        fp8_dtypes = (torch.float8_e4m3fn, *raw_bytes)
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        scale_dtypes = raw_bytes + ((e8m0,) if e8m0 is not None else ())
        dtype_contracts = (
            ("X", x, fp8_dtypes, "E4M3/raw bytes"),
            ("weight", weight, raw_bytes, "raw bytes"),
            ("group_list", group_list, (torch.int64,), "INT64"),
            ("scale_a", scale_a, scale_dtypes, "E8M0/raw bytes"),
            ("scale_b", scale_b, scale_dtypes, "E8M0/raw bytes"),
            ("active_experts", active_experts, (torch.int32,), "INT32"),
            ("expert_depend", expert_depend, (torch.int64, torch.int32), "INT64/INT32"),
            ("gate_up", gate_up, (torch.bfloat16,), "BF16"),
            ("Y", y, fp8_dtypes, "E4M3/raw bytes"),
            ("Y_scale", y_scale, scale_dtypes, "E8M0/raw bytes"),
            ("y_origin", y_origin, (torch.bfloat16,), "BF16"),
            ("expert", expert, (torch.int64,), "INT64"),
        )
        for name, tensor, allowed, expected in dtype_contracts:
            if tensor.dtype not in allowed:
                raise ValueError(
                    f"{_OP} {name} must have dtype {expected}, got {tensor.dtype}")

        m = math.prod(int(dim) for dim in x.shape[:-1])
        k = int(x.shape[-1])
        groups, k_blocks, n_blocks, inner_n, packed_k = map(int, weight.shape)
        n = n_blocks * 16
        if any(dim <= 0 or dim > 2**32 - 1 for dim in (m, n, k, groups)):
            raise ValueError(f"{_OP} requires positive uint32 dimensions")
        if groups > 65535:
            raise ValueError(f"{_OP} supports at most 65535 groups")
        if k % 32 or inner_n != 16 or not (
            (k_blocks, packed_k) == (k // 32, 16)
            or (k % 64 == 0 and (k_blocks, packed_k) == (k // 64, 32))
        ):
            raise ValueError(
                f"{_OP} Weight4BitnZ bytes must have shape "
                "[G,K/32,N/16,16,16] or [G,K/64,N/16,16,32] "
                "with K divisible by 32")
        if weight_layout == "k64" and (k % 64 or packed_k != 32):
            raise ValueError(
                f"{_OP} weight_layout='k64' requires physical "
                "[G,K/64,N/16,16,32] bytes")
        if n % 32:
            raise ValueError(f"{_OP} full matmul N must be divisible by 32")
        if tuple(group_list.shape) != (groups,):
            raise ValueError(f"{_OP} group_list must have shape [G]")
        if tuple(active_experts.shape) != (groups + 1,):
            raise ValueError(f"{_OP} active_experts must have shape [G+1]")
        # GLM routing uses its compact active list as a graph-only signal.
        depend_shape = (groups + 1,) if expert_depend.dtype == torch.int32 else (groups,)
        if tuple(expert_depend.shape) != depend_shape:
            raise ValueError(f"{_OP} expert_depend must be INT64 [G] or INT32 [G+1]")
        if tuple(expert.shape) != (groups,):
            raise ValueError(f"{_OP} expert must have shape [G]")
        if tuple(gate_up.shape) != (m, n):
            raise ValueError(f"{_OP} gate_up must have shape [flattened_X_rows,N]")
        half_n = n // 2
        if tuple(y.shape) != (m, half_n):
            raise ValueError(f"{_OP} Y must have shape [flattened_X_rows,N/2]")
        if tuple(y_origin.shape) != (m, half_n):
            raise ValueError(f"{_OP} y_origin must have shape [flattened_X_rows,N/2]")

        # E8M0 storage pads the number of MX32 groups to an even count.
        k_pairs = cdiv(k, 64)
        if tuple(scale_a.shape) not in ((m, k_pairs, 2), (m, k_pairs * 2)):
            raise ValueError(
                f"{_OP} scale_a must have shape [M,ceil(K/64),2] "
                "or flattened pairs")
        if tuple(scale_b.shape) not in (
            (groups, n, k_pairs, 2), (groups, n, k_pairs * 2),
        ):
            raise ValueError(
                f"{_OP} scale_b must have shape [G,N,ceil(K/64),2] "
                "or flattened pairs")
        n_pairs = cdiv(half_n, 64)
        if tuple(y_scale.shape) not in ((m, n_pairs, 2), (m, n_pairs * 2)):
            raise ValueError(
                f"{_OP} Y_scale must have shape [M,ceil((N/2)/64),2] "
                "or flattened pairs")

        # Contiguous tensors occupy one byte interval; data_ptr() includes
        # the view's storage offset. Sharing storage is allowed when the
        # intervals are disjoint. Meta tensors have no physical addresses.
        if x.device.type != "meta":
            for index in range(len(problem.inputs), len(tensors)):
                name, tensor = tensors[index]
                for other_name, other in tensors[:index]:
                    if tensors_overlap(tensor, other):
                        raise ValueError(
                            f"{_OP} {name} must not overlap {other_name}")

        # Cumulative ends in [0,M] and the compact active-expert list are a
        # runtime input contract. Do not synchronize device data for tiling.
        return m, n, k, groups

    def compiled_block(self, problem):
        _, n, k, groups = self._shape(problem)
        optimized = problem.semantic_attrs.get("weight_layout", "k32") == "k32" and k % 128 == 0 and n % 128 == 0
        if optimized:
            # Reuse the validated N256/K512-scale path for wider GLM projections.
            # TP8 (N512) keeps exactly the same tile; TP1/2/4 amortize
            # activation staging and scale DMA over four times as many columns.
            glm_wide = k == 6144 and groups == 256 and n in (512, 1024, 2048, 4096)
            block = {**self.fixed_inner_block, "BLOCK_SIZE_N": 256 if glm_wide else 64}
            return {**block, "BLOCK_SIZE_K": 256 if k % 256 == 0 else 128, "L0_K": 128}
        return dict(self.fixed_inner_block)

    def baseline(self, problem, request):
        return fixed_selection(request, self.contract, self.compiled_block(problem),
                               self._default_geometry(problem))

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self.compiled_block(problem))

    def _default_geometry(self, problem):
        self._shape(problem)
        return {}

    def _geometry_candidates(self, problem, inner_block):
        del inner_block
        self._shape(problem)
        return ({},)

    def resolve(self, problem, selection):
        del selection
        m, n, k, groups = self._shape(problem)
        explicit = problem.semantic_attrs.get("expert_tile_count")
        tilecnt = min(m, groups, 32) if explicit is None else int(explicit)
        return RuntimeTiling(
            args={"M": m, "N": n, "K": k, "numGroups": groups},
            tilecnt=tilecnt,
        )

    def estimate_resources(self, problem, inner_block):
        bm, bn, bk = (int(inner_block[f"BLOCK_SIZE_{a}"]) for a in ("M", "N", "K"))
        l0_k = int(inner_block["L0_K"])
        _, n, k, _ = self._shape(problem)
        optimized = problem.semantic_attrs.get("weight_layout", "k32") == "k32" and k % 128 == 0 and n % 128 == 0
        scale_k = 2 * bk if bn == 256 and bk == 256 and k % (2 * bk) == 0 else 2 * l0_k
        tail_l1 = (bm + bn) * 2 if k % 64 else 0
        tail_ub = max(128, bm, bn) * 2 + bn * 32 if k % 64 else 0
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=(bm * k + bm * (k // 32) if optimized else 2 * bk * bm + 2 * bm * (l0_k // 32)) + 2 * bn * bk + bn * (scale_k // 32) + tail_l1,
            l0a_bytes=2 * bm * l0_k,
            l0b_bytes=2 * bn * l0_k,
            l0c_bytes=2 * bm * bn * 4,
            ub_bytes=3 * bn * bk // 2 + 11 * bm * bn // 2 + 16 * bm + 128 + tail_ub,
            aic_parallelism_limit=problem.hardware.aic_count if problem.hardware else None,
        )

    def estimate_work(self, problem, selection, runtime):
        m, n, k, groups = self._shape(problem)
        bm, bn, bk = (
            int(selection.inner_block[f"BLOCK_SIZE_{axis}"])
            for axis in ("M", "N", "K")
        )
        # This capacity-based bound does not inspect the device counts. Each
        # nonempty group can add at most BM-1 padded rows.
        padded_m = m + min(m, groups) * (bm - 1)
        padded_half = cdiv(n // 2, bn) * bn
        padded_k = cdiv(k, bk) * bk
        logical = m * (n * k + n // 2)
        executed = padded_m * padded_half * (2 * padded_k + 1)
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            padding=executed - logical,
            tile_volume=cdiv(executed, runtime.tilecnt),
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


GROUPED_MATMUL_W4A8_SWIGLU_QUANT = GroupedMatmulW4A8SwigluQuantSpec()
TILING_SPECS = (GROUPED_MATMUL_W4A8_SWIGLU_QUANT,)
