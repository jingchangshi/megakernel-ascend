# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""W4A8 argument packing and repeated workers over flattened output blocks."""

import struct
from dataclasses import dataclass
from types import MappingProxyType

import torch
from ...memory import tensors_overlap
from ...input_shapes import physical_tensor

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


@dataclass(frozen=True)
class _AscendCArgsLayout(PackedLayout):
    """The native GroupedMatmulOpArgs struct, without changing other op ABIs."""

    @property
    def size(self):
        return struct.calcsize("<5Q")

    def pack(self, args):
        if set(args) != set(self.fields):
            raise ValueError(f"W4A8 runtime args must be exactly {self.fields}")
        return struct.pack("<5Q", *(int(args[name]) for name in self.fields))


@dataclass(frozen=True)
class GroupedMatmulW4A8Spec(FixedInnerBlockSpec):
    key = "grouped_matmul_w4a8.workers"
    policy_version = "v2"
    engine = "aic"
    contract = TilingContract(
        packed_layout=_AscendCArgsLayout(
            ("M", "N", "K", "numGroups", "expertTileCount")
        ),
        inner_block_fields=frozenset({"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "L0_K"}),
        tile_geometry_fields=frozenset(),
    )
    default_configs = ()
    buffer_depths = MappingProxyType({"l1": 2, "l0a": 2, "l0b": 2, "l0c": 2})

    def _shape(self, problem):
        if len(problem.inputs) != 7 or len(problem.outputs) != 2:
            raise ValueError(
                "W4A8 expects X, W, groupList, scaleA, scaleB, active_experts, "
                "expert_depend and outputs Y, expert"
            )
        if problem.semantic_attrs:
            if set(problem.semantic_attrs) != {"expert_tile_count"}:
                raise ValueError("grouped_matmul_w4a8 only supports the expert_tile_count attribute")
            lanes = problem.semantic_attrs["expert_tile_count"]
            if isinstance(lanes, bool) or not isinstance(lanes, int) or lanes <= 0:
                raise ValueError("grouped_matmul_w4a8 expert_tile_count must be a positive integer")
        x, w, groups, sa, sb, active, depend = problem.inputs
        y, expert = problem.outputs
        if x.ndim not in (2, 3) or w.ndim != 5 or groups.ndim != 1 or y.ndim != 2:
            raise ValueError(
                "W4A8 expects 2D/3D X, 5D Weight4BitnZ bytes, 1D endpoints and 2D Y"
            )
        k = int(x.shape[-1])
        m = int(x.numel()) // max(k, 1)
        g, kb, nb, ni, packed_ki = map(int, physical_tensor(w).shape)
        n = nb * 16
        if any(d <= 0 or d > 2**32 - 1 for d in (m, n, k, g)) or g > 65535:
            raise ValueError("W4A8 requires positive uint32 dimensions and at most 65535 groups")
        # Both accepted shapes describe the same packed byte stream.
        if (
            k % 32
            or ni != 16
            or not (
                (kb, packed_ki) == (k // 32, 16)
                or (k % 64 == 0 and (kb, packed_ki) == (k // 64, 32))
            )
        ):
            raise ValueError(
                "Weight4BitnZ bytes must be [G,K/32,N/16,16,16] "
                "or [G,K/64,N/16,16,32]"
            )
        if tuple(groups.shape) != (g,) or tuple(y.shape) != (m, n):
            raise ValueError(
                "W4A8 endpoints[G] and Y[flattened_X_rows,N] must match X and W"
            )
        if active.shape != (g + 1,) or active.dtype != torch.int32:
            raise ValueError(
                "active_experts must be int32 [G+1]: count followed by expert IDs"
            )
        if any(t.shape != (g,) or t.dtype != torch.int64 for t in (depend, expert)):
            raise ValueError(
                "expert_depend and expert must be int64 [G] graph dependency tensors"
            )
        # Native layouts store E8M0 pairs, padding the K-block count to even.
        pairs = cdiv(k, 64)
        if tuple(sa.shape) not in ((m, pairs, 2), (m, pairs * 2)) or tuple(sb.shape) not in (
            (g, n, pairs, 2),
            (g, n, pairs * 2),
        ):
            raise ValueError(
                "W4A8 scales must be [M,ceil(K/64),2] / [G,N,ceil(K/64),2] (or flattened pairs)"
            )
        raw_bytes = (torch.uint8, torch.int8)
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        scale_dtypes = raw_bytes + ((e8m0,) if e8m0 is not None else ())
        if x.dtype not in (torch.float8_e4m3fn, *raw_bytes) or w.dtype not in raw_bytes:
            raise ValueError("W4A8 requires E4M3/raw-byte X and raw-byte Weight4BitnZ W")
        if (
            groups.dtype != torch.int64
            or sa.dtype not in scale_dtypes
            or sb.dtype not in scale_dtypes
            or y.dtype != torch.bfloat16
        ):
            raise ValueError(
                "W4A8 requires INT64 endpoints, E8M0/raw-byte scales and BF16 output"
            )

        tensors = (x, w, groups, sa, sb, active, depend, y, expert)
        names = (
            "x",
            "weight",
            "group_list",
            "scale_a",
            "scale_b",
            "active_experts",
            "expert_depend",
            "output",
            "expert",
        )
        device = x.device
        if device.type not in ("cpu", "npu"):
            raise ValueError(f"W4A8 requires CPU planning buffers or NPU buffers, got {device}")
        for name, tensor in zip(names, tensors):
            if tensor.device != device:
                raise ValueError(
                    f"W4A8 requires all buffers on the same device; "
                    f"x is on {device}, but {name} is on {tensor.device}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"W4A8 requires contiguous {name}; got strides {tensor.stride()}")

        for output_index in (7, 8):
            output = tensors[output_index]
            for name, tensor in zip(names[:output_index], tensors[:output_index]):
                if tensors_overlap(physical_tensor(output), physical_tensor(tensor)):
                    raise ValueError(f"W4A8 output must not overlap {name}")

        return m, n, k, g

    def _inner_block(self, problem):
        # Match DispatchGroupedMatmul, including SmallM precedence.
        m, n, k, _ = self._shape(problem)
        if m <= 64:
            tile = (16, 256, 256, 128)
        elif n <= 512 and k >= 2048:
            tile = (16, 16, 3072, 512)
        elif n >= 2048 and k <= 512:
            tile = (64, 512, 128, 64)
        else:
            tile = (128, 256, 256, 128)
        return dict(zip(("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "L0_K"), tile))

    def baseline(self, problem, request):
        return fixed_selection(request, self.contract, self._inner_block(problem), {})

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self._inner_block(problem))

    def _geometry_candidates(self, problem, inner_block):
        self._shape(problem)
        return ({},)

    def resolve(self, problem, selection):
        m, n, k, g = self._shape(problem)
        explicit = problem.semantic_attrs.get("expert_tile_count")
        lanes = min(m, g, 32) if explicit is None else int(explicit)
        return RuntimeTiling(
            args={
                "M": m,
                "N": n,
                "K": k,
                "numGroups": g,
                "expertTileCount": lanes,
            },
            tilecnt=lanes,
        )

    def estimate_resources(self, problem, inner_block):
        bm, bn, bk = (int(inner_block[f"BLOCK_SIZE_{a}"]) for a in ("M", "N", "K"))
        l0_k = int(inner_block["L0_K"])
        _, _, k, _ = self._shape(problem)
        mx_k = bk if max(bm, bn) * l0_k == 32768 else l0_k
        # A final unpaired K32 block requires zero padding and sanitized MX exponents.
        tail_l1 = 2 * (bm + bn) if k % 64 else 0
        tail_ub = 2 * max(128, bm, bn) + 32 * bn if k % 64 else 0
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=2 * (bm + bn) * (bk + mx_k // 32) + tail_l1,
            l0a_bytes=2 * bm * l0_k,
            l0b_bytes=2 * bn * l0_k,
            l0c_bytes=2 * 4 * bm * bn,
            ub_bytes=2 * (bn * bk // 4 + bn * bk // 2) + tail_ub,
            aic_parallelism_limit=problem.hardware.aic_count if problem.hardware else None,
        )

    def estimate_work(self, problem, selection, runtime):
        m, n, k, g = self._shape(problem)
        bm, bn, bk = (int(selection.inner_block[f"BLOCK_SIZE_{a}"]) for a in ("M", "N", "K"))
        # Endpoints remain on device; this is a capacity-based padding bound.
        padded_m = m + min(m, g) * (bm - 1)
        logical = m * n * k
        executed = padded_m * cdiv(n, bn) * bn * cdiv(k, bk) * bk
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            padding=executed - logical,
            tile_volume=cdiv(executed, runtime.tilecnt),
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        # Runtime expert ownership requires dependencies on all producer tasks.
        return TileFootprint.whole(tensor)


GROUPED_MATMUL_W4A8 = GroupedMatmulW4A8Spec()
TILING_SPECS = (GROUPED_MATMUL_W4A8,)
