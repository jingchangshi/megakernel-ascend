# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Row tiling and host validation for BF16-to-FP8 DynamicQuantV2."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Optional

import torch
from ...memory import TensorRef, tensors_overlap
from ...input_shapes import physical_tensor

from ..types import (
    ResolvedTiling,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingProblem,
    TilingSelection,
    WorkEstimate,
    cdiv,
)
from ._base import RowTilingSpec
from ._contracts import row_contract


@dataclass(frozen=True)
class DynamicQuantV2Spec(RowTilingSpec):
    key = "dynamic_quant_v2.rows"
    policy_version = "v6"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 1, "BLOCK_N": 256})
    _row_tiles = (1, 2, 4, 8)
    _include_default_candidate = True

    def _shape(self, problem: TilingProblem) -> tuple[int, int]:
        """Validate the Blade host interface and return its row/column counts."""
        if len(problem.inputs) != 1 or len(problem.outputs) != 3:
            raise ValueError("dynamic_quant_v2 requires one input x and three outputs y, scale, offset")
        attrs = problem.semantic_attrs or {}
        if set(attrs) - {"is_symmetrical"}:
            raise ValueError("dynamic_quant_v2 supports only is_symmetrical")
        mode = attrs.get("is_symmetrical", False)
        if type(mode) not in (bool, int) or mode not in (0, 1):
            raise ValueError("is_symmetrical must be bool or integer 0/1")
        x, = problem.inputs
        y, scale, offset = problem.outputs
        tensors = (x, y, scale, offset)
        if not all(
            all(hasattr(t, name) for name in ("shape", "dtype", "device"))
            and all(callable(getattr(t, name, None))
                    for name in ("numel", "element_size", "is_contiguous", "data_ptr"))
            for t in tensors
        ):
            raise ValueError("dynamic_quant_v2 requires four tensor descriptors")
        if x.ndim != 2:
            raise ValueError("dynamic_quant_v2 requires 2-D x [M, N]")
        m, n = map(int, x.shape)
        if min(m, n) <= 0 or max(m, n) > 2**31 - 1:
            raise ValueError("dynamic_quant_v2 requires positive int32 row/channel dimensions")
        if tuple(y.shape) != (m, n):
            raise ValueError("dynamic_quant_v2 requires y.shape == x.shape")
        if tuple(scale.shape) != (m,) or tuple(offset.shape) != (m,):
            raise ValueError("dynamic_quant_v2 requires scale and offset shape [M]")
        if x.dtype != torch.bfloat16 or y.dtype != torch.float8_e4m3fn:
            raise ValueError("dynamic_quant_v2 requires BF16 x and FP8 E4M3FN y")
        if scale.dtype != torch.float32 or offset.dtype != torch.float32:
            raise ValueError("dynamic_quant_v2 requires FP32 scale and offset")
        if any(t.device != x.device for t in tensors):
            raise ValueError("dynamic_quant_v2 tensors must share one device")
        if x.device.type not in ("cpu", "npu"):
            raise ValueError("dynamic_quant_v2 expects CPU metadata or NPU tensors")
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError("dynamic_quant_v2 tensors must be contiguous")
        # Byte ranges include view offsets and dtype sizes; disjoint views are safe.
        output_ranges = []
        for name, output in (("y", y), ("scale", scale), ("offset", offset)):
            for other_name, other in output_ranges:
                if tensors_overlap(output, other):
                    raise ValueError(f"dynamic_quant_v2 {other_name} and {name} must not overlap")
            output_ranges.append((name, output))
        return m, n

    def _geometry_candidates(self, problem, inner_block):
        if problem.op_type == "dynamic_quant_v2_indexer":
            return (self._default_geometry(problem),)
        return super()._geometry_candidates(problem, inner_block)

    def resolve(self, problem, selection):
        if problem.op_type != "dynamic_quant_v2_indexer":
            return super().resolve(problem, selection)
        m, n = self._shape(problem)
        if n != 128 or problem.semantic_attrs.get("is_symmetrical"):
            raise ValueError("the indexer kernel requires asymmetric quantization of 128-wide rows")
        # AscendC assigns one extra row to each of the first M % workers
        # tiles. The selection bounds the largest window. Pack the base size.
        workers = min(m, self.default_cores)
        return RuntimeTiling(args={"M": m, "N": n, "TILE_ROWS": m // workers}, tilecnt=workers)

    def estimate_resources(
        self, problem: TilingProblem, inner_block: Mapping[str, int]
    ) -> ResourceEstimate:
        # 160 rows of BF16 input, FP8 output and two FP32 statistics.
        indexer_bytes = 160 * (128 * 3 + 8) if problem.op_type == "dynamic_quant_v2_indexer" else 0
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=max(indexer_bytes, int(inner_block["BLOCK_N"]) * 32 + 128),
            aiv_parallelism_limit=problem.hardware.aiv_count if problem.hardware else None,
        )

    def estimate_work(
        self,
        problem: TilingProblem,
        selection: TilingSelection,
        runtime: RuntimeTiling,
    ) -> WorkEstimate:
        """Estimate relative work for tiling choices, not measured execution time."""
        del runtime
        m, n = self._shape(problem)
        rows = int(selection.tile_geometry["TILE_ROWS"])
        block_n = int(selection.inner_block["BLOCK_N"])
        # Count full column chunks, including unused positions in the last one.
        padded_n = cdiv(n, block_n) * block_n
        # Two input passes and one output, plus the asymmetric minimum calculation.
        factor = 3 if (problem.semantic_attrs or {}).get("is_symmetrical", False) else 4
        return WorkEstimate(
            logical_work=factor * m * n,
            executed_work=factor * m * padded_n,
            tile_volume=factor * min(m, rows) * padded_n,
            padding=factor * m * (padded_n - n),
        )

    def tile_footprint(
        self,
        resolved: ResolvedTiling,
        tile_id: int,
        tensor: torch.Tensor,
        *,
        role: str = "input",
        index: int = 0,
    ) -> Optional[TileFootprint]:
        """Describe the tensor region this tile accesses for dependency scheduling."""
        args = resolved.runtime.args
        m, n, rows = (int(args[key]) for key in ("M", "N", "TILE_ROWS"))
        if not 0 <= tile_id < resolved.tilecnt:
            return None
        # Uniform manual windows cover at least M rows, with a clipped tail.
        extra = max(0, m - resolved.tilecnt * rows)
        start = int(tile_id) * rows + min(tile_id, extra)
        size = min(rows + int(tile_id < extra), m - start)
        # x and y cover every column of the assigned rows. Scale and offset
        # cover only one value per row, so their regions are one-dimensional.
        if (role, index) in (("input", 0), ("output", 0)):
            return TileFootprint((start, 0), (size, n))
        if role == "output" and index in (1, 2):
            return TileFootprint((start,), (size,))
        return None


DYNAMIC_QUANT_V2 = DynamicQuantV2Spec()
TILING_SPECS = (DYNAMIC_QUANT_V2,)
