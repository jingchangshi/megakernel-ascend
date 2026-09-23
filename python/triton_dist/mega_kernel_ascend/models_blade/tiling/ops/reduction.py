# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugins for Blade reduction kernels."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    WorkEstimate,
    cdiv,
)
from ._base import RowTilingSpec


ARG_MAX_V2_ROWS_V1 = TilingContract(
    packed_layout=PackedLayout(fields=("BATCH", "VOCAB_SIZE", "TILE_ROWS")),
    inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)

CUMSUM_ROWS_CONTRACT = TilingContract(
    packed_layout=PackedLayout(fields=("ROWS", "N", "TILE_ROWS")),
    inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


@dataclass(frozen=True)
class ArgMaxV2Spec(RowTilingSpec):
    """Row-parallel argmax with a compiled vector scan width."""

    key = "arg_max_v2.rows"
    policy_version = "v1"
    contract = ARG_MAX_V2_ROWS_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 4, "BLOCK_N": 256})
    _row_tiles = (4, 8, 16, 32, 64, 128)

    def _shape(self, problem):
        """Read batch and vocabulary dimensions from the logits input."""
        logits = problem.inputs[0]
        if logits.ndim != 2:
            raise ValueError(
                f"{self.key} expects 2-D logits, got {tuple(logits.shape)}")
        return int(logits.shape[0]), int(logits.shape[1])

    def resolve(self, problem, selection):
        """Pack runtime logits dimensions and row dispatch geometry."""
        batch, vocab_size = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        return RuntimeTiling(
            args={
                "BATCH": batch,
                "VOCAB_SIZE": vocab_size,
                "TILE_ROWS": tile_rows,
            },
            tilecnt=cdiv(batch, tile_rows),
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate logits, FP32 compare state, indices, and masks in UB."""
        block_m = int(inner_block["BLOCK_M"])
        block_n = int(inner_block["BLOCK_N"])
        input_bytes = int(problem.inputs[0].element_size())
        ub_bytes = block_m * block_n * (input_bytes + 4 + 8 + 1)
        ub_bytes += block_m * (4 * 4 + 4 + 1)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=ub_bytes,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def _work_tile_volume(self, selection, tile_rows):
        """Include one compiled vocabulary block per scheduled row."""
        return tile_rows * int(selection.inner_block["BLOCK_N"])

    def estimate_work(self, problem, selection, runtime):
        """Model padded rows and the block-rounded vocabulary reduction."""
        batch, vocab_size = self._shape(problem)
        block_n = int(selection.inner_block["BLOCK_N"])
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        padded_rows = int(runtime.tilecnt) * cdiv(tile_rows, block_m) * block_m
        rounded_vocab = cdiv(vocab_size, block_n) * block_n
        logical = batch * vocab_size
        executed = padded_rows * rounded_vocab
        return WorkEstimate(logical, executed,
                            cdiv(tile_rows, block_m) * block_m * rounded_vocab,
                            executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role, index):
        """Describe logits and token-id rows touched by one tile."""
        batch = int(resolved.runtime.args["BATCH"])
        vocab_size = int(resolved.runtime.args["VOCAB_SIZE"])
        tile_rows = int(resolved.runtime.args["TILE_ROWS"])
        row_start = int(tile_id) * tile_rows
        shape = tuple(int(extent) for extent in tensor.shape)
        if role == "input" and index == 0 and shape == (batch, vocab_size):
            return TileFootprint((row_start, 0), (tile_rows, vocab_size))
        if role == "output" and shape in ((batch,), (batch, 1)):
            suffix = () if len(shape) == 1 else (0,)
            sizes = (tile_rows,) if len(shape) == 1 else (tile_rows, 1)
            return TileFootprint((row_start,) + suffix, sizes)
        return TileFootprint.whole(tensor)


@dataclass(frozen=True)
class CumsumRowsSpec(RowTilingSpec):
    """Parallelize cumsum across independent rows of the last dimension."""

    key = "cumsum.rows"
    policy_version = "v1"
    contract = CUMSUM_ROWS_CONTRACT
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 32})
    _row_tiles = (32, 64, 96, 128, 160, 192)

    def _shape(self, problem):
        """Collapse leading dimensions while preserving the scan dimension."""
        tensor = problem.outputs[0] if problem.outputs else problem.inputs[0]
        if tensor.ndim < 1:
            raise ValueError(f"{self.key} expects at least one dimension")
        n = int(tensor.shape[-1])
        rows = int(tensor.numel()) // max(n, 1)
        return rows, n

    def resolve(self, problem, selection):
        """Pack row shape and derive independent row-window tiles."""
        rows, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        return RuntimeTiling(
            args={"ROWS": rows, "N": n, "TILE_ROWS": tile_rows},
            tilecnt=max(cdiv(rows, tile_rows), 1),
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate input, scan state, shifted values, offsets, and masks."""
        block_m = int(inner_block["BLOCK_M"])
        block_n = int(inner_block["BLOCK_N"])
        element_bytes = int(problem.inputs[0].element_size())
        ub_bytes = block_m * block_n * (element_bytes * 3 + 8 + 1)
        ub_bytes += block_m * (element_bytes + 4 + 1)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=ub_bytes,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def _work_tile_volume(self, selection, tile_rows):
        """Include the compiled scan block in each row-window tile."""
        return tile_rows * int(selection.inner_block["BLOCK_N"])

    def estimate_work(self, problem, selection, runtime):
        """Model five scan rounds plus one block-total reduction."""
        rows, n = self._shape(problem)
        block_n = int(selection.inner_block["BLOCK_N"])
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        padded_rows = int(runtime.tilecnt) * cdiv(tile_rows, block_m) * block_m
        rounded_n = cdiv(n, block_n) * block_n
        passes = 6
        logical = rows * n
        executed = padded_rows * rounded_n * passes
        return WorkEstimate(logical, executed,
                            cdiv(tile_rows, block_m) * block_m * rounded_n * passes,
                            executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role, index):
        """Describe the complete rows read or written by one scan tile."""
        del role, index
        rows = int(resolved.runtime.args["ROWS"])
        n = int(resolved.runtime.args["N"])
        tile_rows = int(resolved.runtime.args["TILE_ROWS"])
        row_start = int(tile_id) * tile_rows
        shape = tuple(int(extent) for extent in tensor.shape)
        if not shape or int(tensor.numel()) != rows * n:
            return None
        if len(shape) == 1:
            return TileFootprint((0,), (n,))
        if len(shape) == 2:
            return TileFootprint((row_start, 0), (tile_rows, n))
        # A flattened leading-row window may cross a higher-dimensional axis.
        # Conservatively report the whole tensor for dependency analysis.
        return TileFootprint.whole(tensor)


ARG_MAX_V2 = ArgMaxV2Spec()
CUMSUM_ROWS = CumsumRowsSpec()
TILING_SPECS = (ARG_MAX_V2, CUMSUM_ROWS)
