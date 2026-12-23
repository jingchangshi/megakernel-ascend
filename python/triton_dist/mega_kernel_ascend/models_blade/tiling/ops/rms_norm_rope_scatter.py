# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the fused MLA rms_norm + rope + paged-cache scatter."""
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


# Bytes of scale the quantizer emits per compiled quant tile.
_SCALE_BYTES = 4
# Cache rows hold bf16 rope output, so one rope column costs two bytes.
_ROPE_BYTES = 2
# Positional roles of the inputs this contract binds.
_GAMMA_INPUT = 1
_CACHE_INDEX_INPUT = 5


def _rms_norm_rope_scatter_contract() -> TilingContract:
    """Create the runtime ABI for the paired norm/rope scatter dispatch.

    ``D_TILE`` is the cache row pitch in bytes rather than a value derived
    from the head sizes: the kv, rope, and scale regions of one cache row are
    laid out by the caller, so the pitch belongs to the cache tensor and not
    to the widths this kernel normalizes.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("ROW", "RMS_HEAD", "ROPE_HEAD", "TILE_ROWS", "D_TILE"),
        ),
        # Compiled row/column windows for both halves of the dispatch pair.
        inner_block_fields=frozenset({"BLOCK_N", "BLOCK_R", "BLOCK_T"}),
        # Runtime count of source rows one dispatch pair covers.
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


RMS_NORM_ROPE_SCATTER_V1 = _rms_norm_rope_scatter_contract()


@dataclass(frozen=True)
class RmsNormRopeScatterSpec(RowTilingSpec):
    """Row-window scheduling for the paired norm and rope scatter tiles.

    Ascend C splits one row window across two consecutive core ids: the even
    id normalizes and quantizes the leading ``RMS_HEAD`` columns, the odd id
    rotates the trailing ``ROPE_HEAD`` columns. Blade dispatches tiles rather
    than cores, so the pairing becomes ``tileid // 2`` for the row window and
    ``tileid % 2`` for the branch, and the tile count doubles.
    """

    key = "rms_norm_rope_scatter.rows"
    policy_version = "v3"
    contract = RMS_NORM_ROPE_SCATTER_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # BLOCK_N matches the 128-element quant tile so one column block reduces
    # to exactly one scale; BLOCK_R spans the whole rope width in one pass,
    # because the kernel splits the interleaved pairs out of a single span;
    # BLOCK_T bounds the scales a cache row holds, which leave in one run.
    fixed_inner_block = MappingProxyType(
        {"BLOCK_N": 128, "BLOCK_R": 64, "BLOCK_T": 8})

    # One row receives a pair of tasks, as in AscendC. Explicit window
    # pins are still applied by FixedInnerBlockSpec for wider row windows.
    def _default_geometry(self, problem):
        return {"TILE_ROWS": 1}

    def _geometry_candidates(self, problem, inner_block):
        return (self._default_geometry(problem),)

    def _shape(self, problem):
        """Return the source row count and the packed head width.

        The row base reads ``problem.outputs[0]``, but this kernel's only
        output is the paged cache, whose leading dimension counts cache slots
        and not the rows this dispatch walks. Rows come from the activation.
        """
        x = problem.inputs[0]
        if x.ndim < 2:
            raise ValueError(
                f"{self.key} expects a 2-D activation, got {tuple(x.shape)}")
        return int(x.shape[0]), int(x.shape[-1])

    def _heads(self, problem) -> tuple[int, int]:
        """Split the packed head width into its norm and rope halves."""
        _, width = self._shape(problem)
        rms_head = int(problem.inputs[_GAMMA_INPUT].shape[-1])
        rope_head = width - rms_head
        if rope_head <= 0 or rope_head % 2:
            raise ValueError(
                f"{self.key} needs an even rope width, got {rope_head}")
        return rms_head, rope_head

    def _cache_pitch(self, problem) -> int:
        """Return the cache row pitch in bytes."""
        cache = problem.outputs[0]
        if cache.ndim < 2:
            raise ValueError(
                f"{self.key} expects a cache with packed rows, got {tuple(cache.shape)}"
            )
        source = problem.inputs[4]
        allowed = {
            "uint8": 1,
            "int8": 1,
            "float8_e4m3fn": 1,
            "bfloat16": 2,
            "float32": 4,
        }
        for tensor in (source, cache):
            name = str(tensor.dtype).removeprefix("torch.")
            if name not in allowed or tensor.element_size() != allowed[name]:
                raise ValueError(f"{self.key} unsupported cache dtype {tensor.dtype}")
        pitch = int(cache.shape[-1]) * int(cache.element_size())
        if (
            source.ndim < 2
            or int(source.shape[-1]) * source.element_size() != pitch
            or source.numel() * source.element_size()
            != cache.numel() * cache.element_size()
        ):
            raise ValueError(
                f"{self.key} cache aliases must have the same byte span and pitch"
            )
        if hasattr(source, "data_ptr") and hasattr(cache, "data_ptr"):
            if source.data_ptr() != cache.data_ptr():
                raise ValueError(f"{self.key} cache input/output must alias")
        return pitch

    # -- resolve ------------------------------------------------------------

    def resolve(self, problem, selection) -> RuntimeTiling:
        """Derive the runtime ABI and the doubled paired tile count."""
        rows, _ = self._shape(problem)
        rms_head, rope_head = self._heads(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        pitch = self._cache_pitch(problem)
        scales = cdiv(rms_head, int(self.fixed_inner_block["BLOCK_N"]))
        needed = rms_head + rope_head * _ROPE_BYTES + scales * _SCALE_BYTES
        if pitch < needed:
            raise ValueError(
                f"{self.key} cache pitch {pitch} cannot hold {needed} bytes")
        # One compiled pass writes a row's scales and reads its rope span, so
        # neither may need more lanes than its block was compiled for.
        block_t = int(self.fixed_inner_block["BLOCK_T"])
        if scales > block_t:
            raise ValueError(
                f"{self.key} writes a row's scales in one run, so BLOCK_T="
                f"{block_t} cannot hold {scales} of them")
        block_r = int(self.fixed_inner_block["BLOCK_R"])
        if rope_head > block_r:
            raise ValueError(
                f"{self.key} reads the rope span in one pass, so BLOCK_R="
                f"{block_r} cannot cover a {rope_head}-wide rope head")
        # The kernel addresses the kv, rope, and scale regions as typed views
        # of one base, so each region's byte offset must divide by its own
        # element size for a slot index to scale by the pitch.
        if pitch % 4 or rms_head % 2:
            raise ValueError(
                f"{self.key} needs a 4-byte cache pitch and an even norm "
                f"width, got pitch={pitch} rms_head={rms_head}")
        return RuntimeTiling(
            args={
                "ROW": rows,
                "RMS_HEAD": rms_head,
                "ROPE_HEAD": rope_head,
                "TILE_ROWS": tile_rows,
                "D_TILE": pitch,
            },
            # Every row window dispatches a norm tile and a rope tile.
            tilecnt=2 * cdiv(rows, tile_rows),
        )

    # -- cost models --------------------------------------------------------

    def estimate_resources(self, problem, inner_block):
        """Budget both halves, including the last partial quant group."""
        kv, _ = self._heads(problem)
        group = int(inner_block["BLOCK_N"])
        padded = cdiv(kv, group) * group
        # BF16 gamma, FP32 source and rounded copy, FP8 output, FP32 scales.
        norm = 11 * padded + 256
        # FP32 activation and BF16 sine, cosine and rotated result.
        rope = 10 * int(inner_block["BLOCK_R"])
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=norm + rope,
            aiv_parallelism_limit=problem.hardware.aiv_count if problem.hardware else None,
        )

    def estimate_work(self, problem, selection, runtime):
        """Estimate the vector work both halves of each pair really execute.

        Rows are walked one at a time and the last window stops at the row
        count, so the windows together execute exactly the rows that exist
        and no row is padded. Columns still move in whole compiled blocks,
        and a partial block is masked yet executed in full.
        """
        rows, width = self._shape(problem)
        rms_head, rope_head = self._heads(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_n = int(selection.inner_block["BLOCK_N"])
        block_r = int(selection.inner_block["BLOCK_R"])
        norm_cols = cdiv(rms_head, block_n) * block_n
        # Rope walks the whole interleaved span in compiled blocks.
        rope_cols = cdiv(rope_head, block_r) * block_r
        pair_cols = norm_cols + rope_cols
        del runtime
        logical = rows * width
        executed = rows * pair_cols
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            # Tiles are heterogeneous; order on the mean cost of the pair.
            tile_volume=tile_rows * pair_cols // 2,
            padding=executed - logical,
        )

    # -- footprint ----------------------------------------------------------

    def tile_footprint(self, resolved, tile_id, tensor, *,
                       role="input", index=0):
        """Describe the row window and column range one paired tile reads.

        The cache is scattered through a runtime index, so no static window
        describes it and the whole tensor is the only honest answer there.
        """
        args = resolved.runtime.args
        rows = int(args["TILE_ROWS"])
        rms_head = int(args["RMS_HEAD"])
        rope_head = int(args["ROPE_HEAD"])
        shape = tuple(int(x) for x in tensor.shape)
        row_block, is_rope = divmod(int(tile_id), 2)
        start = row_block * rows

        if role == "output":
            return TileFootprint.whole(tensor)
        if index == 4:
            return TileFootprint.whole(tensor)
        if index == _CACHE_INDEX_INPUT:
            # One cache slot per source row, read by both halves.
            return TileFootprint((start,), (rows,))
        if index == _GAMMA_INPUT or len(shape) < 2:
            # gamma is a resident weight every norm tile reads in full.
            return TileFootprint.whole(tensor)
        if shape[0] != int(args["ROW"]):
            return None
        if index == 0:
            # In single-row decode windows, use AscendC's shared row
            # dependency for the KV/RoPE pair. A separate 64-column tail
            # otherwise releases only the odd workers ahead of the KV tiles.
            if int(args["ROW"]) <= 8 and rows == 1 and rms_head == 512 and rope_head == 64:
                return TileFootprint((start, 0), (rows, rms_head + rope_head))
            # The activation halves are disjoint between the paired tiles.
            col_start = rms_head if is_rope else 0
            col_width = rope_head if is_rope else rms_head
            return TileFootprint((start, col_start), (rows, col_width))
        # sin and cos are read by the rope half only.
        return TileFootprint((start, 0), (rows, shape[-1]))


TILING_SPECS = (RmsNormRopeScatterSpec(),)
