# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Row tiling for column-concat all_gather (local stage + remote pull)."""

from dataclasses import dataclass
from types import MappingProxyType

import torch

from ..types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    WorkEstimate,
    cdiv,
    normalize_request,
)
from ._base import RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_selection

# int32 words per flag/epoch slot (mirrors kernels/all_gather.py).
SYNC_FLAG_STRIDE = 16


def _world_size(problem) -> int:
    attrs = problem.semantic_attrs or {}
    if "rank" not in attrs or "world_size" not in attrs:
        raise ValueError(
            "all_gather requires semantic_attrs['rank'] and "
            "semantic_attrs['world_size']"
        )
    rank = int(attrs["rank"])
    world_size = int(attrs["world_size"])
    if world_size <= 0:
        raise ValueError(f"all_gather world_size must be positive, got {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"all_gather rank must be in [0, {world_size}), got {rank}")
    return world_size


def _resident_tile_limit(problem) -> int:
    """Tiles that can sit on AIVs at once (same budget as row-candidate waves).

    Measured on Ascend 950 (m=128, n=37984, ws=8, bf16): end-to-end time
    tracks exactly how many blocks are busy, so tilecnt == intended_block_dim
    is the operating point, not merely the safe ceiling. At block_dim=32,
    TILE_ROWS=4 gives tilecnt=32 and 1466us median; TILE_ROWS=8 gives 16 of
    32 blocks live and 1883us; TILE_ROWS=16 gives 8 live and 2030us. Raising
    block_dim does not help unless TILE_ROWS drops to keep tilecnt in step.
    """
    aiv = problem.hardware.aiv_count if problem.hardware else None
    return max(
        min(
            problem.intended_block_dim,
            aiv or problem.intended_block_dim,
        ),
        1,
    )


def _sync_words(world_size: int, tilecnt: int) -> int:
    return (world_size + tilecnt) * SYNC_FLAG_STRIDE


@dataclass(frozen=True)
class AllGatherSpec(RowTilingSpec):
    key = "all_gather.rows"
    policy_version = "v4"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 256})
    # The copy trips whole BLOCK_M row blocks: a tile with TILE_ROWS < BLOCK_M
    # executes cdiv(TILE_ROWS, BLOCK_M) * BLOCK_M rows, so at TILE_ROWS=16 the
    # row work doubles (measured 1.17-1.24x end-to-end on 910B). Narrowing
    # BLOCK_M to the tile height removes that padding; every pair below keeps
    # the same 8192-element UB footprint as the default.
    _copy_blocks = (
        (32, 256),
        (16, 512),
        (8, 1024),
        (4, 2048),
        (2, 4096),
    )
    # Default is one tile (TILE_ROWS=M). External multi-rank tiles wait
    # for generation * tilecnt, so all must fit the resident AIV budget.
    # Native planned collectives keep their separate read-completion protocol.
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)
    _include_default_candidate = True

    @staticmethod
    def _padded_elements(rows, block_m, block_n, n):
        """Vector elements one tile trips for one rank's shard."""
        return cdiv(rows, block_m) * block_m * cdiv(n, block_n) * block_n

    def _reference_tile_rows(self, problem, request):
        """Tile height the selection is expected to use before any scoring."""
        pinned = (request.tile_geometry or {}).get("TILE_ROWS")
        if pinned:
            return int(pinned)
        m, _ = self._shape(problem)
        if _world_size(problem) == 1:
            return max(m, 1)
        return max(1, cdiv(m, _resident_tile_limit(problem)))

    def _fit_copy_block(self, problem, request):
        """Narrow BLOCK_M to the tile height when that removes row padding."""
        rows = self._reference_tile_rows(problem, request)
        default = dict(self.fixed_inner_block)
        if rows >= default["BLOCK_M"]:
            return default
        _, n = self._shape(problem)
        best = default
        best_cost = self._padded_elements(rows, default["BLOCK_M"], default["BLOCK_N"], n)
        for block_m, block_n in self._copy_blocks:
            if block_m > rows or block_m >= default["BLOCK_M"]:
                continue
            cost = self._padded_elements(rows, block_m, block_n, n)
            if cost < best_cost:
                best = {"BLOCK_M": block_m, "BLOCK_N": block_n}
                best_cost = cost
        return best

    def _requested_inner_block(self, problem, request):
        request = normalize_request(request, self.contract)
        inner = dict(self.fixed_inner_block)
        inner.update(request.inner_block or {})
        if not request.inner_block:
            inner = self._fit_copy_block(problem, request)
        if (inner["BLOCK_M"], inner["BLOCK_N"]) not in self._copy_blocks:
            raise ValueError(f"unsupported all_gather copy block: {inner}")
        return MappingProxyType(inner)

    def baseline(self, problem, request):
        return fixed_selection(
            request,
            self.contract,
            self._requested_inner_block(problem, request),
            self._default_geometry(problem),
        )

    def generate_inner_blocks(self, problem, request):
        # A caller pin compiles exactly that variant; otherwise the block
        # follows the expected tile height (see _fit_copy_block).
        return (self._requested_inner_block(problem, request),)

    def _shape(self, problem):
        if len(problem.inputs) != 3 or len(problem.outputs) != 1:
            raise ValueError("all_gather expects local, stage_shmem, sync_shmem and 1 output")
        local, stage, sync = problem.inputs
        (output,) = problem.outputs
        if local.ndim != 2 or output.ndim != 2:
            raise ValueError(
                "all_gather expects local[M, N] and output[M, N * WORLD_SIZE]"
            )
        m, n = map(int, local.shape)
        world_size = _world_size(problem)
        gathered = (m, n * world_size)
        if any(d <= 0 or d > 2**31 - 1 for d in (m, n, world_size)):
            raise ValueError("all_gather dimensions must be positive int32 values")
        if tuple(output.shape) != gathered:
            raise ValueError(
                "all_gather output must have shape " f"[M, N * WORLD_SIZE] = {gathered}"
            )
        if local.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("all_gather local must be BF16, FP16, or FP32")
        if output.dtype != local.dtype or stage.dtype != local.dtype:
            raise ValueError("all_gather stage/output dtype must match local")
        if sync.dtype != torch.int32:
            raise ValueError("all_gather sync_shmem must be int32")
        stage_elements = world_size * m * n
        if stage.numel() < stage_elements:
            raise ValueError(
                f"all_gather stage_shmem needs >= {stage_elements} elements, got {stage.numel()}"
            )
        if local.device != output.device or local.device != stage.device:
            raise ValueError("all_gather tensors must be on the same device")
        if sync.device != local.device:
            raise ValueError("all_gather sync_shmem must be on the same device")
        if local.device.type not in ("cpu", "npu"):
            raise ValueError("all_gather expects CPU metadata or NPU tensors")
        if not all(t.is_contiguous() for t in (local, stage, sync, output)):
            raise ValueError("all_gather tensors must be contiguous")
        return m, n

    def _default_geometry(self, problem):
        """One tile owns the full local row count unless the caller splits."""
        m, _ = self._shape(problem)
        return {"TILE_ROWS": max(m, 1)}

    def _geometry_candidates(self, problem, inner_block):
        """Drop multi-rank splits that cannot all reside on AIVs at once."""
        world_size = _world_size(problem)
        m, _ = self._shape(problem)
        limit = _resident_tile_limit(problem) if world_size > 1 else None
        block_m = int(inner_block["BLOCK_M"])
        narrowed = block_m < int(self.fixed_inner_block["BLOCK_M"])
        whole = []
        ragged = []
        for geom in super()._geometry_candidates(problem, inner_block):
            rows = int(geom["TILE_ROWS"])
            if limit is not None and cdiv(m, rows) > limit:
                continue
            # A narrowed row block only pays off on whole blocks: a ragged
            # tile would pad exactly what the narrower block removed.
            if narrowed and rows % block_m:
                ragged.append(geom)
            else:
                whole.append(geom)
        return whole or ragged

    def resolve(self, problem, selection):
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        tilecnt = cdiv(m, tile_rows)
        world_size = _world_size(problem)
        if world_size > 1:
            limit = _resident_tile_limit(problem)
            if tilecnt > limit:
                raise ValueError(
                    "all_gather tilecnt must be <= resident AIV count "
                    f"({limit}) when world_size>1: each tile waits for "
                    f"generation*tilecnt, so {tilecnt} tiles deadlock. "
                    "Use a larger TILE_ROWS or keep the default one-tile path."
                )
        sync = problem.inputs[2]
        need = _sync_words(world_size, tilecnt)
        if sync.numel() < need:
            raise ValueError(
                "all_gather sync_shmem needs >= (world_size + tilecnt) * "
                f"{SYNC_FLAG_STRIDE} = {need} words for tilecnt={tilecnt}, "
                f"got {sync.numel()}"
            )
        return RuntimeTiling(
            args={"M": m, "N": n, "TILE_ROWS": tile_rows},
            tilecnt=tilecnt,
        )

    def estimate_resources(self, problem, inner_block):
        """Bill the BLOCK_M x BLOCK_N vectors the kernel actually stages.

        world_size=1 copies local->output and never touches stage/sync.
        Multi-rank stages local into its own slot, then pulls every peer's
        slot into UB and writes output; sync is a few int32 flags, not a
        tile. Charging all four tensors as tiles doubled the FP32 estimate
        to 256 KiB and pruned every 910B candidate (192 KiB UB).
        """
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        local, stage, _sync = problem.inputs
        (output,) = problem.outputs
        if _world_size(problem) == 1:
            sizes = [int(local.element_size()), int(output.element_size())]
        else:
            sizes = [int(stage.element_size()), int(output.element_size())]
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=rows * cols * sum(sizes) * self.buffer_depths["ub"],
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        """Count BLOCK_M x BLOCK_N trips over each rank's column shard."""
        del runtime
        m, n = self._shape(problem)
        world_size = _world_size(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        tiles = cdiv(m, tile_rows)
        executed_rows = tiles * cdiv(tile_rows, block_m) * block_m
        executed_cols = cdiv(n, block_n) * block_n
        logical = world_size * m * n
        executed = executed_rows * executed_cols * world_size
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=cdiv(tile_rows, block_m) * block_m * executed_cols * world_size,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        """local/output are the row window; stage and sync are whole-tensor."""
        if role == "input" and index != 0:
            del resolved, tile_id
            return TileFootprint.whole(tensor)
        rows = int(resolved.runtime.args["TILE_ROWS"])
        start = int(tile_id) * rows
        n = int(resolved.runtime.args["N"])
        if role == "input" and index == 0:
            return TileFootprint((start, 0), (rows, n))
        if role == "output" and index == 0:
            return TileFootprint((start, 0), (rows, int(tensor.shape[1])))
        return None


ALL_GATHER = AllGatherSpec()
TILING_SPECS = (ALL_GATHER,)
