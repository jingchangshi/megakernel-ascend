# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Row tiling for column-concat all_gather (push + counting flags)."""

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
    """Tiles that can sit on AIVs at once (same budget as row-candidate waves)."""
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
    policy_version = "v3"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 32, "BLOCK_N": 256})
    # Default is one tile (TILE_ROWS=M). External multi-rank tiles wait
    # for generation * tilecnt, so all must fit the resident AIV budget.
    # Native planned collectives keep their separate read-completion protocol.
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)
    _include_default_candidate = True

    def _requested_inner_block(self, request):
        request = normalize_request(request, self.contract)
        inner = dict(self.fixed_inner_block)
        inner.update(request.inner_block or {})
        if (inner["BLOCK_M"], inner["BLOCK_N"]) not in (
            (32, 256),
            (16, 512),
            (8, 1024),
            (4, 2048),
            (2, 4096),
        ):
            raise ValueError(f"unsupported all_gather copy block: {inner}")
        return MappingProxyType(inner)

    def baseline(self, problem, request):
        return fixed_selection(
            request,
            self.contract,
            self._requested_inner_block(request),
            self._default_geometry(problem),
        )

    def generate_inner_blocks(self, problem, request):
        # Explicit tuning only: do not change automatic default selection.
        return (self._requested_inner_block(request),)

    def _shape(self, problem):
        planned = bool((problem.semantic_attrs or {}).get("planned_collective"))
        if planned:
            if len(problem.inputs) != 1 or len(problem.outputs) != 3:
                raise ValueError("planned all_gather expects local and output, stage, flags")
            (local,) = problem.inputs
            output, stage, sync = problem.outputs
        else:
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
        if planned:
            from ...shmem import collective_flag_words
            if sync.numel() < collective_flag_words(world_size):
                raise ValueError("planned all_gather flags are too small")
        stage_elements = m * n if planned else world_size * m * n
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
        planned = bool((problem.semantic_attrs or {}).get("planned_collective"))
        limit = _resident_tile_limit(problem) if world_size > 1 and not planned else None
        for geom in super()._geometry_candidates(problem, inner_block):
            if limit is None or cdiv(m, int(geom["TILE_ROWS"])) <= limit:
                yield geom

    def resolve(self, problem, selection):
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError(f"TILE_ROWS must be positive, got {tile_rows}")
        tilecnt = cdiv(m, tile_rows)
        world_size = _world_size(problem)
        planned = bool((problem.semantic_attrs or {}).get("planned_collective"))
        if world_size > 1 and not planned:
            limit = _resident_tile_limit(problem)
            if tilecnt > limit:
                raise ValueError(
                    "all_gather tilecnt must be <= resident AIV count "
                    f"({limit}) when world_size>1: each tile waits for "
                    f"generation*tilecnt, so {tilecnt} tiles deadlock. "
                    "Use a larger TILE_ROWS or keep the default one-tile path."
                )
        if not planned:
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
        Multi-rank DMA-pushes local and tile-loads stage into output; sync
        is a few int32 flags, not a tile. Charging all four tensors as
        tiles doubled the FP32 estimate to 256 KiB and pruned every 910B
        candidate (192 KiB UB).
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


@dataclass(frozen=True)
class PlannedAllGatherSpec(AllGatherSpec):
    """The native protocol publishes the entire input before gathering rows."""

    key = "planned_all_gather.rows"

    def estimate_resources(self, problem, inner_block):
        del inner_block
        # Two DMA buffers: offsets 0 and 96 KiB, at most 90 KiB each.
        return ResourceEstimate(engine=self.engine, ub_bytes=192 * 1024,
                                aiv_parallelism_limit=getattr(problem.hardware, "aiv_count", None))

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        if role == "input":
            return TileFootprint.whole(tensor)
        return super().tile_footprint(resolved, tile_id, tensor, role=role, index=index)


ALL_GATHER = AllGatherSpec()
PLANNED_ALL_GATHER = PlannedAllGatherSpec()
TILING_SPECS = (ALL_GATHER, PLANNED_ALL_GATHER)
