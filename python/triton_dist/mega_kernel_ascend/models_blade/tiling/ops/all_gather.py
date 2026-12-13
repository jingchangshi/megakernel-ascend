# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Row tiling for column-concat all_gather (local stage + remote pull)."""
import os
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
from ._contracts import all_gather_contract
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
    # Peer-major: world_size ready counters (one per rank; that rank's
    # peer-group stagers add world_size per call, so a reader waits for
    # generation * world_size) plus one generation epoch slot per tile. tilecnt
    # grows with the replication factor, so the epoch area grows with it.
    return (world_size + tilecnt) * SYNC_FLAG_STRIDE


def _max_reps_override() -> int:
    """Diagnostic cap on REPS (0 = no cap).

    Saturation is the untested regime: at tilecnt == resident budget every AIV
    must be live at once, because a tile that never becomes resident leaves its
    peer group blocked in signal_wait_until. TD_ALLGATHER_MAX_REPS lets a single
    run bisect reps (1, 2, 3, 4, 7 at the GLM prefill shape -> tilecnt 4, 8, 12,
    16, 28) without a rebuild.
    """
    raw = os.environ.get("TD_ALLGATHER_MAX_REPS", "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"TD_ALLGATHER_MAX_REPS must be an integer, got {raw!r}"
        ) from exc
    if value < 1:
        raise ValueError(f"TD_ALLGATHER_MAX_REPS must be >= 1, got {value}")
    return value


def all_gather_replication(
    m: int, block_m: int, world_size: int, budget: int
) -> int:
    """Blocks per peer: fill the resident budget without oversplitting.

    Peer-major geometry fixes which peer a tile copies, but not how many tiles
    share that work. One tile per peer leaves ``world_size`` of ``budget`` AIVs
    busy, and measured per-tile copy time is what decides the call: on Ascend
    950 that is 4 of 56 blocks at tp=4. REPS is capped by the shard's own row
    count so a tall-batch call never launches idle blocks.
    """
    if world_size <= 1:
        return 1
    row_blocks = cdiv(int(m), int(block_m))
    share = max(1, int(budget)) // int(world_size)
    reps = max(1, min(share, row_blocks))
    override = _max_reps_override()
    if override:
        reps = min(reps, override)
    # Chunks are ceil-divided, so an arbitrary reps count leaves the tail
    # replicas with nothing to copy (15 row blocks over 14 blocks = 8 useful).
    # Drop to the number of chunks actually produced: every tile then copies
    # chunk-1 or chunk row blocks.
    return cdiv(row_blocks, cdiv(row_blocks, reps))


@dataclass(frozen=True)
class AllGatherSpec(RowTilingSpec):
    key = "all_gather.rows"
    policy_version = "v6"
    contract = all_gather_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # Peer-major tiling: each tile serves one peer's full column shard [M, N]
    # and copies one row chunk of it.
    # BLOCK_M x BLOCK_N is the per-tile copy window inside that shard.
    # GLM N/rank is 4736 = 4*1024 + 640, so BLOCK_N=1024 gives five passes with
    # the last one 640/1024 useful, instead of one very tall pass whose UB
    # footprint (BLOCK_M * 4736) buys no extra MTE parallelism.
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 1024})
    _copy_blocks = (
        (32, 256),
        (16, 512),
        (8, 1024),
        (4, 2048),
        (2, 4096),
    )
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)
    _include_default_candidate = True

    @staticmethod
    def _padded_elements(m, block_m, block_n, n):
        """Vector elements one tile trips for a full [M, N] shard."""
        return cdiv(m, block_m) * block_m * cdiv(n, block_n) * block_n

    def _fit_copy_block(self, problem, request):
        """Choose BLOCK_M x BLOCK_N that minimises padding over [M, N]."""
        m, n = self._shape(problem)
        default = dict(self.fixed_inner_block)
        best = default
        best_cost = self._padded_elements(m, default["BLOCK_M"], default["BLOCK_N"], n)
        for block_m, block_n in self._copy_blocks:
            cost = self._padded_elements(m, block_m, block_n, n)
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
        """Peer-major: geometry carries no TILE_ROWS; tilecnt comes from resolve."""
        return {}

    def _geometry_candidates(self, problem, inner_block):
        """Exactly one geometry: tilecnt = world_size * REPS (see resolve)."""
        return [{}]

    def resolve(self, problem, selection):
        m, n = self._shape(problem)
        world_size = _world_size(problem)
        # Peer-major: every peer keeps its own tile group, and the group is
        # replicated over the peer's rows to fill the resident block budget.
        block_m = int(selection.inner_block["BLOCK_M"])
        limit = _resident_tile_limit(problem)
        reps = all_gather_replication(m, block_m, world_size, limit)
        tilecnt = world_size * reps if world_size > 1 else 1
        if os.environ.get("TD_ALLGATHER_TILING_LOG"):
            print(
                f"[tiling] all_gather M={m} N={n} ws={world_size} "
                f"block_m={block_m} limit={limit} reps={reps} "
                f"tilecnt={tilecnt}",
                flush=True,
            )
        # tiles never wait on each other, only on their peer's stager, so a
        # tile that is not resident can deadlock the ones that are. Every
        # peer needs at least one tile, so tilecnt >= world_size and a
        # budget below the rank count cannot be honoured by any tiling.
        if tilecnt > limit:
            raise ValueError(
                "all_gather needs one resident AIV per rank: tilecnt "
                f"{tilecnt} (world_size={world_size}, reps={reps}) exceeds "
                f"the resident AIV budget {limit}. Raise the block dim."
            )
        sync = problem.inputs[2]
        need = _sync_words(world_size, tilecnt)
        if sync.numel() < need:
            raise ValueError(
                "all_gather sync_shmem needs >= (world_size + tilecnt) * "
                f"{SYNC_FLAG_STRIDE} = {need} words "
                f"(tilecnt={tilecnt}), got {sync.numel()}"
            )
        return RuntimeTiling(
            args={"M": m, "N": n},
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
        """Count BLOCK_M x BLOCK_N trips over one tile's row chunk."""
        m, n = self._shape(problem)
        world_size = _world_size(problem)
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        tilecnt = max(1, int(getattr(runtime, "tilecnt", world_size)))
        reps = max(1, tilecnt // world_size)
        row_blocks = cdiv(m, block_m)
        # The tail chunk can be short; bill every tile at the tallest chunk.
        executed_rows = min(cdiv(row_blocks, reps), row_blocks) * block_m
        executed_cols = cdiv(n, block_n) * block_n
        logical = world_size * m * n
        executed = executed_rows * executed_cols * tilecnt
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=executed_rows * executed_cols,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        """Peer-major: the tile's group owns column window [0:M, pe*N:(pe+1)*N].

        Tile ``t`` serves peer ``t // reps``, so every replica of a peer group
        reports that peer's window. Rows stay whole-tensor per tile: the group
        only partitions them, so the union is the window and the bound is
        conservative either way.
        """
        if role == "input":
            return TileFootprint.whole(tensor)
        if role == "output" and index == 0:
            args = resolved.runtime.args
            n = max(int(args["N"]), 1)
            m = int(args["M"])
            world_size = max(1, int(tensor.shape[1]) // n)
            tilecnt = max(1, int(getattr(resolved, "tilecnt", world_size)))
            reps = max(1, tilecnt // world_size)
            pe = int(tile_id) // reps
            return TileFootprint((0, pe * n), (m, n))
        return None


ALL_GATHER = AllGatherSpec()
TILING_SPECS = (ALL_GATHER,)
