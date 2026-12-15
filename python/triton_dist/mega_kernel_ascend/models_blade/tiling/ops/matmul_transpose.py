# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the batched matmul with an interleaved batch axis."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingProblem,
    TilingSelection,
    WorkEstimate,
    cdiv,
    require_pow2,
)
from ._base import FixedInnerBlockSpec
from ._selection import fixed_inner_candidates, fixed_selection
from .ascendc._footprints import catlass_window


MATMUL_TRANSPOSE_BATCHED_V1 = TilingContract(
    packed_layout=PackedLayout(
        # A is [M, BATCH, K] and C is [M, BATCH, N]; BATCH is a shape field the
        # kernel needs to rebuild the interleaved row strides.
        fields=("M", "N", "K", "BATCH",
                "TILE_M", "TILE_N", "NUM_TILES_M", "NUM_TILES_N"),
    ),
    # L0 blocks baked into the generated compute call.
    inner_block_fields=frozenset(
        {"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"}),
    # Runtime window one dispatched tile covers inside one batch.
    tile_geometry_fields=frozenset({"TILE_M", "TILE_N"}),
)

def transpose_prefetch_workers(m, n, k, batches, cores):
    """Match the 128-row host grid to the 64-row device traversal."""
    if not (0 < n <= 256 and n % 16 == 0 and 0 < k <= 1024 and k % 512 == 0):
        return 0
    # Cross-job lookahead is only safe with full 64-row panels.
    # The independent-job path handles the last partial panel.
    if m % 64:
        return 0
    workers = min(batches * cdiv(m, 128), cores)
    jobs = batches * cdiv(m, 64)
    # A single job cannot prefetch. Uneven workers cannot safely unroll.
    if workers <= 0 or jobs % workers or not 2 <= jobs // workers <= 4:
        return 0
    return workers


@dataclass(frozen=True)
class MatmulTransposeBatchedSpec(FixedInnerBlockSpec):
    """Schedule 64-row Cube jobs over the 128-row dispatch grid."""

    key = "matmul_transpose.batched.mn"
    policy_version = "v1"
    contract = MATMUL_TRANSPOSE_BATCHED_V1
    engine = "aic"
    buffer_depths = MappingProxyType({"l1": 2, "l0a": 2, "l0b": 2, "l0c": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType(
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64})

    def _block(self, request):
        # Explicit older block pins still use the grid-stride TLA kernel.
        if (request.inner_block or {}).get("BLOCK_SIZE_M") == 128:
            return {**self.fixed_inner_block, "BLOCK_SIZE_M": 128}
        return self.fixed_inner_block

    def baseline(self, problem, request):
        return fixed_selection(request, self.contract, self._block(request), self._default_geometry(problem))

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self._block(request))

    def _shape(self, problem: TilingProblem) -> tuple[int, int, int, int]:
        """Return M, N, K and BATCH from the interleaved operand layouts."""
        if len(problem.inputs) < 2 or not problem.outputs:
            raise ValueError(f"{self.key} expects two inputs and one output")
        a, b = problem.inputs[0], problem.inputs[1]
        if a.ndim != 3 or b.ndim != 3:
            raise ValueError(
                f"{self.key} expects 3-D operands, got "
                f"{tuple(a.shape)} and {tuple(b.shape)}")
        m, batch, k = (int(x) for x in a.shape)
        b_batch, b_k, n = (int(x) for x in b.shape)
        if (b_batch, b_k) != (batch, k):
            raise ValueError(
                f"{self.key}: A is [M={m}, BATCH={batch}, K={k}] so B must be "
                f"[{batch}, {k}, N], got {tuple(b.shape)}")
        return m, n, k, batch

    def _default_geometry(self, problem: TilingProblem):
        return {"TILE_M": 128, "TILE_N": 256}

    def _geometry_candidates(self, problem, inner_block):
        return (self._default_geometry(problem),)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Validate block divisibility and derive the batched runtime ABI."""
        m, n, k, batch = self._shape(problem)
        bm = int(selection.inner_block["BLOCK_SIZE_M"])
        bn = int(selection.inner_block["BLOCK_SIZE_N"])
        bk = int(selection.inner_block["BLOCK_SIZE_K"])
        for name, value in (("BLOCK_SIZE_M", bm),
                            ("BLOCK_SIZE_N", bn),
                            ("BLOCK_SIZE_K", bk)):
            require_pow2(name, value)
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        if tile_m <= 0 or tile_m % bm:
            raise ValueError(
                f"TILE_M must be a positive multiple of BLOCK_SIZE_M={bm}, "
                f"got {tile_m}")
        if tile_n <= 0 or tile_n % bn:
            raise ValueError(
                f"TILE_N must be a positive multiple of BLOCK_SIZE_N={bn}, "
                f"got {tile_n}")
        num_tiles_m = cdiv(m, tile_m)
        num_tiles_n = cdiv(n, tile_n)
        cores = (problem.hardware.aic_count if problem.hardware else None) or 28
        workers = min(batch * num_tiles_m * num_tiles_n, cores)
        stride = problem.semantic_attrs.get("workers", 0)
        if stride and (workers != stride or (bm, bn, bk) != (64, 256, 64)
                       or stride != transpose_prefetch_workers(m, n, k, batch, cores)):
            raise ValueError("Transpose prefetch requires the selected grid and compiled stride to agree")
        return RuntimeTiling(
            args={
                "M": m, "N": n, "K": k, "BATCH": batch,
                "TILE_M": tile_m, "TILE_N": tile_n,
                "NUM_TILES_M": num_tiles_m, "NUM_TILES_N": num_tiles_n,
            },
            tilecnt=workers,
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate L1 and L0 storage for one compiled block.

        One tile computes a single batch slice, so the batch count never
        multiplies the resident footprint.
        """
        sizes = [int(t.element_size())
                 for t in (*problem.inputs, *problem.outputs)]
        dtype_size = max(sizes[:2]) if sizes else 2
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        bk = int(inner_block["BLOCK_SIZE_K"])
        l0a = bm * bk * dtype_size
        l0b = bk * bn * dtype_size
        # A ping-pong stage contains four L0 K fragments. Consecutive
        # jobs alternate between two L0C accumulators.
        prefetch = problem.semantic_attrs.get("workers", 0)
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=(l0a + l0b) * 4 * self.buffer_depths["l1"],
            l0a_bytes=l0a * self.buffer_depths["l0a"],
            l0b_bytes=l0b * self.buffer_depths["l0b"],
            l0c_bytes=bm * bn * 4 * (self.buffer_depths["l0c"] if prefetch else 1),
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Estimate multiply-accumulate work including tile and K padding."""
        m, n, k, batch = self._shape(problem)
        tile_m = int(selection.inner_block["BLOCK_SIZE_M"])
        tile_n = int(selection.inner_block["BLOCK_SIZE_N"])
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        # The K loop steps by BLOCK_SIZE_K, so a K that is not a multiple still
        # executes its final partial block in full.
        padded_k = cdiv(k, block_k) * block_k
        logical = batch * m * n * k
        executed = batch * cdiv(m, tile_m) * cdiv(n, tile_n) * tile_m * tile_n * padded_k
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=tile_m * tile_n * block_k,
            padding=executed - logical,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Map one tile to its window in an interleaved or plain operand."""
        args = resolved.runtime.args
        k = int(args["K"])
        m, n, batches = (int(args[name]) for name in ("M", "N", "BATCH"))
        block = resolved.inner_block
        box = catlass_window(m, n, int(block["BLOCK_SIZE_M"]), int(block["BLOCK_SIZE_N"]),
                             resolved.runtime.tilecnt, tile_id, 0 if m > n else 1, batches)
        batch, row, col = box.start_indices
        nb, nr, nc = box.sizes
        if role == "input" and index == 1:
            return TileFootprint((batch, 0, col), (nb, k, nc))
        if role == "input":
            return TileFootprint((row, batch, 0), (nr, nb, k))
        return TileFootprint((row, batch, col), (nr, nb, nc))


TILING_SPECS = (MatmulTransposeBatchedSpec(),)
