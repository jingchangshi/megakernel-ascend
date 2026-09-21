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

_TILE_M_CANDIDATES = (64, 128, 32, 256)
_TILE_N_CANDIDATES = (128, 256, 64)


@dataclass(frozen=True)
class MatmulTransposeBatchedSpec(FixedInnerBlockSpec):
    """Batched M-by-N scheduling; one tile is one (batch, M block, N block)."""

    key = "matmul_transpose.batched.mn"
    policy_version = "v1"
    contract = MATMUL_TRANSPOSE_BATCHED_V1
    engine = "aic"
    buffer_depths = MappingProxyType({"l1": 2, "l0a": 2, "l0b": 2, "l0c": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType(
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64})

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
        """Use one compiled M-by-N block as the baseline outer tile."""
        del problem
        return {
            "TILE_M": self.fixed_inner_block["BLOCK_SIZE_M"],
            "TILE_N": self.fixed_inner_block["BLOCK_SIZE_N"],
        }

    def _geometry_candidates(self, problem: TilingProblem, inner_block):
        """Generate outer tiles, dropping windows the shape cannot fill.

        A window whose last inner block starts past the tensor only repeats
        fully masked work, and the shared score prefers the larger tile volume
        whenever utilization ties, so such a candidate would win on a decode
        shape. The GLM value projection hits both axes: N is one head dim, and
        M is the token count, which is small while decoding.
        """
        m, n, _, _ = self._shape(problem)
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        tile_ms = [value for value in _TILE_M_CANDIDATES
                   if value % bm == 0 and value - bm < m]
        tile_ns = [value for value in _TILE_N_CANDIDATES
                   if value % bn == 0 and value - bn < n]
        return (
            {"TILE_M": tile_m, "TILE_N": tile_n}
            for tile_m in (tile_ms or [bm])
            for tile_n in (tile_ns or [bn])
        )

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
        return RuntimeTiling(
            args={
                "M": m, "N": n, "K": k, "BATCH": batch,
                "TILE_M": tile_m, "TILE_N": tile_n,
                "NUM_TILES_M": num_tiles_m, "NUM_TILES_N": num_tiles_n,
            },
            tilecnt=batch * num_tiles_m * num_tiles_n,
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
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=(l0a + l0b) * self.buffer_depths["l1"],
            l0a_bytes=l0a * self.buffer_depths["l0a"],
            l0b_bytes=l0b * self.buffer_depths["l0b"],
            l0c_bytes=bm * bn * 4 * self.buffer_depths["l0c"],
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Estimate multiply-accumulate work including tile and K padding."""
        m, n, k, batch = self._shape(problem)
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        # The K loop steps by BLOCK_SIZE_K, so a K that is not a multiple still
        # executes its final partial block in full.
        padded_k = cdiv(k, block_k) * block_k
        logical = batch * m * n * k
        executed = int(runtime.tilecnt) * tile_m * tile_n * padded_k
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
        tile_m = int(args["TILE_M"])
        tile_n = int(args["TILE_N"])
        num_tiles_m = int(args["NUM_TILES_M"])
        num_tiles_n = int(args["NUM_TILES_N"])
        shape = tuple(int(x) for x in tensor.shape)
        if len(shape) != 3 or num_tiles_m <= 0 or num_tiles_n <= 0:
            return None
        # Same decode the kernel performs on tileid.
        batch_id, block_id = divmod(int(tile_id), num_tiles_m * num_tiles_n)
        pid_m, pid_n = divmod(block_id, num_tiles_n)
        if role == "input" and index == 1:
            # B is [BATCH, K, N]: one batch slice, all K, one N window.
            return TileFootprint((batch_id, 0, pid_n * tile_n), (1, k, tile_n))
        if role == "input":
            # A is [M, BATCH, K]: one M window, one batch column, all K.
            return TileFootprint((pid_m * tile_m, batch_id, 0), (tile_m, 1, k))
        # C is [M, BATCH, N]: one M window, one batch column, one N window.
        return TileFootprint(
            (pid_m * tile_m, batch_id, pid_n * tile_n), (tile_m, 1, tile_n))


TILING_SPECS = (MatmulTransposeBatchedSpec(),)
