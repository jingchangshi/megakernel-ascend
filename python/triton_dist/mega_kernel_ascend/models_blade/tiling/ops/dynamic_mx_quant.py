# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Dynamic MX quant tiling: row windows over the flattened 2-D problem.

UB accounting follows the Triton kernel's actual live set (one streamed
[BLOCK_M, 32] column block at a time, no cross-iteration accumulation):
the bf16 input, its fp32 conversion, and the fp8 output per lane, plus
per-row reduction scalars and the int64 offset/mask tile. This replaces
the design-doc ops-nn DB-queue model (1584 B per row per 256 columns),
which charges buffers the Triton kernel never keeps resident.
"""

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
from ._base import FixedInnerBlockSpec, RowTilingSpec
from ._contracts import row_contract

# OCP MX block size along the quant axis (one scale byte per block).
MX_BLOCK = 32


def _streaming_ub_bytes(rows: int) -> int:
    """UB live set of the quant kernel for a [rows, MX_BLOCK] inner block.

    The Triton kernel streams one bf16 column block per inner iteration
    with no cross-iteration accumulation, so the residents are per lane:
      - x bf16 load            2 B
      - x fp32 conversion      4 B
      - y fp8 store value      1 B
      - int64 offset tile      8 B
      - bool load/store mask   1 B
    plus per-row scalars: amax, exponent bits, scale_f32, recip (~16 B).
    """
    per_lane = (2 + 4 + 1 + 8 + 1) * MX_BLOCK
    per_row_scalars = 16
    return rows * (per_lane + per_row_scalars)


@dataclass(frozen=True)
class DynamicMxQuantSpec(RowTilingSpec):

    key = "dynamic_mx_quant.rows"
    policy_version = "v1"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    # BLOCK_N covers 8 MX blocks of 32, matching COL_BLOCK_SIZE = 256.
    fixed_inner_block = MappingProxyType(
        {
            "BLOCK_M": 8,
            "BLOCK_N": 256,
        }
    )
    _row_tiles = (8, 16, 24, 32)
    _include_default_candidate = True

    def estimate_resources(self, problem, inner_block):
        # Streaming UB model; see _streaming_ub_bytes. The +128 covers
        # address/mask constants outside the inner block.
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=_streaming_ub_bytes(int(inner_block["BLOCK_M"])) + 128,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])

        full_tasks, tail_rows = divmod(m, tile_rows)
        row_blocks = full_tasks * cdiv(tile_rows, block_m) + cdiv(tail_rows, block_m)
        padded_cols = cdiv(n, block_n) * block_n
        # One bf16 read + one fp8 write per element; the per-block scale byte
        # is amortized and ignored in the work model.
        logical = 2 * m * n
        executed = 2 * row_blocks * block_m * padded_cols
        largest_task_rows = cdiv(min(m, tile_rows), block_m) * block_m
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=2 * largest_task_rows * padded_cols,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        del role, index
        # Row window clamped to M, mirroring the kernel's
        # row_end = min(row_start + TILE_ROWS, M); the inherited row
        # footprint over-claims the last tile.
        args = resolved.runtime.args
        rows_total = int(args["M"])
        tile_rows = int(args["TILE_ROWS"])
        row_start = int(tile_id) * tile_rows
        if row_start >= rows_total:
            return None
        shape = tuple(int(ext) for ext in tensor.shape)
        if len(shape) < 2:
            return TileFootprint.whole(tensor)
        if shape[0] != rows_total:
            return None
        rows = min(tile_rows, rows_total - row_start)
        return TileFootprint(
            (row_start,) + (0,) * (len(shape) - 1), (rows,) + shape[1:])


DYNAMIC_MX_QUANT = DynamicMxQuantSpec()


@dataclass(frozen=True)
class DynamicMxQuant3DSpec(FixedInnerBlockSpec):
    """[E, M, K] MX quant with one tile per TILE_EXPERTS experts (coarse).

    Design-doc 3D tiling: the default covers one whole expert per tile
    (tilecnt = E); candidates merge 2/4 experts per tile for small E.
    Scale is [E, M, S, 2] with S = ceil(K / 64).

    Shares the 2D kernel and its row ABI: the problem is flattened to
    E*M rows, so the packed args are (rows_total, K, TILE_EXPERTS*M) and
    the coarse tile geometry only decides the TILE_ROWS stride.
    """

    key = "dynamic_mx_quant_3d.experts"
    policy_version = "v1"
    contract = TilingContract(
        packed_layout=PackedLayout(fields=("M", "N", "TILE_ROWS")),
        inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
        tile_geometry_fields=frozenset({"TILE_EXPERTS"}),
    )
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType(
        {
            "BLOCK_M": 8,
            "BLOCK_N": 256,
        }
    )

    def _shape(self, problem):
        e, m, k = (int(ext) for ext in problem.inputs[0].shape)
        return e, m, k, (k + 63) // 64

    def _default_geometry(self, problem):
        del problem
        return {"TILE_EXPERTS": 1}

    def _geometry_candidates(self, problem, inner_block):
        del inner_block
        e = self._shape(problem)[0]
        active = max(min(
            problem.intended_block_dim,
            (problem.hardware.aiv_count if problem.hardware else None)
            or problem.intended_block_dim,
        ), 1)
        derived = [max(1, cdiv(e, waves * active)) for waves in (1, 2, 4)]
        return ({"TILE_EXPERTS": experts} for experts in (*derived, 1, 2, 4))

    def resolve(self, problem, selection):
        e, m, k, _ = self._shape(problem)
        tile_experts = int(selection.tile_geometry["TILE_EXPERTS"])
        if tile_experts <= 0:
            raise ValueError(
                f"TILE_EXPERTS must be positive, got {tile_experts}")
        # Row ABI shared with the 2D kernel: rows_total, K, coarse stride.
        rows_total = e * m
        tile_rows = tile_experts * m
        return RuntimeTiling(
            args={
                "M": rows_total,
                "N": k,
                "TILE_ROWS": tile_rows,
            },
            tilecnt=cdiv(rows_total, tile_rows),
        )

    def estimate_resources(self, problem, inner_block):
        # Same streaming UB model as the 2D spec; the expert loop reuses it.
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=_streaming_ub_bytes(int(inner_block["BLOCK_M"])) + 128,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        del runtime
        e, m, k, _ = self._shape(problem)
        tile_experts = int(selection.tile_geometry["TILE_EXPERTS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])

        rows_total = e * m
        tile_rows = tile_experts * m
        full_tasks, tail_rows = divmod(rows_total, tile_rows)
        row_blocks = (
            full_tasks * cdiv(tile_rows, block_m) + cdiv(tail_rows, block_m)
        )
        padded_cols = cdiv(k, block_n) * block_n
        logical = 2 * rows_total * k
        executed = 2 * row_blocks * block_m * padded_cols
        largest_tile_rows = cdiv(min(rows_total, tile_rows), block_m) * block_m
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=2 * largest_tile_rows * padded_cols,
            padding=executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        del role, index
        args = resolved.runtime.args
        rows_total = int(args["M"])
        tile_rows = int(args["TILE_ROWS"])
        row_start = int(tile_id) * tile_rows
        if row_start >= rows_total:
            return None
        row_end = min(row_start + tile_rows, rows_total)
        shape = tuple(int(ext) for ext in tensor.shape)
        if len(shape) == 3:
            # y [E, M, K]: coarse tiles align to expert boundaries.
            m_expert = shape[1]
            e_start = row_start // m_expert
            e_cov = cdiv(row_end - row_start, m_expert)
            return TileFootprint((e_start, 0, 0), (e_cov, shape[1], shape[2]))
        if len(shape) == 4:
            # scale [E, M, S, 2]: contiguous 2*S-byte rows per expert row.
            m_expert = shape[1]
            e_start = row_start // m_expert
            e_cov = cdiv(row_end - row_start, m_expert)
            return TileFootprint(
                (e_start, 0, 0, 0), (e_cov, shape[1], shape[2], shape[3]))
        return TileFootprint.whole(tensor)


DYNAMIC_MX_QUANT_3D = DynamicMxQuant3DSpec()
TILING_SPECS = (DYNAMIC_MX_QUANT, DYNAMIC_MX_QUANT_3D)