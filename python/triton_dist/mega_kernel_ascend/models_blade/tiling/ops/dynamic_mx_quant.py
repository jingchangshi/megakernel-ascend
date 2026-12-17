# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Dynamic MX quant tiling for contiguous row windows and expert groups."""

from dataclasses import dataclass
from types import MappingProxyType

from ....dynamic_mx_quant_config import MAX_UB_GROUPS
from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    WorkEstimate,
    cdiv,
    normalize_request,
)
from ._base import FixedInnerBlockSpec, RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_inner_candidates, fixed_selection

# One scale byte per 32 inputs.
MX_BLOCK = 32


def _streaming_ub_bytes(inner_block):
    elements = int(inner_block["BLOCK_M"]) * int(inner_block["BLOCK_N"])
    # Two BF16 input and FP8 output windows, plus a byte-aligned tail
    # staging window. Maxima and inverses are u16, with two E8M0 queues.
    return 7 * elements + 6 * max(128, elements // MX_BLOCK)


def _quant_work(rows, cols, tile_rows, inner_block):
    groups = 2 * cdiv(cols, 2 * MX_BLOCK)
    elements = int(inner_block["BLOCK_M"]) * int(inner_block["BLOCK_N"])
    capacity = min(MAX_UB_GROUPS, elements // MX_BLOCK)

    def padded_groups(live_groups):
        return cdiv(live_groups, 16) * 16

    def tile_elements(nrows):
        if not nrows or not groups:
            return 0
        if cols % (2 * MX_BLOCK) == 0 and groups <= capacity:
            loops = cdiv(nrows, capacity // groups)
            chunk = cdiv(nrows, loops)
            last = nrows - (loops - 1) * chunk
            return ((loops - 1) * padded_groups(chunk * groups) +
                    padded_groups(last * groups)) * MX_BLOCK
        loops = cdiv(groups, capacity)
        chunk = 2 * cdiv(groups, 2 * loops)
        last = groups - (loops - 1) * chunk
        return nrows * ((loops - 1) * padded_groups(chunk) + padded_groups(last)) * MX_BLOCK

    full, tail = divmod(rows, tile_rows)
    logical = 2 * rows * cols
    executed = 2 * (full * tile_elements(tile_rows) + tile_elements(tail))
    return WorkEstimate(
        logical_work=logical,
        executed_work=executed,
        tile_volume=2 * tile_elements(min(rows, tile_rows)),
        padding=executed - logical,
    )


class _MxVectorTiles:

    def _requested_inner(self, problem, request):
        request = normalize_request(request, self.contract)
        shape = problem.inputs[0].shape
        geometry = dict(self._default_geometry(problem))
        geometry.update(request.tile_geometry or {})
        if len(shape) == 2:
            rows = min(geometry["TILE_ROWS"], int(shape[0]))
        else:
            rows = min(geometry["TILE_EXPERTS"], int(shape[0])) * int(shape[1])
        cols = int(shape[-1])
        span = rows * cols if cols % (2 * MX_BLOCK) == 0 else cols
        # Bound the compiled UB allocation by one task window. Longer
        # windows stream through the same kernel in multiple chunks.
        width = 1 << (max(2048, min(32768, span)) - 1).bit_length()
        pinned = request.inner_block or {}
        block_n = int(pinned.get("BLOCK_N", width // 8))
        if block_n not in (256, 512, 1024, 2048, 4096):
            raise ValueError("dynamic_mx_quant BLOCK_N must be a power of two from 256 to 4096")
        return {"BLOCK_M": 8, "BLOCK_N": block_n}

    def baseline(self, problem, request):
        return fixed_selection(request, self.contract, self._requested_inner(problem, request),
                               self._default_geometry(problem))

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(request, self.contract, self._requested_inner(problem, request))


@dataclass(frozen=True)
class DynamicMxQuantSpec(_MxVectorTiles, RowTilingSpec):

    key = "dynamic_mx_quant.rows"
    policy_version = "v2"
    contract = row_contract()
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()

    def _geometry_candidates(self, problem, inner_block):
        # Match AscendC's row windows independently of the launch width.
        # The shared geometry merger still applies explicit TILE_ROWS pins.
        return (self._default_geometry(problem),)

    def estimate_resources(self, problem, inner_block):
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=_streaming_ub_bytes(inner_block),
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        m, n = self._shape(problem)
        return _quant_work(m, n, int(runtime.args["TILE_ROWS"]), selection.inner_block)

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
class DynamicMxQuant3DSpec(_MxVectorTiles, FixedInnerBlockSpec):
    """[E, M, K] MX quant with one tile per TILE_EXPERTS experts (coarse).

    Design-doc 3D tiling: the default covers one whole expert per tile
    (tilecnt = E); candidates merge 2/4 experts per tile for small E.
    Scale is [E, M, S, 2] with S = ceil(K / 64).

    Shares the 2D kernel and its row ABI: the problem is flattened to
    E*M rows, so the packed args are (rows_total, K, TILE_EXPERTS*M) and
    the coarse tile geometry only decides the TILE_ROWS stride.
    """

    key = "dynamic_mx_quant_3d.experts"
    policy_version = "v2"
    contract = TilingContract(
        packed_layout=PackedLayout(fields=("M", "N", "TILE_ROWS")),
        inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
        tile_geometry_fields=frozenset({"TILE_EXPERTS"}),
    )
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()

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
            ub_bytes=_streaming_ub_bytes(inner_block),
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None
            ),
        )

    def estimate_work(self, problem, selection, runtime):
        e, m, k, _ = self._shape(problem)
        return _quant_work(e * m, k, int(runtime.args["TILE_ROWS"]), selection.inner_block)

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
