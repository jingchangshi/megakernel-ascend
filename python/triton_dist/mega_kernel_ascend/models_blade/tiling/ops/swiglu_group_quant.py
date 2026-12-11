# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for fused SwiGLU plus microscaling group quant."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from types import MappingProxyType

from ....kernels.swiglu_group_quant import column_pass
from ..hardware import fits_hardware
from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingRequest,
    WorkEstimate,
    cdiv,
    normalize_request,
)
from ._base import RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_selection, merge_geometry


ROW_REDUCE_V1 = row_contract()

# The vendor tiling fits its window to this UB budget (the ``ubSize`` default
# the AscendC op tiles with), so the TD entry admits blocks against the same
# figure.  The hardware profile's 512 KiB is the raw device number; a
# megakernel AIV op only gets what the runtime leaves, and the vendor budget
# is the number the calibrated operator is built around.
_VENDOR_UB_BYTES = 253952

# Every compiled column block must stay a multiple of the 32-element
# microscaling group so group reductions never straddle a column block.
_NARROW_INNER_BLOCK = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 256})

# The vendor splits its column pass at most once per binary digit; the smallest
# block worth compiling is one 32-element group.
_MIN_COLUMN_BLOCK = 32


def _round_up(value: int, align: int) -> int:
    """Round ``value`` up to a multiple of ``align`` (vendor ``RoundUp``)."""
    return cdiv(int(value), int(align)) * int(align)


def _matching_blocks(request, contract, candidates):
    """Apply caller InnerBlock pins to an ordered candidate list."""
    pins = normalize_request(request, contract).inner_block or {}
    result = []
    for block in candidates:
        if (all(block[name] == value for name, value in pins.items())
                and block not in result):
            result.append(block)
    if not result:
        raise ValueError(f"Unavailable InnerBlock pins: {dict(pins)}")
    return tuple(result)


def _filter_blocks(estimate, problem, candidates):
    """Drop the candidates the vendor UB budget cannot hold.

    A HardwareProfile reports the raw device UB; the vendor tiling fits the
    same op into ``_VENDOR_UB_BYTES``, so the budget is capped there before the
    fit check.  Profiles that report less keep their own (smaller) figure and
    fall back to the narrow block; a profile with no UB figure at all cannot
    reject anything.
    """
    hardware = problem.hardware
    if hardware is None or hardware.ub_bytes is None:
        return candidates
    hardware = replace(
        hardware, ub_bytes=min(int(hardware.ub_bytes), _VENDOR_UB_BYTES))
    return tuple(
        block for block in candidates
        if fits_hardware(hardware, estimate(problem, block))[0])


def _widest_column(cols: int) -> int:
    """Widest power-of-two column block inside the vendor's ``dFactor`` pass."""
    return max(_MIN_COLUMN_BLOCK, 1 << (int(cols).bit_length() - 1))


def _split_factor(quant_mode: int) -> int:
    """Columns per E8M0 scale byte: 32 for MX, 128 for the block modes."""
    return 32 if int(quant_mode) == 1 else 128


def vendor_ub_bytes(rows, cols, *, quant_mode=1, has_weight=False,
                    output_origin=True):
    """UB footprint the vendor tiling fits (``CalcMxQuantTotalSize``).

    Ported field for field from ``swiglu_group_quant_tiling.h`` so the TD
    entry admits exactly the blocks the AscendC op would: two double-buffered
    bf16 input blocks, the double-buffered fp8 output, the row-major scale
    bytes, the single-buffered fp32 result and its per-8-column inverse
    scales, plus the optional row weights and the bf16 ``y_origin`` block.
    """
    rows = int(rows)
    cols = int(cols)
    scale_cols = cdiv(cols, _split_factor(quant_mode))
    b16 = 4 * _round_up(cols, 16)
    total = 2 * rows * b16                      # x0 / x1, double buffered
    total += 2 * rows * _round_up(cols, 32)     # y (fp8), double buffered
    total += 2 * _round_up(rows * scale_cols, 32)   # y_scale bytes
    total += 4 * rows * _round_up(cols, 8)      # fp32 SwiGLU result
    total += 4 * rows * _round_up(cdiv(cols, 8), 8)  # inverse scales
    if has_weight:
        total += 2 * _round_up(rows, 8) * 4     # per-row topk weight
    if output_origin:
        total += rows * b16                     # y_origin (bf16)
    return total


@dataclass(frozen=True)
class _VendorTiling:
    """The vendor tiling fields the TD schedule consumes."""

    d_factor: int
    row_factor: int
    d_loop: int
    expert_tile_count: int


# Exactly the context the AscendC route builds (see
# ``ascendc_swiglu_group_quant.py``, ported from
# ``register_swiglu_group_quant.cpp``): the vendor func reads
# ``expert_tile_count``/``quantMode`` and backs ``ubSize``/``hasWeight``/
# ``clampLimit`` with its own defaults (253952 / 0 / 0.0).  Sending the same
# pair keeps both routes reading one window.
_DEFAULT_EXPERT_TILE_COUNT = 32
_DEFAULT_QUANT_MODE = 1
_ASCENDC_OP = "swiglu_group_quant"


@lru_cache(maxsize=32)
def _vendor_tiling(rows, n_cols, lanes, quant_mode):
    """Read the vendor tiling fields, or None when the ext is unusable.

    Only shape/dtype/stride reach the vendor func: it reads ``x``'s shape and
    the length of ``groupList``, while ``dFactor``/``rowFactor`` do not depend
    on the group count or the core count.  The tensors are ``meta`` tensors, so
    a large MoE shape costs no memory, and no device is touched.
    """
    try:
        import torch

        from .ascendc._ext_loader import load_op_tiling_ext, make_ctx

        meta = {"device": "meta"}
        group = torch.empty(lanes, dtype=torch.int64, **meta)
        x = torch.empty(rows, 2 * n_cols, dtype=torch.bfloat16, **meta)
        y = torch.empty(rows, n_cols, dtype=torch.float8_e4m3fn, **meta)
        y_scale = torch.empty(rows, (n_cols + 63) // 64, 2,
                              dtype=torch.float8_e8m0fnu, **meta)
        y_origin = torch.empty(rows, n_cols, dtype=torch.bfloat16, **meta)
        ext = load_op_tiling_ext(_ASCENDC_OP)
        ctx = make_ctx(
            _ASCENDC_OP,
            [x, group, group.clone()],
            [y, y_scale, y_origin, group.clone()],
            attrs={"expert_tile_count": _DEFAULT_EXPERT_TILE_COUNT,
                   "quantMode": int(quant_mode)},
        )
        data, _ = ext.swiglu_group_quant_tiling(ctx)
        geometry = _VendorTiling(
            d_factor=int(data.dFactor),
            row_factor=int(data.rowFactor),
            d_loop=int(data.dLoop),
            expert_tile_count=int(data.expertTileCount),
        )
        # dLoop > 1 means the vendor itself splits the width; the TD kernel
        # covers dFactor in one pass, so that window is not one we can align
        # with -- fall back to the operator defaults instead of guessing.
        return geometry if geometry.d_loop == 1 else None
    except (OSError, RuntimeError, TypeError, ValueError,
            AttributeError, ImportError, KeyError, IndexError):
        # A missing or half-loadable ext must fall back, never break the
        # build: exec_module raises ImportError when a .so dependency is
        # missing, and shape/attr mismatches surface as the rest.
        return None


def _vendor_block(problem, rows, n_cols, lanes, estimate, lane_rows=None):
    """Return the AscendC-aligned InnerBlock for this problem, or None.

    ``rowFactor`` is the vendor's UB-fitted row window; the compiled row block
    is the largest power of two inside it (an ``tl.arange`` extent), narrowed
    to the rows a single expert lane actually holds when the grouped entry
    passes ``lane_rows``.  The column block is the widest power of two inside
    ``dFactor``, so one row block still covers the vendor's single column pass.
    The budget check runs last: a profile that cannot hold the vendor window
    keeps the operator default.
    """
    quant_mode = int((problem.semantic_attrs or {}).get(
        "quantMode", _DEFAULT_QUANT_MODE))
    geometry = _vendor_tiling(rows, n_cols, lanes, quant_mode)
    if geometry is None or geometry.d_loop != 1:
        # ``dLoop > 1`` means the vendor splits the width into several passes;
        # the TD kernel runs one column pass, so there is no window to copy.
        return None
    column = _widest_column(geometry.d_factor)
    ceiling = max(1, int(geometry.row_factor))
    if lane_rows is not None:
        ceiling = max(1, min(ceiling, int(lane_rows)))
    for row in (r for r in _ROW_POOL if r <= ceiling):
        block = {"BLOCK_M": row, "BLOCK_N": column}
        if _filter_blocks(estimate, problem, (block,)):
            return block
    return None


_ASCENDC_OP = "swiglu_group_quant"

# Ascending operator row depths: ``rowFactor`` reaches 54 on a narrow width,
# so the pool has to allow deeper row blocks than the old fixed 8.
_ROW_POOL = (64, 32, 16, 8, 4, 2, 1)


@dataclass(frozen=True)
class SwigluGroupQuantSpec(RowTilingSpec):
    """Row-window scheduling and resident UB model for swiglu_group_quant.

    The compiled block follows the vendor tiling (``_vendor_block``): the
    column block is the widest power of two inside ``dFactor`` and the row
    block the largest power of two inside ``rowFactor``, both admitted against
    the vendor's own UB formula (``vendor_ub_bytes``) and budget.  The codegen
    then bakes one ``dFactor``-wide column pass (uniform blocks plus the tail)
    so the kernel runs the vendor's ``dLoop == 1`` schedule.

    ``TILE_ROWS`` stays TD-owned: the vendor's dense form is a single tile
    over all rows (``ProcessRows(0, bs)``) because its parallelism is the
    expert lane, which does not exist here; the megakernel splits the same
    rows across dispatch tiles instead.  An explicit InnerBlock pin still
    wins, and the operator default stays behind the vendor block as the
    fallback for profiles that cannot hold it.
    """

    key = "swiglu_group_quant.rows"
    policy_version = "v4-ascendc-schedule"
    contract = ROW_REDUCE_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 512})
    _row_tiles = (16, 32, 64)
    _include_default_candidate = True

    def _blocks(self, problem):
        """Return the vendor block alone, or the operator defaults.

        Alignment means the compiled geometry IS the vendor geometry, so the
        vendor block is the only candidate; offering the old defaults next to
        it would let the cost model pick one of those for a shape where the
        vendor window has more row padding (M=16/N=256, M=8/N=2048), which is
        exactly the divergence this alignment removes.  The defaults remain
        for the cases alignment cannot cover: no loadable tiling ext, a
        vendor split column pass, or a profile that cannot hold the window.
        """
        rows, n_cols = self._shape(problem)
        vendor = _vendor_block(
            problem, rows, n_cols, 1, self.estimate_resources)
        return (vendor,) if vendor else ()

    def generate_inner_blocks(self, problem, request):
        """Offer the vendor-aligned block, falling back to operator defaults."""
        candidates = _filter_blocks(
            self.estimate_resources, problem, self._blocks(problem))
        if not candidates:
            candidates = _filter_blocks(
                self.estimate_resources, problem,
                (self.fixed_inner_block, _NARROW_INNER_BLOCK))
        return _matching_blocks(request, self.contract, candidates)

    def generate_tile_geometries(self, problem, inner_block, request):
        """Row windows snap up to whole ``BLOCK_M`` blocks.

        The kernel walks a window as ``ceil(span / BLOCK_M)`` masked row
        blocks, so a window narrower than one block computes the same rows
        while only adding dispatch overhead and padding.  Snapping keeps the
        TD row split (the vendor's dense form is a single tile) without
        paying for sub-block windows.
        """
        block_m = int(inner_block["BLOCK_M"])
        return merge_geometry(
            request, self.contract,
            ({"TILE_ROWS": _round_up(int(geometry["TILE_ROWS"]), block_m)}
             for geometry in self._geometry_candidates(problem, inner_block)))

    def baseline(self, problem, request):
        """Take the wide default (or the caller's pin) with default geometry."""
        inner = self.generate_inner_blocks(problem, request)[0]
        geometry = dict(self._default_geometry(problem))
        geometry["TILE_ROWS"] = _round_up(
            int(geometry["TILE_ROWS"]), int(inner["BLOCK_M"]))
        return fixed_selection(request, self.contract, inner, geometry)

    def estimate_resources(self, problem, inner_block):
        """Report the vendor's own UB footprint for this block."""
        quant_mode = int((problem.semantic_attrs or {}).get(
            "quantMode", _DEFAULT_QUANT_MODE))
        # The vendor adds the per-row weight queue when the op has weights;
        # the dense entry carries one as its second input.
        has_weight = len(problem.inputs) > 1
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=vendor_ub_bytes(
                int(inner_block["BLOCK_M"]), int(inner_block["BLOCK_N"]),
                quant_mode=quant_mode, has_weight=has_weight),
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Model the kernel's inner-loop rounding on top of the row window.

        Each dispatched tile iterates ``ceil(TILE_ROWS / BLOCK_M)`` row blocks
        regardless of the final tile's tail (the kernel masks, it does not
        shrink the trip count), and one column pass covers the width with
        ``N_FULL`` uniform blocks plus the rounded-up tail block, so executed
        work follows ``tilecnt * ceil(TILE_ROWS / BLOCK_M) * BLOCK_M *
        (N_FULL + BLOCK_N_TAIL)`` while ``tile_volume`` follows the rows a
        single tile really covers, clamped to the tensor height.
        """
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        full, tail = column_pass(n, block_n)
        tiles = cdiv(m, tile_rows)
        executed_rows = tiles * cdiv(tile_rows, block_m) * block_m
        executed_cols = full + tail
        padding = executed_rows * executed_cols - m * n
        return WorkEstimate(
            logical_work=m * n,
            executed_work=executed_rows * executed_cols,
            # Rows a tile can actually cover: a window taller than the tensor
            # computes the same rows in more masked blocks, so it must not look
            # like more work per dispatch.
            tile_volume=min(tile_rows, m) * n,
            padding=padding,
        )


# Grouped (expert-lane) ABI: no runtime tile geometry -- the dispatched tiles
# stripe the expert lanes, so the tile count is the vendor's expertTileCount.
GROUPED_V1 = TilingContract(
    packed_layout=PackedLayout(
        fields=("M", "N", "GROUPS"),
    ),
    # Same compiled column blocks; they must stay multiples of the
    # 32-element microscaling group.
    inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
    tile_geometry_fields=frozenset(),
)


@dataclass(frozen=True)
class SwigluGroupQuantGroupedSpec:
    """Expert-lane scheduling for the grouped swiglu_group_quant entry.

    The MoE layer gathers routed rows in expert order, hands over the
    int64 cumulative ``group_list`` and the producer's ``expert_depend``
    ready mask, and expects the op to publish ``expert[lane] = 1`` after
    the lane's rows are quantized. Lane ``t`` covers the rows
    ``[group_list[t-1], group_list[t])`` (lane 0 starts at 0).

    Tiles follow the vendor exactly: ``tilecnt`` is ``expertTileCount``
    (``min(32, experts)``) and tile ``t`` stripes lanes ``t, t + tilecnt,
    ...``, which is what the vendor kernel's ``Process`` does and what the
    AscendC tiling function asks for (``repeatedTile`` per tile, one tile per
    expert stripe).  The compiled block comes from the same vendor window as
    the dense entry, narrowed to the rows one lane holds (``ceil(M / lanes)``)
    because a lane is the unit the kernel iterates.
    """

    key = "swiglu_group_quant.grouped"
    policy_version = "v4-ascendc-schedule"
    contract = GROUPED_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 512})

    def _blocks(self, problem):
        """Return the vendor block alone, or the operator defaults.

        Same rule as the dense entry: alignment means the compiled geometry is
        the vendor geometry, so the defaults only appear when no vendor block
        exists (no ext, split column pass) or the profile cannot hold it.
        """
        rows, n_cols, lanes = self._shape(problem)
        vendor = _vendor_block(
            problem, rows, n_cols, lanes, self.estimate_resources,
            lane_rows=cdiv(rows, lanes))
        return (vendor,) if vendor else ()

    def _shape(self, problem):
        """Return (rows, columns, expert lanes) from the op's tensors."""
        y = problem.outputs[0]
        if len(y.shape) < 2:
            raise ValueError(
                f"{self.key} expects a 2-D output, got {tuple(y.shape)}")
        groups = problem.inputs[1]
        lanes = int(groups.numel())
        if lanes <= 0:
            raise ValueError(
                f"{self.key} needs a non-empty group_list, got {lanes} lanes")
        return int(y.shape[0]), int(y.shape[-1]), lanes

    def _tiles(self, lanes):
        """The vendor's dispatch width: ``expertTileCount``."""
        return min(_DEFAULT_EXPERT_TILE_COUNT, int(lanes))

    def generate_inner_blocks(self, problem, request):
        """Offer the vendor-aligned block, falling back to operator defaults."""
        candidates = _filter_blocks(
            self.estimate_resources, problem, self._blocks(problem))
        if not candidates:
            candidates = _filter_blocks(
                self.estimate_resources, problem,
                (self.fixed_inner_block, _NARROW_INNER_BLOCK))
        return _matching_blocks(request, self.contract, candidates)

    def baseline(self, problem, request):
        """Fixed InnerBlock with no geometry pins (lanes come from args)."""
        inner = self.generate_inner_blocks(problem, request)[0]
        return fixed_selection(request, self.contract, inner, {})

    def generate_tile_geometries(self, problem, inner_block, request):
        """No runtime geometry exists: the lane set is the dispatch range."""
        del problem, inner_block
        return merge_geometry(request, self.contract, ({},))

    def resolve(self, problem, selection):
        """Pack M/N/lane count; the dispatch intervals stripe the lanes."""
        m, n, lanes = self._shape(problem)
        if dict(selection.tile_geometry):
            raise ValueError(
                f"{self.key} has no runtime geometry fields, got "
                f"{dict(selection.tile_geometry)}")
        # Validate against the same hardware-filtered candidates the caller
        # selected from, so a profile that cannot hold the wide block rejects it.
        known = [dict(block) for block in
                 self.generate_inner_blocks(problem, TilingRequest())]
        if dict(selection.inner_block) not in known:
            raise ValueError(
                f"{self.key} accepts InnerBlock {known}, got "
                f"{dict(selection.inner_block)}")
        return RuntimeTiling(
            args={"M": m, "N": n, "GROUPS": lanes},
            tilecnt=self._tiles(lanes))

    def estimate_resources(self, problem, inner_block):
        """Same vendor UB footprint as the dense row window."""
        quant_mode = int((problem.semantic_attrs or {}).get(
            "quantMode", _DEFAULT_QUANT_MODE))
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=vendor_ub_bytes(
                int(inner_block["BLOCK_M"]), int(inner_block["BLOCK_N"]),
                quant_mode=quant_mode),
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Round each lane up to BLOCK_M rows and each row to the column pass."""
        del runtime
        m, n, lanes = self._shape(problem)
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        full, tail = column_pass(n, block_n)
        # Every lane masks its tail up to a full BLOCK_M row block.
        span_bound = m + lanes * (block_m - 1)
        executed_rows = cdiv(span_bound, block_m) * block_m
        executed_cols = full + tail
        executed = executed_rows * executed_cols
        return WorkEstimate(
            logical_work=m * n,
            executed_work=executed,
            # Rows covered by one tile times the trailing column width: the
            # active lanes are striped over the dispatch, so a tile holds
            # ceil(active / tilecnt) of them, at most ceil(lanes / tilecnt).
            tile_volume=cdiv(m, self._tiles(lanes)) * n,
            padding=executed - m * n,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input",
                       index=0):
        """Lanes are dynamic expert row ranges: each tile owns everything."""
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


SWIGLU_GROUP_QUANT = SwigluGroupQuantSpec()
SWIGLU_GROUP_QUANT_GROUPED = SwigluGroupQuantGroupedSpec()
TILING_SPECS = (SWIGLU_GROUP_QUANT, SWIGLU_GROUP_QUANT_GROUPED)
