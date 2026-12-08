# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for fused SwiGLU plus microscaling group quant."""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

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

# A megakernel AIV op can rely on this much A5 UB once the runtime's own
# reserves are taken; the HardwareProfile's 512 KiB is the raw device figure
# (see the usable-budget note in quant_lightning_indexer).
_USABLE_UB_BYTES = 216 * 1024

# Every compiled column block must stay a multiple of the 32-element
# microscaling group so group reductions never straddle a column block.
_NARROW_INNER_BLOCK = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 256})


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
    """Drop the candidates the usable hardware budget cannot hold.

    A HardwareProfile reports the raw device UB; a megakernel AIV op only gets
    what is left after the runtime's own reserves, so the budget is capped at
    ``_USABLE_UB_BYTES`` before the fit check.  Profiles that report less than
    that ceiling keep their own (smaller) figure and fall back to the narrow
    block; a profile with no UB figure at all cannot reject anything.
    """
    hardware = problem.hardware
    if hardware is None or hardware.ub_bytes is None:
        return candidates
    hardware = replace(
        hardware, ub_bytes=min(int(hardware.ub_bytes), _USABLE_UB_BYTES))
    return tuple(
        block for block in candidates
        if fits_hardware(hardware, estimate(problem, block))[0])


@dataclass(frozen=True)
class SwigluGroupQuantSpec(RowTilingSpec):
    """Row-window scheduling and resident UB model for swiglu_group_quant.

    The compiled column block must stay a multiple of the 32-element
    microscaling group so group reductions never straddle a column block.

    ``fixed_inner_block`` is the operator-owned A5 prefill default: the
    two-deep resident model below needs ~123 KiB of UB at BLOCK_N=512 and
    ~246 KiB at 1024.  The A5 profile reports 512 KiB, but a megakernel AIV
    op can only rely on ~216 KiB once the runtime's own reserves are taken,
    so 1024 stays out of the candidate list even though it is measurably
    faster per launch in isolation.  BLOCK_N=256 stays reachable as an
    explicit pin and as the fallback for profiles whose usable UB cannot hold
    the wide block.
    """

    key = "swiglu_group_quant.rows"
    policy_version = "v2-operator-defaults"
    contract = ROW_REDUCE_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 512})
    _row_tiles = (16, 32, 64)
    _include_default_candidate = True

    def _blocks(self):
        """Return the ordered compiled column blocks for this contract."""
        return (self.fixed_inner_block, _NARROW_INNER_BLOCK)

    def generate_inner_blocks(self, problem, request):
        """Offer the wide operator default, then the narrow fallback."""
        return _matching_blocks(
            request, self.contract,
            _filter_blocks(self.estimate_resources, problem, self._blocks()))

    def baseline(self, problem, request):
        """Take the wide default (or the caller's pin) with default geometry."""
        inner = self.generate_inner_blocks(problem, request)[0]
        return fixed_selection(
            request, self.contract, inner, self._default_geometry(problem))

    def estimate_resources(self, problem, inner_block):
        """Estimate resident fp32 intermediates, group state, and scale bytes."""
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        depth = int(self.buffer_depths["ub"])
        cells = rows * cols
        groups = (cells + 31) // 32
        converted_inputs = cells * 2 * 4
        fp32_intermediates = cells * (4 + 2)
        cell_metadata = cells * 1
        column_state = groups * (4 + 4 + 4)
        pipelined = (
            converted_inputs + fp32_intermediates
            + cell_metadata + column_state
        )
        reduction_state = rows * 2 * 4
        row_metadata = rows * (8 + 1)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=pipelined * depth + reduction_state + row_metadata,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Model the kernel's inner-loop rounding on top of the row window.

        Each dispatched tile iterates ``ceil(TILE_ROWS / BLOCK_M)`` row blocks
        regardless of the final tile's tail (the kernel masks, it does not
        shrink the trip count), and the column loop runs
        ``ceil(N / BLOCK_N)`` compiled blocks, so executed work follows
        ``tilecnt * ceil(TILE_ROWS / BLOCK_M) * BLOCK_M * ceil(N / BLOCK_N)
        * BLOCK_N`` while ``tile_volume`` follows one full column pass of a
        single tile.
        """
        del runtime
        m, n = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        tiles = cdiv(m, tile_rows)
        executed_rows = tiles * cdiv(tile_rows, block_m) * block_m
        executed_cols = cdiv(n, block_n) * block_n
        padding = executed_rows * executed_cols - m * n
        return WorkEstimate(
            logical_work=m * n,
            executed_work=executed_rows * executed_cols,
            tile_volume=tile_rows * n,
            padding=padding,
        )


# Grouped (expert-lane) ABI: no runtime tile geometry -- one dispatched
# tile is one expert lane, so the tile count is the group_list length.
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
    ``[group_list[t-1], group_list[t])`` (lane 0 starts at 0), so the tile
    count is the number of experts and the row window rides the tensor.
    """

    key = "swiglu_group_quant.grouped"
    policy_version = "v2-operator-defaults"
    contract = GROUPED_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_M": 8, "BLOCK_N": 512})

    def _blocks(self):
        """Return the ordered compiled column blocks for this contract."""
        return (self.fixed_inner_block, _NARROW_INNER_BLOCK)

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

    def generate_inner_blocks(self, problem, request):
        """Offer the wide operator default, then the narrow fallback."""
        return _matching_blocks(
            request, self.contract,
            _filter_blocks(self.estimate_resources, problem, self._blocks()))

    def baseline(self, problem, request):
        """Fixed InnerBlock with no geometry pins (lanes come from args)."""
        inner = self.generate_inner_blocks(problem, request)[0]
        return fixed_selection(request, self.contract, inner, {})

    def generate_tile_geometries(self, problem, inner_block, request):
        """No runtime geometry exists: the lane set is the dispatch range."""
        del problem, inner_block
        return merge_geometry(request, self.contract, ({},))

    def resolve(self, problem, selection):
        """Pack M/N/lane count; one tile per expert lane."""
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
            args={"M": m, "N": n, "GROUPS": lanes}, tilecnt=lanes)

    def estimate_resources(self, problem, inner_block):
        """Same resident UB model as the dense row window."""
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        depth = int(self.buffer_depths["ub"])
        cells = rows * cols
        groups = (cells + 31) // 32
        converted_inputs = cells * 2 * 4
        fp32_intermediates = cells * (4 + 2)
        cell_metadata = cells * 1
        column_state = groups * (4 + 4 + 4)
        pipelined = (
            converted_inputs + fp32_intermediates
            + cell_metadata + column_state
        )
        reduction_state = rows * 2 * 4
        row_metadata = rows * (8 + 1)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=pipelined * depth + reduction_state + row_metadata,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Round each lane up to BLOCK_M rows and each row to BLOCK_N cols."""
        del runtime
        m, n, lanes = self._shape(problem)
        block_m = int(selection.inner_block["BLOCK_M"])
        block_n = int(selection.inner_block["BLOCK_N"])
        # Every lane masks its tail up to a full BLOCK_M row block.
        span_bound = m + lanes * (block_m - 1)
        executed_rows = cdiv(span_bound, block_m) * block_m
        executed_cols = cdiv(n, block_n) * block_n
        executed = executed_rows * executed_cols
        return WorkEstimate(
            logical_work=m * n,
            executed_work=executed,
            # Same semantics as the dense spec: rows covered by one tile
            # times the trailing column width (lanes split M as evenly as
            # the cumulative boundaries allow).
            tile_volume=cdiv(m, lanes) * n,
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
