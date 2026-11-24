# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the MoE routing sort + token-count metadata op.

Whole-array stable sort + expert histogram, exactly one tile
(tilecnt=1, footprint=whole): no runtime dispatch freedom. Runtime
state rides the packed args, mirroring the AscendC
MoeSortExpertIdxAndTokenCountTilingData + VBSComputeTilingData layout:

  args[0] N            tokens * topK, token-major
  args[1] TOP_K        runtime state: one compiled kernel serves any K
  args[2..3]           expert shard [expertStart, expertEnd)
  args[4..12]          VBS multi-core work split, reserved for v2:
                       v1 pins the Tinlig4VBSOneCoreCompute encoding
                       and the kernel never reads these slots

v1 guards (explicit errors, per the v1-from-narrow rule): BLOCK_SORT
below 64 lanes (N <= 32, degenerate routing -- the floor is retained to
hold the accepted shape envelope, not because of a reduction width) is
rejected, and so is BLOCK_SORT beyond the single-pass UB envelope of
_max_sort_elements
(no profile -> smallest preset UB, conservative) -- deliberately stricter
than AscendC's per-pass sortLoopMaxElement because this kernel sorts
the whole N in ONE tl.sort vector --, within the 65536 fp32 mantissa
cap, and within the 2^24 - 1 CANN element cap. In practice the UB
envelope governs: it admits at most 16352 elements even on the 512 KB
950 preset, so BLOCK_SORT = 8192 is the largest usable power of two.
That envelope is necessary but not sufficient on the 950: tl.sort's
lowering itself overflows UB above 4096 elements (507035, reproduced
with a three-line standalone kernel on the current bishengir), so only
BLOCK_SORT <= 4096 runs correctly there today.
The v1 build pins
expertStart=0 / expertEnd=256, keeping the v2 shard / multi-core
contract ready without changing behavior.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingProblem,
    TilingRequest,
    TilingSelection,
    WorkEstimate,
)

MOE_SORT_V1 = TilingContract(
    packed_layout=PackedLayout(
        # args[4..12] reserve the AscendC VBSComputeTilingData split for
        # the v2 multi-core path; the v1 kernel ignores them.
        fields=(
            "N", "TOP_K", "EXPERT_START", "EXPERT_END",
            "VBS_NEED_CORE_NUM",
            "VBS_PER_CORE_ELEMENTS",
            "VBS_PER_CORE_LOOPS",
            "VBS_PER_CORE_PER_LOOP_ELEMENTS",
            "VBS_PER_CORE_LAST_LOOP_ELEMENTS",
            "VBS_LAST_CORE_ELEMENTS",
            "VBS_LAST_CORE_LOOPS",
            "VBS_LAST_CORE_PER_LOOP_ELEMENTS",
            "VBS_LAST_CORE_LAST_LOOP_ELEMENTS",
        ),
    ),
    # Compile-time widths (codegen inlines them); the shard width
    # expertEnd - expertStart is runtime state, never compile-time.
    inner_block_fields=frozenset({"BLOCK_SORT", "BLOCK_E"}),
    # Whole-array op: one tile, no dispatch choice exists.
    tile_geometry_fields=frozenset(),
)

# Expert-space constants (AscendC expertStart / expertEnd / expertNum /
# actualExpertNum): fixed tiling state, never derived from output
# shapes; the shard bounds ride the runtime ABI so a v2 can split
# [expertStart, expertEnd) per core. Local index = id - expertStart
# (== id with expertStart=0).
_EXPERT_START = 0
_EXPERT_END = 256
_EXPERT_NUM = 256
_ACTUAL_EXPERT_NUM = 256
_E_LOCAL = _EXPERT_END - _EXPERT_START

# Single-pass sort ceiling -- the sortLoopMaxElement ROLE, not its
# value: (ub_bytes - aivNum*32) / 32 / 32 * 32, i.e. 32 B per sorted
# element. AscendC's number budgets one pass of its looped sort (~4 B/
# element, ~49k on a 192 KB UB); this kernel sorts the whole N in ONE
# tl.sort vector, so adopting it would overflow UB (16352 on the
# 512 KB 950 preset).
# TODO(v2, on-device): measure tl.sort UB peak; N beyond the ceiling
# needs the v2 chunked counting sort.
_SORT32_ALIGN_ELEMENT = 32
_SORT_AIV_NUM = 1  # AscendC GetPlatformInfo pins aivNum=1
# fp32 precision cap: log2(BLOCK_SORT) row bits + 8 expert bits must
# fit the 24-bit mantissa; stricter of UB/precision governs. This bounds
# the forward sort key (256 * BLOCK_SORT). The inverse map no longer
# sorts -- it scatters -- so no key quadratic in BLOCK_SORT exists.
_MAX_SORT_ELEMENTS = 65536
_ROW_FIELD_ELEMENTS = (1 << 24) - 1  # CANN moe_init_routing_v2 element cap

# Floor retained from v1: N <= 32 is degenerate routing, out of scope.
# The histogram's 2D reduction now spans BLOCK_E (fixed at 256), not
# BLOCK_SORT, so the (0, 64) reshape hazard no longer applies; keep the
# bound so the accepted shape envelope does not silently widen.
_MIN_BLOCK_SORT = 64

# No-profile fallback (default ModelBuilder() builtin path never queries
# the device): assume the smallest supported preset UB (910B) so every
# acceptance is safe on any device; HardwareProfile.pinned lifts the cap.
_FALLBACK_UB_BYTES = 192 * 1024

# Rough UB coefficient (bytes per sorted element) for estimate_resources.
_UB_BYTES_PER_ELEMENT = 20


def _next_pow2(value: int) -> int:
    """Return the next power of two >= value (value >= 1)."""
    return 1 << (int(value) - 1).bit_length()


def _align8(value: int) -> int:
    """Round int32 element counts up to a native 32-byte block."""
    return (int(value) + 7) // 8 * 8


@dataclass(frozen=True)
class MoeSortExpertIdxSpec:
    """Single-tile whole-array sort with fixed count metadata outputs."""

    key = "moe_sort_expertidx.1d"
    policy_version = "v1"
    contract = MOE_SORT_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()

    def _shape(self, problem: TilingProblem) -> int:
        """Return the flattened expert-id element count."""
        ref = problem.inputs[0]
        return int(ref.numel())

    def _max_sort_elements(self, problem: TilingProblem) -> int:
        """Single-pass UB envelope, min'd with the fp32 precision cap.

        Without a hardware profile the smallest supported preset UB is
        assumed (conservative); an explicit profile must carry ub_bytes.
        Note the envelope is necessary but not sufficient: on the 950 the
        tl.sort lowering breaks above 4096 elements regardless of this
        budget (507035, "VEC to access UB is out of bounds"), so 8192
        shapes compile here yet return garbage and are not supported yet.
        """
        hardware = problem.hardware
        if hardware is None:
            ub_bytes = _FALLBACK_UB_BYTES
        elif not hardware.ub_bytes:
            raise ValueError(
                f"{self.key} derives its single-pass sort ceiling from the "
                f"device UB budget; the supplied profile lacks ub_bytes "
                f"(use HardwareProfile.pinned)")
        else:
            ub_bytes = int(hardware.ub_bytes)
        budget = ub_bytes - _SORT_AIV_NUM * _SORT32_ALIGN_ELEMENT
        ub_bound = (budget // _SORT32_ALIGN_ELEMENT
                    // _SORT32_ALIGN_ELEMENT * _SORT32_ALIGN_ELEMENT)
        return min(ub_bound, _MAX_SORT_ELEMENTS)

    def _validate_io(self, problem: TilingProblem) -> int:
        """Check the five-slot ABI shapes and return N.

        ios 0: expert_idx int32[tokens, topK]  ios 3: expert_tokens_count int64[E_LOCAL]
               1: sort_expert_and_token_count         4: active_experts int32[E_LOCAL+1]
                        int32[>= Align8(N)*2 + actualExpertNum + 1]
               2: source_row_to_dst int32[N]
          ios1 doubles as the AscendC workspace: [0, Align8(N)) sorted
          ids, [Align8(N), 2*Align8(N)) token-major dst->src row map,
          expert_total_count = N at element offset Align8(N)*2 + 256,
          mirrored at Align8(N)*2 + Align(activeCount,4).
          Output shapes must match the fixed
        expert space E_LOCAL = expertEnd - expertStart = 256, never
        define it.
        v2: AscendC GetWorkspaceSize reserves 6N + 4N + coreNum*64 +
        16MB (sort/scatter temps, per-core sync, 16 MB multi-core merge
        buffer untouched by v1); activating the merge path raises this
        bound and the ws_min floor together.
        """
        n = self._shape(problem)
        if n <= 0:
            raise ValueError(f"{self.key} requires a non-empty expert_idx, got N={n}")
        if n > _ROW_FIELD_ELEMENTS:
            raise ValueError(
                f"{self.key} supports N <= {_ROW_FIELD_ELEMENTS} (packed-key "
                f"row field capacity), got N={n}")
        max_elements = self._max_sort_elements(problem)
        block_sort = _next_pow2(n)
        if block_sort < _MIN_BLOCK_SORT:
            raise ValueError(
                f"{self.key} requires N >= {_MIN_BLOCK_SORT} (N <= 32 is "
                f"degenerate routing, out of v1 scope), got N={n} -> "
                f"BLOCK_SORT={block_sort}")
        if block_sort > max_elements:
            raise ValueError(
                f"{self.key} v1 sorts at most {max_elements} elements in "
                f"one tile (the single-pass UB envelope, capped by the fp32 "
                f"mantissa limit; BLOCK_SORT pads to the next power of "
                f"two), got N={n} -> BLOCK_SORT={block_sort}; chunked "
                f"counting sort is the v2 path")
        inputs, outputs = problem.inputs, problem.outputs
        if len(inputs) != 1 or len(outputs) != 4:
            raise ValueError(
                f"{self.key} expects 1 input and 4 outputs, got "
                f"{len(inputs)}/{len(outputs)}")
        e_local = _E_LOCAL
        expected = (
            (inputs[0], n), (outputs[1], n),
            (outputs[2], e_local), (outputs[3], e_local + 1),
        )
        for tensor, want in expected:
            if int(tensor.numel()) != want:
                raise ValueError(
                    f"{self.key} ABI mismatch: expected {want} elements, got "
                    f"{tuple(tensor.shape)}")
        ws_min = _align8(n) * 2 + _ACTUAL_EXPERT_NUM + 1
        if int(outputs[0].numel()) < ws_min:
            raise ValueError(
                f"{self.key} sort_expert_and_token_count buffer too small: "
                f"needs >= {ws_min} int32 elements (Align8(N)*2 + "
                f"actualExpertNum + 1), got {int(outputs[0].numel())}"
            )
        return n

    def _top_k(self, problem: TilingProblem) -> int:
        """Return the per-token expert count (args[1], runtime tiling state)."""
        return int(problem.inputs[0].shape[-1])

    def _vbs_single_core_args(self, n: int) -> dict[str, int]:
        """Single-core VBS split (AscendC Tinlig4VBSOneCoreCompute).

        The only core is the last core: last_core_* = per_core_* = N in
        one UB loop. AscendC's multi-core tiler terminates on
        lastCoreLastLoopElements > 0, so zeroing the last core would
        break a v2 reusing Tiling4VBSMultiCoreCompute; the v2 refills
        these with no ABI change.
        """
        return {
            "VBS_NEED_CORE_NUM": 1,
            "VBS_PER_CORE_ELEMENTS": n,
            "VBS_PER_CORE_LOOPS": 1,
            "VBS_PER_CORE_PER_LOOP_ELEMENTS": n,
            "VBS_PER_CORE_LAST_LOOP_ELEMENTS": n,
            "VBS_LAST_CORE_ELEMENTS": n,
            "VBS_LAST_CORE_LOOPS": 1,
            "VBS_LAST_CORE_PER_LOOP_ELEMENTS": n,
            "VBS_LAST_CORE_LAST_LOOP_ELEMENTS": n,
        }

    def _derived_inner(self, problem: TilingProblem) -> tuple[int, dict[str, int]]:
        """Derive the shape-determined InnerBlock and return it with N."""
        n = self._validate_io(problem)
        inner = {
            "BLOCK_SORT": max(_next_pow2(n), _MIN_BLOCK_SORT),
            # The lane pad covers the full 256-wide space; the runtime
            # shard [expertStart, expertEnd) masks the active lanes.
            "BLOCK_E": _next_pow2(_E_LOCAL),
        }
        return n, inner

    def _accept_pins(self, request: TilingRequest, inner: dict[str, int]) -> None:
        """Reject InnerBlock pins contradicting the shape derivation.

        Runtime tiling state (TOP_K, the expert shard) lives in packed
        args; runtime geometry pins never exist here.
        """
        for name, value in request.inner_block.items():
            if name not in inner:
                raise ValueError(
                    f"{self.key} has no InnerBlock field {name!r} (runtime "
                    f"tiling state lives in packed args, not compile-time "
                    f"widths)")
            if inner[name] != value:
                raise ValueError(
                    f"{self.key} pins {name}={value} but shape derivation "
                    f"requires {inner[name]}")
        if request.tile_geometry:
            raise ValueError(
                f"{self.key} has no runtime geometry fields; unexpected pins "
                f"{sorted(request.tile_geometry)}")

    def baseline(
        self, problem: TilingProblem, request: TilingRequest
    ) -> TilingSelection:
        """Return the shape-derived selection (the only legal one)."""
        _, inner = self._derived_inner(problem)
        self._accept_pins(request, inner)
        return TilingSelection(inner, {})

    def generate_inner_blocks(
        self, problem: TilingProblem, request: TilingRequest
    ) -> tuple[MappingProxyType, ...]:
        """The shape-derived InnerBlock is the only candidate."""
        _, inner = self._derived_inner(problem)
        self._accept_pins(request, inner)
        return (MappingProxyType(dict(inner)),)

    def generate_tile_geometries(
        self,
        problem: TilingProblem,
        inner_block: Mapping[str, int],
        request: TilingRequest,
    ) -> tuple[MappingProxyType, ...]:
        """The empty geometry is the only candidate."""
        del inner_block
        if request.tile_geometry:
            raise ValueError(
                f"{self.key} has no runtime geometry fields; unexpected pins "
                f"{sorted(request.tile_geometry)}")
        return (MappingProxyType({}),)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Pack N, TOP_K, the expert shard and the single sort tile."""
        n, inner = self._derived_inner(problem)
        if dict(selection.inner_block) != inner:
            raise ValueError(
                f"{self.key} requires InnerBlock {inner}, got "
                f"{dict(selection.inner_block)}")
        if selection.tile_geometry:
            raise ValueError(
                f"{self.key} has no runtime geometry fields; unexpected "
                f"{dict(selection.tile_geometry)}")
        return RuntimeTiling(
            args={"N": n, "TOP_K": self._top_k(problem),
                  "EXPERT_START": _EXPERT_START, "EXPERT_END": _EXPERT_END,
                  **self._vbs_single_core_args(n)},
            tilecnt=1)

    def estimate_resources(
        self, problem: TilingProblem, inner_block: Mapping[str, int]
    ) -> ResourceEstimate:
        """Estimate sort keys, unpacked fields, masks, and expert lanes."""
        ub_bytes = int(inner_block["BLOCK_SORT"]) * _UB_BYTES_PER_ELEMENT \
            + int(inner_block["BLOCK_E"]) * 17
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=ub_bytes,
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(
        self,
        problem: TilingProblem,
        selection: TilingSelection,
        runtime: RuntimeTiling,
    ) -> WorkEstimate:
        """Model the padded sort width executed for N logical elements."""
        del problem
        n = int(runtime.args["N"])
        block_sort = int(selection.inner_block["BLOCK_SORT"])
        return WorkEstimate(n, block_sort, block_sort, block_sort - n)

    def tile_footprint(
        self, resolved, tile_id: int, tensor, *, role: str, index: int
    ) -> TileFootprint:
        """The sort is a global op: every tile touches whole tensors."""
        del resolved, tile_id, role, index
        return TileFootprint.whole(tensor)


MOE_SORT_EXPERTIDX = MoeSortExpertIdxSpec()
TILING_SPECS = (MOE_SORT_EXPERTIDX,)
