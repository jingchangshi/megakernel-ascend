# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugins for Cube-NZ and contiguous MXFP8 matrix layouts."""
from __future__ import annotations

from dataclasses import dataclass

from ..types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    WorkEstimate,
    cdiv,
    require_pow2,
    TilingSelection,
    TilingRequest,
    normalize_request,
)
from ._contracts import mxfp8_matmul_contract
from ._selection import fixed_selection
from ..hardware import fits_hardware
from .matmul import MatmulMNSpec, _matmul_shapes


def _matching_blocks(request, contract, candidates):
    pins = normalize_request(request, contract).inner_block or {}
    result = []
    for block in candidates:
        if all(block[name] == value for name, value in pins.items()) and block not in result:
            result.append(block)
    if not result:
        raise ValueError(f"Unavailable InnerBlock pins: {dict(pins)}")
    return tuple(result)


MXFP8_GROUP_SIZE = 32
_MXFP8_DATA_DTYPE = "float8_e4m3fn"
_MXFP8_SCALE_DTYPES = frozenset({"int8", "uint8"})
MATMUL_MXFP8_MN_NZ_V1 = mxfp8_matmul_contract()
MATMUL_MXFP8_MN_NK_V1 = mxfp8_matmul_contract()


def _dtype_name(tensor) -> str:
    """Return a stable dtype spelling for real tensors and host test doubles."""
    return str(tensor.dtype).removeprefix("torch.")


def _require_contiguous(spec_key: str, name: str, tensor) -> None:
    """Reject tensors whose row-major addressing would disagree with compute."""
    check = getattr(tensor, "is_contiguous", None)
    if not callable(check) or not check():
        raise ValueError(f"{spec_key} requires contiguous {name}")


def _validate_k_hierarchy(
    spec_key: str, block_k: int, l1_block_k: int, *, native_mx: bool = False
) -> None:
    """Native MX buffers accept non-power-of-two multiples of the inner K."""
    require_pow2("BLOCK_SIZE_K", block_k)
    if not native_mx:
        require_pow2("L1_BLOCK_SIZE_K", l1_block_k)
    if block_k % 64:
        raise ValueError(
            f"{spec_key} requires BLOCK_SIZE_K divisible by 64, "
            f"got {block_k}")
    if l1_block_k < block_k:
        raise ValueError(
            f"{spec_key} requires L1_BLOCK_SIZE_K >= "
            f"BLOCK_SIZE_K={block_k}, got {l1_block_k}")
    if l1_block_k % block_k:
        raise ValueError(
            f"{spec_key} requires L1_BLOCK_SIZE_K divisible by "
            f"BLOCK_SIZE_K={block_k}, got {l1_block_k}")


def _round_up(value: int, alignment: int) -> int:
    return cdiv(value, alignment) * alignment


@dataclass(frozen=True)
class MatmulMxfp8Spec(MatmulMNSpec):
    """MN decomposition for E4M3 matrices with per-32 E8M0 scales."""

    scale_group_size: int = MXFP8_GROUP_SIZE
    output_dtype: str = "bfloat16"

    def _inner_block(self, problem):
        """Reuse A rows within one native-width MX Cube task."""
        m, _, k = self._logical_shapes(problem)
        block_m = max(16, min(128, 1 << (m - 1).bit_length()))
        # Narrow A tiles leave room for a larger double-buffered K window.
        # Reduce DMA/scale setup while preserving the outer MN task split.
        block_k = min(1024 if block_m <= 32 else 512, k & -k)
        # A whole short-K tile needs only one slot. A 1536-wide window
        # uses 495 KiB at M32/N128 with both slots for a longer reduction.
        l1_k = (k if block_m <= 32 and k <= 2048 else
                1536 if block_m <= 32 and k % 1536 == 0 else block_k)
        return {
            "BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 512 if l1_k == 1536 else block_k,
            "L1_BLOCK_SIZE_K": l1_k,
        }

    def baseline(self, problem, request):
        blocks = self.generate_inner_blocks(problem, request)
        pins = request.tile_geometry or {}
        compatible = [block for block in blocks if all(
            int(pins.get(tile, block[size])) % int(block[size]) == 0
            for tile, size in (("TILE_M", "BLOCK_SIZE_M"), ("TILE_N", "BLOCK_SIZE_N")))]
        inner = (compatible or blocks)[0]
        return fixed_selection(
            request, self.contract, inner,
            self._geometry_for_inner(problem, inner))

    def generate_inner_blocks(self, problem, request):
        default = self._inner_block(problem)
        candidates = [default]
        for bm in (16, 32, 64, 128):
            for bk in (64, 128, 256, 512, 1024):
                candidates.append({**default, "BLOCK_SIZE_M": bm,
                                   "BLOCK_SIZE_K": bk, "L1_BLOCK_SIZE_K": bk})
        for bm in (16, 32, 64, 128):
            candidates.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 128,
                               "BLOCK_SIZE_K": 512, "L1_BLOCK_SIZE_K": 1536})
        for bm in (16, 32, 64, 128):
            candidates.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 128,
                               "BLOCK_SIZE_K": 1024, "L1_BLOCK_SIZE_K": 2048})
        # Retain the former fixed two-level configuration for explicit pins.
        candidates.append({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64,
                           "BLOCK_SIZE_K": 512, "L1_BLOCK_SIZE_K": 2048})
        return _matching_blocks(request, self.contract, candidates)

    def generate_tile_geometries(self, problem, inner_block, request):
        # Analytical utilization prefers many 16-row tasks, but that repeats
        # NZ/scale transfers. Keep the row-reuse pair for automatic selection;
        # explicit block/geometry requests can still explore every candidate.
        if self._logical_shapes(problem)[0] <= 128 and not request.inner_block and not request.tile_geometry:
            return ((self._geometry_for_inner(problem, inner_block),)
                    if dict(inner_block) == self._inner_block(problem) else ())
        return super().generate_tile_geometries(problem, inner_block, request)

    def _logical_shapes(self, problem):
        """Return logical M/N/K from the operator's physical weight ABI."""
        if len(problem.inputs) < 2:
            raise ValueError(f"{self.key} expects two input tensors")
        a, weight = problem.inputs[0], problem.inputs[1]
        if a.ndim != 2:
            raise ValueError(
                f"{self.key} expects rank-2 A, got a{tuple(a.shape)}")
        m, k = int(a.shape[0]), int(a.shape[1])
        if self.weight_layout == "nz":
            if weight.ndim != 4:
                raise ValueError(
                    f"{self.key} expects NZ weight [N/32,K/16,16,32], "
                    f"got b{tuple(weight.shape)}")
            n_blocks, k_blocks, k_lane, n_lane = map(int, weight.shape)
            if (k_lane, n_lane) != (16, 32):
                raise ValueError(
                    f"{self.key} expects NZ weight [N/32,K/16,16,32], "
                    f"got b{tuple(weight.shape)}")
            if k_blocks * k_lane != k:
                raise ValueError(
                    f"{self.key} NZ weight K={k_blocks * k_lane} "
                    f"does not match A K={k}")
            # The AscendC MX scale loader consumes two K/32 scale bytes as
            # one BF16 unit.  Its ordinary NZ entry therefore requires a
            # complete pair of scale groups, i.e. K aligned to 64.
            if k % 64:
                raise ValueError(
                    f"{self.key} NZ weight requires K divisible by 64, "
                    f"got K={k}")
            n = n_blocks * n_lane
        elif self.weight_layout == "nk":
            if weight.ndim != 2 or int(weight.shape[1]) != k:
                raise ValueError(
                    f"{self.key} expects weight [N,K] with K={k}, "
                    f"got b{tuple(weight.shape)}")
            n = int(weight.shape[0])
        else:
            raise ValueError(
                f"{self.key}: unknown weight_layout {self.weight_layout!r}")
        return m, n, k

    def _validate_problem(self, problem):
        """Validate data, scale and output shapes and return logical M/N/K."""
        if len(problem.inputs) != 4 or len(problem.outputs) != 1:
            raise ValueError(
                f"{self.key} expects A, B, AScale, BScale and one output")
        m, n, k = self._logical_shapes(problem)
        if k <= 0:
            raise ValueError(
                f"{self.key} requires positive K, got K={k}")
        if m <= 0 or n <= 0:
            raise ValueError(
                f"{self.key} requires positive M and N, got M={m}, N={n}")
        a_scale, b_scale = problem.inputs[2], problem.inputs[3]
        logical_groups = (
            k + self.scale_group_size - 1) // self.scale_group_size
        # The physical scale row is two-group aligned for the Cube dotscale
        # path.  The last extra group is padding and is never paired with a
        # nonzero data lane.
        expected_groups = ((logical_groups + 1) // 2) * 2
        if tuple(int(x) for x in a_scale.shape) != (m, expected_groups):
            raise ValueError(
                f"{self.key} expects AScale [{m}, {expected_groups}], "
                f"got {tuple(a_scale.shape)}")
        if tuple(int(x) for x in b_scale.shape) != (n, expected_groups):
            raise ValueError(
                f"{self.key} expects BScale [{n}, {expected_groups}], "
                f"got {tuple(b_scale.shape)}")
        output = problem.outputs[0]
        if tuple(int(x) for x in output.shape) != (m, n):
            raise ValueError(
                f"{self.key} expects output [{m}, {n}], "
                f"got {tuple(output.shape)}")
        a, weight = problem.inputs[:2]
        if (
            _dtype_name(a) != _MXFP8_DATA_DTYPE
            or _dtype_name(weight) != _MXFP8_DATA_DTYPE
        ):
            raise TypeError(
                f"{self.key} requires E4M3 A and B, got "
                f"{a.dtype} and {weight.dtype}")
        for name, scale in (("AScale", a_scale), ("BScale", b_scale)):
            scale_dtype = _dtype_name(scale)
            if (
                scale_dtype not in _MXFP8_SCALE_DTYPES
                and not scale_dtype.startswith("float8_e8m0")
            ):
                raise TypeError(
                    f"{self.key} requires int8, uint8, or float8_e8m0 "
                    f"{name}, got {scale.dtype}")
        if _dtype_name(output) != self.output_dtype:
            raise TypeError(
                f"{self.key} requires {self.output_dtype} output, got {output.dtype}")
        for name, tensor in (
            ("A", a), ("AScale", a_scale),
            ("BScale", b_scale), ("output", output),
        ):
            _require_contiguous(self.key, name, tensor)
        layout_name = (
            "model weight [N,K]"
            if self.weight_layout == "nk"
            else "Cube-NZ weight [N/32,K/16,16,32]"
        )
        _require_contiguous(self.key, layout_name, weight)
        return m, n, k

    def resolve(self, problem, selection):
        """Validate MXFP8 tensors before deriving the shared matmul ABI."""
        m, n, k = self._validate_problem(problem)
        block_m = int(selection.inner_block["BLOCK_SIZE_M"])
        block_n = int(selection.inner_block["BLOCK_SIZE_N"])
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        l1_block_k = int(selection.inner_block["L1_BLOCK_SIZE_K"])
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        for name, value in (
            ("BLOCK_SIZE_M", block_m),
            ("BLOCK_SIZE_N", block_n),
        ):
            require_pow2(name, value)
        if block_m % 16:
            raise ValueError(
                f"{self.key} requires BLOCK_SIZE_M divisible by 16, "
                f"got {block_m}")
        _validate_k_hierarchy(self.key, block_k, l1_block_k, native_mx=True)
        if self.weight_layout == "nz" and block_n not in (
                2 * MXFP8_GROUP_SIZE, 4 * MXFP8_GROUP_SIZE):
            raise ValueError(
                f"{self.key} AIC NZ path requires BLOCK_SIZE_N=64 or 128")
        if block_n % MXFP8_GROUP_SIZE:
            raise ValueError(
                f"{self.key} requires BLOCK_SIZE_N divisible by "
                f"{MXFP8_GROUP_SIZE}, got {block_n}")
        if tile_m <= 0 or tile_m % block_m:
            raise ValueError(
                f"TILE_M must be a positive multiple of "
                f"BLOCK_SIZE_M={block_m}, got {tile_m}")
        if tile_n <= 0 or tile_n % block_n:
            raise ValueError(
                f"TILE_N must be a positive multiple of "
                f"BLOCK_SIZE_N={block_n}, got {tile_n}")
        num_tiles_n = cdiv(n, tile_n)
        return RuntimeTiling(
            args={
                "M": m,
                "N": n,
                "K": k,
                "TILE_M": tile_m,
                "TILE_N": tile_n,
                "NUM_TILES_N": num_tiles_n,
            },
            tilecnt=cdiv(m, tile_m) * num_tiles_n,
        )

    def _golden_small_m_geometry(self, problem, inner_block):
        """Mirror Golden's 16-worker split for latency-bound NZ prefill."""
        m, n, k = self._logical_shapes(problem)
        if m > 16:
            return None
        block_m = int(inner_block["BLOCK_SIZE_M"])
        block_n = int(inner_block["BLOCK_SIZE_N"])
        tuned_tile_n = {
            (2048, 6144): 256,
        }.get((n, k))
        tile_n = (
            tuned_tile_n
            if tuned_tile_n is not None
            else (128 if n // 128 <= 24 else cdiv(n, 16))
        )
        return {
            "TILE_M": block_m,
            "TILE_N": _round_up(tile_n, block_n),
        }

    def _default_geometry(self, problem):
        return self._geometry_for_inner(problem, self._inner_block(problem))

    def _geometry_for_inner(self, problem, inner):
        geometry = self._golden_small_m_geometry(
            problem, inner)
        return geometry or {
            "TILE_M": inner["BLOCK_SIZE_M"],
            "TILE_N": max(128, inner["BLOCK_SIZE_N"]),
        }

    def _geometry_candidates(self, problem, inner_block):
        """Use Golden's small-M split; retain generic large-M candidates."""
        geometry = self._golden_small_m_geometry(problem, inner_block)
        if geometry is not None:
            yield geometry
            yield {**geometry, "TILE_N": geometry["TILE_N"] * 2}
            return
        yield self._geometry_for_inner(problem, inner_block)
        yield from super()._geometry_candidates(problem, inner_block)

    def estimate_resources(self, problem, inner_block):
        """Model resident FP8 data, E8M0 scales and FP32 accumulation."""
        self._validate_problem(problem)
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        bk = int(inner_block["BLOCK_SIZE_K"])
        l1_bk = int(inner_block["L1_BLOCK_SIZE_K"])
        if bk % self.scale_group_size:
            raise ValueError(
                f"BLOCK_SIZE_K must be divisible by {self.scale_group_size}, "
                f"got {bk}")
        l1_a_bytes = bm * l1_bk
        l1_b_bytes = l1_bk * bn
        l1_scale_bytes = (bm + bn) * (l1_bk // self.scale_group_size)
        # Upstream MMADMX splits an L1 K window into half-L0 ping/pong
        # slices. Wider L1 windows do not allocate wider L0 matrices.
        l0_a_bytes = min(bm * l1_bk, 32 * 1024)
        l0_b_bytes = min(l1_bk * bn, 32 * 1024)
        return ResourceEstimate(
            engine=self.engine,
            # The path stays Cube-only; GM loads are materialized in L1.
            ub_bytes=0,
            l1_bytes=(l1_a_bytes + l1_b_bytes + l1_scale_bytes)
            * (1 if int(problem.inputs[0].shape[1]) <= l1_bk else self.buffer_depths["l1"]),
            l0a_bytes=l0_a_bytes * self.buffer_depths["l0a"],
            l0b_bytes=l0_b_bytes * self.buffer_depths["l0b"],
            l0c_bytes=bm * bn * 4 * self.buffer_depths["l0c"],
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Count the inner blocks that overlap the NZ tile's valid MN window."""
        m, n, k = self._validate_problem(problem)
        del runtime
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_m = int(selection.inner_block["BLOCK_SIZE_M"])
        block_n = int(selection.inner_block["BLOCK_SIZE_N"])
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        # NZ stops its MN loops at the valid extent of each outer tile.
        padded_m = _round_up(m, block_m)
        padded_n = _round_up(n, block_n)
        padded_k = _round_up(k, block_k)
        max_tile_m = _round_up(min(m, tile_m), block_m)
        max_tile_n = _round_up(min(n, tile_n), block_n)
        logical = m * n * k
        executed = padded_m * padded_n * padded_k
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=max_tile_m * max_tile_n * padded_k,
            padding=executed - logical,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Map each tile to A/B, per-row scales, or its output MN window."""
        tile_m = int(resolved.runtime.args["TILE_M"])
        tile_n = int(resolved.runtime.args["TILE_N"])
        num_tiles_n = max(int(resolved.runtime.args["NUM_TILES_N"]), 1)
        m_idx, n_idx = divmod(int(tile_id), num_tiles_n)
        shape = tuple(int(x) for x in tensor.shape)
        if index == 1 and self.weight_layout == "nz" and len(shape) == 4:
            # One logical N window selects whole 32-column blocks from the
            # leading NZ axis and consumes all physical K blocks/lanes.
            return TileFootprint(
                (n_idx * tile_n // MXFP8_GROUP_SIZE, 0, 0, 0),
                (tile_n // MXFP8_GROUP_SIZE, *shape[1:]),
            )
        if len(shape) != 2:
            return TileFootprint.whole(tensor)
        if role == "output":
            return TileFootprint(
                (m_idx * tile_m, n_idx * tile_n), (tile_m, tile_n))
        if index == 0:
            return TileFootprint(
                (m_idx * tile_m, 0), (tile_m, shape[1]))
        if index == 1:
            return TileFootprint(
                (n_idx * tile_n, 0), (tile_n, shape[1]))
        if index == 2:
            return TileFootprint(
                (m_idx * tile_m, 0), (tile_m, shape[1]))
        if index == 3:
            return TileFootprint(
                (n_idx * tile_n, 0), (tile_n, shape[1]))
        return TileFootprint.whole(tensor)


@dataclass(frozen=True)
class _ColmajorMatmulMxfp8Spec(MatmulMNSpec):
    """MN decomposition for E4M3 matrices with per-32 E8M0 scales."""

    scale_group_size: int = MXFP8_GROUP_SIZE
    output_dtype: str = "float32"

    def _recorded_selection(self, problem):
        """Return an operator-owned measured A5 configuration, if applicable."""
        m, n, k = self._validate_problem(problem)
        if m not in (50, 120) or (n, k) not in (
                (4096, 2048), (6144, 2048), (3072, 6144),
                (6144, 1536), (6144, 256), (512, 6144)):
            return None
        bm, bn, bk = 16, 128, min(k, 512)
        tm, tn = 16, 384
        if n == 512:
            # Match the TD AscendC provider's 16x128 spatial windows.
            # Merged 128-row windows kept fewer tasks than that provider.
            tn = 128 if m == 120 else 256
        block = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn,
                 "BLOCK_SIZE_K": bk, "L1_BLOCK_SIZE_K": bk}
        geometry = {"TILE_M": tm, "TILE_N": tn}
        if problem.hardware is None or (problem.hardware.ub_bytes or 0) < 512 * 1024:
            return None
        if not fits_hardware(problem.hardware, self.estimate_resources(problem, block))[0]:
            return None
        return TilingSelection(block, geometry)

    def generate_tile_geometries(self, problem, inner_block, request):
        recorded = self._recorded_selection(problem)
        if recorded is not None and not request.inner_block and not request.tile_geometry:
            # Automatic selection uses the measured pair. Other blocks remain
            # available to explicit requests and config-driven searches.
            return ((recorded.tile_geometry,) if dict(inner_block) == dict(recorded.inner_block)
                    else ())
        return super().generate_tile_geometries(problem, inner_block, request)

    def _validate_problem(self, problem):
        """Validate data, scale and output shapes and return logical M/N/K."""
        if len(problem.inputs) != 4 or len(problem.outputs) != 1:
            raise ValueError(
                f"{self.key} expects A, B, AScale, BScale and one output")
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        if k <= 0:
            raise ValueError(
                f"{self.key} requires positive K, got K={k}")
        if m <= 0 or n <= 0:
            raise ValueError(
                f"{self.key} requires positive M and N, got M={m}, N={n}")
        a_scale, b_scale = problem.inputs[2], problem.inputs[3]
        logical_groups = (
            k + self.scale_group_size - 1) // self.scale_group_size
        # The physical scale row is two-group aligned for the Cube dotscale
        # path.  The last extra group is padding and is never paired with a
        # nonzero data lane.
        expected_groups = ((logical_groups + 1) // 2) * 2
        if tuple(int(x) for x in a_scale.shape) != (m, expected_groups):
            raise ValueError(
                f"{self.key} expects AScale [{m}, {expected_groups}], "
                f"got {tuple(a_scale.shape)}")
        if tuple(int(x) for x in b_scale.shape) != (n, expected_groups):
            raise ValueError(
                f"{self.key} expects BScale [{n}, {expected_groups}], "
                f"got {tuple(b_scale.shape)}")
        output = problem.outputs[0]
        if tuple(int(x) for x in output.shape) != (m, n):
            raise ValueError(
                f"{self.key} expects output [{m}, {n}], "
                f"got {tuple(output.shape)}")
        a, weight = problem.inputs[:2]
        if (
            _dtype_name(a) != _MXFP8_DATA_DTYPE
            or _dtype_name(weight) != _MXFP8_DATA_DTYPE
        ):
            raise TypeError(
                f"{self.key} requires E4M3 A and B, got "
                f"{a.dtype} and {weight.dtype}")
        for name, scale in (("AScale", a_scale), ("BScale", b_scale)):
            scale_dtype = _dtype_name(scale)
            if (
                scale_dtype not in _MXFP8_SCALE_DTYPES
                and not scale_dtype.startswith("float8_e8m0")
            ):
                raise TypeError(
                    f"{self.key} requires int8, uint8, or float8_e8m0 "
                    f"{name}, got {scale.dtype}")
        if _dtype_name(output) != self.output_dtype:
            raise TypeError(
                f"{self.key} requires {self.output_dtype} output, got {output.dtype}")
        for name, tensor in (
            ("A", a), ("AScale", a_scale),
            ("BScale", b_scale), ("output", output),
        ):
            _require_contiguous(self.key, name, tensor)
        layout_name = "model weight [N, K]" if self.weight_layout == "nk" \
            else "weight [K, N]"
        _require_contiguous(self.key, layout_name, weight)
        return m, n, k

    def resolve(self, problem, selection):
        """Validate MXFP8 tensors before deriving the shared matmul ABI."""
        self._validate_problem(problem)
        runtime = super().resolve(problem, selection)
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        l1_block_k = int(selection.inner_block["L1_BLOCK_SIZE_K"])
        _validate_k_hierarchy(self.key, block_k, l1_block_k)
        return runtime

    def _inner_block(self, problem):
        """Keep the verified direct-transB path for contiguous model weights."""
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        del m, n, k
        return {
            "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 256, "L1_BLOCK_SIZE_K": 256,
        }

    def baseline(self, problem, request):
        recorded = self._recorded_selection(problem)
        blocks = self.generate_inner_blocks(problem, request)
        pins = request.tile_geometry or {}
        compatible = [block for block in blocks if all(
            int(pins.get(tile, block[size])) % int(block[size]) == 0
            for tile, size in (("TILE_M", "BLOCK_SIZE_M"), ("TILE_N", "BLOCK_SIZE_N")))]
        if compatible:
            blocks = compatible
        inner = (recorded.inner_block if recorded is not None
                 and recorded.inner_block in blocks else blocks[0])
        geometry = (recorded.tile_geometry if recorded is not None
                    and dict(inner) == dict(recorded.inner_block) else self._small_m_geometry(problem, inner) or {"TILE_M": inner["BLOCK_SIZE_M"], "TILE_N": inner["BLOCK_SIZE_N"]})
        return fixed_selection(request, self.contract, inner, geometry)

    def generate_inner_blocks(self, problem, request):
        _, _, k = self._validate_problem(problem)
        blocks = [self._inner_block(problem)]
        blocks.extend(
            {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": bn,
             "BLOCK_SIZE_K": bk, "L1_BLOCK_SIZE_K": bk}
            for bn, bk in ((64, 256), (32, 512), (64, 512),
                           (128, 128), (32, 1024), (16, 512), (16, 1024),
                           (128, 512), (128, 1024))
            if bk <= k)
        blocks.extend(
            {'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':64,
             'BLOCK_SIZE_K':bk,'L1_BLOCK_SIZE_K':bk}
            for bm in (32,64) for bk in (256,512) if bk <= k)
        blocks.append({'BLOCK_SIZE_M':128,'BLOCK_SIZE_N':16,
                       'BLOCK_SIZE_K':256,'L1_BLOCK_SIZE_K':256})
        if problem.hardware is not None:
            blocks = [block for block in blocks if fits_hardware(
                problem.hardware, self.estimate_resources(problem, block))[0]]
        return _matching_blocks(request, self.contract, blocks)

    def _default_geometry(self, problem):
        inner = self._inner_block(problem)
        return self._small_m_geometry(problem, inner) or {
            "TILE_M": inner["BLOCK_SIZE_M"],
            "TILE_N": inner["BLOCK_SIZE_N"],
        }

    def _small_m_geometry(self, problem, inner_block):
        """Keep one real M block and distribute transB loads over N."""
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        if m > 16:
            return None
        tuned_tile_n = {
            (6144, 16384): 512,
            (24576, 6144): 1024,
        }.get((n, k))
        workers = 24 if (n, k) == (6144, 2048) else 32
        block_m = int(inner_block["BLOCK_SIZE_M"])
        block_n = int(inner_block["BLOCK_SIZE_N"])
        return {
            "TILE_M": block_m,
            "TILE_N": (
                tuned_tile_n
                if tuned_tile_n is not None
                else _round_up(cdiv(n, workers), block_n)
            ),
        }

    def _geometry_candidates(self, problem, inner_block):
        # The native transB helper uses 64/192/256/384-column windows
        # for the model's small-M projections, including prefill.
        m, _, _ = _matmul_shapes(self.key, self.weight_layout, problem)
        bm = int(inner_block['BLOCK_SIZE_M'])
        for tile_m in dict.fromkeys((bm, _round_up(m,bm))):
            yield from ({"TILE_M": tile_m, "TILE_N": n}
                        for n in (192, 384, 16, 48, 64, 96, 128, 256, 512, 1024)
                        if n % int(inner_block["BLOCK_SIZE_N"]) == 0)
        geometry = self._small_m_geometry(problem, inner_block)
        if geometry is not None:
            yield geometry
        yield self._default_geometry(problem)

    def estimate_resources(self, problem, inner_block):
        """Model resident FP8 data, E8M0 scales and FP32 accumulation."""
        self._validate_problem(problem)
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        bk = int(inner_block["BLOCK_SIZE_K"])
        l1_bk = int(inner_block["L1_BLOCK_SIZE_K"])
        if bk % self.scale_group_size:
            raise ValueError(
                f"BLOCK_SIZE_K must be divisible by {self.scale_group_size}, "
                f"got {bk}")
        l1_a_bytes = bm * l1_bk
        l1_b_bytes = l1_bk * bn
        l1_scale_bytes = (bm + bn) * (l1_bk // self.scale_group_size)
        l0_a_bytes = bm * bk
        l0_b_bytes = bk * bn
        if bk >= 512 and bn == 128:
            # L1Mmad subdivides wide K operands into physical L0 tiles.
            l0_a_bytes = min(l0_a_bytes, 32 * 1024)
            l0_b_bytes = min(l0_b_bytes, 32 * 1024)
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=(l1_a_bytes + l1_b_bytes + l1_scale_bytes)
            * self.buffer_depths["l1"],
            l0a_bytes=l0_a_bytes * self.buffer_depths["l0a"],
            l0b_bytes=l0_b_bytes * self.buffer_depths["l0b"],
            # The runtime N window can share A across four independent
            # accumulators; all four C fragments remain live across K.
            l0c_bytes=4 * bm * bn * 4 * self.buffer_depths["l0c"],
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Model full compiled K blocks, including the masked final block."""
        self._validate_problem(problem)
        del runtime
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        padded_m = cdiv(m, tile_m) * tile_m
        padded_n = cdiv(n, tile_n) * tile_n
        padded_k = cdiv(k, block_k) * block_k
        logical = m * n * k
        executed = padded_m * padded_n * padded_k
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=tile_m * tile_n * padded_k,
            padding=executed - logical,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Map each tile to A/B, per-row scales, or its output MN window."""
        tile_m = int(resolved.runtime.args["TILE_M"])
        tile_n = int(resolved.runtime.args["TILE_N"])
        num_tiles_n = max(int(resolved.runtime.args["NUM_TILES_N"]), 1)
        from .ascendc._footprints import swizzle_coord
        m = int(resolved.runtime.args["M"])
        n = int(resolved.runtime.args["N"])
        m_idx, n_idx = swizzle_coord(
            int(tile_id), cdiv(m, tile_m), num_tiles_n, 0 if m > n else 1)
        shape = tuple(int(x) for x in tensor.shape)
        if len(shape) != 2:
            return TileFootprint.whole(tensor)
        if role == "output":
            return TileFootprint(
                (m_idx * tile_m, n_idx * tile_n), (tile_m, tile_n))
        if index == 0:
            return TileFootprint(
                (m_idx * tile_m, 0), (tile_m, shape[1]))
        if index == 1:
            if self.weight_layout == "kn":
                return TileFootprint(
                    (0, n_idx * tile_n), (shape[0], tile_n))
            return TileFootprint(
                (n_idx * tile_n, 0), (tile_n, shape[1]))
        if index == 2:
            return TileFootprint(
                (m_idx * tile_m, 0), (tile_m, shape[1]))
        if index == 3:
            return TileFootprint(
                (n_idx * tile_n, 0), (tile_n, shape[1]))
        return TileFootprint.whole(tensor)


_MXFP8_NZ_INNER_BLOCK = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 512,
    "L1_BLOCK_SIZE_K": 512,
}
_MXFP8_COLMAJOR_INNER_BLOCK = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 256,
    "L1_BLOCK_SIZE_K": 256,
}

MATMUL_MXFP8 = MatmulMxfp8Spec(
    key="matmul_mxfp8.mn.nz",
    contract=MATMUL_MXFP8_MN_NZ_V1,
    weight_layout="nz",
    output_dtype="float32",
    fixed_inner_block=_MXFP8_NZ_INNER_BLOCK,
    buffer_depths={"l1": 2, "l0a": 2, "l0b": 2, "l0c": 1},
    default_configs=(),
    policy_version="mxfp8.nz.v7-resident-short-k",
)

MATMUL_MXFP8_COLMAJOR = _ColmajorMatmulMxfp8Spec(
    key="matmul_mxfp8.mn.nk.colmajor",
    contract=MATMUL_MXFP8_MN_NK_V1,
    weight_layout="nk",
    output_dtype="bfloat16",
    fixed_inner_block=_MXFP8_COLMAJOR_INNER_BLOCK,
    default_configs=(),
    policy_version="mxfp8.colmajor-native-traversal.v9-native-provider-tiles",
)

TILING_SPECS = (MATMUL_MXFP8, MATMUL_MXFP8_COLMAJOR)
