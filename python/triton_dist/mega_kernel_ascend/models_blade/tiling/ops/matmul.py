# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugins for Blade matmul kernel variants."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from ..types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingProblem,
    TilingSelection,
    WorkEstimate,
    cdiv,
    require_pow2,
    TilingRequest,
    normalize_request,
)
from ..hardware import fits_hardware
from ._base import FixedInnerBlockSpec
from ._contracts import matmul_contract
from ._selection import (
    fixed_inner_candidates,
    fixed_selection,
    readonly_int_mapping,
)


def _matching_blocks(request, contract, candidates):
    pins = normalize_request(request, contract).inner_block or {}
    result = []
    for block in candidates:
        if all(block[name] == value for name, value in pins.items()) and block not in result:
            result.append(block)
    if not result:
        raise ValueError(f"Unavailable InnerBlock pins: {dict(pins)}")
    return tuple(result)


MATMUL_MN_KN_V1 = matmul_contract()
MATMUL_MN_NK_V1 = matmul_contract()
MATMUL_N_V1 = matmul_contract()
_MATMUL_GEOMETRIES = (
    (64, 128), (128, 128), (64, 256), (128, 256),
    (256, 256), (64, 64), (128, 64),
)


def _matmul_shapes(
    name: str, weight_layout: str, problem: TilingProblem
) -> tuple[int, int, int]:
    """Validate rank and weight layout, then return logical M, N, and K."""
    if len(problem.inputs) < 2:
        raise ValueError(f"{name} expects two input tensors")
    a, b = problem.inputs[0], problem.inputs[1]
    if a.ndim != 2 or (b.ndim != 2 and not (
            b.ndim == 4 and weight_layout == "kn" and name.startswith("matmul_mxfp8"))):
        raise ValueError(
            f"{name} expects rank-2 inputs, "
            f"got a{tuple(a.shape)} b{tuple(b.shape)}")
    m, k = int(a.shape[0]), int(a.shape[1])
    if weight_layout == "kn" and b.ndim == 4:
        if tuple(int(x) for x in b.shape[-2:]) != (16, 32):
            raise ValueError(f"{name} expects NZ weight tail [16, 32], got {tuple(b.shape)}")
        n, k = int(b.shape[0]) * 32, int(b.shape[1]) * 16
    elif weight_layout == "kn":
        if int(b.shape[0]) != k:
            raise ValueError(
                f"{name} expects weight [K, N] with K={k}, got b{tuple(b.shape)}")
        n = int(b.shape[1])
    elif weight_layout == "nk":
        if int(b.shape[1]) != k:
            raise ValueError(
                f"{name} expects weight [N, K] with K={k}, got b{tuple(b.shape)}")
        n = int(b.shape[0])
    else:
        raise ValueError(f"{name}: unknown weight_layout {weight_layout!r}")
    return m, n, k


@dataclass(frozen=True)
class MatmulMNSpec(FixedInnerBlockSpec):
    """MN tile-id decomposition with one fixed compiled InnerBlock."""

    key: str
    contract: TilingContract
    weight_layout: str
    fixed_inner_block: Mapping[str, int]
    default_configs: Sequence[Mapping[str, int]] = ()
    policy_version: str = "v1"
    engine: str = "aic"
    buffer_depths: Mapping[str, int] = None

    def __post_init__(self):
        """Freeze mutable constructor inputs and supply default buffer depths."""
        object.__setattr__(
            self, "fixed_inner_block",
            readonly_int_mapping(self.fixed_inner_block),
        )
        object.__setattr__(
            self, "default_configs",
            tuple(readonly_int_mapping(item) for item in self.default_configs),
        )
        depths = self.buffer_depths or {
            "l1": 2, "l0a": 2, "l0b": 2, "l0c": 1,
        }
        object.__setattr__(self, "buffer_depths", readonly_int_mapping(depths))

    def _default_geometry(self, problem):
        """Use one compiled M-by-N block as the baseline outer tile."""
        del problem
        return {
            "TILE_M": self.fixed_inner_block["BLOCK_SIZE_M"],
            "TILE_N": self.fixed_inner_block["BLOCK_SIZE_N"],
        }

    def _geometry_candidates(self, problem, inner_block):
        """Return ordered outer M-by-N tile candidates."""
        del problem, inner_block
        return (
            {"TILE_M": tile_m, "TILE_N": tile_n}
            for tile_m, tile_n in _MATMUL_GEOMETRIES
        )

    def _validate_block_size(self, name, value):
        require_pow2(name, value)

    def _valid_tile_extent(self, tile, block):
        return tile > 0 and tile % block == 0

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Validate block divisibility and derive matmul runtime arguments."""
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        bm = int(selection.inner_block["BLOCK_SIZE_M"])
        bn = int(selection.inner_block["BLOCK_SIZE_N"])
        bk = int(selection.inner_block["BLOCK_SIZE_K"])
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        for name, value in (
            ("BLOCK_SIZE_M", bm),
            ("BLOCK_SIZE_N", bn),
            ("BLOCK_SIZE_K", bk),
        ):
            self._validate_block_size(name, value)
        if not self._valid_tile_extent(tile_m, bm):
            raise ValueError(
                f"TILE_M={tile_m} is incompatible with BLOCK_SIZE_M={bm}")
        if not self._valid_tile_extent(tile_n, bn):
            raise ValueError(
                f"TILE_N={tile_n} is incompatible with BLOCK_SIZE_N={bn}")
        num_tiles_n = cdiv(n, tile_n)
        return RuntimeTiling(
            args={
                "M": m, "N": n, "K": k,
                "TILE_M": tile_m, "TILE_N": tile_n,
                "NUM_TILES_N": num_tiles_n,
            },
            tilecnt=cdiv(m, tile_m) * num_tiles_n,
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate L1 and L0 storage for one compiled matmul block."""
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
        """Estimate padded MAC work for the selected outer geometry."""
        del runtime
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        block_m = int(selection.inner_block["BLOCK_SIZE_M"])
        block_n = int(selection.inner_block["BLOCK_SIZE_N"])
        padded_m = cdiv(m, tile_m) * cdiv(tile_m, block_m) * block_m
        padded_n = cdiv(n, tile_n) * cdiv(tile_n, block_n) * block_n
        padded_k = cdiv(k, block_k) * block_k
        logical = m * n * k
        executed = padded_m * padded_n * padded_k
        tile_volume = (
            cdiv(tile_m, block_m) * block_m
            * cdiv(tile_n, block_n) * block_n
            * block_k
        )
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=tile_volume,
            padding=executed - logical,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Map an MN tile id to input, weight, or output matrix windows."""
        tile_m = int(resolved.runtime.args["TILE_M"])
        tile_n = int(resolved.runtime.args["TILE_N"])
        num_tiles_n = max(int(resolved.runtime.args["NUM_TILES_N"]), 1)
        m_idx, n_idx = divmod(int(tile_id), num_tiles_n)
        shape = tuple(int(x) for x in tensor.shape)
        if len(shape) != 2:
            return TileFootprint.whole(tensor)
        if role == "output":
            return TileFootprint(
                (m_idx * tile_m, n_idx * tile_n), (tile_m, tile_n))
        if index == 0:
            return TileFootprint(
                (m_idx * tile_m, 0), (tile_m, shape[1]))
        if self.weight_layout == "kn":
            return TileFootprint(
                (0, n_idx * tile_n), (shape[0], tile_n))
        return TileFootprint(
            (n_idx * tile_n, 0), (tile_n, shape[1]))


@dataclass(frozen=True)
class MatmulColmajorSpec(MatmulMNSpec):
    """Use narrow parallel Cube tiles for small-token indexer projections."""

    def _validate_block_size(self, name, value):
        # TLA uses aligned NZ panels without tl.arange's power-of-two limit.
        if value <= 0 or value % 16:
            raise ValueError(f"{name} must be a positive multiple of 16")

    def _valid_tile_extent(self, tile, block):
        # A vendor window can be smaller than, or end inside, a Cube block.
        return tile > 0

    def _recorded_selection(self, problem):
        """Keep the provider's outer geometry independent of the TLA panels."""
        if problem.semantic_attrs.get("tile_count") is not None:
            from .ascendc.ascendc_matmul_lmheadA5 import ROWS
            args = ROWS.resolve(problem, TilingSelection({}, {})).args
            tn = args["TN"]
            # Fit two BF16 A/B panels in 512 KiB. Cover NextN's 192 and
            # 608-column windows in one and two equal panels respectively.
            if tn == 608:
                bn, bk = 304, 384
            elif tn == 192:
                bn, bk = 192, 512
            elif tn > 64:
                # Two 128-column weight panels at K512 leave room for
                # both activation banks and halve DMA launches for full K.
                bn, bk = 128, 512 if args["K"] % 512 == 0 else 256
            else:
                bn = next(size for size in (16, 32, 64) if tn <= size)
                bk = 32768 // bn
            block = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk}
            return TilingSelection(block, {"TILE_M": args["TM"], "TILE_N": tn})

        # Preserve the standalone unhinted policy and explicit block pins.
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        if m not in (50, 120) or k != 6144 or n not in (32, 128):
            return None
        # The Golden route here is the TD AscendC provider, whose native
        # tiler uses its default 32-worker budget (no blockrt model hints).
        bn = (16 if n == 32 else 32) if m == 120 else (32 if n == 32 else 64)
        block = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": bn,
                 "BLOCK_SIZE_K": 1024 if n == 32 or m == 120 else 512}
        geometry = {"TILE_M": 16, "TILE_N": bn}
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

    def _narrow_projection(self, problem):
        """Match the small-M projections handled by AscendC's narrow tiling."""
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        return 0 < m <= 16 and 0 < n <= 512 and k >= 2048

    def _inner_block(self, problem):
        """Reduce K-loop overhead while distributing narrow N windows."""
        if self._narrow_projection(problem):
            return {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 16, "BLOCK_SIZE_K": 2048}
        return self.fixed_inner_block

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
                    and dict(inner) == dict(recorded.inner_block) else {"TILE_M": inner["BLOCK_SIZE_M"], "TILE_N": inner["BLOCK_SIZE_N"]})
        return fixed_selection(request, self.contract, inner, geometry)

    def generate_inner_blocks(self, problem, request):
        _matmul_shapes(self.key, self.weight_layout, problem)
        candidates = [self._inner_block(problem), self.fixed_inner_block]
        if problem.semantic_attrs.get("tile_count") is not None:
            candidates.insert(0, self._recorded_selection(problem).inner_block)
        candidates.extend(
            {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk}
            for bn, bk in ((16, 2048), (16, 1024), (16, 512),
                           (32, 1024), (64, 512), (128, 256), (128, 512)))
        if problem.hardware is not None:
            candidates = [block for block in candidates if fits_hardware(
                problem.hardware, self.estimate_resources(problem, block))[0]]
        return _matching_blocks(request, self.contract, candidates)

    def _default_geometry(self, problem):
        """Assign one compiled block to each runtime tile."""
        block = self._inner_block(problem)
        return {"TILE_M": block["BLOCK_SIZE_M"], "TILE_N": block["BLOCK_SIZE_N"]}

    def _geometry_candidates(self, problem, inner_block):
        # Narrow indexer outputs also occur in prefill. Keep these windows
        # available independently of the legacy small-M baseline policy.
        for tile_m, tile_n in ((16, 16), (16, 32), (16, 128), (64, 128)):
            if (tile_m % int(inner_block["BLOCK_SIZE_M"]) == 0
                    and tile_n % int(inner_block["BLOCK_SIZE_N"]) == 0):
                yield {"TILE_M": tile_m, "TILE_N": tile_n}
        _, n, _ = _matmul_shapes(self.key, self.weight_layout, problem)
        if n > 512:
            yield from super()._geometry_candidates(problem, inner_block)

    def estimate_resources(self, problem, inner_block):
        """Reserve compiler-managed L0 tiles separately from the L1 K block."""
        estimate = super().estimate_resources(problem, inner_block)
        if int(inner_block["BLOCK_SIZE_K"]) >= 256:
            # L1Mmad subdivides the wider load into physical L0 tiles.
            # Reserve the complete L0A/L0B ping-pong regions.
            return replace(estimate, l0a_bytes=64 * 1024, l0b_bytes=64 * 1024)
        return estimate


def _lmhead_tile_n(m, n):
    """Match the native column-major tiler's physical Cube windows."""
    cores = 32
    align_n = 16 if n <= 64 * cores else 32
    m_tiles = max(cdiv(m, 16), 1)
    n_tiles = max(cores // m_tiles, 1)
    tile_n = cdiv(cdiv(n, n_tiles), align_n) * align_n
    supported = (16, 32, 64, 128, 192, 256, 320, 608)
    tile_n = max(value for value in supported if value <= max(tile_n, 16))
    return min(tile_n, n)


def lmhead_panels(m, n, k, inner_block):
    """Size a panel pair for the native window. Runtime pins clip each pair."""
    bm = inner_block["BLOCK_SIZE_M"]
    bk = inner_block["BLOCK_SIZE_K"]
    pn = max(16, cdiv(_lmhead_tile_n(m, n), 32) * 16)
    # Two activation stages and one BF16 weight buffer per N panel.
    # Prefer a complete reduction. MMAD handles any short final panel.
    limit = min(bk, 512 * 1024 // (4 * (bm + pn)))
    limit = min(max(16, cdiv(k, 16) * 16), limit // 16 * 16)
    for pk in range(limit, 0, -16):
        if k % pk == 0:
            return pn, pk
    return pn, limit


@dataclass(frozen=True)
class MatmulNSpec(MatmulMNSpec):
    """Independent M/N windows for the column-major vocabulary projection."""

    def generate_inner_blocks(self, problem, request):
        candidates = [self.fixed_inner_block]
        if request.inner_block:
            candidates.extend(
                {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk}
                for bn, bk in ((64, 1024), (128, 256), (256, 256)))
        if problem.hardware is not None:
            candidates = [block for block in candidates if fits_hardware(
                problem.hardware, self.estimate_resources(problem, block))[0]]
        return _matching_blocks(request, self.contract, candidates)

    def baseline(self, problem, request):
        inner = self.generate_inner_blocks(problem, request)[0]
        return fixed_selection(request, self.contract, inner, self._default_geometry(problem))

    def _default_geometry(self, problem):
        """Match the native column-major tiler's physical Cube windows."""
        m, n, _ = _matmul_shapes(self.key, self.weight_layout, problem)
        return {"TILE_M": 16, "TILE_N": _lmhead_tile_n(m, n)}

    def generate_tile_geometries(self, problem, inner_block, request):
        _, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        if not request.tile_geometry and n >= 4096 and k >= 2048:
            return (self._default_geometry(problem),)
        return super().generate_tile_geometries(problem, inner_block, request)

    def _geometry_candidates(self, problem, inner_block):
        """Return independent MN windows, including the native N tail."""
        del inner_block
        balanced = self._default_geometry(problem)["TILE_N"]
        return ({"TILE_M": 16, "TILE_N": value}
                for value in dict.fromkeys((128, 256, 512, 1024, balanced)))

    def resolve(self, problem, selection):
        """Validate the MN geometry and derive its runtime arguments."""
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        if tile_m <= 0 or tile_n <= 0:
            raise ValueError("TILE_M and TILE_N must be positive")
        # Native N=608 windows need a masked final inner block. The kernel
        # masks both logical tensor tails and the owning outer tile boundary.
        num_tiles_n = cdiv(n, tile_n)
        return RuntimeTiling(
            args={
                "M": m, "N": n, "K": k, "TILE_M": tile_m,
                "TILE_N": tile_n, "NUM_TILES_N": num_tiles_n,
            },
            tilecnt=cdiv(m, tile_m) * num_tiles_n,
        )

    def estimate_work(self, problem, selection, runtime):
        """Account for padded inner blocks within each outer MN window."""
        del runtime
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        block_m = int(selection.inner_block["BLOCK_SIZE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        tile_m = int(selection.tile_geometry["TILE_M"])
        padded_m = cdiv(m, tile_m) * cdiv(tile_m, block_m) * block_m
        block_n, block_k = lmhead_panels(m, n, k, selection.inner_block)
        padded_n = cdiv(n, tile_n) * cdiv(tile_n, block_n) * block_n
        padded_k = cdiv(k, block_k) * block_k
        logical = m * n * k
        executed = padded_m * padded_n * padded_k
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=tile_m * tile_n * block_k,
            padding=executed - logical,
        )

    def estimate_resources(self, problem, inner_block):
        """Reserve both MMAD operand banks and the two FP32 accumulators."""
        estimate = super().estimate_resources(problem, inner_block)
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        bm = inner_block["BLOCK_SIZE_M"]
        pn, pk = lmhead_panels(m, n, k, inner_block)
        return replace(estimate, l1_bytes=4 * (bm + pn) * pk, l0c_bytes=8 * bm * pn,
                       l0a_bytes=64 * 1024, l0b_bytes=64 * 1024)

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Map an MN tile to matching activation, weight, and output windows."""
        tile_m = int(resolved.runtime.args["TILE_M"])
        tile_n = int(resolved.runtime.args["TILE_N"])
        m_idx, n_idx = divmod(int(tile_id), int(resolved.runtime.args["NUM_TILES_N"]))
        shape = tuple(int(x) for x in tensor.shape)
        if len(shape) != 2:
            return TileFootprint.whole(tensor)
        if role == "output":
            return TileFootprint(
                (m_idx * tile_m, n_idx * tile_n), (tile_m, tile_n))
        if index == 0:
            return TileFootprint((m_idx * tile_m, 0), (tile_m, shape[1]))
        return TileFootprint(
            (n_idx * tile_n, 0), (tile_n, shape[1]))


@dataclass(frozen=True)
class MatmulF32Bf16Spec(MatmulMNSpec):
    """MN matmul with BF16 inputs and FP32 output."""

    def _valid_tile_extent(self, tile, block):
        # The kernel masks a single partial block at a short outer tile.
        return 0 < tile < block or super()._valid_tile_extent(tile, block)

    def _ascendc_geometry(self, problem):
        """Read the vendor geometry used by the matching AscendC entry.

        The TD kernel keeps its own ABI and compiled block, while the outer
        tile windows follow the same host tiling result as AscendC.  A missing
        optional tiling extension leaves the ordinary TD candidate policy in
        place for host-only environments.
        """
        try:
            from .ascendc._ext_loader import load_op_tiling_ext, make_ctx

            ctx = make_ctx("matmulA5_f32_bf16",
                           list(problem.inputs), list(problem.outputs))
            ext = load_op_tiling_ext("matmulA5_f32_bf16")
            td, _ = ext.matmulA5_f32_bf16_tiling(ctx)
            return {"TILE_M": int(td.TM), "TILE_N": int(td.TN)}
        except (OSError, RuntimeError, TypeError, ValueError, AttributeError):
            return None

    def _aligned_inner_blocks(self, problem, geometry, request):
        """Return TD blocks that can execute one AscendC-sized outer tile."""
        _, _, k = _matmul_shapes(self.key, self.weight_layout, problem)
        tile_m, tile_n = int(geometry["TILE_M"]), int(geometry["TILE_N"])
        pins = request.inner_block

        def axis_blocks(tile, name):
            pin = pins.get(name)
            valid = tuple(block for block in (128, 64, 32, 16)
                          if (pin is None or block == pin) and self._valid_tile_extent(tile, block))
            # Prefer blocks that divide the window and use the smallest
            # masked block when the vendor window has no supported divisor.
            return tuple(block for block in valid if block <= tile) or valid[-1:]

        candidates = []
        for block_m in axis_blocks(tile_m, "BLOCK_SIZE_M"):
            for block_n in axis_blocks(tile_n, "BLOCK_SIZE_N"):
                for block_k in (1024, 512, 256, 128, 64, 32):
                    if block_k <= max(k, 32) and block_k == pins.get("BLOCK_SIZE_K", block_k):
                        candidates.append({
                            "BLOCK_SIZE_M": block_m,
                            "BLOCK_SIZE_N": block_n,
                            "BLOCK_SIZE_K": block_k,
                        })
        if problem.hardware is not None:
            candidates = [
                block for block in candidates
                if fits_hardware(problem.hardware,
                                 self.estimate_resources(problem, block))[0]
            ]
        return tuple(candidates)

    def _inner_block(self, problem):
        """Use Golden's router specialization for the small-M large-K path."""
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        if m <= 16 and n <= 512 and k >= 2048:
            return {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 16,
                "BLOCK_SIZE_K": 1024,
            }
        return self.fixed_inner_block

    def baseline(self, problem, request):
        if not request.tile_geometry:
            geometry = self._ascendc_geometry(problem)
            if geometry is not None:
                blocks = self._aligned_inner_blocks(problem, geometry, request)
                if blocks:
                    return fixed_selection(request, self.contract, blocks[0], geometry)
        inner = self._inner_block(problem)
        return fixed_selection(request, self.contract, inner, {
            "TILE_M": inner["BLOCK_SIZE_M"],
            "TILE_N": inner["BLOCK_SIZE_N"],
        })

    def generate_inner_blocks(self, problem, request):
        if not request.tile_geometry:
            geometry = self._ascendc_geometry(problem)
            if geometry is not None:
                blocks = self._aligned_inner_blocks(problem, geometry, request)
                if blocks:
                    return blocks
        return fixed_inner_candidates(request, self.contract,
                                      self._inner_block(problem))

    def generate_tile_geometries(self, problem, inner_block, request):
        if not request.tile_geometry:
            geometry = self._ascendc_geometry(problem)
            if geometry is not None:
                pinned = request.with_inner_block(**inner_block)
                if self._aligned_inner_blocks(problem, geometry, pinned):
                    return (geometry,)
        return super().generate_tile_geometries(problem, inner_block, request)

    def _default_geometry(self, problem):
        inner = self._inner_block(problem)
        return {
            "TILE_M": inner["BLOCK_SIZE_M"],
            "TILE_N": inner["BLOCK_SIZE_N"],
        }

    def _geometry_candidates(self, problem, inner_block):
        if dict(inner_block) != dict(self.fixed_inner_block):
            yield self._default_geometry(problem)
            return
        yield from super()._geometry_candidates(problem, inner_block)

    def _validate_problem(self, problem):
        """Validate the dtype contract before deriving runtime values."""
        if len(problem.inputs) != 2:
            raise ValueError(
                f"{self.key} expects exactly two inputs (A and B), "
                f"got {len(problem.inputs)}")
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        if m <= 0 or n <= 0 or k <= 0:
            raise ValueError(
                f"{self.key} requires positive M, N, and K, "
                f"got M={m}, N={n}, K={k}")
        if len(problem.outputs) != 1:
            raise ValueError(f"{self.key} expects one output tensor")
        output = problem.outputs[0]
        if tuple(int(x) for x in output.shape) != (m, n):
            raise ValueError(
                f"{self.key} expects output {(m, n)}, got {tuple(output.shape)}")
        expected = (("A", problem.inputs[0], "bfloat16"),
                    ("B", problem.inputs[1], "bfloat16"),
                    ("output", output, "float32"))
        for name, tensor, dtype in expected:
            actual = str(getattr(tensor, "dtype", "")).lower()
            if dtype not in actual:
                raise TypeError(
                    f"{self.key} expects {name} dtype {dtype}, got {actual}")
            contiguous = getattr(tensor, "is_contiguous", None)
            if callable(contiguous) and not contiguous():
                raise ValueError(f"{self.key} requires contiguous {name}")

    def resolve(self, problem, selection):
        """Validate dtype/layout semantics, then use the shared MN ABI."""
        self._validate_problem(problem)
        return super().resolve(problem, selection)

    def estimate_resources(self, problem, inner_block):
        """Account for BF16 A/B buffers and FP32 accumulation."""
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        bk = int(inner_block["BLOCK_SIZE_K"])
        a_bytes = bm * bk * 2
        b_bytes = bk * bn * 2
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=(a_bytes + b_bytes) * self.buffer_depths["l1"],
            l0a_bytes=a_bytes * self.buffer_depths["l0a"],
            l0b_bytes=b_bytes * self.buffer_depths["l0b"],
            l0c_bytes=bm * bn * 4 * self.buffer_depths["l0c"],
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )


MATMUL_MN = MatmulMNSpec(
    key="matmul.mn.kn",
    contract=MATMUL_MN_KN_V1,
    weight_layout="kn",
    fixed_inner_block={
        "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
    },
    default_configs=({"TILE_M": 64, "TILE_N": 128},),
)
MATMUL_F32_BF16 = MatmulF32Bf16Spec(
    key="matmul.f32_bf16.kn",
    contract=matmul_contract(),
    weight_layout="nk",
    fixed_inner_block={
        "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
    },
    policy_version="f32_bf16.v4",
)
MATMUL_MN_NK = MatmulColmajorSpec(
    key="matmul.mn.nk",
    contract=MATMUL_MN_NK_V1,
    weight_layout="nk",
    fixed_inner_block={
        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128,
    },
    default_configs=(),
    policy_version="colmajor-candidates.v9-wide-k",
)
MATMUL_MN_NK_FC1 = MatmulMNSpec(
    key="matmul.mn.nk.fc1",
    contract=MATMUL_MN_NK_V1,
    weight_layout="nk",
    fixed_inner_block={
        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
    },
    default_configs=({"TILE_M": 16, "TILE_N": 64},),
)
MATMUL_MN_NK_FC2 = MatmulMNSpec(
    key="matmul.mn.nk.fc2",
    contract=MATMUL_MN_NK_V1,
    weight_layout="nk",
    fixed_inner_block={
        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 256,
    },
    default_configs=({"TILE_M": 16, "TILE_N": 64},),
)
MATMUL_N = MatmulNSpec(
    key="matmul.n.kn",
    contract=MATMUL_N_V1,
    weight_layout="nk",
    fixed_inner_block={
        # Decode LM-heads are usually M=1..8. The 16-row cube block keeps an
        # aligned shape while avoiding masked 128-row accumulation.
        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 512,
    },
    default_configs=(),
    policy_version="lmhead-native-mn.v5",
)

TILING_SPECS = (
    MATMUL_MN,
    MATMUL_F32_BF16,
    MATMUL_MN_NK,
    MATMUL_MN_NK_FC1,
    MATMUL_MN_NK_FC2,
    MATMUL_N,
)
