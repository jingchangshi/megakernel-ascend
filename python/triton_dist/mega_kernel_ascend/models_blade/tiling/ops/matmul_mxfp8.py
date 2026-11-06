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
)
from ._contracts import matmul_contract
from .matmul import MatmulMNSpec, _matmul_shapes


MXFP8_GROUP_SIZE = 32
_MXFP8_DATA_DTYPE = "float8_e4m3fn"
_MXFP8_SCALE_DTYPES = frozenset({"int8", "uint8"})
MATMUL_MXFP8_MN_NZ_V1 = matmul_contract()
MATMUL_MXFP8_MN_NK_V1 = matmul_contract()


def _dtype_name(tensor) -> str:
    """Return a stable dtype spelling for real tensors and host test doubles."""
    return str(tensor.dtype).removeprefix("torch.")


def _require_contiguous(spec_key: str, name: str, tensor) -> None:
    """Reject tensors whose row-major addressing would disagree with compute."""
    check = getattr(tensor, "is_contiguous", None)
    if not callable(check) or not check():
        raise ValueError(f"{spec_key} requires contiguous {name}")


@dataclass(frozen=True)
class MatmulMxfp8Spec(MatmulMNSpec):
    """MN decomposition for E4M3 matrices with per-32 E8M0 scales."""

    scale_group_size: int = MXFP8_GROUP_SIZE
    output_dtype: str = "bfloat16"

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
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        for name, value in (
            ("BLOCK_SIZE_M", block_m),
            ("BLOCK_SIZE_N", block_n),
            ("BLOCK_SIZE_K", block_k),
        ):
            require_pow2(name, value)
        if block_m % 16:
            raise ValueError(
                f"{self.key} requires BLOCK_SIZE_M divisible by 16, "
                f"got {block_m}")
        if block_k % 64:
            raise ValueError(
                f"{self.key} requires BLOCK_SIZE_K divisible by 64, "
                f"got {block_k}")
        if self.weight_layout == "nz" and block_k != 64:
            raise ValueError(f"{self.key} AIC NZ path requires BLOCK_SIZE_K=64")
        if self.weight_layout == "nz" and block_n != MXFP8_GROUP_SIZE:
            raise ValueError(f"{self.key} AIC NZ path requires BLOCK_SIZE_N=32")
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

    def _geometry_candidates(self, problem, inner_block):
        """Include the compiled block, then reuse the common MN geometries."""
        yield self._default_geometry(problem)
        yield from super()._geometry_candidates(problem, inner_block)

    def estimate_resources(self, problem, inner_block):
        """Model resident FP8 data, E8M0 scales and FP32 accumulation."""
        self._validate_problem(problem)
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        if self.weight_layout == "nz":
            # Ordinary NZ processes one contiguous 32-column slab at a time.
            bn = MXFP8_GROUP_SIZE
        bk = int(inner_block["BLOCK_SIZE_K"])
        if bk % self.scale_group_size:
            raise ValueError(
                f"BLOCK_SIZE_K must be divisible by {self.scale_group_size}, "
                f"got {bk}")
        a_bytes = bm * bk
        b_bytes = bk * bn
        scale_bytes = (bm + bn) * (bk // self.scale_group_size)
        return ResourceEstimate(
            engine=self.engine,
            # Account for unpacked and packed Vector operands before L1 copy.
            ub_bytes=0 if self.weight_layout == "nz" else 2 * (b_bytes + scale_bytes),
            l1_bytes=(a_bytes + b_bytes) * self.buffer_depths["l1"]
            + scale_bytes,
            l0a_bytes=a_bytes * self.buffer_depths["l0a"],
            l0b_bytes=b_bytes * self.buffer_depths["l0b"],
            l0c_bytes=bm * bn * 4 * self.buffer_depths["l0c"],
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        """Model full compiled K blocks, including the masked final block."""
        self._validate_problem(problem)
        del runtime
        m, n, k = self._logical_shapes(problem)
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
        if block_k % 64:
            raise ValueError(
                f"{self.key} requires BLOCK_SIZE_K divisible by 64, "
                f"got {block_k}")
        return runtime

    def _geometry_candidates(self, problem, inner_block):
        """Include the compiled block, then reuse the common MN geometries."""
        yield self._default_geometry(problem)
        yield from super()._geometry_candidates(problem, inner_block)

    def estimate_resources(self, problem, inner_block):
        """Model resident FP8 data, E8M0 scales and FP32 accumulation."""
        self._validate_problem(problem)
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        bk = int(inner_block["BLOCK_SIZE_K"])
        if bk % self.scale_group_size:
            raise ValueError(
                f"BLOCK_SIZE_K must be divisible by {self.scale_group_size}, "
                f"got {bk}")
        a_bytes = bm * bk
        b_bytes = bk * bn
        scale_bytes = (bm + bn) * (bk // self.scale_group_size)
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=(a_bytes + b_bytes) * self.buffer_depths["l1"]
            + scale_bytes,
            l0a_bytes=a_bytes * self.buffer_depths["l0a"],
            l0b_bytes=b_bytes * self.buffer_depths["l0b"],
            l0c_bytes=bm * bn * 4 * self.buffer_depths["l0c"],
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
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 32,
    "BLOCK_SIZE_K": 64,
}
_MXFP8_COLMAJOR_INNER_BLOCK = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 64,
}
_MXFP8_DEFAULT_GEOMETRY = ({"TILE_M": 16, "TILE_N": 64},)

MATMUL_MXFP8 = MatmulMxfp8Spec(
    key="matmul_mxfp8.mn.nz",
    contract=MATMUL_MXFP8_MN_NZ_V1,
    weight_layout="nz",
    output_dtype="float32",
    fixed_inner_block=_MXFP8_NZ_INNER_BLOCK,
    default_configs=_MXFP8_DEFAULT_GEOMETRY,
)

MATMUL_MXFP8_COLMAJOR = _ColmajorMatmulMxfp8Spec(
    key="matmul_mxfp8.mn.nk.colmajor",
    contract=MATMUL_MXFP8_MN_NK_V1,
    weight_layout="nk",
    output_dtype="bfloat16",
    fixed_inner_block=_MXFP8_COLMAJOR_INNER_BLOCK,
    default_configs=_MXFP8_DEFAULT_GEOMETRY,
)

TILING_SPECS = (MATMUL_MXFP8, MATMUL_MXFP8_COLMAJOR)
