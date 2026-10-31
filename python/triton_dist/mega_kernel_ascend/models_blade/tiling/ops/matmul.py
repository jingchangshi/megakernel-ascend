# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugins for Blade matmul kernel variants."""
from __future__ import annotations

from dataclasses import dataclass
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
)
from ._base import FixedInnerBlockSpec
from ._contracts import matmul_contract
from ._selection import readonly_int_mapping


MATMUL_MN_KN_V1 = matmul_contract()
MATMUL_MN_NK_V1 = matmul_contract()
MATMUL_N_V1 = matmul_contract(n_only=True)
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
            require_pow2(name, value)
        if tile_m <= 0 or tile_m % bm:
            raise ValueError(
                f"TILE_M must be a positive multiple of "
                f"BLOCK_SIZE_M={bm}, got {tile_m}")
        if tile_n <= 0 or tile_n % bn:
            raise ValueError(
                f"TILE_N must be a positive multiple of "
                f"BLOCK_SIZE_N={bn}, got {tile_n}")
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
        padded_m = cdiv(m, tile_m) * tile_m
        padded_n = cdiv(n, tile_n) * tile_n
        padded_k = cdiv(k, block_k) * block_k
        logical = m * n * k
        executed = padded_m * padded_n * padded_k
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=tile_m * tile_n * block_k,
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
class MatmulNSpec(MatmulMNSpec):
    """N-only tile-id decomposition used by the LM-head kernel."""

    def _default_geometry(self, problem):
        """Use one compiled N block as the baseline LM-head tile."""
        del problem
        return {"TILE_N": self.fixed_inner_block["BLOCK_SIZE_N"]}

    def _geometry_candidates(self, problem, inner_block):
        """Return ordered N-only tile candidates for LM-head dispatch."""
        del problem, inner_block
        return ({"TILE_N": value} for value in (128, 256, 512, 1024))

    def resolve(self, problem, selection):
        """Validate the N-only geometry and derive its runtime arguments."""
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        bm = int(selection.inner_block["BLOCK_SIZE_M"])
        bn = int(selection.inner_block["BLOCK_SIZE_N"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        if m > bm:
            raise ValueError(
                f"{self.key} needs M <= BLOCK_SIZE_M={bm}, got M={m}")
        if tile_n <= 0 or tile_n % bn:
            raise ValueError(
                f"TILE_N must be a positive multiple of "
                f"BLOCK_SIZE_N={bn}, got {tile_n}")
        num_tiles_n = cdiv(n, tile_n)
        return RuntimeTiling(
            args={
                "M": m, "N": n, "K": k, "TILE_M": m,
                "TILE_N": tile_n, "NUM_TILES_N": num_tiles_n,
            },
            tilecnt=num_tiles_n,
        )

    def estimate_work(self, problem, selection, runtime):
        """Estimate padded MAC work without padding the single M window."""
        del runtime
        m, n, k = _matmul_shapes(self.key, self.weight_layout, problem)
        tile_n = int(selection.tile_geometry["TILE_N"])
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        padded_n = cdiv(n, tile_n) * tile_n
        padded_k = cdiv(k, block_k) * block_k
        logical = m * n * k
        executed = m * padded_n * padded_k
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=m * tile_n * block_k,
            padding=executed - logical,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Map an N-only tile id to LM-head matrix windows."""
        tile_n = int(resolved.runtime.args["TILE_N"])
        shape = tuple(int(x) for x in tensor.shape)
        if len(shape) != 2:
            return TileFootprint.whole(tensor)
        if role == "output":
            return TileFootprint(
                (0, int(tile_id) * tile_n), (shape[0], tile_n))
        if index == 0:
            return TileFootprint.whole(tensor)
        return TileFootprint(
            (0, int(tile_id) * tile_n), (shape[0], tile_n))


@dataclass(frozen=True)
class MatmulF32Bf16Spec(MatmulMNSpec):
    """MN matmul with BF16 inputs and FP32 output."""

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
    default_configs=({"TILE_M": 64, "TILE_N": 128},),
    policy_version="f32_bf16.v2",
)
MATMUL_MN_NK = MatmulMNSpec(
    key="matmul.mn.nk",
    contract=MATMUL_MN_NK_V1,
    weight_layout="nk",
    fixed_inner_block={
        "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128,
    },
    default_configs=({"TILE_M": 16, "TILE_N": 128},),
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
        "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
    },
    default_configs=({"TILE_N": 128},),
)

TILING_SPECS = (
    MATMUL_MN,
    MATMUL_F32_BF16,
    MATMUL_MN_NK,
    MATMUL_MN_NK_FC1,
    MATMUL_MN_NK_FC2,
    MATMUL_N,
)
