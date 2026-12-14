# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling policy for the fused per-head matmul and rotary scatter op."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingProblem,
    TilingSelection,
    WorkEstimate,
    TilingContract,
    cdiv,
    require_pow2,
    TilingRequest,
    normalize_request,
)
from ..hardware import fits_hardware
from ._base import FixedInnerBlockSpec
from ._selection import fixed_selection


_MATMUL_ROPE_GEOMETRIES = (
    (16, 1), (32, 1), (64, 1), (128, 1),
    (16, 2), (32, 2), (64, 4), (128, 8),
)

def matmul_rope_contract() -> TilingContract:
    """Contract for the Ascend-C ``X/W + rotary-Q`` fused projection.

    Unlike ordinary matmul, the outer N dimension is a head range rather than
    a column range: one tile owns complete heads so the rotary pairs and the
    three-dimensional output layout remain coherent.
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=(
                "M", "NUM_HEADS", "MATMUL_N", "MATMUL_K", "ROPE_K",
                "TILE_M", "TILE_HEADS", "NUM_TILES_HEADS",
            ),
        ),
        inner_block_fields=frozenset({
            "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "BLOCK_ROPE",
        }),
        tile_geometry_fields=frozenset({"TILE_M", "TILE_HEADS"}),
        config_aliases={
            "BLOCK_M": "BLOCK_SIZE_M",
            "BLOCK_N": "BLOCK_SIZE_N",
            "BLOCK_K": "BLOCK_SIZE_K",
        },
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


MATMUL_ROPE_V1 = matmul_rope_contract()


def _shapes(problem: TilingProblem) -> tuple[int, int, int, int, int]:
    """Validate the Ascend-C ABI and return M, heads, matmul N/K, and rope K."""
    if len(problem.inputs) not in (4, 5) or len(problem.outputs) != 1:
        raise ValueError("matmul_rope expects X, W, Sin, Cos and one output Y")
    x, weight, sin, cos = problem.inputs[:4]
    output = problem.outputs[0]
    if x.ndim != 2 or weight.ndim != 3 or sin.ndim != 2 or cos.ndim != 2:
        raise ValueError(
            "matmul_rope expects FP32 X[M,H*(K+R)], W[H,K,N], "
            "Sin[M,R], and Cos[M,R]")
    tensors = (
        ("X", x), ("weight", weight), ("sin", sin),
        ("cos", cos), ("output", output),
    )
    if len(problem.inputs) == 5:
        tensors = tensors + (("workspace", problem.inputs[4]),)
    for name, tensor in tensors:
        contiguous = getattr(tensor, "is_contiguous", None)
        if callable(contiguous):
            contiguous = contiguous()
        if contiguous is False:
            raise ValueError(
                f"matmul_rope {name} must be contiguous because the kernel "
                "uses linear offsets")

    devices = [getattr(tensor, "device", None) for _, tensor in tensors]
    known_devices = [device for device in devices if device is not None]
    if known_devices:
        if len(known_devices) != len(devices) or any(
            device != known_devices[0] for device in known_devices[1:]
        ):
            details = ", ".join(
                f"{name}={getattr(tensor, 'device', None)}"
                for name, tensor in tensors
            )
            raise ValueError(
                "matmul_rope X, weight, sin, cos, and output must be on the "
                f"same device; got {details}")

    expected_dtypes = (
        ("X", x, "float32"),
        ("weight", weight, "bfloat16"),
        ("sin", sin, "bfloat16"),
        ("cos", cos, "bfloat16"),
        ("output", output, "bfloat16"),
    )
    for name, tensor, expected in expected_dtypes:
        dtype = getattr(tensor, "dtype", None)
        if dtype is None:
            continue
        actual = str(dtype).rsplit(".", 1)[-1]
        if actual != expected:
            raise ValueError(
                f"matmul_rope {name} must have dtype {expected}, got {dtype}")
    if len(problem.inputs) == 5:
        workspace = problem.inputs[4]
        if tuple(int(value) for value in workspace.shape) != (
            int(x.shape[0]), int(weight.shape[0]) * int(weight.shape[1])
        ):
            raise ValueError(
                "matmul_rope workspace must have shape "
                f"({int(x.shape[0])}, {int(weight.shape[0]) * int(weight.shape[1])})"
            )
        workspace_dtype = getattr(workspace, "dtype", None)
        if workspace_dtype is not None and str(workspace_dtype).rsplit(".", 1)[-1] != "bfloat16":
            raise ValueError(
                f"matmul_rope workspace must have dtype bfloat16, got {workspace_dtype}"
            )
    m = int(x.shape[0])
    heads, matmul_k, matmul_n = (int(value) for value in weight.shape)
    rope_k = int(sin.shape[1])
    if tuple(int(value) for value in sin.shape) != (m, rope_k):
        raise ValueError(
            "matmul_rope Sin shape must be [M, R] with M matching X")
    if tuple(int(value) for value in cos.shape) != (m, rope_k):
        raise ValueError("matmul_rope Cos shape must match Sin [M, R]")
    if int(x.shape[1]) != heads * (matmul_k + rope_k):
        raise ValueError(
            "matmul_rope X width must equal H * (matmul K + rope K)")
    if output.ndim != 3 or tuple(int(value) for value in output.shape) != (
        m, heads, matmul_n + rope_k
    ):
        raise ValueError("matmul_rope Y must have shape [M, H, matmul N + rope K]")
    if rope_k < 2 or rope_k % 2:
        raise ValueError(
            f"matmul_rope rope K must be at least 2 and even, got {rope_k}")
    return m, heads, matmul_n, matmul_k, rope_k


@dataclass(frozen=True)
class MatmulRopeSpec(FixedInnerBlockSpec):
    """Tile complete head outputs over token and head windows."""

    key = "matmul_rope.token_heads"
    policy_version = "v12-operator-defaults"
    contract = MATMUL_ROPE_V1
    engine = "aic"
    buffer_depths = MappingProxyType({
        "l1": 2, "l0a": 2, "l0b": 2, "l0c": 1, "ub": 1,
    })
    default_configs = ()
    fixed_inner_block = MappingProxyType({
        "BLOCK_SIZE_M": 16,
        # Use a wider Cube block for the 512-column GLM5.2 projection.
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "BLOCK_ROPE": 64,
    })

    def _recorded_selection(self, problem):
        """Return an operator-owned measured A5 configuration, if applicable."""
        m, heads, n, k, rope = _shapes(problem)
        if problem.hardware is None or (problem.hardware.ub_bytes or 0) < 512 * 1024:
            return None
        if heads == 8 and m in (50, 120) and (n, k, rope) == (512, 192, 64):
            block = {"BLOCK_SIZE_M": 2 if m == 50 else 8,
                     "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "BLOCK_ROPE": 64}
            geometry = ({"TILE_M": 2, "TILE_HEADS": 8} if m == 50
                        else {"TILE_M": 40, "TILE_HEADS": 1})
        elif (n, k, rope) == (512, 192, 64):
            bm = 64 if m >= 48 else (32 if m >= 17 else 16)
            block = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 512,
                     "BLOCK_SIZE_K": 32, "BLOCK_ROPE": 64}
            aic = (problem.hardware.aic_count or 28) if problem.hardware is not None else 28
            if heads == 32 and m == 120:
                geometry = {"TILE_M": 120, "TILE_HEADS": 4}
            elif m <= 256:
                target_tiles = min(heads, 16 if (m > 16 and heads >= 64) else 8)
                geometry = {"TILE_M": m, "TILE_HEADS": max(1, cdiv(heads, target_tiles))}
            else:
                best_cost = None
                best_geom = {"TILE_M": m, "TILE_HEADS": heads}
                max_m_tiles = max(1, m // 256)
                for m_tiles in range(1, min(aic, max_m_tiles) + 1):
                    tile_m = min(m, cdiv(cdiv(m, m_tiles), 64) * 64)
                    real_m_tiles = cdiv(m, tile_m)
                    max_h_tiles = max(1, min(heads, aic // real_m_tiles))
                    for h_tiles in range(1, max_h_tiles + 1):
                        tile_heads = cdiv(heads, h_tiles)
                        real_h_tiles = cdiv(heads, tile_heads)
                        if real_m_tiles * real_h_tiles > aic:
                            continue
                        cost = (
                            cdiv(tile_m, 64)
                            * tile_heads
                            * (1.0 + 0.08 * (real_m_tiles - 1))
                        )
                        key = (cost, real_m_tiles * real_h_tiles)
                        if best_cost is None or key < best_cost:
                            best_cost = key
                            best_geom = {"TILE_M": tile_m, "TILE_HEADS": tile_heads}
                geometry = best_geom
        else:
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

    def generate_inner_blocks(self, problem, request):
        _shapes(problem)
        return _matching_blocks(request, self.contract, (
            self.fixed_inner_block,
            *({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn,
               "BLOCK_SIZE_K": 32 if bn == 512 else 64, "BLOCK_ROPE": 64}
              for bm in (32, 64) for bn in (256, 512)),
            *({"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": bn,
               "BLOCK_SIZE_K": bk, "BLOCK_ROPE": 64}
              for bn, bk in ((128, 64), (128, 128), (256, 32),
                             (512, 32), (64, 256))),
            *({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": 256,
               "BLOCK_SIZE_K": 64, "BLOCK_ROPE": 64}
              for bm in (1, 2, 4, 8)),
        ))

    def baseline(self, problem, request):
        recorded = self._recorded_selection(problem)
        blocks = self.generate_inner_blocks(problem, request)
        inner = (recorded.inner_block if recorded is not None
                 and recorded.inner_block in blocks else blocks[0])
        geometry = (recorded.tile_geometry if recorded is not None
                    and dict(inner) == dict(recorded.inner_block) else self._default_geometry(problem))
        return fixed_selection(request, self.contract, inner, geometry)

    def _default_geometry(self, problem):
        del problem
        return {
            "TILE_M": int(self.fixed_inner_block["BLOCK_SIZE_M"]),
            "TILE_HEADS": 1,
        }

    def _geometry_candidates(self, problem, inner_block):
        """Return ordered outer token/head geometries for analytical search.

        The ordering follows ordinary matmul's geometry search: start with
        progressively larger M windows, then try wider second-dimension
        windows. M candidates are capped at the smallest block-aligned
        range covering M; larger windows add inner-loop iterations without
        reducing the token tile count. Head widths remain independent so the
        selector can trade dispatch count for parallelism. Explicit caller
        pins are overlaid later by ``merge_geometry`` and therefore remain
        fully supported, including the non-block-aligned tail values used by
        the numerical tests.
        """
        block_m = int(inner_block["BLOCK_SIZE_M"])
        m, heads, _, _, _ = _shapes(problem)
        shape_m = max(m, 1)
        shape_heads = max(heads, 1)
        # Include a token window per group of head workers. In TP8 prefill
        # this admits 40 tokens/head with three waves across eight heads.
        head_workers = max(1, 24 // shape_heads)
        balanced_m = cdiv(shape_m, head_workers)
        candidates = [(balanced_m, 1), (1, 1), (2, heads),
                      (1, heads), *_MATMUL_ROPE_GEOMETRIES]
        seen = set(candidates)
        for item in ((shape_m, shape_heads), (shape_m, 1)):
            if item not in seen:
                candidates.append(item)
                seen.add(item)
        max_tile_m = max(block_m, cdiv(shape_m, block_m) * block_m)
        return (
            {"TILE_M": min(tile_m, max_tile_m), "TILE_HEADS": tile_heads}
            for tile_m, tile_heads in candidates
        )

    def resolve(self, problem, selection):
        m, heads, matmul_n, matmul_k, rope_k = _shapes(problem)
        bm = int(selection.inner_block["BLOCK_SIZE_M"])
        bn = int(selection.inner_block["BLOCK_SIZE_N"])
        bk = int(selection.inner_block["BLOCK_SIZE_K"])
        block_rope = int(selection.inner_block["BLOCK_ROPE"])
        for name, value in (
            ("BLOCK_SIZE_M", bm), ("BLOCK_SIZE_N", bn),
            ("BLOCK_SIZE_K", bk), ("BLOCK_ROPE", block_rope),
        ):
            require_pow2(name, value)
        if block_rope < 2:
            raise ValueError("BLOCK_ROPE must be at least 2")
        if block_rope % 2:
            raise ValueError("BLOCK_ROPE must be even")
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_heads = int(selection.tile_geometry["TILE_HEADS"])
        if tile_m <= 0 or tile_heads <= 0:
            raise ValueError("TILE_M and TILE_HEADS must be positive")
        num_tiles_heads = cdiv(heads, tile_heads)
        return RuntimeTiling(
            args={
                "M": m,
                "NUM_HEADS": heads,
                "MATMUL_N": matmul_n,
                "MATMUL_K": matmul_k,
                "ROPE_K": rope_k,
                "TILE_M": tile_m,
                "TILE_HEADS": tile_heads,
                "NUM_TILES_HEADS": num_tiles_heads,
            },
            tilecnt=cdiv(m, tile_m) * num_tiles_heads,
        )

    def estimate_resources(self, problem, inner_block):
        _, _, _, k, _ = _shapes(problem)
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        bk = int(inner_block["BLOCK_SIZE_K"])
        block_rope = int(inner_block["BLOCK_ROPE"])
        cube_bm = max(16, bm)
        half_bm = cube_bm // 2
        # TLA stages X(fp32) + NZ A-panel(bf16) + Sin/Cos/RoPE(bf16) in UB.
        ub = half_bm * (k + block_rope) * 4 + half_bm * k * 2 + half_bm * block_rope * 6
        l1_a = 2 * cube_bm * k * 2
        b_banks = 2 if (2 * k * bn * 2 <= 416 * 1024) else 1
        l1_b = b_banks * k * bn * 2
        l0c_banks = 2 if (2 * cube_bm * bn * 4 <= 256 * 1024) else 1
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=ub,
            l1_bytes=l1_a + l1_b,
            l0a_bytes=cube_bm * bk * 2 * self.buffer_depths["l0a"],
            l0b_bytes=bk * bn * 2 * self.buffer_depths["l0b"],
            l0c_bytes=cube_bm * bn * 4 * l0c_banks,
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        del runtime
        m, heads, matmul_n, matmul_k, rope_k = _shapes(problem)
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_heads = int(selection.tile_geometry["TILE_HEADS"])
        block_m = int(selection.inner_block["BLOCK_SIZE_M"])
        block_n = int(selection.inner_block["BLOCK_SIZE_N"])
        block_k = int(selection.inner_block["BLOCK_SIZE_K"])
        block_rope = int(selection.inner_block["BLOCK_ROPE"])
        rows_per_tile = cdiv(tile_m, block_m) * block_m
        padded_m = cdiv(m, tile_m) * rows_per_tile
        padded_heads = cdiv(heads, tile_heads) * tile_heads
        padded_n = cdiv(matmul_n, block_n) * block_n
        padded_k = cdiv(matmul_k, block_k) * block_k
        padded_rope = cdiv(rope_k, block_rope) * block_rope
        logical = m * heads * (matmul_n * matmul_k + matmul_k + rope_k)
        executed = padded_m * padded_heads * (
            padded_n * padded_k + padded_k + padded_rope)
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=rows_per_tile * tile_heads * (
                padded_n * padded_k + padded_k + padded_rope),
            padding=executed - logical,
        )

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        tile_m = int(resolved.runtime.args["TILE_M"])
        tile_heads = int(resolved.runtime.args["TILE_HEADS"])
        num_tiles_heads = int(resolved.runtime.args["NUM_TILES_HEADS"])
        token_tile, head_tile = divmod(int(tile_id), num_tiles_heads)
        token_start = token_tile * tile_m
        head_start = head_tile * tile_heads
        shape = tuple(int(value) for value in tensor.shape)
        if role == "output" and len(shape) == 3:
            return TileFootprint(
                (token_start, head_start, 0),
                (tile_m, tile_heads, shape[2]),
            )
        if index == 0 and len(shape) == 2:
            per_head = int(resolved.runtime.args["MATMUL_K"]) + int(
                resolved.runtime.args["ROPE_K"])
            return TileFootprint(
                (token_start, head_start * per_head),
                (tile_m, tile_heads * per_head),
            )
        if index == 1 and len(shape) == 3:
            return TileFootprint(
                (head_start, 0, 0),
                (tile_heads, shape[1], shape[2]),
            )
        if index == 4 and len(shape) == 2:
            return TileFootprint(
                (token_start, head_start * int(resolved.runtime.args["MATMUL_K"])),
                (tile_m, tile_heads * int(resolved.runtime.args["MATMUL_K"])),
            )
        if index in (2, 3) and len(shape) == 2:
            return TileFootprint((token_start, 0), (tile_m, shape[1]))
        return None


MATMUL_ROPE = MatmulRopeSpec()
TILING_SPECS = (MATMUL_ROPE,)
