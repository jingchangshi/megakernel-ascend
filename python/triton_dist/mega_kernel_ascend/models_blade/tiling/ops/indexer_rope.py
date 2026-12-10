# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Token-window contract for fixed 128/64 interleaved indexer RoPE."""
from dataclasses import dataclass
from types import MappingProxyType

from ..types import (PackedLayout, ResourceEstimate, RuntimeTiling, TileFootprint,
                     TilingContract, WorkEstimate, cdiv)
from ._base import RowTilingSpec


INDEXER_ROPE_V1 = TilingContract(
    packed_layout=PackedLayout(fields=(
        "M", "QH", "KH", "QS", "KS", "CS", "QOS", "KOS", "P", "TILE_ROWS")),
    inner_block_fields=frozenset({"BLOCK_N"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


def _strides(tensor):
    """Read real tensor strides; metadata-only catalog probes are contiguous."""
    if callable(getattr(tensor, "stride", None)):
        return tuple(int(x) for x in tensor.stride())
    result, stride = [], 1
    for dim in reversed(tensor.shape):
        result.append(stride)
        stride *= int(dim)
    return tuple(reversed(result))


@dataclass(frozen=True)
class IndexerRopeRowsSpec(RowTilingSpec):
    """Dispatch one token per task and rotate consecutive heads in groups."""

    key = "indexer_rope.rows"
    policy_version = "v1"
    contract = INDEXER_ROPE_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_N": 128})
    _row_tiles = (1,)
    _include_default_candidate = True

    def _default_geometry(self, problem):
        return {"TILE_ROWS": 1}

    def _geometry_candidates(self, problem, inner_block):
        return (self._default_geometry(problem),)

    def _dims(self, problem):
        if len(problem.inputs) != 4 or len(problem.outputs) != 2:
            raise ValueError("indexer_rope expects four inputs and two outputs")
        pos, q, k, cache = problem.inputs
        qo, ko = problem.outputs
        if pos.ndim != 1 or q.ndim != 3 or k.ndim != 3 or cache.ndim != 2:
            raise ValueError("expected position[T], Q/K[T,H,128], cache[P,64]")
        m = int(pos.shape[0])
        qh, kh, p = int(q.shape[1]), int(k.shape[1]), int(cache.shape[0])
        if q.shape != (m, qh, 128) or k.shape != (m, kh, 128):
            raise ValueError("Q/K must have matching tokens and 128-wide heads")
        if cache.shape != (p, 64) or qo.shape != q.shape or ko.shape != k.shape:
            raise ValueError("cache width must be 64 and outputs must match Q/K")
        if str(pos.dtype).split(".")[-1] != "int64" or pos.element_size() != 8:
            raise ValueError("position must be int64")
        if any(str(t.dtype).split(".")[-1] != "bfloat16" or t.element_size() != 2
               for t in (q, k, cache, qo, ko)):
            raise ValueError("Q/K/cache/outputs must be bfloat16")
        if _strides(pos) != (1,):
            raise ValueError("position must be contiguous")
        for t in (q, k, qo, ko):
            strides = _strides(t)
            if strides[1:] != (128, 1) or strides[0] < int(t.shape[1]) * 128:
                raise ValueError("heads must be contiguous and token rows non-overlapping")
        cs = _strides(cache)
        if cs[1] != 1 or cs[0] < 64:
            raise ValueError("cache rows must be contiguous and non-overlapping")
        values = (m, qh, kh, _strides(q)[0], _strides(k)[0], cs[0],
                  _strides(qo)[0], _strides(ko)[0], p)
        if any(v <= 0 or v > 2**31 - 1 for v in values) or qh + kh > 2**31 - 1:
            raise ValueError("dimensions and strides must be positive int32 values")
        return values

    def _shape(self, problem):
        m, qh, kh, *_ = self._dims(problem)
        return m, (qh + kh) * 128

    def resolve(self, problem, selection):
        values = self._dims(problem)
        rows = int(selection.tile_geometry["TILE_ROWS"])
        if not 0 < rows <= 2**31 - 1:
            raise ValueError("TILE_ROWS must be a positive int32 value")
        args = dict(zip(self.contract.packed_layout.fields, (*values, rows)))
        return RuntimeTiling(args=args, tilecnt=cdiv(values[0], rows))

    def estimate_resources(self, problem, inner_block):
        # Conservative live-vector budget: BF16 input/output/cache plus FP32
        # values, partner, trig, products/result; int64 addresses and masks.
        lanes = 8 * int(inner_block["BLOCK_N"])
        return ResourceEstimate(
            engine=self.engine, ub_bytes=lanes * (4 * 2 + 8 * 4 + 4 * 8 + 4) + 64,
            aiv_parallelism_limit=problem.hardware.aiv_count if problem.hardware else None,
        )

    def estimate_work(self, problem, selection, runtime):
        m, n = self._shape(problem)
        # Token/head loops are clamped; BLOCK_N=128 exactly spans each head.
        # No masked token iterations or padded head lanes are executed.
        rows = int(selection.tile_geometry["TILE_ROWS"])
        return WorkEstimate(logical_work=m * n, executed_work=m * n,
                            tile_volume=min(m, rows) * n, padding=0)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        if role == "input" and index == 3:
            return TileFootprint.whole(tensor)
        if (role == "input" and index in (0, 1, 2)) or (role == "output" and index in (0, 1)):
            rows = int(resolved.runtime.args["TILE_ROWS"])
            start = int(tile_id) * rows
            count = max(0, min(rows, int(resolved.runtime.args["M"]) - start))
            return TileFootprint((start,) + (0,) * (tensor.ndim - 1),
                                 (count,) + tuple(tensor.shape[1:]))
        return None


INDEXER_ROPE = IndexerRopeRowsSpec()
TILING_SPECS = (INDEXER_ROPE,)
