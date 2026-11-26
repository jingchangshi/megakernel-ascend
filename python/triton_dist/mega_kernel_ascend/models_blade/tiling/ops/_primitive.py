# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared resolution for bounded row/worker tiling plugins."""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import torch
from types import MappingProxyType
from ...memory import storage_key, storage_offset, tensors_overlap
from ...input_shapes import physical_tensor
from ..hardware import fits_hardware
from ..types import (
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingSelection,
    WorkEstimate,
    cdiv,
    normalize_request,
)
from ._selection import merge_geometry


FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def integer(value, name, low=1, high=2**31 - 1):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not low <= value <= high
    ):
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    return int(value)


def real(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    value = float(value)
    if (
        not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
        or value > torch.finfo(torch.float32).max
    ):
        raise ValueError(f"{name} must be finite, nonnegative and fit FP32")
    return value


def overlap(a, b):
    a, b = physical_tensor(a), physical_tensor(b)
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        # Metadata pointers identify graph values, not device addresses.
        # Reject direct object reuse here; distinct symbolic-view aliases
        # belong to the model's graph/storage planner.
        return a is b
    return tensors_overlap(a, b)


def tensors(inputs, outputs, *, inplace=None):
    """Validate tensor metadata; check physical overlap only for real tensors."""
    values = (*inputs, *outputs)
    if any(
        not all(hasattr(t, name) for name in ("shape", "dtype", "device"))
        or not all(callable(getattr(t, name, None)) for name in ("numel", "is_contiguous"))
        for t in values
    ):
        raise TypeError("all operator ports must provide tensor metadata")
    if any(not t.is_contiguous() or t.numel() == 0 for t in values):
        raise ValueError("operator tensors must be nonempty and contiguous")
    if len({t.device for t in values}) != 1:
        raise ValueError("operator tensors must share one device")
    for i, output in enumerate(outputs):
        for source in (*inputs, *outputs[:i]):
            if overlap(output, source) and not (
                inplace is not None
                and physical_tensor(output) is physical_tensor(inplace[1])
                and physical_tensor(source) is physical_tensor(inplace[0])
                and (physical_tensor(output) is physical_tensor(source) or (
                    isinstance(physical_tensor(output), torch.Tensor)
                    and isinstance(physical_tensor(source), torch.Tensor)
                    and storage_key(physical_tensor(output)) == storage_key(physical_tensor(source))
                    and storage_offset(physical_tensor(output)) * output.element_size() ==
                        storage_offset(physical_tensor(source)) * source.element_size()))
            ):
                raise ValueError("operator output overlaps another port")


@dataclass(frozen=True)
class BoundedPrimitiveSpec:
    key: str
    kind: str
    contract: TilingContract
    policy_version: str = "moe-primitives-v1"
    engine: str = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = (MappingProxyType({}),)

    def geometry(self, problem, inner, waves=1):
        active = max(
            1,
            min(
                problem.intended_block_dim,
                (problem.hardware.aiv_count if problem.hardware else None)
                or problem.intended_block_dim,
            ),
        )
        units = self.units(problem, inner)
        return (
            {"TILE_ROWS": max(1, cdiv(units, active * waves))}
            if "TILE_ROWS" in self.contract.tile_geometry_fields
            else {"NUM_WORKERS": min(units, active * waves)}
        )

    def generate_inner_blocks(self, problem, request):
        request = normalize_request(request, self.contract)
        return tuple(
            (
                i
                for i in self.blocks(problem)
                if all((i[k] == v for k, v in request.inner_block.items()))
            )
        )

    def generate_tile_geometries(self, problem, inner_block, request):
        return merge_geometry(
            request,
            self.contract,
            (self.geometry(problem, inner_block, w) for w in (1, 2)),
        )

    def baseline(self, problem, request):
        request = normalize_request(request, self.contract)
        choices = self.generate_inner_blocks(problem, request)
        if problem.hardware is not None:
            choices = [
                i
                for i in choices
                if fits_hardware(problem.hardware, self.estimate_resources(problem, i))[
                    0
                ]
            ]
        if not choices:
            raise ValueError("no primitive tile satisfies pins and hardware capacity")
        inner = choices[0]
        return TilingSelection(
            inner, {**self.geometry(problem, inner), **request.tile_geometry}
        )

    def resolve(self, problem, selection):
        d = self.dims(problem)
        if dict(selection.inner_block) not in self.blocks(problem):
            raise ValueError("unsupported primitive inner block")
        if "TILE_ROWS" in self.contract.tile_geometry_fields:
            rows = integer(selection.tile_geometry["TILE_ROWS"], "TILE_ROWS")
            return RuntimeTiling({**d, "TILE_ROWS": rows}, cdiv(d["M"], rows))
        workers = integer(selection.tile_geometry["NUM_WORKERS"], "NUM_WORKERS")
        if workers > self.units(problem, selection.inner_block):
            raise ValueError("workers exceed independent units")
        return RuntimeTiling(d, workers)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        return TileFootprint.whole(tensor)

    def estimate_resources(self, problem, inner):
        return ResourceEstimate(
            engine="aiv",
            ub_bytes=self._ub_bytes(problem, inner),
            aiv_parallelism_limit=problem.hardware.aiv_count
            if problem.hardware
            else None,
        )

    def estimate_work(self, problem, selection, runtime):
        logical, executed = self._work(problem, selection, runtime)
        return WorkEstimate(
            logical, executed, cdiv(logical, runtime.tilecnt), executed - logical
        )
