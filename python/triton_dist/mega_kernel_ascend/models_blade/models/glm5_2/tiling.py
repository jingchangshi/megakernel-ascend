# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Model-local tiling descriptors for GLM5.2's byte-packed FP4 weights."""
from dataclasses import replace
from types import SimpleNamespace

from ...tiling.ops.grouped_matmul_w4a8 import GroupedMatmulW4A8Spec as TDGroupedMatmulW4A8Spec
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_grouped_matmul_w4a8 import (
    GroupedMatmulW4a8Spec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_grouped_matmul_w4a8_n_tiles import (
    GroupedMatmulW4a8NTilesSpec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_grouped_matmul_gateup_swiglu_w4a8 import (
    GroupedMatmulGateupSwigluW4a8Spec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_grouped_matmul_ub import GroupedMatmulUbSpec
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc.ascendc_grouped_matmul_gateup_swiglu_w4a8_n_tiles import (
    GroupedMatmulGateupSwigluW4a8NTilesSpec,
)


GROUPED_W4A8_OPS = frozenset({
    "tiled_grouped_matmul_down_w4a8",
    "tiled_grouped_matmul_down_w4a8_n_tiles",
    "tiled_grouped_matmul_gateup_swiglu_w4a8",
    "tiled_grouped_matmul_gateup_swiglu_ub_w4a8",
    "tiled_grouped_matmul_finalize_ub_w4a8",
    "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
})


def grouped_w4a8_logical_shape(x, weight):
    """Validate compact FP4 storage and return its vendor logical extents."""
    shape = list(weight.shape)
    if len(shape) != 5 or shape[-2:] != [16, 32]:
        raise ValueError(
            "GLM5.2 grouped W4A8 requires packed [E,K/64,N/16,16,32] weights"
        )
    shape[1] *= 2
    if shape[1] * shape[4] != int(x.shape[1]):
        raise ValueError(
            "GLM5.2 grouped W4A8 logical weight K does not match activation K"
        )
    return tuple(shape)


def grouped_w4a8_tiling_inputs(inputs):
    """Expose logical FP4 extents only to tiling, preserving graph storage.

    GLM5.2 stores two FP4 values per uint8 along K. The vendor descriptor
    therefore needs twice the physical K-block extent. This metadata must
    never replace the actual weight in graph registration or memory planning.
    """
    x, weight = inputs[:2]
    logical = grouped_w4a8_logical_shape(x, weight)
    strides = [1]
    for dim in reversed(logical[1:]):
        strides.insert(0, strides[0] * dim)
    descriptor = SimpleNamespace(
        shape=logical,
        dtype=weight.dtype, device=weight.device,
        _shape_only=getattr(weight, "_shape_only", False),
        stride=lambda: tuple(strides),
    )
    return (x, descriptor, *inputs[2:])


class _PackedW4A8Spec:
    """Reuse vendor resolution with a temporary, model-specific descriptor."""

    @property
    def policy_version(self):
        return super().policy_version + ".glm52-packed-fp4-v1"

    def resolve(self, problem, selection):
        logical_problem = replace(
            problem, inputs=grouped_w4a8_tiling_inputs(problem.inputs),
        )
        return super().resolve(logical_problem, selection)


class Glm52GroupedMatmulUbSpec(_PackedW4A8Spec, GroupedMatmulUbSpec):
    """Use logical FP4 K extents without changing the physical allocation."""


class Glm52GroupedMatmulW4a8Spec(_PackedW4A8Spec, GroupedMatmulW4a8Spec):
    """GLM5.2 packed-weight descriptors with the upstream down-projection ABI."""


class Glm52GroupedMatmulW4a8NTilesSpec(_PackedW4A8Spec, GroupedMatmulW4a8NTilesSpec):
    """GLM5.2 packed-weight descriptors with the N-tile down-projection ABI."""


class Glm52GroupedMatmulGateupSwigluW4a8Spec(
    _PackedW4A8Spec, GroupedMatmulGateupSwigluW4a8Spec,
):
    """GLM5.2 packed-weight descriptors with the upstream fused gate/up ABI."""


class Glm52GroupedMatmulGateupSwigluW4a8NTilesSpec(
    _PackedW4A8Spec, GroupedMatmulGateupSwigluW4a8NTilesSpec,
):
    """GLM5.2 packed-weight descriptors with the paired N-tile fused gate/up ABI."""


class Glm52TDGroupedMatmulW4A8Spec(TDGroupedMatmulW4A8Spec):
    """Match the native producer lanes in GLM5.2's expert chain."""

    policy_version = "v2.glm52-expert-lanes-v1"

    def resolve(self, problem, selection):
        runtime = super().resolve(problem, selection)
        explicit = problem.semantic_attrs.get("expert_tile_count")
        lanes = min(runtime.args["numGroups"], 32) if explicit is None else int(explicit)
        return replace(runtime, args={**runtime.args, "expertTileCount": lanes}, tilecnt=lanes)
