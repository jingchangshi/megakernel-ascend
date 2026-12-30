# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Backward-compatible tiling descriptor aliases for GLM5.2."""
from ...tiling.packed_fp4 import (
    GROUPED_W4A8_OPS,
    PackedFp4GroupedMatmulGateupSwigluW4a8Spec,
    PackedFp4GroupedMatmulUbSpec,
    PackedFp4GroupedMatmulW4a8Spec,
    _PackedW4A8Spec,
    grouped_w4a8_logical_shape,
    grouped_w4a8_tiling_inputs,
)

Glm52GroupedMatmulUbSpec = PackedFp4GroupedMatmulUbSpec
Glm52GroupedMatmulW4a8Spec = PackedFp4GroupedMatmulW4a8Spec
Glm52GroupedMatmulGateupSwigluW4a8Spec = PackedFp4GroupedMatmulGateupSwigluW4a8Spec

__all__ = [
    "GROUPED_W4A8_OPS",
    "grouped_w4a8_logical_shape",
    "grouped_w4a8_tiling_inputs",
    "_PackedW4A8Spec",
    "Glm52GroupedMatmulUbSpec",
    "Glm52GroupedMatmulW4a8Spec",
    "Glm52GroupedMatmulGateupSwigluW4a8Spec",
]
