# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Contracts for AscendC extern-op tiling (device-ABI-coupled packing)."""
from __future__ import annotations

from ...types import PackedLayout, TilingContract


def ascendc_add_contract() -> TilingContract:
    """AscendC add_impl runtime ABI: AddOpTilingData, field-exact.

    Field order MUST match the device struct (the real blade
    tiling/ops/add_tiling.h): numRow, numCol, blockRows, x2Broadcast,
    dtypeKey
    """
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M", "N", "TILE_ROWS", "x2Broadcast", "dtypeKey"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )


def ascendc_add_rms_norm_contract() -> TilingContract:
    """AscendC add_rms_norm_impl runtime ABI: AddRmsNormForwardTilingData."""
    return TilingContract(
        packed_layout=PackedLayout(
            fields=("M", "N", "TILE_ROWS", "rowFactor", "ubFactor",
                    "epsilon", "avgFactor", "tilingkey"),
        ),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )
