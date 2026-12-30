# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC operator builder mixins."""
from __future__ import annotations

from .elementwise import AscendCElementwiseBuilderMixin
from .index_gather_scatter import AscendCIndexGatherScatterBuilderMixin
from .norm_quant_act import AscendCNormQuantActBuilderMixin
from .matmul import AscendCMatmulBuilderMixin
from .attention import AscendCAttentionBuilderMixin
from .moe_collective import AscendCMoECollectiveBuilderMixin

ASCENDC_LEAF_MIXINS = (
    AscendCElementwiseBuilderMixin,
    AscendCIndexGatherScatterBuilderMixin,
    AscendCNormQuantActBuilderMixin,
    AscendCMatmulBuilderMixin,
    AscendCAttentionBuilderMixin,
    AscendCMoECollectiveBuilderMixin,
)


class AscendCBuilderMixin(
    AscendCElementwiseBuilderMixin,
    AscendCIndexGatherScatterBuilderMixin,
    AscendCNormQuantActBuilderMixin,
    AscendCMatmulBuilderMixin,
    AscendCAttentionBuilderMixin,
    AscendCMoECollectiveBuilderMixin,
):
    """Composite mixin combining all AscendC domain op builders."""


__all__ = [
    "AscendCBuilderMixin",
    "ASCENDC_LEAF_MIXINS",
    "AscendCElementwiseBuilderMixin",
    "AscendCIndexGatherScatterBuilderMixin",
    "AscendCNormQuantActBuilderMixin",
    "AscendCMatmulBuilderMixin",
    "AscendCAttentionBuilderMixin",
    "AscendCMoECollectiveBuilderMixin",
]
