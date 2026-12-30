# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD operator builder mixins."""
from __future__ import annotations

from .elementwise import TDElementwiseBuilderMixin
from .index_gather_scatter import TDIndexGatherScatterBuilderMixin
from .norm_rope import TDNormRopeBuilderMixin
from .quant_act import TDQuantActBuilderMixin
from .matmul import TDMatmulBuilderMixin
from .moe import TDMoEBuilderMixin
from .attention import TDAttentionBuilderMixin
from .collective import TDCollectiveBuilderMixin

TD_LEAF_MIXINS = (
    TDElementwiseBuilderMixin,
    TDIndexGatherScatterBuilderMixin,
    TDNormRopeBuilderMixin,
    TDQuantActBuilderMixin,
    TDMatmulBuilderMixin,
    TDMoEBuilderMixin,
    TDAttentionBuilderMixin,
    TDCollectiveBuilderMixin,
)


class TDBuilderMixin(
    TDElementwiseBuilderMixin,
    TDIndexGatherScatterBuilderMixin,
    TDNormRopeBuilderMixin,
    TDQuantActBuilderMixin,
    TDMatmulBuilderMixin,
    TDMoEBuilderMixin,
    TDAttentionBuilderMixin,
    TDCollectiveBuilderMixin,
):
    """Composite mixin combining all TD domain op builders."""


__all__ = [
    "TDBuilderMixin",
    "TD_LEAF_MIXINS",
    "TDElementwiseBuilderMixin",
    "TDIndexGatherScatterBuilderMixin",
    "TDNormRopeBuilderMixin",
    "TDQuantActBuilderMixin",
    "TDMatmulBuilderMixin",
    "TDMoEBuilderMixin",
    "TDAttentionBuilderMixin",
    "TDCollectiveBuilderMixin",
]
