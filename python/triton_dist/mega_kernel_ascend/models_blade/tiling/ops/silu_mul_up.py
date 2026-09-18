# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the fused SiLU multiply-up kernel."""
from __future__ import annotations

from dataclasses import dataclass

from .add import ElementwiseRowsSpec


@dataclass(frozen=True)
class SiluMulUpSpec(ElementwiseRowsSpec):
    """The current kernel shares add's row-window scheduling behavior."""

    key = "silu_mul_up.rows"


TILING_SPECS = (SiluMulUpSpec(),)
