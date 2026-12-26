# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Modular Blade operator front-end builders grouped by backend and domain."""
from __future__ import annotations

from typing import Iterable

from . import _checks
from .ascendc import ASCENDC_LEAF_MIXINS, AscendCBuilderMixin
from .common import CommonOpBuilderMixin
from .td import TD_LEAF_MIXINS, TDBuilderMixin

ALL_LEAF_MIXINS = (CommonOpBuilderMixin,) + TD_LEAF_MIXINS + ASCENDC_LEAF_MIXINS


def _verify_disjoint_mixins(mixins: Iterable[type]) -> None:
    """Reject duplicate method definitions across domain builder mixins."""
    seen: dict[str, type] = {}
    for mixin in mixins:
        for name, value in mixin.__dict__.items():
            if name.startswith("__") and name.endswith("__"):
                continue
            if not callable(value) and not isinstance(value, (staticmethod, classmethod, property)):
                continue
            previous = seen.get(name)
            if previous is not None:
                raise TypeError(
                    f"duplicate op-builder method {name!r} defined in both "
                    f"{previous.__qualname__} and {mixin.__qualname__}"
                )
            seen[name] = mixin


_verify_disjoint_mixins(ALL_LEAF_MIXINS)


class OperatorBuildersMixin(
    CommonOpBuilderMixin,
    TDBuilderMixin,
    AscendCBuilderMixin,
):
    """Composite mixin providing all ModelBuilder make_* and build_* APIs."""


__all__ = [
    "ALL_LEAF_MIXINS",
    "ASCENDC_LEAF_MIXINS",
    "AscendCBuilderMixin",
    "CommonOpBuilderMixin",
    "OperatorBuildersMixin",
    "TDBuilderMixin",
    "TD_LEAF_MIXINS",
    "_checks",
    "_verify_disjoint_mixins",
]
