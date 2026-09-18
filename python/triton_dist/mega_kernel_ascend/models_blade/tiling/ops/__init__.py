# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Deterministic discovery for Blade op tiling plugins."""
from __future__ import annotations

import importlib
import pkgutil


def discover_modules():
    """Import every public plugin module in stable module-name order."""
    names = sorted(
        info.name for info in pkgutil.iter_modules(__path__)
        if not info.name.startswith("_")
    )
    modules = []
    for name in names:
        qualified = f"{__name__}.{name}"
        try:
            modules.append(importlib.import_module(qualified))
        except Exception as exc:
            raise ImportError(
                f"failed to import tiling plugin module {qualified!r}: {exc}"
            ) from exc
    return tuple(modules)


__all__ = ["discover_modules"]
