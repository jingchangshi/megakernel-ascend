# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Discover Blade task/codegen registrations in deterministic order."""
from __future__ import annotations

import importlib
import pkgutil


def _load_task_modules() -> tuple[str, ...]:
    names = sorted(
        info.name for info in pkgutil.iter_modules(__path__)
        if not info.name.startswith("_")
    )
    for name in names:
        qualified = f"{__name__}.{name}"
        try:
            importlib.import_module(qualified)
        except Exception as exc:
            raise ImportError(
                f"failed to import Blade task module {qualified!r}: {exc}"
            ) from exc
    return tuple(names)


LOADED_TASK_MODULES = _load_task_modules()
__all__ = ["LOADED_TASK_MODULES"]
