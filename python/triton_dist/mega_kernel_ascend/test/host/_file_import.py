# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Load sibling test modules by file path.

Host/CPU unit tests must not assume ``triton_dist.mega_kernel_ascend.test`` is
an importable package: ``test/`` is intentionally excluded from
``get_packages()`` in ``python/setup.py``, so an environment that runs against
an installed/packaged ``triton_dist`` (rather than the source checkout) cannot
import ``triton_dist.mega_kernel_ascend.test.*``. Load such modules from
``Path(__file__)`` instead, and register them in ``sys.modules`` so dataclasses
with deferred annotations (e.g. a ``KW_ONLY`` field) can resolve
``cls.__module__`` back to the module object.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def load_module_from_path(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_name!r} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
