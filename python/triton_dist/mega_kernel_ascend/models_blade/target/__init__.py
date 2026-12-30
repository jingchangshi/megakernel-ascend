# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L0 target package: read-only hardware specs, physical types, ABI, and DSM policy."""
from __future__ import annotations

from .dsm_policy import (
    ALLOWED_EDGES,
    DSM_LAYERS,
    NO_ENV_CORE_PACKAGES,
    RETIRED_LEGACY_MODULES,
    layer_for_module,
)
from .spec import (
    ALIGNMENT,
    KERNEL_ARG_COUNT,
    MAX_BYTES,
    SHMEM_PREFIX_BYTES,
    CoreMode,
    CoreRole,
    DType,
    Layout,
    MemoryPool,
    TargetSpec,
    default_strides,
)

__all__ = [
    "ALIGNMENT",
    "ALLOWED_EDGES",
    "CoreMode",
    "CoreRole",
    "DSM_LAYERS",
    "DType",
    "KERNEL_ARG_COUNT",
    "Layout",
    "MAX_BYTES",
    "MemoryPool",
    "NO_ENV_CORE_PACKAGES",
    "RETIRED_LEGACY_MODULES",
    "SHMEM_PREFIX_BYTES",
    "TargetSpec",
    "default_strides",
    "layer_for_module",
]
