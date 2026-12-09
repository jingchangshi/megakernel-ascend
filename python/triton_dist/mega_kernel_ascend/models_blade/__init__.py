# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade-based megakernel package.
#
# Compute kernels are written as @triton.jit, compiled to .o by Triton,
# then launched via driver.launchMegakernel (C++ extension compiled on first use).

from .compiler import MEGA_BACKEND, MegaKernelBackend, ensure_mega_backend_registered, mega_target
from .driver import MegaKernelDriver
from .model_builder import ModelBuilder
from .memory import TensorRef
from .shmem import ShmemHeap
from .graph_cache import GraphCache


ensure_mega_backend_registered()

from . import tasks  # noqa: F401  (registers every op with core.registry)
from .tiling import (
    HardwareProfile,
    RuntimeTiling,
    TilingDecision,
    TilingOptions,
    TilingRequest,
    TilingSelection,
)

__all__ = [
    "MEGA_BACKEND", "MegaKernelBackend", "MegaKernelDriver",
    "ensure_mega_backend_registered",
    "ModelBuilder", "TensorRef", "ShmemHeap",
    "GraphCache",
    "HardwareProfile", "TilingOptions", "TilingDecision",
    "TilingRequest", "TilingSelection", "RuntimeTiling",
]
