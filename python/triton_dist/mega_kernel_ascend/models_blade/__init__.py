# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade-based megakernel package.
#
# Compute kernels are written as @triton.jit, compiled to .o by Triton,
# then launched via driver.launchMegakernel (C++ extension compiled on first use).

from .compiler import MEGA_BACKEND, MegaKernelBackend, mega_target
from .driver import MegaKernelDriver
from .model_builder import ModelBuilder
from .memory import TensorRef
from .shmem import ShmemHeap
from .graph_cache import GraphCache


def _register_mega_backend():
    """Make MEGA_BACKEND resolvable by triton's make_backend().

    Runtime registration rather than a setuptools entry point: it needs no
    changes to setup.py and copies nothing back into the triton-ascend tree.
    """
    from triton.backends import backends, Backend
    backends.setdefault(MEGA_BACKEND, Backend(MegaKernelBackend, MegaKernelDriver))


_register_mega_backend()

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
    "ModelBuilder", "TensorRef", "ShmemHeap",
    "GraphCache",
    "HardwareProfile", "TilingOptions", "TilingDecision",
    "TilingRequest", "TilingSelection", "RuntimeTiling",
]
