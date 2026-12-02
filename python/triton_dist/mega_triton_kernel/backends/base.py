# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Backend strategy protocol separating GPU (CUDA) and NPU (Ascend) execution
inside the decentralized ``mega_triton_kernel`` package.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import torch

from ..core.task_base import DeviceProp, TaskBase


class DeviceBackend(ABC):
    """Abstract device backend for ``mega_triton_kernel.models.ModelBuilder``."""

    name: str

    def validate_options(
        self,
        *,
        enable_profiling: bool,
        enable_runtime_scheduler: bool,
        world_size: int,
    ) -> None:
        """Validate backend-supported builder options before initializing state."""

    def register_task_overrides(self) -> None:
        """Register optional backend-scoped task config/codegen overrides."""

    @abstractmethod
    def get_device_prop(self) -> DeviceProp:
        """Return ``DeviceProp`` with worker count and ``backend=self.name``."""

    def init_distributed(self, builder) -> None:
        """Initialize optional multi-rank synchronization buffers."""
        builder.barrier_all_intra_node_buf = None

    @abstractmethod
    def create_symm_tensor(self, builder, shape, dtype) -> torch.Tensor:
        """Allocate a symmetric communication tensor (multi-rank GPU)."""

    def is_multicast_ptr(self, tensor: torch.Tensor) -> bool:
        """Return True if ``tensor`` resides in a multicast-capable symmetric buffer."""
        return False

    @abstractmethod
    def compile(self, builder, megakernel_tasks: List[TaskBase]) -> Optional[str]:
        """Schedule tasks, generate kernel DSL, and compile/prepare for launch."""

    @abstractmethod
    def run(self, builder) -> None:
        """Launch the compiled megakernel and reset the scoreboard."""

    def dump_trace(self, builder, trace_file_prefix: str = "MEGA_KERNEL_TRACE") -> None:
        """Export intra-kernel profiling trace when supported."""

    @abstractmethod
    def finalize(self, builder) -> None:
        """Release backend-owned resources."""


__all__ = ["DeviceBackend"]
