# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Public data model for declarative Ascend operator benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Optional, Tuple


Shape = Tuple[int, ...]


class ShmemEngine(str, Enum):
    """aclshmem data operation engine."""

    MTE = "mte"
    UDMA = "udma"


@dataclass(frozen=True)
class ShmemConfig:
    """Process-wide aclshmem configuration managed by the runner."""

    engine: ShmemEngine
    local_mem_size: int
    tls_enabled: bool = False
    tls_path: str = ""

    def __post_init__(self) -> None:
        try:
            engine = ShmemEngine(self.engine)
        except (TypeError, ValueError) as error:
            choices = ", ".join(item.value for item in ShmemEngine)
            raise ValueError(f"shmem engine must be one of: {choices}") from error
        if (
            not isinstance(self.local_mem_size, int)
            or isinstance(self.local_mem_size, bool)
            or self.local_mem_size <= 0
        ):
            raise ValueError("shmem local_mem_size must be a positive integer")
        if not isinstance(self.tls_enabled, bool):
            raise TypeError("shmem tls_enabled must be a bool")
        if not isinstance(self.tls_path, str):
            raise TypeError("shmem tls_path must be a string")
        object.__setattr__(self, "engine", engine)


@dataclass(frozen=True)
class OperatorCase:
    """One operator case with positional tensor shapes and report labels."""

    input_shapes: Tuple[Shape, ...]
    labels: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InputBundle:
    """Arguments created for one golden/custom operator invocation."""

    args: Tuple[Any, ...]
    kwargs: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class LaunchPlan:
    """Operator-specific launch prepared outside the measured region."""

    launch: Callable[[], Any]
    outputs: Any
    before_golden: Optional[Callable[[], Any]] = None
    before_custom: Optional[Callable[[], Any]] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    cleanup: Optional[Callable[[], Any]] = None


@dataclass(frozen=True)
class RuntimeContext:
    """Runtime details made available to optional operator hooks."""

    rank: int
    world_size: int
    local_rank: int
    device: Any
    torch: Any
    dist: Any

    def barrier(self) -> None:
        if self.dist is not None and self.dist.is_initialized():
            self.dist.barrier()

    def synchronize(self) -> None:
        self.torch.npu.synchronize()

    def gather_strings(self, value: str) -> Tuple[str, ...]:
        if self.world_size == 1:
            return (value,)
        gathered = [""] * self.world_size
        self.dist.all_gather_object(gathered, value)
        return tuple(str(item) for item in gathered)


@dataclass(frozen=True)
class PrepareContext:
    """Inputs, runtime details, and scoped resources for ``build_plan``."""

    case: OperatorCase
    inputs: InputBundle
    runtime: RuntimeContext
    resources: Any

    def label(self, name: str) -> Any:
        try:
            return self.case.labels[name]
        except KeyError as error:
            raise KeyError(f"case does not define label {name!r}") from error

    @property
    def rank(self) -> int:
        return self.runtime.rank

    @property
    def world_size(self) -> int:
        return self.runtime.world_size

    def empty(self, shape: Shape, *, dtype: Any) -> Any:
        return self.runtime.torch.empty(
            tuple(shape), dtype=dtype, device=self.runtime.device
        )

    def shmem_tensor(
        self,
        shape: Shape,
        *,
        dtype: Any,
        device_id: Optional[int] = None,
    ) -> Any:
        return self.resources.shmem_tensor(
            shape,
            dtype=dtype,
            device_id=device_id,
        )

    def defer(self, callback: Callable[[], Any]) -> None:
        self.resources.defer(callback)
