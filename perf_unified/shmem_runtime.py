# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Runner-owned aclshmem sessions and per-case resource scopes."""

from __future__ import annotations

import importlib
import os
from typing import Any, Callable, List, Optional, Sequence

try:
    from .operator_api import RuntimeContext, ShmemConfig
except ImportError:
    from operator_api import RuntimeContext, ShmemConfig


class AclShmemSession:
    """Initialize aclshmem once per rank and expose tracked tensor operations."""

    def __init__(
        self,
        runtime: RuntimeContext,
        config: ShmemConfig,
        *,
        shmem_module: Optional[Any] = None,
    ) -> None:
        self.runtime = runtime
        self.config = config
        self._ash = shmem_module
        self._initialized = False

    def _module(self) -> Any:
        if self._ash is None:
            try:
                self._ash = importlib.import_module("shmem")
            except ImportError as error:
                raise RuntimeError(
                    "operator declares SHMEM but the shmem Python module is unavailable"
                ) from error
        return self._ash

    def initialize(self) -> None:
        if self._initialized:
            raise RuntimeError("aclshmem session is already initialized")
        ash = self._module()
        if ash.set_conf_store_tls(self.config.tls_enabled, self.config.tls_path) != 0:
            raise RuntimeError("set_conf_store_tls failed")
        try:
            ip_port = os.environ["G_IP_PORT"]
        except KeyError as error:
            raise RuntimeError("launcher did not provide G_IP_PORT") from error
        attributes = ash.InitAttr()
        attributes.my_rank = self.runtime.rank
        attributes.n_ranks = self.runtime.world_size
        attributes.local_mem_size = self.config.local_mem_size
        attributes.ip_port = ip_port
        engine_name = self.config.engine.value.upper()
        try:
            attributes.option_attr.data_op_engine_type = getattr(
                ash.OpEngineType, engine_name
            )
        except AttributeError as error:
            raise RuntimeError(
                f"shmem module does not provide OpEngineType.{engine_name}"
            ) from error
        if ash.aclshmem_init(attributes) != 0:
            raise RuntimeError("aclshmem_init failed")
        self._initialized = True

    def create_tensor(
        self,
        shape: Sequence[int],
        *,
        dtype: Any,
        device_id: Optional[int] = None,
    ) -> Any:
        if not self._initialized:
            raise RuntimeError("aclshmem session is not initialized")
        target_device = self.runtime.rank if device_id is None else int(device_id)
        return self._module().aclshmem_create_tensor(
            list(shape),
            dtype=dtype,
            device_id=target_device,
        )

    def free_tensor(self, tensor: Any) -> None:
        if not self._initialized:
            raise RuntimeError("aclshmem session is not initialized")
        result = self._module().aclshmem_free_tensor(tensor)
        if result not in (None, 0):
            raise RuntimeError(f"aclshmem_free_tensor failed with code {result}")

    def finalize(self) -> None:
        if not self._initialized:
            return
        try:
            result = self._module().aclshmem_finalize()
            if result not in (None, 0):
                raise RuntimeError(f"aclshmem_finalize failed with code {result}")
        finally:
            self._initialized = False


class CaseResources:
    """LIFO cleanup stack for resources owned by one prepared case."""

    def __init__(self, shmem_session: Optional[AclShmemSession] = None) -> None:
        self._shmem_session = shmem_session
        self._cleanups: List[Callable[[], Any]] = []
        self._closed = False

    def defer(self, callback: Callable[[], Any]) -> None:
        if self._closed:
            raise RuntimeError("case resources are already closed")
        if not callable(callback):
            raise TypeError("cleanup callback must be callable")
        self._cleanups.append(callback)

    def shmem_tensor(
        self,
        shape: Sequence[int],
        *,
        dtype: Any,
        device_id: Optional[int] = None,
    ) -> Any:
        if self._shmem_session is None:
            raise RuntimeError(
                "shmem_tensor requires a module-level SHMEM = ShmemConfig(...)"
            )
        tensor = self._shmem_session.create_tensor(
            shape,
            dtype=dtype,
            device_id=device_id,
        )
        self.defer(lambda tensor=tensor: self._shmem_session.free_tensor(tensor))
        return tensor

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors = []
        for cleanup in reversed(self._cleanups):
            try:
                cleanup()
            except Exception as error:
                errors.append(f"{type(error).__name__}: {error}")
        self._cleanups.clear()
        if errors:
            raise RuntimeError("case resource cleanup failed: " + "; ".join(errors))
