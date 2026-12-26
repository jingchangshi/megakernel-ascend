# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Static typing contract between domain op-builder mixins and ModelBuilder core."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Sequence, Tuple

if TYPE_CHECKING:
    import torch

    from triton_dist.mega_triton_kernel.core.graph import Graph
    from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool

    from ..memory import TensorRef
    from ..shmem import ShmemHeap
    from ..tiling.selector import TilingOptions
    from ..tiling.types import TilingRequest


class BuilderCoreProtocol(Protocol):
    """Core hooks supplied by ``ModelBuilder`` to domain op-builder mixins."""

    _graph: Graph
    _platform: Optional[str]
    _world_size: int
    _rank: int
    _shmem_heap: Optional[ShmemHeap]
    _comm_workspace_ranges: Dict[int, Any]
    _ep_group: Any
    _tp_group: Any

    def _register_op(
        self,
        op_type: str,
        io_tensors: list,
        *,
        wire_op_name: Optional[str] = None,
        tiling: Optional[TilingRequest] = None,
        tiling_fields: Optional[Dict[str, Optional[int]]] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        input_shape_overrides: Any = None,
    ) -> int:
        ...

    def _allocate_tensor(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        device: Any,
        *,
        name: Optional[str] = None,
        pool: Optional[MemoryPool] = None,
    ) -> Any:
        ...

    def _comm_tensor(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        device: Any,
        *,
        name: Optional[str] = None,
    ) -> TensorRef:
        ...

    def _claim_comm_workspace(self, buf: torch.Tensor, what: str) -> None:
        ...

    def _default_matmul_wire_name(self, op_name: Optional[str] = None) -> str:
        ...

    def _ascendc_tiling(
        self,
        op: str,
        inputs: Any,
        outputs: Any,
        attrs: Optional[Dict[str, Any]] = None,
        *,
        input_shape_overrides: Any = None,
    ) -> Any:
        ...

    def _unsupported(self, name: str) -> Any:
        ...


__all__ = ["BuilderCoreProtocol"]
