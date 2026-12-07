# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# What a blade ``codegen_<op>`` receives.
#
# Blade counterpart of ``mega_triton_kernel.core.task_base.TaskBase``. It keeps
# graph IO and semantic extras, while compiled tiling values come only from
# ``inner_block``. Runtime geometry is carried by the per-op args slot, so the
# TD tile_id / dependency fields have no counterpart here.
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, List, Mapping


@dataclass
class OpTask:
    # Graph node index; also the megakernel dispatch branch (op_id == task_id).
    op_id: int
    # Registry key (make_* op_type), not the OpGraph wire name.
    op_type: str
    io_tensors: List[List['torch.Tensor']]  # [inputs, outputs], in make_* order
    extra_params: Dict[str, Any]  # op semantics a codegen needs, e.g. rms_eps
    # The only tiling values codegen may read. Runtime TileGeometry lives in the
    # per-op args slot and must never be copied into this mapping.
    inner_block: Mapping[str, int]
    # Dense dispatch-type ID (per distinct codegen body). Written by
    # ModelBuilder._register_op from the codegen body hash
    dispatch_type: int = 0
    # Native static fusion keeps original tasks and emits their compiled calls.
    fusion: Any = None
    # Registry-resolved dispatch type: True for AIC+AIV MIX.
    is_mix: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.inner_block, type(MappingProxyType({}))):
            self.inner_block = MappingProxyType(dict(self.inner_block))


    def __str__(self):
        return (f"{self.__class__.__name__}(op_id={self.op_id}, op_type={self.op_type}, "
                f"inner_block={dict(self.inner_block)})")

    def __repr__(self):
        return self.__str__()
