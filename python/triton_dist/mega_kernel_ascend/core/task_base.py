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
from typing import Any, Dict, List, Mapping, Tuple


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
    # Consumer-entry cache maintenance: (IO slot, byte count), inputs then outputs.
    cache_refresh_ranges: Tuple[Tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.inner_block, type(MappingProxyType({}))):
            self.inner_block = MappingProxyType(dict(self.inner_block))
        self.set_cache_refresh(self.cache_refresh_ranges)

    def set_cache_refresh(self, ranges) -> None:
        """Validate linear byte ranges within contiguous task IO tensors."""
        tensors = [tensor for group in self.io_tensors for tensor in group]
        normalized = []
        for slot, nbytes in ranges:
            if type(slot) is not int or not 0 <= slot < len(tensors):
                raise ValueError(f"cache refresh IO slot out of range: {slot!r}")
            tensor = tensors[slot]
            if type(nbytes) is not int or not 0 <= nbytes <= tensor.numel() * tensor.element_size():
                raise ValueError(f"cache refresh byte count out of range for IO slot {slot}: {nbytes!r}")
            if nbytes:
                if not tensor.is_contiguous():
                    raise ValueError(f"cache refresh requires contiguous IO at slot {slot}")
                normalized.append((slot, nbytes))
        self.cache_refresh_ranges = tuple(normalized)

    def __str__(self):
        return (f"{self.__class__.__name__}(op_id={self.op_id}, op_type={self.op_type}, "
                f"inner_block={dict(self.inner_block)})")

    def __repr__(self):
        return self.__str__()
