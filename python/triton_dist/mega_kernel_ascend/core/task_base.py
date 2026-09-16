# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# What a blade ``codegen_<op>`` receives.
#
# Blade counterpart of ``mega_triton_kernel.core.task_base.TaskBase``: same
# ``config`` / ``io_tensors`` / ``extra_params`` fields so the two families of
# codegen functions read identically. Blade does not tile or schedule -- Blade
# itself does -- so tile_id / num_tiles / dependency / inputs_dep /
# outs_tile_mapping have no counterpart here.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .config import ConfigBase


@dataclass
class OpTask:
    # Graph node index; also the megakernel dispatch branch (op_id == task_id).
    op_id: int
    # Registry key (make_* op_type), not the OpGraph wire name.
    op_type: str
    config: ConfigBase  # kernel config (e.g. BLOCK_SIZE/NUM_STAGES)
    io_tensors: List[List['torch.Tensor']]  # inputs and outputs
    extra_params: Dict[str, Any]
    tiling: Optional[List[int]] = None

    def __str__(self):
        return (f"{self.__class__.__name__}(op_id={self.op_id}, op_type={self.op_type}, "
                f"config = {self.config})")

    def __repr__(self):
        return self.__str__()
