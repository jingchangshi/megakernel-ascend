# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compatibility shim: unified ``task_context`` lives in ``mega_triton_kernel``."""
from triton_dist.mega_triton_kernel.kernels.task_context import (  # noqa: F401
    Scoreboard,
    TaskBaseInfo,
    TensorDesc,
)


def _apply_patches(orig_tc):
    """Compatibility no-op: ``mega_triton_kernel.kernels.task_context`` selects Ascend natively."""
    return orig_tc


__all__ = ["Scoreboard", "TaskBaseInfo", "TensorDesc", "_apply_patches"]
