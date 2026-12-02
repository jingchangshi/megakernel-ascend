# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device backend resolver for ``mega_triton_kernel`` (GPU ``cuda`` vs Ascend ``npu``)."""
from __future__ import annotations

from typing import Union

import torch

from triton_dist.utils import is_ascend

from .base import DeviceBackend


def resolve_device(device: Union[str, torch.device, None] = "auto") -> str:
    """Normalize a requested device into ``"cuda"`` or ``"npu"``.

    Accepts ``"auto"`` / ``None`` (probes the runtime environment), explicit
    strings (``"cuda"``, ``"gpu"``, ``"npu"``, ``"ascend"``, or ``"cuda:0"`` /
    ``"npu:0"``), or a :class:`torch.device`.
    """
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if is_ascend() or (hasattr(torch, "npu") and torch.npu.is_available()):
            return "npu"
        return "cuda"

    raw = device.type if isinstance(device, torch.device) else str(device)
    prefix = raw.split(":", 1)[0].strip().lower()
    if prefix in ("cuda", "gpu"):
        return "cuda"
    if prefix in ("npu", "ascend"):
        return "npu"
    raise ValueError(f"unsupported mega_triton_kernel device={device!r}; expected 'auto', 'cuda'/'gpu', or 'npu'/'ascend'")


def get_backend(device: Union[str, torch.device, None] = "auto") -> DeviceBackend:
    """Instantiate the :class:`DeviceBackend` matching ``device``."""
    resolved = resolve_device(device)
    if resolved == "npu":
        from .ascend import AscendBackend

        return AscendBackend()
    from .cuda import CudaBackend

    return CudaBackend()


__all__ = ["DeviceBackend", "get_backend", "resolve_device"]
