# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Package-level ModelBuilder entry for the AICPU (Blade) scheduling route in
# ``mega_kernel_ascend``. Decentralized (Scoreboard / TaskBase) scheduling
# lives in ``triton_dist.mega_triton_kernel``; ``backend="scoreboard"`` and
# ``ScoreboardModelBuilder`` delegate to ``ModelBuilder(device="npu")`` there.
from __future__ import annotations

from typing import Any


def _ensure_scoreboard_patches() -> None:
    """Compatibility no-op: ``mega_triton_kernel`` now handles Ascend natively."""
    from triton_dist.mega_triton_kernel.backends.ascend import register_ascend_task_overrides
    register_ascend_task_overrides()


def ModelBuilder(*args: Any, backend: str = "blade", **kwargs: Any):
    """Construct a ModelBuilder.

    Args:
        backend: ``"blade"`` (default, AICPU scheduling in ``mega_kernel_ascend``)
            or ``"scoreboard"`` (delegates to decentralized ``mega_triton_kernel``).
        *args / **kwargs: forwarded to the selected implementation.
    """
    if backend == "blade":
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import (
            ModelBuilder as BladeModelBuilder,
        )
        return BladeModelBuilder(*args, **kwargs)
    if backend == "scoreboard":
        return ScoreboardModelBuilder(*args, **kwargs)
    raise ValueError(
        f"unknown ModelBuilder backend={backend!r}; expected 'blade' or 'scoreboard'"
    )


def ScoreboardModelBuilder(*args: Any, **kwargs: Any):
    """Compatibility alias delegating to ``mega_triton_kernel.ModelBuilder(device='npu')``."""
    from triton_dist.mega_triton_kernel.models.model_builder import (
        ModelBuilder as DecentralizedModelBuilder,
    )
    kwargs.setdefault("device", "npu")
    return DecentralizedModelBuilder(*args, **kwargs)
