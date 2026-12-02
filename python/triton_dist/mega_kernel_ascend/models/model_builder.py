# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compatibility shim: decentralized ``ModelBuilder`` lives in ``mega_triton_kernel``.

The AICPU (Blade) scheduling route lives in ``mega_kernel_ascend.models_blade``;
decentralized (TaskBase / Scoreboard) scheduling lives in
``triton_dist.mega_triton_kernel.models.model_builder``.
"""
from triton_dist.mega_triton_kernel.models.model_builder import (
    ModelBuilder as _DecentralizedModelBuilder,
)


class ModelBuilder(_DecentralizedModelBuilder):
    """Legacy Ascend scoreboard alias defaulting ``device='npu'``."""

    def __init__(self, *args, device="npu", **kwargs):
        super().__init__(*args, device=device, **kwargs)


__all__ = ["ModelBuilder"]
