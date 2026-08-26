# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Kernel config base. Reuses mega_triton_kernel's ConfigBase so a config written
# for one side reads the same on the other; blade configs subclass it exactly
# like ``mega_triton_kernel.tasks`` configs do.
from triton_dist.mega_triton_kernel.core.config import ConfigBase

__all__ = ["ConfigBase"]
