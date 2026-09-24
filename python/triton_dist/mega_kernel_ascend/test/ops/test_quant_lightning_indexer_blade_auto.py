# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_quant_lightning_indexer_blade_auto
# CONDITION: ASCEND

import os

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.test.ops.test_quant_lightning_indexer_blade import (
    run_cases,
)


def make_builder():
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned("950"),
    )


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    run_cases(builder_factory=make_builder, expect_auto=True)


if __name__ == "__main__":
    main()
