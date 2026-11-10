# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run GLM grouped-matmul model regressions from the default ops manifest."""
import unittest

from triton_dist.mega_kernel_ascend.test.models.test_glm5_2_grouped_matmul import (
    GroupedMatmulModelTests,
)


if __name__ == "__main__":
    unittest.main()
