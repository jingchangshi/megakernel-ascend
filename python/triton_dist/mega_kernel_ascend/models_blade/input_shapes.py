# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Per-input metadata views; registered tensors always describe physical storage."""
from .target.tensor_utils import (
    InputShapeView,
    input_view,
    normalize_input_shapes,
    physical_tensor,
    resolve_input_tensors,
    tensor_layout,
)
