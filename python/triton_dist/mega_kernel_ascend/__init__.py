# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Package entry point. Instead of redirecting the whole task_context module, we
# load the original (cuda) module and patch in only the ascend-specific methods
# (TensorDesc.data_ptr, Scoreboard.wait_deps/release_tile). TaskBaseInfo and the
# rest of TensorDesc/Scoreboard are inherited from the original — no duplication.
#
# `from triton_dist.mega_kernel_ascend import ModelBuilder` is all a caller needs.
import sys as _sys  # noqa: E402

# Step 1: import model_builder — this installs the import-time patches (nvshmem
# stub, torch.cuda->npu, constexpr_function alias, jit hook noop) AND triggers
# loading of mega_triton_kernel.kernels.task_context (the original cuda version).
from .models.model_builder import ModelBuilder  # noqa: E402,F401

# Step 2: patch the original task_context's device-specific methods with the
# ascend overrides. Must happen after model_builder import (which loads the
# original) and before any kernel runs (compile/run use the patched methods).
from .kernels import task_context as _ascend_overrides  # noqa: E402
import triton_dist.mega_triton_kernel.kernels.task_context as _orig_tc  # noqa: E402
_ascend_overrides._apply_patches(_orig_tc)

from . import kernels  # noqa: F401,E402
