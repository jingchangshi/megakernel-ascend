# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host tests for shared MegaKernelBackend registration and legacy scoreboard shims."""

from triton_dist.mega_kernel_ascend.models_blade import compiler as blade_compiler


def test_ensure_mega_backend_registered_is_idempotent():
    from triton.backends import backends

    blade_compiler.ensure_mega_backend_registered()
    first = backends[blade_compiler.MEGA_BACKEND]
    blade_compiler.ensure_mega_backend_registered()
    assert backends[blade_compiler.MEGA_BACKEND] is first


def test_legacy_mega_kernel_ascend_scoreboard_shims_delegate_to_mega_triton_kernel():
    from triton_dist.mega_kernel_ascend.kernels import task_context as legacy_tc
    from triton_dist.mega_kernel_ascend.models import model_builder as legacy_mb
    from triton_dist.mega_triton_kernel.kernels import task_context as mt_tc
    from triton_dist.mega_triton_kernel.models import model_builder as mt_mb

    assert issubclass(legacy_mb.ModelBuilder, mt_mb.ModelBuilder)
    assert legacy_tc.Scoreboard is mt_tc.Scoreboard
    assert legacy_tc.TensorDesc is mt_tc.TensorDesc
    assert legacy_tc._apply_patches(mt_tc) is mt_tc
