# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_codegen_bindings
# CONDITION: ASCEND

"""Resolve each emitted AscendC call through the generated module's imports."""
from unittest.mock import Mock, patch

from triton_dist.mega_kernel_ascend import kernels
from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.mega_kernel_ascend.core.task_base import OpTask
from triton_dist.mega_kernel_ascend.models_blade.tasks import ascendc  # noqa: F401


def test_ascendc_codegen_bindings():
    op_types = [op for op in registry.supported_ops() if op.startswith("ascendc_")]
    assert op_types, "no AscendC tasks were registered"
    for op_type in op_types:
        task = OpTask(0, op_type, [[], []], {}, {})
        source = registry.get_codegen(op_type)(task)
        compute = registry.get_compute(op_type)
        call = Mock()
        namespace = {name: getattr(kernels, name) for name in kernels.__all__}
        namespace.update(ios=object(), args=object(), tileid=3, tilecnt=7)
        # Only replace the device boundary. The emitted source must resolve
        # its callable using exactly the imports available to a megakernel.
        with patch.object(kernels.ascendc, compute.__name__, call):
            exec(source, namespace)
        call.assert_called_once_with(namespace["ios"], namespace["args"], 3, 7)


def main():
    """Run the checks through testFramework's direct Python entry point."""
    test_ascendc_codegen_bindings()
    print("[PASS] test_ascendc_codegen_bindings")


if __name__ == "__main__":
    main()
