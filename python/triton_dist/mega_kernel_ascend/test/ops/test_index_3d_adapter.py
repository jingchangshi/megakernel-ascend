# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side check that model index_3d uses the one-index kernel."""

# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_index_3d_adapter -v

import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import (
    ShapeOnlyContext,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import (
    ShapeTensor,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import (
    RuntimeProviderBuilder,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile


class _Npu:
    type = "npu"

    def __eq__(self, other):
        return getattr(other, "type", None) == "npu"

    def __hash__(self):
        return hash("npu")


class _NpuMeta(ShapeOnlyContext):
    def tensor(self, shape, dtype, *, name="", value=None, no_reuse=False):
        output = super().tensor(shape, dtype, name=name, value=value, no_reuse=no_reuse)
        output._device = _Npu()
        return output


def _source(shape, dtype):
    value = ShapeTensor(shape, dtype)
    value._device = _Npu()
    return value


class Index3DAdapterTests(unittest.TestCase):
    def _builder(self, **backends):
        builder = RuntimeProviderBuilder(
            rank=0,
            world_size=1,
            hardware=HardwareProfile.pinned("950"),
            op_backends={"index_3d": "td", "index_rows": "td", **backends},
        )
        self.addCleanup(builder.finalize)
        return builder

    def _registered(self, builder):
        op_id = next(iter(builder._op_table))
        inputs, outputs = builder._op_table[op_id].io_tensors
        return builder._op_types[op_id], inputs, outputs

    def test_leading_axis_bf16_uses_one_index_kernel(self):
        ctx = _NpuMeta()
        with ctx.activate():
            builder = self._builder()
            x = _source((4, 3, 8), torch.bfloat16)
            indices = _source((5,), torch.int32)
            incremented, selected = builder.make_index_3d(x, indices)
        op_type, inputs, outputs = self._registered(builder)
        self.assertEqual(op_type, "index")
        self.assertEqual(tuple(inputs[0].shape), (4, 24))
        self.assertEqual(tuple(inputs[1].shape), (5,))
        self.assertEqual(len(outputs), 1)
        self.assertEqual(tuple(outputs[0].shape), (5, 24))
        self.assertEqual(tuple(incremented.shape), (5, 3, 8))
        self.assertIs(incremented, selected)
        self.assertEqual(incremented.data_ptr(), outputs[0].data_ptr())

    def test_int32_keeps_selected_and_incremented_outputs(self):
        ctx = _NpuMeta()
        with ctx.activate():
            builder = self._builder()
            x = _source((2, 2, 4), torch.int32)
            indices = _source((3,), torch.int64)
            incremented, selected = builder.make_index_3d(x, indices)
        op_type, inputs, outputs = self._registered(builder)
        self.assertEqual(op_type, "index")
        self.assertEqual(tuple(inputs[0].shape), (2, 8))
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0].data_ptr(), incremented.data_ptr())
        self.assertEqual(outputs[1].data_ptr(), selected.data_ptr())
        self.assertNotEqual(incremented.data_ptr(), selected.data_ptr())
        self.assertEqual(tuple(incremented.shape), (3, 2, 4))

    def test_index_rows_forwards_a_3d_source(self):
        ctx = _NpuMeta()
        with ctx.activate():
            builder = self._builder()
            x = _source((4, 3, 8), torch.bfloat16)
            indices = _source((5,), torch.int32)
            builder.make_index_rows(x, indices)
        op_type, _, _ = self._registered(builder)
        self.assertEqual(op_type, "index")

    def test_auto_selects_the_leading_axis_path(self):
        ctx = _NpuMeta()
        with ctx.activate():
            builder = self._builder(index_3d="auto")
            x = _source((4, 3, 8), torch.bfloat16)
            indices = _source((5,), torch.int32)
            builder.make_index_3d(x, indices)
        op_type, _, _ = self._registered(builder)
        self.assertEqual(op_type, "index")

    def test_explicit_td_rejects_a_non_leading_axis_source(self):
        ctx = _NpuMeta()
        with ctx.activate():
            builder = self._builder()
            x = _source((4, 24), torch.bfloat16)
            indices = _source((5,), torch.int32)
            with self.assertRaises(NotImplementedError):
                builder.make_index_3d(x, indices)


if __name__ == "__main__":
    unittest.main()
