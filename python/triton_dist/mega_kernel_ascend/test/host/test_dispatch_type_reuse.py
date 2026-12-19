# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host checks that adding a same-variant layer does not rebuild the kernel.

No NPU or compiler is involved. These tests exercise the two decisions that
determine whether a new graph layer forces a megakernel recompile:

- ``_DispatchTypeRegistry`` assigns dense IDs keyed by codegen body, so an
  identical layer reuses the existing IDs instead of allocating new ones.
- ``_generate_dispatch_code`` emits branches from those IDs only, so an
  identical layer yields byte-identical dispatch source and the dispatch
  artifact cache hits.
"""
import unittest

from triton_dist.mega_kernel_ascend.core.code_generator import (
    _generate_dispatch_code, make_mega_kernel_src)
from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.mega_kernel_ascend.core.task_base import OpTask
from triton_dist.mega_kernel_ascend.models_blade.model_builder import (
    _DispatchTypeRegistry)
import triton_dist.mega_kernel_ascend.models_blade.tasks  # noqa: F401  (registrations)


class _ShapeTensor:
    """Minimal tensor metadata for codegen that reads routing shapes."""

    def __init__(self, shape):
        self.shape = shape


def _moe_layer(op_id, block_h=128):
    """Two ops of one MoE routing layer.

    ``moe_init_routing_v3`` reads the routing shapes, while the sort codegen
    reads only ``inner_block``. The body is fully determined by the compiled
    widths, so the shapes stay constant across variants.
    """
    specs = (
        ("moe_init_routing_v3",
         {"BLOCK_H": block_h, "INDEX_BATCH": 4, "LAST_INDEX_BATCH": 4,
          "COLUMN_SPAN": 6144, "LAST_COLUMN_SPAN": 6144, "CORE_COUNT": 48},
         [[_ShapeTensor((8, 6144)), _ShapeTensor((8, 8))], []]),
        ("moe_sort_expertidx_and_token_count", {"BLOCK_SORT": 512, "BLOCK_E": 64},
         [[], []]),
    )
    return [
        OpTask(op_id=op_id + index, op_type=op_type, io_tensors=io_tensors,
               extra_params={}, inner_block=inner_block)
        for index, (op_type, inner_block, io_tensors) in enumerate(specs)
    ]


def _assign(types, tasks):
    for task in tasks:
        body = registry.get_codegen(task.op_type)(task).strip()
        task.dispatch_type = types.assign(body)
    return {task.op_id: task for task in tasks}


class DispatchTypeReuseTest(unittest.TestCase):
    def test_repeated_layer_reuses_ids_and_keeps_dispatch_source(self):
        types = _DispatchTypeRegistry()
        layer = _assign(types, _moe_layer(0))
        layer_ids = [task.dispatch_type for task in layer.values()]
        single_dispatch = _generate_dispatch_code(layer)
        single_source = make_mega_kernel_src(layer)

        # A second, structurally identical layer must not allocate new IDs.
        repeated = _assign(types, _moe_layer(len(layer)))
        self.assertEqual([task.dispatch_type for task in repeated.values()],
                         layer_ids)
        self.assertEqual(sorted(set(layer_ids)), list(range(len(layer_ids))))

        combined = {**layer, **repeated}
        self.assertEqual(_generate_dispatch_code(combined), single_dispatch)
        self.assertEqual(make_mega_kernel_src(combined), single_source)

    def test_new_variant_appends_a_dense_id_and_changes_source(self):
        types = _DispatchTypeRegistry()
        layer = _assign(types, _moe_layer(0))
        baseline = _generate_dispatch_code(layer)
        baseline_ids = [task.dispatch_type for task in layer.values()]

        # A different compiled width is a different body: the routing op gets
        # the next dense ID, while the unchanged sort op keeps its old one.
        wider = _assign(types, _moe_layer(len(layer), block_h=256))
        combined = {**layer, **wider}
        ids = sorted({task.dispatch_type for task in combined.values()})
        self.assertEqual(ids, list(range(len(ids))))
        routing = next(task for task in wider.values()
                       if task.op_type == "moe_init_routing_v3")
        self.assertEqual(routing.dispatch_type, max(baseline_ids) + 1)
        self.assertNotEqual(_generate_dispatch_code(combined), baseline)


if __name__ == "__main__":
    unittest.main()
