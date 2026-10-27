# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host regression checks for cache-refresh validation, IDs and codegen."""
import ast
import unittest

import torch

from triton_dist.mega_kernel_ascend.core.task_base import OpTask
from triton_dist.mega_kernel_ascend.core.code_generator import _generate_cache_refresh
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


class CacheRefreshContracts(unittest.TestCase):
    def builder(self):
        builder = ModelBuilder(auto_declare=False)
        self.addCleanup(builder.finalize)
        return builder

    def test_noncontiguous_ranges_are_rejected_atomically(self):
        x = torch.empty((4, 8))
        task = OpTask(0, "probe", [[x, x.T], []], {}, {})
        task.set_cache_refresh(((0, 32),))
        with self.assertRaisesRegex(ValueError, "contiguous IO at slot 1"):
            task.set_cache_refresh(((0, 16), (1, 32)))
        self.assertEqual(task.cache_refresh_ranges, ((0, 32),))
        # A zero-byte range emits nothing, including for strided IO.
        task.set_cache_refresh(((1, 0),))
        self.assertFalse(task.cache_refresh_ranges)

    def test_contiguous_offset_views_and_io_slots(self):
        x = torch.empty(129, dtype=torch.uint8)[1:]
        output = torch.empty(16)
        task = OpTask(0, "probe", [[x], [output]], {}, {})
        task.set_cache_refresh(((0, 128), (1, 64)))
        self.assertEqual(task.cache_refresh_ranges, ((0, 128), (1, 64)))
        for ranges in (((2, 1),), ((-1, 1),), ((0, 129),), ((0, -1),)):
            with self.assertRaises(ValueError):
                task.set_cache_refresh(ranges)

    def test_registration_ids_survive_repeated_compaction(self):
        b = self.builder()
        def register(op):
            inputs = [torch.empty((9, 64)) for _ in range(2 if op == "add" else 1)]
            return b.make_op(op, inputs, [torch.empty((9, 64))])
        a, middle, last = register("abs"), register("add"), register("abs")
        original = [b._op_table[i] for i in (a, middle, last)]
        b._compact_dispatch_ids()
        self.assertEqual(b._registration_ordered_ids(), [0, 2, 1])
        b._compiled_cache_refresh = b._cache_refresh_signature()
        b._compiled_tiling = b._tiling_signature()
        b.set_task_cache_refresh(middle, ((0, 16),))
        self.assertEqual(original[1].cache_refresh_ranges, ((0, 16),))
        self.assertFalse(original[0].cache_refresh_ranges)
        self.assertFalse(original[2].cache_refresh_ranges)
        with self.assertRaisesRegex(RuntimeError, "cache refresh policy changed"):
            b._check_compiled_tiling_is_current()
        b._compact_dispatch_ids()
        for i, original_task in enumerate(original):
            self.assertIs(b._op_table[b._registration_ordered_ids()[i]], original_task)
        # New registrations after compaction must use the same stable-ID API.
        extra = register("add")
        task = b._op_table[extra]
        b._compact_dispatch_ids()
        b.set_task_cache_refresh(extra, ((0, 8),))
        self.assertEqual(task.cache_refresh_ranges, ((0, 8),))
        for invalid in (-1, 4, True, "1"):
            with self.assertRaises(ValueError):
                b.set_task_cache_refresh(invalid, ())

    def test_refresh_changes_dispatch_identity_and_uses_named_constants(self):
        b = self.builder()
        for _ in range(2):
            b.make_op("abs", [torch.empty((9, 64))], [torch.empty((9, 64))])
        b.set_task_cache_refresh(1, ((0, 129),))
        b._compact_dispatch_ids()
        source = b._code_generator.generate_code(b._op_table)
        ast.parse(source)
        self.assertEqual(source.count("abs_compute(ios, args"), 2)
        self.assertEqual(source.count("dl.ascend.dcci(cache_ptr, SINGLE_CACHE_LINE, CACHELINE_OUT)"), 1)
        # Upstream owns a post-dispatch completion barrier. Cache maintenance
        # itself must not inject an extra barrier before the compute.
        self.assertNotIn("tl.debug_barrier()", _generate_cache_refresh(b._op_table[1]))
        self.assertLess(source.index("dl.ascend.dcci("), source.rindex("abs_compute(ios, args"))


if __name__ == "__main__":
    unittest.main()
