# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host checks for the TD pre-dispatch protocol and mode selection."""
import inspect
import os
import unittest
from unittest.mock import patch

from triton_dist.mega_kernel_ascend.core.code_generator import make_mega_kernel_src
from triton_dist.mega_kernel_ascend.core.task_base import OpTask
from triton_dist.mega_kernel_ascend.core.code_generator import pre_dispatch_enabled
import triton_dist.mega_kernel_ascend.models_blade.tasks  # noqa: F401


def _task():
    task = OpTask(op_id=0, op_type="add", io_tensors=[], extra_params={},
                  inner_block={"BLOCK_M": 16, "BLOCK_N": 16})
    task.dispatch_type = 0
    return task


class PreDispatchProtocolTest(unittest.TestCase):
    def source(self, enabled, profile=False):
        env = {"ENABLE_PRE_DISPATCH": "ON" if enabled else "OFF",
               "ENABLE_PROFILE_AICORE": "ON" if profile else "OFF"}
        with patch.dict(os.environ, env):
            return make_mega_kernel_src({0: _task()})

    def test_disabled_uses_single_completion(self):
        source = self.source(False)
        self.assertNotIn("mk_sync_wait", source)
        self.assertNotIn("notify_downstream", source)
        self.assertNotIn("dc_preload", source)
        self.assertEqual(source.count("lctx.notify_cond("), 1)
        self.assertIn("COND_STEP_COMPLETION_ONLY", source)

    def test_enabled_orders_prefetch_snapshot_wait_early_and_completion(self):
        source = self.source(True)
        ring_snapshot = source.index("depend_info = ring.depend_info")
        prefetch_guard = source.index("if depend_info != 0:")
        prefetch_call = source.index("dl.ascend.dc_preload(depend_info, 0)")
        wait = source.index("mk_sync_wait(counters")
        pre = source.index("if pre_notify:")
        complete = source.index("notify_downstream(depend_info", pre)
        final_cond = source.index("COND_STEP_PRE_NOTIFY_AND_COMPLETION", complete)
        self.assertLess(ring_snapshot, prefetch_guard)
        self.assertLess(prefetch_guard, prefetch_call)
        self.assertLess(prefetch_call, wait)
        self.assertLess(wait, pre)
        self.assertLess(pre, complete)
        self.assertLess(complete, final_cond)
        self.assertEqual(source.count("lctx.notify_cond("), 3)

    def test_profile_ends_before_completion(self):
        source = self.source(True, profile=True)
        profile_end = source.index("profile_end(profile_metrics")
        complete = source.index("notify_downstream(depend_info", profile_end)
        finish = source.index("profile_finish(profile_metrics", complete)
        self.assertLess(profile_end, complete)
        self.assertLess(complete, finish)

    def test_mode_values(self):
        for value in ("1", "on", "TRUE", "On"):
            with patch.dict(os.environ, ENABLE_PRE_DISPATCH=value):
                self.assertTrue(pre_dispatch_enabled())
        for value in ("0", "off", "false", "maybe", ""):
            with patch.dict(os.environ, ENABLE_PRE_DISPATCH=value):
                self.assertFalse(pre_dispatch_enabled())

    def test_compiled_mode_guard(self):
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
        builder = object.__new__(ModelBuilder)
        builder._compiled_pre_dispatch = False
        with patch.dict(os.environ, ENABLE_PRE_DISPATCH="ON"):
            with self.assertRaisesRegex(RuntimeError, "changed after compile"):
                builder._check_pre_dispatch_mode()

    def test_aicpu_block_dim_defaults_to_two(self):
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
        for method in (ModelBuilder.prepare_runtime, ModelBuilder.run):
            sig = inspect.signature(method)
            self.assertEqual(sig.parameters["aicpu_block_dim"].default, 2)


if __name__ == "__main__":
    unittest.main()
