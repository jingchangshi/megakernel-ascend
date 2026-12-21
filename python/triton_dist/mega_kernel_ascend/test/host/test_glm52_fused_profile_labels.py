# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-only checks for GLM MoE UB profile labels and provider selection."""
from contextlib import ExitStack
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
import tempfile
from unittest.mock import MagicMock
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "models/glm5_2_pipeline_observers.py"
spec = importlib.util.spec_from_file_location("fused_profile_observers", PATH)
observers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observers)
OPERATORS = ("grouped_matmul_gateup_swiglu_quant", "grouped_matmul_w4a8", "moe_finalize_routing_v2",
             "grouped_matmul_gateup_swiglu_ub", "grouped_matmul_finalize_ub")


class FusedProfileLabelsTest(unittest.TestCase):
    def builder_types(self):
        class RuntimeBuilder:
            def __init__(self, policy):
                self.provider_policy = policy
                self.tasks = []

            def provider(self, name):
                return self.provider_policy[name]

            def _register_op(self, op_type, io_tensors, **kwargs):
                self.tasks.append((op_type, io_tensors, kwargs))
                return len(self.tasks) - 1

        class Provider(RuntimeBuilder):
            gateup_task = "ascendc_grouped_matmul_w4a8_swiglu_ub"
            finalize_task = "ascendc_grouped_matmul_w4a8_finalize_ub"

            def make_grouped_matmul_gateup_swiglu_quant(self):
                return self._register_op("ascendc_grouped_matmul_w4a8_swiglu", [])

            def make_grouped_matmul_w4a8(self):
                return self._register_op("ascendc_grouped_matmul_w4a8", [])

            def make_moe_finalize_routing_v2(self):
                return self._register_op("ascendc_moe_finalize_routing_v2", [])

            def make_grouped_matmul_gateup_swiglu_ub(self):
                return self._register_op(self.gateup_task, [])

            def make_grouped_matmul_finalize_ub(self):
                return self._register_op(self.finalize_task, [])

        module = ModuleType("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2")
        module.runtime = SimpleNamespace(RuntimeModelBuilder=RuntimeBuilder)
        module.runtime_adapters = SimpleNamespace(RuntimeProviderBuilder=Provider, ASCENDC_DEBUG_BACKENDS=OPERATORS)
        return RuntimeBuilder, Provider, module

    def test_fused_calls_are_labelled_once_and_patches_are_restored(self):
        runtime, provider, module = self.builder_types()
        original = runtime._register_op
        fused_original = provider.make_grouped_matmul_gateup_swiglu_ub
        plain = provider(dict.fromkeys(OPERATORS, "ascendc"))
        plain.make_grouped_matmul_gateup_swiglu_ub()
        plain.make_grouped_matmul_finalize_ub()
        plain.make_grouped_matmul_w4a8()
        with patch.dict(sys.modules, {module.__name__: module}), ExitStack() as changes:
            observers.install_routes("ascendc", changes)
            builder = provider(dict.fromkeys(OPERATORS, "ascendc"))
            self.assertEqual(builder.make_grouped_matmul_gateup_swiglu_ub(), 0)
            self.assertEqual(builder.make_grouped_matmul_finalize_ub(), 1)
            self.assertEqual(builder.make_grouped_matmul_w4a8(), 2)
            self.assertEqual([v["operator"] for v in builder._perf_labels.values()],
                             ["grouped_matmul_gateup_swiglu_ub", "grouped_matmul_finalize_ub", "grouped_matmul_w4a8"])
            self.assertEqual([v["invocation"] for v in builder._perf_labels.values()], [0, 1, 2])
            self.assertTrue(all(v["provider"] == "ascendc" for v in builder._perf_labels.values()))
            self.assertIsNone(builder._perf_call)
            self.assertEqual(len(builder.tasks), 3)
            self.assertEqual(builder.tasks, plain.tasks)
        self.assertIs(runtime._register_op, original)
        self.assertIs(provider.make_grouped_matmul_gateup_swiglu_ub, fused_original)

    def test_explicit_fused_provider_must_match_variant(self):
        _, provider, module = self.builder_types()
        for name in ("grouped_matmul_gateup_swiglu_ub", "grouped_matmul_finalize_ub"):
            with self.subTest(name=name), patch.dict(sys.modules, {module.__name__: module}), ExitStack() as changes:
                observers.install_routes("ascendc", changes)
                policy = dict.fromkeys(OPERATORS, "ascendc")
                policy[name] = "td"
                builder = provider(policy)
                with self.assertRaisesRegex(RuntimeError, "expected policy ascendc and provider ascendc"):
                    getattr(builder, "make_" + name)()
                self.assertEqual(builder.tasks, [])

    def test_explicit_fused_labels_use_td_provider(self):
        _, provider, module = self.builder_types()
        with patch.dict(sys.modules, {module.__name__: module}), ExitStack() as changes:
            observers.install_routes("td", changes)
            policy = dict.fromkeys(OPERATORS, "ascendc")
            policy["grouped_matmul_gateup_swiglu_ub"] = "td"
            policy["grouped_matmul_finalize_ub"] = "td"
            builder = provider(policy)
            builder.gateup_task = "grouped_matmul_gateup_swiglu_ub_w4a8"
            builder.finalize_task = "grouped_matmul_finalize_ub_w4a8"
            builder.make_grouped_matmul_gateup_swiglu_ub()
            builder.make_grouped_matmul_finalize_ub()
            for i, name in enumerate(("grouped_matmul_gateup_swiglu_ub", "grouped_matmul_finalize_ub")):
                self.assertEqual(builder._perf_labels[i], dict(
                    operator=name, invocation=i, provider="td", requested_provider="td", task_type=name + "_w4a8"))

    def test_td_run_rejects_native_fused_task(self):
        _, provider, module = self.builder_types()
        with patch.dict(sys.modules, {module.__name__: module}), ExitStack() as changes:
            observers.install_routes("td", changes)
            builder = provider(dict.fromkeys(OPERATORS, "td"))
            for call in (builder.make_grouped_matmul_gateup_swiglu_ub, builder.make_grouped_matmul_finalize_ub):
                with self.assertRaisesRegex(RuntimeError, "unexpected .* task in td run"):
                    call()
                self.assertEqual(builder.tasks, [])
                self.assertIsNone(builder._perf_call)

    def test_unlabelled_unknown_task_still_fails(self):
        _, provider, module = self.builder_types()
        with patch.dict(sys.modules, {module.__name__: module}), ExitStack() as changes:
            observers.install_routes("ascendc", changes)
            builder = provider(dict.fromkeys(OPERATORS, "ascendc"))
            with self.assertRaisesRegex(RuntimeError, "unlabelled model task"):
                builder._register_op("ascendc_unknown_task", [])
            self.assertEqual(builder.tasks, [])


class ProfileSelectionTest(unittest.TestCase):
    def test_unselected_calls_do_not_read_metrics_or_require_a_builder(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(observers.ctypes, "CDLL", return_value=MagicMock()):
            observer = observers.ProfileObserver(Path(temporary) / "metrics", "td", 0, 1000,
                (120,250,7), captures={"prefill":[0], "decode":[25], "mtp_fused_extend":[25]})
            self.assertEqual(observer.expected, {("prefill",0),("decode",25),("mtp_fused_extend",25)})
            observer.metadata = None
            observer.target_complete(step=1, rows=8, builder=None)
            observer.mtp_fused_extend_complete(step=0, rows=8, builder=None)
            self.assertEqual(observer.captured, set())
            with self.assertRaisesRegex(RuntimeError, "did not publish"):
                observer.target_complete(step=25, rows=8,
                    builder=SimpleNamespace(runtime_plan=SimpleNamespace(static_fusion=False, fusion_groups=())))

    def test_selection_rejects_out_of_workload_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                observers.ProfileObserver(Path(temporary)/"metrics", "td", 0, 1000,
                    (120,2,7), captures={"prefill":[0], "decode":[3]})


if __name__ == "__main__":
    unittest.main()
