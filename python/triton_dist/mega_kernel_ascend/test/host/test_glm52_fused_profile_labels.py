# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-only checks for GLM MoE UB profile labels and provider selection."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct
import sys
from types import ModuleType, SimpleNamespace
import unittest
import tempfile
from unittest.mock import MagicMock
from unittest.mock import patch

from _file_import import load_module_from_path

observers = load_module_from_path(
    "fused_profile_observers",
    Path(__file__).resolve().parents[1] / "models/glm5_2_pipeline_observers.py",
)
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
    def test_worker_configures_profiling_before_provider_and_observer_setup(self):
        script = Path(__file__).resolve().parents[5] / "tools/glm52_benchmark/glm52_benchmark.py"
        benchmark = load_module_from_path("glm52_benchmark_profile", script)
        key = "TD_GLM52_ALIGNED_PROFILE"
        for stage in benchmark.ISSUE_WORKLOADS:
            workload, variant = stage.split("-")
            golden = variant == "golden"
            enabled = workload == "profile"
            inherited = "0" if enabled else "1"
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, {"RANK": "0", key: inherited}):
                root = Path(tmp)
                benchmark.write_json(root / "state.json", dict(conditions=dict(
                    tokens=[1] * 120, decode_steps=250, mtp_steps=7)))
                argv = ["--workload", workload, "--suite-worker", "golden" if golden else "provider"]
                if not golden:
                    argv.extend(["--variant", variant])
                opt, _ = benchmark.options(argv)
                args = SimpleNamespace(case_dir=root, result_dir=root / "out")
                seen = {}

                def record_mode(event):
                    def record(*args, **kwargs):
                        seen[event] = os.getenv(key)
                        return kwargs
                    return record

                api = SimpleNamespace(operator_backends=record_mode("routes"),
                                      profile_observer=record_mode("observer"),
                                      run_worker=MagicMock(side_effect=record_mode("run")))
                self.assertEqual(benchmark.workload_worker(api, args, opt), 0)
                observer = api.run_worker.call_args.kwargs["observer"]
                if enabled:
                    self.assertEqual(seen, {"routes": "1", "observer": "1", "run": "1"})
                    self.assertEqual(observer["captures"]["decode"], list(range(25, 251, 25)))
                else:
                    self.assertEqual(seen, {"run": "0"} if golden else {"routes": "0", "run": "0"})
                    self.assertIsNone(observer)

    def test_capture_lifetime_follows_the_existing_observer(self):
        blade = ModuleType("triton_dist.mega_kernel_ascend.models_blade")
        metadata = blade.profile_metadata = load_module_from_path(
            "test_capture_metadata", Path(__file__).resolve().parents[2] / "models_blade/profile_metadata.py")
        session, torch = MagicMock(), MagicMock()
        torch.distributed.get_world_size.return_value = 8
        key = "TD_GLM52_ALIGNED_PROFILE"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {blade.__name__: blade}), \
                patch.object(observers.ctypes, "CDLL"), patch.object(observers, "install_routes"), \
                patch.dict(os.environ, {"ENABLE_PROFILE_AICORE": "ON", "PROFILE_FILTER_LEVEL": "0"}):
            os.environ.pop(key, None)
            observer = observers.ProfileObserver(Path(tmp) / "metrics", "td", 0, 1000, (8, 0, 0))
            with observer:
                self.assertEqual(os.environ[key], "1")
                metadata.run_profiled_session(session, 1)  # warm-up
                session.run.assert_called_once_with(1)
                observer.prepare_capture(torch, phase="prefill", step=0)
                metadata.run_profiled_session(session, 2)
                session.run.assert_called_with(2, profile_metadata={})
                self.assertIs(observer.metadata, session.run.call_args.kwargs["profile_metadata"])
                observer.captured.add(("prefill", 0))
            self.assertNotIn(key, os.environ)
            self.assertTrue(metadata.profiling_requested())
            with self.assertRaisesRegex(RuntimeError, "failed launch"), observer:
                raise RuntimeError("failed launch")
            self.assertNotIn(key, os.environ)

    def test_capture_syncs_only_selected_physical_ranks(self):
        torch = MagicMock()
        torch.distributed.get_world_size.return_value = 8
        with tempfile.TemporaryDirectory() as temporary, patch.object(observers.ctypes, "CDLL"):
            observer = observers.ProfileObserver(Path(temporary) / "metrics", "td", 0, 1000, (8, 2, 7),
                captures={"prefill": [0], "decode": [2], "mtp_fused_extend": [2]})
            self.assertIsNone(observer.armed)
            observer.prepare_capture(torch, phase="decode", step=1)
            observer.target_complete(step=1, rows=8, builder=None)
            torch.distributed.barrier.assert_not_called()
            torch.npu.synchronize.assert_not_called()
            observer.metadata = {"old": True}
            observer.prepare_capture(torch, phase="decode", step=2)
            self.assertEqual(observer.armed, ("decode", 2))
            self.assertIsNone(observer.metadata)
            torch.distributed.barrier.assert_called_once_with()
            self.assertEqual(torch.npu.synchronize.call_count, 2)
            observer.metadata = {"new": True}
            builder = MagicMock()
            builder.runtime_plan = SimpleNamespace(static_fusion=False, fusion_groups=())
            with patch.object(observer, "save") as save:
                observer.target_complete(step=2, rows=8, builder=builder)
                save.assert_called_once_with({"new": True}, builder.runtime_report.return_value,
                                             phase="decode", step=2, token_count=8)
            self.assertIsNone(observer.armed)
            torch.distributed.get_world_size.return_value = 1
            observer.prepare_capture(torch, phase="mtp_fused_extend", step=2)
            torch.distributed.barrier.assert_called_once_with()
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                observer.mtp_fused_extend_complete(step=1, rows=8, builder=builder)

    def test_capture_requires_fresh_completion_and_preserves_unused_lanes(self):
        context = bytearray(48)
        struct.pack_into("<QIi", context, 8, 4096, 0, 0)
        struct.pack_into("<5H", context, 32, 1, 1, 2, 4, 0)
        memory = {(1, 48): context, (4096 + 64, 64): struct.pack("<hhiqq40x", 0, 0, 0, 101, 120)}
        for i in range(6):
            memory[4096 + i * observers.METRICS_BYTES, 16] = struct.pack("<qq", int(i == 0), int(i < 3))
        metadata = dict(platform="A5", device_id=0, benchmark_profile=True, kernel_type=2,
                        vector_companions=2, ops=[dict(id=0, type="all_reduce")])
        runtime = dict(aic_context=1, device_id=0, op_len=1, block_dim=1)
        with tempfile.TemporaryDirectory() as temporary, patch.object(observers.ctypes, "CDLL"):
            directory = Path(temporary) / "metrics"
            observer = observers.ProfileObserver(directory, "td", 0, 1000, (8, 1, 0))
            observer.builder = SimpleNamespace(
                _perf_labels={0: dict(operator="all_reduce")},
                _op_table={0: SimpleNamespace(extra_params={"opgraph_op_name": "all_reduce"})},
                tiling_table=lambda: {0: SimpleNamespace(tilecnt=1)})
            observer.copy = lambda address, size: memory[address, size]
            observer.save(metadata, runtime, phase="prefill", step=0, token_count=8)
            data = json.loads((directory / "prefill.json").read_bytes())
            self.assertEqual(data["worker_counts"], [1, 0, 0, 0, 0, 0])
            self.assertEqual(data["rows"], [[0, 0, 0, 101, 120]])
            memory[4096 + observers.METRICS_BYTES, 16] = struct.pack("<qq", 0, 0)
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                observer.save(metadata, runtime, phase="decode", step=1, token_count=1)
            self.assertFalse((directory / "decode_1.json").exists())

    def test_save_snapshots_tilings_once_per_capture_and_preserves_metrics(self):
        # Two registered operators share a worker. The second graph has a different tiling.
        context = bytearray(48)
        struct.pack_into("<QIi", context, 8, 4096, 0, 0)
        struct.pack_into("<5H", context, 32, 2, 1, 1, 2, 0)
        payload = struct.pack("<hhiqq40x", 0, 0, 0, 101, 120) + struct.pack("<hhiqq40x", 1, 1, 0, 125, 147)
        memory = {(1, 48): context, (4096, 16): struct.pack("<qq", 2, 1), (4096 + 64, 128): payload}
        for i in (1, 2):
            memory[4096 + i * observers.METRICS_BYTES, 16] = struct.pack("<qq", 0, 1)
        runtime = dict(aic_context=1, device_id=0, op_len=2, block_dim=1)
        ops = [dict(id=0, type="first"), dict(id=1, type="second")]
        metadata = dict(platform="A5", device_id=0, ops=ops, benchmark_profile=True,
                        kernel_type=2, vector_companions=2)
        tiling_table = MagicMock()
        builder = SimpleNamespace(
            _perf_labels={op["id"]: dict(operator=op["type"]) for op in ops},
            _op_table={op["id"]: SimpleNamespace(extra_params={"opgraph_op_name": op["type"]}) for op in ops},
            tiling_table=tiling_table,
        )
        with tempfile.TemporaryDirectory() as temporary, patch.object(observers.ctypes, "CDLL"):
            directory = Path(temporary) / "metrics"
            observer = observers.ProfileObserver(directory, "td", 0, 1000, (8, 1, 0))
            observer.builder = builder
            observer.copy = lambda address, size: memory[address, size]
            for phase, step, filename in [("prefill", 0, "prefill.json"), ("decode", 1, "decode_1.json")]:
                tiling_table.reset_mock()
                tiling_table.return_value = {0: SimpleNamespace(tilecnt=1), 1: SimpleNamespace(tilecnt=2 + step)}
                observer.save(metadata, runtime, phase=phase, step=step, token_count=8)
                tiling_table.assert_called_once_with()
                text = (directory / filename).read_text(encoding="utf-8")
                data = json.loads(text)
                self.assertEqual(text, json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n")
                self.assertEqual(data["labels"]["0"]["tile_count"], 1)
                self.assertEqual(data["labels"]["1"]["tile_count"], 2 + step)
                self.assertEqual(data["rows"], [[0, 0, 0, 101, 120], [0, 1, 1, 125, 147]])
                self.assertEqual(data["worker_counts"], [2, 0, 0])
                self.assertNotIn("tile_count", builder._perf_labels[1])

    def test_unselected_calls_do_not_read_metrics_or_require_a_builder(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(observers.ctypes, "CDLL", return_value=MagicMock()):
            observer = observers.ProfileObserver(Path(temporary) / "metrics", "td", 0, 1000,
                (120,250,7), captures={"prefill":[0], "decode":[25], "mtp_fused_extend":[25]})
            self.assertEqual(observer.expected, {("prefill",0),("decode",25),("mtp_fused_extend",25)})
            observer.metadata = None
            observer.target_complete(step=1, rows=8, builder=None)
            observer.mtp_fused_extend_complete(step=0, rows=8, builder=None)
            self.assertEqual(observer.captured, set())
            torch = MagicMock()
            torch.distributed.get_world_size.return_value = 1
            observer.prepare_capture(torch, phase="decode", step=25)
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
