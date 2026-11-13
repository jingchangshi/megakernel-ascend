# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side checks for the phase-one packed runtime-args ABI.

These tests intentionally do not initialize an NPU.  Device execution remains
covered by the existing operator smoke tests on the test machine.
"""
import struct
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.driver import MegaKernelLauncher, SessionPreparationError
from triton_dist.mega_kernel_ascend.models_blade.graph_cache import GraphCache
from triton_dist.mega_kernel_ascend.models_blade.runtime_artifacts import launch_plan_identity
from triton_dist.mega_triton_kernel.core.op_graph import build_opgraph_from_graph
from triton_dist.mega_kernel_ascend.models_blade import compiler as mega_compiler


def _assert_raises(exception_type, message, callback):
    try:
        callback()
    except exception_type as exc:
        assert message in str(exc), (
            f"expected {message!r} in {exception_type.__name__}: {exc}")
        return
    raise AssertionError(f"expected {exception_type.__name__} containing {message!r}")


def _builder_with(*payloads):
    builder = ModelBuilder.__new__(ModelBuilder)
    builder._op_table = {i: object() for i in range(len(payloads))}
    builder._tiling = {
        i: SimpleNamespace(packed_args=payload)
        for i, payload in enumerate(payloads)
    }
    return builder


def test_runtime_payloads_are_per_op_and_unpadded():
    packed = _builder_with(
        struct.pack("<3i", 4, 8, 2), b"\x01\x02")._pack_tiling_data()
    assert packed == [struct.pack("<3i", 4, 8, 2), b"\x01\x02"]


def test_runtime_payloads_have_no_capacity_limit():
    big = b"x" * 32768
    assert _builder_with(big)._pack_tiling_data() == [big]


def test_runtime_slot_rejects_sparse_op_ids():
    builder = _builder_with(b"x")
    builder._tiling = {1: builder._tiling[0]}
    _assert_raises(ValueError, "exactly one slot", builder._pack_tiling_data)


def test_runtime_slot_rejects_missing_tail_op():
    builder = _builder_with(b"x")
    builder._op_table[1] = object()
    _assert_raises(ValueError, "exactly one slot", builder._pack_tiling_data)


def test_launcher_forwards_tilegraph_and_packed_args():
    captured = []
    launcher = MegaKernelLauncher.__new__(MegaKernelLauncher)
    events = []
    session = SimpleNamespace(build=lambda *args: (events.append("build"), captured.append(args)))

    def create_session():
        events.append("create_session")
        return session

    launcher.create_session = create_session
    payload = [b"runtime-args", b"\x01\x02"]
    owners = (object(),)
    cached_plan = object()
    with tempfile.TemporaryDirectory() as directory:
        callback = Path(directory, "callback.so").resolve()
        callback.write_bytes(b"callback")
        identity = str(callback) + ":" + hashlib.sha256(b"callback").hexdigest()
        result = launcher.build(0, 24, 1, "kernel.o", "op.bin", str(callback),
                 kernel_type=2, tilegraph_path="tile.bin", tiling_data=payload,
                 owners=owners, num_experts=8, skip_steps=1,
                 moe_experts_per_tile=2, inactive_expert_groups=((0, 1, 2),),
                 skip_pre_dispatch_ops=(1, 2), cached_plan=cached_plan)
        assert captured == [(
            0, 24, 1, "kernel.o", "op.bin", "tile.bin", str(callback), 2, payload, [],
            owners, identity, 8, 1, 2, [(0, 1, 2)], [1, 2], cached_plan,
        )]
        assert result is session
        assert events == ["create_session", "build"]


def test_builder_reuses_session_and_rejects_changed_bindings():
    """Exercise host replay without loading a driver or initializing an NPU."""
    module = "triton_dist.mega_kernel_ascend.models_blade.model_builder"
    builder = ModelBuilder(plan_cache=GraphCache())
    x, y = torch.empty((8, 64)), torch.empty((8, 64))
    builder.make_op("abs", [x], [y])
    builder._compiled_tiling = builder._tiling_signature()
    builder._compiled_intended_block_dim = builder._intended_block_dim
    builder._megakernel_o_path = "kernel.o"
    builder._blade_kernel_type = 1
    builder._compiled_op_kernel_types = {}
    events = []
    session = SimpleNamespace(
        run=lambda stream: events.append(("run", stream)),
        synchronize=lambda: events.append("sync"),
        close=lambda: events.append("close"),
        cached_plan=lambda: "plan",
    )
    metadata = [(id(x), x.data_ptr()), (id(y), y.data_ptr())]
    stream = SimpleNamespace(device="npu:0", npu_stream=123)
    with tempfile.TemporaryDirectory() as directory:
        callback = Path(directory, "callback.so")
        callback.write_bytes(b"callback")
        try:
            with patch(module + ".torch", SimpleNamespace(device=lambda value: value)), \
                 patch(module + ".MegaKernelDriver") as driver, \
                 patch.object(builder, "_runtime_tensor_metadata", return_value=metadata):
                build = driver.return_value.launcher_cls.return_value.build
                build.return_value = session
                builder.run(callback, stream=stream)
                builder.run(callback, stream=stream, synchronize=True)
                assert build.call_count == 1
                assert events == [("run", 123), ("run", 123), "sync"]
                assert build.call_args.kwargs["owners"] == (x, y)
                metadata[0] = (id(x), x.data_ptr() + 128)
                _assert_raises(RuntimeError, "changed", lambda: builder.run(callback, stream=stream))
                builder.finalize()
                builder.finalize()
                assert events[-1] == "close" and events.count("close") == 1
                _assert_raises(RuntimeError, "closed", lambda: builder.run(callback, stream=stream))
        finally:
            builder.finalize()


def test_launcher_reports_quarantine_on_failed_build():
    launcher = MegaKernelLauncher.__new__(MegaKernelLauncher)

    # pybind maps std::invalid_argument to ValueError, not RuntimeError.
    for error_type in (RuntimeError, ValueError, TypeError, MemoryError):
        def failed_build(*args):
            raise error_type("native preparation failed")

        for quarantined in (False, True):
            session = SimpleNamespace(build=failed_build, quarantined=quarantined)
            launcher.create_session = lambda: session
            callback = SimpleNamespace(path="callback.so", identity="callback")
            with patch("triton_dist.mega_kernel_ascend.models_blade.driver.resolve_callback",
                       return_value=callback):
                try:
                    launcher.build(0, 24, 1, "kernel.o", "op.bin", callback)
                except SessionPreparationError as error:
                    assert error.quarantined is quarantined
                    assert isinstance(error.__cause__, error_type)
                else:
                    raise AssertionError("native preparation error was swallowed")


def test_builder_preserves_quarantine_when_build_returns_no_session():
    module = "triton_dist.mega_kernel_ascend.models_blade.model_builder"
    for quarantined in (False, True):
        builder = ModelBuilder()
        x, y = torch.empty((8, 64)), torch.empty((8, 64))
        builder.make_op("abs", [x], [y])
        builder._compiled_tiling = builder._tiling_signature()
        builder._compiled_intended_block_dim = builder._intended_block_dim
        builder._megakernel_o_path = "kernel.o"
        builder._blade_kernel_type = 1
        builder._compiled_op_kernel_types = {}
        stream = SimpleNamespace(device="npu:0", npu_stream=123)
        with tempfile.TemporaryDirectory() as directory:
            builder._dump_dir = directory
            callback = Path(directory, "callback.so")
            callback.write_bytes(b"callback")
            with patch(module + ".torch", SimpleNamespace(device=lambda value: value)), \
                 patch(module + ".MegaKernelDriver") as driver, \
                 patch.object(builder, "_runtime_tensor_metadata", return_value=[]):
                driver.return_value.launcher_cls.return_value.build.side_effect = (
                    SessionPreparationError("build failed", quarantined=quarantined))
                _assert_raises(SessionPreparationError, "build failed",
                               lambda: builder.run(callback, stream=stream))
            assert builder._runtime_session is None
            assert builder._session_quarantined is quarantined
            if quarantined:
                _assert_raises(RuntimeError, "completion unknown",
                               lambda: builder.run(callback, stream=stream))
                _assert_raises(RuntimeError, "completion unknown", builder.finalize)
            else:
                builder.finalize()


def test_launch_plan_identity_ignores_addresses_but_tracks_graph_and_tiling():
    builder = ModelBuilder()
    try:
        x, y = torch.empty((8, 64)), torch.empty((8, 64))
        builder.make_op("abs", [x], [y])
        graph = build_opgraph_from_graph(builder._graph)
        tiles = builder._tilegraph()
        payloads = builder._pack_tiling_data()
        original = launch_plan_identity(graph, tiles, payloads)
        for tensor in graph.tensors:
            tensor.desc.external_addr += 128
        assert launch_plan_identity(graph, tiles, payloads) == original
        assert launch_plan_identity(graph, tiles, [payloads[0] + b"x"]) != original
        graph.ops[0].outputs = []
        assert launch_plan_identity(graph, tiles, payloads) != original
    finally:
        builder.finalize()


def test_dispatch_key_tracks_linked_content_instead_of_build_directory():
    with tempfile.TemporaryDirectory() as directory, \
         patch.object(mega_compiler, "device_bitcode_identity", return_value="device-bc"):
        first, second = Path(directory, "first.bc"), Path(directory, "second.bc")
        first.write_bytes(b"same exported function")
        second.write_bytes(first.read_bytes())

        def key(path):
            return mega_compiler.dispatch_artifact_key("dispatch", "target", {
                "bisheng_options": f"-O2 -cce-link-aicore-ll-module {path}"})

        assert key(first) == key(second)
        second.write_bytes(b"changed exported function")
        assert key(first) != key(second)


def test_separate_exports_are_reused_and_frozen_misses_do_not_build():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
    package = "triton_dist.mega_kernel_ascend.models_blade"
    runtime._EXPORT_ARTIFACT_CACHE.clear()
    builders = [runtime.RuntimeModelBuilder(context=RuntimeContext({}, device="cpu"),
                                            communication=Mock()) for _ in range(2)]
    try:
        for builder in builders:
            builder.make_op("abs", [torch.empty((1, 64))], [torch.empty((1, 64))])
            builder.compile = Mock(return_value="# dispatch")
        with tempfile.TemporaryDirectory() as directory, \
             patch(package + ".model_builder.mega_target", return_value=SimpleNamespace(arch="Ascend950")), \
             patch.object(runtime, "device_bitcode_identity", return_value="device-bc"), \
             patch("triton_dist.mega_kernel_ascend.test.compile_utils.subprocess.run") as build:
            for builder in builders:
                builder.export_root = Path(directory)
            builders[0]._compile_exported()
            assert build.call_count == 2  # CMake configure + build.
            assert build.call_args.kwargs["env"]["TRITON_COMPILE_ONLY"] == "1"
            builders[1]._require_cached_dispatch = True
            builders[1]._compile_exported()
            assert build.call_count == 2
            assert builders[0].compile.call_args == builders[1].compile.call_args
            builders[1].export_options = {"abs": {"num_warps": 16}}
            _assert_raises(mega_compiler.DispatchNotPreparedError, "exports were not prepared",
                           builders[1]._compile_exported)
            assert build.call_count == 2
            # Standalone calls still configure/build on every invocation.
            for name in ("standalone_first", "standalone_second"):
                compile_exported(builders[0], directory=Path(directory, name))
            assert build.call_count == 6
    finally:
        for builder in builders:
            builder.finalize()
        runtime._EXPORT_ARTIFACT_CACHE.clear()


def test_graph_compilation_links_exports_through_pr360_options():
    from triton.backends.compiler import GPUTarget
    from triton_dist.tools.ascend_exports import DeviceFunction
    from triton_dist.mega_kernel_ascend.models_blade.exports import PrebuiltCall
    package = "triton_dist.mega_kernel_ascend.models_blade"
    builder = ModelBuilder()
    mega_compiler.clear_dispatch_artifact_cache()
    try:
        builder.make_op("abs", [torch.empty((1, 64))], [torch.empty((1, 64))])
        with tempfile.TemporaryDirectory() as directory:
            bitcode = Path(directory, "abs.bc")
            bitcode.write_bytes(b"exported abs")
            function = DeviceFunction("exported_abs", "aiv", ("u64", "u64", "i32", "i32"),
                                      (("aiv", str(bitcode)),), "Ascend950")
            compiled = SimpleNamespace(metadata_group={"kernel.npubin": "kernel.npubin"},
                                       metadata=SimpleNamespace(mix_mode="aiv"))
            options = {"bisheng_options": f"-cce-link-aicore-ll-module {bitcode}"}
            with patch(package + ".model_builder.mega_target",
                       return_value=GPUTarget("npu-mega", "Ascend950", 0)), \
                 patch(package + ".exports.load_exported_calls", return_value={0: PrebuiltCall(function)}), \
                 patch("triton_dist.tools.ascend_exports.link_options", return_value=options) as link, \
                 patch.object(mega_compiler, "device_bitcode_identity", return_value="device-bc"), \
                 patch("triton.compile", return_value=compiled) as compile_fn:
                builder.compile(export_dir=directory)
            assert link.call_args.kwargs["target"].backend == "npu"
            assert compile_fn.call_args.kwargs["options"] == options
            assert "mk_export_dir" not in compile_fn.call_args.kwargs["options"]
            assert builder._compiled_op_kernel_types == {0: 1}
    finally:
        builder.finalize()
        mega_compiler.clear_dispatch_artifact_cache()


def test_runtime_preparation_and_materialization_use_same_export_compiler():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimeModelBuilder
    package = "triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime"
    builder = RuntimeModelBuilder(context=RuntimeContext({}, device="cpu"), communication=Mock())
    try:
        with patch.object(builder, "_configure_dispatch"), \
             patch.object(builder, "_compile_exported") as compile_exports, \
             patch.object(builder, "compile") as inline_compile, \
             patch.object(builder, "compilation_report", return_value={}), \
             patch(package + ".GraphStorage") as storage:
            builder.compile_dispatch()
            storage.assert_not_called()
            builder.compile_pipeline()
            assert compile_exports.call_count == 2
            inline_compile.assert_not_called()
    finally:
        builder.close()


def main():
    tests = (
        test_runtime_payloads_are_per_op_and_unpadded,
        test_runtime_payloads_have_no_capacity_limit,
        test_runtime_slot_rejects_sparse_op_ids,
        test_runtime_slot_rejects_missing_tail_op,
        test_launcher_forwards_tilegraph_and_packed_args,
        test_builder_reuses_session_and_rejects_changed_bindings,
        test_launcher_reports_quarantine_on_failed_build,
        test_builder_preserves_quarantine_when_build_returns_no_session,
        test_launch_plan_identity_ignores_addresses_but_tracks_graph_and_tiling,
        test_dispatch_key_tracks_linked_content_instead_of_build_directory,
        test_separate_exports_are_reused_and_frozen_misses_do_not_build,
        test_graph_compilation_links_exports_through_pr360_options,
        test_runtime_preparation_and_materialization_use_same_export_compiler,
    )
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")


if __name__ == "__main__":
    main()
