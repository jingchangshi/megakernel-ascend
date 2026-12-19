# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_tiling_dispatch
# CONDITION: ASCEND
"""Host-side checks for the phase-one packed runtime-args ABI.

These tests intentionally do not initialize an NPU.  Device execution remains
covered by the existing operator smoke tests on the test machine.
"""
if __name__ == "__main__":
    if __package__:
        from ._memory_test_runner import run_with_timeout
    else:
        from _memory_test_runner import run_with_timeout
    run_with_timeout(__file__, 120)

import struct
import hashlib
import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.driver import MegaKernelLauncher, SessionPreparationError
from triton_dist.mega_kernel_ascend.models_blade.graph_cache import GraphCache
from triton_dist.mega_kernel_ascend.models_blade.runtime_artifacts import launch_plan_identity
from triton_dist.mega_triton_kernel.core.op_graph import build_opgraph_from_graph
from triton_dist.mega_kernel_ascend.models_blade import compiler as mega_compiler
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import PackedLayout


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

    builder = _builder_with(b"x")
    builder._tiling[0] = SimpleNamespace(
        tile_geometry={"BLOCK_M": 16}, tilecnt=2,
        contract=SimpleNamespace(packed_layout=PackedLayout(("M:i64", ":pad4", "N:u16", "flag:u8"))),
        runtime=SimpleNamespace(args={"M": 1 << 34, "N": 128, "flag": 1}))
    assert builder._dispatch_signature() == {
        0: ((("BLOCK_M", 16),), (("M", 1 << 34), ("N", 128), ("flag", 1)), 2)}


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
    manager = object()
    cached_plan = object()
    with tempfile.TemporaryDirectory() as directory:
        callback = Path(directory, "callback.so").resolve()
        callback.write_bytes(b"callback")
        identity = str(callback) + ":" + hashlib.sha256(b"callback").hexdigest()
        result = launcher.build(0, 24, 1, "kernel.o", "op.bin", str(callback),
                 kernel_type=2, tilegraph_path="tile.bin", tiling_data=payload,
                 owners=owners, num_experts=8, skip_steps=1,
                 moe_experts_per_tile=2, inactive_expert_groups=((0, 1, 2),),
                 skip_pre_dispatch_ops=(1, 2), memory_manager=manager, cached_plan=cached_plan)
        assert captured == [(
            0, 24, 1, "kernel.o", "op.bin", "tile.bin", str(callback), 2, payload, [], [],
            owners, identity, 8, 1, 2, [(0, 1, 2)], [1, 2], manager, cached_plan,
        )]
        assert result is session
        assert events == ["create_session", "build"]


def test_builder_reuses_session_and_rejects_changed_bindings():
    """Exercise host replay without loading a driver or initializing an NPU."""
    module = "triton_dist.mega_kernel_ascend.models_blade.model_builder"
    builder = ModelBuilder(plan_cache=GraphCache())
    x, y = torch.empty((8, 64)), torch.empty((8, 64))
    builder.make_op("abs", [x], [y])
    builder._compiled_dispatch = builder._dispatch_signature()
    builder._compiled_tiling = builder._tiling_signature()
    builder._compiled_intended_block_dim = builder._intended_block_dim
    builder._megakernel_o_path = "kernel.o"
    builder._blade_kernel_type = 1
    builder._compiled_op_kernel_types = (1,)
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
            with patch.dict("os.environ", {"ENABLE_PROFILE_AICORE": "0", "PROFILE_FILTER_LEVEL": "0"}), \
                 patch(module + ".torch", SimpleNamespace(device=lambda value: value)), \
                 patch(module + ".MegaKernelDriver") as driver, \
                 patch.object(builder, "_runtime_tensor_metadata", return_value=metadata):
                build = driver.return_value.launcher_cls.return_value.build
                build.return_value = session
                builder.run(callback, stream=stream)
                builder.run(callback, stream=stream, synchronize=True)
                assert build.call_count == 1
                assert events == [("run", 123), ("run", 123), "sync"]
                assert build.call_args.kwargs["owners"] == (x, y)
                assert build.call_args.kwargs["op_kernel_types"] == (1,)
                assert build.call_args.kwargs["dispatch_types"] == (0,)
                metadata[0] = (id(x), x.data_ptr() + 128)
                _assert_raises(RuntimeError, "changed", lambda: builder.run(callback, stream=stream))
                metadata[0] = (id(x), x.data_ptr())
                builder.run(callback, stream=stream)
                builder._freeze_runtime()
                with patch.object(builder, "_prepare_runtime", side_effect=AssertionError("reprepared")), \
                     patch(module + ".resolve_callback", side_effect=AssertionError("rehash")):
                    builder.run(callback, stream=stream, synchronize=True)
                assert build.call_count == 1
                for compiled_profile in (False, True):
                    builder._compiled_aicore_profile = compiled_profile
                    for replay in (builder.run, builder.run_prepared):
                        count = len(events)
                        with patch(module + ".aicore_profile_enabled", return_value=not compiled_profile):
                            _assert_raises(RuntimeError, "ENABLE_PROFILE_AICORE changed after compile()",
                                           lambda: replay(callback, stream=stream))
                        assert len(events) == count
                        with patch(module + ".aicore_profile_enabled", return_value=compiled_profile):
                            replay(callback, stream=stream)
                        assert events[count:] == [("run", 123)]
                builder._compiled_aicore_profile = False
                _assert_raises(RuntimeError, "launch configuration changed",
                               lambda: builder.run(callback, stream=stream, aicpu_block_dim=1))
                _assert_raises(RuntimeError, "launch configuration changed",
                               lambda: builder.run(callback, stream=stream, num_experts=8))
                _assert_raises(ValueError, "stream must belong",
                               lambda: builder.run(callback, stream=stream, device_id=1))
                for mutate in (
                    lambda: builder.make_op("abs", [x], [y]),
                    lambda: builder.declare_tensor(x, "changed"),
                    lambda: builder.set_configs("abs", ()),
                    lambda: builder.set_tiling_spec("abs", None),
                    lambda: builder.register_inactive_expert_group(0, 1, 2),
                    lambda: builder.configure_inactive_expert_dispatch(False),
                    builder.compile,
                ):
                    _assert_raises(RuntimeError, "runtime is frozen", mutate)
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
        builder._compiled_dispatch = builder._dispatch_signature()
        builder._compiled_tiling = builder._tiling_signature()
        builder._compiled_intended_block_dim = builder._intended_block_dim
        builder._megakernel_o_path = "kernel.o"
        builder._blade_kernel_type = 1
        builder._compiled_op_kernel_types = (1,)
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


def _export_object(path, symbol, signature, mode):
    from triton.backends.ascend.device_object import describe_object

    # ELF64 little-endian ET_REL for EM_ASCEND, as checked by TA's importer.
    path.write_bytes(b"\x7fELF\x02\x01" + bytes(10) + b"\x01\x00\x29\x10" + symbol.encode())
    return describe_object(symbol, signature, path, mode)


def test_device_function_pins_one_object_for_both_cores(tmp_path, monkeypatch):
    from triton.language.extra.cann.extension import custom_op
    from triton.language.extra.cann import extension as al
    from triton_dist.language.extra.ascend.device_export import DeviceFunction, register_mk_op

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(custom_op, "_custom_op_registry", {})
    library = _export_object(tmp_path / "helper.o", "helper", (), "mix")
    data = library.object_file.read_bytes()
    fn = DeviceFunction(library, "mix", "Ascend950")
    library.object_file.write_bytes(data + b"replacement")
    replacement = DeviceFunction(library, "mix", "Ascend950")
    assert fn.content_hash == hashlib.sha256(data).hexdigest()
    assert replacement.content_hash != fn.content_hash
    ops = [custom_op._custom_op_registry[name] for name in register_mk_op(fn)]
    assert [(op.core, op.symbol) for op in ops] == [
        (al.CORE.CUBE, "helper_mix_aic"), (al.CORE.VECTOR, "helper_mix_aiv")]
    assert ops[0].object_file == ops[1].object_file
    assert ops[0].object_file.read_bytes() == data
    assert not any(hasattr(op, "bitcode") for op in ops)

    cube = _export_object(tmp_path / "cube.o", "cube", (), "aic")
    _assert_raises(ValueError, "expected ('aiv',)", lambda: DeviceFunction(cube, "aiv", "Ascend950"))


def test_runtime_uses_shared_operator_directory():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    builders = [runtime.RuntimeModelBuilder(context=RuntimeContext({}, device="cpu"),
                                            communication=Mock()) for _ in range(2)]
    try:
        with tempfile.TemporaryDirectory() as directory:
            for builder in builders:
                builder.make_op("abs", [torch.empty((1, 64))], [torch.empty((1, 64))])
                builder.export_root = Path(directory)
                builder.compile_ops = Mock()
                builder.compile = Mock(return_value="# dispatch")
            builders[1]._require_cached_dispatch = True
            for builder in builders:
                builder._compile_exported()
                builder.compile_ops.assert_called_once_with(Path(directory, "ops"), options={})
                builder.compile.assert_called_once_with()

            builders[0].export_root = None
            temp_root = Path(directory, "temp")
            temp_root.mkdir()
            temp_link = Path(directory, "temp-link")
            temp_link.symlink_to(temp_root, target_is_directory=True)
            with patch.object(tempfile, "tempdir", str(temp_link)):
                builders[0]._compile_exported()
            ops = builders[0].compile_ops.call_args.args[0]
            assert ops.is_relative_to(temp_root.resolve())
            assert (ops.parent / "caller.py").is_file()
    finally:
        for builder in builders:
            builder.finalize()


def test_graph_compilation_binds_custom_calls():
    from triton.backends.compiler import GPUTarget
    package = "triton_dist.mega_kernel_ascend.models_blade"
    builder = ModelBuilder()
    mega_compiler.clear_dispatch_artifact_cache()
    try:
        builder.make_op("abs", [torch.empty((1, 64))], [torch.empty((1, 64))])
        matrix = torch.empty((64, 64), dtype=torch.bfloat16)
        builder.make_matmul(matrix, torch.empty_like(matrix), torch.empty_like(matrix))
        with tempfile.TemporaryDirectory() as directory:
            def export(source, *, target, options):
                assert options["emit"] == "obj"
                assert options["output_file"] == directory
                core = "aiv" if source.name.startswith("abs_") else "aic"
                return _export_object(Path(directory, source.name + ".o"), options["export_symbol"],
                                      tuple(source.signature.values()), core)

            compiled = SimpleNamespace(metadata_group={"kernel.npubin": "kernel.npubin"},
                                       metadata=SimpleNamespace(mix_mode="mix"))
            with patch(package + ".model_builder.mega_target",
                       return_value=GPUTarget("npu-mega", "Ascend950", 0)), \
                 patch.object(mega_compiler, "device_bitcode_identity", return_value="device-bc"):
                with patch("triton.compile", side_effect=export) as export_fn:
                    builder.compile_ops(directory)
                    assert export_fn.called
                with patch("triton.compile", return_value=compiled) as compile_fn:
                    source = builder.compile()
            assert "mk_dispatch_arm_call" in source
            assert compile_fn.call_args.kwargs["options"] == {
                "disable_auto_inject_block_sync": True, "debug": True,
            }
            assert "mk_export_dir" not in compile_fn.call_args.kwargs["options"]
            assert builder._compiled_op_kernel_types == (1, 0)
    finally:
        builder.finalize()
        mega_compiler.clear_dispatch_artifact_cache()


def test_inline_aliases_compile_with_their_compute_execution_types():
    from triton.backends.compiler import GPUTarget
    from triton_dist.mega_kernel_ascend.core.registry import registry
    from triton_dist.mega_kernel_ascend.models_blade import model_builder

    aliases = {
        "qkv_proj": "matmul_colmajor", "o_proj": "matmul_colmajor",
        "mlp_fc1": "matmul_colmajor", "mlp_fc2": "matmul_colmajor",
        "Matmul": "Matmul", "matmulA5": "Matmul",
        "swiglu_group_quant_grouped": "swiglu_group_quant",
    }
    builder = ModelBuilder()
    mega_compiler.clear_dispatch_artifact_cache()
    try:
        for entry in (builder.make_qkv_proj, builder.make_o_proj,
                      builder.make_fc1, builder.make_fc2):
            entry(torch.empty((8, 64)), torch.empty((64, 64)), torch.empty((8, 64)))
        for name in ("Matmul", "matmulA5"):
            builder.make_op(name, [torch.empty((8, 64)), torch.empty((64, 64))],
                            [torch.empty((8, 64))])
        builder.make_swiglu_group_quant(
            torch.empty((8, 128), dtype=torch.bfloat16),
            torch.empty((8, 64), dtype=torch.uint8),
            torch.empty((8, 2), dtype=torch.uint8),
            torch.empty((8, 64), dtype=torch.bfloat16),
            group_list=torch.empty((2,), dtype=torch.int64),
            expert_depend=torch.empty((2,), dtype=torch.int64),
            expert=torch.empty((2,), dtype=torch.int64))
        expected = []
        for _, task in sorted(builder._op_table.items()):
            canonical = aliases[task.op_type]
            assert registry.get_compute(task.op_type) is registry.get_compute(canonical)
            expected.append(model_builder._op_kernel_type(canonical))
        compiled = SimpleNamespace(metadata_group={"kernel.npubin": "kernel.npubin"},
                                   metadata=SimpleNamespace(mix_mode="mix"))
        with patch.dict("os.environ", {"TRITON_ASCEND_EXPORT_DIR": ""}), \
             patch.object(model_builder, "mega_target", return_value=GPUTarget("npu-mega", "Ascend950", 0)), \
             patch.object(mega_compiler, "device_bitcode_identity", return_value="device-bc"), \
             patch("triton.compile", return_value=compiled) as compile_fn:
            builder.compile()
        compile_fn.assert_called_once()
        assert builder._compiled_op_kernel_types == tuple(expected)
        assert set(expected) == {0, 1}  # No fallback to the whole kernel's MIX type.
    finally:
        builder.finalize()
        mega_compiler.clear_dispatch_artifact_cache()


def test_missing_inline_execution_type_fails_before_compilation():
    from triton.backends.compiler import GPUTarget
    from triton_dist.mega_kernel_ascend.models_blade import model_builder

    builder = ModelBuilder()
    try:
        with patch.object(model_builder, "_op_kernel_type", return_value=None), \
             patch.object(model_builder, "mega_target", return_value=GPUTarget("npu-mega", "Ascend950", 0)), \
             patch.dict("os.environ", {"TRITON_ASCEND_EXPORT_DIR": ""}), \
             patch("triton.compile") as compile_fn:
            builder.make_qkv_proj(torch.empty((8, 64)), torch.empty((64, 64)), torch.empty((8, 64)))
            _assert_raises(ValueError, "execution_mode=None", builder.compile)
        compile_fn.assert_not_called()
    finally:
        builder.finalize()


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
             patch.object(builder, "prepare", return_value={
                 "pools": {"ShmemPersistent": 0, "ShmemRecyclable": 0}}) as prepare, \
             patch.object(builder, "_prepare_session") as session, \
             patch.object(torch, "npu", SimpleNamespace(synchronize=Mock()), create=True):
            builder.compile_dispatch()
            prepare.assert_not_called()
            session.assert_not_called()
            builder.compile_pipeline()
            session.assert_called_once_with()
            assert compile_exports.call_count == 2
            inline_compile.assert_not_called()
    finally:
        builder.close()


def test_glm_skip_callback_with_planned_capture():
    from triton_dist.mega_kernel_ascend.test.models.test_glm5_2_grouped_matmul import GroupedMatmulModelTests

    # Keep the model's callback regression on this Host suite's CI entry point.
    GroupedMatmulModelTests(
        "test_compile_pipeline_selects_skip_callback_for_td_fused_expert_chain").debug()


def test_tile_optimization_supports_external_and_planned():
    for policy, optimize in (("external", True), ("planned", True)):
        builder = ModelBuilder(memory_policy=policy, optimize_tile_graph=optimize)
        try:
            x, hidden, output = (torch.empty((1, 64)) for _ in range(3))
            builder.make_op("abs", [x], [hidden])
            builder.make_op("abs", [hidden], [output])
            graph = builder._tilegraph()
            assert {node.op_id for node in graph.nodes if node.op_id != 65535} == {0, 1}
            assert graph.edges
        finally:
            builder.finalize()


def test_automatic_inline_fusion_preserves_compile_options():
    from triton.backends.compiler import GPUTarget
    from triton_dist.mega_kernel_ascend.core.registry import registry
    from triton_dist.mega_kernel_ascend.models_blade.tasks import dynamic_mx_quant, norm  # noqa: F401

    package = "triton_dist.mega_kernel_ascend.models_blade"
    builder = ModelBuilder(memory_policy="planned", enable_static_fusion=True)
    mega_compiler.clear_dispatch_artifact_cache()
    try:
        for kind in ("add", "add_rms_norm", "dynamic_mx_quant", "ascendc_add"):
            assert registry.get_op_mapping(kind).static_fusion
        assert not registry.get_op_mapping("dynamic_mx_quant_3d").static_fusion
        x, rhs, hidden, normalized, added = (torch.empty((4, 64), dtype=torch.bfloat16) for _ in range(5))
        gamma = torch.empty((64,), dtype=torch.bfloat16)
        rstd = torch.empty((4, 1), dtype=torch.float32)
        quantized = torch.empty((4, 64), dtype=torch.float8_e4m3fn)
        scales = torch.empty((4, 1, 2), dtype=torch.uint8)
        builder.make_add(x, rhs, hidden)
        builder.make_add_rms_norm(hidden, rhs, gamma, normalized, added, rstd)
        builder.make_dynamic_mx_quant(normalized, quantized, scales)
        program = builder._execution_program()
        assert len(program._op_table) == 1
        assert tuple(task.op_type for task in program._op_table[0].fusion.tasks) == (
            "add", "add_rms_norm", "dynamic_mx_quant")
        compiled = SimpleNamespace(metadata_group={"kernel.npubin": "kernel.npubin"},
                                   metadata=SimpleNamespace(mix_mode="aiv"))
        with patch(package + ".model_builder.mega_target", return_value=GPUTarget("npu-mega", "Ascend950", 0)), \
             patch(package + ".model_builder.compile_fusion_groups", return_value=({}, (), {"inline_groups": 1})), \
             patch.object(mega_compiler, "device_bitcode_identity", return_value="device-bc"), \
             patch("triton.compile", return_value=compiled) as compile_fn:
            builder.compile()
        assert program._op_table[0].is_mix is False
        assert builder._compiled_op_kernel_types == (1,)
        assert compile_fn.call_args.kwargs["options"]["num_stages"] == 1
        assert compile_fn.call_args.kwargs["options"]["enable_fp_fusion"] is False
        assert builder._pack_tiling_data() == [program._op_table[0].fusion.payload]
        assert builder._compiled_dispatch == {0: ((), (), program._op_table[0].fusion.schedule.workers)}
        _assert_raises(ValueError, "incompatible compiler options", lambda:
                       mega_compiler.inline_fusion_options(program._op_table, registry, {}, {"num_stages": 2}))
    finally:
        builder.finalize()
        mega_compiler.clear_dispatch_artifact_cache()


def test_fused_dispatch_types_follow_native_entries():
    from triton_dist.mega_kernel_ascend.core.code_generator import make_mega_kernel_src

    builder = ModelBuilder(memory_policy="planned")
    try:
        x, rhs = (torch.empty((4, 64)) for _ in range(2))
        value = x
        for index in range(4):
            output = builder.intermediate(f"dispatch_{index}", like=x)
            builder.make_add(value, rhs, output)
            value = output
        builder.fuse_ops((0, 1))
        builder.fuse_ops((2, 3))
        program = builder._execution_program()
        capture_ids = tuple(builder._op_table)
        mapping = dict(program._registration_to_execution)
        entries = {0: ("td_mk_fused_first", "vector"),
                   1: ("td_mk_fused_second", "vector")}
        program.refresh_dispatch_types(entries)
        types = [task.dispatch_type for _, task in sorted(program._op_table.items())]
        assert types == [0, 1]
        assert [op.attrs.items["dispatch_type"][1] for op in program._graph.export().ops] == types
        source = make_mega_kernel_src(program._op_table, entries)
        assert "if dispatch_type == 0:" in source and "elif dispatch_type == 1:" in source
        assert "_td_mk_fused_first(" in source and "_td_mk_fused_second(" in source
        program.refresh_dispatch_types(entries)
        assert [task.dispatch_type for _, task in sorted(program._op_table.items())] == types
        assert tuple(builder._op_table) == capture_ids
        assert program._registration_to_execution == mapping
    finally:
        builder.finalize()


def test_runtime_launch_without_host_rendezvous():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimeModelBuilder, RuntimePlan

    assert not RuntimePlan().static_fusion
    assert RuntimePlan(fusion_groups=((0, 1),)).fusion_groups == ((0, 1),)
    _assert_raises(ValueError, "static_fusion=False",
                   lambda: RuntimePlan(static_fusion=True, fusion_groups=((0, 1),)))
    with tempfile.TemporaryDirectory() as directory:
        callback = Path(directory, "libdefault_callback.so").resolve()
        callback.write_bytes(b"callback")
        builder = RuntimeModelBuilder(context=RuntimeContext({}, device="cpu"), communication=Mock(),
                                      world_size=2, runtime_plan=RuntimePlan(callback=str(callback)))
        try:
            assert not builder._enable_static_fusion
            builder._callback_metadata = {}
            session = Mock()
            order = []

            def prepare(*args, **kwargs):
                order.append("prepare")
                builder._runtime_session = session
                builder._prepared_run = ()

            fake_torch = SimpleNamespace(npu=SimpleNamespace(
                synchronize=Mock(side_effect=lambda device: order.append("capture_wait"))))
            raw = SimpleNamespace(_npu_getCurrentRawStream=Mock(return_value=123))
            with patch.object(builder, "_configure_dispatch"), \
                 patch.object(builder, "_compile_exported"), \
                 patch.object(builder, "prepare", return_value={"pools": {"ShmemPersistent": 0, "ShmemRecyclable": 0}}), \
                 patch.object(builder, "_prepare_runtime", side_effect=prepare) as prepared, \
                 patch("triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime.torch", fake_torch), \
                 patch.dict(sys.modules, {"torch_npu._C": raw}), \
                 patch.object(builder, "run", side_effect=AssertionError("generic run")), \
                 patch.object(builder, "run_prepared", side_effect=AssertionError("launch checks")), \
                 patch.dict(os.environ, GLM52_TRACE_REPLAY="1", PROFILE_FILTER_LEVEL="", ENABLE_PROFILE_AICORE="0"):
                builder.compile_pipeline()
                assert order == ["prepare", "capture_wait"]
                session.run.assert_not_called()
                builder.run_pipeline()
                builder.run_pipeline()
                session.synchronize.assert_not_called()
                builder.run_pipeline(synchronize=True)
            builder.communication.barrier.assert_not_called()
            prepared.assert_called_once_with(str(callback), None, 2, 0,
                                             num_experts=0, skip_steps=0,
                                             moe_experts_per_tile=1, inactive_expert_groups=())
            assert session.run.call_args_list == [call(123)] * 3
            session.synchronize.assert_called_once_with()
            fake_torch.npu.synchronize.assert_called_once_with(builder.context.device)
        finally:
            builder.close()


def test_model_pipeline_replays_without_preparing_or_resolving_again():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    module = "triton_dist.mega_kernel_ascend.models_blade"
    communication = Mock()
    builder = runtime.RuntimeModelBuilder(context=RuntimeContext({}, device="cpu"),
                                          communication=communication, world_size=2)
    x, y = torch.ones((8, 64)), torch.empty((8, 64))
    builder.make_op("abs", [x], [y])
    builder._compiled = True
    builder._compiled_tiling = builder._tiling_signature()
    builder._compiled_intended_block_dim = builder._intended_block_dim
    builder._megakernel_o_path = "kernel.o"
    builder._blade_kernel_type = 1
    builder._compiled_op_kernel_types = (1,)
    builder._callback_metadata = {}
    memory = SimpleNamespace(native=Mock(), owners=(x, y), device_id=0, close=Mock())
    builder._prepared_memory = memory
    builder._prepared_structure = builder._session_structure()
    session = SimpleNamespace(run=Mock(side_effect=lambda stream: y.copy_(x.abs())), close=Mock())
    stream = SimpleNamespace(device="npu:0", npu_stream=123)
    fake_torch = SimpleNamespace(device=lambda value: value,
                                 npu=SimpleNamespace(current_stream=lambda device: stream))
    try:
        with tempfile.TemporaryDirectory() as directory:
            callback = Path(directory, "libdefault_callback.so")
            callback.write_bytes(b"callback")
            builder.runtime_plan = runtime.RuntimePlan(callback=str(callback))
            with patch(module + ".model_builder.torch", fake_torch), \
                 patch(module + ".model_builder.MegaKernelDriver") as driver, \
                 patch.dict(sys.modules, {"torch_npu._C": SimpleNamespace(_npu_getCurrentRawStream=lambda device: 123)}), \
                 patch.dict(os.environ, GLM52_TRACE_REPLAY="0", PROFILE_FILTER_LEVEL="", ENABLE_PROFILE_AICORE="0"), \
                 patch.object(builder, "_runtime_tensor_metadata", return_value=[]) as metadata:
                driver.return_value.launcher_cls.return_value.build.return_value = session
                builder._prepare_session()
                session.run.assert_not_called()
                with patch.object(builder, "_prepare_runtime", side_effect=AssertionError("reprepared")), \
                     patch.object(builder, "_check_prepared_launch", side_effect=AssertionError("launch checked")), \
                     patch.object(builder, "resolve", side_effect=AssertionError("resolved again")), \
                     patch(module + ".model_builder.resolve_callback", side_effect=AssertionError("rehash")):
                    builder.run_pipeline()
                    x.fill_(-7)
                    builder.run_pipeline()
                    torch.testing.assert_close(y, torch.full_like(y, 7))
                assert session.run.call_count == 2
                assert metadata.call_count == 1
                communication.barrier.assert_not_called()
                _assert_raises(ValueError, "prepared session",
                               lambda: builder.run_pipeline(device_id=1))
                assert session.run.call_count == 2
        builder.close()
        session.close.assert_called_once()
        memory.close.assert_called_once()
        _assert_raises(RuntimeError, "closed", builder.run_pipeline)
    finally:
        builder.close()


def test_model_cache_replay_updates_metadata_and_keeps_pool_identity():
    from dataclasses import replace
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
        ForwardBatchInfo, graph_cache_key,
    )
    from triton_dist.mega_kernel_ascend.test.models.test_glm5_2_golden_pipeline import _ReplayInputs
    ids, positions = torch.tensor([1]), torch.tensor([49])
    pool = torch.zeros((4, 128, 1, 656), dtype=torch.uint8)
    info = ForwardBatchInfo(
        batch_size=1, num_tokens=1, num_blocks=4, mask_type=1, k_cache=[pool],
        q_seq_len=torch.tensor([1], dtype=torch.int32),
        kv_seq_len=torch.tensor([50], dtype=torch.int32),
        slot_mapping=torch.tensor([[49]]), block_tables=torch.tensor([[0, 1, 2, 3]]),
        mla_cos_cache=torch.zeros((1, 64)), mla_sin_cache=torch.zeros((1, 64)))
    key = graph_cache_key(ids, info)
    replay = _ReplayInputs()
    invalidate = Mock()
    replay.prepare(ids, positions, info, invalidate=invalidate)
    fresh = replace(info, q_seq_len=torch.tensor([1], dtype=torch.int32),
                    kv_seq_len=torch.tensor([129], dtype=torch.int32),
                    slot_mapping=torch.tensor([[256]]), block_tables=torch.tensor([[2, 0, 1, 3]]),
                    mla_cos_cache=torch.ones((1, 64)), mla_sin_cache=torch.ones((1, 64)))
    assert graph_cache_key(ids, fresh) == key  # Length growth/cross-page updates are data.
    fixed_ids, fixed_positions, staged = replay.prepare(
        torch.tensor([2]), torch.tensor([128]), fresh, invalidate=invalidate)
    assert fixed_ids is ids and fixed_positions is positions
    invalidate.assert_not_called()
    assert ids.item() == 2 and positions.item() == 128
    assert staged.k_cache[0] is pool and pool.count_nonzero().item() == 0
    for name in ("kv_seq_len", "slot_mapping", "block_tables", "mla_cos_cache", "mla_sin_cache"):
        torch.testing.assert_close(getattr(staged, name), getattr(fresh, name))
    for changes in ({"batch_size": 2}, {"num_blocks": 8}, {"mask_type": 0}):
        assert graph_cache_key(ids, replace(info, **changes)) != key
    assert graph_cache_key(torch.ones(2, dtype=torch.int64), info) != key
    other_pool = replace(fresh, k_cache=[torch.full_like(pool, 3)])
    assert graph_cache_key(ids, other_pool) == key
    _, _, rebuilt = replay.prepare(ids, positions, other_pool, invalidate=invalidate)
    invalidate.assert_called_once()
    assert rebuilt is other_pool
    changed_layout = replace(other_pool, block_tables=torch.zeros((1, 3), dtype=torch.int64))
    _, _, rebuilt = replay.prepare(ids, positions, changed_layout, invalidate=invalidate)
    assert invalidate.call_count == 2 and rebuilt is changed_layout
    assert pool.count_nonzero().item() == 0


def test_target_forward_reuses_fixed_buffers_and_recaptures_after_invalidation():
    from dataclasses import replace
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime

    model = runtime.Glm52Runtime.__new__(runtime.Glm52Runtime)
    model._mtp_only = False
    model._disable_communication = False
    model.args = SimpleNamespace(tp_size=2, hidden_size=2)
    model.ep_size = 1
    model.context = SimpleNamespace(device=torch.device("cpu"), outputs={})
    model.cache = runtime.ModelCache()
    model.communication = Mock()
    model.last_outputs, model.last_builder = {}, None
    builders = []

    def capture(builder, ids, info, **kwargs):
        logits = torch.empty((ids.numel(), 1))
        model.context.outputs = {"logits": logits}
        builder.run_pipeline.side_effect = lambda **launch: logits.copy_(ids[:, None])
        return object(), logits

    def make_builder():
        builder = Mock(resolve=lambda value: value)
        builders.append(builder)
        return builder

    model._builder = make_builder
    model._capture_forward = capture
    ids, positions = torch.tensor([1]), torch.tensor([7])
    pool = torch.zeros(8)
    info = runtime.ForwardBatchInfo(num_tokens=1, num_blocks=1, k_cache=[pool],
                                    kv_seq_len=torch.tensor([8], dtype=torch.int32))
    try:
        model.state = SimpleNamespace(length=7)
        model.prepare_forward_graph(ids, positions, info=info)
        prepared = next(iter(model.cache.entries.values()))
        builders[0].compile_pipeline.assert_called_once()
        builders[0].run_pipeline.assert_not_called()
        assert model.last_builder is None and model.state.length == 7
        assert pool.count_nonzero().item() == 0
        first = model.forward(ids, positions, info=info)
        entry = next(iter(model.cache.entries.values()))
        assert entry is prepared
        del prepared
        ids.fill_(3)
        positions.fill_(8)
        info.kv_seq_len.fill_(9)
        second = model.forward(ids, positions, info=info)
        assert second is first and len(builders) == 1
        assert next(iter(model.cache.entries.values())) is entry
        assert entry.builder is builders[0]
        assert first.item() == 3 and info.kv_seq_len.item() == 9
        assert builders[0].run_pipeline.call_count == 2
        builders[0].update_external_addrs.assert_not_called()
        model.forward(torch.tensor([4]), torch.tensor([9]), info=replace(info, num_blocks=2))
        assert len(builders) == 2
        other_pool = torch.full_like(pool, 5)
        model.clear_target_graph_cache()
        model.forward(torch.tensor([6]), torch.tensor([10]), info=replace(info, k_cache=[other_pool]))
        assert len(builders) == 3 and pool.count_nonzero().item() == 0
        assert other_pool.tolist() == [5] * 8
        builders[0].close.assert_not_called()  # The local entry still owns this Session.
        del entry
        builders[0].close.assert_called_once()
        builders[0].update_external_addrs.assert_not_called()
        assert model.communication.mock_calls == []
        model.state = SimpleNamespace(batch=lambda _: info, length=0)
        automatic = model.forward(torch.tensor([8]), torch.tensor([11]))
        assert model.forward(torch.tensor([9]), torch.tensor([12])) is automatic
        assert automatic.item() == 9 and model.state.length == 2
        assert len(builders) == 4
    finally:
        model.cache.clear()


def test_mtp_forward_reuses_fixed_buffers_and_recaptures_after_invalidation():
    from dataclasses import replace
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.modules.glm5_2_mtp_graph import (
        Glm52MTPGraphRunner,
    )

    model = SimpleNamespace(context=SimpleNamespace(device=torch.device("cpu"), outputs={}),
                            args=SimpleNamespace(tp_size=8), _disable_communication=False,
                            communication=Mock(),
                            mtp_args=SimpleNamespace(num_nextn_predict_layers=1, hidden_size=2))
    model._validate_mtp_inputs = runtime.Glm52Runtime._validate_mtp_inputs.__get__(model)
    builders, captured = [], []

    def make_builder():
        builder = Mock(resolve=lambda value: value)
        builders.append(builder)
        return builder

    def capture(builder, infos, ids, positions, hidden, sample, steps, **kwargs):
        captured.append((infos, ids, positions, hidden, sample))
        final = torch.empty_like(hidden)
        draft = torch.zeros((steps, sample.numel()), dtype=torch.int32)
        result = SimpleNamespace(final_hidden_states=final, final_positions=positions,
                                 first_topk_indices=None, step_logits=None)
        builder.run_pipeline.side_effect = lambda **launch: final.copy_(hidden + ids[:, None])
        return object(), object(), result, draft, sample

    model._builder = make_builder
    runner = Glm52MTPGraphRunner(runtime=model)
    runner._capture = capture
    model._mtp_runner = runner
    model._mtp_indices = {}
    model._mtp_sample_indices = runtime.Glm52Runtime._mtp_sample_indices.__get__(model)
    model.prepare_mtp_sequence = runtime.Glm52Runtime.prepare_mtp_sequence.__get__(model)
    pool = torch.zeros(8)
    info = runtime.ForwardBatchInfo(num_tokens=1, num_blocks=1, k_cache=[pool],
                                    kv_seq_len=torch.tensor([8], dtype=torch.int32),
                                    index_rope_positions=torch.tensor([7]))
    later = replace(info, kv_seq_len=torch.tensor([9], dtype=torch.int32),
                    index_rope_positions=torch.tensor([8]))
    hidden, sample = torch.ones((1, 2), dtype=torch.bfloat16), torch.tensor([0])
    try:
        mtp_ids, mtp_positions = torch.tensor([1]), torch.tensor([7])
        sample = model._mtp_sample_indices(mtp_ids)
        assert model._mtp_sample_indices(mtp_ids) is sample
        model.prepare_mtp_sequence(info, mtp_ids, mtp_positions, hidden, sample, 2,
                                   next_batch_infos=[later])
        builders[0].compile_pipeline.assert_called_once()
        builders[0].run_pipeline.assert_not_called()
        assert len(builders) == 1 and pool.count_nonzero().item() == 0
        first = runner(info, mtp_ids, mtp_positions, hidden, sample, 2,
                       next_batch_infos=[later])
        assert len(builders) == 1 and len(captured) == 1
        builders[0].compile_pipeline.assert_called_once()
        info.kv_seq_len.fill_(10)
        later.kv_seq_len.fill_(11)
        later.index_rope_positions.fill_(10)
        mtp_ids.fill_(3)
        mtp_positions.fill_(9)
        hidden.mul_(5)
        second = runner(info, mtp_ids, mtp_positions, hidden, sample, 2,
                        next_batch_infos=[later])
        assert first is second and len(builders) == 1
        torch.testing.assert_close(second.final_hidden_states, torch.full_like(hidden, 8))
        assert captured[0][0][0].kv_seq_len.item() == 10
        assert captured[0][0][1].kv_seq_len.item() == 11
        assert captured[0][0][1].index_rope_positions.item() == 10
        assert pool.count_nonzero().item() == 0
        runner(info, mtp_ids, mtp_positions, hidden, sample, 1)
        runner(info, mtp_ids, mtp_positions, hidden, sample, 2,
               next_batch_infos=[later], return_step_logits=True)
        assert len(builders) == 3
        runner.clear()
        builders[0].close.assert_called_once()
        new_later = replace(later, num_blocks=2, k_cache=[torch.ones_like(pool)])
        third = runner(info, mtp_ids, mtp_positions, hidden, sample, 2,
                       next_batch_infos=[new_later])
        assert len(builders) == 4
        assert third is not first and captured[-1][0][1] is new_later
        assert model.communication.mock_calls == []
    finally:
        runner.clear()


def test_model_close_keeps_storage_when_session_completion_is_unknown():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext

    communication = Mock()
    builder = runtime.RuntimeModelBuilder(context=RuntimeContext({}, device="cpu"),
                                          communication=communication)
    memory = Mock()
    builder._prepared_memory = memory
    builder._runtime_session = Mock()
    builder._runtime_session.close.side_effect = RuntimeError("completion unknown")
    try:
        _assert_raises(RuntimeError, "completion unknown", builder.close)
        memory.close.assert_not_called()
        communication.quarantine.assert_called_once()
        assert builder._session_quarantined
        assert builder._prepared_memory is memory
        _assert_raises(RuntimeError, "closed", builder.run_pipeline)
        builder._runtime_session.run.assert_not_called()
    finally:
        builder._session_quarantined = False
        builder._runtime_session.close.side_effect = None
        builder.close()


def test_model_cache_retires_session_on_final_graph_reference():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import GraphEntry, ModelCache

    cache = ModelCache(1)
    first_builder, second_builder = Mock(), Mock()
    first = GraphEntry(first_builder, {"logits": torch.ones(1)}, owners=(object(),))
    second = GraphEntry(second_builder, {})
    cache.put("first", first)
    cache.put("second", second)
    assert cache.get("first") is None
    first_builder.close.assert_not_called()
    cache.clear()
    second_builder.close.assert_not_called()
    del first
    first_builder.close.assert_called_once()
    del second
    second_builder.close.assert_called_once()


def test_runtime_shutdown_drains_retained_evicted_graph_before_heap():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime

    model = runtime.Glm52Runtime.__new__(runtime.Glm52Runtime)
    model.cache, model.mtp_cache = runtime.ModelCache(1), runtime.ModelCache()
    events = []
    builder = Mock()
    builder.close.side_effect = lambda: events.append("session_drained")
    held = runtime.GraphEntry(builder, {}, owners=(torch.ones(1),))
    model.cache.put("old", held)
    model.cache.put("new", runtime.GraphEntry(Mock(), {}))
    model._mtp_runner = model._mtp_phase_runner = None
    model.clear_graph_cache = Mock()
    model.context = SimpleNamespace(outputs={}, retained_outputs=[], scratch={}, bound={}, weights={})
    model.launch_plan_cache = Mock()
    model.communication = Mock()
    model.communication.close.side_effect = lambda: events.append("heap_closed")
    model.close()
    assert events == ["session_drained", "heap_closed"]
    assert held.builder is None and held.owners == ()
    del held
    builder.close.assert_called_once()


def test_pipeline_prepared_session_counts_first_replay_without_fake_launch():
    from triton_dist.mega_kernel_ascend.test.models.test_glm5_2_golden_pipeline import _LaunchHistory

    graph = Mock()
    report = dict(graph_id=11, aic_context=12, aic_stream=13,
                  host_staging=14, context_uploads=1, callback_uploads=1, device_graphs=1)
    graph.runtime_report.return_value = report
    graph.compilation_report.return_value = {}
    history = _LaunchHistory("td", 0, Path("unused"))
    key = ("target", (1,))
    assert history.prepared(key, graph)["graph_id"] == 11
    assert history.events == []
    with patch("builtins.print"):
        history.record(1, "decode", key, graph)
    assert len(history.events) == 1 and history.events[0]["cache_reused"]
    graph.runtime_report.return_value = dict(report, aic_context=15)
    _assert_raises(AssertionError, "cached graph/Session changed",
                   lambda: history.record(2, "decode", key, graph))
    assert len(history.events) == 1


def test_pipeline_watchdog_uses_common_completion_boundary():
    from triton_dist.mega_kernel_ascend.test.models.test_glm5_2_golden_pipeline import _device_timed_call

    for enabled, events_supported in ((True, True), (True, False), (False, True)):
        for rank in (None, 0):
            order = []
            npu = SimpleNamespace(synchronize=lambda: order.append("complete"))
            if events_supported:
                begin, end = Mock(), Mock()
                begin.record.side_effect = lambda: order.append("begin")
                end.record.side_effect = lambda: order.append("end")
                begin.elapsed_time.return_value = 5.0
                npu.Event = Mock(side_effect=(begin, end))
            value = object()

            def submit():
                order.append("submit")
                return value

            with patch("builtins.print", side_effect=lambda *a, **kw: order.append("watchdog_end")):
                result, elapsed, source = _device_timed_call(
                    SimpleNamespace(npu=npu), submit, enabled=enabled, trace_rank=rank)
            expected = (["begin", "submit", "end", "complete"]
                        if enabled and events_supported else ["submit", "complete"])
            assert order == expected + (["watchdog_end"] if rank is not None else [])
            assert result is value
            assert (source == "npu_event" and elapsed == 0.005) if enabled and events_supported else (
                source == "host_fallback" if enabled else source is None and elapsed is None)
    npu = SimpleNamespace(synchronize=Mock(side_effect=RuntimeError("completion failed")))
    with patch("builtins.print") as output:
        _assert_raises(RuntimeError, "completion failed", lambda: _device_timed_call(
            SimpleNamespace(npu=npu), lambda: None, enabled=False, trace_rank=0))
    output.assert_not_called()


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
        test_runtime_uses_shared_operator_directory,
        test_graph_compilation_binds_custom_calls,
        test_inline_aliases_compile_with_their_compute_execution_types,
        test_missing_inline_execution_type_fails_before_compilation,
        test_runtime_preparation_and_materialization_use_same_export_compiler,
        test_glm_skip_callback_with_planned_capture,
        test_tile_optimization_supports_external_and_planned,
        test_automatic_inline_fusion_preserves_compile_options,
        test_fused_dispatch_types_follow_native_entries,
        test_runtime_launch_without_host_rendezvous,


        test_model_pipeline_replays_without_preparing_or_resolving_again,
        test_model_cache_replay_updates_metadata_and_keeps_pool_identity,
        test_target_forward_reuses_fixed_buffers_and_recaptures_after_invalidation,
        test_mtp_forward_reuses_fixed_buffers_and_recaptures_after_invalidation,
        test_model_close_keeps_storage_when_session_completion_is_unknown,
        test_model_cache_retires_session_on_final_graph_reference,
        test_runtime_shutdown_drains_retained_evicted_graph_before_heap,
        test_pipeline_prepared_session_counts_first_replay_without_fake_launch,
        test_pipeline_watchdog_uses_common_completion_boundary,
    )
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")


if __name__ == "__main__":
    main()
