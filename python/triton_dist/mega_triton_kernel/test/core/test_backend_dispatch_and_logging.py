# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-runnable unit tests for GPU/NPU backend dispatch, backend-scoped
registry isolation, MegaKernelBackend compilation, and stdlib logging contracts.
"""

import ast
import logging
from pathlib import Path
import sys
import types

import pytest
import torch

from triton_dist.mega_kernel_ascend.models_blade import compiler as blade_compiler
from triton_dist.mega_triton_kernel.backends import get_backend, resolve_device
from triton_dist.mega_triton_kernel.backends import ascend as ascend_backend_mod
from triton_dist.mega_triton_kernel.backends import ascend_op_exports as ascend_op_exports_mod
from triton_dist.mega_triton_kernel.backends.ascend import AscendBackend, register_ascend_task_overrides
from triton_dist.mega_triton_kernel.backends.cuda import CudaBackend
from triton_dist.mega_triton_kernel.core import code_generator, scheduler
from triton_dist.mega_triton_kernel.core.graph import Graph
from triton_dist.mega_triton_kernel.core.registry import registry
from triton_dist.mega_triton_kernel.core.task_base import DeviceProp, TaskBase, TaskDependency
from triton_dist.mega_triton_kernel.models.model_builder import ModelBuilder

_REPO_PYTHON_ROOT = Path(__file__).resolve().parents[3]


class _AICTask(TaskBase):
    core_type = "aic"


def _make_task(layer_id, task_id):
    return _AICTask(
        layer_id=layer_id,
        task_id=task_id,
        tile_id_or_start=0,
        num_tiles=1,
        config=None,
        dependency=[],
        io_tensors=[[torch.zeros(4, dtype=torch.float32)], [torch.zeros(4, dtype=torch.float32)]],
        extra_params={},
    )


@pytest.mark.parametrize(
    "rel_path",
    [
        "mega_triton_kernel/backends/__init__.py",
        "mega_triton_kernel/backends/base.py",
        "mega_triton_kernel/backends/cuda.py",
        "mega_triton_kernel/backends/ascend.py",
        "mega_triton_kernel/backends/ascend_op_exports.py",
        "mega_triton_kernel/core/scheduler.py",
        "mega_triton_kernel/core/code_generator.py",
        "mega_triton_kernel/core/scoreboard_layout.py",
        "mega_triton_kernel/models/model_builder.py",
        "mega_kernel_ascend/models_blade/compiler.py",
        "mega_kernel_ascend/models_blade/model_builder.py",
    ],
)
def test_library_modules_use_stdlib_logging_without_custom_logger_or_basicconfig(rel_path):
    source = (_REPO_PYTHON_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "triton_dist.logger":
            pytest.fail(f"{rel_path} must not import triton_dist.logger")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "basicConfig"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "logging"
            ):
                pytest.fail(f"library module {rel_path} must not call logging.basicConfig()")


def test_device_resolution_and_backend_selection():
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("gpu") == "cuda"
    assert resolve_device("cuda:0") == "cuda"
    assert resolve_device(torch.device("cuda:0")) == "cuda"
    assert resolve_device("npu") == "npu"
    assert resolve_device("ascend") == "npu"
    assert resolve_device("npu:3") == "npu"

    assert isinstance(get_backend("cuda"), CudaBackend)
    assert isinstance(get_backend("npu"), AscendBackend)

    with pytest.raises(ValueError, match="unsupported mega_triton_kernel device"):
        resolve_device("tpu")


def test_gpu_and_npu_registry_and_codegen_remain_isolated():
    register_ascend_task_overrides()
    from triton_dist.mega_triton_kernel.tasks.linear import (
        MLPFC1Task,
        MLPFC1TaskBuilder,
        MLPFC2Task,
        MLPFC2TaskBuilder,
    )

    # GPU defaults remain completely untouched after Ascend overrides register.
    cuda_fc1 = MLPFC1TaskBuilder.create_config(backend="cuda")
    cuda_fc2 = MLPFC2TaskBuilder.create_config(backend="cuda")
    assert (cuda_fc1.BLOCK_SIZE_M, cuda_fc1.BLOCK_SIZE_N, cuda_fc1.BLOCK_SIZE_K, cuda_fc1.NUM_STAGES) == (16, 64, 128, 6)
    assert (cuda_fc2.BLOCK_SIZE_M, cuda_fc2.BLOCK_SIZE_N, cuda_fc2.BLOCK_SIZE_K, cuda_fc2.NUM_STAGES) == (16, 64, 256, 6)

    # NPU gets Ascend-tuned tiling and distinct fc2_task_compute symbol.
    npu_fc1 = MLPFC1TaskBuilder.create_config(backend="npu")
    npu_fc2 = MLPFC2TaskBuilder.create_config(backend="npu")
    assert (npu_fc1.BLOCK_SIZE_M, npu_fc1.BLOCK_SIZE_N, npu_fc1.BLOCK_SIZE_K, npu_fc1.NUM_STAGES) == (16, 256, 256, 1)
    assert (npu_fc2.BLOCK_SIZE_M, npu_fc2.BLOCK_SIZE_N, npu_fc2.BLOCK_SIZE_K, npu_fc2.NUM_STAGES) == (16, 256, 256, 1)

    dummy_io = [[torch.zeros((16, 256), dtype=torch.bfloat16), torch.zeros((256, 256), dtype=torch.bfloat16)],
                [torch.zeros((16, 256), dtype=torch.bfloat16)]]
    fc1_task = MLPFC1Task(0, 0, 0, 1, npu_fc1, TaskDependency(), dummy_io, {})
    fc2_task = MLPFC2Task(0, 1, 0, 1, npu_fc2, TaskDependency(), dummy_io, {})

    assert "fc1_task_compute(" in registry.get_codegen(MLPFC2Task, backend="cuda")(fc2_task)
    assert "fc2_task_compute(" in registry.get_codegen(MLPFC2Task, backend="npu")(fc2_task)

    cg = code_generator.CodeGenerator()
    opts = code_generator.CodeGenOptions(num_sub_vectors=2)
    cuda_src, _ = cg.generate_code([fc1_task, fc2_task], opts, backend="cuda")
    npu_src, npu_names = cg.generate_code([fc1_task, fc2_task], opts, backend="npu")

    assert 'al.scope(core_mode="cube")' not in cuda_src
    assert 'al.scope(core_mode="cube")' in npu_src
    assert 'al.scope(core_mode="vector")' in npu_src
    assert "fc1_task_compute(" in npu_src
    assert "fc2_task_compute(" in npu_src
    assert set(npu_names.values()) == {"MLPFC1Task", "MLPFC2Task"}


def test_unified_task_context_matches_active_platform():
    from triton_dist.mega_triton_kernel.kernels import task_context as tc
    from triton_dist.utils import is_ascend

    if is_ascend():
        assert "SLOT_STRIDE" in tc.Scoreboard.wait_deps.src
        assert "DO_NOT_DCE" in tc.Scoreboard.wait_deps.src
        assert "dl.ascend.st_dev" in tc.Scoreboard.release_tile.src
        assert "task_sb_base" in tc.Scoreboard.release_tile.src
        assert not hasattr(tc.Scoreboard, "task_scoredboard_start")
        assert "high << 32" in tc.TensorDesc.data_ptr.src
        from triton.runtime.jit import JITCallable
        for agg in (tc.Scoreboard, tc.TaskBaseInfo, tc.TensorDesc):
            assert all(isinstance(attr, JITCallable) for attr in agg.hash_attrs)


def _install_mock_npu_pipeline(monkeypatch, tmp_path):
    """Stub TA device-object export and whole-kernel compilation for CPU tests."""
    register_ascend_task_overrides()
    monkeypatch.setattr(blade_compiler, "device_bitcode_identity", lambda: "fake-bc-id")
    blade_compiler.clear_dispatch_artifact_cache()
    ascend_op_exports_mod.clear_exported_op_cache()

    fake_target = ("npu-mega", "Ascend950", 0)
    registered = []
    export_compile_calls = []
    dispatch_compile_calls = []
    dispatch_library_args = []
    launch_calls = []
    hash_salt = {"value": "v1"}

    class _FakeCompiledKernel:
        def __init__(self):
            self.metadata_group = {"mega.npubin": str(tmp_path / "fake_mega.npubin")}
            self.metadata = types.SimpleNamespace(mix_mode="mix")

        def __getitem__(self, grid):
            def _runner(*args):
                launch_calls.append((grid, args))
                args[4].fill_(1)
            return _runner

    def fake_triton_compile(src, target=None, options=None):
        opts = dict(options or {})
        if opts.get("emit") == "obj":
            export_compile_calls.append((src, target, opts))
            out_dir = Path(opts["output_file"])
            out_dir.mkdir(parents=True, exist_ok=True)
            obj_path = out_dir / f"{opts['export_symbol']}.o"
            obj_path.write_bytes(b"ELF_MOCK")
            return types.SimpleNamespace(
                symbol=opts["export_symbol"],
                signature=tuple(src.signature.values()),
                object_file=obj_path,
                variants=(),
            )
        dispatch_compile_calls.append((src, target, opts))
        return _FakeCompiledKernel()

    def fake_wrap_device_function(library, core_type, arch):
        return types.SimpleNamespace(
            library=library,
            symbol=library.symbol,
            mode=core_type,
            arch=arch,
            content_hash=f"hash_{library.symbol}_{hash_salt['value']}",
        )

    orig_compile_dispatch = blade_compiler.compile_dispatch

    def spy_compile_dispatch(source, target, options, compile_fn, *, libraries=(), require_cached=False):
        dispatch_library_args.append(tuple(libraries))
        return orig_compile_dispatch(
            source,
            target,
            options,
            compile_fn,
            libraries=libraries,
            require_cached=require_cached,
        )

    monkeypatch.setattr(blade_compiler, "ensure_mega_backend_registered", lambda: registered.append(True))
    monkeypatch.setattr(blade_compiler, "mega_target", lambda: fake_target)
    monkeypatch.setattr(blade_compiler, "compile_dispatch", spy_compile_dispatch)
    monkeypatch.setattr(ascend_backend_mod.triton, "compile", fake_triton_compile)
    monkeypatch.setattr(ascend_op_exports_mod.triton, "compile", fake_triton_compile)
    monkeypatch.setattr(ascend_op_exports_mod, "_wrap_device_function", fake_wrap_device_function)
    monkeypatch.setattr(
        ascend_backend_mod,
        "enque_tasks_ascend",
        lambda num_sms, tasks, **kw: scheduler.enque_tasks_ascend(
            num_sms, tasks, device="cpu", **kw
        ),
    )
    monkeypatch.setattr(AscendBackend, "get_device_prop", lambda self: DeviceProp(NUM_SMS=4, backend="npu"))

    return types.SimpleNamespace(
        fake_target=fake_target,
        registered=registered,
        export_compile_calls=export_compile_calls,
        dispatch_compile_calls=dispatch_compile_calls,
        dispatch_library_args=dispatch_library_args,
        launch_calls=launch_calls,
        hash_salt=hash_salt,
    )


def test_model_builder_npu_compiles_via_megakernel_backend_without_global_cuda_patches(monkeypatch, tmp_path):
    # Ensure unified ModelBuilder does not install global torch.cuda monkey-patches
    # or sys.meta_path stubs.
    assert not hasattr(torch.cuda, "_ascend_patched")
    assert not any(type(f).__name__ in ("_NVMetaFinder", "_StubFinder") for f in sys.meta_path)

    from triton_dist.mega_triton_kernel.tasks.linear import MLPFC1Task, MLPFC1TaskBuilder

    env = _install_mock_npu_pipeline(monkeypatch, tmp_path)

    builder = ModelBuilder(device="npu", enable_dep_opt=False)
    builder._export_dir = tmp_path / "op_exports"
    assert builder.backend_name == "npu"
    assert builder.device_prop.backend == "npu"

    fc1_cfg = MLPFC1TaskBuilder.create_config(backend="npu")
    dummy_io = [[torch.zeros((16, 256), dtype=torch.bfloat16), torch.zeros((256, 256), dtype=torch.bfloat16)],
                [torch.zeros((16, 256), dtype=torch.bfloat16)]]
    builder.megakernel_tasks = [
        MLPFC1Task(0, 0, 0, 1, fc1_cfg, TaskDependency(), dummy_io, {}),
    ]

    src = builder.compile()
    assert "def MEGA_TRITON_KERNEL(" in src
    assert "MAX_TASK_ID" not in src
    assert "MAX_NUM_TILES_PER_OP" not in src
    assert "SCOREBOARD_DEP_STRIDE: tl.constexpr = 2" in src
    assert "ASCEND_SCOREBOARD_SLOT_STRIDE: tl.constexpr = 1" in src
    assert "dl.ascend.mk_dispatch_arm_call(" in src
    assert "_export_td_sb_mlp_fc1_" in src
    assert "scoreboard.release_tile(task_base_info, task_base_info.tile_id_or_start)" in src
    assert env.registered == [True]

    # Separate op export compilation: emit="obj", pure-scalar ABI, no Scoreboard.
    assert len(env.export_compile_calls) == 1
    exp_src, exp_target, exp_opts = env.export_compile_calls[0]
    assert exp_target.backend == "npu"
    assert exp_opts["emit"] == "obj"
    assert exp_opts["export_symbol"].startswith("td_sb_mlp_fc1_")
    assert dict(exp_src.signature) == {"io_tensors_u64": "u64", "tile_id": "i32"}
    assert "Scoreboard" not in exp_src.fn.src
    assert "al.scope(core_mode='cube')" in exp_src.fn.src or 'al.scope(core_mode="cube")' in exp_src.fn.src

    # Outer MEGA_TRITON_KERNEL compilation: 8-arg ABI, no inject_barrier_all, libraries pinned.
    assert len(env.dispatch_compile_calls) == 1
    ast_src, target_used, opts_used = env.dispatch_compile_calls[0]
    assert target_used == env.fake_target
    assert ast_src.constants == {}
    assert list(ast_src.signature.keys()) == [
        "aic_wq",
        "aiv_wq",
        "aic_counts",
        "aiv_counts",
        "scoreboard_ptr",
        "task_deps_ptr",
        "INT_PER_TASK",
        "num_active_blocks",
    ]
    assert set(ast_src.signature.keys()) == set(ascend_backend_mod._SCOREBOARD_KERNEL_SIGNATURE.keys())
    assert opts_used["disable_auto_inject_block_sync"] is True
    assert opts_used["enable_auto_bind_sub_block"] is False
    assert "inject_barrier_all" not in opts_used
    assert "bisheng_options" not in opts_used
    assert len(env.dispatch_library_args[-1]) == 1
    assert builder._megakernel_o_path == str(tmp_path / "fake_mega.npubin")
    assert builder._compiled_mix_mode == "mix"
    report = builder.compilation_report()
    assert report["whole_graph"]["dispatch_cache_hit"] is False
    assert report["whole_graph"]["use_exported_ops"] is True
    assert len(report["exported_ops"]) == 1

    # Different tensor shape / task count / tile count / op count MUST reuse
    # both exported op handles and outer MEGA_TRITON_KERNEL binary without recompiling!
    larger_io = [[torch.zeros((64, 512), dtype=torch.bfloat16), torch.zeros((512, 512), dtype=torch.bfloat16)],
                 [torch.zeros((64, 512), dtype=torch.bfloat16)]]
    builder.megakernel_tasks = [
        MLPFC1Task(0, 0, tile, 4, fc1_cfg, TaskDependency(), larger_io, {})
        for tile in range(4)
    ] + [
        MLPFC1Task(0, 1, tile, 4, fc1_cfg, TaskDependency(), larger_io, {})
        for tile in range(4)
    ]
    builder.compile()
    assert len(env.export_compile_calls) == 1
    assert len(env.dispatch_compile_calls) == 1
    assert builder.compilation_report()["whole_graph"]["dispatch_cache_hit"] is True
    assert tuple(builder.scoreboard.shape) == (8,)

    builder.run()
    assert len(env.launch_calls) == 1
    grid, runtime_args = env.launch_calls[0]
    assert grid == (builder.num_logical_blocks, 1, 1)
    assert len(runtime_args) == 8
    int_per_task, num_active_blocks = runtime_args[6:]
    assert int_per_task == builder.aic_wq_tensor.shape[2]
    assert num_active_blocks == 4
    assert torch.all(builder.scoreboard == 0)

    # Mutating ASCEND_SCOREBOARD_SLOT_STRIDE must alter generated DSL and miss cache.
    from triton_dist.mega_triton_kernel.core import scoreboard_layout
    monkeypatch.setattr(scoreboard_layout, "ASCEND_SCOREBOARD_SLOT_STRIDE", 64)
    src_strided = builder.compile()
    assert "ASCEND_SCOREBOARD_SLOT_STRIDE: tl.constexpr = 64" in src_strided
    assert len(env.dispatch_compile_calls) == 2
    assert builder.compilation_report()["whole_graph"]["dispatch_cache_hit"] is False
    blade_compiler.clear_dispatch_artifact_cache()
    ascend_op_exports_mod.clear_exported_op_cache()


def test_ascend_exported_ops_aic_aiv_isolation_and_library_invalidation(monkeypatch, tmp_path):
    from triton_dist.mega_triton_kernel.tasks.activation import SiLUMulUpTask, SiLUMulUpTaskBuilder
    from triton_dist.mega_triton_kernel.tasks.elementwise import AddTask, AddTaskBuilder
    from triton_dist.mega_triton_kernel.tasks.linear import (
        LinearTask,
        LinearTaskBuilder,
        MLPFC1Task,
        MLPFC1TaskBuilder,
        MLPFC2Task,
        MLPFC2TaskBuilder,
    )

    env = _install_mock_npu_pipeline(monkeypatch, tmp_path)
    builder = ModelBuilder(device="npu", enable_dep_opt=False)
    builder._export_dir = tmp_path / "op_exports"

    fc1_cfg = MLPFC1TaskBuilder.create_config(backend="npu")
    fc2_cfg = MLPFC2TaskBuilder.create_config(backend="npu")
    lin_cfg = LinearTaskBuilder.create_config(backend="npu")
    silu_cfg = SiLUMulUpTaskBuilder.create_config(backend="npu")
    add_cfg = AddTaskBuilder.create_config(backend="npu")

    t_in = torch.zeros((16, 256), dtype=torch.bfloat16)
    t_w = torch.zeros((256, 256), dtype=torch.bfloat16)
    t_out = torch.zeros((16, 256), dtype=torch.bfloat16)
    t_act_in = torch.zeros((16, 512), dtype=torch.bfloat16)
    t_vec = torch.zeros((256,), dtype=torch.bfloat16)

    builder.megakernel_tasks = [
        MLPFC1Task(0, 0, 0, 1, fc1_cfg, TaskDependency(), [[t_in, t_w], [t_out]], {}),
        SiLUMulUpTask(0, 1, 0, 1, silu_cfg, TaskDependency(), [[t_act_in], [t_out]], {}),
        MLPFC2Task(0, 2, 0, 1, fc2_cfg, TaskDependency(), [[t_out, t_w], [t_in]], {}),
        LinearTask(0, 3, 0, 1, lin_cfg, TaskDependency(), [[t_in, t_w], [t_out]], {}),
        AddTask(0, 4, 0, 1, add_cfg, TaskDependency(), [[t_vec, t_vec], [t_vec]], {}),
    ]

    src = builder.compile()
    assert len(env.export_compile_calls) == 5
    modes = {call.function.mode for call in builder._exported_calls.values()}
    assert modes == {"aic", "aiv"}
    for exp_src, _, exp_opts in env.export_compile_calls:
        assert "Scoreboard" not in exp_src.fn.src
        assert "inject_barrier_all" not in exp_opts
        assert dict(exp_src.signature) == {"io_tensors_u64": "u64", "tile_id": "i32"}

    assert src.count("dl.ascend.mk_dispatch_arm_call(") == 5
    assert "inject_barrier_all" not in env.dispatch_compile_calls[0][2]
    assert len(env.dispatch_library_args[-1]) == 5

    # Changing a pinned DeviceFunction's content_hash must miss compile_dispatch.
    ascend_op_exports_mod.clear_exported_op_cache()
    env.hash_salt["value"] = "v2_rebuilt"
    builder.compile()
    assert env.dispatch_compile_calls and len(env.dispatch_compile_calls) == 2
    assert builder.compilation_report()["whole_graph"]["dispatch_cache_hit"] is False

    # Conflicting tiling configs under the same task_type_id must be rejected.
    bad_cfg = MLPFC1TaskBuilder.create_config(backend="npu", BLOCK_SIZE_N=128)
    with pytest.raises(ValueError, match="conflicting export specializations"):
        ascend_op_exports_mod.export_tasks(
            [
                MLPFC1Task(0, 0, 0, 2, fc1_cfg, TaskDependency(), [[t_in, t_w], [t_out]], {}),
                MLPFC1Task(0, 0, 1, 2, bad_cfg, TaskDependency(), [[t_in, t_w], [t_out]], {}),
            ],
            target=env.fake_target,
            export_dir=tmp_path / "op_exports",
        )

    blade_compiler.clear_dispatch_artifact_cache()
    ascend_op_exports_mod.clear_exported_op_cache()


def test_ascend_inline_fallback_mode_retains_inject_barrier_all(monkeypatch, tmp_path):
    from triton_dist.mega_triton_kernel.tasks.linear import MLPFC1Task, MLPFC1TaskBuilder

    env = _install_mock_npu_pipeline(monkeypatch, tmp_path)
    builder = ModelBuilder(device="npu", enable_dep_opt=False, use_exported_ops=False)

    fc1_cfg = MLPFC1TaskBuilder.create_config(backend="npu")
    dummy_io = [[torch.zeros((16, 256), dtype=torch.bfloat16), torch.zeros((256, 256), dtype=torch.bfloat16)],
                [torch.zeros((16, 256), dtype=torch.bfloat16)]]
    builder.megakernel_tasks = [MLPFC1Task(0, 0, 0, 1, fc1_cfg, TaskDependency(), dummy_io, {})]

    src = builder.compile()
    assert env.export_compile_calls == []
    assert "mk_dispatch_arm_call" not in src
    assert "fc1_task_compute(" in src
    assert len(env.dispatch_compile_calls) == 1
    assert env.dispatch_compile_calls[0][2]["inject_barrier_all"] is True
    assert env.dispatch_library_args[-1] == ()
    assert builder.compilation_report()["exported_ops"] == {}
    assert builder.compilation_report()["whole_graph"]["use_exported_ops"] is False
    blade_compiler.clear_dispatch_artifact_cache()
    ascend_op_exports_mod.clear_exported_op_cache()


def test_gpu_cuda_paths_remain_untouched_contract():
    # Verify CUDA backend, codegen, task_context else-branch, and 6-field CUDA
    # TaskBase descriptor encoding remain intact.
    assert CudaBackend.name == "cuda"
    assert "cuda" in repr(get_backend("cuda")) or isinstance(get_backend("cuda"), CudaBackend)

    cuda_src = (_REPO_PYTHON_ROOT / "mega_triton_kernel/backends/cuda.py").read_text(encoding="utf-8")
    assert "class CudaBackend" in cuda_src

    cg_src = (_REPO_PYTHON_ROOT / "mega_triton_kernel/core/code_generator.py").read_text(encoding="utf-8")
    cg_tree = ast.parse(cg_src)
    make_cuda = next(n for n in cg_tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_mega_kernel_src")
    make_cuda_text = ast.get_source_segment(cg_src, make_cuda)
    assert "MAX_TASK_ID: tl.constexpr" in make_cuda_text
    assert "MAX_NUM_TILES_PER_OP: tl.constexpr" in make_cuda_text
    assert "NUM_SMS: tl.constexpr" in make_cuda_text
    assert "LAYER_ID_OFFSET = 1" in make_cuda_text

    tc_src = (_REPO_PYTHON_ROOT / "mega_triton_kernel/kernels/task_context.py").read_text(encoding="utf-8")
    tc_tree = ast.parse(tc_src)
    platform_ifs = [
        n for n in tc_tree.body
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "_IS_ASCEND"
    ]
    cuda_branch_text = "\n".join(
        ast.get_source_segment(tc_src, stmt)
        for if_node in platform_ifs
        for stmt in if_node.orelse
    )
    assert "class TaskBaseInfo" in cuda_branch_text
    assert "layer_id: tl.tensor" in cuda_branch_text
    assert "MAX_TASK_ID: tl.constexpr" in cuda_branch_text
    assert "def task_scoredboard_start(self, task_base_info: TaskBaseInfo):" in cuda_branch_text
    assert 'st(sb_set_base_ptr + tile_id, self.TILE_READY_SIGNAL, "gpu", "release")' in cuda_branch_text

    t = _make_task(layer_id=2, task_id=5)
    encoded = t.encoding_with_deps(3, 7)
    assert encoded[:6] == (_AICTask.get_task_type_id(), 2, 5, 0, 3, 7)


def test_scheduler_logger_is_hierarchical_and_propagates(caplog):
    assert scheduler.logger.name == scheduler.__name__
    assert scheduler.logger.propagate is True
    assert scheduler.logger.handlers == []

    tasks = [_make_task(0, 0), _make_task(0, 1)]
    with caplog.at_level(logging.INFO, logger=scheduler.__name__):
        scheduler.enque_tasks_ascend(2, tasks, device="cpu")
    assert caplog.records == []

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=scheduler.__name__):
        scheduler.enque_tasks_ascend(2, tasks, device="cpu")
    assert any(
        r.levelno == logging.DEBUG and r.name == scheduler.__name__
        for r in caplog.records
    )
    assert any("_encode_ascend_queues" in r.getMessage() for r in caplog.records)


def test_ascend_launch_preview_skips_tensor_reads_when_debug_disabled(caplog):
    assert ascend_backend_mod._LOGGER.name == ascend_backend_mod.__name__
    assert ascend_backend_mod._LOGGER.propagate is True
    assert ascend_backend_mod._LOGGER.handlers == []

    class _FailOnAccessTensor:
        def detach(self):
            raise AssertionError("tensor must not be copied to CPU when DEBUG is disabled")

        def data_ptr(self):
            raise AssertionError("tensor must not be inspected when DEBUG is disabled")

    backend = AscendBackend()
    builder = types.SimpleNamespace(
        num_logical_blocks=1,
        _max_tensor_dim=4,
        _codegen_options=code_generator.CodeGenOptions(num_sub_vectors=2),
        aic_wq_tensor=_FailOnAccessTensor(),
        aiv_wq_tensor=_FailOnAccessTensor(),
        num_aic_tasks_tensor=_FailOnAccessTensor(),
        num_aiv_tasks_tensor=_FailOnAccessTensor(),
        scoreboard=_FailOnAccessTensor(),
        task_deps_tensor=_FailOnAccessTensor(),
    )

    with caplog.at_level(logging.INFO, logger=ascend_backend_mod.__name__):
        backend._print_launch_preview(builder, {"NUM_SMS": 1}, {"multibuffer": True})
    assert caplog.records == []


def test_ascend_launch_preview_emits_debug_when_enabled(caplog):
    backend = AscendBackend()
    tasks = [_make_task(0, 0)]
    aic_wq, aiv_wq, aic_counts, aiv_counts, scoreboard, deps = scheduler.enque_tasks_ascend(
        1, tasks, num_sub_vectors=2, device="cpu"
    )
    builder = types.SimpleNamespace(
        num_logical_blocks=1,
        _max_tensor_dim=4,
        _codegen_options=code_generator.CodeGenOptions(num_sub_vectors=2),
        aic_wq_tensor=aic_wq,
        aiv_wq_tensor=aiv_wq,
        num_aic_tasks_tensor=aic_counts,
        num_aiv_tasks_tensor=aiv_counts,
        scoreboard=scoreboard,
        task_deps_tensor=deps,
        _exported_calls={
            0: types.SimpleNamespace(
                function=types.SimpleNamespace(
                    symbol="td_sb_mock_fc1_abc12345",
                    mode="aic",
                    content_hash="abcdef1234567890",
                    library=types.SimpleNamespace(object_file="/tmp/td_sb_mock_fc1.o"),
                )
            )
        },
    )

    with caplog.at_level(logging.DEBUG, logger=ascend_backend_mod.__name__):
        backend._print_launch_preview(
            builder,
            {"INT_PER_TASK": int(aic_wq.shape[2]), "num_active_blocks": 1},
            {"multibuffer": True},
        )

    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "MEGAKERNEL LAUNCH PREVIEW" in joined
    assert "aic_wq descriptor decode" in joined
    assert "task_sb_base=" in joined
    assert "1D compact tile scoreboard" in joined
    assert "exported device objects (TA .o)" in joined
    assert "td_sb_mock_fc1_abc12345" in joined
    assert all(r.levelno == logging.DEBUG for r in caplog.records)


def test_ascend_dump_dsl_src_writes_cache_dir_only_when_env_set(tmp_path, monkeypatch, caplog):
    backend = AscendBackend()
    fake_triton = types.SimpleNamespace(knobs=types.SimpleNamespace(cache=types.SimpleNamespace(dir=str(tmp_path))))
    monkeypatch.setitem(sys.modules, "triton", fake_triton)

    monkeypatch.delenv("TRITON_DIST_DEBUG", raising=False)
    backend._dump_dsl_src("print('hello')")
    assert not (tmp_path / "ascend_megakernel_dsl.py").exists()

    monkeypatch.setenv("TRITON_DIST_DEBUG", "1")
    with caplog.at_level(logging.DEBUG, logger=ascend_backend_mod.__name__):
        backend._dump_dsl_src("print('hello')")
    saved = tmp_path / "ascend_megakernel_dsl.py"
    assert saved.read_text(encoding="utf-8") == "print('hello')"
    assert any(str(saved) in r.getMessage() for r in caplog.records)
