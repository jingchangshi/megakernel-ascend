# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES= python3 -m unittest python/triton_dist/mega_kernel_ascend/test/host/test_blade_layering_and_parity.py -v
"""Architecture layering gate and host graph byte-parity tests for models_blade."""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

MODELS_BLADE_ROOT = (
    Path(__file__).resolve().parents[2] / "models_blade"
)

# Only the three explicitly mandated legacy environment-variable fallback keys
# are permitted in core engine modules.
_ALLOWED_LEGACY_ENV_STRINGS = frozenset({
    "GLM52_SHMEM_BYTES",
    "GLM52_PLANNED_SHMEM_BYTES",
    "GLM52_TRACE_REPLAY",
})

_FORBIDDEN_MODEL_TOKENS = (
    "glm5_2",
    "glm52",
    "glm5.2",
    "models_blade.models",
    "mla_kc",
    "mla_vc",
    "kv_b_proj",
)


def _iter_core_python_files() -> list[Path]:
    """Return every .py file under models_blade/ excluding models/ and caches."""
    files: list[Path] = []
    for path in sorted(MODELS_BLADE_ROOT.rglob("*.py")):
        rel = path.relative_to(MODELS_BLADE_ROOT)
        if "models" in rel.parts or "__pycache__" in rel.parts:
            continue
        files.append(path)
    return files


def _resolve_import_from(file_path: Path, node: ast.ImportFrom) -> str:
    rel = file_path.relative_to(MODELS_BLADE_ROOT)
    parts = list(rel.parts[:-1]) if rel.name == "__init__.py" else list(rel.parts[:-1])
    if node.level > 0:
        # Level 1 = current package, level 2 = parent, etc.
        up = node.level - 1
        if up <= len(parts):
            base = ["models_blade", *parts[:len(parts) - up]]
        else:
            base = []
        if node.module:
            base.append(node.module)
        return ".".join(base)
    return node.module or ""


class BladeLayeringAndParityTests(unittest.TestCase):
    def test_zero_reverse_dependencies_and_model_hardcoding(self):
        core_files = _iter_core_python_files()
        rel_set = {str(p.relative_to(MODELS_BLADE_ROOT)) for p in core_files}
        for expected in (
            "tensor_meta.py",
            "inactive_experts.py",
            "weights/__init__.py",
            "weights/layouts.py",
            "weights/binding_context.py",
            "tiling/packed_fp4.py",
            "providers/__init__.py",
            "providers/builder.py",
            "providers/contracts.py",
            "providers/routed_builder.py",
            "engine/__init__.py",
            "engine/session.py",
            "engine/cache.py",
            "engine/distributed_shmem.py",
            "engine/visualize.py",
            "ir/__init__.py",
            "ir/symbolic.py",
            "ir/types.py",
            "ir/ops.py",
            "ir/graph.py",
            "ir/verifier.py",
            "frontend/__init__.py",
            "frontend/manifest.py",
            "frontend/registry.py",
            "frontend/fx_tracer.py",
            "passes/__init__.py",
            "passes/parallel_partition.py",
            "passes/quant_builders.py",
            "passes/quant_specialization.py",
            "passes/provider_selection.py",
            "passes/pipeline.py",
            "backend/__init__.py",
            "backend/emitter.py",
            "backend/runner.py",
        ):
            self.assertIn(expected, rel_set, f"missing expected core module: {expected}")

        import_violations: list[str] = []
        string_violations: list[str] = []

        for path in core_files:
            rel = str(path.relative_to(MODELS_BLADE_ROOT))
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        target = alias.name
                        if ("models_blade.models" in target
                                or "glm5_2" in target.lower()
                                or "glm52" in target.lower()):
                            import_violations.append(f"{rel}:{node.lineno}: import {target}")
                elif isinstance(node, ast.ImportFrom):
                    resolved = _resolve_import_from(path, node)
                    imported_names = [a.name for a in node.names]
                    candidates = [resolved, *(f"{resolved}.{n}" if resolved else n for n in imported_names)]
                    for cand in candidates:
                        low = cand.lower()
                        if (low == "models_blade.models"
                                or low.startswith("models_blade.models.")
                                or "glm5_2" in low
                                or "glm52" in low):
                            import_violations.append(
                                f"{rel}:{node.lineno}: from {resolved} import {', '.join(imported_names)}"
                            )
                            break
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    val = node.value
                    if val in _ALLOWED_LEGACY_ENV_STRINGS:
                        continue
                    low = val.lower()
                    for token in _FORBIDDEN_MODEL_TOKENS:
                        if token in low:
                            string_violations.append(
                                f"{rel}:{node.lineno}: forbidden token {token!r} in {val!r}"
                            )
                            break

        self.assertEqual(import_violations, [], "reverse imports found:\n" + "\n".join(import_violations))
        self.assertEqual(string_violations, [], "hardcoded model strings found:\n" + "\n".join(string_violations))

    def test_setup_py_packages_include_new_core_subpackages(self):
        setup_py = MODELS_BLADE_ROOT.parents[2] / "setup.py"
        text = setup_py.read_text(encoding="utf-8")
        for pkg in (
            "triton_dist/mega_kernel_ascend/models_blade/weights",
            "triton_dist/mega_kernel_ascend/models_blade/providers",
            "triton_dist/mega_kernel_ascend/models_blade/engine",
            "triton_dist/mega_kernel_ascend/models_blade/ir",
            "triton_dist/mega_kernel_ascend/models_blade/frontend",
            "triton_dist/mega_kernel_ascend/models_blade/passes",
            "triton_dist/mega_kernel_ascend/models_blade/backend",
        ):
            self.assertIn(f'"{pkg}"', text, f"setup.py missing wheel package entry: {pkg}")

    def test_weight_deriver_hook_and_source_release(self):
        from triton_dist.mega_kernel_ascend.models_blade.tensor_meta import ParameterSpec
        from triton_dist.mega_kernel_ascend.models_blade.weights import (
            RuntimeContext,
            convert_parameter,
            deriver_source_consumers,
            get_weight_deriver,
            register_weight_deriver,
        )

        def _derive_half(weights, spec):
            src_key = spec.name.rsplit(".", 1)[0] + ".packed.weight"
            raw = weights[src_key]
            half = raw.shape[0] // 2
            out = raw[:half] if spec.layout == "test_half_a" else raw[half:]
            return out, src_key

        register_weight_deriver(
            "test_half_a", _derive_half, source_consumers=("test_half_a", "test_half_b"),
        )
        register_weight_deriver(
            "test_half_b", _derive_half, source_consumers=("test_half_a", "test_half_b"),
        )
        self.assertIs(get_weight_deriver("test_half_a"), _derive_half)
        self.assertEqual(
            deriver_source_consumers("test_half_a"), frozenset({"test_half_a", "test_half_b"}),
        )

        src = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
        weights = {"layer0.packed.weight": src.clone()}
        spec_a = ParameterSpec("layer0.part_a", (2, 4), torch.bfloat16, layout="test_half_a")
        spec_b = ParameterSpec("layer0.part_b", (2, 4), torch.bfloat16, layout="test_half_b")

        val_a, src_key = convert_parameter(dict(weights), spec_a, device="cpu")
        self.assertEqual(src_key, "layer0.packed.weight")
        self.assertTrue(torch.equal(val_a, src[:2]))

        ctx = RuntimeContext(weights, device="cpu")
        bound_a = ctx.parameter(spec_a)
        self.assertTrue(torch.equal(bound_a, src[:2]))
        # Source stays alive until the second sibling layout is bound.
        self.assertIn("layer0.packed.weight", ctx.weights)
        bound_b = ctx.parameter(spec_b)
        self.assertTrue(torch.equal(bound_b, src[2:]))
        self.assertNotIn("layer0.packed.weight", ctx.weights)

        # Ensure GLM5.2 mla_kc / mla_vc derivers are registered through the hook.
        import triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.weight_layout  # noqa: F401

        self.assertIsNotNone(get_weight_deriver("mla_kc"))
        self.assertIsNotNone(get_weight_deriver("mla_vc"))
        self.assertEqual(deriver_source_consumers("mla_kc"), frozenset({"mla_kc", "mla_vc"}))

    def test_explicit_context_without_contextvar(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import current_context
        from triton_dist.mega_kernel_ascend.models_blade.providers import BladeGraphBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tensor_meta import ShapeTensor, tensor
        from triton_dist.mega_kernel_ascend.models_blade.weights import ShapeOnlyContext, parameter

        self.assertIsNone(current_context())
        ctx = ShapeOnlyContext()
        builder = BladeGraphBuilder(auto_declare=False, context=ctx)
        self.addCleanup(builder.finalize)
        x = tensor((4, 64), torch.bfloat16, name="x", ctx=ctx)
        w = parameter("norm.weight", (64,), torch.bfloat16, ctx=ctx)
        y = builder.make_rms_norm(x, w, 1e-6)
        self.assertIsInstance(y, ShapeTensor)
        self.assertEqual(y.shape, (4, 64))
        self.assertIn("norm.weight", ctx.parameters)
        self.assertIsNone(current_context())

    def test_env_var_generalization_and_fallback(self):
        from triton_dist.mega_kernel_ascend.models_blade.engine.distributed_shmem import (
            SymmetricMemory,
            _env_int,
        )
        from triton_dist.mega_kernel_ascend.models_blade.engine.session import _trace_replay_enabled

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MK_PLANNED_SHMEM_BYTES", None)
            os.environ.pop("GLM52_PLANNED_SHMEM_BYTES", None)
            os.environ.pop("MK_SHMEM_BYTES", None)
            os.environ.pop("GLM52_SHMEM_BYTES", None)
            os.environ.pop("MK_TRACE_REPLAY", None)
            os.environ.pop("GLM52_TRACE_REPLAY", None)

            sym_default = SymmetricMemory(0, 1, "cpu")
            self.assertEqual(sym_default.store_namespace, "mk")
            self.assertEqual(sym_default.heap_bytes, 256 * 1024 * 1024)

            sym_custom = SymmetricMemory(0, 1, "cpu", store_namespace="custom_ns")
            self.assertEqual(sym_custom.store_namespace, "custom_ns")
            self.assertFalse(_trace_replay_enabled())

        with patch.dict(os.environ, {
            "GLM52_PLANNED_SHMEM_BYTES": str(1024),
            "GLM52_SHMEM_BYTES": str(4096),
            "GLM52_TRACE_REPLAY": "1",
        }):
            os.environ.pop("MK_PLANNED_SHMEM_BYTES", None)
            os.environ.pop("MK_SHMEM_BYTES", None)
            os.environ.pop("MK_TRACE_REPLAY", None)
            self.assertEqual(SymmetricMemory(0, 1, "cpu").heap_bytes, 1024)
            self.assertEqual(_env_int("MK_SHMEM_BYTES", "GLM52_SHMEM_BYTES", 0), 4096)
            self.assertTrue(_trace_replay_enabled())

        with patch.dict(os.environ, {
            "MK_PLANNED_SHMEM_BYTES": str(2048),
            "GLM52_PLANNED_SHMEM_BYTES": str(1024),
            "MK_SHMEM_BYTES": str(8192),
            "GLM52_SHMEM_BYTES": str(4096),
            "MK_TRACE_REPLAY": "0",
            "GLM52_TRACE_REPLAY": "1",
        }):
            self.assertEqual(SymmetricMemory(0, 1, "cpu").heap_bytes, 2048)
            self.assertEqual(_env_int("MK_SHMEM_BYTES", "GLM52_SHMEM_BYTES", 0), 8192)
            self.assertFalse(_trace_replay_enabled())

    def test_glm5_2_backward_compat_shims(self):
        from triton_dist.mega_kernel_ascend.models_blade.engine import (
            CompiledSessionBuilder,
            GraphEntry,
            ModelCache,
            RuntimePlan,
            SymmetricMemory,
            _ReplayPlan,
            dump_model_visualizations as core_dump_viz,
            tiling_report_json as core_tiling_json,
        )
        from triton_dist.mega_kernel_ascend.models_blade.inactive_experts import (
            has_independent_moe_tiles as core_has_indep,
            validate_inactive_expert_ops as core_validate_inactive,
        )
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            context as glm_context,
            graph_builder as glm_gb,
            inactive_experts as glm_ie,
            runtime as glm_rt,
            runtime_adapters as glm_ra,
            symmetric_memory as glm_sm,
            tiling as glm_tiling,
            visualize as glm_viz,
        )
        from triton_dist.mega_kernel_ascend.models_blade.providers import (
            ASCENDC_DEBUG_BACKENDS,
            BladeGraphBuilder,
            MOE_UB_COMPONENTS,
            RuntimeProviderBuilder,
            routed,
        )
        from triton_dist.mega_kernel_ascend.models_blade.tensor_meta import (
            ParameterSpec,
            ShapeTensor,
            rows,
            tensor,
        )
        from triton_dist.mega_kernel_ascend.models_blade.tiling.packed_fp4 import (
            PackedFp4GroupedMatmulGateupSwigluW4a8Spec,
            PackedFp4GroupedMatmulUbSpec,
            PackedFp4GroupedMatmulW4a8Spec,
            _PackedW4A8Spec,
        )
        from triton_dist.mega_kernel_ascend.models_blade.weights import (
            RuntimeContext as CoreRuntimeContext,
            ShapeOnlyContext as CoreShapeOnlyContext,
        )

        self.assertIs(glm_gb.ReferenceModelBuilder, BladeGraphBuilder)
        self.assertIs(glm_gb.ShapeTensor, ShapeTensor)
        self.assertIs(glm_gb.tensor, tensor)
        self.assertIs(glm_gb.rows, rows)
        self.assertIs(glm_context.ParameterSpec, ParameterSpec)
        self.assertTrue(issubclass(glm_context.ShapeOnlyContext, CoreShapeOnlyContext))
        self.assertTrue(issubclass(glm_context.RuntimeContext, CoreRuntimeContext))
        self.assertTrue(issubclass(glm_context.RuntimeContext, glm_context.ShapeOnlyContext))
        self.assertIs(glm_ra.RuntimeProviderBuilder, RuntimeProviderBuilder)
        self.assertIs(glm_ra.ASCENDC_DEBUG_BACKENDS, ASCENDC_DEBUG_BACKENDS)
        self.assertIs(glm_ra.MOE_UB_COMPONENTS, MOE_UB_COMPONENTS)
        self.assertIs(glm_ra.routed, routed)
        self.assertIs(glm_ie.has_independent_moe_tiles, core_has_indep)
        self.assertIs(glm_ie.validate_inactive_expert_ops, core_validate_inactive)
        self.assertIs(glm_rt.RuntimePlan, RuntimePlan)
        self.assertTrue(issubclass(glm_rt.RuntimeModelBuilder, CompiledSessionBuilder))
        self.assertIs(glm_rt._ReplayPlan, _ReplayPlan)
        self.assertIs(glm_rt.GraphEntry, GraphEntry)
        self.assertIs(glm_rt.ModelCache, ModelCache)
        self.assertIs(glm_sm.SymmetricMemory, SymmetricMemory)
        self.assertIs(glm_viz.tiling_report_json, core_tiling_json)
        self.assertEqual(
            inspect.signature(core_dump_viz).parameters["stem"].default, "model",
        )
        self.assertEqual(
            inspect.signature(glm_viz.dump_model_visualizations).parameters["stem"].default, "glm5_2",
        )
        self.assertIs(glm_tiling._PackedW4A8Spec, _PackedW4A8Spec)
        self.assertIs(glm_tiling.Glm52GroupedMatmulUbSpec, PackedFp4GroupedMatmulUbSpec)
        self.assertIs(glm_tiling.Glm52GroupedMatmulW4a8Spec, PackedFp4GroupedMatmulW4a8Spec)
        self.assertIs(
            glm_tiling.Glm52GroupedMatmulGateupSwigluW4a8Spec,
            PackedFp4GroupedMatmulGateupSwigluW4a8Spec,
        )

    def test_new_blade_builder_and_legacy_glm5_2_graph_byte_parity(self):
        from triton_dist.mega_kernel_ascend.models_blade import tensor_meta
        from triton_dist.mega_kernel_ascend.models_blade.engine.visualize import tiling_report_json
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.glm5_2_model import (
            Glm52GraphModel,
            ModelArgsGLM5,
            _make_batch,
            build_glm5_2_graph,
        )
        from triton_dist.mega_kernel_ascend.models_blade.providers import BladeGraphBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tensor_meta import tensor
        from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
        from triton_dist.mega_kernel_ascend.models_blade.weights import ShapeOnlyContext

        args = ModelArgsGLM5(num_hidden_layers=4)
        tokens = 8
        hardware = "950"
        base_ptr = tensor_meta._NEXT_PTR

        # Legacy path (start from identical synthetic pointer base so serialized
        # external_addr fields in OpGraph bytes match deterministically).
        with patch.object(tensor_meta, "_NEXT_PTR", base_ptr):
            old_builder, old_logits = build_glm5_2_graph(
                args, tokens=tokens, hardware=hardware, prune=True, run_attention=True,
            )
            self.addCleanup(old_builder.finalize)
            old_bytes = old_builder.build_opgraph()

        # New core path: BladeGraphBuilder + ShapeOnlyContext (no ambient ContextVar)
        with patch.object(tensor_meta, "_NEXT_PTR", base_ptr):
            new_ctx = ShapeOnlyContext()
            new_builder = BladeGraphBuilder(
                auto_declare=False,
                hardware=HardwareProfile.pinned(hardware),
                tiling_options=TilingOptions(prune=True),
                context=new_ctx,
            )
            self.addCleanup(new_builder.finalize)
            input_ids = tensor((tokens,), torch.int32, name="input_ids", ctx=new_ctx)
            model = Glm52GraphModel(new_builder, args, run_attention=True)
            new_logits = model.forward(_make_batch(args, tokens), input_ids)
            new_bytes = new_builder.build_opgraph()

        self.assertEqual(new_logits.shape, old_logits.shape)
        self.assertEqual(new_logits.dtype, old_logits.dtype)

        # 1. Exact _op_table operator sequence parity
        old_ops = [(op_id, task.op_type) for op_id, task in sorted(old_builder._op_table.items())]
        new_ops = [(op_id, task.op_type) for op_id, task in sorted(new_builder._op_table.items())]
        self.assertGreater(len(old_ops), 0)
        self.assertEqual(new_ops, old_ops)

        # 2. Exact tiling_report_json parity (packed_args, tilecnt, tile_geometry)
        old_tiling = tiling_report_json(old_builder)
        new_tiling = tiling_report_json(new_builder)
        self.assertEqual(new_tiling["op_count"], old_tiling["op_count"])
        self.assertEqual(len(new_tiling["decisions"]), len(old_tiling["decisions"]))
        for new_dec, old_dec in zip(new_tiling["decisions"], old_tiling["decisions"], strict=True):
            self.assertEqual(new_dec["op_id"], old_dec["op_id"])
            self.assertEqual(new_dec["op_type"], old_dec["op_type"])
            self.assertEqual(new_dec["packed_args"], old_dec["packed_args"])
            self.assertEqual(new_dec["tilecnt"], old_dec["tilecnt"])
            self.assertEqual(new_dec["tile_geometry"], old_dec["tile_geometry"])

        # 3. Byte-for-byte OpGraph serialization parity
        self.assertGreater(len(old_bytes), 0)
        self.assertEqual(new_bytes, old_bytes)


if __name__ == "__main__":
    unittest.main()
