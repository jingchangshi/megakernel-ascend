# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host architecture, DAG, MRO, and signature ratchets for ModelBuilder op_builders."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.op_builders import (
    ALL_LEAF_MIXINS,
    _checks,
    _verify_disjoint_mixins,
)

MODELS_BLADE_ROOT = Path(__file__).resolve().parents[2] / "models_blade"
MODEL_BUILDER_PATH = MODELS_BLADE_ROOT / "model_builder.py"
OP_BUILDERS_ROOT = MODELS_BLADE_ROOT / "op_builders"

EXPECTED_MOVED_METHODS = frozenset({
    # common (9)
    "make_op",
    "build_lm_head",
    "make_flash_decode",
    "make_qkv_pack_flash_attn",
    "make_flash_attn",
    "make_qk_norm_rope_update_kvcache",
    "make_qkv_pack_qk_norm_rope_split_v",
    "make_barrier_all_intra_node",
    "make_prefetch",
    # td/elementwise (10)
    "make_add",
    "make_shared_for_add",
    "make_add_1d",
    "make_equal_scalar_1d",
    "make_abs",
    "make_zeros_like",
    "make_concat_d",
    "make_select_v2",
    "make_cumsum",
    "make_arg_max_v2",
    # td/index_gather_scatter (5)
    "make_gather_v2",
    "make_index",
    "make_index_3d",
    "make_scatter_update",
    "make_scatter_update_scalar",
    # td/norm_rope (6)
    "make_rms_norm",
    "make_add_rms_norm",
    "make_layer_norm_v4",
    "make_rms_norm_rope_scatter",
    "make_indexer_rope",
    "make_rms_norm_dynamic_mxfp8",
    # td/quant_act (6)
    "make_dynamic_quant_v2",
    "make_dynamic_mx_quant",
    "make_dynamic_mx_quant_3d",
    "make_silu_mul_up",
    "make_swiglu",
    "make_swiglu_group_quant",
    # td/matmul (19)
    "make_matmul",
    "make_matmul_colmajor",
    "make_linear",
    "_make_fc",
    "make_fc1",
    "make_fc2",
    "make_qkv_proj",
    "make_o_proj",
    "make_matmul_lmhead",
    "make_matmul_f32_bf16",
    "make_matmul_mxfp8",
    "make_matmul_mxfp8_colmajor",
    "make_matmul_transpose",
    "make_matmul_rope",
    "make_batchmatmul",
    "make_grouped_matmul_w4a8",
    "make_grouped_matmul_w4a8_swiglu_quant",
    "make_grouped_matmul_finalize_ub_w4a8",
    "make_grouped_matmul_gateup_swiglu_ub_w4a8",
    # td/moe (6)
    "make_compact_active_experts",
    "make_moe_gating_topk",
    "make_moe_init_routing",
    "make_moe_init_routing_v3",
    "make_moe_sort_expertidx_and_token_count",
    "make_moe_finalize_routing_v2",
    # td/attention (3)
    "make_quant_lightning_indexer",
    "make_kv_quant_sparse_flash_attention_cube",
    "make_kv_quant_sparse_flash_attention",
    # td/collective (3)
    "make_all_gather",
    "make_allreduce",
    "_make_external_allreduce",
    # ascendc/elementwise (7)
    "make_ascendc_add",
    "make_ascendc_abs",
    "make_ascendc_equal",
    "make_ascendc_zeros_like",
    "make_ascendc_select_v2",
    "make_ascendc_concat_d",
    "make_ascendc_arg_max_v2",
    # ascendc/index_gather_scatter (5)
    "make_ascendc_gather_v2",
    "make_ascendc_index",
    "make_ascendc_index_3d",
    "make_ascendc_scatter_update",
    "make_ascendc_scatter_update_scalar",
    # ascendc/norm_quant_act (10)
    "make_ascendc_add_rms_norm",
    "make_ascendc_rms_norm",
    "make_ascendc_layer_norm_v4_a5",
    "make_ascendc_dynamic_quant_v2",
    "make_ascendc_dynamic_mx_quant",
    "make_ascendc_rms_norm_dynamic_mxfp8",
    "make_ascendc_rms_norm_rope_scatter",
    "make_ascendc_swiglu_forward_2d",
    "make_ascendc_swiglu_group_quant",
    "make_ascendc_indexer_rope",
    # ascendc/matmul (10)
    "make_ascendc_matmul_mxfp8",
    "_ascendc_mm2",
    "make_ascendc_matmul",
    "make_ascendc_matmul_lmhead",
    "make_ascendc_matmul_f32_bf16",
    "make_ascendc_matmul_mxfp8_colmajor",
    "make_ascendc_matmul_transpose",
    "make_ascendc_grouped_matmul_down",
    "make_ascendc_grouped_matmul_gateup_swiglu_quant",
    "make_ascendc_matmul_rope",
    # ascendc/attention (2)
    "make_ascendc_kv_quant_sparse_flash_attention",
    "make_ascendc_quant_lightning_indexer",
    # ascendc/moe_collective (9)
    "make_ascendc_moe_gating_topk",
    "make_ascendc_moe_sort_expertidx_and_token_count",
    "make_ascendc_moe_init_routing_v3",
    "make_ascendc_moe_finalize_routing_v2",
    "make_ascendc_all_gather",
    "make_ascendc_all_reduce",
    "make_ascendc_moe_metadata_exchange",
    "make_ascendc_moe_dispatch",
    "make_ascendc_moe_combine",
})

UNSUPPORTED_STUB_METHODS = frozenset({
    "make_flash_decode",
    "make_qkv_pack_flash_attn",
    "make_flash_attn",
    "make_qk_norm_rope_update_kvcache",
    "make_qkv_pack_qk_norm_rope_split_v",
    "make_barrier_all_intra_node",
    "make_prefetch",
})

CORE_HOOK_METHODS = frozenset({
    "_default_matmul_wire_name",
    "_claim_comm_workspace",
    "_ascendc_tiling",
    "_unsupported",
})


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _iter_runtime_imports(tree: ast.AST):
    """Yield every runtime ast.Import / ast.ImportFrom, skipping TYPE_CHECKING blocks."""
    stack = [tree]
    while stack:
        current = stack.pop()
        if isinstance(current, ast.If) and _is_type_checking_guard(current):
            stack.extend(current.orelse)
            continue
        if isinstance(current, (ast.Import, ast.ImportFrom)):
            yield current
            continue
        stack.extend(ast.iter_child_nodes(current))


def _module_name_for(path: Path) -> str:
    rel = path.relative_to(MODELS_BLADE_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(["models_blade", *parts])


def _resolve_import_target(
    current_module: str,
    is_pkg: bool,
    imp: ast.Import | ast.ImportFrom,
) -> list[str]:
    targets = []
    if isinstance(imp, ast.Import):
        for alias in imp.names:
            targets.append(alias.name)
        return targets

    if imp.level == 0:
        base = imp.module or ""
        targets.append(base)
        for alias in imp.names:
            if alias.name != "*":
                targets.append(f"{base}.{alias.name}" if base else alias.name)
        return targets

    pkg_parts = current_module.split(".") if is_pkg else current_module.split(".")[:-1]
    up = imp.level - 1
    if up > len(pkg_parts):
        return []
    anchor = pkg_parts[: len(pkg_parts) - up]
    base_parts = anchor + (imp.module.split(".") if imp.module else [])
    base = ".".join(base_parts)
    if imp.module and base:
        targets.append(base)
    for alias in imp.names:
        if alias.name != "*":
            targets.append(f"{base}.{alias.name}" if base else alias.name)
    return targets


def _tarjan_sccs(graph: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for nxt in sorted(graph.get(node, ())):
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])

        if lowlink[node] == indices[node]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            sccs.append(comp)

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return sccs


class ModelBuilderArchitectureTests(unittest.TestCase):
    def test_op_builders_strictly_lower_triangular_and_acyclic(self):
        prefix = "triton_dist.mega_kernel_ascend."
        py_files = sorted(OP_BUILDERS_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 18)

        # Build runtime import graph covering op_builders + model_builder core
        # and verify op_builders has zero upward imports or cycles.
        forbidden_targets = (
            "models_blade.model_builder",
            "models_blade.op_registry",
            "models_blade.tasks",
            "models_blade.compiler",
            "models_blade.driver",
            "triton",
        )
        known_modules: dict[str, Path] = {}
        for path in [MODEL_BUILDER_PATH, *py_files]:
            known_modules[_module_name_for(path)] = path

        graph: dict[str, set[str]] = {mod: set() for mod in known_modules}

        for mod, path in known_modules.items():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            is_pkg = path.name == "__init__.py"
            is_op_builder = mod.startswith("models_blade.op_builders")

            for imp in _iter_runtime_imports(tree):
                raw_targets = _resolve_import_target(mod, is_pkg, imp)
                for target in raw_targets:
                    normalized = (
                        target[len(prefix):] if target.startswith(prefix) else target
                    )
                    if is_op_builder:
                        for forbidden in forbidden_targets:
                            if normalized == forbidden or normalized.startswith(
                                forbidden + "."
                            ):
                                self.fail(
                                    f"Upward/runtime-forbidden import in {path.name}: "
                                    f"{mod} -> {target}"
                                )
                    if normalized in graph:
                        graph[mod].add(normalized)

            if is_op_builder:
                for fn in ast.walk(tree):
                    if isinstance(fn, ast.FunctionDef):
                        for imp in _iter_runtime_imports(fn):
                            if isinstance(imp, ast.ImportFrom) and imp.level > 0:
                                self.fail(
                                    f"Deferred relative import in {path.name}:{fn.name} "
                                    f"(level={imp.level}, module={imp.module!r})"
                                )

        for mod, deps in graph.items():
            self.assertNotIn(mod, deps, f"Self-import detected in {mod}")
        cyclic = [scc for scc in _tarjan_sccs(graph) if len(scc) > 1]
        self.assertEqual(cyclic, [], f"Dependency cycle(s) detected: {cyclic}")

    def test_leaf_mixins_disjoint_and_reject_duplicates(self):
        self.assertEqual(len(ALL_LEAF_MIXINS), 15)
        _verify_disjoint_mixins(ALL_LEAF_MIXINS)

        core_methods = {
            name
            for name, value in ModelBuilder.__dict__.items()
            if not (name.startswith("__") and name.endswith("__"))
            and callable(value)
        }
        mixin_methods: set[str] = set()
        for mixin in ALL_LEAF_MIXINS:
            for name, value in mixin.__dict__.items():
                if name.startswith("__") and name.endswith("__"):
                    continue
                if callable(value):
                    self.assertNotIn(
                        name,
                        core_methods,
                        f"Method {name!r} defined in both ModelBuilder core and {mixin.__name__}",
                    )
                    mixin_methods.add(name)

        self.assertEqual(mixin_methods, EXPECTED_MOVED_METHODS)
        self.assertTrue(CORE_HOOK_METHODS <= core_methods)

        # Negative case: duplicate method across mixins must be rejected.
        class _MixinA:
            def make_duplicate(self):
                return 1

        class _MixinB:
            def make_duplicate(self):
                return 2

        with self.assertRaisesRegex(TypeError, "duplicate op-builder method"):
            _verify_disjoint_mixins((_MixinA, _MixinB))

    def test_model_builder_core_ratchets_and_signature_fidelity(self):
        source = MODEL_BUILDER_PATH.read_text(encoding="utf-8")
        line_count = len(source.splitlines())
        self.assertLessEqual(
            line_count,
            3100,
            f"model_builder.py grew past watermark ({line_count} > 3100 lines)",
        )

        tree = ast.parse(source, filename=str(MODEL_BUILDER_PATH))
        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "ModelBuilder"
        )
        allowed_graph_builders = frozenset({"build_opgraph", "build_tilegraph"})
        direct_builder_defs = [
            item.name
            for item in cls.body
            if isinstance(item, ast.FunctionDef)
            and (
                item.name.startswith("make_")
                or (
                    item.name.startswith("build_")
                    and item.name not in allowed_graph_builders
                )
            )
        ]
        self.assertEqual(
            direct_builder_defs,
            [],
            f"Op builders must live under op_builders/, found on ModelBuilder: {direct_builder_defs}",
        )

        for name in EXPECTED_MOVED_METHODS | CORE_HOOK_METHODS:
            fn = getattr(ModelBuilder, name, None)
            self.assertTrue(callable(fn), f"ModelBuilder.{name} is missing")
            if name in UNSUPPORTED_STUB_METHODS or name in (
                "make_linear",
                "make_fc1",
                "make_fc2",
                "make_qkv_proj",
                "make_o_proj",
                "make_ascendc_matmul",
                "make_ascendc_matmul_lmhead",
                "make_ascendc_matmul_f32_bf16",
            ):
                continue
            params = list(inspect.signature(fn).parameters.values())
            self.assertGreaterEqual(len(params), 2, f"{name} signature collapsed")
            self.assertEqual(params[0].name, "self")
            self.assertFalse(
                len(params) == 3
                and params[1].kind == inspect.Parameter.VAR_POSITIONAL
                and params[2].kind == inspect.Parameter.VAR_KEYWORD,
                f"{name} signature degraded to (*args, **kwargs)",
            )

    def test_unbound_calls_super_hooks_and_check_guards(self):
        recorded = []

        class _StubBuilder(ModelBuilder):
            def __init__(self):
                pass

            def _register_op(self, op_type, io_tensors, **kwargs):
                recorded.append((op_type, io_tensors, kwargs))
                return len(recorded) - 1

            def _ascendc_tiling(self, op, inputs, outputs, attrs=None, **kwargs):
                recorded.append(("tiling", op, len(inputs), len(outputs), attrs))
                return SimpleNamespace(blockRows=4)

        stub = _StubBuilder()
        t = SimpleNamespace(shape=(4, 16), ndim=2, is_contiguous=lambda: True)
        # Unbound ModelBuilder.make_* call must dispatch into subclass _register_op.
        op_id = ModelBuilder.make_add(stub, t, t, t)
        self.assertEqual(op_id, 0)
        self.assertEqual(recorded[0][0], "add")

        # Subclass super().make_ascendc_* call must dispatch into subclass _ascendc_tiling.
        ascendc_id = super(_StubBuilder, stub).make_ascendc_abs(t, t)
        self.assertEqual(ascendc_id, 2)
        self.assertEqual(recorded[1][:4], ("tiling", "abs", 1, 1))
        self.assertEqual(recorded[2][0], "ascendc_abs")

        # Negative guard checks: CPU tensor and overlapping IO must be rejected.
        import torch

        cpu_tensor = torch.empty(8, dtype=torch.bfloat16)
        with self.assertRaisesRegex(AssertionError, "one NPU"):
            _checks._assert_same_npu("probe", [cpu_tensor])

        base = torch.empty(16, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            _checks._assert_no_io_overlap("probe", [base[:10]], [base[4:14]])


if __name__ == "__main__":
    unittest.main()
