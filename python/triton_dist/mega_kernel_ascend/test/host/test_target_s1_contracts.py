# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests and AST ratchets for S1 target contracts (L0 target, L2 IR, C05/C06)."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from triton_dist.mega_kernel_ascend.models_blade.ir import (
    GraphBuilder,
    IRVerificationError,
    OpNode,
    SymDim,
    TensorType,
    Value,
    rewrite,
    specialize,
    verify,
)
from triton_dist.mega_kernel_ascend.models_blade.operators import (
    AccessWindow,
    DeviceArtifact,
    RegionProblem,
    RegionTensor,
    ResourceFootprint,
    TaskCost,
    UnsupportedRegion,
    VariantRef,
    VariantSolution,
    task_cost_for_core_mode,
)
from triton_dist.mega_kernel_ascend.models_blade.scheduling import (
    LaunchSpec,
    ScheduleConflict,
    ScheduleDraft,
    SchedulePolicy,
    TaskView,
    WorkerQueueEntry,
)
from triton_dist.mega_kernel_ascend.models_blade.target import (
    ALLOWED_EDGES,
    DSM_LAYERS,
    NO_ENV_CORE_PACKAGES,
    RETIRED_LEGACY_MODULES,
    DType,
    Layout,
    MemoryPool,
    TargetSpec,
)
from triton_dist.mega_kernel_ascend.models_blade.target.dsm_policy import (
    ALLOWED_NATIVE_EXT_LOADERS,
    FORBIDDEN_CORE_PREFIX,
    INTRA_LAYER_FORBIDDEN,
    L4_MODELS_SUBPACKAGE,
    MEGA_KERNEL_PREFIX,
    MODELS_BLADE_PREFIX,
    TARGET_SUBPACKAGES,
    is_whitelisted_l4_module,
    layer_for_module,
    model_pod_for_module,
    subpackage_for_module,
)

# Clean L4 target pods audited in this workspace (mixed migration pods list clean stems explicitly).
DEFAULT_L4_POD_WHITELIST: dict[str, frozenset[str] | None] = {
    "glm5_2": frozenset({"target_program", "mtp_program", "target_runtime", "model_args", "weight_loader"}),
    "rankmixer": None,
}

REPO_ROOT = Path(__file__).resolve().parents[5]
MODELS_BLADE_ROOT = Path(__file__).resolve().parents[2] / "models_blade"


def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _iter_runtime_imports(tree: ast.AST):
    stack = [tree]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.If) and _is_type_checking_if(cur):
            stack.extend(cur.orelse)
            continue
        if isinstance(cur, (ast.Import, ast.ImportFrom)):
            yield cur
            continue
        stack.extend(ast.iter_child_nodes(cur))


def _resolve_import_targets(current_mod: str, is_pkg: bool, node: ast.Import | ast.ImportFrom) -> list[str]:
    targets: list[str] = []
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.level == 0:
        base = node.module or ""
        if base:
            targets.append(base)
        for alias in node.names:
            if alias.name != "*":
                targets.append(f"{base}.{alias.name}" if base else alias.name)
        return targets
    parts = current_mod.split(".") if is_pkg else current_mod.split(".")[:-1]
    up = node.level - 1
    if up > len(parts):
        return []
    anchor = parts[: len(parts) - up]
    base_parts = anchor + (node.module.split(".") if node.module else [])
    base = ".".join(base_parts)
    if base and (node.module is not None or not (is_pkg and node.level == 1)):
        targets.append(base)
    for alias in node.names:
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

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return sccs


def audit_target_dsm(
    mb_root: Path,
    *,
    l4_pod_whitelist: dict[str, frozenset[str] | None] | None = None,
) -> list[str]:
    """Audit all landed target subpackages (L0-L3 + L4 model pods) against the single DSM policy."""
    pod_whitelist = DEFAULT_L4_POD_WHITELIST if l4_pod_whitelist is None else l4_pod_whitelist
    violations: list[str] = []
    mod_paths: dict[str, Path] = {}
    for pkg in sorted(TARGET_SUBPACKAGES):
        pkg_dir = mb_root / pkg
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(mb_root).with_suffix("")
            parts = list(rel.parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            mod_name = "models_blade." + ".".join(parts)
            mod_paths[mod_name] = py_file

    # Include L4 clean target model pods using dsm_policy.is_whitelisted_l4_module.
    models_dir = mb_root / L4_MODELS_SUBPACKAGE
    if models_dir.is_dir():
        for pod_dir in sorted(p for p in models_dir.iterdir() if p.is_dir() and p.name != "__pycache__"):
            for py_file in sorted(pod_dir.rglob("*.py")):
                if "__pycache__" in py_file.parts:
                    continue
                rel = py_file.relative_to(mb_root).with_suffix("")
                parts = list(rel.parts)
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                mod_name = "models_blade." + ".".join(parts)
                if is_whitelisted_l4_module(mod_name, pod_whitelist):
                    mod_paths[mod_name] = py_file

    graph: dict[str, set[str]] = {m: set() for m in mod_paths}
    prefix = MODELS_BLADE_PREFIX + "."
    mk_prefix = MEGA_KERNEL_PREFIX + "."

    for mod_name, path in sorted(mod_paths.items()):
        caller_subpkg = subpackage_for_module(mod_name)
        caller_layer = layer_for_module(mod_name)
        caller_pod = model_pod_for_module(mod_name)
        is_pkg = path.name == "__init__.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        # 1. Check imports against DSM allowed edges (default-deny for bare models_blade,
        # unclassified models_blade.*, any mega_kernel_ascend.core.*, non-whitelisted L4 siblings,
        # cross-model pod imports, and dynamic importlib/__import__).
        for imp in _iter_runtime_imports(tree):
            if caller_subpkg in NO_ENV_CORE_PACKAGES and isinstance(imp, ast.ImportFrom) and imp.module == "os":
                if any(a.name in ("environ", "getenv") for a in imp.names):
                    violations.append(
                        f"{path.relative_to(mb_root)}:{imp.lineno}: forbidden env read "
                        f"from os in core package {caller_subpkg!r}"
                    )
            for raw in _resolve_import_targets(mod_name, is_pkg, imp):
                if (raw == "importlib" or raw.startswith("importlib.")) and not (
                    mod_name in ALLOWED_NATIVE_EXT_LOADERS and raw == "importlib.util"
                ):
                    violations.append(
                        f"{path.relative_to(mb_root)}:{imp.lineno}: forbidden dynamic import module {raw!r}"
                    )
                if raw.startswith(mk_prefix):
                    mk_rel = raw[len(mk_prefix):]
                    if mk_rel == FORBIDDEN_CORE_PREFIX or mk_rel.startswith(FORBIDDEN_CORE_PREFIX + "."):
                        violations.append(
                            f"{path.relative_to(mb_root)}:{imp.lineno}: forbidden import of legacy core "
                            f"module {mk_rel!r} ({raw})"
                        )
                if isinstance(imp, ast.ImportFrom) and imp.level > 0:
                    parts = mod_name.split(".") if is_pkg else mod_name.split(".")[:-1]
                    if imp.level - 1 == len(parts):
                        rel_mod = imp.module or ""
                        if rel_mod == FORBIDDEN_CORE_PREFIX or rel_mod.startswith(FORBIDDEN_CORE_PREFIX + "."):
                            violations.append(
                                f"{path.relative_to(mb_root)}:{imp.lineno}: forbidden relative import of legacy core "
                                f"module {rel_mod!r}"
                            )

                if raw == MODELS_BLADE_PREFIX or raw == "models_blade":
                    violations.append(
                        f"{path.relative_to(mb_root)}:{imp.lineno}: forbidden bare models_blade package import ({raw})"
                    )
                    continue
                norm = "models_blade." + raw[len(prefix):] if raw.startswith(prefix) else raw
                if not norm.startswith("models_blade."):
                    continue
                if norm in graph:
                    graph[mod_name].add(norm)
                callee_subpkg = subpackage_for_module(norm)
                if callee_subpkg in RETIRED_LEGACY_MODULES:
                    violations.append(
                        f"{path.relative_to(mb_root)}:{imp.lineno}: forbidden import of retired legacy "
                        f"module {callee_subpkg!r} ({raw})"
                    )
                    continue
                callee_layer = layer_for_module(norm)
                if callee_layer is None:
                    violations.append(
                        f"{path.relative_to(mb_root)}:{imp.lineno}: unclassified models_blade import "
                        f"{callee_subpkg!r} ({raw}) denied by default"
                    )
                    continue
                if caller_layer is None:
                    continue
                if callee_layer == caller_layer:
                    if caller_layer == "L4":
                        callee_pod = model_pod_for_module(norm)
                        if callee_pod is None:
                            violations.append(
                                f"{path.relative_to(mb_root)}:{imp.lineno}: L4 bare models import denied ({raw})"
                            )
                        elif callee_pod != caller_pod:
                            violations.append(
                                f"{path.relative_to(mb_root)}:{imp.lineno}: cross-model L4 import "
                                f"{caller_pod} -> {callee_pod} ({raw})"
                            )
                        elif not is_whitelisted_l4_module(norm, pod_whitelist):
                            violations.append(
                                f"{path.relative_to(mb_root)}:{imp.lineno}: non-whitelisted L4 sibling "
                                f"module {norm!r} denied ({raw})"
                            )
                    else:
                        forbidden_peers = INTRA_LAYER_FORBIDDEN.get(caller_subpkg or "", frozenset())
                        if callee_subpkg in forbidden_peers:
                            violations.append(
                                f"{path.relative_to(mb_root)}:{imp.lineno}: forbidden intra-layer edge "
                                f"{caller_subpkg} -> {callee_subpkg}"
                            )
                elif callee_layer not in ALLOWED_EDGES[caller_layer]:
                    violations.append(
                        f"{path.relative_to(mb_root)}:{imp.lineno}: DSM violation "
                        f"{caller_layer} ({caller_subpkg}) -> {callee_layer} ({callee_subpkg})"
                    )

        # 2. Forbid __import__() dynamic escape hatch and os.environ/os.getenv in core packages.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
                violations.append(
                    f"{path.relative_to(mb_root)}:{node.lineno}: forbidden dynamic __import__ call"
                )
            if caller_subpkg in NO_ENV_CORE_PACKAGES:
                if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                    if isinstance(node.value, ast.Name) and node.value.id == "os":
                        violations.append(
                            f"{path.relative_to(mb_root)}:{node.lineno}: forbidden env read "
                            f"os.{node.attr} in core package {caller_subpkg!r}"
                        )

    # 3. Tarjan SCC = 0 and no self-loops.
    for mod, deps in graph.items():
        if mod in deps:
            violations.append(f"{mod}: self-import cycle")
    for scc in _tarjan_sccs(graph):
        if len(scc) > 1:
            violations.append(f"dependency cycle detected: {scc}")
    return violations


class TargetS1ContractTests(unittest.TestCase):
    def test_clean_import_zero_device_probe_with_poisoned_driver(self):
        """Importing target packages and ascendc.device must never touch driver.active or torch_npu."""
        script = (
            "import os, sys, triton.runtime.driver as trd\n"
            "class _Poison:\n"
            "    @property\n"
            "    def active(self):\n"
            "        raise RuntimeError('POISONED_DRIVER_ACTIVE')\n"
            "trd.driver = _Poison()\n"
            "import triton_dist\n"
            "import triton_dist.mega_kernel_ascend\n"
            "import triton_dist.mega_kernel_ascend.kernels.ascendc.device\n"
            "import triton_dist.mega_kernel_ascend.models_blade.target\n"
            "import triton_dist.mega_kernel_ascend.models_blade.ir\n"
            "import triton_dist.mega_kernel_ascend.models_blade.operators\n"
            "import triton_dist.mega_kernel_ascend.models_blade.scheduling\n"
            "assert 'torch_npu' not in sys.modules, 'torch_npu must not load when AUTOLOAD=0'\n"
            "print(os.path.realpath(triton_dist.__file__))\n"
        )
        env = dict(os.environ)
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env["ASCEND_RT_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        resolved = Path(proc.stdout.strip()).resolve()
        import triton_dist as _current_triton_dist

        expected_root = Path(_current_triton_dist.__file__).resolve().parent
        self.assertEqual(resolved.parent, expected_root, f"triton_dist resolved outside active install: {resolved}")

    def test_real_target_packages_pass_dsm_and_env_ratchets(self):
        violations = audit_target_dsm(MODELS_BLADE_ROOT)
        self.assertEqual(violations, [], "DSM/env violations:\n" + "\n".join(violations))

    def test_dsm_ratchet_catches_negative_edges_legacy_imports_cycles_and_env_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pkg in ("target", "ir", "planning", "operators", "scheduling", "runtime", "serving"):
                (root / pkg).mkdir()
                (root / pkg / "__init__.py").write_text("", encoding="utf-8")

            # 1. L1-A -> L1-B
            (root / "operators" / "bad_a.py").write_text(
                "from ..scheduling import contracts\n", encoding="utf-8"
            )
            # 2. L1-B -> L1-A
            (root / "scheduling" / "bad_b.py").write_text(
                "from ..operators import contracts\n", encoding="utf-8"
            )
            # 3. L2-IR -> L2-PLAN
            (root / "ir" / "bad_ir.py").write_text(
                "from ..planning import planner\n", encoding="utf-8"
            )
            # 4. L3 -> L1-A
            (root / "serving" / "bad_srv.py").write_text(
                "from ..operators import contracts\n", encoding="utf-8"
            )
            # 5. Target package -> retired legacy model_builder
            (root / "planning" / "bad_leg.py").write_text(
                "from ..model_builder import ModelBuilder\n", encoding="utf-8"
            )
            # 6. Core package env read
            (root / "target" / "bad_env.py").write_text(
                "import os\nX = os.getenv('MK_SECRET')\n", encoding="utf-8"
            )
            # 7. Cycle inside L2-IR
            (root / "ir" / "cyc_a.py").write_text("from . import cyc_b\n", encoding="utf-8")
            (root / "ir" / "cyc_b.py").write_text("from . import cyc_a\n", encoding="utf-8")
            # 8. Unclassified models_blade.*, bare models_blade, core.*, and dynamic importlib/__import__
            (root / "operators" / "bad_unclassified.py").write_text(
                "import importlib\n"
                "import triton_dist.mega_kernel_ascend.models_blade as mb\n"
                "from ..driver import MegaKernelDriver\n"
                "from ..compiler import MEGA_BACKEND\n"
                "from ..some_unknown_mod import x\n"
                "from triton_dist.mega_kernel_ascend.core.registry import registry\n"
                "__import__('os')\n",
                encoding="utf-8",
            )

            violations = audit_target_dsm(root)
            joined = "\n".join(violations)
            self.assertIn("L1-A (operators) -> L1-B (scheduling)", joined)
            self.assertIn("L1-B (scheduling) -> L1-A (operators)", joined)
            self.assertIn("L2-IR (ir) -> L2-PLAN (planning)", joined)
            self.assertIn("L3 (serving) -> L1-A (operators)", joined)
            self.assertIn("retired legacy module 'model_builder'", joined)
            self.assertIn("forbidden env read os.getenv", joined)
            self.assertIn("dependency cycle detected", joined)
            self.assertIn("retired legacy module 'driver'", joined)
            self.assertIn("retired legacy module 'compiler'", joined)
            self.assertIn("unclassified models_blade import 'some_unknown_mod'", joined)
            self.assertIn("legacy core module 'core.registry'", joined)
            self.assertIn("bare models_blade package import", joined)
            self.assertIn("forbidden dynamic import module 'importlib'", joined)
            self.assertIn("forbidden dynamic __import__ call", joined)

    def test_target_spec_validation_rejects_missing_or_invalid_hardware(self):
        spec = TargetSpec.ascend_950()
        self.assertEqual((spec.aic_count, spec.aiv_count, spec.aiv_per_group), (28, 56, 2))
        self.assertEqual(spec.ub_bytes, 512 * 1024)

        with self.assertRaises(ValueError):
            TargetSpec(name="", ub_bytes=1, l1_bytes=1, l0a_bytes=1, l0b_bytes=1, l0c_bytes=1, aic_count=1, aiv_count=2)
        with self.assertRaises(ValueError):
            TargetSpec(name="bad", ub_bytes=0, l1_bytes=1, l0a_bytes=1, l0b_bytes=1, l0c_bytes=1, aic_count=1, aiv_count=2)
        with self.assertRaises(ValueError):
            TargetSpec(name="bad", ub_bytes=1, l1_bytes=1, l0a_bytes=1, l0b_bytes=1, l0c_bytes=1, aic_count=28, aiv_count=14)
        with self.assertRaises(TypeError):
            RegionProblem(region_id="r0", op="add", inputs=(), outputs=(), target=None)  # type: ignore[arg-type]

    def test_handwritten_matmul_add_symbolic_specialize_and_rewrite(self):
        T = SymDim("T", min_val=1, max_val=4096)
        g = GraphBuilder(entry="matmul_add")
        x = g.input("x", (T, 512), DType.BF16)
        w = g.weight("proj.weight", (512, 512), DType.BF16)
        r = g.input("residual", (T, 512), DType.BF16)
        y = g.matmul(x, w, name="y")
        z = g.add(y, r, name="z")
        g.output("result", z)
        prog = g.finish()

        # Specialize T=256 and check concrete shapes.
        concrete = specialize(prog, {"T": 256})
        self.assertEqual(concrete.value(z.id).type.concrete_shape(), (256, 512))
        self.assertEqual(concrete.symbols, ())

        # Missing or out-of-range binding must fail.
        with self.assertRaises(KeyError):
            specialize(prog, {})
        with self.assertRaises(ValueError):
            specialize(prog, {"T": 0})

        # Rewrite fusing matmul -> add when intermediate y has no external consumer.
        fused_out = Value(
            id="v_fused",
            name="z_fused",
            type=TensorType((256, 512), DType.BF16),
            kind="op_out",
            producer_op="op_fused_mm_add",
        )
        fused_op = OpNode(
            id="op_fused_mm_add",
            op="matmul_add",
            inputs=(x.id, w.id, r.id),
            outputs=(fused_out.id,),
        )
        rewritten = rewrite(
            concrete,
            [concrete.ops[0].id, concrete.ops[1].id],
            [fused_op],
            [fused_out],
            {z.id: fused_out.id},
        )
        self.assertEqual(len(rewritten.ops), 1)
        self.assertNotIn(y.id, rewritten.values)
        self.assertEqual(rewritten.outputs["result"], fused_out.id)
        self.assertEqual(rewritten.source_map.value_remap[z.id], fused_out.id)

    def test_rewrite_rejects_dropping_externally_consumed_gm_edge(self):
        g = GraphBuilder(entry="multi_consumer")
        x = g.input("x", (256, 512), DType.BF16)
        w = g.weight("w", (512, 512), DType.BF16)
        r = g.input("r", (256, 512), DType.BF16)
        y = g.matmul(x, w, name="y")
        z = g.add(y, r, name="z")
        g.output("result", z)
        g.record("mid_y", y)  # external diagnostic consumer of y!
        prog = g.finish()

        fused_out = Value(
            id="v_fused",
            name="z_fused",
            type=TensorType((256, 512), DType.BF16),
            kind="op_out",
            producer_op="op_fused",
        )
        fused_op = OpNode(
            id="op_fused",
            op="matmul_add",
            inputs=(x.id, w.id, r.id),
            outputs=(fused_out.id,),
        )
        # Omitting y from output_map MUST fail.
        with self.assertRaises(IRVerificationError) as ctx:
            rewrite(prog, [prog.ops[0].id, prog.ops[1].id], [fused_op], [fused_out], {z.id: fused_out.id})
        self.assertEqual(ctx.exception.code, "DROPPED_EXTERNAL_CONSUMER")

        # Preserving y in replacement outputs + output_map succeeds.
        y_kept = Value(
            id="v_y_kept",
            name="y_kept",
            type=TensorType((256, 512), DType.BF16),
            kind="op_out",
            producer_op="op_fused_keep",
        )
        fused_keep = OpNode(
            id="op_fused_keep",
            op="matmul_add_keep_mid",
            inputs=(x.id, w.id, r.id),
            outputs=(y_kept.id, fused_out.id),
        )
        fused_out_k = Value(
            id="v_fused",
            name="z_fused",
            type=TensorType((256, 512), DType.BF16),
            kind="op_out",
            producer_op="op_fused_keep",
        )
        rewritten = rewrite(
            prog,
            [prog.ops[0].id, prog.ops[1].id],
            [fused_keep],
            [y_kept, fused_out_k],
            {y.id: y_kept.id, z.id: fused_out_k.id},
        )
        self.assertEqual(rewritten.diagnostics["mid_y"], y_kept.id)

    def test_view_vs_physical_reorder_and_state_version_ordering(self):
        # 1. Valid contiguous reshape & E8M0 reinterpret view + state version chain.
        g = GraphBuilder(entry="state_and_views")
        x = g.input("x", (8, 64), DType.BF16)
        raw_scale = g.input("scale_u8", (8, 2), DType.UINT8)
        e8m0_scale = g.view(raw_scale, dtype=DType.FP8_E8M0, name="scale_e8m0")
        kv0 = g.state("kv_cache", (16, 128, 1, 656), DType.FP8_E4M3)
        (kv1,) = g.op("kv_scatter", (x, e8m0_scale, kv0), (), state_updates=("kv_cache",))
        (out,) = g.op("sparse_attn", (x, kv1), (("attn_out", (8, 64), DType.BF16),))
        g.output("attn_out", out)
        prog = g.finish()
        self.assertEqual(prog.states["kv_cache"].versions, (kv0.id, kv1.id))

        # 2. Stale state read must fail verify().
        g_stale = GraphBuilder(entry="stale_state")
        x2 = g_stale.input("x", (8, 64), DType.BF16)
        s0 = g_stale.state("kv_cache", (16, 128, 1, 656), DType.FP8_E4M3)
        (_s1,) = g_stale.op("kv_write", (x2, s0), (), state_updates=("kv_cache",))
        (o2,) = g_stale.op("bad_read", (x2, s0), (("o", (8, 64), DType.BF16),))  # reads stale s0!
        g_stale.output("o", o2)
        with self.assertRaises(IRVerificationError) as ctx:
            g_stale.finish()
        self.assertEqual(ctx.exception.code, "STALE_STATE_READ")

        # 3. Stale state read THROUGH a view of s0 after s1 is written must also fail!
        g_stale_view = GraphBuilder(entry="stale_state_view")
        x3 = g_stale_view.input("x", (8, 64), DType.BF16)
        sv0 = g_stale_view.state("kv_cache", (16, 128, 1, 656), DType.FP8_E4M3)
        sv0_i8 = g_stale_view.view(sv0, dtype=DType.INT8, name="kv_v0_i8")
        (_sv1,) = g_stale_view.op("kv_write", (x3, sv0), (), state_updates=("kv_cache",))
        (o3,) = g_stale_view.op("bad_read_view", (x3, sv0_i8), (("o", (8, 64), DType.BF16),))
        g_stale_view.output("o", o3)
        with self.assertRaises(IRVerificationError) as ctx:
            g_stale_view.finish()
        self.assertEqual(ctx.exception.code, "STALE_STATE_READ")

        # 4. Reshape over transposed swapaxes view OR COL_MAJOR layout must fail!
        g_bad = GraphBuilder(entry="bad_reorder_view")
        a = g_bad.input("a", (4, 8), DType.BF16)
        t = g_bad.view(a, swapaxes=(0, 1), name="a_T")
        flat = g_bad.view(t, shape=(32,), name="a_T_flat")
        g_bad.output("flat", flat)
        with self.assertRaises(IRVerificationError) as ctx:
            g_bad.finish()
        self.assertEqual(ctx.exception.code, "PHYSICAL_REORDER_IN_VIEW")

        g_col = GraphBuilder(entry="bad_colmajor_reshape")
        w_col = g_col.weight("w", (8, 4), DType.BF16, layout=Layout.COL_MAJOR)
        w_flat = g_col.view(w_col, shape=(32,), name="w_flat")
        g_col.output("w_flat", w_flat)
        with self.assertRaises(IRVerificationError) as ctx:
            g_col.finish()
        self.assertEqual(ctx.exception.code, "PHYSICAL_REORDER_IN_VIEW")

        # 5. Misaligned byte_offset view must fail alignment check!
        g_align = GraphBuilder(entry="bad_align_view")
        b_in = g_align.input("x", (4, 8), DType.BF16)
        b_bad = g_align.view(b_in, shape=(2, 8), byte_offset=1, name="x_misaligned")
        g_align.output("x_misaligned", b_bad)
        with self.assertRaises(IRVerificationError) as ctx:
            g_align.finish()
        self.assertEqual(ctx.exception.code, "VIEW_MISALIGNED_OFFSET")

    def test_non_llm_graph_expression_without_positions_or_kv(self):
        """RankMixer-shaped non-sequence input builds and verifies with zero LLM assumptions."""
        g = GraphBuilder(entry="rankmixer_smoke")
        idx = g.input("offset_ids", (37 * 8,), DType.INT32)
        emb_w = g.weight("embeddings", (1024, 32), DType.BF16)
        tok_w = g.weight("token.weight", (8, 64, 32), DType.BF16)
        (emb,) = g.op("gather_v2", (emb_w, idx), (("emb", (37, 8, 32), DType.BF16),))
        (tok,) = g.op("grouped_linear", (emb, tok_w), (("tok", (37, 8, 64), DType.BF16),))
        (mixed,) = g.op("token_mix", (tok,), (("mixed", (37, 8, 64), DType.BF16),), attrs={"heads": 4})
        g.output("mixed", mixed)
        prog = g.finish()
        self.assertEqual(prog.states, {})
        self.assertEqual(len(prog.ops), 3)

    def test_c05_c06_task_cost_and_conflict_value_contracts(self):
        self.assertEqual(task_cost_for_core_mode("aiv"), TaskCost(1, 1))
        self.assertEqual(task_cost_for_core_mode("aic"), TaskCost(2, 2))
        self.assertEqual(task_cost_for_core_mode("mix", moe_affinity=True), TaskCost(6, 4))
        self.assertEqual(task_cost_for_core_mode("mix", moe_affinity=False), TaskCost(4, 4))

        with self.assertRaises(ValueError):
            TaskView(
                task_id=0,
                op_id=0,
                tile_id=0,
                tile_count=0,
                variant_id="v",
                core_mode="aiv",
                path_weight=1,
                worker_increment=1,
            )

        conflict = ScheduleConflict(
            code="CO_RESIDENCY_EXCEEDED",
            affected_tasks=(0, 1, 2, 3),
            reason="collective requires 4 AIVs but only 2 available",
            group="allreduce_0",
            required_workers=4,
            available_workers=2,
        )
        self.assertEqual(conflict.code, "CO_RESIDENCY_EXCEEDED")
        self.assertEqual(conflict.required_workers, 4)

        # SchedulePolicy derives core geometry from TargetSpec and uses aligned "mix_leader" literal.
        spec = TargetSpec.ascend_950()
        pol_pr = SchedulePolicy(backend="decentralized", target=spec, completion_mode="per_role")
        pol_ml = SchedulePolicy(backend="decentralized", target=spec, completion_mode="mix_leader")
        self.assertEqual((pol_pr.num_core_groups, pol_pr.aiv_per_group), (28, 2))
        self.assertEqual(pol_ml.completion_mode, "mix_leader")
        self.assertFalse(hasattr(TaskView(0, 0, 0, 1, "v", "mix", 6, 4), "publish_per_role"))
        with self.assertRaises(ValueError):
            SchedulePolicy(backend="decentralized", target=spec, completion_mode="leader")  # type: ignore[arg-type]

        # Wire ABI parity: L0 enums & default_strides must match op_graph.py exactly.
        from triton_dist.mega_triton_kernel.core import op_graph as og
        from triton_dist.mega_kernel_ascend.models_blade.target.spec import default_strides

        self.assertEqual(int(MemoryPool.PERSISTENT_GM), int(og.MemoryPool.Persistent))
        self.assertEqual(int(MemoryPool.RECYCLABLE_GM), int(og.MemoryPool.Recyclable))
        self.assertEqual(int(MemoryPool.EXTERNAL), int(og.MemoryPool.External))
        self.assertEqual(int(MemoryPool.SHMEM_RECYCLABLE), int(og.MemoryPool.ShmemRecyclable))
        self.assertEqual(int(MemoryPool.SHMEM_PERSISTENT), int(og.MemoryPool.ShmemPersistent))
        self.assertEqual(int(Layout.ROW_MAJOR), int(og.LayoutTag.RowMajor))
        self.assertEqual(int(Layout.COL_MAJOR), int(og.LayoutTag.ColMajor))
        self.assertEqual(int(DType.from_any("bool")), int(og.DType.U8))
        for shape in ((4, 8), (2, 3, 4), (0, 8), (4, 0, 2)):
            for lay, og_lay in ((Layout.ROW_MAJOR, og.LayoutTag.RowMajor), (Layout.COL_MAJOR, og.LayoutTag.ColMajor)):
                self.assertEqual(list(default_strides(shape, lay)), og.TensorDesc.default_stride(shape, og_lay))

        # setup.py wheel coverage for all landed target subpackages.
        setup_text = (REPO_ROOT / "python" / "setup.py").read_text(encoding="utf-8")
        for pkg in sorted(TARGET_SUBPACKAGES):
            if (MODELS_BLADE_ROOT / pkg / "__init__.py").is_file():
                entry = f'"triton_dist/mega_kernel_ascend/models_blade/{pkg}"'
                self.assertIn(entry, setup_text, f"setup.py missing target package {entry}")


if __name__ == "__main__":
    unittest.main()
