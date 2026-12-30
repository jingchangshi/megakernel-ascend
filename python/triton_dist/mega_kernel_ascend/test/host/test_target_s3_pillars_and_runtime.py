# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host tests for S3 / Q3_v2: L1-A full operator contracts, L1-B linker/encoder/runtime, and L3 Session."""
from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
import tempfile
import threading
import unittest

from triton_dist.mega_kernel_ascend.models_blade.ir import GraphBuilder, SymDim
from triton_dist.mega_kernel_ascend.models_blade.operators import (
    SUPPORTED_OPS,
    RegionProblem,
    RegionTensor,
    emit_artifact,
    resolve_region,
)
from triton_dist.mega_kernel_ascend.models_blade.planning import (
    CompilationFailure,
    CompileRequest,
    compile_program,
)
from triton_dist.mega_kernel_ascend.models_blade.runtime import (
    CompiledImageCache,
    DeviceUnavailableError,
    DispatchNotPreparedError,
    QuarantinedInstanceError,
    dispatch_image_key,
    generate_backend_kernel_source,
)
from triton_dist.mega_kernel_ascend.models_blade.scheduling import (
    LaunchSpec,
    LinkedArtifactSpec,
    decode_control_blob,
)
from triton_dist.mega_kernel_ascend.models_blade.serving import Session
from triton_dist.mega_kernel_ascend.models_blade.target import (
    DType,
    Layout,
    MemoryPool,
    TargetSpec,
)


def _sample_region_for_op(op: str, target: TargetSpec) -> RegionProblem:
    """Construct one valid minimal RegionProblem for each op in SUPPORTED_OPS."""
    rt = lambda name, shape, dt=DType.BF16, w=False: RegionTensor(name, shape, dt, is_weight=w)
    if op == "matmul":
        return RegionProblem(op, op, (rt("a", (64, 128)), rt("b", (128, 128), w=True)), (rt("c", (64, 128)),), target)
    if op in ("matmul_colmajor", "matmul_lmhead"):
        return RegionProblem(op, op, (rt("a", (16, 128)), rt("b", (128, 128), w=True)), (rt("c", (16, 128)),), target)
    if op == "matmul_f32_bf16":
        return RegionProblem(op, op, (rt("a", (16, 128)), rt("b", (64, 128), w=True)), (rt("c", (16, 64), DType.FP32),), target)
    if op == "matmul_mxfp8":
        return RegionProblem(
            op, op,
            (rt("a", (64, 128), DType.FP8_E4M3), rt("b", (4, 8, 16, 32), DType.FP8_E4M3, w=True),
             rt("as", (64, 2, 2), DType.UINT8), rt("bs", (128, 2, 2), DType.UINT8, w=True)),
            (rt("c", (64, 128), DType.FP32),), target,
        )
    if op == "matmul_mxfp8_colmajor":
        return RegionProblem(
            op, op,
            (rt("a", (64, 128), DType.FP8_E4M3), rt("b", (128, 128), DType.FP8_E4M3, w=True),
             rt("as", (64, 2, 2), DType.UINT8), rt("bs", (128, 2, 2), DType.UINT8, w=True)),
            (rt("c", (64, 128), DType.BF16),), target,
        )
    if op == "matmul_rope":
        return RegionProblem(
            op, op,
            (rt("q", (8, 4 * 256), DType.FP32), rt("wkc", (4, 192, 512), w=True), rt("sin", (8, 64)), rt("cos", (8, 64))),
            (rt("out", (8, 4, 576)),), target,
        )
    if op == "matmul_transpose":
        return RegionProblem(
            op, op,
            (rt("a", (8, 4, 512)), rt("wvc", (4, 512, 256), w=True)),
            (rt("out", (8, 4, 256)),), target,
        )
    if op == "matmul_w4a8":
        return RegionProblem(
            op, op,
            (
                rt("x", (1, 16, 128), DType.FP8_E4M3),
                rt("w", (1 * 128 * 128 // 2,), DType.UINT8, w=True),
                rt("xs", (1, 16, 4), DType.UINT8),
                rt("ws", (1, 128, 4), DType.UINT8, w=True),
            ),
            (rt("out", (1, 16, 128), DType.BF16),), target,
        )
    if op == "grouped_matmul_gateup_swiglu_ub":
        return RegionProblem(
            op, op,
            (rt("x", (16, 128), DType.FP8_E4M3), rt("w", (8, 2, 8, 16, 32), DType.UINT8, w=True),
             rt("gl", (8,), DType.INT64), rt("xs", (16, 2, 2), DType.UINT8), rt("ws", (8, 128, 2, 2), DType.UINT8, w=True),
             rt("act", (9,), DType.INT32), rt("dep", (9,), DType.INT32)),
            (rt("gu", (16, 128), DType.BF16), rt("q", (16, 64), DType.FP8_E4M3),
             rt("qs", (16, 1, 2), DType.UINT8), rt("orig", (16, 64), DType.BF16), rt("rdy", (8,), DType.INT64)), target,
        )
    if op == "grouped_matmul_w4a8":
        return RegionProblem(
            op, op,
            (rt("x", (16, 128), DType.FP8_E4M3), rt("w", (8, 2, 8, 16, 32), DType.UINT8, w=True),
             rt("gl", (8,), DType.INT64), rt("xs", (16, 2, 2), DType.UINT8), rt("ws", (8, 128, 2, 2), DType.UINT8, w=True),
             rt("act", (9,), DType.INT32), rt("dep", (8,), DType.INT64)),
            (rt("out", (16, 128), DType.BF16), rt("rdy", (8,), DType.INT64)), target,
        )
    if op == "grouped_matmul_w4a8_swiglu_quant":
        return RegionProblem(
            op, op,
            (
                rt("x", (16, 128), DType.FP8_E4M3),
                rt("w", (8, 4, 8, 16, 16), DType.UINT8, w=True),
                rt("gl", (8,), DType.INT64),
                rt("xs", (16, 2, 2), DType.UINT8),
                rt("ws", (8, 128, 2, 2), DType.UINT8, w=True),
                rt("act", (9,), DType.INT32),
                rt("dep", (8,), DType.INT64),
            ),
            (
                rt("gu", (16, 128), DType.BF16),
                rt("y", (16, 64), DType.FP8_E4M3),
                rt("ys", (16, 1, 2), DType.UINT8),
                rt("orig", (16, 64), DType.BF16),
                rt("exp", (8,), DType.INT64),
            ),
            target,
        )
    if op == "grouped_matmul_finalize_ub":
        return RegionProblem(
            op, op,
            (
                rt("x", (64, 2048), DType.FP8_E4M3),
                rt("w", (256, 32, 384, 16, 32), DType.UINT8, w=True),
                rt("gl", (256,), DType.INT64),
                rt("xs", (64, 32, 2), DType.UINT8),
                rt("ws", (256, 6144, 32, 2), DType.UINT8, w=True),
                rt("act", (257,), DType.INT32),
                rt("dep", (256,), DType.INT64),
                rt("ridx", (64,), DType.INT32),
                rt("eidx", (8, 8), DType.INT32),
                rt("rw", (8, 8), DType.FP32),
                rt("skip", (8, 6144), DType.BF16),
            ),
            (rt("partial", (64, 6144), DType.BF16), rt("out", (8, 6144), DType.BF16)), target, attrs={"routed_scale": 2.5},
        )
    if op in ("add", "concat_d", "silu_mul_up"):
        return RegionProblem(op, op, (rt("a", (16, 64)), rt("b", (16, 64))), (rt("c", (16, 64)),), target)
    if op in ("abs", "zeros_like"):
        return RegionProblem(op, op, (rt("a", (16, 64), DType.INT32),), (rt("c", (16, 64), DType.INT32),), target)
    if op == "equal_scalar_1d":
        return RegionProblem(op, op, (rt("a", (16,), DType.INT32),), (rt("c", (16,), DType.INT8),), target, attrs={"scalar_value": 1})
    if op == "select_v2":
        return RegionProblem(op, op, (rt("c", (16,), DType.UINT8), rt("x", (16, 64)), rt("y", (16, 64))), (rt("o", (16, 64)),), target)
    if op == "arg_max_v2":
        return RegionProblem(op, op, (rt("a", (16, 128)),), (rt("idx", (16,), DType.INT32),), target)
    if op == "gather_v2":
        return RegionProblem(op, op, (rt("tbl", (64, 128), w=True), rt("idx", (16,), DType.INT32)), (rt("out", (16, 128)),), target)
    if op == "index_rows":
        return RegionProblem(op, op, (rt("src", (16, 64)), rt("idx", (8,), DType.INT64)), (rt("out", (8, 64)),), target)
    if op == "index_3d":
        return RegionProblem(op, op, (rt("src", (16, 1, 64), DType.INT32), rt("idx0", (8,), DType.INT32), rt("idx1", (8,), DType.INT32)), (rt("out", (8, 64), DType.INT32),), target)
    if op == "scatter_update":
        return RegionProblem(op, op, (rt("dst", (16, 64), DType.BF16), rt("idx", (4,), DType.INT64), rt("src", (4, 64), DType.BF16)), (rt("out", (16, 64), DType.BF16),), target)
    if op == "scatter_update_scalar":
        return RegionProblem(op, op, (rt("dst", (16, 64), DType.INT32), rt("src", (1, 64), DType.INT32)), (rt("out", (16, 64), DType.INT32),), target, attrs={"step": 0})
    if op == "rms_norm":
        return RegionProblem(op, op, (rt("x", (16, 128)), rt("w", (128,), w=True)), (rt("y", (16, 128)),), target)
    if op == "rms_norm_dynamic_mxfp8":
        return RegionProblem(op, op, (rt("x", (16, 128)), rt("w", (128,), w=True)), (rt("y", (16, 128), DType.FP8_E4M3), rt("s", (16, 2, 2), DType.UINT8)), target)
    if op == "add_rms_norm":
        return RegionProblem(op, op, (rt("x", (16, 128)), rt("r", (16, 128)), rt("w", (128,), w=True)), (rt("y", (16, 128)), rt("ro", (16, 128)), rt("rstd", (16, 1), DType.FP32)), target)
    if op == "layer_norm_v4":
        return RegionProblem(op, op, (rt("x", (16, 128)), rt("g", (128,), DType.FP32, w=True), rt("b", (128,), DType.FP32, w=True)), (rt("y", (16, 128)), rt("m", (16, 1), DType.FP32), rt("r", (16, 1), DType.FP32)), target)
    if op == "dynamic_mx_quant":
        return RegionProblem(op, op, (rt("x", (16, 128)),), (rt("q", (16, 128), DType.FP8_E4M3), rt("s", (16, 2, 2), DType.UINT8)), target)
    if op == "dynamic_quant_v2":
        return RegionProblem(op, op, (rt("x", (16, 128)),), (rt("q", (16, 128), DType.FP8_E4M3), rt("s", (16,), DType.FP32)), target)
    if op == "rms_norm_rope_scatter":
        return RegionProblem(
            op, op,
            (rt("kv", (16, 576)), rt("w", (512,), w=True), rt("sin", (16, 64)), rt("cos", (16, 64)), rt("cache", (2048, 656), DType.FP8_E4M3), rt("slots", (16,), DType.INT64)),
            (rt("out", (2048, 656), DType.FP8_E4M3),), target, attrs={"rope_size": 64},
        )
    if op == "indexer_rope":
        return RegionProblem(op, op, (rt("pos", (16,), DType.INT64), rt("q", (16, 32, 128)), rt("k", (16, 1, 128)), rt("cs", (16, 64))), (rt("qo", (16, 32, 128)), rt("ko", (16, 1, 128))), target)
    if op == "swiglu":
        return RegionProblem(op, op, (rt("x", (16, 256)),), (rt("y", (16, 128)),), target)
    if op == "swiglu_group_quant":
        return RegionProblem(op, op, (rt("x", (16, 256)), rt("gl", (8,), DType.INT64), rt("dep", (8,), DType.INT64)), (rt("q", (16, 128), DType.FP8_E4M3), rt("s", (16, 2, 2), DType.UINT8), rt("orig", (16, 128)), rt("rdy", (8,), DType.INT64)), target)
    if op == "all_reduce":
        return RegionProblem(op, op, (rt("x", (16, 128)),), (rt("y", (16, 128)),), target, attrs={"world_size": 4})
    if op == "all_gather":
        return RegionProblem(op, op, (rt("x", (16, 128)),), (rt("y", (16, 512)),), target, attrs={"world_size": 4})
    if op == "moe_metadata_exchange":
        return RegionProblem(
            op, op, (rt("local_cs", (256,), DType.INT32),), (rt("matrix", (256, 4), DType.INT32),),
            target, attrs={"ep_size": 4, "rank": 0, "global_expert_num": 256, "send_rows": 16, "hidden": 128},
        )
    if op == "moe_dispatch":
        return RegionProblem(
            op,
            op,
            (
                rt("exp_x", (16, 128), DType.FP8_E4M3),
                rt("exp_s", (16, 2, 2), DType.UINT8),
                rt("matrix", (256, 4), DType.INT32),
            ),
            (
                rt("out_x", (64, 128), DType.FP8_E4M3),
                rt("out_s", (64, 2, 2), DType.UINT8),
                rt("local_cs", (64,), DType.INT32),
                rt("active_e", (64,), DType.INT32),
            ),
            target,
            attrs={"ep_size": 4, "rank": 0, "global_expert_num": 256, "send_rows": 16, "hidden": 128},
        )
    if op == "moe_combine":
        return RegionProblem(
            op,
            op,
            (rt("local_out", (64, 128), DType.BF16), rt("matrix", (256, 4), DType.INT32)),
            (rt("ret_out", (16, 128), DType.BF16),),
            target,
            attrs={"ep_size": 4, "rank": 0, "global_expert_num": 256, "send_rows": 16, "hidden": 128},
        )
    if op == "moe_gating_topk":
        return RegionProblem(op, op, (rt("logits", (16, 256), DType.FP32), rt("bias", (256,), DType.FP32)), (rt("w", (16, 8), DType.FP32), rt("idx", (16, 8), DType.INT32), rt("sc", (16, 256), DType.FP32)), target)
    if op == "moe_sort_expertidx_and_token_count":
        return RegionProblem(op, op, (rt("idx", (16, 8), DType.INT32),), (rt("ord", (768,), DType.INT32), rt("inv", (128,), DType.INT32), rt("cum", (256,), DType.INT64), rt("act", (257,), DType.INT32)), target)
    if op == "moe_init_routing_v3":
        return RegionProblem(
            op,
            op,
            (
                rt("x", (16, 1024)),
                rt("idx", (16, 8), DType.INT32),
                rt("inv", (128,), DType.INT32),
                rt("order", (768,), DType.INT32),
            ),
            (rt("ex", (128, 1024), DType.FP8_E4M3), rt("sc", (128, 16, 2), DType.UINT8)),
            target,
            attrs={"topk": 8},
        )
    if op == "moe_finalize_routing_v2":
        return RegionProblem(
            op,
            op,
            (
                rt("x", (128, 1024)),
                rt("r", (128,), DType.INT32),
                rt("s1", (16, 1024)),
                rt("w", (16, 8), DType.FP32),
                rt("e", (16, 8), DType.INT32),
            ),
            (rt("y", (16, 1024)),),
            target,
            attrs={"topk": 8, "routed_scaling_factor": 2.5},
        )
    if op == "compact_active_experts":
        return RegionProblem(op, op, (rt("gl", (256,), DType.INT64),), (rt("act", (257,), DType.INT32),), target)
    if op == "quant_lightning_indexer":
        return RegionProblem(op, op, (rt("q", (1, 8, 32, 128), DType.FP8_E4M3), rt("k", (16, 128, 1, 128), DType.FP8_E4M3), rt("w", (1, 8, 32)), rt("qs", (1, 8, 32), DType.FP32), rt("ks", (16, 128, 1), DType.FP32), rt("aq", (1,), DType.INT32), rt("ak", (1,), DType.INT32), rt("bt", (1, 16), DType.INT32)), (rt("topk", (1, 8, 1, 2048), DType.INT32),), target, attrs={"topk": 2048, "sparse_mode": 3})
    if op == "kv_quant_sparse_flash_attention":
        return RegionProblem(op, op, (rt("k", (16, 128, 1, 656), DType.FP8_E4M3), rt("topk", (1, 8, 1, 2048), DType.INT32), rt("q", (1, 8, 64, 576)), rt("akv", (1,), DType.INT32), rt("bt", (1, 16), DType.INT32)), (rt("out", (1, 8, 64, 512)),), target, attrs={"softmax_scale": 256**-0.5, "sparse_mode": 3})
    raise AssertionError(f"missing sample region builder for {op!r}")


class TargetS3PillarsAndRuntimeTests(unittest.TestCase):
    def test_q3_1_launch_spec_and_control_blob_reconstruct_full_task_payloads(self):
        """Q3 #1: LaunchSpec & decoded control_blob carry per-task io_slots/args_bytes/tile_count/wait_tasks."""
        g = GraphBuilder(entry="matmul_add_exec_payload")
        x = g.input("x", (256, 512), DType.BF16)
        w = g.weight("w", (512, 512), DType.BF16)
        r = g.input("r", (256, 512), DType.BF16)
        y = g.matmul(x, w, name="y")
        z = g.add(y, r, name="z")
        g.output("z", z)
        prog = g.finish()

        req = CompileRequest(
            target=TargetSpec.ascend_950(),
            execution_backend="decentralized",
            op_constraints={"matmul": {"TILE_M": 128, "TILE_N": 128}, "add": {"TILE_ROWS": 10}},
        )
        plan = compile_program(prog, req)
        decoded = decode_control_blob(plan.launch_spec.control_blob)
        self.assertEqual(decoded["backend"], "decentralized")
        self.assertEqual(decoded["num_tasks"], 34)

        # Reconstruct every task from decoded binary control blob and verify exact match with L2/L1-A!
        by_tid = {}
        for entries in decoded["worker_queues"].values():
            for e in entries:
                by_tid[e["task_id"]] = e
        self.assertEqual(len(by_tid), 34)

        mm_slots = (
            plan.memory.value_to_slot_id[x.id],
            plan.memory.value_to_slot_id[w.id],
            plan.memory.value_to_slot_id[y.id],
        )
        add_slots = (
            plan.memory.value_to_slot_id[y.id],
            plan.memory.value_to_slot_id[r.id],
            plan.memory.value_to_slot_id[z.id],
        )
        mm_args = plan.variants[prog.ops[0].id].packed_args
        add_args = plan.variants[prog.ops[1].id].packed_args

        # Q3_v2 #3: variant_idx in decoded blob matches sorted linked_artifacts index (NOT op_id!).
        # Here matmul is op_id=0 (variant_idx=1 after sorting) and add is op_id=1 (variant_idx=0).
        art_idx = {a.variant_id: idx for idx, a in enumerate(plan.launch_spec.linked_artifacts)}
        mm_vidx = art_idx[plan.variants[prog.ops[0].id].ref.variant_id]
        add_vidx = art_idx[plan.variants[prog.ops[1].id].ref.variant_id]
        self.assertEqual((add_vidx, mm_vidx), (0, 1))

        for tid in range(8):
            rec = by_tid[tid]
            self.assertEqual(rec["io_slots"], mm_slots)
            self.assertEqual(rec["args_bytes"], mm_args)
            self.assertEqual(rec["tile_id"], tid)
            self.assertEqual(rec["tile_count"], 8)
            self.assertEqual(rec["variant_idx"], mm_vidx)
            self.assertEqual(rec["wait_tasks"], ())
        for tid in range(8, 34):
            rec = by_tid[tid]
            self.assertEqual(rec["io_slots"], add_slots)
            self.assertEqual(rec["args_bytes"], add_args)
            self.assertEqual(rec["tile_id"], tid - 8)
            self.assertEqual(rec["tile_count"], 26)
            self.assertEqual(rec["variant_idx"], add_vidx)
            self.assertGreater(len(rec["wait_tasks"]), 0)

        # AICPU binary control blob also encodes full per-task variant_idx, io_slots, args_bytes, wait_tasks.
        plan_ac = compile_program(
            prog,
            CompileRequest(
                target=TargetSpec.ascend_950(),
                execution_backend="aicpu",
                op_constraints={"matmul": {"TILE_M": 128, "TILE_N": 128}, "add": {"TILE_ROWS": 10}},
            ),
        )
        dec_ac = decode_control_blob(plan_ac.launch_spec.control_blob)
        self.assertEqual(dec_ac["backend"], "aicpu")
        self.assertEqual(len(dec_ac["aicpu_tasks"]), 34)
        self.assertEqual(dec_ac["aicpu_tasks"][0]["io_slots"], mm_slots)
        self.assertEqual(dec_ac["aicpu_tasks"][0]["args_bytes"], mm_args)
        self.assertEqual(dec_ac["aicpu_tasks"][0]["variant_idx"], mm_vidx)

        # Generated backend kernel source is a real AST-valid @triton_dist.jit worker kernel body.
        src = generate_backend_kernel_source(plan.launch_spec)
        tree = ast.parse(src)
        fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        self.assertIn("decentralized_worker_kernel", fn_names)
        self.assertIn("matmul_compute(ios, args, tileid, tilecnt,", src)
        self.assertIn("add_compute(ios, args, tileid, tilecnt,", src)
        self.assertNotIn("import *", src)

    def test_q3_2_all_supported_ops_constexprs_match_jit_signatures_and_stream_weight_parity(self):
        """Q3 #2: Every TD op in SUPPORTED_OPS matches real JIT constexpr signature; EP AscendC honestly rejected."""
        from unittest import mock

        target = TargetSpec.ascend_950()
        ascendc_ep_ops = {"moe_metadata_exchange", "moe_dispatch", "moe_combine"}
        for op in sorted(SUPPORTED_OPS):
            prob = _sample_region_for_op(op, target)
            if op in ascendc_ep_ops:
                with mock.patch(
                    "triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader._load_module",
                    side_effect=RuntimeError("no prebuilt ascendc tiling ext in _prebuilt/"),
                ):
                    sol = resolve_region(prob)
                self.assertTrue(hasattr(sol, "failed_predicate"), f"EP AscendC op={op} must not fabricate args on host")
                self.assertEqual(sol.failed_predicate, "ascendc_native_tiler_unavailable")
                continue
            sol = resolve_region(prob)
            self.assertFalse(hasattr(sol, "failed_predicate"), f"op={op} unexpectedly rejected: {sol}")
            art = emit_artifact(sol.ref, target_name=target.name)
            self.assertEqual(len(art.required_symbols), 1, f"op={op} missing required_symbol")
            mod_path, fn_name = art.required_symbols[0].split(":", 1)
            mod = importlib.import_module(mod_path)
            fn = getattr(mod, fn_name)
            py_fn = getattr(fn, "fn", fn)
            sig = inspect.signature(py_fn)
            expected_constexprs = {
                p.name for p in sig.parameters.values() if "constexpr" in str(p.annotation)
            }
            self.assertEqual(
                set(art.constexprs.keys()),
                expected_constexprs,
                f"constexpr mismatch for op={op} ({fn_name}): got {sorted(art.constexprs)} vs {sorted(expected_constexprs)}",
            )

        # STREAM_WEIGHT exact parity with baseline tasks/linear.py::codegen_matmul_colmajor using real OpTask.
        import torch
        from triton_dist.mega_kernel_ascend.core.task_base import OpTask
        from triton_dist.mega_kernel_ascend.models_blade.tasks.linear import codegen_matmul_colmajor
        from triton_dist.mega_kernel_ascend.models_blade.tensor_meta import ShapeTensor

        # Small 1 MiB weight (16x4096 @ 128x4096^T): baseline STREAM_WEIGHT is False!
        g_small = GraphBuilder(entry="small_w")
        xs = g_small.input("x", (16, 4096), DType.BF16)
        ws = g_small.weight("w", (128, 4096), DType.BF16)
        g_small.output("y", g_small.matmul(xs, ws, colmajor_b=True, name="y"))
        plan_s = compile_program(g_small.finish(), CompileRequest(target=target))
        sol_s = next(iter(plan_s.variants.values()))
        base_code_s = codegen_matmul_colmajor(
            OpTask(
                op_id=0,
                op_type="matmul_colmajor",
                io_tensors=[[ShapeTensor((16, 4096), torch.bfloat16), ShapeTensor((128, 4096), torch.bfloat16)], []],
                extra_params={},
                inner_block=sol_s.ref.inner_block,
            )
        )
        self.assertIn("STREAM_WEIGHT=False", base_code_s)
        self.assertIs(sol_s.ref.inner_block["STREAM_WEIGHT"], False)
        self.assertEqual(sol_s.ref.inner_block["BLOCK_SIZE_K"], 2048)

        # Large >= 128 MiB weight (16x6144 @ 12288x6144^T = 144 MiB): baseline STREAM_WEIGHT is True!
        g_large = GraphBuilder(entry="large_w")
        xl = g_large.input("x", (16, 6144), DType.BF16)
        wl = g_large.weight("w", (12288, 6144), DType.BF16)
        g_large.output("y", g_large.matmul(xl, wl, colmajor_b=True, name="y"))
        plan_l = compile_program(g_large.finish(), CompileRequest(target=target))
        sol_l = next(iter(plan_l.variants.values()))
        base_code_l = codegen_matmul_colmajor(
            OpTask(
                op_id=0,
                op_type="matmul_colmajor",
                io_tensors=[[ShapeTensor((16, 6144), torch.bfloat16), ShapeTensor((12288, 6144), torch.bfloat16)], []],
                extra_params={},
                inner_block=sol_l.ref.inner_block,
            )
        )
        self.assertIn("STREAM_WEIGHT=True", base_code_l)
        self.assertIs(sol_l.ref.inner_block["STREAM_WEIGHT"], True)

    def test_q3_3_workspaces_abi_sizes_io_slots_and_gm_scratch_reuse(self):
        """Q3 #3: all_reduce io_slots len=4, all_gather stage=ws*m*n*es, EP comm formula, finalize 128MiB reuse."""
        target = TargetSpec.ascend_950()

        # 1. all_reduce: io_slots == [input, stage, sync, output], sync == (ws + tilecnt) * 16 * 4.
        g_ar = GraphBuilder(entry="ar_io")
        x = g_ar.input("x", (16, 1024), DType.BF16)
        (y,) = g_ar.op("all_reduce", (x,), (("y", (16, 1024), DType.BF16),), attrs={"world_size": 8})
        g_ar.output("y", y)
        plan_ar = compile_program(g_ar.finish(), CompileRequest(target=target))
        entry0 = next(iter(plan_ar.schedule.worker_queues.values()))[0]
        self.assertEqual(len(entry0.io_slots), 4)
        self.assertEqual(entry0.io_slots[0], plan_ar.memory.value_to_slot_id[x.id])
        self.assertEqual(entry0.io_slots[3], plan_ar.memory.value_to_slot_id[y.id])
        stage_pool, _, stage_bytes = plan_ar.launch_spec.slot_offsets[entry0.io_slots[1]]
        sync_pool, _, sync_bytes = plan_ar.launch_spec.slot_offsets[entry0.io_slots[2]]
        self.assertIs(stage_pool, MemoryPool.SHMEM_RECYCLABLE)
        self.assertIs(sync_pool, MemoryPool.SHMEM_PERSISTENT)
        self.assertEqual(stage_bytes, 16 * 1024 * 2)
        self.assertEqual(sync_bytes, (8 + 8) * 16 * 4)

        # 2. all_gather: stage bytes == world_size * M * N * elem_size (matches collective.py:66-68).
        g_ag = GraphBuilder(entry="ag_stage")
        xa = g_ag.input("x", (8, 512), DType.BF16)
        (ya,) = g_ag.op("all_gather", (xa,), (("y", (8, 512 * 8), DType.BF16),), attrs={"world_size": 8})
        g_ag.output("y", ya)
        plan_ag = compile_program(g_ag.finish(), CompileRequest(target=target))
        ag_entry = next(iter(plan_ag.schedule.worker_queues.values()))[0]
        self.assertEqual(len(ag_entry.io_slots), 4)
        self.assertEqual(plan_ag.launch_spec.slot_offsets[ag_entry.io_slots[1]][2], 8 * 8 * 512 * 2)

        # 3. Q3_v2 #5: all_reduce rejects tile_count != world_size; TD finalize has no phantom 128MiB scratch.
        with self.assertRaises(CompilationFailure) as ctx_ar:
            compile_program(
                g_ar.finish(),
                CompileRequest(target=target, op_constraints={"all_reduce": {"tile_count": 4}}),
            )
        self.assertEqual(ctx_ar.exception.detail.failed_predicate, "collective_protocol")

        g_fin = GraphBuilder(entry="two_finalize")
        fx = g_fin.input("fx", (64, 1024), DType.BF16)
        fr = g_fin.input("fr", (64,), DType.INT32)
        fs1 = g_fin.input("fs1", (8, 1024), DType.BF16)
        fs = g_fin.input("fs", (8, 8), DType.FP32)
        fe = g_fin.input("fe", (8, 8), DType.INT32)
        fin_attrs = {"topk": 8, "routed_scaling_factor": 2.5}
        (o1,) = g_fin.op("moe_finalize_routing_v2", (fx, fr, fs1, fs, fe), (("o1", (8, 1024), DType.BF16),), attrs=fin_attrs)
        (o2,) = g_fin.op("moe_finalize_routing_v2", (fx, fr, o1, fs, fe), (("o2", (8, 1024), DType.BF16),), attrs=fin_attrs)
        g_fin.output("o2", o2)
        plan_fin = compile_program(g_fin.finish(), CompileRequest(target=target, memory_reuse=True))
        for sol in plan_fin.variants.values():
            # Only the 2 tiny 64B null_skip2/null_bias workspaces (no 128 MiB phantom scratch!).
            self.assertLess(sum(ws.nbytes for ws in sol.workspaces), 1024)

        # 4. Q3_v2 #1/#2: index_rows BLOCK_M==1 + 4-word args; arg_max_v2 workspace + int INPUT_TYPE;
        #    add_rms_norm enable_fp_fusion=False; scatter_update in-place alias shares input 0 slot + WAR/RAW edges.
        idx_sol = resolve_region(_sample_region_for_op("index_rows", target))
        self.assertEqual(idx_sol.ref.inner_block["BLOCK_M"], 1)
        self.assertEqual(len(idx_sol.packed_args), 16)
        am_sol = resolve_region(_sample_region_for_op("arg_max_v2", target))
        self.assertEqual(am_sol.ref.inner_block["INPUT_TYPE"], 1)
        self.assertEqual(len(am_sol.workspaces), 1)
        arn_art = emit_artifact(resolve_region(_sample_region_for_op("add_rms_norm", target)).ref, target_name=target.name)
        self.assertEqual(arn_art.compiler_options["enable_fp_fusion"], False)

        g_sc = GraphBuilder(entry="scatter_inplace")
        dst = g_sc.input("dst", (16, 64), DType.BF16)
        idx = g_sc.input("idx", (4,), DType.INT64)
        src_v = g_sc.input("src", (4, 64), DType.BF16)
        other = g_sc.input("other", (16, 64), DType.BF16)
        pre_read = g_sc.add(dst, other, name="pre_read")
        (sc_out,) = g_sc.op("scatter_update", (dst, idx, src_v), (("sc_out", (16, 64), DType.BF16),))
        post_read = g_sc.add(sc_out, pre_read, name="post_read")
        g_sc.output("post_read", post_read)
        prog_sc = g_sc.finish()
        plan_sc = compile_program(prog_sc, CompileRequest(target=target))
        self.assertEqual(plan_sc.memory.value_to_slot_id[sc_out.id], plan_sc.memory.value_to_slot_id[dst.id])
        pre_tids = {t.task_id for t in plan_sc.tasks if t.op_id == prog_sc.ops[0].id}
        sc_tasks = [t for t in plan_sc.tasks if t.op_id == prog_sc.ops[1].id]
        post_tasks = [t for t in plan_sc.tasks if t.op_id == prog_sc.ops[2].id]
        for st in sc_tasks:
            self.assertTrue(pre_tids.issubset(set(st.predecessors)))
        sc_tids = {t.task_id for t in sc_tasks}
        for pt in post_tasks:
            self.assertTrue(sc_tids.issubset(set(pt.predecessors)))

        # 5. Q3_v2 #4: Session with image_cache but missing compiled image fails with DispatchNotPreparedError.
        with tempfile.TemporaryDirectory() as tmp:
            cache = CompiledImageCache(Path(tmp))
            sess_missing = Session(executor=lambda _s, _b, _id, _img: None, image_cache=cache, image_compiler=None)
            sess_missing.register_program(prog_sc)
            b_io = 16 * 64 * 2
            s_bufs = {
                "dst": (0x10000, b_io, None),
                "idx": (0x20000, 4 * 8, None),
                "src": (0x30000, 4 * 64 * 2, None),
                "other": (0x40000, b_io, None),
                "post_read": (0x50000, b_io, None),
            }
            sess_missing.prepare("scatter_inplace", CompileRequest(target=target), s_bufs)
            sess_missing.freeze()
            with self.assertRaises(DispatchNotPreparedError):
                sess_missing.run("scatter_inplace")
            sess_missing.close()

    def test_q3_4_and_5_binding_lifecycle_alias_guard_prepare_hit_and_state_war_order(self):
        """Q3 #4 & #5: zero owner leak on 1000 rebinds, reject x==y alias, prepare cache hit rebinds, WAR order."""
        # Two-op graph: op0 reads kv@v0, op1 writes kv@v1 -> op1 tasks MUST depend on all op0 tasks!
        g = GraphBuilder(entry="state_war")
        x = g.input("x", (16, 64), DType.BF16)
        idx = g.input("idx", (16,), DType.INT64)
        kv0 = g.state("kv", (16, 64), DType.BF16)
        y = g.add(x, kv0, name="y")                                        # op0 reads kv@v0
        (kv1,) = g.op("scatter_update", (kv0, idx, x), (), state_updates=("kv",))  # op1 writes kv@v1
        g.output("y", y)
        prog = g.finish()

        plan = compile_program(prog, CompileRequest(target=TargetSpec.ascend_950()))
        op0_tasks = [t.task_id for t in plan.tasks if t.op_id == prog.ops[0].id]
        op1_tasks = [t for t in plan.tasks if t.op_id == prog.ops[1].id]
        self.assertGreater(len(op0_tasks), 0)
        for t1 in op1_tasks:
            for t0_id in op0_tasks:
                self.assertIn(t0_id, t1.predecessors, "WAR violation: state writer does not wait for prior reader")

        nbytes = 16 * 64 * 2
        exec_ptrs: list[int] = []
        sess = Session(executor=lambda spec, binds, sid, _img: exec_ptrs.append(binds[plan.memory.value_to_slot_id[x.id]].data_ptr))
        sess.register_program(prog)
        bufs1 = {
            "x": (0x10000, nbytes, object()),
            "idx": (0x18000, 16 * 8, object()),
            "y": (0x20000, nbytes, object()),
            "kv": (0x30000, nbytes, object()),
        }
        prep1 = sess.prepare("state_war", CompileRequest(target=TargetSpec.ascend_950()), bufs1)

        # Illegal exact alias between non-state external slots x and y must be rejected!
        with self.assertRaisesRegex(ValueError, "illegal external address overlap"):
            sess.run("state_war", named_buffers={"x": (0x20000, nbytes, object())})

        # prepare() cache hit MUST rebind to the caller's newly passed buffers!
        bufs2 = {
            "x": (0x40000, nbytes, object()),
            "idx": (0x48000, 16 * 8, object()),
            "y": (0x50000, nbytes, object()),
            "kv": (0x60000, nbytes, object()),
        }
        prep2 = sess.prepare("state_war", CompileRequest(target=TargetSpec.ascend_950()), bufs2)
        self.assertIs(prep1, prep2)
        self.assertEqual(prep2.instance.bindings[plan.memory.value_to_slot_id[x.id]].data_ptr, 0x40000)

        # Rebinding 1000 times must keep retained_owners constant (no leak!).
        sess.freeze()
        base_owners = len(prep2.instance.retained_owners)
        for i in range(1000):
            sess.run("state_war", named_buffers={"x": (0x100000 + i * 0x1000, nbytes, f"req_{i}")})
        self.assertEqual(len(prep2.instance.retained_owners), base_owners)
        self.assertEqual(len(exec_ptrs), 1000)
        sess.close()

    def test_l1a_dtype_layout_and_unknown_constraint_predicates(self):
        target = TargetSpec.ascend_950()
        g_fp32 = GraphBuilder(entry="fp32_add")
        a = g_fp32.input("a", (16, 64), DType.FP32)
        b = g_fp32.input("b", (16, 64), DType.FP32)
        g_fp32.output("c", g_fp32.add(a, b, name="c"))
        with self.assertRaises(CompilationFailure) as ctx:
            compile_program(g_fp32.finish(), CompileRequest(target=target))
        self.assertEqual(ctx.exception.detail.failed_predicate, "dtype_abi")

        g_col = GraphBuilder(entry="col_add")
        ac = g_col.input("a", (16, 64), DType.BF16, layout=Layout.COL_MAJOR)
        bc = g_col.input("b", (16, 64), DType.BF16, layout=Layout.COL_MAJOR)
        g_col.output("c", g_col.add(ac, bc, name="c"))
        with self.assertRaises(CompilationFailure) as ctx:
            compile_program(g_col.finish(), CompileRequest(target=target))
        self.assertEqual(ctx.exception.detail.failed_predicate, "layout_abi")

        g_ok = GraphBuilder(entry="ok_add")
        ao = g_ok.input("a", (16, 64), DType.BF16)
        bo = g_ok.input("b", (16, 64), DType.BF16)
        g_ok.output("c", g_ok.add(ao, bo, name="c"))
        with self.assertRaises(CompilationFailure) as ctx:
            compile_program(g_ok.finish(), CompileRequest(target=target, op_constraints={"add": {"TYPO_PIN": 8}}))
        self.assertEqual(ctx.exception.detail.failed_predicate, "unknown_constraint")

    def test_two_level_view_chain_and_tile_n_608_and_compile_cache_and_quarantine(self):
        target = TargetSpec.ascend_950()
        # 2-level view chain
        g = GraphBuilder(entry="chained_view")
        x = g.input("x", (256, 512), DType.BF16)
        w = g.weight("w", (512, 512), DType.BF16)
        r = g.input("r", (128, 512), DType.BF16)
        y = g.matmul(x, w, name="y")
        offset_a = 128 * 512 * 2
        y1 = g.view(y, shape=(128, 512), byte_offset=offset_a, name="y_slice")
        y2 = g.view(y1, shape=(128, 512), name="y_slice_alias")
        g.output("z", g.add(y2, r, name="z"))
        prog = g.finish()
        plan = compile_program(
            prog,
            CompileRequest(target=target, op_constraints={"matmul": {"TILE_M": 128, "TILE_N": 128}, "add": {"TILE_ROWS": 128}}),
        )
        self.assertEqual([t for t in plan.tasks if t.op_id == prog.ops[1].id][0].predecessors, (4, 5, 6, 7))
        self.assertEqual(plan.memory.slot_offsets[y2.id][1], plan.memory.slot_offsets[y.id][1] + offset_a)

        # TILE_N=608 colmajor
        g_608 = GraphBuilder(entry="tile_n_608")
        x2 = g_608.input("x", (16, 1024), DType.BF16)
        w2 = g_608.weight("w", (1216, 1024), DType.BF16)
        g_608.output("y", g_608.matmul(x2, w2, colmajor_b=True, name="y"))
        plan_608 = compile_program(
            g_608.finish(),
            CompileRequest(target=target, op_constraints={"matmul_colmajor": {"TILE_M": 16, "TILE_N": 608}}),
        )
        self.assertEqual(next(iter(plan_608.variants.values())).tile_count, 2)

        # ascendc_extern real symbol import + non-blocking CompiledImageCache
        asc_spec = LaunchSpec(
            backend="decentralized",
            image_identity="img_asc",
            schedule=plan.schedule,
            slot_offsets=plan.launch_spec.slot_offsets,
            linked_artifacts=(
                LinkedArtifactSpec(
                    "v_asc",
                    "dtile_ascendc_moe_dispatch",
                    "aiv",
                    "ascendc_extern",
                    ("triton_dist.mega_kernel_ascend.kernels.ascendc.device:dtile_ascendc_moe_dispatch",),
                ),
            ),
        )
        asc_src = generate_backend_kernel_source(asc_spec)
        ast.parse(asc_src)
        self.assertIn("ascendc_device.call('dtile_ascendc_moe_dispatch', [ios, args, tileid, tilecnt])", asc_src)
        k1 = dispatch_image_key(asc_spec, asc_src, toolchain_identity="tc-v1")
        k2 = dispatch_image_key(asc_spec, asc_src, toolchain_identity="tc-v2")
        self.assertNotEqual(k1, k2)

        with tempfile.TemporaryDirectory() as tmp:
            cache = CompiledImageCache(Path(tmp))
            with self.assertRaises(DispatchNotPreparedError):
                cache.get_or_compile(k1, lambda: "never", require_cached=True)
            cache.get_or_compile(k2, lambda: "img2")
            started, release = threading.Event(), threading.Event()
            cnt = 0

            def _slow():
                nonlocal cnt
                cnt += 1
                started.set()
                release.wait(timeout=5.0)
                return "img1"

            t1 = threading.Thread(target=lambda: cache.get_or_compile(k1, _slow))
            t1.start()
            self.assertTrue(started.wait(timeout=2.0))
            self.assertEqual(cache.get_or_compile(k2, lambda: "bad", require_cached=True), ("img2", True))
            t2 = threading.Thread(target=lambda: cache.get_or_compile(k1, _slow))
            t2.start()
            release.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertEqual(cnt, 1)

        # DeviceUnavailableError + quarantine owner retention
        T = SymDim("T", min_val=1, max_val=1024)
        g_q = GraphBuilder(entry="q_test")
        qx = g_q.input("x", (T, 64), DType.BF16)
        qr = g_q.input("r", (T, 64), DType.BF16)
        g_q.output("y", g_q.add(qx, qr, name="y"))
        pq = g_q.finish()
        n_io = 16 * 64 * 2
        qbufs = {"x": (0x10000, n_io, ["x"]), "r": (0x20000, n_io, ["r"]), "y": (0x30000, n_io, ["y"])}
        s_nodev = Session(executor=None)
        s_nodev.register_program(pq)
        s_nodev.prepare("q_test", CompileRequest(target=target, dim_bindings={"T": 16}), qbufs)
        s_nodev.freeze()
        with self.assertRaises(DeviceUnavailableError):
            s_nodev.run("q_test", dim_bindings={"T": 16})
        s_nodev.close()

        def _boom(_spec, _binds, _sid, _img):
            raise RuntimeError("fault")

        s_q = Session(executor=_boom)
        s_q.register_program(pq)
        prep = s_q.prepare("q_test", CompileRequest(target=target, dim_bindings={"T": 16}), qbufs)
        with self.assertRaisesRegex(RuntimeError, "fault"):
            s_q.run("q_test", dim_bindings={"T": 16})
        self.assertTrue(prep.instance.is_quarantined)
        with self.assertRaises(QuarantinedInstanceError):
            s_q.run("q_test", dim_bindings={"T": 16})
        n_own = len(prep.instance.retained_owners)
        self.assertEqual(n_own, 3)
        s_q.close()
        self.assertEqual(len(prep.instance.retained_owners), n_own)

    def test_session_accepts_pre_derived_weights_without_l3_callback(self):
        """Q5 #4: L3 Session accepts pre-derived weights directly without L3->L4 callbacks."""
        import triton_dist.mega_kernel_ascend.models_blade.serving as serving_pkg

        self.assertFalse(hasattr(serving_pkg, "WeightDeriverRegistry"))
        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="derived_weights_prog")
        x = g.input("x", (16, 64), DType.BF16)
        wa = g.weight("layer0.part_a", (64, 64), DType.BF16, weight_layout="split_a")
        wb = g.weight("layer0.part_b", (64, 64), DType.BF16, weight_layout="split_b")
        w_plain = g.weight("layer0.plain_w", (64, 64), DType.BF16, weight_layout="mxfp8")
        h = g.matmul(x, wa, name="h")
        h2 = g.matmul(h, wb, name="h2")
        out = g.matmul(h2, w_plain, name="out")
        g.output("out", out)
        prog = g.finish()

        w_nbytes = 64 * 64 * 2
        pre_derived = {
            "layer0.part_a": (0x200000, w_nbytes, "shared_src"),
            "layer0.part_b": (0x200000 + w_nbytes, w_nbytes, "shared_src"),
            "layer0.plain_w": (0x300000, w_nbytes, "direct_mxfp8"),
        }
        io_bufs = {
            "x": (0x10000, 16 * 64 * 2, "in_x"),
            "out": (0x20000, 16 * 64 * 2, "out_y"),
        }
        sess = Session(executor=lambda _s, _b, _id, _img: None)
        sess.register_program(prog)
        with self.assertRaises(KeyError):
            sess.prepare("derived_weights_prog", CompileRequest(target=target), io_bufs, weight_buffers={"layer0.plain_w": pre_derived["layer0.plain_w"]})
        prep = sess.prepare("derived_weights_prog", CompileRequest(target=target), io_bufs, weight_buffers=pre_derived)
        sid_a = prep.plan.memory.value_to_slot_id[wa.id]
        sid_b = prep.plan.memory.value_to_slot_id[wb.id]
        sid_p = prep.plan.memory.value_to_slot_id[w_plain.id]
        self.assertEqual(prep.instance.bindings[sid_a].data_ptr, 0x200000)
        self.assertEqual(prep.instance.bindings[sid_b].data_ptr, 0x200000 + w_nbytes)
        self.assertEqual(prep.instance.bindings[sid_p].data_ptr, 0x300000)
        sess.close()

    def test_shmem_persistent_and_recyclable_disjoint_single_heap_layout(self):
        """Q5 #3 & Q5_v2 #4: SHMEM_PERSISTENT [0, prefix) disjoint from SHMEM_RECYCLABLE; stages mutually disjoint."""
        from triton_dist.mega_kernel_ascend.models_blade.planning.memory import SHMEM_PREFIX_BYTES

        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="multi_ar_shmem")
        h = g.input("x", (16, 1024), DType.BF16)
        for i in range(4):
            (h,) = g.op("all_reduce", (h,), ((f"ar_{i}", (16, 1024), DType.BF16),), attrs={"world_size": 8})
        g.output("y", h)
        plan = compile_program(g.finish(), CompileRequest(target=target, memory_reuse=True))

        pers_ranges = [
            (off, off + nbytes)
            for pool, off, nbytes in plan.launch_spec.slot_offsets.values()
            if pool is MemoryPool.SHMEM_PERSISTENT
        ]
        recy_ranges = [
            (off, off + nbytes)
            for pool, off, nbytes in plan.launch_spec.slot_offsets.values()
            if pool is MemoryPool.SHMEM_RECYCLABLE
        ]
        self.assertEqual(len(pers_ranges), 4)
        self.assertEqual(len(recy_ranges), 4)
        self.assertLessEqual(plan.memory.pool_bytes[MemoryPool.SHMEM_PERSISTENT], SHMEM_PREFIX_BYTES)
        for p_lo, p_hi in pers_ranges:
            self.assertGreaterEqual(p_lo, 0)
            self.assertLessEqual(p_hi, SHMEM_PREFIX_BYTES)
            for r_lo, r_hi in recy_ranges:
                self.assertGreaterEqual(r_lo, SHMEM_PREFIX_BYTES)
                self.assertTrue(p_hi <= r_lo or r_hi <= p_lo, f"SHMEM overlap: {(p_lo, p_hi)} vs {(r_lo, r_hi)}")
        # Collective stages must NOT overlap each other (remote-read safety without cross-rank handshake).
        for i, (a_lo, a_hi) in enumerate(recy_ranges):
            for b_lo, b_hi in recy_ranges[i + 1 :]:
                self.assertTrue(a_hi <= b_lo or b_hi <= a_lo, f"collective stage overlap: {(a_lo, a_hi)} vs {(b_lo, b_hi)}")

    def test_variant_dedup_distinguishes_different_inner_blocks_for_same_op(self):
        """Q5_v2 #5: Two `add` ops with col width 512 vs 2048 emit 2 distinct linked_artifacts and variant_idx."""
        target = TargetSpec.ascend_950()
        g = GraphBuilder(entry="two_width_adds")
        a1 = g.input("a1", (16, 512), DType.BF16)
        b1 = g.input("b1", (16, 512), DType.BF16)
        a2 = g.input("a2", (16, 2048), DType.BF16)
        b2 = g.input("b2", (16, 2048), DType.BF16)
        o1 = g.add(a1, b1, name="o1")
        o2 = g.add(a2, b2, name="o2")
        g.output("o1", o1)
        g.output("o2", o2)
        prog = g.finish()

        plan = compile_program(prog, CompileRequest(target=target))
        self.assertEqual(len(plan.launch_spec.linked_artifacts), 2)
        v0 = plan.variants[prog.ops[0].id].ref
        v1 = plan.variants[prog.ops[1].id].ref
        self.assertNotEqual(v0.inner_block, v1.inner_block)
        self.assertNotEqual(v0.variant_id, v1.variant_id)
        decoded = decode_control_blob(plan.launch_spec.control_blob)
        vidxs = {e["variant_idx"] for entries in decoded["worker_queues"].values() for e in entries}
        self.assertEqual(vidxs, {0, 1})


if __name__ == "__main__":
    unittest.main()
