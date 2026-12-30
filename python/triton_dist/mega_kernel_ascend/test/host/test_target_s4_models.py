# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host tests for S4 / Q4_v2: Direct-GraphIR GLM 5.2 (Target + 3 MTP forms + TP/EP) and RankMixer litmus test."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from triton_dist.mega_kernel_ascend.models_blade.ir import GraphBuilder, Value
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program import (
    build_glm52_mtp_fused_extend_program,
    build_glm52_mtp_hidden_only_program,
    build_glm52_mtp_recurrent_program,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.target_program import (
    Glm52Config,
    Glm52WeightBinder,
    build_glm52_target_program,
)
from triton_dist.mega_kernel_ascend.models_blade.models.rankmixer import (
    RankMixerConfig,
    build_rankmixer_program,
)
from triton_dist.mega_kernel_ascend.models_blade.operators import UnsupportedRegion
from triton_dist.mega_kernel_ascend.models_blade.planning import (
    CompilationFailure,
    CompileRequest,
    compile_program,
)
from triton_dist.mega_kernel_ascend.models_blade.runtime import (
    CompiledImageCache,
    generate_backend_kernel_source,
)
from triton_dist.mega_kernel_ascend.models_blade.serving import Session
from triton_dist.mega_kernel_ascend.models_blade.target import (
    DType,
    MemoryPool,
    TargetSpec,
    dsm_policy,
)

MODELS_BLADE_ROOT = Path(__file__).resolve().parents[2] / "models_blade"


def _compact_glm52_cfg(*, tp_size: int = 1, tp_rank: int = 0, ep_size: int = 1, ep_rank: int = 0) -> Glm52Config:
    """4-layer GLM 5.2 config (1 Dense + 3 MoE layers) preserving true kernel head & MoE routing ABIs."""
    return Glm52Config(
        hidden_size=1024,
        vocab_size=2048,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        intermediate_size=1024,
        moe_intermediate_size=512,
        num_attention_heads=16,
        q_lora_rank=256,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=128,
        index_topk_freq=2,
        index_skip_topk_offset=1,
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=8,
        num_nextn_predict_layers=1,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
    )


def _dummy_buffers_for_plan(plan) -> tuple[dict[str, tuple[int, int, object]], dict[str, tuple[int, int, object]]]:
    io_bufs: dict[str, tuple[int, int, object]] = {}
    w_bufs: dict[str, tuple[int, int, object]] = {}
    cursor = 0x100000
    prog = plan.program
    for vid in prog.inputs:
        name = prog.values[vid].name
        nbytes = prog.values[vid].type.nbytes()
        io_bufs[name] = (cursor, nbytes, f"in:{name}")
        cursor += ((nbytes + 4095) // 4096) * 4096
    for out_name, vid in prog.outputs.items():
        if out_name not in io_bufs:
            nbytes = prog.values[vid].type.nbytes()
            io_bufs[out_name] = (cursor, nbytes, f"out:{out_name}")
            cursor += ((nbytes + 4095) // 4096) * 4096
    for sname, sport in prog.states.items():
        nbytes = sport.type.nbytes()
        io_bufs[sname] = (cursor, nbytes, f"state:{sname}")
        cursor += ((nbytes + 4095) // 4096) * 4096
    for wname, wspec in prog.weights.items():
        nbytes = prog.values[wspec.value_id].type.nbytes()
        w_bufs[wname] = (cursor, nbytes, f"weight:{wname}")
        cursor += ((nbytes + 4095) // 4096) * 4096
    return io_bufs, w_bufs


def _probe_program_capability_gaps(program, target: TargetSpec) -> tuple[set[str], dict[str, str]]:
    """Test-only helper: probe every distinct op in ``program`` through L2 compile_program."""
    supported: set[str] = set()
    unsupported: dict[str, str] = {}
    seen: set[str] = set()
    for op in program.ops:
        if op.op in seen:
            continue
        seen.add(op.op)
        mg = GraphBuilder(entry=f"probe_{op.op}")
        in_vals: list[Value] = []
        for idx, vid in enumerate(op.inputs):
            v = program.values[vid]
            if v.kind == "weight":
                in_vals.append(mg.weight(f"w{idx}", v.type.concrete_shape(), v.type.dtype))
            else:
                in_vals.append(mg.input(f"in{idx}", v.type.concrete_shape(), v.type.dtype))
        out_specs = tuple(
            (f"out{idx}", program.values[vid].type.concrete_shape(), program.values[vid].type.dtype)
            for idx, vid in enumerate(op.outputs)
        )
        outs = mg.op(op.op, in_vals, out_specs, attrs=dict(op.attrs))
        for idx, ov in enumerate(outs):
            mg.output(f"o{idx}", ov)
        try:
            compile_program(mg.finish(), CompileRequest(target=target))
            supported.add(op.op)
        except CompilationFailure as exc:
            unsupported[op.op] = exc.reason
    return supported, unsupported


class TargetS4ModelsTests(unittest.TestCase):
    def test_glm52_target_4_layer_matrix_tp_ep_and_both_backends(self):
        """4-layer GLM 5.2 (Dense+MoE) across (T,TP,EP) in {(1,1,1),(8,1,1),(8,8,1),(8,1,8)} on both backends."""
        target = TargetSpec.ascend_950()
        matrix = ((1, 1, 1), (8, 1, 1), (8, 8, 1), (8, 1, 8))

        for tokens, tp, ep in matrix:
            cfg = _compact_glm52_cfg(tp_size=tp, ep_size=ep)
            prog = build_glm52_target_program(cfg, tokens=tokens, num_blocks=64, block_size=128)
            op_names = [op.op for op in prog.ops]

            self.assertIn("gather_v2", op_names)
            self.assertIn("kv_quant_sparse_flash_attention", op_names)
            self.assertIn("quant_lightning_indexer", op_names)
            self.assertIn("matmul_lmhead", op_names)
            self.assertIn("final_hidden", prog.outputs)
            self.assertIn("logits", prog.outputs)
            self.assertEqual(op_names.count("quant_lightning_indexer"), 2)

            if tp > 1:
                self.assertIn("all_reduce", op_names)
                self.assertIn("all_gather", op_names)
            else:
                self.assertNotIn("all_reduce", op_names)
                self.assertNotIn("all_gather", op_names)

            if ep > 1:
                self.assertIn("moe_metadata_exchange", op_names)
                self.assertIn("moe_dispatch", op_names)
                self.assertIn("moe_combine", op_names)
                self.assertIn("moe_finalize_routing_v2", op_names)
            else:
                self.assertIn("grouped_matmul_gateup_swiglu_ub", op_names)
                self.assertIn("grouped_matmul_finalize_ub", op_names)

            for backend in ("decentralized", "aicpu"):
                if ep > 1:
                    # Q5 #2: EP AscendC extern ops honestly fail without native C++ host tiler.
                    from unittest import mock

                    with mock.patch(
                        "triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader._load_module",
                        side_effect=RuntimeError("no prebuilt ascendc tiling ext in _prebuilt/"),
                    ):
                        with self.assertRaises(CompilationFailure) as ctx_ep:
                            compile_program(prog, CompileRequest(target=target, execution_backend=backend))
                    self.assertEqual(ctx_ep.exception.stage, "operators")
                    self.assertIsInstance(ctx_ep.exception.detail, UnsupportedRegion)
                    self.assertEqual(ctx_ep.exception.detail.failed_predicate, "ascendc_native_tiler_unavailable")
                    continue
                plan = compile_program(prog, CompileRequest(target=target, execution_backend=backend))
                self.assertEqual(plan.cost_report.status, "NotEstimated")
                self.assertGreater(plan.cost_report.task_count, 50)
                self.assertEqual(len(plan.schedule.ordered_task_ids), plan.cost_report.task_count)
                for vid, val in prog.values.items():
                    if val.kind == "op_out" and val.pin_no_reuse:
                        self.assertIs(plan.memory.slot_offsets[vid][0], MemoryPool.PERSISTENT_GM)
                        self.assertNotIn(vid, plan.memory.reused_values)
                    elif val.kind == "state":
                        self.assertIs(plan.memory.slot_offsets[vid][0], MemoryPool.EXTERNAL)
                        self.assertNotIn(vid, plan.memory.reused_values)
                src = generate_backend_kernel_source(plan.launch_spec)
                ast.parse(src)
                self.assertNotIn("import *", src)

    def test_q4_1_2_3_kernel_ios_abi_math_fields_rank_plan_key_and_zero_diag_overhead(self):
        """Q4 #1, #2, #3: exact kernel ios counts/constexprs, routed_scale, rank in plan_key, zero diag GM."""
        target = TargetSpec.ascend_950()

        # 1. Build real full-scale 4-layer GLM 5.2 (hidden=6144, vocab=154880, 256 experts, top-8)!
        real_cfg = Glm52Config(num_hidden_layers=4, first_k_dense_replace=1)
        prog_real = build_glm52_target_program(real_cfg, tokens=8, num_blocks=16, block_size=128)
        plan_real = compile_program(prog_real, CompileRequest(target=target, execution_backend="decentralized"))

        # Verify exact kernel ios slot counts & constexprs for the critical GLM ops flagged in Q4 #1!
        op_slot_counts: dict[str, set[int]] = {}
        op_id_to_name = {i: op.op for i, op in enumerate(prog_real.ops)}
        for entries in plan_real.schedule.worker_queues.values():
            for e in entries:
                op_slot_counts.setdefault(op_id_to_name[e.op_id], set()).add(len(e.io_slots))

        self.assertEqual(op_slot_counts["kv_quant_sparse_flash_attention"], {6})
        self.assertEqual(op_slot_counts["quant_lightning_indexer"], {12})
        self.assertEqual(op_slot_counts["add_rms_norm"], {6})
        self.assertEqual(op_slot_counts["layer_norm_v4"], {7})
        self.assertEqual(op_slot_counts["grouped_matmul_gateup_swiglu_ub"], {12})
        self.assertEqual(op_slot_counts["moe_gating_topk"], {7})
        self.assertEqual(op_slot_counts["dynamic_quant_v2"], {4})

        # Verify ZERO placeholder g.const values remain in GLM target semantic IR (Q4_v2 #3).
        self.assertEqual([v.name for v in prog_real.values.values() if v.kind == "const"], [])

        # Verify exact critical constexprs, args byte lengths, tile counts, FP32 k_norm weights & routed_scaling_factor.
        for op in prog_real.ops:
            sol = plan_real.variants[op.id]
            if op.op == "kv_quant_sparse_flash_attention":
                self.assertEqual(sol.ref.inner_block["BM"], 64)
                self.assertEqual(sol.ref.inner_block["BN"], 128)
                self.assertEqual(sol.ref.inner_block["GR"], 16)
                self.assertEqual(sol.ref.inner_block["QUERY_DTYPE_STR"], "bf16")
                self.assertEqual(sol.ref.inner_block["KV_DTYPE_STR"], "fp8")
                self.assertEqual(len(sol.packed_args), 10 * 4)
                # 64 heads / BM=64 -> 1 head_group, 8 tokens -> 8 tiles; args[0]=B=1, args[6..9]=(3, 128, 16, 64).
                self.assertEqual(sol.tile_count, 8)
                unpacked = struct.unpack("<10I", sol.packed_args)
                self.assertEqual(unpacked[0], 1)
                self.assertEqual(unpacked[6:10], (3, 128, 16, 64))
            elif op.op == "rms_norm_rope_scatter":
                self.assertEqual(sol.ref.inner_block["BLOCK_N"], 128)
                self.assertEqual(len(sol.packed_args), 5 * 4)
                self.assertEqual(sol.tile_count % 2, 0)
            elif op.op == "indexer_rope":
                self.assertEqual(len(sol.packed_args), 10 * 4)
            elif op.op == "add_rms_norm":
                # Real add_rms_norm.rows plugin selects REDUCTION_MODE=1, BLOCK_N=64 for GLM width=6144, T<=16.
                self.assertEqual(sol.ref.inner_block["REDUCTION_MODE"], 1)
                self.assertEqual(sol.ref.inner_block["BLOCK_N"], 64)
            elif op.op == "rms_norm":
                self.assertEqual(len(sol.packed_args), 12 * 4)
            elif op.op == "dynamic_quant_v2":
                self.assertIs(sol.ref.inner_block["IS_SYMMETRICAL"], False)
                m_arg, n_arg, _tr_arg = struct.unpack("<3I", sol.packed_args)
                # Q5_v2 #1: indexer query is flattened to 2D (tokens * heads, 128), NOT (tokens, 4096)!
                self.assertEqual(n_arg, real_cfg.index_head_dim)
                self.assertIn(m_arg, (8, 8 * real_cfg.index_n_heads))
            elif op.op == "quant_lightning_indexer":
                self.assertEqual(len(sol.packed_args), 11 * 4)
                self.assertEqual(sol.ref.inner_block["QUERY_ROWS"], 2)
                self.assertEqual(sol.ref.inner_block["BLOCK_S2"], 128)
                self.assertEqual(sol.ref.inner_block["BLOCK_G"], 32)
            elif op.op == "grouped_matmul_finalize_ub":
                self.assertAlmostEqual(op.attrs["routed_scale"], 2.5)
                self.assertEqual(len(sol.packed_args), 80)
                self.assertAlmostEqual(struct.unpack("<8Qfiii", sol.packed_args)[8], 2.5, places=5)

        self.assertIs(prog_real.weights["model.layers.0.self_attn.indexer.k_norm.weight"].type.dtype, DType.FP32)
        self.assertIs(prog_real.weights["model.layers.0.self_attn.indexer.k_norm.bias"].type.dtype, DType.FP32)

        # 2. Q4 #2 & Q5 #2: EP=8 direct GraphIR carries distinct ep_rank attrs and honestly fails without native tiler;
        #    non-EP MoE TD ops (grouped_matmul_w4a8, swiglu_group_quant, moe_finalize_routing_v2) keep 9/7/8 slots.
        p_ep0 = build_glm52_target_program(_compact_glm52_cfg(ep_size=8, ep_rank=0), tokens=8, num_blocks=16)
        p_ep3 = build_glm52_target_program(_compact_glm52_cfg(ep_size=8, ep_rank=3), tokens=8, num_blocks=16)
        self.assertNotEqual(
            [op.attrs.get("rank") for op in p_ep0.ops if op.op == "moe_dispatch"],
            [op.attrs.get("rank") for op in p_ep3.ops if op.op == "moe_dispatch"],
        )
        from unittest import mock

        with mock.patch(
            "triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc._ext_loader._load_module",
            side_effect=FileNotFoundError("no ascendc tiling ext found in _prebuilt/"),
        ):
            with self.assertRaises(CompilationFailure) as ctx_ep0:
                compile_program(p_ep0, CompileRequest(target=target))
            self.assertEqual(ctx_ep0.exception.detail.failed_predicate, "ascendc_native_tiler_unavailable")

        # Standalone non-EP MoE graph verifies exact 9/7/8 io_slots + valid non-zero tail meta.
        g_moe = GraphBuilder(entry="standalone_moe_slots")
        mx_q = g_moe.input("x_q", (64, 1024), DType.FP8_E4M3)
        mx_s = g_moe.input("x_s", (64, 16, 2), DType.UINT8)
        mw_gu = g_moe.weight("w_gu", (8, 16, 16, 16, 32), DType.UINT8, weight_layout="reference_w4")
        ms_gu = g_moe.weight("s_gu", (8, 256, 16, 2), DType.UINT8, weight_layout="mxscale")
        m_gl = g_moe.input("gl", (8,), DType.INT64)
        m_act = g_moe.input("act", (9,), DType.INT32)
        m_dep = g_moe.input("dep", (8,), DType.INT64)
        m_ridx = g_moe.input("ridx", (64,), DType.INT32)
        m_skip = g_moe.input("skip", (8, 1024), DType.BF16)
        m_rw = g_moe.input("rw", (8, 8), DType.FP32)
        m_eidx = g_moe.input("eidx", (8, 8), DType.INT32)
        m_gu, m_rdy = g_moe.op(
            "grouped_matmul_w4a8",
            (mx_q, mw_gu, m_gl, mx_s, ms_gu, m_act, m_dep),
            (("gu", (64, 256), DType.BF16), ("rdy1", (8,), DType.INT64)),
        )
        m_aq, m_as, m_orig, m_rdy2 = g_moe.op(
            "swiglu_group_quant",
            (m_gu, m_gl, m_rdy),
            (
                ("aq", (64, 128), DType.FP8_E4M3),
                ("as", (64, 2, 2), DType.UINT8),
                ("orig", (64, 128), DType.BF16),
                ("rdy2", (8,), DType.INT64),
            ),
        )
        m_fin_in = g_moe.input("fin_in", (64, 1024), DType.BF16)
        (m_fin,) = g_moe.op(
            "moe_finalize_routing_v2",
            (m_fin_in, m_ridx, m_skip, m_rw, m_eidx),
            (("fin", (8, 1024), DType.BF16),),
            attrs={"topk": 8, "routed_scaling_factor": 2.5},
        )
        g_moe.output("fin", m_fin)
        g_moe.output("aq", m_aq)
        g_moe.output("as", m_as)
        g_moe.output("rdy2", m_rdy2)
        p_moe = g_moe.finish()
        plan_moe = compile_program(p_moe, CompileRequest(target=target))
        moe_slots: dict[str, set[int]] = {}
        moe_names = {i: op.op for i, op in enumerate(p_moe.ops)}
        for entries in plan_moe.schedule.worker_queues.values():
            for e in entries:
                moe_slots.setdefault(moe_names[e.op_id], set()).add(len(e.io_slots))
        self.assertEqual(moe_slots["grouped_matmul_w4a8"], {9})
        self.assertEqual(moe_slots["swiglu_group_quant"], {7})
        self.assertEqual(moe_slots["moe_finalize_routing_v2"], {8})
        fin_meta = struct.unpack("<29q", plan_moe.variants[p_moe.ops[2].id].packed_args)
        self.assertGreater(fin_meta[7], 0)

        # Q5_v2 #4: TP8 multi-layer GLM keeps collective SHMEM_RECYCLABLE stages mutually disjoint
        # (remote-read safety without cross-rank completion handshake) and disjoint from SHMEM_PERSISTENT.
        p_tp0 = build_glm52_target_program(_compact_glm52_cfg(tp_size=8, tp_rank=0), tokens=8, num_blocks=16)
        p_tp2 = build_glm52_target_program(_compact_glm52_cfg(tp_size=8, tp_rank=2), tokens=8, num_blocks=16)
        plan_tp0 = compile_program(p_tp0, CompileRequest(target=target, memory_reuse=True))
        self.assertNotEqual(plan_tp0.plan_key, compile_program(p_tp2, CompileRequest(target=target)).plan_key)
        tp_stages = [
            (off, off + nbytes)
            for pool, off, nbytes in plan_tp0.launch_spec.slot_offsets.values()
            if pool is MemoryPool.SHMEM_RECYCLABLE
        ]
        self.assertGreater(len(tp_stages), 2)
        for i, (a_lo, a_hi) in enumerate(tp_stages):
            for b_lo, b_hi in tp_stages[i + 1 :]:
                self.assertTrue(a_hi <= b_lo or b_hi <= a_lo, f"TP8 collective stage overlap: {(a_lo, a_hi)} vs {(b_lo, b_hi)}")

        # Q4_v2 #4: missing mandatory numeric attrs return structured UnsupportedRegion (no silent fallback).
        g_missing = GraphBuilder(entry="missing_attr")
        mx = g_missing.input("x", (16, 64), DType.BF16)
        (my,) = g_missing.op("all_reduce", (mx,), (("y", (16, 64), DType.BF16),))
        g_missing.output("y", my)
        with self.assertRaises(CompilationFailure) as ctx_ma:
            compile_program(g_missing.finish(), CompileRequest(target=target))
        self.assertEqual(ctx_ma.exception.detail.failed_predicate, "missing_attr")

        # 3. Q4 #3: diagnostic taps add ZERO runtime GM overhead (removing diagnostics changes 0 bytes).
        g_with = GraphBuilder(entry="diag_check")
        x1 = g_with.input("x", (64, 128), DType.BF16)
        w1 = g_with.weight("w", (128, 128), DType.BF16)
        r1 = g_with.input("r", (64, 128), DType.BF16)
        m1 = g_with.matmul(x1, w1, name="m")
        g_with.record("mid_tap", m1)
        g_with.output("o", g_with.add(m1, r1, name="o"))
        p_with = g_with.finish()

        g_without = GraphBuilder(entry="diag_check")
        x2 = g_without.input("x", (64, 128), DType.BF16)
        w2 = g_without.weight("w", (128, 128), DType.BF16)
        r2 = g_without.input("r", (64, 128), DType.BF16)
        m2 = g_without.matmul(x2, w2, name="m")
        g_without.output("o", g_without.add(m2, r2, name="o"))
        p_without = g_without.finish()

        self.assertEqual(
            dict(compile_program(p_with, CompileRequest(target=target)).memory.pool_bytes),
            dict(compile_program(p_without, CompileRequest(target=target)).memory.pool_bytes),
        )

    def test_q4_4_runtime_import_isolation_in_fresh_subprocess(self):
        """Q4 #4: Importing target_program, mtp_program, and rankmixer loads ZERO legacy modules."""
        code = (
            "import sys\n"
            "import triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.target_program\n"
            "import triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.mtp_program\n"
            "import triton_dist.mega_kernel_ascend.models_blade.models.rankmixer\n"
            "forbidden = (\n"
            "    'triton_dist.mega_kernel_ascend.core',\n"
            "    'triton_dist.mega_kernel_ascend.models_blade.model_builder',\n"
            "    'triton_dist.mega_kernel_ascend.models_blade.providers',\n"
            "    'triton_dist.mega_kernel_ascend.models_blade.tiling',\n"
            "    'triton_dist.mega_kernel_ascend.models_blade.op_builders',\n"
            "    'triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder',\n"
            "    'triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime',\n"
            ")\n"
            "leaked = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]\n"
            "assert not leaked, f'legacy modules leaked at runtime: {leaked}'\n"
            "print('ISOLATED_OK')\n"
        )
        env = dict(os.environ)
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env["ASCEND_RT_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"subprocess failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("ISOLATED_OK", proc.stdout)

    def test_glm52_cross_page_kv_weight_derivers_and_session_lifecycle(self):
        """Q5_v2 #2: Real GLM MLA weight derivers execute end-to-end through Session.prepare()."""
        import torch

        cfg = _compact_glm52_cfg()
        prog = build_glm52_target_program(cfg, tokens=200, num_blocks=16, block_size=128)
        plan = compile_program(prog, CompileRequest(target=TargetSpec.ascend_950()))
        self.assertGreater(len(plan.memory.reused_values), 0)

        io_bufs, direct_w_bufs = _dummy_buffers_for_plan(plan)
        # Replace w_kc / w_vc entries with real packed kv_b_proj.weight torch tensors so Session derives them!
        checkpoint_weights: dict[str, object] = {}
        derived_layers: set[str] = set()
        for wname, wspec in prog.weights.items():
            if wspec.weight_layout in ("mla_kc", "mla_vc"):
                src_key = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                if src_key not in checkpoint_weights:
                    checkpoint_weights[src_key] = torch.zeros(
                        (cfg.local_num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank),
                        dtype=torch.bfloat16,
                    )
                    derived_layers.add(src_key)
            else:
                checkpoint_weights[wname] = direct_w_bufs[wname]

        # Raw checkpoint kv_b_proj without L4 Glm52WeightBinder MUST fail loudly in L3 Session!
        sess_no_derive = Session(executor=lambda _s, _b, _id, _img: None)
        sess_no_derive.register_program(prog)
        with self.assertRaises(KeyError):
            sess_no_derive.prepare(
                "glm52_target", CompileRequest(target=TargetSpec.ascend_950()), io_bufs, weight_buffers=checkpoint_weights
            )
        sess_no_derive.close()

        binder = Glm52WeightBinder()
        resolved_weights = binder.resolve(checkpoint_weights, prog.weights)
        with tempfile.TemporaryDirectory() as tmp:
            cache = CompiledImageCache(Path(tmp))
            exec_hits: list[int] = []
            sess = Session(
                executor=lambda spec, binds, sid, _img: exec_hits.append(len(binds)),
                image_cache=cache,
                image_compiler=lambda spec, src: ("compiled_img", len(src)),
            )
            sess.register_program(prog)
            # Session.prepare() must fail loudly if weight_buffers are omitted!
            with self.assertRaisesRegex(ValueError, "weight_buffers"):
                sess.prepare("glm52_target", CompileRequest(target=TargetSpec.ascend_950()), io_bufs)
            prep = sess.prepare(
                "glm52_target",
                CompileRequest(target=TargetSpec.ascend_950()),
                io_bufs,
                weight_buffers=resolved_weights,
            )
            # Shared kv_b_proj.weight sources are preserved in caller checkpoint_weights (no in-place del mutation)
            # and a second Glm52WeightBinder can bind the exact same dict cleanly.
            for src_key in derived_layers:
                self.assertIn(src_key, checkpoint_weights)
            resolved_second = Glm52WeightBinder().resolve(checkpoint_weights, prog.weights)
            self.assertEqual(set(resolved_second.keys()), set(resolved_weights.keys()))
            kc_spec = prog.weights["model.layers.0.self_attn.w_kc"]
            vc_spec = prog.weights["model.layers.0.self_attn.w_vc"]
            self.assertEqual(
                prep.instance.bindings[prep.plan.memory.value_to_slot_id[kc_spec.value_id]].nbytes,
                kc_spec.type.nbytes(),
            )
            self.assertEqual(
                prep.instance.bindings[prep.plan.memory.value_to_slot_id[vc_spec.value_id]].nbytes,
                vc_spec.type.nbytes(),
            )
            self.assertIsNotNone(prep.instance.compiled_image)
            sess.freeze()
            res1 = sess.run("glm52_target")
            self.assertIn("logits", res1.outputs)
            self.assertIn("final_hidden", res1.outputs)
            in_nbytes = io_bufs["input_ids"][1]
            res2 = sess.run("glm52_target", named_buffers={"input_ids": (0x90000000, in_nbytes, "new_ids")})
            self.assertEqual(res2.completion.generation, 2)
            self.assertEqual(len(exec_hits), 2)
            sess.close()

    def test_glm52_all_three_mtp_forms_compile_both_backends(self):
        target = TargetSpec.ascend_950()
        cfg = _compact_glm52_cfg()

        p_hidden = build_glm52_mtp_hidden_only_program(cfg, tokens=4, num_blocks=16)
        self.assertEqual(p_hidden.values[p_hidden.outputs["final_hidden_states"]].type.concrete_shape(), (4, cfg.hidden_size))
        ops_h = [op.op for op in p_hidden.ops]
        self.assertNotIn("matmul_lmhead", ops_h)
        self.assertNotIn("arg_max_v2", ops_h)
        self.assertNotIn("draft_token_ids", p_hidden.states)
        self.assertIn("final_hidden_states", p_hidden.outputs)

        p_rec = build_glm52_mtp_recurrent_program(
            cfg, batch_size=2, num_spec_steps=3, num_blocks=16, return_step_logits=True
        )
        ops_r = [op.op for op in p_rec.ops]
        self.assertEqual(ops_r.count("quant_lightning_indexer"), 1)
        self.assertEqual(ops_r.count("matmul_lmhead"), 3)
        self.assertEqual(ops_r.count("arg_max_v2"), 3)
        self.assertEqual(len(p_rec.states["draft_token_ids"].versions), 4)
        self.assertEqual(len(p_rec.states[f"mtp.layer.{cfg.effective_mtp_layer_start}.kv_cache"].versions), 4)
        self.assertIn("step_2_logits", p_rec.outputs)

        p_fused = build_glm52_mtp_fused_extend_program(cfg, num_spec_steps=3, num_blocks=16)
        ops_f = [op.op for op in p_fused.ops]
        self.assertEqual(ops_f.count("quant_lightning_indexer"), 2)
        self.assertIn("first_hidden_states", p_fused.outputs)
        self.assertIn("first_topk_indices", p_fused.outputs)
        self.assertIn("recurrent_topk_indices", p_fused.outputs)

        for prog in (p_hidden, p_rec, p_fused):
            for backend in ("decentralized", "aicpu"):
                plan = compile_program(prog, CompileRequest(target=target, execution_backend=backend))
                self.assertEqual(len(plan.schedule.ordered_task_ids), plan.cost_report.task_count)
                ast.parse(generate_backend_kernel_source(plan.launch_spec))
                # Verify scatter_update_scalar has exact 3 io_slots ([data, updates, out]) & 4-word args!
                for op in prog.ops:
                    if op.op == "scatter_update_scalar":
                        self.assertEqual(len(plan.variants[op.id].packed_args), 16)

    def test_rankmixer_non_llm_litmus_and_honest_capability_gap_audit(self):
        target = TargetSpec.ascend_950()

        cfg = RankMixerConfig(num_features=22, embedding_dim=16, dim_multiplier=2, num_layers=2, hash_size=64)
        prog = build_rankmixer_program(cfg, batch_size=37)
        self.assertEqual(prog.states, {})
        self.assertEqual(set(prog.outputs), {"logits", "probs"})
        self.assertEqual(prog.values[prog.outputs["logits"]].type.concrete_shape(), (37,))
        self.assertEqual(prog.values[prog.outputs["probs"]].type.concrete_shape(), (37,))
        self.assertEqual(sum(1 for op in prog.ops if op.op == "token_mix"), 2)

        with self.assertRaises(CompilationFailure) as ctx:
            compile_program(prog, CompileRequest(target=target))
        self.assertEqual(ctx.exception.stage, "operators")
        self.assertIsInstance(ctx.exception.detail, UnsupportedRegion)

        supported, unsupported = _probe_program_capability_gaps(prog, target)
        self.assertEqual(supported, {"gather_v2", "add", "matmul_colmajor"})
        self.assertEqual(
            set(unsupported),
            {"grouped_linear", "token_mix", "bias_activation", "layer_norm_inference", "sigmoid"},
        )

        cfg_wide = RankMixerConfig(num_features=8, embedding_dim=16, dim_multiplier=32, num_layers=1, hash_size=32)
        prog_wide = build_rankmixer_program(cfg_wide, batch_size=37)
        sup_w, unsup_w = _probe_program_capability_gaps(prog_wide, target)
        self.assertIn("layer_norm_v4", sup_w)
        self.assertNotIn("layer_norm_inference", unsup_w)

    def test_q5_1_glm_td_operators_host_oracle_parity_across_t_1_8_200(self):
        """Q5 #1: Host Oracle parity comparing L1-A tile_count/packed_args/inner_block vs baseline tiling plugins."""
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.operators import (
            RegionProblem,
            RegionTensor,
            resolve_region,
        )
        from triton_dist.mega_kernel_ascend.models_blade.tensor_meta import ShapeTensor
        from triton_dist.mega_kernel_ascend.models_blade.tiling import (
            HardwareProfile,
            TilingProblem,
            TilingRequest,
            get_tiling_spec,
        )
        from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request

        target = TargetSpec.ascend_950()
        hw = HardwareProfile.pinned("950")
        rt = lambda name, shape, dt=DType.BF16, w=False: RegionTensor(name, shape, dt, is_weight=w)

        for T in (1, 8, 200):
            # 1. scatter_update: K == T (updates rows), NOT cache rows (2048)!
            sc_sol = resolve_region(
                RegionProblem(
                    "sc", "scatter_update",
                    (rt("cache", (2048, 128), DType.FP8_E4M3), rt("idx", (T,), DType.INT32), rt("upd", (T, 128), DType.FP8_E4M3)),
                    (rt("out", (2048, 128), DType.FP8_E4M3),),
                    target,
                )
            )
            sc_base = resolve_request(
                get_tiling_spec("scatter_update.rows"),
                TilingProblem(
                    op_type="scatter_update",
                    inputs=(ShapeTensor((2048, 128), torch.float8_e4m3fn), ShapeTensor((T,), torch.int32), ShapeTensor((T, 128), torch.float8_e4m3fn)),
                    outputs=(ShapeTensor((2048, 128), torch.float8_e4m3fn),),
                    hardware=hw,
                    intended_block_dim=28,
                ),
                TilingRequest(
                    inner_block={
                        "BLOCK_M": sc_sol.ref.inner_block["BLOCK_M"],
                        "BLOCK_N": sc_sol.ref.inner_block["BLOCK_N"],
                    },
                    tile_geometry={"TILE_ROWS": sc_sol.tile_geometry["TILE_ROWS"]},
                ),
            )
            self.assertEqual(sc_sol.tile_count, sc_base.runtime.tilecnt)
            self.assertEqual(sc_sol.packed_args, sc_base.packed_args)
            self.assertEqual(struct.unpack("<3I", sc_sol.packed_args)[0], T)
            self.assertEqual(dict(sc_sol.ref.inner_block)["BLOCK_M"], sc_base.selection.inner_block["BLOCK_M"])
            self.assertEqual(dict(sc_sol.ref.inner_block)["BLOCK_N"], sc_base.selection.inner_block["BLOCK_N"])

            # 2. dynamic_quant_v2: asymmetric default, 4th offset workspace slot, exact packed_args & inner_block.
            dq_sol = resolve_region(
                RegionProblem(
                    "dq", "dynamic_quant_v2",
                    (rt("x", (T, 128), DType.BF16),),
                    (rt("y", (T, 128), DType.FP8_E4M3), rt("s", (T,), DType.FP32)),
                    target,
                )
            )
            dq_base = resolve_request(
                get_tiling_spec("dynamic_quant_v2.rows"),
                TilingProblem(
                    op_type="dynamic_quant_v2",
                    inputs=(ShapeTensor((T, 128), torch.bfloat16),),
                    outputs=(ShapeTensor((T, 128), torch.float8_e4m3fn), ShapeTensor((T,), torch.float32), ShapeTensor((T,), torch.float32)),
                    hardware=hw,
                    intended_block_dim=28,
                    semantic_attrs={"is_symmetrical": False},
                ),
                TilingRequest(tile_geometry={"TILE_ROWS": dq_sol.tile_geometry["TILE_ROWS"]}),
            )
            self.assertEqual(dq_sol.tile_count, dq_base.runtime.tilecnt)
            self.assertEqual(dq_sol.packed_args, dq_base.packed_args)
            self.assertIs(dq_sol.ref.inner_block["IS_SYMMETRICAL"], False)
            self.assertEqual(dq_sol.ref.inner_block["BLOCK_M"], dq_base.selection.inner_block["BLOCK_M"])
            self.assertEqual(dq_sol.ref.inner_block["BLOCK_N"], dq_base.selection.inner_block["BLOCK_N"])
            self.assertEqual(len(dq_sol.workspaces), 1)
            self.assertEqual(dq_sol.workspaces[0].name, "offset")

            # 3. moe_gating_topk: structural invariant (workers - 1) * NATIVE_ROWS + NATIVE_TAIL == T, all > 0,
            #    and prepared_bias workspace >= T * 256 * 4.
            mg_sol = resolve_region(
                RegionProblem(
                    "mg", "moe_gating_topk",
                    (rt("logits", (T, 256), DType.FP32), rt("bias", (256,), DType.FP32)),
                    (rt("w", (T, 8), DType.FP32), rt("idx", (T, 8), DType.INT32), rt("sc", (T, 256), DType.FP32)),
                    target,
                )
            )
            nr = mg_sol.ref.inner_block["NATIVE_ROWS"]
            nt = mg_sol.ref.inner_block["NATIVE_TAIL"]
            self.assertGreater(nr, 0)
            self.assertGreater(nt, 0)
            self.assertGreater(mg_sol.tile_count, 0)
            self.assertEqual((mg_sol.tile_count - 1) * nr + nt, T)
            bias_ws = [ws for ws in mg_sol.workspaces if ws.name == "prepared_bias"][0]
            self.assertGreaterEqual(bias_ws.nbytes, T * 256 * 4)

            # 4. moe_sort_expertidx_and_token_count: tilecnt == 1, exact 13-word packed_args & BLOCK_SORT/BLOCK_E.
            n_total = T * 8
            ws_len = ((n_total + 7) // 8 * 8) * 2 + 257
            ms_sol = resolve_region(
                RegionProblem(
                    "ms", "moe_sort_expertidx_and_token_count",
                    (rt("idx", (T, 8), DType.INT32),),
                    (rt("ord", (ws_len,), DType.INT32), rt("inv", (n_total,), DType.INT32), rt("cum", (256,), DType.INT64), rt("act", (257,), DType.INT32)),
                    target,
                )
            )
            ms_base = resolve_request(
                get_tiling_spec("moe_sort_expertidx.1d"),
                TilingProblem(
                    op_type="moe_sort_expertidx_and_token_count",
                    inputs=(ShapeTensor((T, 8), torch.int32),),
                    outputs=(ShapeTensor((ws_len,), torch.int32), ShapeTensor((n_total,), torch.int32), ShapeTensor((256,), torch.int64), ShapeTensor((257,), torch.int32)),
                    hardware=hw,
                    intended_block_dim=28,
                ),
                TilingRequest(),
            )
            self.assertEqual(ms_sol.tile_count, ms_base.runtime.tilecnt)
            self.assertEqual(ms_sol.tile_count, 1)
            self.assertEqual(ms_sol.packed_args, ms_base.packed_args)
            self.assertEqual(ms_sol.ref.inner_block["BLOCK_SORT"], ms_base.selection.inner_block["BLOCK_SORT"])
            self.assertEqual(ms_sol.ref.inner_block["BLOCK_E"], ms_base.selection.inner_block["BLOCK_E"])

            # 5. kv_quant_sparse_flash_attention: exact 10-word packed_args, tilecnt, BM/BN/GR & KV_DTYPE_STR=='fp8'.
            kv_sol = resolve_region(
                RegionProblem(
                    "kv", "kv_quant_sparse_flash_attention",
                    (
                        rt("k", (16, 128, 1, 656), DType.FP8_E4M3),
                        rt("topk", (1, T, 1, 2048), DType.INT32),
                        rt("q", (1, T, 64, 576), DType.BF16),
                        rt("akv", (1,), DType.INT32),
                        rt("bt", (1, 16), DType.INT32),
                    ),
                    (rt("out", (1, T, 64, 512), DType.BF16),),
                    target,
                    attrs={"softmax_scale": 256**-0.5, "sparse_mode": 3},
                )
            )
            kv_base = resolve_request(
                get_tiling_spec("kv_quant_sparse_flash_attention.query"),
                TilingProblem(
                    op_type="kv_quant_sparse_flash_attention",
                    inputs=(
                        ShapeTensor((16, 128, 1, 656), torch.float8_e4m3fn),
                        ShapeTensor((1, T, 1, 2048), torch.int32),
                        ShapeTensor((1, T, 64, 576), torch.bfloat16),
                        ShapeTensor((1,), torch.int32),
                        ShapeTensor((1, 16), torch.int32),
                    ),
                    outputs=(ShapeTensor((1, T, 64, 512), torch.bfloat16),),
                    hardware=hw,
                    intended_block_dim=28,
                    semantic_attrs={"layout_kv": "PA_BSND", "block_size": 128, "sparse_mode": 3},
                ),
                TilingRequest(),
            )
            self.assertEqual(kv_sol.tile_count, kv_base.runtime.tilecnt)
            self.assertEqual(kv_sol.packed_args, kv_base.packed_args)
            self.assertEqual(kv_sol.ref.inner_block["BM"], kv_base.selection.inner_block["BM"])
            self.assertEqual(kv_sol.ref.inner_block["BN"], kv_base.selection.inner_block["BN"])
            self.assertEqual(kv_sol.ref.inner_block["GR"], kv_base.selection.inner_block["GR"])
            self.assertEqual(kv_sol.ref.inner_block["KV_DTYPE_STR"], "fp8")

            # 6. quant_lightning_indexer: exact 11-word packed_args, tilecnt & inner_block parity!
            qli_sol = resolve_region(
                RegionProblem(
                    "qli", "quant_lightning_indexer",
                    (
                        rt("q", (1, T, 32, 128), DType.FP8_E4M3),
                        rt("k", (16, 128, 1, 128), DType.FP8_E4M3),
                        rt("w", (1, T, 32), DType.BF16),
                        rt("qs", (1, T, 32), DType.FP32),
                        rt("ks", (16, 128, 1), DType.FP32),
                        rt("aq", (1,), DType.INT32),
                        rt("ak", (1,), DType.INT32),
                        rt("bt", (1, 16), DType.INT32),
                    ),
                    (rt("topk", (1, T, 1, 2048), DType.INT32),),
                    target,
                    attrs={"topk": 2048, "sparse_mode": 3},
                )
            )
            qli_base = resolve_request(
                get_tiling_spec("quant_lightning_indexer.rows"),
                TilingProblem(
                    op_type="quant_lightning_indexer",
                    inputs=(
                        ShapeTensor((1, T, 32, 128), torch.float8_e4m3fn),
                        ShapeTensor((16, 128, 1, 128), torch.float8_e4m3fn),
                        ShapeTensor((1, T, 32), torch.bfloat16),
                        ShapeTensor((1, T, 32), torch.float32),
                        ShapeTensor((16, 128, 1), torch.float32),
                        ShapeTensor((1,), torch.int32),
                        ShapeTensor((1,), torch.int32),
                        ShapeTensor((1, 16), torch.int32),
                    ),
                    outputs=(
                        ShapeTensor((1, T, 1, 2048), torch.int32),
                        ShapeTensor((1, T, 1), torch.float32),
                        ShapeTensor((1, T, 1), torch.float32),
                        ShapeTensor((1, T, 1), torch.float32),
                    ),
                    hardware=hw,
                    intended_block_dim=28,
                    semantic_attrs={"key_layout": "PA_BSND", "sparse_count": 2048, "sparse_mode": 3, "indices_only": True},
                ),
                TilingRequest(),
            )
            self.assertEqual(qli_sol.tile_count, qli_base.runtime.tilecnt)
            self.assertEqual(qli_sol.packed_args, qli_base.packed_args)
            for k in ("BLOCK_S2", "BLOCK_D", "BLOCK_G", "BLOCK_TOPK", "BLOCK_TOPK_KEEP", "LOCAL_CAP"):
                self.assertEqual(qli_sol.ref.inner_block[k], qli_base.selection.inner_block[k], f"T={T} field={k}")

        # Q5_v2 #3: High-capacity QLI branch (T=80, num_blocks=200 -> QUERY_ROWS=4, LOCAL_CAP=0) parity!
        qli_big = resolve_region(
            RegionProblem(
                "qli_big", "quant_lightning_indexer",
                (
                    rt("q", (1, 80, 32, 128), DType.FP8_E4M3),
                    rt("k", (200, 128, 1, 128), DType.FP8_E4M3),
                    rt("w", (1, 80, 32), DType.BF16),
                    rt("qs", (1, 80, 32), DType.FP32),
                    rt("ks", (200, 128, 1), DType.FP32),
                    rt("aq", (1,), DType.INT32),
                    rt("ak", (1,), DType.INT32),
                    rt("bt", (1, 200), DType.INT32),
                ),
                (rt("topk", (1, 80, 1, 2048), DType.INT32),),
                target,
                attrs={"topk": 2048, "sparse_mode": 3},
            )
        )
        qli_big_base = resolve_request(
            get_tiling_spec("quant_lightning_indexer.rows"),
            TilingProblem(
                op_type="quant_lightning_indexer",
                inputs=(
                    ShapeTensor((1, 80, 32, 128), torch.float8_e4m3fn),
                    ShapeTensor((200, 128, 1, 128), torch.float8_e4m3fn),
                    ShapeTensor((1, 80, 32), torch.bfloat16),
                    ShapeTensor((1, 80, 32), torch.float32),
                    ShapeTensor((200, 128, 1), torch.float32),
                    ShapeTensor((1,), torch.int32),
                    ShapeTensor((1,), torch.int32),
                    ShapeTensor((1, 200), torch.int32),
                ),
                outputs=(
                    ShapeTensor((1, 80, 1, 2048), torch.int32),
                    ShapeTensor((1, 80, 1), torch.float32),
                    ShapeTensor((1, 80, 1), torch.float32),
                    ShapeTensor((1, 80, 12800), torch.float32),
                ),
                hardware=hw,
                intended_block_dim=28,
                semantic_attrs={"key_layout": "PA_BSND", "sparse_count": 2048, "sparse_mode": 3, "indices_only": True},
            ),
            TilingRequest(),
        )
        self.assertEqual(qli_big.tile_count, qli_big_base.runtime.tilecnt)
        self.assertEqual(qli_big.packed_args, qli_big_base.packed_args)
        self.assertEqual(qli_big.ref.inner_block["QUERY_ROWS"], 4)
        self.assertEqual(qli_big.ref.inner_block["LOCAL_CAP"], 0)
        for k in ("BLOCK_S2", "BLOCK_D", "BLOCK_G", "BLOCK_TOPK", "BLOCK_TOPK_KEEP", "LOCAL_CAP"):
            self.assertEqual(qli_big.ref.inner_block[k], qli_big_base.selection.inner_block[k], f"big field={k}")

        # Q5_v2 #1 & #3 negative capability predicates: 3D dynamic_quant_v2 & 32-expert gating/sort rejected!
        dq_3d = resolve_region(
            RegionProblem(
                "dq3d", "dynamic_quant_v2",
                (rt("x", (8, 32, 128), DType.BF16),),
                (rt("y", (8, 32, 128), DType.FP8_E4M3), rt("s", (8, 32, 1), DType.FP32)),
                target,
            )
        )
        self.assertIsInstance(dq_3d, UnsupportedRegion)
        self.assertEqual(dq_3d.failed_predicate, "rank_abi")

        gating_32 = resolve_region(
            RegionProblem(
                "g32", "moe_gating_topk",
                (rt("logits", (8, 32), DType.FP32), rt("bias", (32,), DType.FP32)),
                (rt("w", (8, 4), DType.FP32), rt("idx", (8, 4), DType.INT32), rt("sc", (8, 32), DType.FP32)),
                target,
            )
        )
        self.assertIsInstance(gating_32, UnsupportedRegion)
        self.assertEqual(gating_32.failed_predicate, "expert_abi")

        sort_32 = resolve_region(
            RegionProblem(
                "s32", "moe_sort_expertidx_and_token_count",
                (rt("idx", (8, 4), DType.INT32),),
                (rt("ord", (128,), DType.INT32), rt("inv", (32,), DType.INT32), rt("cum", (32,), DType.INT64), rt("act", (33,), DType.INT32)),
                target,
            )
        )
        self.assertIsInstance(sort_32, UnsupportedRegion)
        self.assertEqual(sort_32.failed_predicate, "sort_abi")

    def test_l4_models_zero_core_model_token_leaks(self):
        core_leaks: list[str] = []
        for pkg in sorted(dsm_policy.TARGET_SUBPACKAGES):
            for py in (MODELS_BLADE_ROOT / pkg).rglob("*.py"):
                text = py.read_text(encoding="utf-8").lower()
                if "rankmixer" in text or "glm5_2" in text:
                    core_leaks.append(str(py.relative_to(MODELS_BLADE_ROOT)))
        self.assertEqual(core_leaks, [], f"model tokens leaked into core packages: {core_leaks}")


if __name__ == "__main__":
    unittest.main()
