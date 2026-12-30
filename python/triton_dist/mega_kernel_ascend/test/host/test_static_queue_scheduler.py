# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests and offline IR/ISA audit for the static-queue decentralized runner."""

from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.kernels.elementwise import add_compute
from triton_dist.mega_kernel_ascend.kernels.matmul import matmul_compute
from triton_dist.mega_kernel_ascend.kernels.matmul_rope import matmul_rope_compute
from triton_dist.mega_kernel_ascend.models_blade.compiler import MEGA_BACKEND, ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    TaskSpec,
    build_static_schedule,
    compile_decentralized_kernel,
    generate_decentralized_kernel_src,
    validate_static_schedule_invariants,
)


def _dummy_fn(mode: str, symbol: str) -> DeviceFunction:
    class _FakeLib:
        pass

    lib = _FakeLib()
    lib.object_file = f"/tmp/{symbol}.o"
    lib.variants = ()
    lib.content_hash = f"hash_{symbol}"
    lib.symbol = symbol

    fn = object.__new__(DeviceFunction)
    object.__setattr__(fn, "library", lib)
    object.__setattr__(fn, "mode", mode)
    object.__setattr__(fn, "arch", "Ascend950PR_9579")
    object.__setattr__(fn, "variants", {})
    return fn


def _sample_ops() -> list[OpSpec]:
    return [
        OpSpec(op_id=0, name="cube_matmul", core_mode="aic", device_fn=_dummy_fn("aic", "op_aic")),
        OpSpec(op_id=1, name="vec_add", core_mode="aiv", device_fn=_dummy_fn("aiv", "op_aiv")),
        OpSpec(op_id=2, name="mix_rope", core_mode="mix", device_fn=_dummy_fn("mix", "op_mix")),
        OpSpec(op_id=3, name="ascendc_mix_rope", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
    ]


def _resolve_llvm_objdump() -> Path | None:
    env_bin = os.environ.get("LLVM_OBJDUMP", "").strip()
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        base = os.environ.get(var, "").strip()
        if base:
            candidate = Path(base) / "bin" / "llvm-objdump"
            if candidate.exists():
                return candidate
    found = shutil.which("llvm-objdump")
    return Path(found) if found else None


def _compile_ta_device_fn(
    fn, *, core: str, npu_target: GPUTarget, tmpdir: Path, symbol: str, constants: dict | None = None
) -> DeviceFunction:
    sig = {"ios": "u64", "args": "u64", "tileid": "i32", "tilecnt": "i32"}
    source_type = getattr(type(fn), "ASTSource", None)
    if source_type is not None and constants is not None:
        src = source_type(fn, {**sig, **dict.fromkeys(constants, "constexpr")}, constants)
    else:
        src = ASTSource(fn, sig)
    lib = triton.compile(
        src,
        target=npu_target,
        options={
            "disable_auto_inject_block_sync": True,
            "emit": "obj",
            "output_file": str(tmpdir / f"{symbol}.o"),
            "export_symbol": symbol,
        },
    )
    return DeviceFunction(lib, core, npu_target.arch)


@triton.jit
def _ta_matmul_wrapper(ios, args, tileid, tilecnt):
    matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M=16, BLOCK_SIZE_N=16, BLOCK_SIZE_K=16)


@triton.jit
def _ta_add_wrapper(ios, args, tileid, tilecnt):
    add_compute(ios, args, tileid, tilecnt, BLOCK_M=16, BLOCK_N=64)


def test_connected_mix_schedule_per_role_and_mix_leader():
    ops = _sample_ops()
    # Core group 0: Pure AIC -> MIX -> asymmetric AIV0 (2 tasks), AIV1 (0 pure tasks) -> MIX
    # Core group 1: empty worker queues on AIC/AIV, only participates in no tasks (verify asymmetric empty queues)
    tasks = [
        TaskSpec(task_id=10, op_name="cube_matmul", core_group=0, role="aic", ios_ptrs=(0x1000, 0x2000), args_bytes=b"\x01" * 16),
        TaskSpec(task_id=11, op_name="mix_rope", core_group=0, role="mix", deps=(10,), tile_id=0, tile_count=2),
        TaskSpec(task_id=12, op_name="vec_add", core_group=0, role="aiv0", deps=(11,)),
        TaskSpec(task_id=13, op_name="vec_add", core_group=0, role="aiv0", deps=(12,)),
        TaskSpec(task_id=14, op_name="ascendc_mix_rope", core_group=0, role="mix", deps=(13,)),
    ]

    sched_per_role = build_static_schedule(
        tasks, ops, num_core_groups=2, launch_mode="mix", completion_mode="per_role", slot_stride=16
    )
    assert sched_per_role.num_workers == 6
    # Group 0 AIC: [10, 11, 14]; AIV0: [11, 12, 13, 14]; AIV1: [11, 14]
    assert sched_per_role.worker_queues[0] == (10, 11, 14)
    assert sched_per_role.worker_queues[2] == (11, 12, 13, 14)
    assert sched_per_role.worker_queues[3] == (11, 14)
    # Group 1 workers empty
    assert sched_per_role.worker_queues[1] == ()
    assert sched_per_role.worker_queues[4] == ()
    assert sched_per_role.worker_queues[5] == ()
    # per_role allocates 3 slots per MIX task + 1 per pure task => 1 + 3 + 1 + 1 + 3 = 9 slots
    assert sched_per_role.num_completion_slots == 9
    assert len(sched_per_role.task_slots[11]) == 3
    assert len(sched_per_role.task_slots[10]) == 1
    assert sched_per_role.completion_buf.numel() == 9 * 16

    # Verify MIX task args/ios deduplicated to shared pointers across AIC/AIV0/AIV1 rows
    aic_t10_row = sched_per_role.task_table[0].tolist()
    assert aic_t10_row[1] != 0 and aic_t10_row[2] != 0

    sched_mix_leader = build_static_schedule(
        tasks, ops, num_core_groups=2, launch_mode="mix", completion_mode="mix_leader"
    )
    # mix_leader allocates 1 slot per MIX task => 5 slots total
    assert sched_mix_leader.num_completion_slots == 5
    assert len(sched_mix_leader.task_slots[11]) == 1
    assert sched_mix_leader.completion_buf.numel() == 5

    # Verify per-role debug delays and distinct MIX trace slots (AIC/AIV0/AIV1 -> +0/+1/+2)
    dbg_tasks = [
        TaskSpec(task_id=0, op_name="cube_matmul", core_group=0, role="aic", delay_iters=11, trace_slot=0),
        TaskSpec(task_id=1, op_name="mix_rope", core_group=0, role="mix", deps=(0,), role_delays=(100, 200, 300), trace_slot=1),
    ]
    dbg_sched = build_static_schedule(dbg_tasks, ops, num_core_groups=1, include_debug=True)
    assert dbg_sched.debug_table is not None and dbg_sched.trace_buf is not None
    # Trace slots used: 0 (task 0), 1/2/3 (task 1 AIC/AIV0/AIV1) => 4 entries * 10 i64s
    assert dbg_sched.trace_buf.numel() == 4 * 10
    rows = dbg_sched.debug_table.tolist()
    # Worker 0 (AIC): task 0 then task 1; Worker 1 (AIV0): task 1; Worker 2 (AIV1): task 1
    assert rows == [
        [0, 0, 11, 0],
        [1, 0, 100, 1],
        [1, 0, 200, 2],
        [1, 0, 300, 3],
    ]


def test_pure_aiv_schedule_allows_empty_and_unbalanced_queues():
    ops = [OpSpec(op_id=0, name="vec_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add")]
    tasks = [
        TaskSpec(task_id=0, op_name="vec_add", core_group=0, role="pure_aiv"),
        TaskSpec(task_id=1, op_name="vec_add", core_group=27, role="pure_aiv", deps=(0,)),
    ]
    sched = build_static_schedule(tasks, ops, num_core_groups=56, launch_mode="pure_aiv")
    assert sched.num_workers == 56
    assert sched.worker_queues[0] == (0,)
    assert sched.worker_queues[27] == (1,)
    assert sched.worker_queues[55] == ()


def test_negative_schedule_validation():
    ops = _sample_ops()

    # 1. Self-dependency
    with pytest.raises(ValueError, match="depend on itself"):
        build_static_schedule(
            [TaskSpec(task_id=0, op_name="vec_add", core_group=0, role="aiv0", deps=(0,))],
            ops, num_core_groups=1,
        )

    # 2. Missing dependency
    with pytest.raises(ValueError, match="missing dependency"):
        build_static_schedule(
            [TaskSpec(task_id=0, op_name="vec_add", core_group=0, role="aiv0", deps=(99,))],
            ops, num_core_groups=1,
        )

    # 3. Role mismatch: AIC op scheduled onto AIV0, AIV op onto AIC, MIX op in pure_aiv mode
    with pytest.raises(ValueError, match="role="):
        build_static_schedule(
            [TaskSpec(task_id=0, op_name="cube_matmul", core_group=0, role="aiv0")],
            ops, num_core_groups=1,
        )
    with pytest.raises(ValueError, match="role="):
        build_static_schedule(
            [TaskSpec(task_id=0, op_name="vec_add", core_group=0, role="aic")],
            ops, num_core_groups=1,
        )
    with pytest.raises(ValueError, match="pure_aiv mode"):
        build_static_schedule(
            [TaskSpec(task_id=0, op_name="mix_rope", core_group=0, role="mix")],
            [ops[2]], num_core_groups=4, launch_mode="pure_aiv",
        )

    # 4. Cross-worker cycle / MIX rendezvous deadlock:
    # Task 0 (MIX on grp0) waits on Task 1 (AIV0 on grp0), while Task 0 precedes Task 1 on AIV0!
    with pytest.raises(ValueError, match="Cycle|deadlock"):
        build_static_schedule(
            [
                TaskSpec(task_id=0, op_name="mix_rope", core_group=0, role="mix", deps=(1,)),
                TaskSpec(task_id=1, op_name="vec_add", core_group=0, role="aiv0"),
            ],
            ops, num_core_groups=1,
        )

    # 5. Cross-group dependency cycle (Task 0 -> Task 1 -> Task 0 via queue order)
    with pytest.raises(ValueError, match="Cycle|deadlock"):
        build_static_schedule(
            [
                TaskSpec(task_id=0, op_name="cube_matmul", core_group=0, role="aic", deps=(3,)),
                TaskSpec(task_id=1, op_name="cube_matmul", core_group=1, role="aic"),
                TaskSpec(task_id=2, op_name="vec_add", core_group=1, role="aiv0", deps=(0,)),
                TaskSpec(task_id=3, op_name="vec_add", core_group=1, role="aiv0"),
            ],
            ops, num_core_groups=2,
        )

    # 6. Duplicate task_id and out-of-range core_group
    with pytest.raises(ValueError, match="duplicate task_id"):
        build_static_schedule(
            [
                TaskSpec(task_id=5, op_name="vec_add", core_group=0, role="aiv0"),
                TaskSpec(task_id=5, op_name="vec_add", core_group=0, role="aiv1"),
            ],
            ops, num_core_groups=1,
        )
    with pytest.raises(ValueError, match="out of"):
        build_static_schedule(
            [TaskSpec(task_id=0, op_name="vec_add", core_group=2, role="aiv0")],
            ops, num_core_groups=2,
        )
    with pytest.raises(ValueError, match="role_delays"):
        build_static_schedule(
            [TaskSpec(task_id=0, op_name="mix_rope", core_group=0, role="mix", role_delays=(1, -2, 0))],
            ops, num_core_groups=1,
        )


def test_generated_caller_contains_no_aicpu_scheduling():
    ops = _sample_ops()
    src = generate_decentralized_kernel_src(ops, launch_mode="mix", emit_mix_sync=True)
    forbidden = (
        "testFunc",
        "wait_ts_ready",
        "query_ts_condition",
        "set_cond",
        "STAGE_AICPU_HS",
        "STAGE_QUIT",
        "AicLocal",
        "libaicpu_manager",
        "MegaKernelDriver",
        "TASK_RING_SIZE",
    )
    for token in forbidden:
        assert token not in src, f"Forbidden AICPU scheduler symbol {token!r} found in generated kernel"
    assert "global_block_idx_mix()" in src
    assert "_mix_entry_sync()" in src
    assert "_mix_exit_sync()" in src
    assert "dtile_ld_dev_u32" in src
    assert "dtile_st_dev_u32" in src
    assert "al.dcci(" in src


def test_binary_tree_op_dispatch_generation():
    import ast

    small_ops = [
        OpSpec(op_id=i, name=f"add_{i}", core_mode="aiv", ascendc_symbol="dtile_ascendc_add")
        for i in range(4)
    ]
    small_src = generate_decentralized_kernel_src(small_ops, launch_mode="pure_aiv", emit_mix_sync=False)
    ast.parse(small_src)
    assert "if op_id <" not in small_src
    for i in range(4):
        assert f"op_id == {i}:" in small_src

    many_ops = [
        OpSpec(op_id=i * 2, name=f"add_{i}", core_mode="aiv", ascendc_symbol="dtile_ascendc_add")
        for i in range(11)
    ]
    tree_src = generate_decentralized_kernel_src(many_ops, launch_mode="pure_aiv", emit_mix_sync=False)
    ast.parse(tree_src)
    assert "if op_id <" in tree_src
    for op in many_ops:
        assert f"op_id == {op.op_id}:" in tree_src


def test_fifo_frontier_dep_pruning_and_dedup_preserve_cross_role_per_role():
    ops = _sample_ops()
    # Producer group 0 (MIX under per_role produces 3 distinct physical slots: AIC, AIV0, AIV1)
    # and pure AIV0 on group 1 (two sequential tasks p0=task 2, p1=task 3 -> collapse + frontier).
    tasks = [
        TaskSpec(task_id=0, op_name="mix_rope", core_group=0, role="mix"),
        TaskSpec(task_id=1, op_name="vec_add", core_group=0, role="aiv0", deps=(0,)),
        TaskSpec(task_id=2, op_name="vec_add", core_group=1, role="aiv0"),
        TaskSpec(task_id=3, op_name="vec_add", core_group=1, role="aiv0", deps=(2,)),
        # Consumer A on group 2 aiv0 waits on MIX task 0 and both AIV0 tasks on group 1 (2, 3).
        # FIFO on group 1 collapses (2, 3) -> only task 3's slot, while keeping all 3 MIX slots (3 roles + slot of 3 = 4).
        TaskSpec(task_id=4, op_name="vec_add", core_group=2, role="aiv0", deps=(0, 2, 3)),
        # Consumer B on group 2 aiv0 later references task 2 (already covered by observed_frontier from waiting on task 3!).
        TaskSpec(task_id=5, op_name="vec_add", core_group=2, role="aiv0", deps=(2,)),
        # Consumer C on group 2 aiv1 has identical kept dep set as Consumer A -> shares (dep_start, dep_end) in dep_slots!
        TaskSpec(task_id=6, op_name="vec_add", core_group=2, role="aiv1", deps=(0, 2, 3)),
    ]
    sched_pruned = build_static_schedule(
        tasks, ops, num_core_groups=3, launch_mode="mix", completion_mode="per_role", slot_stride=16
    )
    validate_static_schedule_invariants(sched_pruned, tasks, ops)
    sched_raw = build_static_schedule(
        tasks, ops, num_core_groups=3, launch_mode="mix", completion_mode="per_role",
        slot_stride=16, prune_redundant_deps=False,
    )

    rows = sched_pruned.task_table.tolist()
    offsets = sched_pruned.worker_queue_offsets.tolist()
    queues = sched_pruned.worker_queues
    dep_list = sched_pruned.dep_slots.tolist()

    def deps_for(tid: int, role_match: str | None = None) -> tuple[int, int, list[int]]:
        for w_idx, q in enumerate(queues):
            if tid in q:
                if role_match == "aiv0" and (w_idx < 3 or (w_idx - 3) % 2 != 0):
                    continue
                pos = q.index(tid)
                r = rows[offsets[w_idx] + pos]
                return r[5], r[6], dep_list[r[5]:r[6]]
        raise AssertionError(f"missing {tid}")

    # Task 1 (group 0 aiv0) depends on MIX task 0 -> self-AIV0 slot dropped, AIC & AIV1 cross-role slots preserved (2 slots, not 3).
    assert deps_for(1, "aiv0")[2] == sorted([sched_pruned.task_slots[0][0], sched_pruned.task_slots[0][2]])
    # Task 3 on group 1 aiv0 depends only on Task 2 (same physical worker) -> self-FIFO pruned to empty!
    assert deps_for(3, "aiv0")[2] == []
    # Task 4 on group 2 aiv0 keeps 3 MIX slots of Task 0 + only Task 3's slot from group 1 aiv0 (4 slots vs 5 raw).
    ds4, de4, slots4 = deps_for(4)
    assert slots4 == sorted([*sched_pruned.task_slots[0], *sched_pruned.task_slots[3]])
    # Task 5 on group 2 aiv0 references Task 2 which was already covered by frontier Task 3 -> empty!
    assert deps_for(5)[2] == []
    # Task 6 on group 2 aiv1 has identical dep tuple as Task 4 -> exact same (dep_start, dep_end) slice!
    ds6, de6, _ = deps_for(6)
    assert (ds6, de6) == (ds4, de4)
    assert sched_pruned.dep_slots.numel() < sched_raw.dep_slots.numel()



def _extract_section_sync_and_poll_audit(disasm: str) -> dict:
    """Parse disassembly per function section for INTRA_BLOCK sync IDs and polling back-edges."""
    sections: dict[str, dict] = {}
    cur_name: str | None = None
    reg_vals: dict[str, int] = {}

    for raw in disasm.splitlines():
        line = raw.strip()
        if not line:
            continue
        m_func = re.match(r"^([0-9a-fA-F]+)\s+<([^>]+)>:$", line)
        if m_func:
            cur_name = m_func.group(2)
            sections.setdefault(cur_name, {"sync_events": [], "ld_dev_poll_loop": False, "has_st_dev": False})
            reg_vals.clear()
            continue
        if line.startswith("Disassembly of section"):
            cur_name = None
            reg_vals.clear()
            continue
        if cur_name is None:
            continue

        m_insn = re.match(r"^([0-9a-fA-F]+):\s*(?:[0-9a-fA-F]+\s+)+(.+)$", line)
        insn_text = m_insn.group(2) if m_insn else line

        m_mov = re.search(r"\bMOVI?\w*\s+([XxRrSs]\d+|SP\d*)\s*,\s*#(0x[0-9a-fA-F]+|\d+)", insn_text)
        if m_mov:
            reg_vals[m_mov.group(1).upper()] = int(m_mov.group(2), 0)
            continue

        m_cp = re.search(r"\bMOV\w*\s+([XxRrSs]\d+)\s*,\s*([XxRrSs]\d+)\b", insn_text)
        if m_cp and "#" not in insn_text:
            dst, src = m_cp.group(1).upper(), m_cp.group(2).upper()
            if src in reg_vals:
                reg_vals[dst] = reg_vals[src]
            else:
                reg_vals.pop(dst, None)

        if "ST_DEV" in insn_text:
            sections[cur_name]["has_st_dev"] = True

        if "INTRA_BLOCK" in insn_text or "SET_FLAG" in insn_text or "WAIT_FLAG" in insn_text:
            imm_ids = [int(x, 0) for x in re.findall(r"#(0x[0-9a-fA-F]+|\d+)", insn_text)]
            used_regs = [r.upper() for r in re.findall(r"\b([XxRrSs]\d+)\b", insn_text)]
            resolved = {r: reg_vals[r] for r in used_regs if r in reg_vals}
            sections[cur_name]["sync_events"].append({
                "insn": insn_text,
                "ids": sorted(set(imm_ids) | set(resolved.values())),
            })

    # Verify backward-branch polling around LD_DEV in each split function
    for name, data in sections.items():
        in_fn = False
        ld_addrs: list[int] = []
        fn_insns: list[tuple[int, str]] = []
        for raw in disasm.splitlines():
            s = raw.strip()
            m_func = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:$", s)
            if m_func:
                in_fn = (m_func.group(1) == name)
                continue
            if not in_fn:
                continue
            m_insn = re.match(r"^([0-9a-fA-F]+):\s*(?:[0-9a-fA-F]+\s+)+(.+)$", s)
            if m_insn:
                a = int(m_insn.group(1), 16)
                txt = m_insn.group(2)
                fn_insns.append((a, txt))
                if "LD_DEV" in txt or "dtile_ld_dev" in txt:
                    ld_addrs.append(a)
        for a, txt in fn_insns:
            m_br = re.search(r"\b(?:JUMPCI|JUMPI|JUMP|J_NE|J_EQ|J_LT|J_GT|J_LE|J_GE|J_Z|J_NZ|B\.?\w*)\b.*?#(0x[0-9a-fA-F]+|\d+)", txt)
            if m_br:
                target_addr = int(m_br.group(1), 0)
                if target_addr <= a and any(target_addr <= la <= a for la in ld_addrs):
                    data["ld_dev_poll_loop"] = True
                    break
    return sections


def test_offline_compile_and_isa_sync_poll_audit():
    ensure_mega_backend_registered()
    npu_target = GPUTarget("npu", "Ascend950PR_9579", 0)
    mega_target_obj = GPUTarget(MEGA_BACKEND, "Ascend950PR_9579", 0)

    objdump_bin = _resolve_llvm_objdump()
    assert objdump_bin is not None, "llvm-objdump is required for offline ISA verification"

    from triton.backends.ascend.driver import NPUDriver, NPUUtils

    with ExitStack() as stack, tempfile.TemporaryDirectory(prefix="decentralized_isa_") as td:
        stack.enter_context(patch.object(NPUUtils, "get_arch", return_value=npu_target.arch))
        stack.enter_context(patch.object(NPUDriver, "get_current_device", return_value=0))
        stack.enter_context(patch.object(NPUUtils, "get_device_core", return_value=(32, 64)))
        stack.enter_context(
            patch.object(
                NPUUtils,
                "get_device_properties",
                return_value={"max_shared_mem": 1, "num_aicore": 32, "num_vectorcore": 64},
            )
        )
        stack.enter_context(patch.object(NPUUtils, "get_device_limit", return_value=(False, 32, 64)))
        tmp = Path(td)
        ta_matmul = _compile_ta_device_fn(
            _ta_matmul_wrapper, core="aic", npu_target=npu_target, tmpdir=tmp, symbol="ta_matmul_test"
        )
        ta_add = _compile_ta_device_fn(
            _ta_add_wrapper, core="aiv", npu_target=npu_target, tmpdir=tmp, symbol="ta_add_test"
        )
        ta_mix = _compile_ta_device_fn(
            matmul_rope_compute,
            core="mix",
            npu_target=npu_target,
            tmpdir=tmp,
            symbol="ta_mix_test",
            constants={
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 32,
                "BLOCK_SIZE_K": 64,
                "BLOCK_ROPE": 64,
                "K_VAL": 0,
                "N_VAL": 0,
                "R_VAL": 0,
            },
        )
        ops = [
            OpSpec(op_id=0, name="ta_matmul", core_mode="aic", device_fn=ta_matmul),
            OpSpec(op_id=1, name="ta_add", core_mode="aiv", device_fn=ta_add),
            OpSpec(op_id=2, name="ta_mix", core_mode="mix", device_fn=ta_mix),
            OpSpec(op_id=3, name="ascendc_matmul", core_mode="aic", ascendc_symbol="dtile_ascendc_matmulA5"),
            OpSpec(op_id=4, name="ascendc_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
            OpSpec(op_id=5, name="ascendc_mix", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
        ]

        compiled = compile_decentralized_kernel(
            ops,
            launch_mode="mix",
            slot_stride=1,
            use_dcci=True,
            emit_mix_sync=True,
            enable_instrumentation=False,
            target=mega_target_obj,
        )
        assert compiled.npubin_path is not None and Path(compiled.npubin_path).exists()
        npubin = Path(compiled.npubin_path)

        # Verify MIX mode split symbols & zero AICPU symbols in ELF symbol table
        readelf_s = subprocess.check_output(["readelf", "-sW", str(npubin)], text=True)
        assert "_mix_aic" in readelf_s and "_mix_aiv" in readelf_s, "Missing AIC/AIV split symbols"
        for aicpu_sym in ("testFunc", "query_ts_condition", "set_cond", "mkQueryBuildInfo"):
            assert aicpu_sym not in readelf_s, f"Unexpected AICPU symbol {aicpu_sym} in ELF"

        disasm = subprocess.check_output([str(objdump_bin), "-d", str(npubin)], text=True)
        for aicpu_sym in ("testFunc", "query_ts_condition", "set_cond", "mkQueryBuildInfo"):
            assert aicpu_sym not in disasm, f"Unexpected AICPU symbol {aicpu_sym} in disassembly"

        ttir = str(getattr(compiled.compiled_kernel, "asm", {}).get("ttir", ""))
        ttadapter = str(
            getattr(compiled.compiled_kernel, "asm", {}).get("ttadapter", "")
            or getattr(compiled.compiled_kernel, "asm", {}).get("hivm", "")
        )

        sections = _extract_section_sync_and_poll_audit(disasm)
        aic_secs = [k for k in sections if k.startswith("decentralized_worker_kernel_mix_aic")]
        aiv_secs = [k for k in sections if k.startswith("decentralized_worker_kernel_mix_aiv")]
        assert aic_secs and aiv_secs, f"Missing caller split sections in disasm: {list(sections)}"
        aic_sec = sections[aic_secs[0]]
        aiv_sec = sections[aiv_secs[0]]
        # Both caller halves preserve Entry (13/12) + Exit (15/14) manual syncs across the 2 MIX ops;
        # LLVM may tail-merge the identical Exit sync blocks across both ops:
        #   - AIC: 2*4 (Entry * 2 AIVs) + >=4 (Exit * 2 AIVs) = >=12 instructions covering 12..15 & 28..31
        #   - AIV: 2*2 (Entry) + >=2 (Exit) = >=6 instructions covering 12..15
        assert len(aic_sec["sync_events"]) >= 12, (
            f"Expected >= 12 INTRA_BLOCK syncs in {aic_secs[0]}, got {len(aic_sec['sync_events'])}"
        )
        assert len(aiv_sec["sync_events"]) >= 6, (
            f"Expected >= 6 INTRA_BLOCK syncs in {aiv_secs[0]}, got {len(aiv_sec['sync_events'])}"
        )
        aic_ids = {sid for ev in aic_sec["sync_events"] for sid in ev["ids"]}
        aiv_ids = {sid for ev in aiv_sec["sync_events"] for sid in ev["ids"]}
        assert {12, 13, 14, 15, 28, 29, 30, 31} <= aic_ids, (
            f"Missing AIV0/AIV1 entry/exit sync IDs in AIC caller: observed {sorted(aic_ids)}"
        )
        assert {12, 13, 14, 15} <= aiv_ids, (
            f"Missing entry/exit sync IDs in AIV caller: observed {sorted(aiv_ids)}"
        )
        assert "LD_DEV" in disasm and "ST_DEV" in disasm
        assert aic_sec["ld_dev_poll_loop"] and aic_sec["has_st_dev"]
        assert aiv_sec["ld_dev_poll_loop"] and aiv_sec["has_st_dev"]
        # Verify BAR.ALL appears between DCCI and ST_DEV in both MIX split halves
        for sec_name in (aic_secs[0], aiv_secs[0]):
            sec_insns: list[str] = []
            in_sec = False
            for raw in disasm.splitlines():
                s = raw.strip()
                m_f = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:$", s)
                if m_f:
                    in_sec = (m_f.group(1) == sec_name)
                    continue
                if in_sec and re.match(r"^[0-9a-fA-F]+:", s):
                    sec_insns.append(s)
            st_indices = [idx for idx, line in enumerate(sec_insns) if "ST_DEV" in line]
            assert st_indices, f"Missing ST_DEV in {sec_name}"
            for st_idx in st_indices:
                window = sec_insns[max(0, st_idx - 12):st_idx]
                assert any("BAR.ALL" in line for line in window), (
                    f"Missing BAR.ALL before ST_DEV in {sec_name}: {window}"
                )
                assert any("DCCI" in line for line in window), (
                    f"Missing DCCI before ST_DEV in {sec_name}: {window}"
                )
            if sec_name == aiv_secs[0]:
                assert any("ST_DEV.b32" in line for line in sec_insns), (
                    f"Missing ST_DEV.b32 in {sec_name}"
                )
                for idx, line in enumerate(sec_insns):
                    m_sub = re.search(r"\bMOV\s+([XxRrSs]\d+)\s*,\s*SUBBLOCKID\b", line)
                    if not m_sub:
                        continue
                    reg = m_sub.group(1).upper()
                    for lookahead in sec_insns[idx + 1 : idx + 4]:
                        assert not re.search(rf"\bCMPI\.NE\s+{reg}\s*,\s*#0\b", lookahead, re.IGNORECASE), (
                            f"Unexpected SUBBLOCKID == 0 guard in {sec_name}: {sec_insns[idx : idx + 5]}"
                        )

        # Verify IR ratchets: per-worker device memory ops carry already_sub_block_bound
        ir_candidates = [
            p for p in (npubin.with_suffix(".ttadapter"), npubin.with_suffix(".bcmlir")) if p.exists()
        ]
        ir_texts = [p.read_text(encoding="utf-8") for p in ir_candidates]
        if ttadapter:
            ir_texts.append(ttadapter)
        assert ir_texts, f"Missing .ttadapter/.bcmlir IR near {npubin}"
        for sym in ("dtile_st_dev_u32", "dtile_ld_dev_u32"):
            sym_lines = [line for txt in ir_texts for line in txt.splitlines() if sym in line]
            assert sym_lines, f"Missing {sym} in uninstrumented HIVM IR"
            assert any("already_sub_block_bound" in line for line in sym_lines), (
                f"Missing already_sub_block_bound on {sym} in IR: {sym_lines[:3]}"
            )

        # Verify instrumented build (role_delays + 10-field trace) compiles in BOTH mix & pure_aiv
        inst_mix = compile_decentralized_kernel(
            ops,
            launch_mode="mix",
            slot_stride=1,
            use_dcci=True,
            emit_mix_sync=True,
            enable_instrumentation=True,
            target=mega_target_obj,
        )
        assert inst_mix.npubin_path is not None and Path(inst_mix.npubin_path).exists()
        inst_disasm = subprocess.check_output([str(objdump_bin), "-d", str(inst_mix.npubin_path)], text=True)
        inst_secs = _extract_section_sync_and_poll_audit(inst_disasm)
        inst_aic_sec = next(k for k in inst_secs if k.startswith("decentralized_worker_kernel_mix_aic"))
        inst_aiv_sec = next(k for k in inst_secs if k.startswith("decentralized_worker_kernel_mix_aiv"))
        in_sec = False
        aic_st64 = 0
        aiv_st64 = 0
        for raw in inst_disasm.splitlines():
            s = raw.strip()
            m_f = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:$", s)
            if m_f:
                in_sec = m_f.group(1)
                continue
            if "ST_DEV.b64" in s:
                if in_sec == inst_aic_sec:
                    aic_st64 += 1
                elif in_sec == inst_aiv_sec:
                    aiv_st64 += 1
        assert aic_st64 >= 10, f"Expected >= 10 ST_DEV.b64 trace stores in {inst_aic_sec}, got {aic_st64}"
        assert aiv_st64 >= 10, f"Expected >= 10 ST_DEV.b64 trace stores in {inst_aiv_sec}, got {aiv_st64}"
        inst_pure_aiv = compile_decentralized_kernel(
            [
                OpSpec(op_id=0, name="ta_add", core_mode="aiv", device_fn=ta_add),
                OpSpec(op_id=1, name="ascendc_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
            ],
            launch_mode="pure_aiv",
            slot_stride=1,
            use_dcci=True,
            emit_mix_sync=False,
            enable_instrumentation=True,
            target=mega_target_obj,
        )
        assert inst_pure_aiv.npubin_path is not None and Path(inst_pure_aiv.npubin_path).exists()

        # Also compile and audit PureAiv launch mode (dtile_ascendc_add + TA add)
        pure_aiv_compiled = compile_decentralized_kernel(
            [
                OpSpec(op_id=0, name="ta_add", core_mode="aiv", device_fn=ta_add),
                OpSpec(op_id=1, name="ascendc_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
            ],
            launch_mode="pure_aiv",
            slot_stride=1,
            use_dcci=True,
            emit_mix_sync=False,
            target=mega_target_obj,
        )
        assert pure_aiv_compiled.npubin_path is not None and Path(pure_aiv_compiled.npubin_path).exists()
        pure_aiv_disasm = subprocess.check_output(
            [str(objdump_bin), "-d", str(pure_aiv_compiled.npubin_path)], text=True
        )
        assert "_mix_aic" not in pure_aiv_disasm, "pure_aiv binary should not contain _mix_aic"

        # Also inspect dtile_ascendc_matmul_rope.c310.o internal sync IDs do not collide with 12..15
        from triton.backends.ascend.compiler import get_libdevice
        rope_obj = Path(get_libdevice(npu_target.arch)).parent / "dtile_ascendc_matmul_rope.c310.o"
        assert rope_obj.exists(), f"Missing {rope_obj}"
        rope_disasm = subprocess.check_output([str(objdump_bin), "-d", str(rope_obj)], text=True)
        rope_secs = _extract_section_sync_and_poll_audit(rope_disasm)
        rope_ids = {
            sid
            for sec in rope_secs.values()
            for ev in sec["sync_events"]
            for sid in ev["ids"]
        }
        # Caller reserves 12..15 on AIV and 28..31 on AIC physical mapping; verify no internal collision
        assert not (rope_ids & {12, 13, 14, 15, 28, 29, 30, 31}), (
            f"dtile_ascendc_matmul_rope internal sync IDs {sorted(rope_ids)} collide with caller rendezvous flags"
        )

        out_env = os.environ.get("ISA_AUDIT_OUT_DIR", "").strip()
        if out_env:
            out_dir = Path(out_env)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "decentralized_caller.py").write_text(compiled.source, encoding="utf-8")
            (out_dir / "decentralized_caller.ttir.mlir").write_text(ttir, encoding="utf-8")
            if ttadapter:
                (out_dir / "decentralized_caller.ir.mlir").write_text(ttadapter, encoding="utf-8")
            (out_dir / "decentralized_caller.readelf.txt").write_text(readelf_s, encoding="utf-8")
            (out_dir / "decentralized_caller.disasm.txt").write_text(disasm, encoding="utf-8")
            (out_dir / "pure_aiv_caller.disasm.txt").write_text(pure_aiv_disasm, encoding="utf-8")
            (out_dir / "dtile_ascendc_matmul_rope.disasm.txt").write_text(rope_disasm, encoding="utf-8")


def test_compiled_decentralized_kernel_launch_requires_expected_gen_and_retains_profile_buf():
    from types import SimpleNamespace
    from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
        CompiledDecentralizedKernel,
        _PROFILE_METRICS_BYTES,
    )

    recorded = []

    class _Kernel:
        def __getitem__(self, _grid):
            return lambda *call_args: recorded.append(call_args)

    kern = CompiledDecentralizedKernel(
        source="",
        compiled_kernel=_Kernel(),
        launch_mode="pure_aiv",
        slot_stride=1,
        use_dcci=True,
        enable_instrumentation=False,
        dispatch_cache_hit=False,
        npubin_path=None,
        enable_device_profile=True,
        enable_task_preload=False,
    )
    sched = SimpleNamespace(
        launch_mode="pure_aiv",
        slot_stride=1,
        num_core_groups=1,
        num_workers=1,
        worker_queue_offsets=torch.zeros(1, dtype=torch.int32),
        worker_queue_counts=torch.zeros(1, dtype=torch.int32),
        task_table=torch.zeros(1, dtype=torch.int32),
        dep_slots=torch.zeros(1, dtype=torch.int32),
        completion_buf=torch.zeros(1, dtype=torch.int32),
    )
    buf = torch.zeros(_PROFILE_METRICS_BYTES, dtype=torch.uint8)
    with pytest.raises(TypeError):
        kern.launch(sched, profile_buf=buf)
    for bad in (True, 0, -1):
        with pytest.raises(ValueError, match="expected_gen"):
            kern.launch(sched, expected_gen=bad, profile_buf=buf)
    bad_dev_buf = SimpleNamespace(
        dtype=torch.uint8,
        is_contiguous=lambda: True,
        device=torch.device("meta"),
        numel=lambda: _PROFILE_METRICS_BYTES,
        data_ptr=lambda: 0x1000,
    )
    with pytest.raises(ValueError, match="device"):
        kern.launch(sched, expected_gen=1, profile_buf=bad_dev_buf)

    kern.launch(sched, expected_gen=2, profile_buf=buf)
    assert kern._last_profile_buf is buf
    assert recorded[-1][-1] == 2


import unittest


class StaticQueueSchedulerHostTests(unittest.TestCase):
    """Collect the pure-CPU static-queue scheduler tests under standard unittest discovery."""

    def test_connected_mix_schedule_per_role_and_mix_leader(self):
        test_connected_mix_schedule_per_role_and_mix_leader()

    def test_pure_aiv_schedule_allows_empty_and_unbalanced_queues(self):
        test_pure_aiv_schedule_allows_empty_and_unbalanced_queues()

    def test_negative_schedule_validation(self):
        test_negative_schedule_validation()

    def test_generated_caller_contains_no_aicpu_scheduling(self):
        test_generated_caller_contains_no_aicpu_scheduling()

    def test_binary_tree_op_dispatch_generation(self):
        test_binary_tree_op_dispatch_generation()

    def test_fifo_frontier_dep_pruning_and_dedup_preserve_cross_role_per_role(self):
        test_fifo_frontier_dep_pruning_and_dedup_preserve_cross_role_per_role()

    def test_compiled_decentralized_kernel_launch_requires_expected_gen_and_retains_profile_buf(self):
        test_compiled_decentralized_kernel_launch_requires_expected_gen_and_retains_profile_buf()
