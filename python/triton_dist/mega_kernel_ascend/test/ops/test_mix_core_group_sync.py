# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device verification of MIX core-group sync, asymmetric delays, UB reuse, and empty domains."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import torch
import torch_npu  # noqa: F401
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.kernels.matmul_rope import matmul_rope_compute
from triton_dist.mega_kernel_ascend.models_blade.compiler import MEGA_BACKEND, ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    TaskSpec,
    build_static_schedule,
    compile_decentralized_kernel,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingProblem,
    TilingRequest,
    get_tiling_spec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request
from triton_dist.mega_kernel_ascend.test.ops.test_decentralized_launch_and_roles import (
    _matmul_rope_reference,
)
from triton_dist.mega_kernel_ascend.test.ops.test_vec_mix_ub_overlap_blade import (
    SIDE as UB_SIDE,
    WIDTH as UB_WIDTH,
    ub_mix_compute,
    ub_vector_compute,
)


ARTIFACT_DIR = Path(
    os.environ.get("DECENTRALIZED_ARTIFACT_DIR")
    or (Path(tempfile.gettempdir()) / "triton_dist_decentralized_artifacts")
)


@triton.jit
def _ub_mix(ios, args, tileid, tilecnt):
    ub_mix_compute(ios, args, tileid, tilecnt, SIDE=32)


@triton.jit
def _ub_vector(ios, args, tileid, tilecnt):
    ub_vector_compute(ios, args, tileid, tilecnt, WIDTH=8192, ROUNDS=512)


def _compile_ta_fn(
    fn,
    *,
    core: str,
    npu_target: GPUTarget,
    tmpdir: Path,
    symbol: str,
    disable_auto_inject_block_sync: bool = True,
    num_stages: int = 3,
    constants: dict | None = None,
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
            "disable_auto_inject_block_sync": disable_auto_inject_block_sync,
            "num_stages": num_stages,
            "emit": "obj",
            "output_file": str(tmpdir / f"{symbol}.o"),
            "export_symbol": symbol,
        },
    )
    return DeviceFunction(lib, core, npu_target.arch)


def _resolve_op(spec_key: str, inputs, outputs, request_dict=None):
    hw = HardwareProfile.pinned("950")
    spec = get_tiling_spec(spec_key)
    op_type = spec_key.split(".")[0]
    problem = TilingProblem(
        op_type=op_type,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        hardware=hw,
        intended_block_dim=28,
    )
    return resolve_request(spec, problem, TilingRequest(**(request_dict or {})))


def _resolve_llvm_objdump() -> Path:
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        base = os.environ.get(var, "").strip()
        if base:
            cand = Path(base) / "bin" / "llvm-objdump"
            if cand.exists():
                return cand
    found = shutil.which("llvm-objdump")
    assert found is not None, "llvm-objdump is required for MIX core-group sync ISA audit"
    return Path(found)


def _extract_section_sync_ids(disasm: str) -> dict[str, set[int]]:
    sections: dict[str, set[int]] = {}
    cur: str | None = None
    reg_vals: dict[str, int] = {}
    for raw in disasm.splitlines():
        s = raw.strip()
        m_f = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:$", s)
        if m_f:
            cur = m_f.group(1)
            sections.setdefault(cur, set())
            reg_vals.clear()
            continue
        if s.startswith("Disassembly of section"):
            cur = None
            reg_vals.clear()
            continue
        if cur is None:
            continue
        m_insn = re.match(r"^[0-9a-fA-F]+:\s*(?:[0-9a-fA-F]+\s+)+(.+)$", s)
        txt = m_insn.group(1) if m_insn else s
        m_mov = re.search(r"\bMOVI?\w*\s+([XxRrSs]\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)", txt)
        if m_mov:
            reg_vals[m_mov.group(1).upper()] = int(m_mov.group(2), 0)
            continue
        m_cp = re.search(r"\bMOV\w*\s+([XxRrSs]\d+)\s*,\s*([XxRrSs]\d+)\b", txt)
        if m_cp and "#" not in txt:
            dst, src = m_cp.group(1).upper(), m_cp.group(2).upper()
            if src in reg_vals:
                reg_vals[dst] = reg_vals[src]
            else:
                reg_vals.pop(dst, None)
        if "INTRA_BLOCK" in txt:
            for imm in re.findall(r"#(0x[0-9a-fA-F]+|\d+)", txt):
                sections[cur].add(int(imm, 0))
            for r in re.findall(r"\b([XxRrSs]\d+)\b", txt):
                if r.upper() in reg_vals:
                    sections[cur].add(reg_vals[r.upper()])
    return sections


def _make_ub_mix_fixture(tiles: int, device: torch.device):
    a = ((torch.arange(tiles * UB_SIDE * UB_SIDE).reshape(tiles, UB_SIDE * UB_SIDE) % 17) - 8).half().to(device)
    b = torch.eye(UB_SIDE).half().repeat(tiles, 1, 1).reshape(tiles, UB_SIDE * UB_SIDE).to(device)
    out = torch.empty((tiles, UB_SIDE * UB_SIDE), dtype=torch.float32, device=device)
    expected = a.cpu().float().abs() + 1.0
    return a, b, out, expected


def _make_ub_vec_fixture(tiles: int, device: torch.device):
    indices = torch.arange(tiles * UB_WIDTH).reshape(tiles, UB_WIDTH) % 29
    x = indices.float().to(device)
    y = torch.full_like(x, 7.0)
    out = torch.empty_like(x)
    ref = torch.arange(29).float()
    for _ in range(512):
        ref = (ref - 7.0).abs()
    expected = ref[indices]
    return x, y, out, expected


def _make_rope_fixture(bs: int, h: int, device: torch.device, seed_offset: int = 0):
    g = torch.Generator().manual_seed(2026 + seed_offset)
    qc, qn, qr = 192, 512, 64
    x = (torch.rand((bs, h * (qc + qr)), generator=g) * 2 - 1).float().to(device)
    w = (torch.rand((h, qc, qn), generator=g) * 2 - 1).float().to(torch.bfloat16).to(device)
    sin = (torch.rand((bs, qr), generator=g) * 2 - 1).float().to(torch.bfloat16).to(device)
    cos = (torch.rand((bs, qr), generator=g) * 2 - 1).float().to(torch.bfloat16).to(device)
    ws = torch.empty((bs, h * qc), dtype=torch.bfloat16, device=device)
    out = torch.empty((bs, h, qn + qr), dtype=torch.bfloat16, device=device)
    expected = _matmul_rope_reference(x, w, sin, cos).cpu()
    return x, w, sin, cos, ws, out, expected


def run_asymmetric_delay_and_consecutive_mix(compiled_inst, ops, device: torch.device) -> dict:
    """Asymmetric role delays (AIC/AIV0/AIV1) + >=20 consecutive MIX tasks across grids 1/2/24/28."""
    results = {}
    ub_tiles = 8
    delay_configs = (
        ("delay_aic_only", (50000, 0, 0)),
        ("delay_aiv0_only", (0, 50000, 0)),
        ("delay_aiv1_only", (0, 0, 50000)),
    )

    for grid in (1, 2, 24, 28):
        # Part 1: 3 asymmetric single-role delay stress runs on mixed TA + AscendC MIX sequence
        for label, delays in delay_configs:
            rx, rw, rsin, rcos, rws, rout, rexp = _make_rope_fixture(4, 2, device, seed_offset=grid)
            r_ta = _resolve_op("matmul_rope.token_heads", [rx, rw, rsin, rcos, rws], [rout], {"tile_geometry": {"TILE_M": 4, "TILE_HEADS": 2}})
            ma, mb, mout, mexp = _make_ub_mix_fixture(ub_tiles, device)
            ax, aw, asin, acos, aws, aout, aexp = _make_rope_fixture(1, 2, device, seed_offset=100 + grid)
            r_ac = _resolve_op("ascendc_matmul_rope.rows", [ax, aw, asin, acos], [aout, aws])

            mout.fill_(float("nan"))
            rout.zero_()
            aout.zero_()

            tasks = []
            tid = 0
            # Queue TA matmul_rope -> UB MIX -> AscendC matmul_rope on group 0 with asymmetric entry delay
            tasks.append(
                TaskSpec(
                    task_id=tid, op_name="ta_mix_rope", core_group=0, role="mix",
                    ios_ptrs=(rx.data_ptr(), rw.data_ptr(), rsin.data_ptr(), rcos.data_ptr(), rws.data_ptr(), rout.data_ptr()),
                    args_bytes=r_ta.packed_args, tile_id=0, tile_count=1, role_delays=delays,
                )
            )
            tid += 1
            for t in range(ub_tiles):
                tasks.append(
                    TaskSpec(
                        task_id=tid, op_name="ta_ub_mix", core_group=0, role="mix", deps=(tid - 1,),
                        ios_ptrs=(ma.data_ptr(), mb.data_ptr(), mout.data_ptr()),
                        tile_id=t, tile_count=ub_tiles, role_delays=delays,
                    )
                )
                tid += 1
            for t in range(r_ac.tilecnt):
                tasks.append(
                    TaskSpec(
                        task_id=tid, op_name="ascendc_mix_rope", core_group=0, role="mix", deps=(tid - 1,),
                        ios_ptrs=(ax.data_ptr(), aw.data_ptr(), asin.data_ptr(), acos.data_ptr(), aout.data_ptr(), aws.data_ptr()),
                        args_bytes=r_ac.packed_args, tile_id=t, tile_count=r_ac.tilecnt, role_delays=delays,
                    )
                )
                tid += 1

            sched = build_static_schedule(tasks, ops, num_core_groups=grid, launch_mode="mix", slot_stride=16, device=device, include_debug=True)
            compiled_inst.launch(sched, expected_gen=1)
            torch.npu.synchronize()

            torch.testing.assert_close(rout.cpu(), rexp, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(mout.cpu(), mexp, atol=0, rtol=0)
            torch.testing.assert_close(aout.cpu(), aexp, atol=1e-2, rtol=1e-2)
            results[f"g{grid}_{label}"] = "PASS"

        # Part 2: >= 24 consecutive MIX tasks (alternating TA & AscendC) to stress event reuse/crosstalk
        n_consec = 24
        keep_tensors = []
        tasks = []
        role_cycle = ((25000, 0, 0), (0, 25000, 0), (0, 0, 25000))
        tid = 0
        for step in range(n_consec):
            d = role_cycle[step % 3]
            if step % 2 == 0:
                a, b, out, exp = _make_ub_mix_fixture(2, device)
                # Offset values differently per step to detect stale UB/event crosstalk
                if step % 4 == 2:
                    a = -a
                    exp = a.cpu().float().abs() + 1.0
                out.fill_(float("nan"))
                keep_tensors.append((out, exp, "exact"))
                for sub_t in range(2):
                    tasks.append(
                        TaskSpec(
                            task_id=tid, op_name="ta_ub_mix", core_group=0, role="mix",
                            deps=(tid - 1,) if tid > 0 else (),
                            ios_ptrs=(a.data_ptr(), b.data_ptr(), out.data_ptr()),
                            tile_id=sub_t, tile_count=2, role_delays=d,
                        )
                    )
                    keep_tensors.append((a, b))
                    tid += 1
            else:
                ax, aw, asin, acos, aws, aout, aexp = _make_rope_fixture(1, 2, device, seed_offset=200 + step)
                r_ac = _resolve_op("ascendc_matmul_rope.rows", [ax, aw, asin, acos], [aout, aws])
                aout.zero_()
                keep_tensors.append((aout, aexp, "bf16"))
                keep_tensors.append((ax, aw, asin, acos, aws))
                for t in range(r_ac.tilecnt):
                    tasks.append(
                        TaskSpec(
                            task_id=tid, op_name="ascendc_mix_rope", core_group=0, role="mix",
                            deps=(tid - 1,) if tid > 0 else (),
                            ios_ptrs=(ax.data_ptr(), aw.data_ptr(), asin.data_ptr(), acos.data_ptr(), aout.data_ptr(), aws.data_ptr()),
                            args_bytes=r_ac.packed_args, tile_id=t, tile_count=r_ac.tilecnt, role_delays=d,
                        )
                    )
                    tid += 1

        # Also exercise last core group in multi-group launches concurrently
        if grid >= 2:
            ma2, mb2, mout2, mexp2 = _make_ub_mix_fixture(4, device)
            mout2.fill_(float("nan"))
            keep_tensors.append((mout2, mexp2, "exact"))
            keep_tensors.append((ma2, mb2))
            for sub_t in range(4):
                tasks.append(
                    TaskSpec(
                        task_id=tid, op_name="ta_ub_mix", core_group=grid - 1, role="mix",
                        deps=(tid - 1,) if sub_t > 0 else (),
                        ios_ptrs=(ma2.data_ptr(), mb2.data_ptr(), mout2.data_ptr()),
                        tile_id=sub_t, tile_count=4, role_delays=role_cycle[sub_t % 3],
                    )
                )
                tid += 1

        sched = build_static_schedule(tasks, ops, num_core_groups=grid, launch_mode="mix", slot_stride=16, device=device, include_debug=True)
        compiled_inst.launch(sched, expected_gen=1)
        torch.npu.synchronize()

        for item in keep_tensors:
            if len(item) == 3:
                out, exp, mode = item
                if mode == "exact":
                    torch.testing.assert_close(out.cpu(), exp, atol=0, rtol=0)
                else:
                    torch.testing.assert_close(out.cpu(), exp, atol=1e-2, rtol=1e-2)
        results[f"g{grid}_consecutive_{n_consec}_mix"] = "PASS"
    return results


def run_vec_mix_vec_ub_reuse(compiled_prod, ops, device: torch.device) -> dict:
    """VEC -> MIX -> VEC -> MIX with NO GM dependency between VEC and MIX (pure UB reuse)."""
    results = {}
    vec_tiles = 12
    mix_tiles = 12
    for grid in (1, 2, 24, 28):
        vx0, vy0, vout0, vexp0 = _make_ub_vec_fixture(vec_tiles, device)
        vx1, vy1, vout1, vexp1 = _make_ub_vec_fixture(vec_tiles, device)
        vx2, vy2, vout2, vexp2 = _make_ub_vec_fixture(vec_tiles, device)
        vx3, vy3, vout3, vexp3 = _make_ub_vec_fixture(vec_tiles, device)
        ma, mb, mout, mexp = _make_ub_mix_fixture(mix_tiles, device)
        ax, aw, asin, acos, aws, aout, aexp = _make_rope_fixture(1, 2, device, seed_offset=500 + grid)
        r_ac = _resolve_op("ascendc_matmul_rope.rows", [ax, aw, asin, acos], [aout, aws])

        tasks = []
        tid = 0
        # Active groups: group 0 (and group grid-1 when grid>=2 via separate disjoint output check on group 0)
        # Stage 1: Pure VEC on AIV0 & AIV1 (no deps on MIX, forcing AIC to reach _mix_entry_sync early and wait)
        for t in range(vec_tiles):
            tasks.append(TaskSpec(task_id=tid, op_name="ta_ub_vec", core_group=0, role="aiv0", ios_ptrs=(vx0.data_ptr(), vy0.data_ptr(), vout0.data_ptr()), tile_id=t, tile_count=vec_tiles))
            tid += 1
            tasks.append(TaskSpec(task_id=tid, op_name="ta_ub_vec", core_group=0, role="aiv1", ios_ptrs=(vx1.data_ptr(), vy1.data_ptr(), vout1.data_ptr()), tile_id=t, tile_count=vec_tiles))
            tid += 1
        # Stage 2: MIX (TA ub_mix + AscendC matmul_rope) immediately following in worker queue with NO explicit deps on VEC!
        for t in range(mix_tiles):
            tasks.append(TaskSpec(task_id=tid, op_name="ta_ub_mix", core_group=0, role="mix", ios_ptrs=(ma.data_ptr(), mb.data_ptr(), mout.data_ptr()), tile_id=t, tile_count=mix_tiles))
            tid += 1
        for t in range(r_ac.tilecnt):
            tasks.append(
                TaskSpec(
                    task_id=tid, op_name="ascendc_mix_rope", core_group=0, role="mix",
                    ios_ptrs=(ax.data_ptr(), aw.data_ptr(), asin.data_ptr(), acos.data_ptr(), aout.data_ptr(), aws.data_ptr()),
                    args_bytes=r_ac.packed_args, tile_id=t, tile_count=r_ac.tilecnt,
                )
            )
            tid += 1
        # Stage 3: Pure VEC again on AIV0 & AIV1 immediately after MIX exit rendezvous
        for t in range(vec_tiles):
            tasks.append(TaskSpec(task_id=tid, op_name="ta_ub_vec", core_group=0, role="aiv0", ios_ptrs=(vx2.data_ptr(), vy2.data_ptr(), vout2.data_ptr()), tile_id=t, tile_count=vec_tiles))
            tid += 1
            tasks.append(TaskSpec(task_id=tid, op_name="ta_ub_vec", core_group=0, role="aiv1", ios_ptrs=(vx3.data_ptr(), vy3.data_ptr(), vout3.data_ptr()), tile_id=t, tile_count=vec_tiles))
            tid += 1

        sched = build_static_schedule(tasks, ops, num_core_groups=grid, launch_mode="mix", slot_stride=16, device=device, include_debug=False)
        for rep in range(5):
            vout0.fill_(float("nan"))
            vout1.fill_(float("nan"))
            vout2.fill_(float("nan"))
            vout3.fill_(float("nan"))
            mout.fill_(float("nan"))
            aout.zero_()
            sched.completion_buf.zero_()
            compiled_prod.launch(sched, expected_gen=1)
            torch.npu.synchronize()

            torch.testing.assert_close(vout0.cpu(), vexp0, atol=0, rtol=0)
            torch.testing.assert_close(vout1.cpu(), vexp1, atol=0, rtol=0)
            torch.testing.assert_close(vout2.cpu(), vexp2, atol=0, rtol=0)
            torch.testing.assert_close(vout3.cpu(), vexp3, atol=0, rtol=0)
            torch.testing.assert_close(mout.cpu(), mexp, atol=0, rtol=0)
            torch.testing.assert_close(aout.cpu(), aexp, atol=1e-2, rtol=1e-2)
        results[f"g{grid}_vec_mix_vec_5repeats"] = "PASS"
    return results


def run_legal_empty_work_domain(compiled_prod, ops, device: torch.device) -> dict:
    """Legal empty work domain (tile_id=0, tile_count=0) for TA MIX op + following valid MIX op."""
    results = {}
    for grid in (1, 2, 28):
        # Empty task inputs (legally masked out by tileid < tilecnt in matmul_rope_compute,
        # while internal sync_block_set/wait(0) and caller entry/exit rendezvous still run).
        ex, ew, esin, ecos, ews, eout, _ = _make_rope_fixture(4, 2, device, seed_offset=900)
        r_empty = _resolve_op("matmul_rope.token_heads", [ex, ew, esin, ecos, ews], [eout], {"tile_geometry": {"TILE_M": 4, "TILE_HEADS": 2}})
        eout.fill_(123.5)
        ews.fill_(99.0)

        # Followed by a real non-empty MIX task on the same core group
        vx, vw, vsin, vcos, vws, vout, vexp = _make_rope_fixture(4, 2, device, seed_offset=901)
        r_valid = _resolve_op("matmul_rope.token_heads", [vx, vw, vsin, vcos, vws], [vout], {"tile_geometry": {"TILE_M": 4, "TILE_HEADS": 2}})
        vout.zero_()

        tasks = [
            TaskSpec(
                task_id=0, op_name="ta_mix_rope", core_group=0, role="mix",
                ios_ptrs=(ex.data_ptr(), ew.data_ptr(), esin.data_ptr(), ecos.data_ptr(), ews.data_ptr(), eout.data_ptr()),
                args_bytes=r_empty.packed_args, tile_id=0, tile_count=0,
            ),
            TaskSpec(
                task_id=1, op_name="ta_mix_rope", core_group=0, role="mix", deps=(0,),
                ios_ptrs=(vx.data_ptr(), vw.data_ptr(), vsin.data_ptr(), vcos.data_ptr(), vws.data_ptr(), vout.data_ptr()),
                args_bytes=r_valid.packed_args, tile_id=0, tile_count=1,
            ),
        ]
        sched = build_static_schedule(tasks, ops, num_core_groups=grid, launch_mode="mix", slot_stride=16, device=device)
        compiled_prod.launch(sched, expected_gen=1)
        torch.npu.synchronize()

        assert bool((eout.cpu() == 123.5).all()), "Empty TA matmul_rope modified sentinel output!"
        torch.testing.assert_close(vout.cpu(), vexp, atol=1e-2, rtol=1e-2)
        results[f"g{grid}_ta_empty_then_valid"] = "PASS"

    results["ascendc_dtile_matmul_rope_empty_domain"] = (
        "NOT_SUPPORTED_IN_VENDOR_ABI: matmul_rope_impl computes unsigned (bs - startT) without tId < tCnt guard"
    )
    return results


def audit_isa_disasm(compiled_prod) -> dict:
    assert compiled_prod.npubin_path is not None and Path(compiled_prod.npubin_path).exists()
    objdump = _resolve_llvm_objdump()
    disasm = subprocess.check_output([str(objdump), "-d", compiled_prod.npubin_path], text=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    disasm_path = ARTIFACT_DIR / "mix_core_group_sync_disasm.txt"
    disasm_path.write_text(disasm, encoding="utf-8")

    sections = _extract_section_sync_ids(disasm)
    aic_secs = [k for k in sections if k.startswith("decentralized_worker_kernel_mix_aic")]
    aiv_secs = [k for k in sections if k.startswith("decentralized_worker_kernel_mix_aiv")]
    assert aic_secs and aiv_secs
    assert {12, 13, 14, 15, 28, 29, 30, 31} <= sections[aic_secs[0]]
    assert {12, 13, 14, 15} <= sections[aiv_secs[0]]

    # Verify mix_aiv emits ST_DEV.b32 without any MOV reg, SUBBLOCKID -> CMPI.NE reg, #0 guard
    aiv_insns: list[str] = []
    in_aiv = False
    for raw in disasm.splitlines():
        s = raw.strip()
        m_f = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:$", s)
        if m_f:
            in_aiv = (m_f.group(1) == aiv_secs[0])
            continue
        if in_aiv and re.match(r"^[0-9a-fA-F]+:", s):
            aiv_insns.append(s)
    assert any("ST_DEV.b32" in line for line in aiv_insns), f"Missing ST_DEV.b32 in {aiv_secs[0]}"
    for idx, line in enumerate(aiv_insns):
        m_sub = re.search(r"\bMOV\s+([XxRrSs]\d+)\s*,\s*SUBBLOCKID\b", line)
        if not m_sub:
            continue
        reg = m_sub.group(1).upper()
        for lookahead in aiv_insns[idx + 1 : idx + 4]:
            assert not re.search(rf"\bCMPI\.NE\s+{reg}\s*,\s*#0\b", lookahead, re.IGNORECASE), (
                f"Unexpected SUBBLOCKID == 0 guard in {aiv_secs[0]}: {aiv_insns[idx : idx + 5]}"
            )

    # Check linked TA & AscendC provider symbols don't use caller event IDs {12..15, 28..31}
    caller_reserved = {12, 13, 14, 15, 28, 29, 30, 31}
    provider_events = {}
    for sec_name, evs in sections.items():
        if sec_name.startswith("decentralized_worker_kernel"):
            continue
        if evs:
            provider_events[sec_name] = sorted(evs)
            assert not (evs & caller_reserved), (
                f"Provider {sec_name} uses caller-reserved sync IDs {sorted(evs & caller_reserved)}"
            )

    return {
        "disasm_path": str(disasm_path),
        "aic_caller_sync_ids": sorted(sections[aic_secs[0]]),
        "aiv_caller_sync_ids": sorted(sections[aiv_secs[0]]),
        "provider_sync_ids": provider_events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    torch.manual_seed(2026)

    ensure_mega_backend_registered()
    npu_target = GPUTarget("npu", "Ascend950PR_9579", 0)
    mega_target_obj = GPUTarget(MEGA_BACKEND, "Ascend950PR_9579", 0)

    with tempfile.TemporaryDirectory(prefix="mix_sync_") as td:
        tmpdir = Path(td)
        ta_rope = _compile_ta_fn(
            matmul_rope_compute,
            core="mix",
            npu_target=npu_target,
            tmpdir=tmpdir,
            symbol="mix_sync_ta_rope",
            disable_auto_inject_block_sync=True,
            constants={
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 64,
                "BLOCK_ROPE": 64,
                "K_VAL": 0,
                "N_VAL": 0,
                "R_VAL": 0,
            },
        )
        # Note: ub_mix_compute relies on compiler block-sync for internal Cube->UB handoff (test_vec_mix_ub_overlap_blade.py:132)
        ta_ub_mix = _compile_ta_fn(_ub_mix, core="mix", npu_target=npu_target, tmpdir=tmpdir, symbol="mix_sync_ub_mix", disable_auto_inject_block_sync=False, num_stages=1)
        ta_ub_vec = _compile_ta_fn(_ub_vector, core="aiv", npu_target=npu_target, tmpdir=tmpdir, symbol="mix_sync_ub_vec", disable_auto_inject_block_sync=True, num_stages=1)

        ops = [
            OpSpec(op_id=0, name="ta_mix_rope", core_mode="mix", device_fn=ta_rope),
            OpSpec(op_id=1, name="ta_ub_mix", core_mode="mix", device_fn=ta_ub_mix),
            OpSpec(op_id=2, name="ta_ub_vec", core_mode="aiv", device_fn=ta_ub_vec),
            OpSpec(op_id=3, name="ascendc_mix_rope", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
        ]

        compiled_inst = compile_decentralized_kernel(
            ops, launch_mode="mix", slot_stride=16, use_dcci=True,
            emit_mix_sync=True, enable_instrumentation=True, target=mega_target_obj,
        )
        compiled_prod = compile_decentralized_kernel(
            ops, launch_mode="mix", slot_stride=16, use_dcci=True,
            emit_mix_sync=True, enable_instrumentation=False, target=mega_target_obj,
        )

        import time as _time
        t0 = _time.perf_counter()
        isa_res = audit_isa_disasm(compiled_prod)
        print(f"[mix-sync] isa_audit PASS in {_time.perf_counter() - t0:.2f}s -> {isa_res['disasm_path']}", flush=True)
        t1 = _time.perf_counter()
        delay_res = run_asymmetric_delay_and_consecutive_mix(compiled_inst, ops, device)
        print(f"[mix-sync] asymmetric_delay_and_consecutive_mix PASS in {_time.perf_counter() - t1:.2f}s", flush=True)
        t2 = _time.perf_counter()
        ub_res = run_vec_mix_vec_ub_reuse(compiled_prod, ops, device)
        print(f"[mix-sync] vec_mix_vec_ub_reuse PASS in {_time.perf_counter() - t2:.2f}s", flush=True)
        t3 = _time.perf_counter()
        empty_res = run_legal_empty_work_domain(compiled_prod, ops, device)
        print(f"[mix-sync] empty_work_domain PASS in {_time.perf_counter() - t3:.2f}s", flush=True)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACT_DIR / "mix_core_group_sync_results.json"
    summary = {
        "disable_auto_inject_block_sync_caller": True,
        "entry_sync_ids": [13, 12],
        "exit_sync_ids": [15, 14],
        "asymmetric_delay_and_consecutive_mix": delay_res,
        "vec_mix_vec_ub_reuse": ub_res,
        "empty_work_domain": empty_res,
        "isa_audit": isa_res,
        "status": "PASS",
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] MIX core-group sync, UB reuse & empty domain suite -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
