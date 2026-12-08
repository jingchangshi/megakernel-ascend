# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device GLM 5.2 TP2 1L Dense & 4L MoE Prefill + continuous Decode validation."""

from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton_dist

from triton_dist.mega_kernel_ascend.models_blade.compiler import ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ForwardBatchInfo
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import Glm52Runtime, RuntimePlan
from triton_dist.mega_kernel_ascend.test.models import glm5_2_blockrt_runner as bridge
from triton_dist.mega_kernel_ascend.test.models import glm5_2_random_checkpoint as random_ckpt
from triton_dist.mega_kernel_ascend.test.models.compare_glm5_2_outputs import compare_directories
from triton_dist.mega_kernel_ascend.test.ops.test_standalone_caller_sync_audit import (
    _extract_intra_block_sync_events,
)


_FORBIDDEN_LIBS = (
    "libaicpu_manager",
    "libmega",
    "libdefault_callback",
    "libskip_inactive_callback",
    "libprint_callback",
)


def _resolve_td_source() -> Path:
    return Path(triton_dist.__file__).resolve().parents[2]


def _resolve_runtime_home(explicit: str = "") -> Path:
    if explicit.strip():
        p = Path(explicit).expanduser().resolve()
        candidate = p.parent if p.name == "output" else p
        if not candidate.is_dir():
            raise RuntimeError(f"Configured BlockRT reference runtime home does not exist: {candidate}")
        return candidate
    for var in ("MEGA_RUNTIME_HOME", "MEGAKERNEL_NPU_RUNTIME_HOME", "MEGA_KERNEL_HOME"):
        val = os.environ.get(var, "").strip()
        if val:
            p = Path(val).expanduser().resolve()
            candidate = p.parent if p.name == "output" else p
            if candidate.is_dir():
                return candidate
    raise RuntimeError(
        "BlockRT reference runtime home not configured; set MEGA_RUNTIME_HOME or "
        "MEGAKERNEL_NPU_RUNTIME_HOME (or pass --runtime-home)"
    )


def _resolve_golden_root(tmp_fallback: Path, explicit: str = "") -> Path:
    if explicit.strip():
        p = Path(explicit).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    env_root = os.environ.get("GLM52_GOLDEN_ROOT", "").strip()
    if env_root:
        p = Path(env_root).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    return tmp_fallback / "golden"


def _resolve_objdump_bin() -> Path:
    explicit = os.environ.get("LLVM_OBJDUMP", "").strip()
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        base = os.environ.get(var, "").strip()
        if base and (Path(base) / "bin" / "llvm-objdump").is_file():
            return Path(base) / "bin" / "llvm-objdump"
    found = shutil.which("llvm-objdump")
    if found:
        return Path(found)
    raise FileNotFoundError("llvm-objdump not found in PATH or ASCEND_TOOLKIT_HOME/ASCEND_HOME_PATH")


def _build_overlay(td_source: Path, runtime_home: Path, overlay_root: Path) -> Path:
    """Create an overlay package directory pointing triton_dist at td_source."""
    py_root = overlay_root / "python"
    py_root.mkdir(parents=True, exist_ok=True)
    dst_td = py_root / "triton_dist"
    shutil.copytree(
        td_source / "python" / "triton_dist",
        dst_td,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_prebuilt", ".git"),
        symlinks=True,
    )
    dst_triton = py_root / "triton"
    if not dst_triton.exists():
        dst_triton.symlink_to(Path(triton.__file__).resolve().parent, target_is_directory=True)
    include_link = overlay_root / "include"
    if not include_link.exists():
        include_link.symlink_to(td_source / "include", target_is_directory=True)
    ops_link = overlay_root / "3rdparty" / "ascendc-ops"
    ops_link.parent.mkdir(parents=True, exist_ok=True)
    ref_ops = runtime_home / "examples" / "operators"
    if ref_ops.is_dir() and not ops_link.exists():
        ops_link.symlink_to(ref_ops, target_is_directory=True)
    return dst_td / "mega_kernel_ascend" / "test" / "models" / "test_glm5_2_golden_pipeline.py"


def _audit_tp2_decode_npubins(cache_dir: Path, objdump_bin: Path, label: str) -> list[dict]:
    """Audit compiled decentralized caller .npubins for MIX/DCCI/sync/subblock invariants."""
    audited = []
    for npubin in sorted(cache_dir.rglob("*.npubin")):
        res = subprocess.run(
            [str(objdump_bin), "-d", str(npubin)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        asm = res.stdout
        if "decentralized_worker_kernel" not in asm:
            continue
        assert "world_syncall" not in asm, f"[{label}] {npubin.name} unexpectedly contains world_syncall"
        sections = re.findall(
            r"^[0-9a-f]+\s+<decentralized_worker_kernel[^>]*>:(.*?)(?=\n[0-9a-f]+\s+<|\Z)",
            asm,
            flags=re.M | re.S,
        )
        body = "\n".join(sections) if sections else asm
        events = _extract_intra_block_sync_events(body)
        intra_ids = set()
        for ev in events:
            if "INTRA_BLOCK" in ev["insn"]:
                intra_ids.update(ev["imm_ids"])
                intra_ids.update(ev["resolved_regs"].values())
        auto_sync_ids = sorted(intra_ids & {0x10, 0x11})
        bar_all_cnt = body.count("BAR.ALL")
        dcci_cnt = body.count("DCCI")
        assert dcci_cnt >= 1, f"[{label}] {npubin.name} missing DCCI"
        assert bar_all_cnt >= 2, f"[{label}] {npubin.name} missing BAR.ALL pairs (found {bar_all_cnt})"
        assert not auto_sync_ids, (
            f"[{label}] {npubin.name} unexpectedly contains intra-block 0x10/0x11 events: {auto_sync_ids}"
        )
        assert {12, 13, 14, 15}.issubset(intra_ids), (
            f"[{label}] {npubin.name} missing expected MIX sync IDs {{12,13,14,15}}: got {sorted(intra_ids)}"
        )

        # Confirm mix_aiv uses SUBBLOCKID only for worker_id lookup, never as a SUBBLOCKID != 0 branch guard.
        mix_aiv_sec = re.search(
            r"^[0-9a-f]+\s+<decentralized_worker_kernel_mix_aiv[^>]*>:(.*?)(?=\n[0-9a-f]+\s+<|\Z)",
            asm,
            flags=re.M | re.S,
        )
        subblock_guard_branches = []
        subblock_mov_count = 0
        if mix_aiv_sec:
            aiv_lines = mix_aiv_sec.group(1).splitlines()
            for idx, ln in enumerate(aiv_lines):
                if "SUBBLOCKID" in ln:
                    subblock_mov_count += 1
                    window = aiv_lines[idx + 1:min(len(aiv_lines), idx + 5)]
                    for wline in window:
                        if re.search(r"CMPI\.NE\s+X\d+,\s*#0\b", wline):
                            subblock_guard_branches.append(wline.strip())
        assert subblock_mov_count <= 1 and not subblock_guard_branches, (
            f"[{label}] {npubin.name} unexpectedly emitted auto subblock skip guards: "
            f"subblock_mov_count={subblock_mov_count}, guards={subblock_guard_branches}"
        )

        audited.append({
            "npubin": str(npubin),
            "name": npubin.name,
            "sections": len(sections),
            "bar_all_count": bar_all_cnt,
            "dcci_count": dcci_cnt,
            "intra_block_ids": sorted(intra_ids),
            "auto_sync_0x10_0x11": auto_sync_ids,
            "subblock_mov_count": subblock_mov_count,
            "subblock_guard_branches": subblock_guard_branches,
        })
    assert audited, f"[{label}] No decentralized_worker_kernel .npubin found under {cache_dir}"
    return audited


def _worker_subprocess_env(
    runtime_home: Path,
    execution_backend: str,
    *,
    include_runtime_paths: bool,
    triton_cache: Path | None = None,
) -> dict[str, str]:
    """Build subprocess environment with clean runtime/SHMEM paths per backend."""
    env = os.environ.copy()
    env["MEGA_RUNTIME_HOME"] = str(runtime_home)
    env["MEGA_KERNEL_DIR"] = str(runtime_home)
    env["ENABLE_PLATFORM_A5"] = "ON"
    env["MK_ASCENDC_COLLECTIVE_IMPL"] = "planned"
    aicpu_home = (
        env.get("MEGA_KERNEL_HOME", "").strip()
        or env.get("MEGAKERNEL_NPU_RUNTIME_HOME", "").strip()
        or str(runtime_home / "output")
    )
    if include_runtime_paths:
        ld_parts = [str(runtime_home / "output"), str(runtime_home / "output" / "lib")]
        if env.get("LD_LIBRARY_PATH"):
            ld_parts.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)
        py_parts = []
        if env.get("PYTHONPATH"):
            py_parts.append(env["PYTHONPATH"])
        py_parts.append(str(runtime_home / "python"))
        env["PYTHONPATH"] = os.pathsep.join(py_parts)
    elif execution_backend == "aicpu":
        ld_parts = [aicpu_home, str(Path(aicpu_home) / "lib")]
        if env.get("LD_LIBRARY_PATH"):
            ld_parts.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)
    if triton_cache is not None:
        triton_cache.mkdir(parents=True, exist_ok=True)
        env["TRITON_CACHE_DIR"] = str(triton_cache)
    if execution_backend == "aicpu":
        env["MEGA_KERNEL_HOME"] = aicpu_home
    else:
        env.pop("MEGA_KERNEL_HOME", None)
    return env


def _invoke_tp2_pipeline_worker(
    *,
    pipeline_script: Path,
    runtime_home: Path,
    golden_root: Path,
    actual_dir: Path,
    base_device_id: int,
    layers: int,
    decode_steps: int,
    execution_backend: str,
    triton_cache: Path | None = None,
) -> tuple[Path, int, str]:
    cmd = [
        sys.executable,
        str(pipeline_script),
        "--runtime-home", str(runtime_home),
        "--golden-root", str(golden_root),
        "--actual-dir", str(actual_dir),
        "--layers", str(layers),
        "--tokens", "8",
        "--decode-steps", str(decode_steps),
        "--tp-size", "2",
        "--device-id", str(base_device_id),
        "--scope", "boundaries",
        "--execution-backend", execution_backend,
        "--atol", "0.0",
        "--rtol", "0.0",
        "--no-precompile-dispatch",
        "--no-performance",
        "--memory-sample-seconds", "0",
    ]
    env = _worker_subprocess_env(
        runtime_home,
        execution_backend,
        include_runtime_paths=True,
        triton_cache=triton_cache,
    )
    env["BLADE_TENSOR_DUMP"] = "1"
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    combined = proc.stdout + "\n" + proc.stderr
    m_gold = re.search(r"^\[GOLDEN\]\s+(.+)$", proc.stdout, re.M)
    if (
        m_gold is None
        or not (actual_dir / "rank_0" / "manifest.json").is_file()
        or not (actual_dir / "rank_1" / "manifest.json").is_file()
    ):
        raise AssertionError(
            f"GLM5.2 TP2 L{layers} ({execution_backend}) worker did not produce rank_0/rank_1 outputs "
            f"(rc={proc.returncode}):\n{combined[-6000:]}"
        )
    golden_dir = Path(m_gold.group(1).strip())
    for rank in (0, 1):
        assert (golden_dir / f"rank_{rank}" / "manifest.json").is_file(), (
            f"Missing golden manifest for rank_{rank}: {golden_dir}"
        )
    return golden_dir, proc.returncode, combined


def _verify_tp2_rank(
    *,
    rank: int,
    layers: int,
    decode_steps: int,
    actual_dec: Path,
    actual_aicpu: Path,
    golden_dir: Path,
) -> dict:
    rank_dir = f"rank_{rank}"
    dec_sem = actual_dec / rank_dir / "semantic"
    aicpu_sem = actual_aicpu / rank_dir / "semantic"
    gold_sem = golden_dir / rank_dir / "semantic"

    backend_rows = compare_directories(
        dec_sem,
        aicpu_sem,
        atol=0.0,
        rtol=0.0,
        verbose=False,
        stop_on_first_failure=True,
        strict_dtype=True,
    )
    assert backend_rows and all(row["passed"] for row in backend_rows)
    backend_names = {row["name"] for row in backend_rows}

    expected_prefixes = [""] + [f"decode_{s}." for s in range(decode_steps)]
    kv_checked_count = 0
    for pref in expected_prefixes:
        for li in range(layers):
            for suffix in (
                f"model.layers.{li}.self_attn.kv_cache_valid_bytes",
                f"model.layers.{li}.self_attn.index_k_valid_bytes",
                f"model.layers.{li}.self_attn.index_k_scale_valid",
            ):
                key = pref + suffix
                assert key in backend_names, f"rank {rank} missing KV comparison key {key}"
                kv_checked_count += 1

    try:
        gold_rows = compare_directories(
            dec_sem,
            gold_sem,
            atol=0.0,
            rtol=0.0,
            verbose=False,
            stop_on_first_failure=False,
            strict_dtype=True,
        )
    except AssertionError:
        gold_rows = json.loads((dec_sem / "comparison.json").read_text(encoding="utf-8"))

    assert len(gold_rows) == len(backend_rows)
    prefill_rows = [row for row in gold_rows if not row["name"].startswith("decode_")]
    assert prefill_rows and all(row["passed"] for row in prefill_rows), (
        f"TP2 rank {rank} L{layers} Prefill vs BlockRT Golden failed strict 0.0 check: "
        f"{[r for r in prefill_rows if not r['passed']][:2]}"
    )
    for row in gold_rows:
        assert row.get("dtype_match") is True, row
        assert row.get("nonfinite_elements", 0) == 0, row
        assert "mismatched_elements" in row, row

    nonzero_gold = [row for row in gold_rows if not row["passed"]]
    first_nonzero = (
        {
            "name": nonzero_gold[0]["name"],
            "max_abs_error": nonzero_gold[0]["max_abs_error"],
            "mismatched_elements": nonzero_gold[0]["mismatched_elements"],
            "elements": nonzero_gold[0]["elements"],
        }
        if nonzero_gold
        else None
    )
    logits_rows = [row for row in gold_rows if row["name"] == "logits" or row["name"].endswith(".logits")]
    kv_byte_rows = [
        row for row in gold_rows
        if row["name"].endswith(("kv_cache_valid_bytes", "index_k_valid_bytes"))
    ]
    kv_scale_rows = [
        row for row in gold_rows
        if row["name"].endswith("index_k_scale_valid")
    ]
    logits_max_abs = max((float(row["max_abs_error"] or 0.0) for row in logits_rows), default=0.0)
    kv_byte_max_abs = max((float(row["max_abs_error"] or 0.0) for row in kv_byte_rows), default=0.0)
    kv_scale_max_abs = max((float(row["max_abs_error"] or 0.0) for row in kv_scale_rows), default=0.0)
    kv_max_abs = max(kv_byte_max_abs, kv_scale_max_abs)
    assert logits_max_abs <= 0.125 and kv_byte_max_abs <= 1.0 and kv_scale_max_abs <= 0.125, (
        f"TP2 rank {rank} L{layers} exceeded numerical decode tolerance: "
        f"logits_max_abs={logits_max_abs}, kv_byte_max_abs={kv_byte_max_abs}, "
        f"kv_scale_max_abs={kv_scale_max_abs}"
    )

    maps_audit = json.loads((actual_dec / rank_dir / "process_maps_audit.json").read_text(encoding="utf-8"))
    assert maps_audit["clean"] is True and not maps_audit["forbidden_matches"], maps_audit

    session_trace = json.loads(
        (actual_dec / rank_dir / "decentralized_session_trace.json").read_text(encoding="utf-8")
    )
    assert len(session_trace) == decode_steps + 1
    prefill_entry = session_trace[0]
    assert prefill_entry["phase"] == "prefill" and prefill_entry["kv_len"] == 8
    decode_entries = session_trace[1:]
    decode_graph_ids = {e["runtime_report"]["graph_id"] for e in decode_entries}
    assert len(decode_graph_ids) == 1, f"rank {rank} L{layers} Decode used multiple sessions: {decode_graph_ids}"
    assert decode_graph_ids != {prefill_entry["runtime_report"]["graph_id"]}
    decode_coll_orders = {tuple(tuple(x) for x in e["runtime_report"].get("collective_order", [])) for e in decode_entries}
    assert len(decode_coll_orders) == 1 and next(iter(decode_coll_orders)), (
        f"rank {rank} L{layers} Decode collective_order invalid: {decode_coll_orders}"
    )

    for step_idx, entry in enumerate(decode_entries, start=1):
        rep = entry["runtime_report"]
        assert entry["phase"] == "decode"
        assert entry["kv_len"] == 8 + step_idx
        assert rep["context_uploads"] == 1
        assert rep["callback_uploads"] == 0
        assert rep["expected_gen"] == step_idx
        assert rep["launch_count"] == step_idx

    expert_trace = {}
    if layers >= 4:
        moe_layers = sorted(prefill_entry["active_experts_by_layer"].keys(), key=int)
        assert moe_layers, f"rank {rank} expected MoE layers for layers={layers}"
        for li_str in moe_layers:
            counts = [entry["active_experts_by_layer"].get(li_str) for entry in session_trace]
            assert all(c is not None and c > 0 for c in counts), (
                f"rank {rank} missing MoE active expert counts layer {li_str}: {counts}"
            )
            expert_trace[f"layer_{li_str}"] = counts

    return {
        "rank": rank,
        "dec_vs_aicpu_bit_exact": len(backend_rows),
        "boundaries_checked": len(gold_rows),
        "kv_checks": kv_checked_count,
        "dec_vs_blockrt_bit_exact": len(gold_rows) - len(nonzero_gold),
        "prefill_vs_blockrt_bit_exact": len(prefill_rows),
        "first_nonzero_vs_blockrt": first_nonzero,
        "logits_max_abs_vs_blockrt": logits_max_abs,
        "kv_byte_max_abs_vs_blockrt": kv_byte_max_abs,
        "kv_scale_max_abs_vs_blockrt": kv_scale_max_abs,
        "kv_valid_max_abs_vs_blockrt": kv_max_abs,
        "prefill_graph_id": prefill_entry["runtime_report"]["graph_id"],
        "decode_graph_id": next(iter(decode_graph_ids)),
        "prefill_collective_order": prefill_entry["runtime_report"].get("collective_order", []),
        "decode_collective_order": [list(x) for x in next(iter(decode_coll_orders))],
        "active_experts_trace": expert_trace,
        "proc_maps_clean": True,
    }


def _run_golden_tp2_decode_case(
    *,
    pipeline_script: Path,
    runtime_home: Path,
    golden_root: Path,
    work_dir: Path,
    base_device_id: int,
    layers: int,
    decode_steps: int,
    objdump_bin: Path,
) -> dict:
    actual_aicpu = work_dir / f"actual_aicpu_tp2_l{layers}"
    actual_dec = work_dir / f"actual_dec_tp2_l{layers}"
    triton_cache = work_dir / f"triton_cache_tp2_l{layers}"

    golden_dir_aicpu, rc_aicpu, _ = _invoke_tp2_pipeline_worker(
        pipeline_script=pipeline_script,
        runtime_home=runtime_home,
        golden_root=golden_root,
        actual_dir=actual_aicpu,
        base_device_id=base_device_id,
        layers=layers,
        decode_steps=decode_steps,
        execution_backend="aicpu",
    )
    golden_dir, rc_dec, _ = _invoke_tp2_pipeline_worker(
        pipeline_script=pipeline_script,
        runtime_home=runtime_home,
        golden_root=golden_root,
        actual_dir=actual_dec,
        base_device_id=base_device_id,
        layers=layers,
        decode_steps=decode_steps,
        execution_backend="decentralized",
        triton_cache=triton_cache,
    )
    assert golden_dir == golden_dir_aicpu

    ranks = {
        f"rank_{r}": _verify_tp2_rank(
            rank=r,
            layers=layers,
            decode_steps=decode_steps,
            actual_dec=actual_dec,
            actual_aicpu=actual_aicpu,
            golden_dir=golden_dir,
        )
        for r in (0, 1)
    }
    assert ranks["rank_0"]["prefill_collective_order"] == ranks["rank_1"]["prefill_collective_order"]
    assert ranks["rank_0"]["decode_collective_order"] == ranks["rank_1"]["decode_collective_order"]

    isa_audit = _audit_tp2_decode_npubins(triton_cache, objdump_bin, f"TP2_L{layers}")
    print(
        f"[PASS] GLM5.2 TP2 L{layers} Continuous {decode_steps}-step Decode: "
        f"rank0/1 dec_vs_aicpu={ranks['rank_0']['dec_vs_aicpu_bit_exact']}/"
        f"{ranks['rank_1']['dec_vs_aicpu_bit_exact']} bit-exact, "
        f"coll_ops={len(ranks['rank_0']['decode_collective_order'])}, "
        f"logits_max_abs=({ranks['rank_0']['logits_max_abs_vs_blockrt']:.6f}, "
        f"{ranks['rank_1']['logits_max_abs_vs_blockrt']:.6f}), ISA/maps clean",
        flush=True,
    )
    return {
        "layers": layers,
        "tp_size": 2,
        "decode_steps": decode_steps,
        "pipeline_rc_aicpu": rc_aicpu,
        "pipeline_rc_decentralized": rc_dec,
        "ranks": ranks,
        "isa_audit": isa_audit,
    }


def _rope_tables(config: dict, capacity: int) -> dict[str, torch.Tensor]:
    dim = int(config["qk_rope_head_dim"])
    inv = 1.0 / (1000000.0 ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.arange(capacity).float()[:, None] * inv[None, :]
    return {
        "sin": angles.sin().repeat(1, 2).bfloat16(),
        "cos": angles.cos().repeat(1, 2).bfloat16(),
        "index_rope": torch.cat((angles.cos(), angles.sin()), -1).bfloat16(),
    }


def _step_batch_info(
    base_info: ForwardBatchInfo,
    device_rope: dict[str, torch.Tensor],
    positions: torch.Tensor,
    device: str,
) -> ForwardBatchInfo:
    total_len = int(positions[-1].item()) + 1
    blocks = (total_len + 127) // 128
    return ForwardBatchInfo(
        sin_cos_cache=None,
        k_cache=base_info.k_cache,
        v_cache=base_info.v_cache,
        num_blocks=blocks,
        block_tables=torch.arange(blocks, dtype=torch.int32, device=device).reshape(1, blocks),
        slot_mapping=positions.reshape(-1, 1),
        q_seq_len=torch.tensor([positions.numel()], dtype=torch.int32, device=device),
        kv_seq_len=torch.tensor([total_len], dtype=torch.int32, device=device),
        num_tokens=positions.numel(),
        mask=None,
        mask_type=1,
        mla_sin_cache=device_rope["sin"].index_select(0, positions),
        mla_cos_cache=device_rope["cos"].index_select(0, positions),
        index_rope_positions=positions,
        index_cos_sin_cache=device_rope["index_rope"],
        index_k_buffer=base_info.index_k_buffer,
        index_k_scale_buffer=base_info.index_k_scale_buffer,
    )


def _assert_clean_proc_maps() -> None:
    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    matched = sorted({
        line.strip().split()[-1]
        for line in maps_text.splitlines()
        if any(tok in line for tok in _FORBIDDEN_LIBS)
    })
    assert not matched, f"Forbidden AICPU/callback libraries loaded: {matched}"


def _run_ar_and_kv_bounds_worker(args: argparse.Namespace) -> None:
    os.environ["MK_ASCENDC_COLLECTIVE_IMPL"] = "planned"
    if args.backend == "decentralized":
        os.environ.pop("MEGA_KERNEL_HOME", None)
    else:
        if not os.environ.get("MEGA_KERNEL_HOME", "").strip():
            td_rt = os.environ.get("MEGAKERNEL_NPU_RUNTIME_HOME", "").strip()
            os.environ["MEGA_KERNEL_HOME"] = td_rt if td_rt else str(Path(args.runtime_home) / "output")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == 2
    device_id = args.device + local_rank
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    ensure_mega_backend_registered()
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=15),
    )

    try:
        cfg = json.loads((Path(args.ckpt_dir) / "config.json").read_text(encoding="utf-8"))
        capacity = int(args.capacity)
        prefill_tokens = 8
        decode_steps = 4 if args.new_session_only else 16
        rope_cpu = _rope_tables(cfg, capacity)
        device_rope = {k: v.to(device) for k, v in rope_cpu.items()}
        batch_req = {
            "input_ids": torch.tensor([11, 23, 37, 41, 53, 61, 73, 89], dtype=torch.int32),
            "positions": torch.arange(prefill_tokens, dtype=torch.int64),
            **rope_cpu,
        }

        rt = Glm52Runtime.from_checkpoint(
            args.ckpt_dir,
            layers=1,
            tp_size=2,
            tp_rank=rank,
            device=device,
            capacity=capacity,
            rope_tables=rope_cpu,
            runtime_plan=RuntimePlan(execution_backend=args.backend),
        )
        try:
            info, ids, pos = bridge._batch(cfg, batch_req, ForwardBatchInfo, device)
            with torch.no_grad():
                p_logits = rt.forward(ids, pos, info=info)
            torch.npu.synchronize()
            next_tok = int(p_logits[-1].argmax(dim=-1).item())
            ar_tokens = [next_tok]
            last_logits_cpu = p_logits.detach().cpu().clone()

            cur_info = info
            decode_graph_ids = []
            for step in range(decode_steps):
                tok = torch.tensor([next_tok], dtype=torch.int32, device=device)
                dpos = torch.tensor([prefill_tokens + step], dtype=torch.int64, device=device)
                cur_info = _step_batch_info(cur_info, device_rope, dpos, device)
                with torch.no_grad():
                    d_logits = rt.forward(tok, dpos, info=cur_info)
                torch.npu.synchronize()
                next_tok = int(d_logits[-1].argmax(dim=-1).item())
                ar_tokens.append(next_tok)
                last_logits_cpu = d_logits.detach().cpu().clone()
                if args.backend == "decentralized":
                    rep = rt.last_builder.runtime_report()
                    decode_graph_ids.append(rep["graph_id"])
                    assert rep["launch_count"] == step + 1

            result = {
                "rank": rank,
                "backend": args.backend,
                "capacity": capacity,
                "ar_tokens": ar_tokens,
                "final_logits_head": [float(v) for v in last_logits_cpu.flatten()[:8]],
                "hbm_peak_bytes": int(torch.npu.max_memory_allocated(device_id)),
                "rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            }

            if args.backend == "decentralized":
                assert len(set(decode_graph_ids)) == 1
                result["decode_graph_id"] = decode_graph_ids[0]
                if not args.new_session_only:
                    launches_before_oob = rt.last_builder.runtime_report()["launch_count"]

                    # Verify KV cache/positions bounds reject invalid requests before device submission.
                    bad_pos = torch.tensor([capacity], dtype=torch.int64, device=device)
                    bad_tok = torch.tensor([ar_tokens[-1]], dtype=torch.int32, device=device)
                    raised_pos = False
                    try:
                        rt.forward(bad_tok, bad_pos, info=cur_info)
                    except ValueError:
                        raised_pos = True
                    assert raised_pos, "Expected OOB positions to raise ValueError"

                    bad_slot_info = ForwardBatchInfo(
                        sin_cos_cache=cur_info.sin_cos_cache,
                        k_cache=cur_info.k_cache,
                        v_cache=cur_info.v_cache,
                        num_blocks=cur_info.num_blocks,
                        block_tables=cur_info.block_tables,
                        slot_mapping=torch.tensor([[capacity]], dtype=torch.int64, device=device),
                        q_seq_len=cur_info.q_seq_len,
                        kv_seq_len=cur_info.kv_seq_len,
                        num_tokens=1,
                        mask=None,
                        mask_type=1,
                        mla_sin_cache=cur_info.mla_sin_cache,
                        mla_cos_cache=cur_info.mla_cos_cache,
                        index_rope_positions=cur_info.index_rope_positions,
                        index_cos_sin_cache=cur_info.index_cos_sin_cache,
                        index_k_buffer=cur_info.index_k_buffer,
                        index_k_scale_buffer=cur_info.index_k_scale_buffer,
                    )
                    ok_pos = torch.tensor([prefill_tokens + decode_steps], dtype=torch.int64, device=device)
                    raised_slot = False
                    try:
                        rt.forward(bad_tok, ok_pos, info=bad_slot_info)
                    except ValueError:
                        raised_slot = True
                    assert raised_slot, "Expected OOB slot_mapping to raise ValueError"

                    bad_kv_info = ForwardBatchInfo(
                        sin_cos_cache=cur_info.sin_cos_cache,
                        k_cache=cur_info.k_cache,
                        v_cache=cur_info.v_cache,
                        num_blocks=cur_info.num_blocks,
                        block_tables=cur_info.block_tables,
                        slot_mapping=ok_pos.reshape(-1, 1),
                        q_seq_len=cur_info.q_seq_len,
                        kv_seq_len=torch.tensor([capacity + 1], dtype=torch.int32, device=device),
                        num_tokens=1,
                        mask=None,
                        mask_type=1,
                        mla_sin_cache=cur_info.mla_sin_cache,
                        mla_cos_cache=cur_info.mla_cos_cache,
                        index_rope_positions=cur_info.index_rope_positions,
                        index_cos_sin_cache=cur_info.index_cos_sin_cache,
                        index_k_buffer=cur_info.index_k_buffer,
                        index_k_scale_buffer=cur_info.index_k_scale_buffer,
                    )
                    raised_kv = False
                    try:
                        rt.forward(bad_tok, ok_pos, info=bad_kv_info)
                    except ValueError:
                        raised_kv = True
                    assert raised_kv, "Expected OOB kv_seq_len to raise ValueError"
                    assert rt.last_builder.runtime_report()["launch_count"] == launches_before_oob
                    result["kv_oob_rejected_pre_submit"] = True
                _assert_clean_proc_maps()
                result["proc_maps_clean"] = True
        finally:
            rt.close()

        tag = "new_session_cap512" if args.new_session_only else args.backend
        out_path = Path(args.out_dir) / f"{tag}_rank_{rank}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_ar_and_kv_bounds_tp2(
    *,
    runtime_home: Path,
    work_dir: Path,
    base_device_id: int,
) -> dict:
    cfg = random_ckpt.configuration(None, 1, False)
    cfg["num_nextn_predict_layers"] = 0
    ckpt_dir = random_ckpt.generate(work_dir / "ar_l1_ckpt", cfg, seed=19)
    out_dir = work_dir / "ar_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()

    runs = [
        ("aicpu", 256, False),
        ("decentralized", 256, False),
        ("decentralized", 512, True),
    ]
    for backend, cap, new_sess in runs:
        env = _worker_subprocess_env(
            runtime_home,
            backend,
            include_runtime_paths=(backend == "aicpu"),
        )
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nnodes=1", "--nproc-per-node=2", "--max-restarts=0",
            str(Path(__file__).resolve()),
            "--ar-worker",
            "--backend", backend,
            "--capacity", str(cap),
            "--device", str(base_device_id),
            "--ckpt-dir", str(ckpt_dir),
            "--runtime-home", str(runtime_home),
            "--out-dir", str(out_dir),
        ]
        if new_sess:
            cmd.append("--new-session-only")
        subprocess.run(cmd, env=env, check=True, timeout=600)

    ai_r0 = json.loads((out_dir / "aicpu_rank_0.json").read_text(encoding="utf-8"))
    ai_r1 = json.loads((out_dir / "aicpu_rank_1.json").read_text(encoding="utf-8"))
    dec_r0 = json.loads((out_dir / "decentralized_rank_0.json").read_text(encoding="utf-8"))
    dec_r1 = json.loads((out_dir / "decentralized_rank_1.json").read_text(encoding="utf-8"))
    new_r0 = json.loads((out_dir / "new_session_cap512_rank_0.json").read_text(encoding="utf-8"))
    new_r1 = json.loads((out_dir / "new_session_cap512_rank_1.json").read_text(encoding="utf-8"))
    assert dec_r0["ar_tokens"] == dec_r1["ar_tokens"] == ai_r0["ar_tokens"] == ai_r1["ar_tokens"], (
        f"Autoregressive token mismatch across ranks/backends: "
        f"dec_r0={dec_r0['ar_tokens']} dec_r1={dec_r1['ar_tokens']} "
        f"ai_r0={ai_r0['ar_tokens']} ai_r1={ai_r1['ar_tokens']}"
    )
    assert new_r0["ar_tokens"] == dec_r0["ar_tokens"][:len(new_r0["ar_tokens"])]
    assert new_r1["ar_tokens"] == dec_r1["ar_tokens"][:len(new_r1["ar_tokens"])]
    assert dec_r0["kv_oob_rejected_pre_submit"] and dec_r1["kv_oob_rejected_pre_submit"]
    assert new_r0["capacity"] == 512 and new_r1["capacity"] == 512
    print(
        f"[PASS] GLM5.2 TP2 1L 16-step Autoregressive Decode + KV Bounds + New Session(cap=512): "
        f"tokens_match={len(dec_r0['ar_tokens'])}, kv_oob_rejected=True, new_session=True",
        flush=True,
    )
    return {
        "ar_tokens": dec_r0["ar_tokens"],
        "dec_vs_aicpu_tokens_exact": True,
        "rank_0": dec_r0,
        "rank_1": dec_r1,
        "new_session_cap512_rank_0": new_r0,
        "new_session_cap512_rank_1": new_r1,
        "aicpu_rank_0_hbm_peak_bytes": ai_r0["hbm_peak_bytes"],
        "aicpu_rank_1_hbm_peak_bytes": ai_r1["hbm_peak_bytes"],
    }


def test_glm5_2_tp2_decode_1l_4l_and_bounds(
    base_device_id: int,
    runtime_home_arg: str = "",
    golden_root_arg: str = "",
    artifact_dir_arg: str = "",
) -> dict:
    runtime_home = _resolve_runtime_home(runtime_home_arg)
    td_source = _resolve_td_source()
    objdump_bin = _resolve_objdump_bin()
    with tempfile.TemporaryDirectory(prefix="glm52_tp2_decode_") as tmpdir:
        tmp = Path(tmpdir)
        golden_root = _resolve_golden_root(tmp, golden_root_arg)
        pipeline_script = _build_overlay(td_source, runtime_home, tmp / "overlay")
        l1 = _run_golden_tp2_decode_case(
            pipeline_script=pipeline_script,
            runtime_home=runtime_home,
            golden_root=golden_root,
            work_dir=tmp,
            base_device_id=base_device_id,
            layers=1,
            decode_steps=16,
            objdump_bin=objdump_bin,
        )
        l4 = _run_golden_tp2_decode_case(
            pipeline_script=pipeline_script,
            runtime_home=runtime_home,
            golden_root=golden_root,
            work_dir=tmp,
            base_device_id=base_device_id,
            layers=4,
            decode_steps=16,
            objdump_bin=objdump_bin,
        )
        ar = _run_ar_and_kv_bounds_tp2(
            runtime_home=runtime_home,
            work_dir=tmp,
            base_device_id=base_device_id,
        )
        summary = {
            "layers_1": l1,
            "layers_4": l4,
            "autoregressive_and_bounds": ar,
        }
        artifact_dir = artifact_dir_arg.strip() or os.environ.get("DECENTRALIZED_ARTIFACT_DIR", "").strip()
        out_dir = Path(artifact_dir).expanduser().resolve() if artifact_dir else (Path(tempfile.gettempdir()) / "decentralized_artifacts")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "glm5_2_tp2_1l_4l_decode_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8",
        )
        return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    parser.add_argument("--ar-worker", action="store_true")
    parser.add_argument("--backend", choices=("aicpu", "decentralized"), default="decentralized")
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--new-session-only", action="store_true")
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--runtime-home", default="")
    parser.add_argument("--golden-root", default="")
    parser.add_argument("--artifact-dir", default="")
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()
    if args.ar_worker:
        _run_ar_and_kv_bounds_worker(args)
        return 0
    test_glm5_2_tp2_decode_1l_4l_and_bounds(
        args.device,
        runtime_home_arg=args.runtime_home,
        golden_root_arg=args.golden_root,
        artifact_dir_arg=args.artifact_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
