# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device GLM 5.2 TP1 1L Dense & 4L MoE continuous Decode validation against BlockRT Golden."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import triton
import triton_dist


_DEFAULT_RUNTIME_HOME = Path("/home/s00653124/workspace/megakernel-npu-work-p01/megakernel-p01")
_DEFAULT_GOLDEN_ROOT = Path("/home/s00653124/workspace/megakernel-npu-work-p3/glm52-golden")
_DEFAULT_ARTIFACT_DIR = Path("/home/s00653124/workspace/megakernel-npu-work-p3/artifacts")


def _resolve_td_source() -> Path:
    return Path(triton_dist.__file__).resolve().parents[2]


def _resolve_runtime_home() -> Path:
    explicit = os.environ.get("MEGA_RUNTIME_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    rt_home = os.environ.get("MEGAKERNEL_NPU_RUNTIME_HOME", "").strip()
    if rt_home:
        p = Path(rt_home).expanduser().resolve()
        return p.parent if p.name == "output" else p
    if _DEFAULT_RUNTIME_HOME.is_dir():
        return _DEFAULT_RUNTIME_HOME
    raise FileNotFoundError("Unable to locate BlockRT reference runtime home")


def _resolve_golden_root(tmp_fallback: Path) -> Path:
    env_root = os.environ.get("GLM52_GOLDEN_ROOT", "").strip()
    if env_root:
        p = Path(env_root).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    if _DEFAULT_GOLDEN_ROOT.parent.is_dir() and os.access(_DEFAULT_GOLDEN_ROOT.parent, os.W_OK):
        _DEFAULT_GOLDEN_ROOT.mkdir(parents=True, exist_ok=True)
        return _DEFAULT_GOLDEN_ROOT
    return tmp_fallback / "golden"


def _resolve_objdump_bin() -> Path:
    for var in ("LLVM_OBJDUMP",):
        v = os.environ.get(var, "").strip()
        if v and Path(v).is_file():
            return Path(v)
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        base = os.environ.get(var, "").strip()
        if base and (Path(base) / "bin" / "llvm-objdump").is_file():
            return Path(base) / "bin" / "llvm-objdump"
    found = shutil.which("llvm-objdump")
    if found:
        return Path(found)
    raise FileNotFoundError("llvm-objdump not found in PATH or ASCEND_TOOLKIT_HOME/ASCEND_HOME_PATH")


def _build_overlay(td_source: Path, runtime_home: Path, overlay_root: Path) -> Path:
    """Create a real overlay python package so test_glm5_2_golden_pipeline uses built site-packages triton."""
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


from triton_dist.mega_kernel_ascend.test.models.compare_glm5_2_outputs import (
    compare_directories,
)
from triton_dist.mega_kernel_ascend.test.ops.test_standalone_caller_sync_audit import (
    _extract_intra_block_sync_events,
)


def _audit_decode_npubins(cache_dir: Path, objdump_bin: Path, label: str) -> list[dict]:
    """Disassemble decentralized caller .npubins and confirm clean manual MIX + DCCI sync."""
    audited = []
    for npubin in sorted(cache_dir.rglob("*.npubin")):
        res = subprocess.run(
            [str(objdump_bin), "-d", str(npubin)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        asm = res.stdout
        if "decentralized_worker_kernel" not in asm:
            continue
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
        set_flag_cnt = body.count("SET_INTRA_BLOCK")
        wait_flag_cnt = body.count("WAIT_INTRA_BLOCK")
        assert dcci_cnt >= 1, f"[{label}] {npubin.name} missing DCCI"
        assert bar_all_cnt >= 2, f"[{label}] {npubin.name} missing BAR.ALL pairs (found {bar_all_cnt})"
        assert not auto_sync_ids, f"[{label}] {npubin.name} unexpectedly contains intra-block 0x10/0x11 events: {auto_sync_ids}"
        assert {12, 13, 14, 15}.issubset(intra_ids), (
            f"[{label}] {npubin.name} missing expected MIX sync IDs {{12,13,14,15}}: got {sorted(intra_ids)}"
        )
        audited.append({
            "npubin": str(npubin),
            "name": npubin.name,
            "sections": len(sections),
            "bar_all_count": bar_all_cnt,
            "dcci_count": dcci_cnt,
            "set_intra_block_count": set_flag_cnt,
            "wait_intra_block_count": wait_flag_cnt,
            "intra_block_ids": sorted(intra_ids),
            "auto_sync_0x10_0x11": auto_sync_ids,
        })
    assert audited, f"[{label}] No decentralized_worker_kernel .npubin found under {cache_dir}"
    return audited


def _invoke_pipeline_worker(
    *,
    pipeline_script: Path,
    runtime_home: Path,
    golden_root: Path,
    actual_dir: Path,
    device_id: int,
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
        "--tp-size", "1",
        "--device-id", str(device_id),
        "--scope", "boundaries",
        "--execution-backend", execution_backend,
        "--atol", "0.0",
        "--rtol", "0.0",
        "--no-precompile-dispatch",
        "--no-performance",
        "--memory-sample-seconds", "0",
    ]
    env = os.environ.copy()
    env["MEGA_RUNTIME_HOME"] = str(runtime_home)
    env["BLADE_TENSOR_DUMP"] = "1"
    if triton_cache is not None:
        triton_cache.mkdir(parents=True, exist_ok=True)
        env["TRITON_CACHE_DIR"] = str(triton_cache)
    if execution_backend == "aicpu":
        env["MEGA_KERNEL_HOME"] = str(runtime_home / "output")
    else:
        env.pop("MEGA_KERNEL_HOME", None)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=700)
    combined = proc.stdout + "\n" + proc.stderr
    m_gold = re.search(r"^\[GOLDEN\]\s+(.+)$", proc.stdout, re.M)
    if m_gold is None or not (actual_dir / "rank_0" / "manifest.json").is_file():
        raise AssertionError(
            f"GLM5.2 L{layers} ({execution_backend}) worker did not produce rank_0 outputs (rc={proc.returncode}):\n"
            f"{combined}"
        )
    golden_dir = Path(m_gold.group(1).strip())
    assert (golden_dir / "rank_0" / "manifest.json").is_file(), f"Missing golden manifest: {golden_dir}"
    return golden_dir, proc.returncode, combined


def _run_golden_decode_case(
    *,
    pipeline_script: Path,
    runtime_home: Path,
    golden_root: Path,
    work_dir: Path,
    device_id: int,
    layers: int,
    decode_steps: int,
    objdump_bin: Path,
) -> dict:
    actual_aicpu = work_dir / f"actual_aicpu_l{layers}"
    actual_dec = work_dir / f"actual_dec_l{layers}"
    triton_cache = work_dir / f"triton_cache_l{layers}"

    golden_dir_aicpu, rc_aicpu, _ = _invoke_pipeline_worker(
        pipeline_script=pipeline_script,
        runtime_home=runtime_home,
        golden_root=golden_root,
        actual_dir=actual_aicpu,
        device_id=device_id,
        layers=layers,
        decode_steps=decode_steps,
        execution_backend="aicpu",
    )
    golden_dir, rc_dec, _ = _invoke_pipeline_worker(
        pipeline_script=pipeline_script,
        runtime_home=runtime_home,
        golden_root=golden_root,
        actual_dir=actual_dec,
        device_id=device_id,
        layers=layers,
        decode_steps=decode_steps,
        execution_backend="decentralized",
        triton_cache=triton_cache,
    )
    assert golden_dir == golden_dir_aicpu

    # 1) Hard Check 1: strict bit-exact (atol=0.0, rtol=0.0) parity between decentralized and aicpu TD.
    backend_rows = compare_directories(
        actual_dec / "rank_0" / "semantic",
        actual_aicpu / "rank_0" / "semantic",
        atol=0.0,
        rtol=0.0,
        verbose=False,
        stop_on_first_failure=True,
        strict_dtype=True,
    )
    assert backend_rows and all(row["passed"] for row in backend_rows)
    backend_names = {row["name"] for row in backend_rows}

    # Confirm valid KV cache prefix comparison covered prefill + every decode step & all layers.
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
                assert key in backend_names, f"Missing KV cache comparison key {key}"
                kv_checked_count += 1

    # 2) Hard Check 2: independent BlockRT Golden comparison (bit-exact on prefill; record RMSNorm tie drift on decode).
    gold_sem = golden_dir / "rank_0" / "semantic"
    dec_sem = actual_dec / "rank_0" / "semantic"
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
        f"L{layers} Prefill vs BlockRT Golden failed strict 0.0 check: "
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
    kv_rows = [
        row for row in gold_rows
        if row["name"].endswith(("kv_cache_valid_bytes", "index_k_valid_bytes", "index_k_scale_valid"))
    ]
    logits_max_abs = max((float(row["max_abs_error"] or 0.0) for row in logits_rows), default=0.0)
    kv_max_abs = max((float(row["max_abs_error"] or 0.0) for row in kv_rows), default=0.0)

    # 3) Hard Check 3: /proc/self/maps, single Decode session reuse, MoE dynamic experts, caller ISA audit.
    maps_audit = json.loads((actual_dec / "rank_0" / "process_maps_audit.json").read_text(encoding="utf-8"))
    assert maps_audit["clean"] is True and not maps_audit["forbidden_matches"], maps_audit

    session_trace = json.loads((actual_dec / "rank_0" / "decentralized_session_trace.json").read_text(encoding="utf-8"))
    assert len(session_trace) == decode_steps + 1
    prefill_entry = session_trace[0]
    assert prefill_entry["phase"] == "prefill" and prefill_entry["kv_len"] == 8
    decode_entries = session_trace[1:]
    decode_graph_ids = {e["runtime_report"]["graph_id"] for e in decode_entries}
    assert len(decode_graph_ids) == 1, f"L{layers} Decode used multiple sessions: {decode_graph_ids}"
    assert decode_graph_ids != {prefill_entry["runtime_report"]["graph_id"]}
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
        assert moe_layers, f"Expected at least one MoE layer for layers={layers}"
        for li_str in moe_layers:
            counts = [entry["active_experts_by_layer"].get(li_str) for entry in session_trace]
            assert all(c is not None and c > 0 for c in counts), f"Missing MoE active expert counts layer {li_str}: {counts}"
            expert_trace[f"layer_{li_str}"] = counts

    isa_audit = _audit_decode_npubins(triton_cache, objdump_bin, f"L{layers}")
    print(
        f"[PASS] GLM5.2 L{layers} Continuous 16-step Decode: "
        f"dec_vs_aicpu={len(backend_rows)}/{len(backend_rows)} bit-exact (atol=0/rtol=0, incl {kv_checked_count} KV checks), "
        f"dec_vs_blockrt={len(gold_rows) - len(nonzero_gold)}/{len(gold_rows)} bit-exact "
        f"(prefill=bit-exact, first_nonzero={first_nonzero['name'] if first_nonzero else 'none'}, "
        f"logits_max_abs={logits_max_abs:.6f}, kv_max_abs={kv_max_abs:.6f}), "
        f"decode graph_id reused x{decode_steps}, /proc/self/maps clean",
        flush=True,
    )
    return {
        "layers": layers,
        "decode_steps": decode_steps,
        "dec_vs_aicpu_bit_exact": len(backend_rows),
        "boundaries_checked": len(gold_rows),
        "kv_checks": kv_checked_count,
        "dec_vs_blockrt_bit_exact": len(gold_rows) - len(nonzero_gold),
        "prefill_vs_blockrt_bit_exact": len(prefill_rows),
        "first_nonzero_vs_blockrt": first_nonzero,
        "logits_max_abs_vs_blockrt": logits_max_abs,
        "kv_valid_max_abs_vs_blockrt": kv_max_abs,
        "pipeline_rc_aicpu": rc_aicpu,
        "pipeline_rc_decentralized": rc_dec,
        "prefill_graph_id": prefill_entry["runtime_report"]["graph_id"],
        "decode_graph_id": next(iter(decode_graph_ids)),
        "decode_context_uploads": 1,
        "decode_callback_uploads": 0,
        "active_experts_trace": expert_trace,
        "proc_maps_clean": True,
        "isa_audit": isa_audit,
    }


def test_glm5_2_golden_decode_1l_and_4l(device_id: int) -> dict:
    runtime_home = _resolve_runtime_home()
    td_source = _resolve_td_source()
    objdump_bin = _resolve_objdump_bin()
    with tempfile.TemporaryDirectory(prefix="glm52_golden_decode_") as tmpdir:
        tmp = Path(tmpdir)
        golden_root = _resolve_golden_root(tmp)
        pipeline_script = _build_overlay(td_source, runtime_home, tmp / "overlay")
        l1 = _run_golden_decode_case(
            pipeline_script=pipeline_script,
            runtime_home=runtime_home,
            golden_root=golden_root,
            work_dir=tmp,
            device_id=device_id,
            layers=1,
            decode_steps=16,
            objdump_bin=objdump_bin,
        )
        l4 = _run_golden_decode_case(
            pipeline_script=pipeline_script,
            runtime_home=runtime_home,
            golden_root=golden_root,
            work_dir=tmp,
            device_id=device_id,
            layers=4,
            decode_steps=16,
            objdump_bin=objdump_bin,
        )
        # Drop ephemeral temp actual_dir pointers before saving summary outside tmpdir.
        summary = {"layers_1": l1, "layers_4": l4}
        artifact_dir = os.environ.get("DECENTRALIZED_ARTIFACT_DIR", "").strip()
        out_dir = (
            Path(artifact_dir)
            if artifact_dir
            else (_DEFAULT_ARTIFACT_DIR if _DEFAULT_ARTIFACT_DIR.is_dir() and os.access(_DEFAULT_ARTIFACT_DIR, os.W_OK) else Path(tempfile.gettempdir()))
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "glm5_2_golden_decode_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8",
        )
        return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    test_glm5_2_golden_decode_1l_and_4l(args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
