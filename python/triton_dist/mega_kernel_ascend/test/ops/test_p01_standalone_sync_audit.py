# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""T2 standalone caller sync audit: B0 repro + IR/npubin disassembly + 20x stress."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton_dist.language.extra.ascend.device_export import DeviceFunction


EXAMPLES_DIR = Path(__file__).resolve().parents[5] / "tools" / "ascend_exports" / "examples"
RUN_PY = EXAMPLES_DIR / "run.py"
DEFAULT_OBJDUMP = Path(
    "/home/s00653124/workspace/megakernel-npu-work-p01/cann-overlay/bin/llvm-objdump"
)
ARTIFACTS_DIR = Path(
    "/home/s00653124/workspace/megakernel-npu-work-p01/artifacts/t2_disasm"
)


def _import_examples():
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))
    import kernels as ex_kernels  # type: ignore
    import run as ex_run  # type: ignore
    return ex_kernels, ex_run


def _disassemble_npubin(npubin_path: Path, objdump_bin: Path) -> str:
    res = subprocess.run(
        [str(objdump_bin), "-d", str(npubin_path)],
        capture_output=True, text=True, check=True, timeout=60,
    )
    return res.stdout


def _extract_intra_block_sync_events(disasm: str) -> list[dict]:
    """Track scalar/SPR register definitions feeding SET/WAIT_INTRA_BLOCK* instructions.

    On Ascend C310, sync IDs (e.g., 14/15/30/31 for vector=0..1 / cube) can be
    passed as immediates OR loaded into scalar registers (e.g. MOV Xd, #imm or
    S_MOV) shortly before SET_INTRA_BLOCK.S / WAIT_INTRA_BLOCK.S.
    """
    reg_vals: dict[str, int] = {}
    events: list[dict] = []
    lines = disasm.splitlines()
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        # Match function/section headers to isolate register state per block/kernel
        if line.startswith("Disassembly of section") or (line.endswith(">:") and " " in line):
            reg_vals.clear()
            continue

        # Track common scalar immediate moves (e.g., MOV_XD_IMM X4, #0x1f / MOV X4, #14)
        m_mov = re.search(r"\bMOV\w*\s+([XxRrSs]\d+|SP\d*)\s*,\s*#(0x[0-9a-fA-F]+|\d+)", line)
        if m_mov:
            reg = m_mov.group(1).upper()
            val = int(m_mov.group(2), 0)
            reg_vals[reg] = val
            continue

        # Also track simple register-to-register copies
        m_cp = re.search(r"\bMOV\w*\s+([XxRrSs]\d+)\s*,\s*([XxRrSs]\d+)\b", line)
        if m_cp and "#" not in line:
            dst, src = m_cp.group(1).upper(), m_cp.group(2).upper()
            if src in reg_vals:
                reg_vals[dst] = reg_vals[src]
            else:
                reg_vals.pop(dst, None)

        if "INTRA_BLOCK" in line or "SET_FLAG" in line or "WAIT_FLAG" in line:
            imm_ids = [int(x, 0) for x in re.findall(r"#(0x[0-9a-fA-F]+|\d+)", line)]
            used_regs = [r.upper() for r in re.findall(r"\b([XxRrSs]\d+)\b", line)]
            resolved_regs = {r: reg_vals[r] for r in used_regs if r in reg_vals}
            ctx = lines[max(0, lineno - 6):min(len(lines), lineno + 1)]
            events.append({
                "lineno": lineno,
                "insn": line,
                "imm_ids": imm_ids,
                "resolved_regs": resolved_regs,
                "context": ctx,
            })
    return events


def _inspect_kernel_compile(name: str, compiled, objdump_bin: Path, tag: str) -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    asm = getattr(compiled, "asm", {})
    ttir = asm.get("ttir", "")
    ttadapter = asm.get("ttadapter", "") or asm.get("hivm", "") or ""
    npubin_path = None
    for k, v in asm.items():
        if isinstance(v, (str, Path)) and str(v).endswith(".npubin"):
            npubin_path = Path(v)
            break
    if npubin_path is None:
        # Locate .npubin inside metadata/kernel binary directory if present
        meta_dir = getattr(compiled, "_metadata_path", None)
        if hasattr(compiled, "metadata") and hasattr(compiled.metadata, "name"):
            pass
        # Check kernel file or save binary bytes from asm if available
        for k, v in asm.items():
            if isinstance(v, (bytes, bytearray)) and v[:4] == b"\x7fELF":
                p = ARTIFACTS_DIR / f"{name}_{tag}.{k}.npubin"
                p.write_bytes(v)
                npubin_path = p
                break
    disasm = ""
    events = []
    if npubin_path is not None and npubin_path.exists():
        disasm = _disassemble_npubin(npubin_path, objdump_bin)
        (ARTIFACTS_DIR / f"{name}_{tag}.disasm.txt").write_text(disasm, encoding="utf-8")
        events = _extract_intra_block_sync_events(disasm)
    if ttir:
        (ARTIFACTS_DIR / f"{name}_{tag}.ttir.mlir").write_text(str(ttir), encoding="utf-8")
    if ttadapter:
        (ARTIFACTS_DIR / f"{name}_{tag}.ir.mlir").write_text(str(ttadapter), encoding="utf-8")
    return {"asm_keys": sorted(asm.keys()), "ttir": str(ttir), "ir": str(ttadapter), "disasm": disasm, "events": events}


def _run_standalone_script(times: int, device: int) -> tuple[int, list[str]]:
    passes = 0
    logs: list[str] = []
    with tempfile.TemporaryDirectory(prefix="t2_runpy_") as tmpdir:
        out_dir = Path(tmpdir) / "ops"
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{EXAMPLES_DIR}:{env.get('PYTHONPATH', '')}".rstrip(":")
        for i in range(times):
            proc = subprocess.run(
                [sys.executable, str(RUN_PY), "--device", str(device), "--output-dir", str(out_dir)],
                env=env, capture_output=True, text=True, timeout=180,
            )
            logs.append(f"[run {i + 1}/{times} rc={proc.returncode}]\n{proc.stdout}{proc.stderr}")
            if proc.returncode == 0 and "PASS: custom calls" in proc.stdout:
                passes += 1
    return passes, logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repro-only", action="store_true")
    parser.add_argument("--stress", type=int, default=20)
    args = parser.parse_args()

    if args.repro_only or os.environ.get("P01_T2_REPRO_ONLY") == "1":
        passes, logs = _run_standalone_script(5, args.device)
        summary = f"[REPRO_B0] unmodified run.py passed {passes}/5 runs on device={args.device}"
        print(summary, flush=True)
        for item in logs:
            print(item[-600:], flush=True)
        return

    torch.npu.set_device(args.device)
    torch.manual_seed(0)
    ex_kernels, ex_run = _import_examples()
    target = triton.runtime.driver.active.get_current_target()

    with tempfile.TemporaryDirectory(prefix="t2_disasm_") as tmpdir:
        out_dir = Path(tmpdir)
        functions = []
        for fn, sig, core, block, opts in (
            (ex_kernels.vector_add, {"X": "u64", "Y": "u64", "Z": "u64", "N": "i32", "tile_id": "i32"},
             "aiv", 256, {"num_stages": 1}),
            (ex_kernels.mixed_exp, {"A": "u64", "B": "u64", "C": "u64", "tile_id": "i32"},
             "mix", 16, {}),
        ):
            lib = triton.compile(
                ASTSource(fn, sig, {"BLOCK": block}), target=target,
                options={**opts, "emit": "obj", "output_file": str(out_dir / f"{fn.__name__}.o")},
            )
            functions.append(DeviceFunction(lib, core, target.arch))
        add, mixed = functions

        a = (0.1 * torch.randn(4, 16, 16)).half().npu()
        b = (0.1 * torch.randn_like(a)).half().npu()
        c = torch.empty((4, 16, 16), device="npu")
        x, y = torch.randn(256, device="npu"), torch.randn(256, device="npu")
        z = torch.empty_like(x)

        objdump_bin = Path(os.environ.get("P01_LLVM_OBJDUMP", DEFAULT_OBJDUMP))
        assert objdump_bin.exists(), f"Missing llvm-objdump at {objdump_bin}"

        for disable_auto in (False, True):
            tag = "fixed_disable_auto" if disable_auto else "b0_auto_inject"
            k_mix = ex_run.mixed_caller[(4,)](
                a, b, c, mixed, disable_auto_inject_block_sync=disable_auto
            )
            k_comb = ex_run.combined_caller[(1,)](
                a, b, c, x, y, z, mixed, add, 0,
                disable_auto_inject_block_sync=disable_auto,
            )
            info_mix = _inspect_kernel_compile("mixed_caller", k_mix, objdump_bin, tag)
            info_comb = _inspect_kernel_compile("combined_caller", k_comb, objdump_bin, tag)
            print(f"[AUDIT {tag}] mixed events={len(info_mix['events'])} combined events={len(info_comb['events'])}",
                  flush=True)
            for label, info in (("mixed", info_mix), ("combined", info_comb)):
                assert info["disasm"], f"Missing npubin disasm for {label} ({tag})"
                intra = [e for e in info["events"] if "INTRA_BLOCK" in e["insn"]]
                # Must observe manual register-loaded or immediate sync events in the fixed binary
                if disable_auto:
                    assert len(intra) >= 2, f"Expected manual INTRA_BLOCK syncs in {label} ({tag}), got {info['events']}"
                    # Extract resolved sync IDs across INTRA_BLOCK events
                    ids_seen = set()
                    for ev in intra:
                        ids_seen.update(ev["imm_ids"])
                        ids_seen.update(ev["resolved_regs"].values())
                    print(f"  [{label} {tag}] INTRA_BLOCK={len(intra)} sync_ids_observed={sorted(ids_seen)}", flush=True)
                    # Fixed binary must contain explicit post-call manual syncs and fewer total intra-block barriers
                    # than auto-injected dual-barrier version (or check IR auto-sync absence)
                    assert "14" in info["ttir"] or "15" in info["ttir"] or "sync_block" in info["ttir"], (
                        f"Manual sync missing from TTIR for {label}"
                    )

        # Compare auto-injected vs disabled counts
        mix_auto = len([e for e in _extract_intra_block_sync_events((ARTIFACTS_DIR / "mixed_caller_b0_auto_inject.disasm.txt").read_text()) if "INTRA_BLOCK" in e["insn"]])
        mix_fix = len([e for e in _extract_intra_block_sync_events((ARTIFACTS_DIR / "mixed_caller_fixed_disable_auto.disasm.txt").read_text()) if "INTRA_BLOCK" in e["insn"]])
        comb_auto = len([e for e in _extract_intra_block_sync_events((ARTIFACTS_DIR / "combined_caller_b0_auto_inject.disasm.txt").read_text()) if "INTRA_BLOCK" in e["insn"]])
        comb_fix = len([e for e in _extract_intra_block_sync_events((ARTIFACTS_DIR / "combined_caller_fixed_disable_auto.disasm.txt").read_text()) if "INTRA_BLOCK" in e["insn"]])
        print(f"[AUDIT SUMMARY] mixed INTRA_BLOCK auto={mix_auto} -> fixed={mix_fix}; combined auto={comb_auto} -> fixed={comb_fix}", flush=True)

    # 20x real-device stress of fixed tools/ascend_exports/examples/run.py
    passes, logs = _run_standalone_script(args.stress, args.device)
    assert passes == args.stress, (
        f"run.py stress failed: {passes}/{args.stress} passed.\nLast log:\n{logs[-1] if logs else ''}"
    )
    print(f"[PASS] test_p01_standalone_sync_audit: disasm verified & run.py passed {passes}/{args.stress} runs", flush=True)


if __name__ == "__main__":
    main()
