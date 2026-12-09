# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device verification of MIX provider Mode-4 internal events vs caller 13/12 & 15/14."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.models_blade.compiler import ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    TaskSpec,
    build_static_schedule,
    compile_decentralized_kernel,
    validate_static_schedule_invariants,
)
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.test.ops.test_ascendc_cube_mix import (
    e8m0_view,
    mx_dequant,
    mx_quant,
    quant_w4_nz,
)

_ARCH = "Ascend950PR_9579"

ARTIFACT_DIR = Path(
    os.environ.get("DECENTRALIZED_ARTIFACT_DIR")
    or (Path(tempfile.gettempdir()) / "triton_dist_decentralized_artifacts")
)


@triton.jit
def _ta_mix_probe(ios, args, tileid, tilecnt):
    """Lightweight MIX probe touching both AIC/AIV before/after real AscendC MIX ops."""
    io = ios.to(tl.pointer_type(tl.uint64))
    in_ptr = tl.load(io).to(tl.pointer_type(tl.float16))
    eye_ptr = tl.load(io + 1).to(tl.pointer_type(tl.float16))
    out_ptr = tl.load(io + 2).to(tl.pointer_type(tl.float32))
    r = tl.arange(0, 32)
    offs = tileid * 32 * 32 + r[:, None] * 32 + r[None, :]
    a = tl.load(in_ptr + offs)
    b = tl.load(eye_ptr + offs)
    c = tl.dot(a, b)
    tl.store(out_ptr + offs, c + 1.0)


@triton.jit
def _ta_aiv_copy_scale(ios, args, tileid, tilecnt):
    """Downstream AIV consumer running right after MIX provider exit sync."""
    io = ios.to(tl.pointer_type(tl.uint64))
    src_ptr = tl.load(io).to(tl.pointer_type(tl.float16))
    dst_ptr = tl.load(io + 1).to(tl.pointer_type(tl.float16))
    offs = tileid * 128 + tl.arange(0, 128)
    val = tl.load(src_ptr + offs)
    tl.store(dst_ptr + offs, val)


def _compile_ta(fn, core: str, symbol: str, tmpdir: Path, arch: str = _ARCH) -> DeviceFunction:
    lib = triton.compile(
        ASTSource(fn, {"ios": "u64", "args": "u64", "tileid": "i32", "tilecnt": "i32"}),
        target=GPUTarget("npu", arch, 0),
        options={
            # MIX _ta_mix_probe uses tl.dot -> UB + 1.0 and relies on internal Cube->Vector block sync
            # (matching test_mix_core_group_sync.py:515); outer decentralized caller still uses True.
            "disable_auto_inject_block_sync": (core != "mix"),
            "num_stages": 1,
            "emit": "obj",
            "output_file": str(tmpdir / f"{symbol}.o"),
            "export_symbol": symbol,
        },
    )
    return DeviceFunction(lib, core, arch)


def _resolve_llvm_objdump() -> str:
    for var in ("LLVM_OBJDUMP",):
        v = os.environ.get(var, "").strip()
        if v and Path(v).is_file():
            return v
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        base = os.environ.get(var, "").strip()
        if base:
            cand = Path(base) / "bin" / "llvm-objdump"
            if cand.exists():
                return str(cand)
    found = shutil.which("llvm-objdump")
    if found:
        return found
    raise FileNotFoundError("llvm-objdump not found in PATH or ASCEND_TOOLKIT_HOME/ASCEND_HOME_PATH")


def _audit_npubin_disasm(npubin_path: str, tag: str) -> dict:
    objdump = _resolve_llvm_objdump()
    res = subprocess.run([objdump, "-d", npubin_path], capture_output=True, text=True, check=True)
    text = res.stdout
    calls = re.findall(r"<(decentralized_worker_kernel[^>]*)>:", text)
    # Check per-function disassembly around ST_DEV and INTRA_BLOCK
    aic_block = re.search(r"<decentralized_worker_kernel_mix_aic[^>]*>:(.*?)(?=\n[0-9a-f]{16}\s+<|\Z)", text, re.S)
    aiv_block = re.search(r"<decentralized_worker_kernel_mix_aiv[^>]*>:(.*?)(?=\n[0-9a-f]{16}\s+<|\Z)", text, re.S)
    aic_txt = aic_block.group(1) if aic_block else ""
    aiv_txt = aiv_block.group(1) if aiv_block else ""
    subblock_guards_near_stdev = 0
    aiv_lines = aiv_txt.splitlines()
    for i, line in enumerate(aiv_lines):
        if "ST_DEV.b32" in line:
            window = "\n".join(aiv_lines[max(0, i - 6):i + 1])
            if "SUBBLOCKID" in window:
                subblock_guards_near_stdev += 1
    audit = {
        "tag": tag,
        "npubin": npubin_path,
        "worker_symbols": calls,
        "aic_set_intra_block_count": len(re.findall(r"SET_INTRA_BLOCK", aic_txt)),
        "aic_wait_intra_block_count": len(re.findall(r"WAIT_INTRA_BLOCK", aic_txt)),
        "aiv_set_intra_block_count": len(re.findall(r"SET_INTRA_BLOCK", aiv_txt)),
        "aiv_wait_intra_block_count": len(re.findall(r"WAIT_INTRA_BLOCK", aiv_txt)),
        "aiv_st_dev_count": len(re.findall(r"ST_DEV\.b32", aiv_txt)),
        "subblockid_guards_near_st_dev": subblock_guards_near_stdev,
    }
    assert audit["aic_set_intra_block_count"] >= 2
    assert audit["aiv_set_intra_block_count"] >= 2
    assert audit["subblockid_guards_near_st_dev"] == 0
    return audit


def test_grouped_matmul_w4a8_swiglu_empty_and_skewed_events(device_id: int) -> dict:
    """Exercise dtile_ascendc_grouped_matmul_w4a8_swiglu flag #12/#28 across empty lanes & skewed delays."""
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    E, N, K_dim, lanes = 32, 128, 128, 32

    torch.manual_seed(7)
    x_d, codes_a = mx_quant(torch.randn(16, K_dim, device=device))
    sa_d = e8m0_view(codes_a.reshape(16, -1, 2))
    w_d, codes_b, w_deq = quant_w4_nz(torch.randn(E, N, K_dim, device=device))
    sb_d = e8m0_view(codes_b.reshape(E, N, -1, 2))
    gl_d = torch.zeros((E,), dtype=torch.int64, device=device)
    act_d = torch.zeros((E + 1,), dtype=torch.int32, device=device)
    dep_d = torch.arange(E, dtype=torch.int64, device=device) + 37
    gate_up = torch.empty((16, N), dtype=torch.bfloat16, device=device)
    y_q = torch.empty((16, N // 2), dtype=torch.float8_e4m3fn, device=device)
    y_s = torch.empty((16, (N // 2) // 64, 2), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    y_org = torch.empty((16, N // 2), dtype=torch.bfloat16, device=device)
    ready = torch.empty((E,), dtype=torch.int64, device=device)
    x_deq_cpu = mx_dequant(x_d, codes_a).cpu()
    w_deq_cpu = w_deq.cpu()

    probe_builder = ModelBuilder(memory_policy="external", hardware=hw, tiling_options=TilingOptions(prune=False))
    probe_builder.make_ascendc_grouped_matmul_gateup_swiglu_quant(
        x_d, w_d, gl_d, sa_d, sb_d, act_d, dep_d, gate_up, y_q, y_s, y_org, ready,
        expert_tile_count=lanes,
    )
    gmm_args = probe_builder._tiling[0].packed_args
    assert int(probe_builder._tiling[0].tilecnt) == lanes
    probe_builder.finalize()

    eye = torch.eye(32, dtype=torch.float16, device=device).unsqueeze(0).expand(lanes, -1, -1).contiguous()
    pre_in = torch.ones((lanes, 32, 32), dtype=torch.float16, device=device) * 2.0
    pre_out = torch.empty((lanes, 32, 32), dtype=torch.float32, device=device)
    post_out = torch.empty((lanes, 32, 32), dtype=torch.float32, device=device)

    with tempfile.TemporaryDirectory(prefix="mix_evt_gmm_") as tmp:
        fn_mix = _compile_ta(_ta_mix_probe, "mix", "mix_probe_pre", Path(tmp), _ARCH)
        ops = [
            OpSpec(op_id=0, name="mix_probe", core_mode="mix", device_fn=fn_mix),
            OpSpec(
                op_id=1,
                name="gmm_swiglu",
                core_mode="mix",
                ascendc_symbol="dtile_ascendc_grouped_matmul_w4a8_swiglu",
            ),
        ]
        compiled = compile_decentralized_kernel(
            ops, launch_mode="mix", slot_stride=16, use_dcci=True,
            enable_instrumentation=True,
        )

        # Skewed delays put heavy pressure on #12/#28 between _mix_entry_sync and provider Stage 1->2 handoff.
        delay_profiles = [
            (0, 0, 0),
            (5000, 0, 0),
            (0, 5000, 0),
            (0, 0, 5000),
        ]
        rounds_tested = 0
        isa_audit = None
        for delays in delay_profiles:
            tasks = []
            tid = 0
            # Stage 0: TA MIX probe across 28 core groups; Stage 1: GMM+SwiGLU 32 lanes (all MIX); Stage 2: TA MIX post check.
            for cg in range(lanes):
                tasks.append(TaskSpec(
                    task_id=tid, op_name="mix_probe", core_group=cg % 28, role="mix",
                    ios_ptrs=(pre_in.data_ptr(), eye.data_ptr(), pre_out.data_ptr()),
                    args_bytes=b"", tile_id=cg, tile_count=lanes, deps=(), role_delays=delays,
                ))
                tid += 1
            for lane in range(lanes):
                tasks.append(TaskSpec(
                    task_id=tid, op_name="gmm_swiglu", core_group=lane % 28, role="mix",
                    ios_ptrs=(
                        x_d.data_ptr(), w_d.data_ptr(), gl_d.data_ptr(), sa_d.data_ptr(), sb_d.data_ptr(),
                        act_d.data_ptr(), dep_d.data_ptr(),
                        gate_up.data_ptr(), y_q.data_ptr(), y_s.data_ptr(), y_org.data_ptr(), ready.data_ptr(),
                    ),
                    args_bytes=gmm_args, tile_id=lane, tile_count=lanes, deps=(lane,), role_delays=delays,
                ))
                tid += 1
            for cg in range(lanes):
                tasks.append(TaskSpec(
                    task_id=tid, op_name="mix_probe", core_group=cg % 28, role="mix",
                    ios_ptrs=(pre_in.data_ptr(), eye.data_ptr(), post_out.data_ptr()),
                    args_bytes=b"", tile_id=cg, tile_count=lanes, deps=(lanes + cg,), role_delays=delays,
                ))
                tid += 1

            sched = build_static_schedule(
                tasks, ops, num_core_groups=28, launch_mode="mix",
                completion_mode="per_role", slot_stride=16, device=device, include_debug=True,
            )
            validate_static_schedule_invariants(sched, tasks, ops)
            for gen, act_cnt in enumerate((0, 1, 4, 16, 32, 0, 2, 0), start=1):
                counts = [0] * E if act_cnt == 0 else ([1 if i < min(act_cnt * 2, 16) else 0 for i in range(act_cnt)] + [0] * (E - act_cnt))
                # Keep row sums within capacity 16
                if act_cnt > 0:
                    counts = ([1] * min(act_cnt, 16)) + [0] * (E - min(act_cnt, 16))
                act_ids = [i for i, c in enumerate(counts) if c > 0]
                if act_cnt > len(act_ids):
                    act_ids = list(range(act_cnt))
                gl_cpu = torch.tensor(counts, dtype=torch.int64).cumsum(0)
                act_cpu = torch.full((E + 1,), -1, dtype=torch.int32)
                act_cpu[0] = len(act_ids)
                if act_ids:
                    act_cpu[1:len(act_ids) + 1] = torch.tensor(act_ids, dtype=torch.int32)
                gl_d.copy_(gl_cpu.to(device))
                act_d.copy_(act_cpu.to(device))
                y_org.zero_()
                post_out.zero_()

                compiled.launch(sched, expected_gen=gen)
                torch.npu.synchronize()
                if isa_audit is None and compiled.npubin_path:
                    isa_audit = _audit_npubin_disasm(compiled.npubin_path, "gmm_w4a8_swiglu")

                torch.testing.assert_close(post_out.cpu(), torch.full_like(post_out.cpu(), 3.0), atol=0, rtol=0)
                n_written = int(gl_cpu[-1].item()) if len(act_ids) > 0 else 0
                if n_written > 0:
                    ref_gu = torch.zeros((n_written, N), dtype=torch.float32)
                    for g in act_ids:
                        s0 = int(gl_cpu[g - 1].item()) if g else 0
                        s1 = int(gl_cpu[g].item())
                        if s1 > s0:
                            ref_gu[s0:s1] = x_deq_cpu[s0:s1] @ w_deq_cpu[g].t()
                    ref_gu_bf = ref_gu.to(torch.bfloat16)
                    torch.testing.assert_close(gate_up[:n_written].cpu(), ref_gu_bf, atol=1 / 32, rtol=1 / 32)
                    gu_f = gate_up[:n_written].cpu().float()
                    act_part, up_part = gu_f[:, :N // 2], gu_f[:, N // 2:]
                    ref_org = (act_part / (1.0 + torch.exp(-act_part)) * up_part).to(torch.bfloat16)
                    torch.testing.assert_close(y_org[:n_written].cpu(), ref_org, atol=1 / 32, rtol=1 / 32)
                rounds_tested += 1

    print(f"[PASS] grouped_matmul_w4a8_swiglu MIX event lifecycle ({rounds_tested} rounds across active=0..32 & skewed delays)", flush=True)
    return {"rounds_tested": rounds_tested, "isa_audit": isa_audit}


def test_kv_quant_sparse_flash_attention_event_lifecycle(device_id: int) -> dict:
    """Exercise dtile_ascendc_kv_quant_sparse_flash_attention flag #15 across prefill/decode & skewed delays."""
    device = torch.device(f"npu:{device_id}")
    hw = HardwareProfile.pinned("950")
    B, CAP, SP, BS = 1, 128, 128, 128
    QD, LAT, ROPE, H = 576, 512, 64, 128

    results = {}
    with tempfile.TemporaryDirectory(prefix="mix_evt_qsfa_") as tmp:
        fn_mix = _compile_ta(_ta_mix_probe, "mix", "mix_probe_qsfa", Path(tmp), _ARCH)
        fn_aiv = _compile_ta(_ta_aiv_copy_scale, "aiv", "aiv_copy_qsfa", Path(tmp), _ARCH)
        ops = [
            OpSpec(op_id=0, name="mix_probe", core_mode="mix", device_fn=fn_mix),
            OpSpec(op_id=1, name="qsfa", core_mode="mix", ascendc_symbol="dtile_ascendc_kv_quant_sparse_flash_attention"),
            OpSpec(op_id=2, name="aiv_copy", core_mode="aiv", device_fn=fn_aiv),
        ]
        compiled = compile_decentralized_kernel(
            ops, launch_mode="mix", slot_stride=16, use_dcci=True,
            enable_instrumentation=True,
        )

        isa_audit = None
        for seq_q_len in (8, 1):
            torch.manual_seed(17 + seq_q_len)
            q = ((torch.randint(0, 17, (B, seq_q_len, H, QD), device=device) - 8) * 0.03125).to(torch.bfloat16)
            latent = torch.where(
                torch.randint(0, 2, (B, CAP, LAT), device=device) == 0,
                torch.tensor(0x38, dtype=torch.uint8, device=device),
                torch.tensor(0xB8, dtype=torch.uint8, device=device),
            )
            rope = ((torch.randint(0, 17, (B, CAP, ROPE), device=device) - 8) * 0.015625).to(torch.bfloat16)
            scales = torch.full((B, CAP, 4), 0.03125, dtype=torch.float32, device=device)
            rec = torch.cat([
                latent,
                rope.view(torch.uint8).view(B, CAP, ROPE * 2),
                scales.view(torch.uint8).view(B, CAP, 16),
            ], dim=-1)
            key = rec.view(1, CAP, 1, 656).view(torch.float8_e4m3fn).contiguous()
            block_table = torch.zeros((B, 1), dtype=torch.int32, device=device)
            seq_q = torch.tensor([seq_q_len], dtype=torch.int32, device=device)
            seq_k = torch.tensor([CAP], dtype=torch.int32, device=device)
            sparse = torch.arange(SP, device=device).view(1, 1, SP).expand(B, seq_q_len, SP)
            sparse_indices = sparse.to(torch.int32).view(B, seq_q_len, 1, SP).contiguous()
            out = torch.empty((B, seq_q_len, H, LAT), dtype=torch.bfloat16, device=device)
            ws = torch.empty((1,), dtype=torch.uint8, device=device)

            probe_b = ModelBuilder(memory_policy="external", hardware=hw)
            probe_b.make_ascendc_kv_quant_sparse_flash_attention(
                q, key, key, sparse_indices, block_table, seq_q, seq_k, out, ws,
                layout_query="BSND", layout_kv="PA_BSND",
                scale_value=1.0 / math.sqrt(QD), sparse_mode=3,
                query_dtype=2, key_dtype=3, output_dtype=2,
                is_ascend_950=1, attention_mode=2, key_quant_mode=2,
                value_quant_mode=2, quant_scale_repo_mode=1, tile_size=128,
                rope_head_dim=ROPE, sparse_block_size=1,
            )
            qsfa_args = probe_b._tiling[0].packed_args
            qsfa_tilecnt = int(probe_b._tiling[0].tilecnt)
            assert qsfa_tilecnt >= 1
            probe_b.finalize()

            lat_f = rec[..., :LAT].view(torch.float8_e4m3fn).float()
            k_lat = (lat_f * scales.repeat_interleave(128, dim=-1)).to(torch.bfloat16).float()
            k_rope = rope.float()
            qf = q.float()
            scores = (
                torch.einsum("bqhd,btd->bqht", qf[..., :LAT], k_lat)
                + torch.einsum("bqhd,btd->bqht", qf[..., LAT:], k_rope)
            ) * (1.0 / math.sqrt(QD))
            probs = torch.softmax(scores, dim=-1).to(torch.bfloat16).float()
            ref_out = torch.einsum("bqht,btd->bqhd", probs, k_lat).to(torch.bfloat16).cpu()

            eye = torch.eye(32, dtype=torch.float16, device=device).unsqueeze(0).expand(qsfa_tilecnt, -1, -1).contiguous()
            pre_in = torch.ones((qsfa_tilecnt, 32, 32), dtype=torch.float16, device=device)
            pre_out = torch.empty((qsfa_tilecnt, 32, 32), dtype=torch.float32, device=device)
            aiv_copied = torch.empty((H, LAT), dtype=torch.bfloat16, device=device)

            delay_profiles = [(0, 0, 0), (5000, 0, 0), (0, 5000, 0), (0, 0, 5000)]
            total_rounds = 0
            for delays in delay_profiles:
                tasks = []
                tid = 0
                for t in range(qsfa_tilecnt):
                    tasks.append(TaskSpec(
                        task_id=tid, op_name="mix_probe", core_group=t % 28, role="mix",
                        ios_ptrs=(pre_in.data_ptr(), eye.data_ptr(), pre_out.data_ptr()),
                        args_bytes=b"", tile_id=t, tile_count=qsfa_tilecnt, deps=(), role_delays=delays,
                    ))
                    tid += 1
                qsfa_tids = []
                for t in range(qsfa_tilecnt):
                    tasks.append(TaskSpec(
                        task_id=tid, op_name="qsfa", core_group=t % 28, role="mix",
                        ios_ptrs=(
                            q.data_ptr(), key.data_ptr(), key.data_ptr(), sparse_indices.data_ptr(),
                            block_table.data_ptr(), seq_q.data_ptr(), seq_k.data_ptr(),
                            out.data_ptr(), ws.data_ptr(),
                        ),
                        args_bytes=qsfa_args, tile_id=t, tile_count=qsfa_tilecnt, deps=(t,), role_delays=delays,
                    ))
                    qsfa_tids.append(tid)
                    tid += 1
                tasks.append(TaskSpec(
                    task_id=tid, op_name="aiv_copy", core_group=0, role="aiv0",
                    ios_ptrs=(out.data_ptr(), aiv_copied.data_ptr()),
                    args_bytes=b"", tile_id=0, tile_count=1, deps=tuple(qsfa_tids),
                ))

                sched = build_static_schedule(
                    tasks, ops, num_core_groups=28, launch_mode="mix",
                    completion_mode="per_role", slot_stride=16, device=device, include_debug=True,
                )
                validate_static_schedule_invariants(sched, tasks, ops)
                for gen in range(1, 5):
                    out.zero_()
                    aiv_copied.zero_()
                    compiled.launch(sched, expected_gen=gen)
                    torch.npu.synchronize()
                    if isa_audit is None and compiled.npubin_path:
                        isa_audit = _audit_npubin_disasm(compiled.npubin_path, "qsfa")
                    got = out.cpu().float()
                    want = ref_out.float()
                    assert torch.isfinite(got).all()
                    bad = (got - want).abs() > (1e-2 + 2e-2 * want.abs())
                    assert bad.float().mean().item() <= 0.01, f"QSFA seq_q={seq_q_len} mismatch too high"
                    torch.testing.assert_close(aiv_copied[0, :128].cpu(), out.cpu().view(-1, LAT)[0, :128], atol=0, rtol=0)
                    total_rounds += 1
            results[f"seq_q_{seq_q_len}"] = {"rounds": total_rounds, "tilecnt": qsfa_tilecnt}
        results["isa_audit"] = isa_audit
    print(f"[PASS] kv_quant_sparse_flash_attention MIX event lifecycle: {results}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    ensure_mega_backend_registered()
    gmm_res = test_grouped_matmul_w4a8_swiglu_empty_and_skewed_events(args.device)
    qsfa_res = test_kv_quant_sparse_flash_attention_event_lifecycle(args.device)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "mix_provider_event_lifecycle_results.json").write_text(
        json.dumps({"grouped_matmul_w4a8_swiglu": gmm_res, "kv_quant_sparse_flash_attention": qsfa_res}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
