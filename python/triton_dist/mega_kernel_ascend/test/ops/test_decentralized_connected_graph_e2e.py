# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""End-to-end connected-graph verification without AICPU + interleaved warm A/B vs AICPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import torch
import torch_npu  # noqa: F401
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.kernels.elementwise import add_compute
from triton_dist.mega_kernel_ascend.kernels.matmul_f32_bf16 import matmul_f32_bf16_compute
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


ARTIFACT_DIR = Path(
    os.environ.get("DECENTRALIZED_ARTIFACT_DIR")
    or (Path(tempfile.gettempdir()) / "triton_dist_decentralized_artifacts")
)
_AICPU_FORBIDDEN_SYMBOLS = ("testFunc", "query_ts_condition", "set_cond", "mkQueryBuildInfo")


@triton.jit
def _ta_add(ios, args, tileid, tilecnt):
    add_compute(ios, args, tileid, tilecnt, BLOCK_M=32, BLOCK_N=256)


def _matmul_rope_ref(x: torch.Tensor, w: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    bs, h = x.shape[0], w.shape[0]
    qc, qn = w.shape[1], w.shape[2]
    qr = sin.shape[1]
    seg = x.view(bs, h, qc + qr)
    ref = torch.empty((bs, h, qn + qr), dtype=torch.float32, device=x.device)
    x_qc = seg[:, :, :qc].to(torch.bfloat16).float()
    ref[:, :, :qn] = torch.einsum("mhk,hkn->mhn", x_qc, w.float())
    half = qr // 2
    x_qr = seg[:, :, qc:].to(torch.bfloat16).float()
    even, odd = x_qr[:, :, 0::2], x_qr[:, :, 1::2]
    rope = torch.empty((bs, h, qr), dtype=torch.float32, device=x.device)
    rope[:, :, 0::2] = even * cos[:, :half].float().unsqueeze(1) - odd * sin[:, :half].float().unsqueeze(1)
    rope[:, :, 1::2] = odd * cos[:, half:].float().unsqueeze(1) + even * sin[:, half:].float().unsqueeze(1)
    ref[:, :, qn:] = rope
    return ref.to(torch.bfloat16)


def _compile_ta_fn(
    fn,
    *,
    core: str,
    npu_target: GPUTarget,
    tmpdir: Path,
    symbol: str,
    num_stages: int = 1,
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
            "disable_auto_inject_block_sync": True,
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
    problem = TilingProblem(
        op_type=spec_key.split(".")[0],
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
    assert found is not None, "llvm-objdump is required"
    return Path(found)


def _make_core_graph_buffers(device: torch.device, seed: int = 2026) -> dict:
    """Create identical 4-stage [add -> matmul_f32_bf16 -> matmul_rope -> add] buffers."""
    rows, width = 32, 512
    heads, qc, qn, qr = 4, 64, 128, 64
    g = torch.Generator().manual_seed(seed)

    def rand_bf16(shape):
        return ((torch.randint(-4, 5, shape, generator=g).float()) / 16.0).bfloat16()

    x_pos = rand_bf16((rows, width)).to(device)
    x_neg = (-x_pos.float()).bfloat16().contiguous()
    y_pos = rand_bf16((rows, width)).to(device)
    y_neg = (-y_pos.float()).bfloat16().contiguous()
    w_nk = rand_bf16((width, width)).to(device)  # [N, K] for matmul.f32_bf16.kn
    hw = rand_bf16((heads, qc, qn)).to(device)
    sin = rand_bf16((rows, qr)).to(device)
    cos = rand_bf16((rows, qr)).to(device)
    residual = rand_bf16((rows, heads, qn + qr)).to(device)

    x_cur = x_pos.clone()
    y_cur = y_pos.clone()
    added = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    projected = torch.empty((rows, width), dtype=torch.float32, device=device)
    rope_ws = torch.empty((rows, heads * qc), dtype=torch.bfloat16, device=device)
    mixed = torch.empty((rows, heads, qn + qr), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(mixed)

    return {
        "rows": rows,
        "width": width,
        "heads": heads,
        "qc": qc,
        "qn": qn,
        "qr": qr,
        "x_pos": x_pos,
        "x_neg": x_neg,
        "y_pos": y_pos,
        "y_neg": y_neg,
        "x": x_cur,
        "y": y_cur,
        "w_nk": w_nk,
        "hw": hw,
        "sin": sin,
        "cos": cos,
        "residual": residual,
        "added": added,
        "projected": projected,
        "rope_ws": rope_ws,
        "mixed": mixed,
        "out": out,
    }


def _compute_core_references(bufs: dict) -> dict[str, torch.Tensor]:
    x_cpu = bufs["x"].cpu()
    y_cpu = bufs["y"].cpu()
    added_ref = x_cpu + y_cpu
    projected_ref = added_ref.float() @ bufs["w_nk"].cpu().float().T
    mixed_ref = _matmul_rope_ref(projected_ref, bufs["hw"].cpu(), bufs["sin"].cpu(), bufs["cos"].cpu())
    out_ref = mixed_ref + bufs["residual"].cpu()
    return {
        "added": added_ref,
        "projected": projected_ref,
        "mixed": mixed_ref,
        "out": out_ref,
    }


def _build_decentralized_4stage_tasks(bufs: dict) -> tuple[list[TaskSpec], list[int]]:
    """Build the shared 4-stage connected graph task list and return (tasks, stage1_tids)."""
    rows, heads, qn, qr = bufs["rows"], bufs["heads"], bufs["qn"], bufs["qr"]
    mixed_flat = bufs["mixed"].view(rows * heads, qn + qr)
    res_flat = bufs["residual"].view(rows * heads, qn + qr)
    out_flat = bufs["out"].view(rows * heads, qn + qr)

    r_add0 = _resolve_op("add.rows", [bufs["x"], bufs["y"]], [bufs["added"]], {"tile_geometry": {"TILE_ROWS": 16}})
    r_mm = _resolve_op(
        "matmul.f32_bf16.kn", [bufs["added"], bufs["w_nk"]], [bufs["projected"]],
        {"tile_geometry": {"TILE_M": 64, "TILE_N": 128}},
    )
    r_rope = _resolve_op(
        "matmul_rope.token_heads",
        [bufs["projected"], bufs["hw"], bufs["sin"], bufs["cos"], bufs["rope_ws"]],
        [bufs["mixed"]],
        {"tile_geometry": {"TILE_M": 16, "TILE_HEADS": 2}},
    )
    r_add3 = _resolve_op("add.rows", [mixed_flat, res_flat], [out_flat], {"tile_geometry": {"TILE_ROWS": 16}})

    tasks: list[TaskSpec] = []
    tid = 0

    # Stage 0: Pure AIV add across aiv0 & aiv1 on cg=0
    s0_tids = []
    for t in range(r_add0.tilecnt):
        role = "aiv0" if t % 2 == 0 else "aiv1"
        tasks.append(
            TaskSpec(
                tid, "ta_add", 0, role,
                (bufs["x"].data_ptr(), bufs["y"].data_ptr(), bufs["added"].data_ptr()),
                r_add0.packed_args, tile_id=t, tile_count=r_add0.tilecnt,
            )
        )
        s0_tids.append(tid)
        tid += 1

    # Stage 1: Pure AIC matmul_f32_bf16 distributed across cg=0..3
    s1_tids = []
    for t in range(r_mm.tilecnt):
        tasks.append(
            TaskSpec(
                tid, "ta_matmul_f32_bf16", t % 4, "aic",
                (bufs["added"].data_ptr(), bufs["w_nk"].data_ptr(), bufs["projected"].data_ptr()),
                r_mm.packed_args, tile_id=t, tile_count=r_mm.tilecnt, deps=tuple(s0_tids),
            )
        )
        s1_tids.append(tid)
        tid += 1

    # Stage 2: MIX TA matmul_rope distributed across cg=0..3
    s2_tids = []
    for t in range(r_rope.tilecnt):
        tasks.append(
            TaskSpec(
                tid, "ta_matmul_rope", t % 4, "mix",
                (
                    bufs["projected"].data_ptr(), bufs["hw"].data_ptr(),
                    bufs["sin"].data_ptr(), bufs["cos"].data_ptr(),
                    bufs["rope_ws"].data_ptr(), bufs["mixed"].data_ptr(),
                ),
                r_rope.packed_args, tile_id=t, tile_count=r_rope.tilecnt, deps=tuple(s1_tids),
            )
        )
        s2_tids.append(tid)
        tid += 1

    # Stage 3: Pure AIV residual add distributed across cg=4..7 alternating aiv0/aiv1
    for t in range(r_add3.tilecnt):
        cg = 4 + (t // 2)
        role = "aiv0" if t % 2 == 0 else "aiv1"
        tasks.append(
            TaskSpec(
                tid, "ta_add", cg, role,
                (mixed_flat.data_ptr(), res_flat.data_ptr(), out_flat.data_ptr()),
                r_add3.packed_args, tile_id=t, tile_count=r_add3.tilecnt, deps=tuple(s2_tids),
            )
        )
        tid += 1

    return tasks, s1_tids


def _dump_ir_and_elf(compiled, out_dir: Path) -> dict:
    assert compiled.npubin_path is not None and Path(compiled.npubin_path).exists()
    npubin = Path(compiled.npubin_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    readelf_txt = subprocess.check_output(["readelf", "-sW", str(npubin)], text=True)
    for sym in _AICPU_FORBIDDEN_SYMBOLS:
        assert sym not in readelf_txt, f"Unexpected AICPU symbol {sym} in {npubin}"

    objdump = _resolve_llvm_objdump()
    disasm_txt = subprocess.check_output([str(objdump), "-d", str(npubin)], text=True)
    for sym in _AICPU_FORBIDDEN_SYMBOLS:
        assert sym not in disasm_txt, f"Unexpected AICPU symbol {sym} in disassembly"

    ttir_path = npubin.with_suffix(".ttir")
    ttadapter_path = npubin.with_suffix(".ttadapter")
    if not ttadapter_path.exists():
        ttadapter_path = npubin.with_suffix(".bcmlir")

    (out_dir / "connected_graph_readelf.txt").write_text(readelf_txt, encoding="utf-8")
    (out_dir / "connected_graph_disasm.txt").write_text(disasm_txt, encoding="utf-8")
    if ttir_path.exists():
        (out_dir / "connected_graph_ttir.mlir").write_text(ttir_path.read_text(encoding="utf-8"), encoding="utf-8")
    if ttadapter_path.exists():
        (out_dir / "connected_graph_ttadapter.mlir").write_text(ttadapter_path.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "npubin_path": str(npubin),
        "readelf_path": str(out_dir / "connected_graph_readelf.txt"),
        "disasm_path": str(out_dir / "connected_graph_disasm.txt"),
        "ttir_copied": ttir_path.exists(),
        "ttadapter_copied": ttadapter_path.exists(),
        "forbidden_aicpu_symbols_absent": True,
    }


def _check_no_aicpu_maps() -> dict:
    maps_lines = Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
    hits = [
        line for line in maps_lines
        if ("libaicpu_manager" in line or "libmega_kernel" in line)
    ]
    assert not hits, f"Clean decentralized worker unexpectedly loaded AICPU runtime libs: {hits}"
    return {
        "mega_kernel_home_env": os.environ.get("MEGA_KERNEL_HOME"),
        "triton_megakernel_env": os.environ.get("TRITON_MEGAKERNEL"),
        "aicpu_runtime_maps_hits": len(hits),
        "status": "PASS",
    }


def run_zero_aicpu_worker(device_id: int) -> None:
    """Execute 5-stage connected graph x32 replays in a clean process without AICPU runtime."""
    torch.npu.set_device(device_id)
    device = torch.device(f"npu:{device_id}")
    torch.manual_seed(2026)

    ensure_mega_backend_registered()
    npu_target = GPUTarget("npu", "Ascend950PR_9579", 0)
    mega_target_obj = GPUTarget(MEGA_BACKEND, "Ascend950PR_9579", 0)

    with tempfile.TemporaryDirectory(prefix="connected_e2e_worker_") as td:
        tmpdir = Path(td)
        ta_add = _compile_ta_fn(_ta_add, core="aiv", npu_target=npu_target, tmpdir=tmpdir, symbol="e2e_ta_add", num_stages=2)
        ta_mm = _compile_ta_fn(
            matmul_f32_bf16_compute,
            core="aic",
            npu_target=npu_target,
            tmpdir=tmpdir,
            symbol="e2e_ta_matmul_f32_bf16",
            num_stages=1,
            constants={"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "K": 512},
        )
        ta_rope = _compile_ta_fn(
            matmul_rope_compute,
            core="mix",
            npu_target=npu_target,
            tmpdir=tmpdir,
            symbol="e2e_ta_matmul_rope",
            num_stages=1,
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

        ops = [
            OpSpec(op_id=0, name="ta_add", core_mode="aiv", device_fn=ta_add),
            OpSpec(op_id=1, name="ta_matmul_f32_bf16", core_mode="aic", device_fn=ta_mm),
            OpSpec(op_id=2, name="ta_matmul_rope", core_mode="mix", device_fn=ta_rope),
            OpSpec(op_id=3, name="ascendc_matmul_rope", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
        ]
        compiled_prod = compile_decentralized_kernel(
            ops,
            launch_mode="mix",
            slot_stride=16,
            use_dcci=True,
            emit_mix_sync=True,
            enable_instrumentation=False,
            target=mega_target_obj,
        )
        elf_audit = _dump_ir_and_elf(compiled_prod, ARTIFACT_DIR)

        bufs = _make_graph_tensors_and_stage4(device)
        tasks, s1_tids = _build_decentralized_4stage_tasks(bufs)

        # Append Stage 4: AscendC MIX matmul_rope depending on Stage 1
        ac_r = _resolve_op("ascendc_matmul_rope.rows", [bufs["ac_x"], bufs["ac_w"], bufs["ac_sin"], bufs["ac_cos"]], [bufs["ac_out"], bufs["ac_ws"]])
        tid = len(tasks)
        for t in range(ac_r.tilecnt):
            tasks.append(
                TaskSpec(
                    tid, "ascendc_matmul_rope", 8 + t, "mix",
                    (
                        bufs["ac_x"].data_ptr(), bufs["ac_w"].data_ptr(),
                        bufs["ac_sin"].data_ptr(), bufs["ac_cos"].data_ptr(),
                        bufs["ac_out"].data_ptr(), bufs["ac_ws"].data_ptr(),
                    ),
                    ac_r.packed_args, tile_id=t, tile_count=ac_r.tilecnt, deps=tuple(s1_tids),
                )
            )
            tid += 1

        sched = build_static_schedule(
            tasks, ops, num_core_groups=28, launch_mode="mix",
            completion_mode="per_role", slot_stride=16, device=device, include_debug=False,
        )

        rounds = 32
        for r in range(1, rounds + 1):
            use_pos = (r % 2 == 1)
            bufs["x"].copy_(bufs["x_pos"] if use_pos else bufs["x_neg"])
            bufs["y"].copy_(bufs["y_pos"] if use_pos else bufs["y_neg"])
            bufs["ac_x"].copy_(bufs["ac_x_pos"] if use_pos else bufs["ac_x_neg"])
            compiled_prod.launch(sched, expected_gen=r)  # No zeroing of completion_buf across generations!
            torch.npu.synchronize()

            refs = _compute_core_references(bufs)
            torch.testing.assert_close(bufs["added"].cpu(), refs["added"], rtol=0, atol=0)
            torch.testing.assert_close(bufs["projected"].cpu(), refs["projected"], rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(bufs["mixed"].cpu(), refs["mixed"], rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(bufs["out"].cpu(), refs["out"], rtol=2e-2, atol=2e-2)
            ac_ref = _matmul_rope_ref(bufs["ac_x"].cpu(), bufs["ac_w"].cpu(), bufs["ac_sin"].cpu(), bufs["ac_cos"].cpu())
            torch.testing.assert_close(bufs["ac_out"].cpu(), ac_ref, rtol=2e-2, atol=2e-2)

    maps_audit = _check_no_aicpu_maps()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    worker_report = {
        "stages": [
            "stage0_ta_add_aiv",
            "stage1_ta_matmul_f32_bf16_aic",
            "stage2_ta_matmul_rope_mix",
            "stage3_ta_add_aiv",
            "stage4_ascendc_matmul_rope_mix",
        ],
        "num_core_groups": 28,
        "completion_mode": "per_role",
        "slot_stride": 16,
        "rounds": rounds,
        "completion_buf_zeroed_between_rounds": False,
        "maps_audit": maps_audit,
        "elf_ir_audit": elf_audit,
        "status": "PASS",
    }
    (ARTIFACT_DIR / "connected_graph_zero_aicpu.json").write_text(
        json.dumps(worker_report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[PASS] Zero-AICPU clean worker 5-stage connected graph ({rounds} rounds)", flush=True)


def _make_graph_tensors_and_stage4(device: torch.device) -> dict:
    bufs = _make_core_graph_buffers(device, seed=2026)
    g = torch.Generator().manual_seed(4096)
    bs, h, qc, qn, qr = 1, 2, 192, 512, 64
    ac_x_pos = (torch.rand((bs, h * (qc + qr)), generator=g).float() * 2 - 1).to(device)
    ac_x_neg = -ac_x_pos
    ac_w = (torch.rand((h, qc, qn), generator=g).float() * 2 - 1).bfloat16().to(device)
    ac_sin = (torch.rand((bs, qr), generator=g).float() * 2 - 1).bfloat16().to(device)
    ac_cos = (torch.rand((bs, qr), generator=g).float() * 2 - 1).bfloat16().to(device)
    ac_ws = torch.empty((bs, h * qc), dtype=torch.bfloat16, device=device)
    ac_out = torch.empty((bs, h, qn + qr), dtype=torch.bfloat16, device=device)
    bufs.update({
        "ac_x_pos": ac_x_pos,
        "ac_x_neg": ac_x_neg,
        "ac_x": ac_x_pos.clone(),
        "ac_w": ac_w,
        "ac_sin": ac_sin,
        "ac_cos": ac_cos,
        "ac_ws": ac_ws,
        "ac_out": ac_out,
    })
    return bufs


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _elf_build_id(path: Path) -> str | None:
    if not path.is_file():
        return None
    res = subprocess.run(["readelf", "-n", str(path)], capture_output=True, text=True, check=False)
    m = re.search(r"Build ID:\s*([0-9a-fA-F]+)", res.stdout)
    return m.group(1).lower() if m else None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(pct * (len(sorted_vals) - 1) + 0.5)))
    return sorted_vals[idx]


def _stats(values: list[float]) -> dict:
    s = sorted(values)
    q75 = _percentile(s, 0.75)
    q25 = _percentile(s, 0.25)
    return {
        "n": len(s),
        "median": round(statistics.median(s), 3),
        "p90": round(_percentile(s, 0.90), 3),
        "p95": round(_percentile(s, 0.95), 3),
        "p99": round(_percentile(s, 0.99), 3),
        "iqr": round(q75 - q25, 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
    }


def _time_single_run(fn) -> tuple[float, float, float]:
    ev_s = torch.npu.Event(enable_timing=True)
    ev_e = torch.npu.Event(enable_timing=True)
    t0 = time.perf_counter_ns()
    ev_s.record()
    fn()
    t_sub = time.perf_counter_ns()
    ev_e.record()
    torch.npu.synchronize()
    t1 = time.perf_counter_ns()
    return (
        round((t_sub - t0) / 1e3, 3),
        round(float(ev_s.elapsed_time(ev_e)) * 1000.0, 3),
        round((t1 - t0) / 1e3, 3),
    )


def run_warm_ab_benchmark(device_id: int, *, warmup: int = 10, repeats: int = 50) -> dict:
    """Measure interleaved warm replay latency: decentralized per_role vs AICPU run_prepared()."""
    from triton_dist.mega_kernel_ascend.models_blade.driver import MegaKernelDriver
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

    os.environ["TRITON_MEGAKERNEL"] = "1"
    os.environ["ENABLE_PROFILE_AICORE"] = "0"
    torch.npu.set_device(device_id)
    device = torch.device(f"npu:{device_id}")
    torch.manual_seed(2026)

    runtime_home = Path(os.environ.get("MEGA_KERNEL_HOME", ""))
    aicpu_so = runtime_home / "libaicpu_manager.so"
    aicpu_probe_info = None
    aicpu_probe_error = None
    try:
        aicpu_probe_info = MegaKernelDriver().utils.module.query_aicpu_build_info(device_id)
    except Exception as exc:  # noqa: BLE001
        aicpu_probe_error = f"{type(exc).__name__}: {exc}"

    ensure_mega_backend_registered()
    npu_target = GPUTarget("npu", "Ascend950PR_9579", 0)
    mega_target_obj = GPUTarget(MEGA_BACKEND, "Ascend950PR_9579", 0)

    dec_bufs = _make_core_graph_buffers(device, seed=2026)
    aicpu_bufs = _make_core_graph_buffers(device, seed=2026)
    refs = _compute_core_references(dec_bufs)

    def reset_bufs(bufs: dict) -> None:
        for k in ("added", "projected", "mixed", "out"):
            bufs[k].fill_(float("nan"))

    def verify_bufs(bufs: dict) -> None:
        torch.testing.assert_close(bufs["added"].cpu(), refs["added"], rtol=0, atol=0)
        torch.testing.assert_close(bufs["projected"].cpu(), refs["projected"], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(bufs["mixed"].cpu(), refs["mixed"], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(bufs["out"].cpu(), refs["out"], rtol=2e-2, atol=2e-2)

    builder = ModelBuilder()
    with tempfile.TemporaryDirectory(prefix="connected_ab_") as td:
        tmpdir = Path(td)
        try:
            # 1. Build Decentralized 4-stage caller
            ta_add = _compile_ta_fn(_ta_add, core="aiv", npu_target=npu_target, tmpdir=tmpdir, symbol="ab_ta_add", num_stages=2)
            ta_mm = _compile_ta_fn(
                matmul_f32_bf16_compute,
                core="aic",
                npu_target=npu_target,
                tmpdir=tmpdir,
                symbol="ab_ta_matmul",
                num_stages=1,
                constants={"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "K": 512},
            )
            ta_rope = _compile_ta_fn(
                matmul_rope_compute,
                core="mix",
                npu_target=npu_target,
                tmpdir=tmpdir,
                symbol="ab_ta_rope",
                num_stages=1,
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
            dec_ops = [
                OpSpec(op_id=0, name="ta_add", core_mode="aiv", device_fn=ta_add),
                OpSpec(op_id=1, name="ta_matmul_f32_bf16", core_mode="aic", device_fn=ta_mm),
                OpSpec(op_id=2, name="ta_matmul_rope", core_mode="mix", device_fn=ta_rope),
            ]
            compiled_dec = compile_decentralized_kernel(
                dec_ops, launch_mode="mix", slot_stride=16, use_dcci=True,
                emit_mix_sync=True, enable_instrumentation=False, target=mega_target_obj,
            )
            tasks, _ = _build_decentralized_4stage_tasks(dec_bufs)
            sched = build_static_schedule(
                tasks, dec_ops, num_core_groups=28, launch_mode="mix",
                completion_mode="per_role", slot_stride=16, device=device,
            )

            # 2. Build identical 4-stage graph via AICPU ModelBuilder
            rows, heads, qn, qr = aicpu_bufs["rows"], aicpu_bufs["heads"], aicpu_bufs["qn"], aicpu_bufs["qr"]
            aicpu_mixed_flat = aicpu_bufs["mixed"].view(rows * heads, qn + qr)
            aicpu_res_flat = aicpu_bufs["residual"].view(rows * heads, qn + qr)
            aicpu_out_flat = aicpu_bufs["out"].view(rows * heads, qn + qr)

            builder.make_add(aicpu_bufs["x"], aicpu_bufs["y"], aicpu_bufs["added"], TILE_ROWS=16)
            builder.make_matmul_f32_bf16(
                aicpu_bufs["added"], aicpu_bufs["w_nk"], aicpu_bufs["projected"],
                BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, TILE_M=64, TILE_N=128,
            )
            builder.make_matmul_rope(
                aicpu_bufs["projected"], aicpu_bufs["hw"], aicpu_bufs["sin"], aicpu_bufs["cos"],
                aicpu_bufs["mixed"], TILE_M=16, TILE_HEADS=2,
            )
            builder.make_add(aicpu_mixed_flat, aicpu_res_flat, aicpu_out_flat, TILE_ROWS=16)

            ops_dir = tmpdir / "aicpu_ops"
            ops_dir.mkdir(parents=True, exist_ok=True)
            builder.compile_ops(ops_dir, options={"*": {"num_stages": 1}, "add": {"num_stages": 2}})
            builder.compile()
            builder.run(device_id=device_id)
            torch.npu.synchronize()
            builder._freeze_runtime()

            # Pre-timing parity verification on BOTH backends & cross-backend parity
            gen_counter = 1
            reset_bufs(dec_bufs)
            reset_bufs(aicpu_bufs)
            compiled_dec.launch(sched, expected_gen=gen_counter)
            torch.npu.synchronize()
            builder.run_prepared(device_id=device_id)
            torch.npu.synchronize()
            verify_bufs(dec_bufs)
            verify_bufs(aicpu_bufs)
            torch.testing.assert_close(dec_bufs["out"].cpu(), aicpu_bufs["out"].cpu(), rtol=2e-2, atol=2e-2)
            gen_counter += 1

            # 10 warmup iterations on each backend
            for _ in range(warmup):
                compiled_dec.launch(sched, expected_gen=gen_counter)
                torch.npu.synchronize()
                gen_counter += 1
                builder.run_prepared(device_id=device_id)
                torch.npu.synchronize()

            # 50 interleaved timed iterations (DE / ED alternating order)
            rows_csv: list[dict] = []
            dec_metrics = {"host_submit_us": [], "device_event_us": [], "wall_sync_us": []}
            aicpu_metrics = {"host_submit_us": [], "device_event_us": [], "wall_sync_us": []}

            for i in range(repeats):
                if i % 2 == 0:
                    order = "dec_first"
                    g = gen_counter
                    gen_counter += 1
                    dh, dd, dw = _time_single_run(lambda g=g: compiled_dec.launch(sched, expected_gen=g))
                    bh, bd, bw = _time_single_run(lambda: builder.run_prepared(device_id=device_id))
                else:
                    order = "aicpu_first"
                    g = gen_counter
                    gen_counter += 1
                    bh, bd, bw = _time_single_run(lambda: builder.run_prepared(device_id=device_id))
                    dh, dd, dw = _time_single_run(lambda g=g: compiled_dec.launch(sched, expected_gen=g))

                rows_csv.append({"iter": i, "backend": "decentralized_per_role", "order": order, "host_submit_us": dh, "device_event_us": dd, "wall_sync_us": dw})
                rows_csv.append({"iter": i, "backend": "aicpu_prepared", "order": order, "host_submit_us": bh, "device_event_us": bd, "wall_sync_us": bw})
                dec_metrics["host_submit_us"].append(dh)
                dec_metrics["device_event_us"].append(dd)
                dec_metrics["wall_sync_us"].append(dw)
                aicpu_metrics["host_submit_us"].append(bh)
                aicpu_metrics["device_event_us"].append(bd)
                aicpu_metrics["wall_sync_us"].append(bw)

            # Post-timing parity check
            reset_bufs(dec_bufs)
            reset_bufs(aicpu_bufs)
            compiled_dec.launch(sched, expected_gen=gen_counter)
            torch.npu.synchronize()
            builder.run_prepared(device_id=device_id)
            torch.npu.synchronize()
            verify_bufs(dec_bufs)
            verify_bufs(aicpu_bufs)
        finally:
            builder.finalize()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = ARTIFACT_DIR / "connected_graph_warm_ab.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["iter", "backend", "order", "host_submit_us", "device_event_us", "wall_sync_us"],
        )
        writer.writeheader()
        writer.writerows(rows_csv)

    return {
        "graph": "add -> matmul_f32_bf16 -> matmul_rope -> add",
        "shapes": {"rows": 32, "width": 512, "heads": 4, "qc": 64, "qn": 128, "qr": 64},
        "warmup": warmup,
        "repeats": repeats,
        "interleaved": True,
        "aicpu_runtime": {
            "runtime_home": str(runtime_home),
            "aicpu_so_sha256": _sha256_file(aicpu_so) if aicpu_so.is_file() else None,
            "aicpu_so_build_id": _elf_build_id(aicpu_so),
            "mk_query_build_info": aicpu_probe_info,
            "mk_query_build_info_error": aicpu_probe_error,
        },
        "csv_path": str(csv_path),
        "decentralized_per_role": {k: _stats(v) for k, v in dec_metrics.items()},
        "aicpu_prepared": {k: _stats(v) for k, v in aicpu_metrics.items()},
        "status": "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    parser.add_argument("--zero-aicpu-worker", action="store_true")
    args = parser.parse_args()

    if args.zero_aicpu_worker:
        run_zero_aicpu_worker(args.device)
        return

    clean_env = os.environ.copy()
    clean_env.pop("MEGA_KERNEL_HOME", None)
    clean_env.pop("TRITON_MEGAKERNEL", None)
    subprocess.check_call(
        [sys.executable, str(Path(__file__).resolve()), "--zero-aicpu-worker", "--device", str(args.device)],
        env=clean_env,
    )
    zero_aicpu = json.loads((ARTIFACT_DIR / "connected_graph_zero_aicpu.json").read_text(encoding="utf-8"))
    warm_ab = run_warm_ab_benchmark(args.device, warmup=10, repeats=50)

    out_path = ARTIFACT_DIR / "decentralized_connected_graph_e2e_results.json"
    summary = {
        "zero_aicpu_connected_graph": zero_aicpu,
        "warm_ab_comparison": warm_ab,
        "status": "PASS",
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Decentralized connected-graph E2E & interleaved warm A/B -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
