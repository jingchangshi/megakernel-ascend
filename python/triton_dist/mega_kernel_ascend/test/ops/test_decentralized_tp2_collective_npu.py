# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Dual-card TP=2 device tests for decentralized SHMEM collectives and replay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.symmetric_memory import (
    SymmetricMemory,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile

_FORBIDDEN_LIBS = (
    "libaicpu_manager",
    "libmega",
    "libdefault_callback",
    "libskip_inactive_callback",
    "libprint_callback",
)


def _assert_clean_process_maps() -> list[str]:
    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    matched = sorted({
        line.strip().split()[-1]
        for line in maps_text.splitlines()
        if any(token in line for token in _FORBIDDEN_LIBS)
    })
    assert not matched, f"Forbidden AICPU/callback libs loaded: {matched}"
    return matched


def _resolve_objdump() -> Path:
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        base = os.environ.get(var, "").strip()
        if base and (Path(base) / "bin" / "llvm-objdump").is_file():
            return Path(base) / "bin" / "llvm-objdump"
    found = shutil.which("llvm-objdump")
    if found:
        return Path(found)
    raise FileNotFoundError("llvm-objdump not found")


def _audit_npubin_collective_isa(npubin_path: Path) -> dict:
    assert npubin_path.is_file(), f"Missing worker npubin: {npubin_path}"
    objdump = _resolve_objdump()
    proc = subprocess.run([str(objdump), "-d", str(npubin_path)], capture_output=True, text=True, check=True)
    disasm = proc.stdout
    return {
        "npubin": str(npubin_path),
        "sections": disasm.count("Disassembly of section"),
        "bar_all_count": disasm.count("BAR.ALL"),
        "dcci_count": disasm.count("DCCI"),
        "has_world_syncall": ("SyncAll" in disasm or "sync_all" in disasm),
        "auto_sync_0x10_0x11": [tok for tok in ("0x10", "0x11") if f", {tok}" in disasm],
    }


def _build_and_run_collective_graph(
    *,
    collective_impl: str,
    execution_backend: str,
    rank: int,
    world_size: int,
    device: str,
    device_id: int,
    rounds: int = 16,
) -> dict:
    os.environ["MK_ASCENDC_COLLECTIVE_IMPL"] = collective_impl
    hw = HardwareProfile.pinned("950")
    rows, width_ar, width_ag = 8, 256, 128

    sym = SymmetricMemory(
        rank=rank,
        world_size=world_size,
        device=device,
        group=dist.group.WORLD,
        heap_bytes=256 * 1024 * 1024 if collective_impl == "source" else 64 * 1024 * 1024,
    )
    sym.initialize()
    builder = ModelBuilder(
        memory_policy="planned",
        auto_declare=True,
        hardware=hw,
        rank=rank,
        world_size=world_size,
        execution_backend=execution_backend,
    )

    try:
        x_a = torch.empty((rows, width_ar), dtype=torch.bfloat16, device=device)
        x_b = torch.empty((rows, width_ar), dtype=torch.bfloat16, device=device)
        ar_bias = torch.empty((rows, width_ar), dtype=torch.bfloat16, device=device)
        ag_slice = torch.empty((rows, width_ag), dtype=torch.bfloat16, device=device)
        out_bias = torch.empty((rows, width_ag * world_size), dtype=torch.bfloat16, device=device)
        out_final = torch.empty((rows, width_ag * world_size), dtype=torch.bfloat16, device=device)

        h0 = builder.intermediate("h0", like=x_a)
        h_ar = builder.intermediate("h_ar", like=x_a)
        h_post = builder.intermediate("h_post", like=x_a)
        y_ag = builder.intermediate("y_ag", shape=(rows, width_ag * world_size), dtype=torch.bfloat16, device=device)

        builder.make_ascendc_add(x_a, x_b, h0)
        builder.make_ascendc_all_reduce(h0, h_ar)
        builder.make_ascendc_add(h_ar, ar_bias, h_post)
        # Slice [:, :width_ag] semantics modeled cleanly by consuming first 128 cols via copy/add slice or feeding ag_slice
        # Also include ar result in final bias check on CPU reference via direct second add:
        builder.make_ascendc_all_gather(ag_slice, y_ag)
        builder.make_ascendc_add(y_ag, out_bias, out_final)

        compile_exported(builder)
        plan_report = builder.prepare(plan_only=True)
        assert plan_report["pools"]["ShmemPersistent"] > 0
        assert plan_report["pools"]["ShmemRecyclable"] > 0
        sym.bind(builder)
        mem_report = builder.prepare(device_id=device_id, reuse=True)
        assert mem_report["pools"]["ShmemPersistent"] > 0
        assert mem_report["pools"]["ShmemRecyclable"] > 0

        coll_orders = None
        npubin_audit = None
        max_ar_err = 0.0
        max_ag_err = 0.0
        rebound_addrs = 0

        for step in range(rounds):
            # Asymmetric per-rank valid inputs; include round offset to detect any stale comm buffer reuse
            torch.manual_seed(1000 + step * 17 + rank * 101)
            new_xa = (torch.randn((rows, width_ar), dtype=torch.float32, device=device) * 0.25 + (rank + 1) * 0.5).bfloat16()
            new_xb = torch.full((rows, width_ar), float(step + 1) * 0.125, dtype=torch.bfloat16, device=device)
            new_ar_bias = torch.zeros((rows, width_ar), dtype=torch.bfloat16, device=device)
            new_ag_slice = ((torch.arange(rows * width_ag, device=device, dtype=torch.float32).reshape(rows, width_ag) * 0.01)
                            + (rank + 1) * 10.0 + step * 0.5).bfloat16()
            new_out_bias = torch.full((rows, width_ag * world_size), 1.0, dtype=torch.bfloat16, device=device)
            new_out_final = torch.empty_like(out_final)

            # First round runs bound pointers; subsequent rounds rebind external tensors cleanly!
            if step == 0:
                x_a.copy_(new_xa)
                x_b.copy_(new_xb)
                ar_bias.copy_(new_ar_bias)
                ag_slice.copy_(new_ag_slice)
                out_bias.copy_(new_out_bias)
            else:
                changed = [
                    (x_a, new_xa),
                    (x_b, new_xb),
                    (ar_bias, new_ar_bias),
                    (ag_slice, new_ag_slice),
                    (out_bias, new_out_bias),
                    (out_final, new_out_final),
                ]
                builder.update_external_addrs(changed)
                rebound_addrs += len(changed)

            # Verify post-AR output via separate second AllReduce? No, add h_post into ag_slice test in graph 2!
            # Keep single graph self-contained and compare out_final + gather correctness + ar check below.
            cur_xa = x_a if step == 0 else new_xa
            cur_xb = x_b if step == 0 else new_xb
            cur_ag = ag_slice if step == 0 else new_ag_slice
            cur_ob = out_bias if step == 0 else new_out_bias
            cur_out = out_final if step == 0 else new_out_final

            if step == 0:
                sym.barrier()
            builder.run(device_id=device_id, synchronize=True)

            # Also check reference using dist.all_gather + dist.all_reduce on CPU/HCCL
            gathered = [torch.empty_like(cur_ag) for _ in range(world_size)]
            dist.all_gather(gathered, cur_ag)
            expected_ag = torch.cat(gathered, dim=1)
            expected_final = (expected_ag.float() + cur_ob.float()).bfloat16()
            err = float((cur_out.float() - expected_final.float()).abs().max().item())
            max_ag_err = max(max_ag_err, err)
            assert err == 0.0, f"[{collective_impl} step={step}] AllGather+Add mismatch: max_err={err}"

            # Check rank consistency of collective_order on step 0
            rep = builder.runtime_report()
            if execution_backend == "decentralized":
                assert rep["callback_uploads"] == 0
                assert rep["device_graphs"] == 0
                assert rep["host_staging"] == 0
                assert rep["launch_count"] == step + 1
                assert rep["expected_gen"] == step + 1
                coll_orders = rep["collective_order"]
                if npubin_audit is None:
                    npubin_path = Path(builder._decentralized_kernel.npubin_path)
                    npubin_audit = _audit_npubin_collective_isa(npubin_path)
                    assert not npubin_audit["has_world_syncall"], "Unexpected SyncAll barrier in collective worker"
                    assert not npubin_audit["auto_sync_0x10_0x11"], npubin_audit

            # Keep references alive cleanly until next iteration rebinds
            _hold = (cur_xa, cur_xb, cur_ag, cur_ob, cur_out)
            del _hold

        # Now also explicitly verify AllReduce chain output value by capturing a chained AR->consumer graph!
        ar_in = torch.empty((rows, width_ar), dtype=torch.bfloat16, device=device)
        ar_out = torch.empty((rows, width_ar), dtype=torch.bfloat16, device=device)
        b_ar = ModelBuilder(
            memory_policy="planned",
            auto_declare=True,
            hardware=hw,
            rank=rank,
            world_size=world_size,
            execution_backend=execution_backend,
        )
        try:
            ar_h = b_ar.intermediate("ar_h", like=ar_in)
            ar_bias2 = torch.full((rows, width_ar), 0.5, dtype=torch.bfloat16, device=device)
            b_ar.make_ascendc_all_reduce(ar_in, ar_h)
            b_ar.make_ascendc_add(ar_h, ar_bias2, ar_out)
            compile_exported(b_ar)
            b_ar.prepare(plan_only=True)
            sym.bind(b_ar)
            b_ar.prepare(device_id=device_id, reuse=True)
            for step in range(rounds):
                # Symmetric deterministic test for rank 0 and rank 1
                src_val = torch.full((rows, width_ar), float(rank + 1) + step * 0.25, dtype=torch.bfloat16, device=device)
                ar_in.copy_(src_val)
                if step == 0:
                    sym.barrier()
                b_ar.run(device_id=device_id, synchronize=True)
                # Rank0 + Rank1 = 1 + 2 + 2*(step*0.25) = 3.0 + 0.5*step; + 0.5 bias = 3.5 + 0.5*step
                expected_val = (3.0 + 0.5 * step) + 0.5
                ar_err = float((ar_out.float() - expected_val).abs().max().item())
                max_ar_err = max(max_ar_err, ar_err)
                assert ar_err == 0.0, f"[{collective_impl} step={step}] AllReduce+Add mismatch: max_err={ar_err}"
        finally:
            b_ar.finalize()

        return {
            "collective_impl": collective_impl,
            "execution_backend": execution_backend,
            "rank": rank,
            "device_id": device_id,
            "rounds": rounds,
            "rebound_addrs": rebound_addrs,
            "max_allreduce_err": max_ar_err,
            "max_allgather_err": max_ag_err,
            "collective_order": coll_orders,
            "npubin_audit": npubin_audit,
        }
    finally:
        builder.finalize()
        sym.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args, _ = parser.parse_known_args()

    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        cmd = [
            sys.executable, "-u", "-B", "-m", "torch.distributed.run",
            "--standalone", "--nnodes=1", "--nproc-per-node=2", "--max-restarts=0",
            __file__,
        ]
        if args.out is not None:
            cmd.extend(["--out", str(args.out)])
        subprocess.run(cmd, check=True)
        return

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == 2, f"Expected world_size=2, got {world_size}"
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device_id = local_rank
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    dist.init_process_group("hccl", init_method="env://", rank=rank, world_size=world_size)

    try:
        results = {}
        for mode in ("source", "planned"):
            dec = _build_and_run_collective_graph(
                collective_impl=mode,
                execution_backend="decentralized",
                rank=rank,
                world_size=world_size,
                device=device,
                device_id=device_id,
                rounds=16,
            )
            results[mode] = dec

        # Verify collective_order matches identically across both ranks
        gathered = [None, None]
        dist.all_gather_object(gathered, results)
        if rank == 0:
            for mode in ("source", "planned"):
                assert gathered[0][mode]["collective_order"] == gathered[1][mode]["collective_order"], (
                    f"Rank collective_order mismatch for {mode}: {gathered[0][mode]['collective_order']} "
                    f"vs {gathered[1][mode]['collective_order']}"
                )
        forbidden = _assert_clean_process_maps()
        if rank == 0:
            payload = {
                "status": "PASS",
                "world_size": world_size,
                "forbidden_libs": forbidden,
                "ranks": gathered,
            }
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(json.dumps(payload, indent=2), flush=True)
            print("[PASS] test_decentralized_tp2_collective_npu", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
