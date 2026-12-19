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
from triton_dist.mega_kernel_ascend.models_blade.decentralized_graph import (
    verify_cross_rank_collective_descriptors,
)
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
    dist_backend: str,
    rank: int,
    world_size: int,
    device: str,
    device_id: int,
    rounds: int = 16,
) -> dict:
    os.environ["MK_ASCENDC_COLLECTIVE_IMPL"] = "planned" if collective_impl == "triton" else "source"
    hw = HardwareProfile.pinned("950")
    rows, width_ar = 8, 256
    width_ag = 128 if collective_impl == "triton" else width_ar

    sym = SymmetricMemory(
        rank=rank,
        world_size=world_size,
        device=device,
        group=dist.group.WORLD,
        heap_bytes=256 * 1024 * 1024 if collective_impl == "ascendc" else 64 * 1024 * 1024,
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
        h_post = torch.empty((rows, width_ar), dtype=torch.bfloat16, device=device)
        ag_slice = torch.empty((rows, width_ag), dtype=torch.bfloat16, device=device)
        out_bias = torch.empty((rows, width_ag * world_size), dtype=torch.bfloat16, device=device)
        out_final = torch.empty((rows, width_ag * world_size), dtype=torch.bfloat16, device=device)

        h0 = builder.intermediate("h0", like=x_a)
        h_ar = builder.intermediate("h_ar", like=x_a)
        y_ag = builder.intermediate("y_ag", shape=(rows, width_ag * world_size), dtype=torch.bfloat16, device=device)

        builder.make_ascendc_add(x_a, x_b, h0)
        if collective_impl == "triton":
            # Keep two independent planned Triton collective branches in one graph so
            # shared-stage dependency injection serializes them via coll0_t0 -> coll1.
            builder.make_allreduce(h0, h_ar, block_size=8192)
            builder.make_ascendc_add(h_ar, ar_bias, h_post)
            builder.make_all_gather(ag_slice, y_ag)
        else:
            # AscendC collectives reuse ShmemRecyclable without a separate planned-stage
            # edge on ascendc_all_gather; chain Branch A -> Branch B via data dependency.
            ag_in = builder.intermediate("ag_in", like=h_post)
            builder.make_ascendc_all_reduce(h0, h_ar)
            builder.make_ascendc_add(h_ar, ar_bias, h_post)
            builder.retain_output(h_post)
            builder.make_ascendc_add(h_post, ag_slice, ag_in)
            builder.make_ascendc_all_gather(ag_in, y_ag)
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
        coll_descriptors = None
        npubin_audit = None
        max_ar_err = 0.0
        max_ag_err = 0.0
        rebound_addrs = 0

        def _run_graph1_step(step: int, round_tag: str) -> None:
            nonlocal coll_orders, coll_descriptors, npubin_audit, max_ar_err, max_ag_err, rebound_addrs
            # Asymmetric per-rank valid inputs; include round offset to detect any stale comm buffer reuse
            torch.manual_seed(1000 + step * 17 + rank * 101)
            new_xa = (torch.randn((rows, width_ar), dtype=torch.float32, device=device) * 0.25 + (rank + 1) * 0.5).bfloat16()
            new_xb = torch.full((rows, width_ar), float(step + 1) * 0.125, dtype=torch.bfloat16, device=device)
            new_ar_bias = torch.full((rows, width_ar), 0.25 * (step % 3 + 1), dtype=torch.bfloat16, device=device)
            new_h_post = torch.empty_like(h_post)
            new_ag_slice = ((torch.arange(rows * width_ag, device=device, dtype=torch.float32).reshape(rows, width_ag) * 0.01)
                            + (rank + 1) * 10.0 + step * 0.5).bfloat16()
            new_out_bias = torch.full((rows, width_ag * world_size), 1.0, dtype=torch.bfloat16, device=device)
            new_out_final = torch.empty_like(out_final)

            if step == 0 and round_tag == "main":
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
                    (h_post, new_h_post),
                    (ag_slice, new_ag_slice),
                    (out_bias, new_out_bias),
                    (out_final, new_out_final),
                ]
                builder.update_external_addrs(changed)
                rebound_addrs += len(changed)

            cur_xa = x_a if (step == 0 and round_tag == "main") else new_xa
            cur_xb = x_b if (step == 0 and round_tag == "main") else new_xb
            cur_ar_bias = ar_bias if (step == 0 and round_tag == "main") else new_ar_bias
            cur_h_post = h_post if (step == 0 and round_tag == "main") else new_h_post
            cur_ag = ag_slice if (step == 0 and round_tag == "main") else new_ag_slice
            cur_ob = out_bias if (step == 0 and round_tag == "main") else new_out_bias
            cur_out = out_final if (step == 0 and round_tag == "main") else new_out_final

            if step == 0 and round_tag == "main":
                builder.prepare_runtime(device_id=device_id)
                descs = builder.runtime_report().get("collective_descriptors", ())
                sym.verify_ready_descriptors(descs)
            builder.run(device_id=device_id, synchronize=True)

            # Verify BOTH branches against distributed reference preserving exact BF16 semantics.
            local_ar_in = (cur_xa.float() + cur_xb.float()).bfloat16()
            if dist_backend == "gloo":
                ar_cpu = local_ar_in.detach().cpu().contiguous()
                gathered_ar = [torch.empty_like(ar_cpu) for _ in range(world_size)]
                dist.all_gather(gathered_ar, ar_cpu)
                expected_ar = torch.stack(gathered_ar, dim=0).float().sum(dim=0).bfloat16()
                expected_h_post = (expected_ar.float() + cur_ar_bias.detach().cpu().float()).bfloat16()
                ag_src_cpu = (
                    cur_ag.detach().cpu().contiguous()
                    if collective_impl == "triton"
                    else (expected_h_post.float() + cur_ag.detach().cpu().float()).bfloat16().contiguous()
                )
                gathered_ag = [torch.empty_like(ag_src_cpu) for _ in range(world_size)]
                dist.all_gather(gathered_ag, ag_src_cpu)
                expected_ag = torch.cat(gathered_ag, dim=1)
                expected_final = (expected_ag.float() + cur_ob.detach().cpu().float()).bfloat16()
                ar_branch_err = float((cur_h_post.detach().cpu().float() - expected_h_post.float()).abs().max().item())
                ag_branch_err = float((cur_out.detach().cpu().float() - expected_final.float()).abs().max().item())
            else:
                ar_buf = local_ar_in.clone()
                dist.all_reduce(ar_buf, op=dist.ReduceOp.SUM)
                expected_h_post = (ar_buf.float() + cur_ar_bias.float()).bfloat16()
                ag_src = (
                    cur_ag
                    if collective_impl == "triton"
                    else (expected_h_post.float() + cur_ag.float()).bfloat16()
                )
                gathered = [torch.empty_like(ag_src) for _ in range(world_size)]
                dist.all_gather(gathered, ag_src)
                expected_ag = torch.cat(gathered, dim=1)
                expected_final = (expected_ag.float() + cur_ob.float()).bfloat16()
                ar_branch_err = float((cur_h_post.float() - expected_h_post.float()).abs().max().item())
                ag_branch_err = float((cur_out.float() - expected_final.float()).abs().max().item())

            max_ar_err = max(max_ar_err, ar_branch_err)
            max_ag_err = max(max_ag_err, ag_branch_err)
            assert ar_branch_err == 0.0, f"[{collective_impl} {round_tag} step={step}] AllReduce branch mismatch: max_err={ar_branch_err}"
            assert ag_branch_err == 0.0, f"[{collective_impl} {round_tag} step={step}] AllGather branch mismatch: max_err={ag_branch_err}"

            rep = builder.runtime_report()
            if execution_backend == "decentralized":
                assert rep["callback_uploads"] == 0
                assert rep["device_graphs"] == 0
                assert rep["host_staging"] == 0
                coll_orders = rep["collective_order"]
                coll_descriptors = rep["collective_descriptors"]
                assert len(coll_descriptors) == 2
                if collective_impl == "triton":
                    assert coll_descriptors[0]["stage_pool"] == 3
                    assert coll_descriptors[1]["stage_pool"] == 3
                    assert coll_descriptors[0]["stage_offset"] == 0
                    assert coll_descriptors[1]["stage_offset"] == 0
                    assert coll_descriptors[0]["flags_offset"] != coll_descriptors[1]["flags_offset"]
                    # Shared stage ordering ensures second collective waits for first collective's tile 0.
                    session_tasks = builder._runtime_session._tasks
                    coll0_tids = [
                        t.task_id for t in session_tasks
                        if t.model_op_id == coll_descriptors[0]["model_op_id"] and t.tile_id == 0
                    ]
                    assert len(coll0_tids) == 1
                    coll0_t0 = coll0_tids[0]
                    for t in session_tasks:
                        if t.model_op_id == coll_descriptors[1]["model_op_id"]:
                            assert coll0_t0 in t.deps, (
                                f"Missing shared stage sync {coll0_t0} -> task {t.task_id} (tile {t.tile_id})"
                            )
                else:
                    assert coll_descriptors[0]["stage_pool"] == 3
                    assert coll_descriptors[1]["stage_pool"] == 3
                    assert coll_descriptors[0]["flags_pool"] == 4
                    assert coll_descriptors[1]["flags_offset"] is None
                if npubin_audit is None:
                    npubin_path = Path(builder._decentralized_kernel.npubin_path)
                    npubin_audit = _audit_npubin_collective_isa(npubin_path)
                    assert not npubin_audit["has_world_syncall"], "Unexpected SyncAll barrier in collective worker"
                    assert not npubin_audit["auto_sync_0x10_0x11"], npubin_audit

            _hold = (cur_xa, cur_xb, cur_ar_bias, cur_h_post, cur_ag, cur_ob, cur_out)
            del _hold

        for step in range(rounds):
            _run_graph1_step(step, "main")

        # Graph 2 (standalone AR->Add) interleaved with Graph 1 for A/B/A graph switching on the same ShmemHeap.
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
            if collective_impl == "triton":
                b_ar.make_allreduce(ar_in, ar_h, block_size=8192)
            else:
                b_ar.make_ascendc_all_reduce(ar_in, ar_h)
            b_ar.make_ascendc_add(ar_h, ar_bias2, ar_out)
            compile_exported(b_ar)
            b_ar.prepare(plan_only=True)
            sym.bind(b_ar)
            b_ar.prepare(device_id=device_id, reuse=True)
            for step in range(rounds):
                src_val = torch.full((rows, width_ar), float(rank + 1) + step * 0.25, dtype=torch.bfloat16, device=device)
                ar_in.copy_(src_val)
                if step == 0:
                    b_ar.prepare_runtime(device_id=device_id)
                    sym.verify_ready_descriptors(b_ar.runtime_report().get("collective_descriptors", ()))
                b_ar.run(device_id=device_id, synchronize=True)
                expected_val = (3.0 + 0.5 * step) + 0.5
                ar_err = float((ar_out.float() - expected_val).abs().max().item())
                max_ar_err = max(max_ar_err, ar_err)
                assert ar_err == 0.0, f"[{collective_impl} step={step}] AllReduce+Add mismatch: max_err={ar_err}"

            # Switch back A <- B (Graph 1 replay after Graph 2) across 4 rounds with rebinding
            for aba_step in range(4):
                _run_graph1_step(rounds + aba_step, "aba")
        finally:
            b_ar.finalize()

        return {
            "collective_impl": collective_impl,
            "execution_backend": execution_backend,
            "dist_backend": dist_backend,
            "rank": rank,
            "device_id": device_id,
            "rounds": rounds + 4,
            "rebound_addrs": rebound_addrs,
            "max_allreduce_err": max_ar_err,
            "max_allgather_err": max_ag_err,
            "collective_order": coll_orders,
            "collective_descriptors": coll_descriptors,
            "npubin_audit": npubin_audit,
        }
    finally:
        builder.finalize()
        sym.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dist-backend", choices=("gloo", "hccl"), default="gloo")
    parser.add_argument("--device-base", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args, _ = parser.parse_known_args()

    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        cmd = [
            sys.executable, "-u", "-B", "-m", "torch.distributed.run",
            "--standalone", "--nnodes=1", "--nproc-per-node=2", "--max-restarts=0",
            __file__,
            "--dist-backend", args.dist_backend,
            "--device-base", str(args.device_base),
        ]
        if args.out is not None:
            cmd.extend(["--out", str(args.out)])
        subprocess.run(cmd, check=True)
        return

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == 2, f"Expected world_size=2, got {world_size}"
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device_id = args.device_base + local_rank
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    dist.init_process_group(args.dist_backend, init_method="env://", rank=rank, world_size=world_size)

    try:
        results = {}
        for mode in ("triton", "ascendc"):
            dec = _build_and_run_collective_graph(
                collective_impl=mode,
                execution_backend="decentralized",
                dist_backend=args.dist_backend,
                rank=rank,
                world_size=world_size,
                device=device,
                device_id=device_id,
                rounds=16,
            )
            results[mode] = dec

        # Verify collective_order and relative collective_descriptors match identically across both ranks
        gathered = [None, None]
        dist.all_gather_object(gathered, results)
        if rank == 0:
            for mode in ("triton", "ascendc"):
                assert gathered[0][mode]["collective_order"] == gathered[1][mode]["collective_order"], (
                    f"Rank collective_order mismatch for {mode}: {gathered[0][mode]['collective_order']} "
                    f"vs {gathered[1][mode]['collective_order']}"
                )
                verify_cross_rank_collective_descriptors([
                    gathered[0][mode]["collective_descriptors"],
                    gathered[1][mode]["collective_descriptors"],
                ])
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
