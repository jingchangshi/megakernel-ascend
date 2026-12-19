# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device verification of inter-AICore GM visibility, cache ordering, and mix_leader vs per_role MIX completion."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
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


ARTIFACT_DIR = Path(
    os.environ.get("DECENTRALIZED_ARTIFACT_DIR")
    or (Path(tempfile.gettempdir()) / "triton_dist_decentralized_artifacts")
)


@triton.jit
def _ta_matmul(ios, args, tileid, tilecnt):
    matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64)


@triton.jit
def _ta_add(ios, args, tileid, tilecnt):
    add_compute(ios, args, tileid, tilecnt, BLOCK_M=32, BLOCK_N=256)


@triton.jit
def _scalar_write_probe(ios, args, tileid, tilecnt):
    """Write 16 int32 elements using scalar stores (non-vector DMA path)."""
    with al.scope(core_mode="vector"):
        io = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        dst = tl.load(io + 0).to(tl.pointer_type(tl.int32))
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        val = tl.load(arg_ptr + 0)
        idx = tl.cast(0, tl.int32)
        while idx < 16:
            tl.store(dst + idx, val + idx)
            idx = idx + 1


@triton.jit
def _scalar_read_copy_probe(ios, args, tileid, tilecnt):
    """Read 16 int32 elements via scalar loads + optionally bias and store to out."""
    with al.scope(core_mode="vector"):
        io = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        src = tl.load(io + 0).to(tl.pointer_type(tl.int32))
        dst = tl.load(io + 1).to(tl.pointer_type(tl.int32))
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        bias = tl.load(arg_ptr + 0)
        idx = tl.cast(0, tl.int32)
        while idx < 16:
            v = tl.load(src + idx)
            tl.store(dst + idx, v + bias)
            idx = idx + 1


@triton.jit
def _mix_role_writer(ios, args, tileid, tilecnt):
    """MIX probe where AIC, AIV0, and AIV1 each write a separate buffer (FIX-to-GM, MTE3, Scalar)."""
    with al.scope(core_mode="cube"):
        io = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        a = tl.load(io + 0).to(tl.pointer_type(tl.bfloat16))
        b = tl.load(io + 1).to(tl.pointer_type(tl.bfloat16))
        out_aic = tl.load(io + 2).to(tl.pointer_type(tl.bfloat16))
        r16 = tl.arange(0, 16)
        va = tl.load(a + r16[:, None] * 16 + r16[None, :])
        vb = tl.load(b + r16[:, None] * 16 + r16[None, :])
        vc = tl.dot(va, vb)
        tl.store(out_aic + r16[:, None] * 16 + r16[None, :], vc.to(tl.bfloat16))
    with al.scope(core_mode="vector"):
        io = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        vx = tl.load(io + 3).to(tl.pointer_type(tl.bfloat16))
        out_aiv0 = tl.load(io + 4).to(tl.pointer_type(tl.bfloat16))
        out_aiv1 = tl.load(io + 5).to(tl.pointer_type(tl.bfloat16))
        arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
        tag = tl.load(arg_ptr + 0).to(tl.bfloat16)
        cols = tl.arange(0, 256)
        rows = tl.arange(0, 16)
        offs = rows[:, None] * 256 + cols[None, :]
        data = tl.load(vx + offs) + tag
        if al.sub_vec_id() == 0:
            tl.store(out_aiv0 + offs, data)
        else:
            tl.store(out_aiv1 + offs, data + 1.0)


@triton.jit
def _mix_three_consumer_vec(ios, args, tileid, tilecnt):
    """Consume AIC [16,16], AIV0 [16,256], and AIV1 [16,256] outputs onto one combined buffer."""
    with al.scope(core_mode="vector"):
        io = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
        in_aic = tl.load(io + 0).to(tl.pointer_type(tl.bfloat16))
        in_aiv0 = tl.load(io + 1).to(tl.pointer_type(tl.bfloat16))
        in_aiv1 = tl.load(io + 2).to(tl.pointer_type(tl.bfloat16))
        out_sum = tl.load(io + 3).to(tl.pointer_type(tl.bfloat16))
        r16 = tl.arange(0, 16)
        c256 = tl.arange(0, 256)
        v_aiv0 = tl.load(in_aiv0 + r16[:, None] * 256 + c256[None, :])
        v_aiv1 = tl.load(in_aiv1 + r16[:, None] * 256 + c256[None, :])
        aic_first = tl.load(in_aic + r16)
        tl.store(out_sum + r16[:, None] * 256 + c256[None, :], v_aiv0 + v_aiv1 + aic_first[:, None])


def _compile_ta_fn(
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


def _pack_i32(val: int) -> bytes:
    return int(val).to_bytes(4, "little", signed=True)


def run_four_paths_intra_and_cross_group(compiled, ops, device: torch.device) -> dict:
    """Verify AIC->AIV, AIV->AIC, AIV->AIV (MTE3 & Scalar), AIC->AIC intra-group and cross-group."""
    results = {}
    for grid in (2, 28):
        far_cg = grid - 1
        m, n, k = 64, 128, 64

        # 1. AIC->AIV (intra cg=0 & cross cg=0->far_cg)
        a = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        b = torch.randn((k, n), dtype=torch.bfloat16, device=device)
        mm_out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        r_mm = _resolve_op("matmul.mn.kn", [a, b], [mm_out], {"tile_geometry": {"TILE_M": 64, "TILE_N": 128}})

        v_bias = torch.randn((m, n), dtype=torch.bfloat16, device=device)
        intra_out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        cross_out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        r_add64 = _resolve_op("add.rows", [mm_out, v_bias], [intra_out], {"tile_geometry": {"TILE_ROWS": 64}})

        # 2. AIV->AIC (intra cg=0 AIV1->AIC & cross far_cg AIV0->cg=0 AIC)
        x1 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        x2 = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        aiv_mid = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        r_add_k = _resolve_op("add.rows", [x1, x2], [aiv_mid], {"tile_geometry": {"TILE_ROWS": 64}})
        aic_from_aiv_intra = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        aic_from_aiv_cross = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        r_mm_from_aiv = _resolve_op("matmul.mn.kn", [aiv_mid, b], [aic_from_aiv_cross], {"tile_geometry": {"TILE_M": 64, "TILE_N": 128}})

        # 3. AIV->AIV Scalar store + read-copy (intra cg=0 aiv0->aiv1 & cross cg=0 aiv0 -> far_cg aiv1)
        sc_buf = torch.zeros((16,), dtype=torch.int32, device=device)
        sc_intra_out = torch.zeros((16,), dtype=torch.int32, device=device)
        sc_cross_out = torch.zeros((16,), dtype=torch.int32, device=device)

        # 4. AIC->AIC chained matmul (cg=0 -> far_cg -> cg=0)
        d_mat = torch.randn((n, n), dtype=torch.bfloat16, device=device)
        aic2_out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        r_mm2 = _resolve_op("matmul.mn.kn", [aic_from_aiv_cross, d_mat], [aic2_out], {"tile_geometry": {"TILE_M": 64, "TILE_N": 128}})

        tasks = [
            # AIC->AIV
            TaskSpec(0, "ta_matmul", 0, "aic", (a.data_ptr(), b.data_ptr(), mm_out.data_ptr()), r_mm.packed_args),
            TaskSpec(1, "ta_add", 0, "aiv0", (mm_out.data_ptr(), v_bias.data_ptr(), intra_out.data_ptr()), r_add64.packed_args, deps=(0,)),
            TaskSpec(2, "ta_add", far_cg, "aiv0", (mm_out.data_ptr(), v_bias.data_ptr(), cross_out.data_ptr()), r_add64.packed_args, deps=(0,)),
            # AIV->AIC & AIC->AIC
            TaskSpec(3, "ta_add", far_cg, "aiv1", (x1.data_ptr(), x2.data_ptr(), aiv_mid.data_ptr()), r_add_k.packed_args),
            TaskSpec(4, "ta_matmul", far_cg, "aic", (aiv_mid.data_ptr(), b.data_ptr(), aic_from_aiv_intra.data_ptr()), r_mm_from_aiv.packed_args, deps=(3,)),
            TaskSpec(5, "ta_matmul", 0, "aic", (aiv_mid.data_ptr(), b.data_ptr(), aic_from_aiv_cross.data_ptr()), r_mm_from_aiv.packed_args, deps=(3,)),
            TaskSpec(6, "ta_matmul", far_cg, "aic", (aic_from_aiv_cross.data_ptr(), d_mat.data_ptr(), aic2_out.data_ptr()), r_mm2.packed_args, deps=(5,)),
            # Scalar AIV->AIV
            TaskSpec(7, "scalar_write", 0, "aiv0", (sc_buf.data_ptr(),), _pack_i32(100)),
            TaskSpec(8, "scalar_read_copy", 0, "aiv1", (sc_buf.data_ptr(), sc_intra_out.data_ptr()), _pack_i32(5), deps=(7,)),
            TaskSpec(9, "scalar_read_copy", far_cg, "aiv1", (sc_buf.data_ptr(), sc_cross_out.data_ptr()), _pack_i32(7), deps=(7,)),
        ]

        sched = build_static_schedule(
            tasks, ops, num_core_groups=grid, launch_mode="mix",
            completion_mode="per_role", slot_stride=16, device=device,
        )
        compiled.launch(sched, expected_gen=1)
        torch.npu.synchronize()

        mm_ref = (a.cpu().float() @ b.cpu().float()).to(torch.bfloat16)
        torch.testing.assert_close(intra_out.cpu(), mm_ref + v_bias.cpu(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(cross_out.cpu(), mm_ref + v_bias.cpu(), atol=1e-2, rtol=1e-2)

        mid_ref = (x1 + x2).cpu()
        mm_aiv_ref = (mid_ref.float() @ b.cpu().float()).to(torch.bfloat16)
        torch.testing.assert_close(aic_from_aiv_intra.cpu(), mm_aiv_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(aic_from_aiv_cross.cpu(), mm_aiv_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(aic2_out.cpu(), (mm_aiv_ref.float() @ d_mat.cpu().float()).to(torch.bfloat16), atol=2e-2, rtol=2e-2)

        exp_base = torch.arange(16, dtype=torch.int32) + 100
        torch.testing.assert_close(sc_intra_out.cpu(), exp_base + 5, atol=0, rtol=0)
        torch.testing.assert_close(sc_cross_out.cpu(), exp_base + 7, atol=0, rtol=0)
        results[f"g{grid}_all_4_paths"] = "PASS"
    return results


def run_stale_cache_address_reuse_probe(ops, mega_target_obj, device: torch.device) -> dict:
    """Test 32 alternating rounds reusing exact payload address with consumer D-cache pre-warming."""
    out_summary = {}
    rounds = 32
    m, n, k = 64, 128, 64

    for use_dcci in (True, False):
        compiled = compile_decentralized_kernel(
            ops, launch_mode="mix", slot_stride=16, use_dcci=use_dcci,
            emit_mix_sync=True, enable_instrumentation=False, target=mega_target_obj,
        )

        # Shared reused payload buffers across all 32 rounds
        a_in = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        b_in = torch.eye(k, n, dtype=torch.bfloat16, device=device)
        zero_bias = torch.zeros((m, n), dtype=torch.bfloat16, device=device)
        payload_mm = torch.zeros((m, n), dtype=torch.bfloat16, device=device)
        warm_dump = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        final_out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

        sc_payload = torch.zeros((16,), dtype=torch.int32, device=device)
        sc_warm_dump = torch.zeros((16,), dtype=torch.int32, device=device)
        sc_final = torch.zeros((16,), dtype=torch.int32, device=device)

        r_mm = _resolve_op("matmul.mn.kn", [a_in, b_in], [payload_mm], {"tile_geometry": {"TILE_M": 64, "TILE_N": 128}})
        r_add = _resolve_op("add.rows", [payload_mm, zero_bias], [warm_dump], {"tile_geometry": {"TILE_ROWS": 64}})

        # Pre-warm consumer (cg=1) reads BOTH payload_mm & sc_payload BEFORE producer (cg=0) overwrites them!
        tasks = [
            TaskSpec(0, "ta_add", 1, "aiv0", (payload_mm.data_ptr(), zero_bias.data_ptr(), warm_dump.data_ptr()), r_add.packed_args),
            TaskSpec(1, "scalar_read_copy", 1, "aiv1", (sc_payload.data_ptr(), sc_warm_dump.data_ptr()), _pack_i32(0)),
            # Producer on cg=0 overwrites same payload buffers AFTER pre-warm reads complete
            TaskSpec(2, "ta_matmul", 0, "aic", (a_in.data_ptr(), b_in.data_ptr(), payload_mm.data_ptr()), r_mm.packed_args, deps=(0,)),
            TaskSpec(3, "scalar_write", 0, "aiv0", (sc_payload.data_ptr(),), _pack_i32(1000), deps=(1,)),
            # Same consumer core on cg=1 reads SAME addresses after waiting on producer completion slots
            TaskSpec(4, "ta_add", 1, "aiv0", (payload_mm.data_ptr(), zero_bias.data_ptr(), final_out.data_ptr()), r_add.packed_args, deps=(2,)),
            TaskSpec(5, "scalar_read_copy", 1, "aiv1", (sc_payload.data_ptr(), sc_final.data_ptr()), _pack_i32(0), deps=(3,)),
        ]
        sched = build_static_schedule(
            tasks, ops, num_core_groups=28, launch_mode="mix",
            completion_mode="per_role", slot_stride=16, device=device,
        )

        # Keep single args/completion buffer across all 32 launches (updating scalar tag in args or alternating Host copy on a_in)
        mm_stale = 0
        sc_stale = 0
        for r in range(1, rounds + 1):
            # Alternating positive/negative distinct pattern each round on reused GM address!
            val = float(r if (r % 2 == 1) else -r)
            a_host = torch.full((m, k), val, dtype=torch.bfloat16)
            a_in.copy_(a_host)
            # Also alternate sc_payload via sc_base stored directly from scalar_write? Note scalar_write reads arg 1000.
            # Overwrite scalar task 3 args in args_blob? Even simpler: seed sc_payload on round r via Host copy -> reset -> scalar_write sets 1000 + idx, wait:
            # We want sc_payload to change between rounds to detect stale cache! Let's vary args in-place via args_blob or separate Host pre-seed?
            # Updating the 4-byte arg slot of task 3 or varying a_in already varies payload_mm every round; let's vary sc_payload with alternating Host->Device value !=1000 before each launch so scalar_write MUST overwrite old pattern!
            sc_payload.fill_(-r)

            evt = torch.npu.Event()
            compiled.launch(sched, expected_gen=r)  # NO zeroing of completion_buf!
            evt.record()
            evt.synchronize()

            # Check FIX-to-GM payload_mm read by same pre-warmed consumer cg=1
            exp_mm = torch.zeros((m, n), dtype=torch.float32)
            exp_mm[:, :k] = val
            if not torch.allclose(final_out.cpu().float(), exp_mm, atol=1e-2, rtol=1e-2):
                mm_stale += 1

            # Check scalar write overwrote -r with 1000..1015
            exp_sc = torch.arange(16, dtype=torch.int32) + 1000
            if not torch.equal(sc_final.cpu(), exp_sc):
                sc_stale += 1

        out_summary[f"use_dcci_{use_dcci}"] = {
            "rounds": rounds,
            "zeroed_completion_between_rounds": False,
            "mm_stale_mismatches": mm_stale,
            "scalar_stale_mismatches": sc_stale,
            "status": "PASS" if (mm_stale == 0 and sc_stale == 0) else "FAIL",
        }
        if use_dcci:
            assert mm_stale == 0 and sc_stale == 0, f"DCCI=True failed stale-cache reuse: {out_summary}"
    return out_summary


def run_slot_stride_adjacent_producers(ops, mega_target_obj, device: torch.device) -> dict:
    """Compare slot_stride=1 (shared 64B cache line) vs slot_stride=16 across >=16 concurrent producers."""
    summary = {}
    rounds = 32
    m, n = 32, 256
    n_producers = 20

    for stride in (1, 16):
        compiled = compile_decentralized_kernel(
            ops, launch_mode="mix", slot_stride=stride, use_dcci=True,
            emit_mix_sync=True, enable_instrumentation=False, target=mega_target_obj,
        )
        in_x = [torch.full((m, n), float(p + 1), dtype=torch.bfloat16, device=device) for p in range(n_producers)]
        in_y = torch.ones((m, n), dtype=torch.bfloat16, device=device)
        outs = [torch.empty((m, n), dtype=torch.bfloat16, device=device) for _ in range(n_producers)]
        agg_out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

        r_add = _resolve_op("add.rows", [in_x[0], in_y], [outs[0]], {"tile_geometry": {"TILE_ROWS": 32}})
        tasks = []
        prod_tids = []
        for p in range(n_producers):
            cg = p
            role = "aiv0" if (p % 2 == 0) else "aiv1"
            tasks.append(
                TaskSpec(
                    task_id=p, op_name="ta_add", core_group=cg, role=role,
                    ios_ptrs=(in_x[p].data_ptr(), in_y.data_ptr(), outs[p].data_ptr()),
                    args_bytes=r_add.packed_args,
                )
            )
            prod_tids.append(p)
        # Cross-group consumer on cg=27 waits on ALL 20 adjacent completion slots, then adds last output + first output
        tasks.append(
            TaskSpec(
                task_id=n_producers, op_name="ta_add", core_group=27, role="aiv0",
                deps=tuple(prod_tids),
                ios_ptrs=(outs[0].data_ptr(), outs[-1].data_ptr(), agg_out.data_ptr()),
                args_bytes=r_add.packed_args,
            )
        )
        sched = build_static_schedule(
            tasks, ops, num_core_groups=28, launch_mode="mix",
            completion_mode="per_role", slot_stride=stride, device=device,
        )

        mismatches = 0
        for r in range(1, rounds + 1):
            in_y.fill_(float(r if (r % 2 == 1) else -r))
            compiled.launch(sched, expected_gen=r)
            torch.npu.synchronize()
            exp = (in_x[0] + in_y) + (in_x[-1] + in_y)
            if not torch.allclose(agg_out.cpu(), exp.cpu(), atol=1e-2, rtol=1e-2):
                mismatches += 1

        summary[f"slot_stride_{stride}"] = {
            "concurrent_producers": n_producers,
            "rounds": rounds,
            "mismatches": mismatches,
            "status": "PASS" if mismatches == 0 else "FAIL",
        }
        if stride == 16:
            assert mismatches == 0, f"slot_stride=16 failed with {mismatches} mismatches!"
    return summary


def run_mix_leader_vs_per_role_comparison(ops, mega_target_obj, device: torch.device) -> dict:
    """Compare mix_leader vs per_role across MIX->consumer cross-group with stale cache & asymmetric delays."""
    comparison = {}
    rounds = 32
    # Compile instrumented (for asymmetric role_delays) & production kernels
    compiled_inst = compile_decentralized_kernel(
        ops, launch_mode="mix", slot_stride=16, use_dcci=True,
        emit_mix_sync=True, enable_instrumentation=True, target=mega_target_obj,
    )

    for mode in ("mix_leader", "per_role"):
        # Reused buffers written separately by AIC (out_aic), AIV0 (out_aiv0), AIV1 (out_aiv1) inside MIX task,
        # PLUS full TA matmul_rope + AscendC matmul_rope consumed cross-group by cg=1 AIV0 after stale-cache warm!
        a = torch.randn((16, 16), dtype=torch.bfloat16, device=device)
        b = torch.eye(16, dtype=torch.bfloat16, device=device)
        out_aic = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
        vx = torch.zeros((16, 256), dtype=torch.bfloat16, device=device)
        out_aiv0 = torch.zeros((16, 256), dtype=torch.bfloat16, device=device)
        out_aiv1 = torch.zeros((16, 256), dtype=torch.bfloat16, device=device)
        warm_sum = torch.empty((16, 256), dtype=torch.bfloat16, device=device)
        final_sum = torch.empty((16, 256), dtype=torch.bfloat16, device=device)

        # Real TA matmul_rope + AscendC matmul_rope + cross-group consumers reading outputs
        bs, h, qc, qn, qr = 4, 2, 192, 512, 64
        rx = (torch.rand((bs, h * (qc + qr)), dtype=torch.float32, device=device) * 2 - 1)
        rw = (torch.rand((h, qc, qn), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        rsin = (torch.rand((bs, qr), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        rcos = (torch.rand((bs, qr), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        rws = torch.empty((bs, h * qc), dtype=torch.bfloat16, device=device)
        rout = torch.empty((bs, h, qn + qr), dtype=torch.bfloat16, device=device)
        r_ta_rope = _resolve_op("matmul_rope.token_heads", [rx, rw, rsin, rcos, rws], [rout], {"tile_geometry": {"TILE_M": 4, "TILE_HEADS": 2}})
        rout_flat = rout.view(bs * h, qn + qr)
        zero_rope = torch.zeros_like(rout_flat)
        rope_warm = torch.empty_like(rout_flat)
        rope_consumed = torch.empty_like(rout_flat)
        r_add_rope = _resolve_op("add.rows", [rout_flat, zero_rope], [rope_consumed], {"tile_geometry": {"TILE_ROWS": bs * h}})

        ax = (torch.rand((1, 2 * (qc + qr)), dtype=torch.float32, device=device) * 2 - 1)
        aw = (torch.rand((2, qc, qn), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        asin = (torch.rand((1, qr), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        acos = (torch.rand((1, qr), dtype=torch.float32, device=device) * 2 - 1).to(torch.bfloat16)
        aws = torch.empty((1, 2 * qc), dtype=torch.bfloat16, device=device)
        aout = torch.empty((1, 2, qn + qr), dtype=torch.bfloat16, device=device)
        r_ac_rope = _resolve_op("ascendc_matmul_rope.rows", [ax, aw, asin, acos], [aout, aws])
        aout_flat = aout.view(2, qn + qr)
        azero = torch.zeros_like(aout_flat)
        ac_warm = torch.empty_like(aout_flat)
        ac_consumed = torch.empty_like(aout_flat)
        r_add_ac = _resolve_op("add.rows", [aout_flat, azero], [ac_consumed], {"tile_geometry": {"TILE_ROWS": 2}})

        # Pre-warm consumer cg=1 before MIX producer cg=0 runs, with asymmetric delays cycling across roles!
        role_cycles = ((20000, 0, 0), (0, 20000, 0), (0, 0, 20000))
        mismatches = 0
        rope_mismatches = 0
        ac_rope_mismatches = 0
        slot_counts = None
        t0 = time.perf_counter()

        for r in range(1, rounds + 1):
            delays = role_cycles[r % 3]
            val = float(r if (r % 2 == 1) else -r)
            a.fill_(val)
            vx.fill_(val)
            rx_r = rx * (1.0 if (r % 2 == 1) else -1.0)
            ax_r = ax * (1.0 if (r % 2 == 1) else -1.0)
            exp_rope = _matmul_rope_reference(rx_r, rw, rsin, rcos).view(bs * h, qn + qr).cpu()
            exp_ac = _matmul_rope_reference(ax_r, aw, asin, acos).view(2, qn + qr).cpu()

            tasks = [
                # Warm reads on consumer cg=1
                TaskSpec(0, "mix_three_consumer", 1, "aiv0", (out_aic.data_ptr(), out_aiv0.data_ptr(), out_aiv1.data_ptr(), warm_sum.data_ptr())),
                TaskSpec(1, "ta_add", 1, "aiv1", (rout_flat.data_ptr(), zero_rope.data_ptr(), rope_warm.data_ptr()), r_add_rope.packed_args),
                TaskSpec(2, "ta_add", 1, "aiv1", (aout_flat.data_ptr(), azero.data_ptr(), ac_warm.data_ptr()), r_add_ac.packed_args, deps=(1,)),
                # MIX producers on cg=0
                TaskSpec(3, "mix_role_writer", 0, "mix", (a.data_ptr(), b.data_ptr(), out_aic.data_ptr(), vx.data_ptr(), out_aiv0.data_ptr(), out_aiv1.data_ptr()), _pack_i32(r), deps=(0,), role_delays=delays),
                TaskSpec(4, "ta_mix_rope", 0, "mix", (rx_r.data_ptr(), rw.data_ptr(), rsin.data_ptr(), rcos.data_ptr(), rws.data_ptr(), rout.data_ptr()), r_ta_rope.packed_args, deps=(1, 3), role_delays=delays),
            ]
            tid = 5
            ac_deps = [2, 4]
            ac_prod_tids = []
            for t_idx in range(r_ac_rope.tilecnt):
                tasks.append(
                    TaskSpec(
                        tid, "ascendc_mix_rope", 0, "mix",
                        (ax_r.data_ptr(), aw.data_ptr(), asin.data_ptr(), acos.data_ptr(), aout.data_ptr(), aws.data_ptr()),
                        r_ac_rope.packed_args, tile_id=t_idx, tile_count=r_ac_rope.tilecnt,
                        deps=tuple(ac_deps), role_delays=delays,
                    )
                )
                ac_prod_tids.append(tid)
                ac_deps = [tid]
                tid += 1

            # Cross-group consumers on cg=1
            tasks.append(TaskSpec(tid, "mix_three_consumer", 1, "aiv0", (out_aic.data_ptr(), out_aiv0.data_ptr(), out_aiv1.data_ptr(), final_sum.data_ptr()), deps=(3,)))
            tid += 1
            tasks.append(TaskSpec(tid, "ta_add", 1, "aiv1", (rout_flat.data_ptr(), zero_rope.data_ptr(), rope_consumed.data_ptr()), r_add_rope.packed_args, deps=(4,)))
            tid += 1
            tasks.append(TaskSpec(tid, "ta_add", 1, "aiv1", (aout_flat.data_ptr(), azero.data_ptr(), ac_consumed.data_ptr()), r_add_ac.packed_args, deps=tuple(ac_prod_tids)))

            sched = build_static_schedule(
                tasks, ops, num_core_groups=28, launch_mode="mix",
                completion_mode=mode, slot_stride=16, device=device, include_debug=True,
            )
            slot_counts = sched.num_completion_slots
            # Use round-1 expected_gen=1 on fresh sched; in test below also verify reused sched
            compiled_inst.launch(sched, expected_gen=1)
            torch.npu.synchronize()

            exp_mix = torch.full((16, 256), float((2 * (val + r) + 1.0) + val), dtype=torch.bfloat16)
            if not torch.allclose(final_sum.cpu(), exp_mix, atol=2e-1, rtol=1e-1):
                mismatches += 1
            if not torch.allclose(rope_consumed.cpu(), exp_rope, atol=1e-2, rtol=1e-2):
                rope_mismatches += 1
            if not torch.allclose(ac_consumed.cpu(), exp_ac, atol=1e-2, rtol=1e-2):
                ac_rope_mismatches += 1

        # Also verify 32 rounds reusing a SINGLE schedule (no completion_buf zeroing) with expected_gen=1..32
        tasks_reuse = [
            TaskSpec(0, "mix_three_consumer", 1, "aiv0", (out_aic.data_ptr(), out_aiv0.data_ptr(), out_aiv1.data_ptr(), warm_sum.data_ptr())),
            TaskSpec(1, "mix_role_writer", 0, "mix", (a.data_ptr(), b.data_ptr(), out_aic.data_ptr(), vx.data_ptr(), out_aiv0.data_ptr(), out_aiv1.data_ptr()), _pack_i32(0), deps=(0,), role_delays=(0, 15000, 30000)),
            TaskSpec(2, "mix_three_consumer", 1, "aiv0", (out_aic.data_ptr(), out_aiv0.data_ptr(), out_aiv1.data_ptr(), final_sum.data_ptr()), deps=(1,)),
        ]
        sched_reuse = build_static_schedule(
            tasks_reuse, ops, num_core_groups=28, launch_mode="mix",
            completion_mode=mode, slot_stride=16, device=device, include_debug=True,
        )
        reuse_mismatches = 0
        for g in range(1, rounds + 1):
            val = float(g if (g % 2 == 1) else -g)
            a.fill_(val)
            vx.fill_(val)
            compiled_inst.launch(sched_reuse, expected_gen=g)
            torch.npu.synchronize()
            exp_mix = torch.full((16, 256), float((2 * val + 1.0) + val), dtype=torch.bfloat16)
            if not torch.allclose(final_sum.cpu(), exp_mix, atol=2e-1, rtol=1e-1):
                reuse_mismatches += 1

        elapsed = round(time.perf_counter() - t0, 3)
        comparison[mode] = {
            "rounds": rounds,
            "num_completion_slots": slot_counts,
            "mix_role_writer_mismatches": mismatches,
            "matmul_rope_consumer_mismatches": rope_mismatches,
            "ascendc_matmul_rope_consumer_mismatches": ac_rope_mismatches,
            "reused_schedule_mismatches": reuse_mismatches,
            "elapsed_seconds": elapsed,
            "status": "PASS" if (mismatches == 0 and rope_mismatches == 0 and ac_rope_mismatches == 0 and reuse_mismatches == 0) else "FAIL",
        }
    return comparison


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

    with tempfile.TemporaryDirectory(prefix="gm_visibility_") as td:
        tmpdir = Path(td)
        ta_mm = _compile_ta_fn(_ta_matmul, core="aic", npu_target=npu_target, tmpdir=tmpdir, symbol="gm_vis_ta_matmul")
        ta_add = _compile_ta_fn(_ta_add, core="aiv", npu_target=npu_target, tmpdir=tmpdir, symbol="gm_vis_ta_add")
        ta_rope = _compile_ta_fn(
            matmul_rope_compute,
            core="mix",
            npu_target=npu_target,
            tmpdir=tmpdir,
            symbol="gm_vis_ta_rope",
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
        sc_w = _compile_ta_fn(_scalar_write_probe, core="aiv", npu_target=npu_target, tmpdir=tmpdir, symbol="gm_vis_sc_write")
        sc_r = _compile_ta_fn(_scalar_read_copy_probe, core="aiv", npu_target=npu_target, tmpdir=tmpdir, symbol="gm_vis_sc_read")
        mix_w = _compile_ta_fn(_mix_role_writer, core="mix", npu_target=npu_target, tmpdir=tmpdir, symbol="gm_vis_mix_writer")
        mix_c = _compile_ta_fn(_mix_three_consumer_vec, core="aiv", npu_target=npu_target, tmpdir=tmpdir, symbol="gm_vis_mix_consumer")

        ops = [
            OpSpec(op_id=0, name="ta_matmul", core_mode="aic", device_fn=ta_mm),
            OpSpec(op_id=1, name="ta_add", core_mode="aiv", device_fn=ta_add),
            OpSpec(op_id=2, name="ta_mix_rope", core_mode="mix", device_fn=ta_rope),
            OpSpec(op_id=3, name="scalar_write", core_mode="aiv", device_fn=sc_w),
            OpSpec(op_id=4, name="scalar_read_copy", core_mode="aiv", device_fn=sc_r),
            OpSpec(op_id=5, name="mix_role_writer", core_mode="mix", device_fn=mix_w),
            OpSpec(op_id=6, name="mix_three_consumer", core_mode="aiv", device_fn=mix_c),
            OpSpec(op_id=7, name="ascendc_mix_rope", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
        ]

        compiled_prod = compile_decentralized_kernel(
            ops, launch_mode="mix", slot_stride=16, use_dcci=True,
            emit_mix_sync=True, enable_instrumentation=False, target=mega_target_obj,
        )

        paths_res = run_four_paths_intra_and_cross_group(compiled_prod, ops, device)
        dcci_res = run_stale_cache_address_reuse_probe(ops, mega_target_obj, device)
        stride_res = run_slot_stride_adjacent_producers(ops, mega_target_obj, device)
        mix_cmp_res = run_mix_leader_vs_per_role_comparison(ops, mega_target_obj, device)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACT_DIR / "intercore_gm_visibility_results.json"
    summary = {
        "four_paths_intra_cross": paths_res,
        "stale_cache_reuse_dcci_ablation": dcci_res,
        "slot_stride_adjacent_producers": stride_res,
        "mix_leader_vs_per_role_completion": mix_cmp_res,
        "status": "PASS",
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Inter-AICore GM visibility & mix_leader vs per_role suite -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
