# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Replay changing expert sets on fixed AIV queues and across MIX provider calls."""

import argparse
import os
from pathlib import Path
import tempfile

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec, TaskSpec, build_static_schedule, compile_decentralized_kernel,
    validate_static_schedule_invariants,
)
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
from triton_dist.mega_kernel_ascend.test.ops._decentralized_npu import _compile_ta_fn
from triton_dist.mega_kernel_ascend.test.ops.test_ascendc_cube_mix import e8m0_view, mx_quant, quant_w4_nz
from triton_dist.mega_kernel_ascend.test.ops.test_vec_mix_ub_overlap_blade import ub_mix_compute


@triton.jit
def _dirty_ub(ios, args, tileid, tilecnt):
    io = ios.to(tl.pointer_type(tl.uint64))
    src = tl.load(io).to(tl.pointer_type(tl.int64))
    dst = tl.load(io + 1).to(tl.pointer_type(tl.int64))
    offsets = tl.arange(0, 4096)
    tl.store(dst + offsets, tl.load(src + offsets) * 3 + 0x10203)


@triton.jit
def _mix_probe(ios, args, tileid, tilecnt):
    ub_mix_compute(ios, args, tileid, tilecnt, SIDE=32)


def _ptrs(tensors):
    return tuple(t.data_ptr() for t in tensors)


def _sort_buffers(tokens, device):
    total = tokens * 8
    return (
        torch.empty((tokens, 8), dtype=torch.int32, device=device),
        torch.full((2 * total + 512,), -777, dtype=torch.int32, device=device),
        torch.full((total,), -555, dtype=torch.int32, device=device),
        torch.full((256,), -1, dtype=torch.int64, device=device),
        torch.full((257,), -333, dtype=torch.int32, device=device),
    )


def _check_sort(buffers, routing):
    _, order, inverse, cumulative, active = buffers
    flat = routing.cpu().long()
    counts = torch.bincount(flat, minlength=256)
    expected = counts.nonzero().flatten().int()
    assert torch.equal(cumulative.cpu(), counts.cumsum(0))
    assert active[0].item() == len(expected)
    assert torch.equal(active[1:1 + len(expected)].cpu(), expected)
    total = flat.numel()
    experts, perm = order[:2 * total].cpu().long().chunk(2)
    assert torch.equal(perm.sort().values, torch.arange(total))
    assert torch.equal(experts, flat[perm]) and torch.equal(experts, flat.sort().values)
    assert torch.equal(inverse.cpu().long(), perm.argsort().reshape(-1, 8).t().flatten())


def _run_sort(device, dirty):
    ops = [OpSpec(0, "dirty", "aiv", device_fn=dirty),
           OpSpec(1, "sort", "aiv", ascendc_symbol="dtile_ascendc_moe_sort_expertidx_and_token_count")]
    compiled = compile_decentralized_kernel(ops, launch_mode="mix", slot_stride=16, use_dcci=True)
    seed = torch.arange(1, 4097, dtype=torch.int64, device=device)
    residue = torch.empty_like(seed)
    for tokens in (8, 1):
        first, second = _sort_buffers(tokens, device), _sort_buffers(tokens, device)
        builder = ModelBuilder(memory_policy="external", hardware=HardwareProfile.pinned("950"))
        try:
            op = builder.make_ascendc_moe_sort_expertidx_and_token_count(*first)
            tiling = builder.tiling_table()[op]
            assert tiling.tilecnt == 1
        finally:
            builder.finalize()
        # Both sorts inherit UB contents from the preceding task on this worker.
        tasks = [TaskSpec(0, "dirty", 0, "aiv0", _ptrs((seed, residue))),
                 TaskSpec(1, "sort", 0, "aiv0", _ptrs(first), tiling.packed_args, deps=(0,)),
                 TaskSpec(2, "sort", 0, "aiv0", _ptrs(second), tiling.packed_args, deps=(1,))]
        schedule = build_static_schedule(tasks, ops, num_core_groups=1, slot_stride=16, device=device)
        validate_static_schedule_invariants(schedule, tasks, ops)
        ids = torch.arange(tokens * 8, dtype=torch.int32)
        # Grow, shrink, move between disjoint bands, then replay the first input.
        patterns = (ids, ids * 0 + 3, ids % 16, ids % 2 + 250, ids % 8 + 64, ids % 8 + 128, ids)
        for gen, routing in enumerate(patterns, 1):
            other = torch.full_like(ids, 3 if gen % 2 else 200)
            first[0].copy_(routing.view(tokens, 8))
            second[0].copy_(other.view(tokens, 8))
            compiled.launch(schedule, expected_gen=gen)
            torch.npu.synchronize()
            _check_sort(first, routing)
            _check_sort(second, other)


def _run_mix(device, probe):
    # The real provider uses internal events that overlap the caller's MIX sync IDs.
    lanes = 32
    x, x_scale = mx_quant(torch.ones((lanes, 128), device=device))
    w, w_scale, _ = quant_w4_nz(torch.ones((lanes, 128, 128), device=device))
    ends = torch.zeros(lanes, dtype=torch.int64, device=device)
    active = torch.zeros(lanes + 1, dtype=torch.int32, device=device)
    expert_depend = torch.arange(lanes, dtype=torch.int64, device=device) + 37
    gate = torch.empty((lanes, 128), dtype=torch.bfloat16, device=device)
    args = (x, w, ends, e8m0_view(x_scale.reshape(lanes, -1, 2)),
            e8m0_view(w_scale.reshape(lanes, 128, -1, 2)), active, expert_depend, gate,
            torch.empty((lanes, 64), dtype=torch.float8_e4m3fn, device=device),
            e8m0_view(torch.empty((lanes, 1, 2), dtype=torch.uint8, device=device)),
            torch.empty((lanes, 64), dtype=torch.bfloat16, device=device),
            torch.arange(lanes, dtype=torch.int64, device=device) + 37)
    builder = ModelBuilder(memory_policy="external", hardware=HardwareProfile.pinned("950"),
                           tiling_options=TilingOptions(prune=False))
    try:
        op = builder.make_ascendc_grouped_matmul_gateup_swiglu_quant(*args, expert_tile_count=lanes)
        tiling = builder.tiling_table()[op]
        assert tiling.tilecnt == lanes
    finally:
        builder.finalize()
    ops = [OpSpec(0, "probe", "mix", device_fn=probe),
           OpSpec(1, "gmm", "mix", ascendc_symbol="dtile_ascendc_grouped_matmul_w4a8_swiglu")]
    compiled = compile_decentralized_kernel(ops, slot_stride=16, use_dcci=True, enable_instrumentation=True)
    src = torch.empty((lanes, 32, 32), dtype=torch.float16, device=device)
    eye = torch.eye(32, dtype=torch.float16, device=device).repeat(lanes, 1, 1)
    before = torch.empty_like(src, dtype=torch.float32)
    after = torch.empty_like(before)
    for delays in ((0, 0, 0), (5000, 0, 0), (0, 5000, 0), (0, 0, 5000)):
        tasks = []
        for name, tensors, packed in (("probe", (src, eye, before), b""), ("gmm", args, tiling.packed_args),
                                      ("probe", (src, eye, after), b"")):
            for lane in range(lanes):
                tid = len(tasks)
                tasks.append(TaskSpec(tid, name, lane % 28, "mix", _ptrs(tensors), packed,
                                      tile_id=lane, tile_count=lanes, role_delays=delays,
                                      deps=(tid - lanes,) if tid >= lanes else ()))
        schedule = build_static_schedule(tasks, ops, num_core_groups=28, slot_stride=16,
                                         device=device, include_debug=True)
        validate_static_schedule_invariants(schedule, tasks, ops)
        for gen, count in enumerate((0, 1, 16, lanes, 0, 2), 1):
            ends.copy_(torch.arange(1, lanes + 1).clamp_max(count))
            active.fill_(-1)
            active[0] = count
            active[1:1 + count].copy_(torch.arange(count, dtype=torch.int32))
            src.fill_(gen)
            gate.fill_(float("nan"))
            compiled.launch(schedule, expected_gen=gen)
            torch.npu.synchronize()
            assert bool((before == gen + 1).all()) and bool((after == gen + 1).all())
            # Unit inputs give an exact K=128 dot product. Empty lanes must not write.
            assert bool((gate[:count] == 128).all())
            assert bool(torch.isnan(gate[count:]).all())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    target = GPUTarget("npu", "Ascend950PR_9579", 0)
    with tempfile.TemporaryDirectory() as tmp:
        dirty = _compile_ta_fn(_dirty_ub, core="aiv", symbol="dirty_ub", npu_target=target,
                               tmpdir=Path(tmp), num_stages=1)
        _run_sort(device, dirty)
        probe = _compile_ta_fn(_mix_probe, core="mix", symbol="mix_probe", npu_target=target,
                               tmpdir=Path(tmp), num_stages=1, disable_auto_inject_block_sync=False)
        _run_mix(device, probe)
    print("[PASS] Dynamic MoE routing and MIX provider replay", flush=True)


if __name__ == "__main__":
    main()
