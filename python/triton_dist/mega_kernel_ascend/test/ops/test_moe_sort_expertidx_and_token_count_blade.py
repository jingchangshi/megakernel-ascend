# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""moe_sort_expertidx NPU checks: bit-exact against the manual golden.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_sort_expertidx_and_token_count_blade

Golden (stable sort of the flat expert_idx over the fixed 256-expert
tiling space, expertStart=0 / expertEnd=256):
    values, indices = stable_sort(flat expert_idx)
    counts = bincount(flat, minlength=256); tokens_count = counts.cumsum()
    row_map = K-major src->dst slot map (source_row_to_dst)
    ios1 doubles as the AscendC workspace: [0, Align8(N)) sorted ids,
    [Align8(N), 2*Align8(N)) token-major dst->src row map
    (expandDstToSrcRow), then expertTotalCount = N at
    Align8(N)*2 + 256 and Align8(N)*2 + Align(activeCount,4).
    Align8 rounds int32 element counts to a 32-byte block.

Cases cover a ragged-tail N with random routing over the expert space,
a second runtime TOP_K through the same kernel shape (TOP_K rides
args[1], the AscendC ``k`` tiling field) and the active-count edges
(every token on expert 0 / on expert 255).
"""

import argparse
import os
import struct

import torch

# (N, mode, TOP_K); N = tokens * topK rides args[0], TOP_K rides args[1].
# The short top-8 path covers 1–4 tokens, including the 4-token MTP extend.
# Each case pins one distinct behavior: n2050 exercises every pad lane
# (tl.sort 2050 -> 4096 and the workspace Align8(N) ragged tail) under
# random full-space routing; n3072 runs a second TOP_K through the same
# BLOCK_SORT=4096 kernel shape (K is runtime args[1], not constexpr);
# single/top pin every token to one expert at each end of the id range
# (active_count == 1 edge); n65_top_k1 pins BLOCK_SORT=128 below the
# 256-expert space (expert 255 still sorts above every pad);
# n65_single_k1 runs BLOCK_SORT=128 with pad lanes leaking nowhere into
# the histogram/active list. The largest case stays at BLOCK_SORT=4096
# (n2050_k2 / n3072_k6) because on the 950 the tl.sort lowering overflows
# UB above 4096 elements (507035, "VEC to access UB is out of bounds",
# reproduced with a standalone kernel), so N > 4096 shapes cannot run on
# this backend even though the tiling envelope would accept them.
CASES = {
    "n8_k8": (8, "random", 8),
    "n8_ties_k8": (8, "ties", 8),
    "n8_k2": (8, "random", 2),  # Same route count, different inverse layout.
    "n8_top_k8": (8, "top", 8),
    "n16_k8": (16, "random", 8),
    "n24_ties_k8": (24, "ties", 8),  # Padded sorting network.
    "n32_k8": (32, "random", 8),
    "n32_ties_k8": (32, "ties", 8),
    "n40_k8": (40, "random", 8),  # First top-8 size outside the fast path.
    "n64_k8": (64, "random", 8),
    "n64_expert10_k8": (64, "expert10", 8),
    "n64_ties_k8": (64, "ties", 8),
    "n64_single_k8": (64, "single", 8),
    "n64_top_k8": (64, "top", 8),
    "n960_k8": (960, "random", 8),  # GLM prefill (120 tokens).
    "n962_top_k2": (962, "top", 2),  # Partial SIMD vector, with all routes tied.
    "n2050_k2": (2050, "random", 2),
    "n3072_k6": (3072, "random", 6),
    "single_k2": (512, "single", 2),
    "top_k2": (512, "top", 2),
    "n65_top_k1": (65, "top", 1),
    "n65_single_k1": (65, "single", 1),
}

E_LOCAL = 256  # fixed expert space (AscendC expertStart=0 / expertEnd=256)
HARDWARE = "950"  # pinned hardware profile supplying the UB budget


def _next_pow2(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def _align(value: int, alignment: int) -> int:
    return (int(value) + alignment - 1) // alignment * alignment


def golden_moe_sort(expert_idx_cpu: torch.Tensor):
    """Reference metadata from the sorted expert ids (stable sort).

    Returns the K-major row map, the inclusive token cumsum, the
    active-expert ids, the active count and the workspace laid out per
    the module docstring.
    """
    flat = expert_idx_cpu.flatten()
    n = int(flat.numel())
    top_k = expert_idx_cpu.shape[-1]
    num_tokens = n // top_k
    values, indices = torch.sort(flat, stable=True)
    counts = torch.bincount(flat.long(), minlength=E_LOCAL)
    tokens_count = counts.cumsum(0).to(torch.int64)
    # slot -> src is ``indices``; invert to src -> slot, then scatter into
    # the K-major layout.
    slot_of_src = torch.argsort(indices, stable=True)
    src_rows = torch.arange(n)
    tokens_of_src = src_rows // top_k
    k_of_src = src_rows % top_k
    row_map = torch.empty(n, dtype=torch.int64)
    row_map[k_of_src * num_tokens + tokens_of_src] = slot_of_src
    active_ids = torch.nonzero(counts > 0).flatten().to(torch.int32)
    active_count = int(active_ids.numel())
    align_n = _align(n, 8)
    ws = torch.zeros(align_n * 2 + E_LOCAL + 1, dtype=torch.int32)
    ws[:n] = values
    ws[align_n:align_n + n] = indices.to(torch.int32)
    ws[align_n * 2 + _align(active_count, 4)] = n
    # Routing v3 reads this slot regardless of the active-expert count.
    ws[align_n * 2 + E_LOCAL] = n
    return row_map.to(torch.int32), tokens_count, active_ids, active_count, ws


def validate_expert_idx(value):
    """Reject malformed replay inputs instead of silently casting/reshaping."""
    if not isinstance(value, torch.Tensor):
        raise ValueError("expert_idx file must contain a tensor")
    if value.ndim != 2 or min(value.shape) <= 0:
        raise ValueError("expert_idx must have nonempty [tokens, top_k] shape")
    if value.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert_idx must have int32 or int64 dtype")
    if bool(((value < 0) | (value >= E_LOCAL)).any()):
        raise ValueError("expert_idx IDs must lie in [0, 256)")
    return value.detach().to(device="cpu", dtype=torch.int32).contiguous()


def make_expert_idx(case):
    """Deterministic CPU fixtures, also usable without torch_npu."""
    n, mode, top_k = CASES[case]
    shape = (n // top_k, top_k)
    if mode == "random":
        gen = torch.Generator().manual_seed(7 + n + top_k)
        return torch.randint(0, E_LOCAL, shape, dtype=torch.int32, generator=gen)
    if mode == "expert10":
        # Exactly one route at expert 10: losing it shifts all 246
        # cumulative entries from 10 onward by one. Not a captured GLM input.
        result = torch.full((n,), 255, dtype=torch.int32)
        result[::2] = 0
        result[n // 2] = 10
        return result.reshape(shape)
    if mode == "ties":
        return (
            torch.tensor([255, 10, 0, 10, 255, 1, 10, 0], dtype=torch.int32)
            .repeat(n // 8)
            .reshape(shape)
        )
    return torch.full(shape, 0 if mode == "single" else 255, dtype=torch.int32)


def check_metadata(expert_idx_cpu, workspace, row_map, counts, active):
    """Compare all metadata components, including the raw (pre-Abs) map."""
    row_ref, counts_ref, ids_ref, active_count, ws_ref = golden_moe_sort(expert_idx_cpu)
    n = expert_idx_cpu.numel()
    aligned = _align(n, 8)
    checks = {
        "sorted_expert_ids": (workspace[:n], ws_ref[:n]),
        "forward_rows": (
            workspace[aligned : aligned + n],
            ws_ref[aligned : aligned + n],
        ),
        "cumulative_counts": (counts, counts_ref),
        "raw_k_major_inverse": (row_map, row_ref),
        "active_count": (active[:1], torch.tensor([active_count], dtype=torch.int32)),
        "active_ids": (active[1 : active_count + 1], ids_ref),
        "workspace_padding_and_totals": (workspace, ws_ref),
    }
    failures = []
    for name, (actual, expected) in checks.items():
        try:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        except AssertionError as error:
            failures.append(f"{name}: {error}")
    if failures:
        legacy_slot = aligned * 2 + _align(active_count, 4)
        fixed_slot = aligned * 2 + E_LOCAL
        diagnostics = [
            f"active_count: actual={active[0].item()} expected={active_count}",
            f"active_ids (expected-count slice): "
            f"actual={active[1:active_count + 1].tolist()} expected={ids_ref.tolist()}",
        ]
        for slot in dict.fromkeys((legacy_slot, fixed_slot)):
            diagnostics.append(
                f"workspace[{slot}]: actual={workspace[slot].item()} "
                f"expected={ws_ref[slot].item()}"
            )
        mismatches = torch.nonzero(workspace != ws_ref).flatten()
        diagnostics.append(f"workspace mismatch count: {mismatches.numel()}")
        for slot in mismatches[:16].tolist():
            diagnostics.append(
                f"workspace mismatch [{slot}]: actual={workspace[slot].item()} "
                f"expected={ws_ref[slot].item()}"
            )
        failures.extend(diagnostics)
        raise AssertionError("Routing metadata mismatch:\n" + "\n".join(failures))


def run_case(case, device_id=0, expert_idx_cpu=None, repeat=1):
    import torch_npu  # noqa: F401

    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import (
        HardwareProfile,
        TilingOptions,
    )

    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    expert_idx_cpu = validate_expert_idx(
        make_expert_idx(case) if expert_idx_cpu is None else expert_idx_cpu
    )
    n = expert_idx_cpu.numel()
    top_k = expert_idx_cpu.shape[1]
    expert_idx = expert_idx_cpu.to(device)

    # ios1 doubles as the AscendC workspace: sorted ids | token-major
    # dst->src map | expertTotalCount. Zero-filled so unwritten pad lanes
    # and a missed total-count write cannot alias expected values.
    workspace_size = _align(n, 8) * 2 + E_LOCAL + 1
    sort_expert_and_token_count = torch.zeros(
        workspace_size, dtype=torch.int32, device=device
    )
    source_row_to_dst = torch.full((n,), -1, dtype=torch.int32, device=device)
    expert_tokens_count = torch.zeros(E_LOCAL, dtype=torch.int64, device=device)
    active_experts = torch.full((E_LOCAL + 1,), -1, dtype=torch.int32, device=device)

    builder = ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )
    try:
        op_id = builder.make_moe_sort_expertidx_and_token_count(
            expert_idx, sort_expert_and_token_count, source_row_to_dst,
            expert_tokens_count, active_experts)
        resolved = builder.tiling_table()[op_id]
        decision = builder.tiling_report()[op_id]
        print(f"[AUTO] considered {decision.candidate_count} candidates")
        print(f"[TILING] {resolved.tile_geometry}, tasks={resolved.tilecnt}")

        block_sort = max(_next_pow2(n), 64)
        block_e = _next_pow2(E_LOCAL)
        assert resolved.inner_block == {
            "BLOCK_SORT": block_sort, "BLOCK_E": block_e}
        assert resolved.tile_geometry == {}
        assert resolved.tilecnt == 1
        # Packed runtime tiling state: N, TOP_K, the v1 full-space expert
        # shard [0, 256), then the reserved single-core VBS work split
        # (needCoreNum=1, perCoreElements=N in one loop; the only core
        # doubles as the last core, per AscendC Tinlig4VBSOneCoreCompute).
        assert struct.unpack("<13i", resolved.packed_args) == (
            n, top_k, 0, 256, 1, n, 1, n, n, n, 1, n, n)

        _, op_src = compile_exported(builder)
        short_n = 0
        log_n = 0
        if top_k == 8 and n in (8, 16, 24, 32):
            short_n = n
            log_n = _next_pow2(n).bit_length() - 1
        assert (
            "moe_sort_expertidx_and_token_count_compute(ios, args, tileid, "
            f"tilecnt, BLOCK_SORT={block_sort}, BLOCK_E={block_e}, "
            f"SHORT_N={short_n}, LOG_N={log_n})"
        ) in op_src
        torch.npu.synchronize()
        failed_runs = []
        metadata_start = 2 * _align(n, 8)
        print(
            f"[INIT] workspace[{metadata_start}:] = -1 before every launch", flush=True
        )
        for iteration in range(repeat):
            # Poison the entire allocation to expose missing metadata writes.
            # The generic path does not own the alignment gaps in the workspace.
            sort_expert_and_token_count.fill_(-1)
            sort_expert_and_token_count[n:_align(n, 8)].zero_()
            sort_expert_and_token_count[_align(n, 8) + n:metadata_start].zero_()
            source_row_to_dst.fill_(-1)
            expert_tokens_count.fill_(-1)
            active_experts.fill_(-1)
            torch.npu.synchronize()
            builder.run(device_id=device_id)
            torch.npu.synchronize()
            workspace_cpu = sort_expert_and_token_count.cpu()
            errors = []
            active_cpu = active_experts.cpu()
            try:
                check_metadata(
                    expert_idx_cpu,
                    workspace_cpu,
                    source_row_to_dst.cpu(),
                    expert_tokens_count.cpu(),
                    active_cpu,
                )
                assert not active_cpu[1 + int(active_cpu[0]):].any(), "active expert padding must be zero"
            except AssertionError as error:
                errors.append(str(error))
            if errors:
                failed_runs.append(iteration + 1)
                print(
                    f"[FAIL] {case}: n={n} k={top_k} run={iteration + 1}\n"
                    + "\n".join(errors),
                    flush=True,
                )
                continue
            print(f"[PASS] {case}: n={n} k={top_k} run={iteration + 1} bit-exact")
        if failed_runs:
            raise AssertionError(
                f"{case}: {len(failed_runs)}/{repeat} launches failed; "
                f"failed runs={failed_runs}"
            )
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--expert-idx", help="Replay a saved [tokens, top_k] integer tensor (.pt)"
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of launches per compiled case, resetting outputs",
    )
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error("--repeat must be positive")
    if options.expert_idx:
        value = validate_expert_idx(
            torch.load(options.expert_idx, map_location="cpu", weights_only=True)
        )
        run_case("replay", options.device, value, options.repeat)
        return
    cases = CASES if options.case == "all" else {options.case: CASES[options.case]}
    for name in cases:
        run_case(name, options.device, repeat=options.repeat)


if __name__ == "__main__":
    main()
