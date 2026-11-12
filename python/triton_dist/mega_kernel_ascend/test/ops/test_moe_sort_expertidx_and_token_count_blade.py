# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""moe_sort_expertidx NPU checks: bit-exact against the manual golden.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_sort_expertidx_and_token_count_blade

Golden (stable sort of the flat expert_idx over the fixed 256-expert
tiling space, expertStart=0 / expertEnd=256):
    values, indices = stable_sort(flat expert_idx)
    counts = bincount(flat, minlength=256); tokens_count = counts.cumsum()
    row_map = K-major src->dst slot map (source_row_to_dst)
    ios1 doubles as the AscendC workspace: [0, Align(N,4)) sorted ids,
    [Align(N,4), 2*Align(N,4)) token-major dst->src row map
    (expandDstToSrcRow), then expertTotalCount = N after
    Align(N,4)*2 + Align(activeCount,4) (activeCount = active_experts[0]).

Cases cover a ragged-tail N with random routing over the expert space,
a second runtime TOP_K through the same kernel shape (TOP_K rides
args[1], the AscendC ``k`` tiling field) and the active-count edges
(every token on expert 0 / on expert 255).
"""

import argparse
import os
import struct

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)

# (N, mode, TOP_K); N = tokens * topK rides args[0], TOP_K rides args[1].
# Each case pins one distinct behavior: n2050 exercises every pad lane
# (tl.sort 2050 -> 4096 and the workspace Align(N,4) ragged tail) under
# random full-space routing; n3072 runs a second TOP_K through the same
# BLOCK_SORT=4096 kernel shape (K is runtime args[1], not constexpr);
# single/top pin every token to one expert at each end of the id range
# (active_count == 1 edge); n65_top_k1 pins BLOCK_SORT=128 below the
# 256-expert space (expert 255 still sorts above every pad);
# n65_single_k1 runs BLOCK_SORT=128 with pad lanes leaking nowhere into
# the histogram/active list.
CASES = {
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
    align_n = _align(n, 4)
    ws = torch.zeros(align_n * 2 + _align(E_LOCAL, 4) + 1,
                     dtype=torch.int32)
    ws[:n] = values
    ws[align_n:align_n + n] = indices.to(torch.int32)
    ws[align_n * 2 + _align(active_count, 4)] = n
    return row_map.to(torch.int32), tokens_count, active_ids, active_count, ws


def run_case(case, device_id=0):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    n, mode, top_k = CASES[case]
    assert n % top_k == 0
    num_tokens = n // top_k

    gen = torch.Generator(device=device).manual_seed(7 + n + top_k)
    if mode == "random":
        expert_idx = torch.randint(
            0, E_LOCAL, (num_tokens, top_k), dtype=torch.int32,
            device=device, generator=gen)
    elif mode == "single":
        # Every element routes to expert 0: active_count == 1 edge.
        expert_idx = torch.zeros(
            num_tokens, top_k, dtype=torch.int32, device=device)
    else:  # "top"
        # All elements route to the last expert: the highest legal key in
        # the fp32 negated-descending sort (MIN_FP32 pads still sort last).
        expert_idx = torch.full(
            (num_tokens, top_k), E_LOCAL - 1, dtype=torch.int32,
            device=device)

    # ios1 doubles as the AscendC workspace: sorted ids | token-major
    # dst->src map | expertTotalCount. Zero-filled so unwritten pad lanes
    # and a missed total-count write cannot alias expected values.
    sort_expert_and_token_count = torch.zeros(
        _align(n, 4) * 2 + _align(E_LOCAL, 4) + 1,
        dtype=torch.int32, device=device)
    source_row_to_dst = torch.full(
        (n,), -1, dtype=torch.int32, device=device)
    expert_tokens_count = torch.zeros(
        E_LOCAL, dtype=torch.int64, device=device)
    active_experts = torch.full(
        (E_LOCAL + 1,), -1, dtype=torch.int32, device=device)

    row_map_ref, tokens_count_ref, active_ids_ref, active_count, ws_ref = \
        golden_moe_sort(expert_idx.cpu())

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

        src, op_src = compile_exported(builder)
        assert (
            "moe_sort_expertidx_and_token_count_compute(ios, args, tileid, "
            f"tilecnt, BLOCK_SORT={block_sort}, BLOCK_E={block_e})"
        ) in op_src
        torch.npu.synchronize()
        builder.run(device_id=device_id)
        torch.npu.synchronize()

        # ios1 = the full AscendC layout: sorted ids, token-major dst->src
        # map and expertTotalCount, bit-exact including pad lanes.
        torch.testing.assert_close(
            ws_ref, sort_expert_and_token_count.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(
            row_map_ref, source_row_to_dst.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(
            tokens_count_ref, expert_tokens_count.cpu(), atol=0, rtol=0)
        # Only the written prefix is defined (AscendC DataCopyPad semantics).
        active_got = active_experts.cpu()
        torch.testing.assert_close(
            active_ids_ref, active_got[:active_count + 1][1:], atol=0, rtol=0)
        assert int(active_got[0].item()) == active_count
        print(f"[PASS] {case}: n={n} k={top_k} mode={mode} bit-exact")
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()
    cases = CASES if options.case == "all" else {options.case: CASES[options.case]}
    for name in cases:
        run_case(name, options.device)


if __name__ == "__main__":
    main()
