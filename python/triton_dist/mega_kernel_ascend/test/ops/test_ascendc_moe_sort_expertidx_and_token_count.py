# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for moe_sort_expertidx_and_token_count: codegen
# (ascendc_moe_sort_expertidx_and_token_count_compute) + MoeSortExpertIdxAndTokenCountTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (stable expert sort + per-expert counts).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_moe_sort_expertidx_and_token_count

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_moe_sort_expertidx_and_token_count.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("x:i64", "rowIdx:i64", "expertIdx:i64", "expandedX:i64", "expandedRowIdx:i64", "expandedExpertIdx:i64", "workspace:i64", "assist:i64", "expertTokensCount:i64", "coreNum:i64", "n:i64", "cols:i64", "k:i64", "expertEnd:i64", "expertStart:i64", "actualExpertNum:i64", "expertNum:i64", "expertTokensNumType:i64", "expertTokensNumFlag:i64", "dropPadMode:i64", "rowIdxType:i64", "quantMode:i64", "isInputScale:i64", "isInputOffset:i64", "gatherFirstFullload:i64", "TILE_ROWS:i64", "expertCapacity:i64", "vbs_needCoreNum:i64", "vbs_perCoreElements:i64", "vbs_perCoreLoops:i64", "vbs_perCorePerLoopElements:i64", "vbs_perCoreLastLoopElements:i64", "vbs_lastCoreElements:i64", "vbs_lastCoreLoops:i64", "vbs_lastCorePerLoopElements:i64", "vbs_lastCoreLastLoopElements:i64", "vbs_oneLoopMaxElements:i64", "vms_needCoreNum:i64", "sortOut_oneLoopMaxElements:i64", "etc_needCoreNum:i64", "etc_perCoreElements:i64", "etc_lastCoreElements:i64", "etc_perCoreLoops:i64", "etc_perCorePerLoopElements:i64", "etc_perCoreLastLoopElements:i64", "etc_lastCoreLoops:i64", "etc_lastCorePerLoopElements:i64", "etc_lastCoreLastLoopElements:i64", "tilingkey:i64", "enableMoeSortHistogram:i64", "enableMoeSortVecCumsum:i64"))
    assert spec.contract.packed_size == 408
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_moe_sort_expertidx_and_token_count_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    N, K, E = 16, 8, 256
    torch.manual_seed(0)
    expert_idx = torch.randint(0, E, (N, K), dtype=torch.int32,
                               device="npu")
    total = N * K
    sort_out = torch.empty((total + 7) // 8 * 8 * 2 + (E + 7) // 8 * 8 + 1,
                           dtype=torch.int32, device="npu")
    expanded_row_idx = torch.empty(total, dtype=torch.int32, device="npu")
    counts = torch.empty(E, dtype=torch.int64, device="npu")
    active_experts = torch.empty(E + 1, dtype=torch.int32, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_moe_sort_expertidx_and_token_count(
        expert_idx, sort_out, expanded_row_idx, counts, active_experts)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == 1  # vendor coreNum is forced to 1
    assert (args["n"], args["k"], args["expertNum"]) == (N, K, E)
    assert len(resolved.packed_args) == 408
    print("[OK] ascendc_moe_sort codegen+tiling_data registered")

    builder.run(device_id=device_id)
    # Vendor moe_sort_one_core.h: ascending sort by expert (negate +
    # descending hardware sort). The public expandedRowIdx output is the
    # INVERSE permutation in K-major order (expanded_row_idx[k*N + t] =
    # sorted position of pair (t, k)); the FORWARD permutation (dst -> src)
    # lands in sort_out's second segment and drives init-routing's gather.
    # Validate against the vendor's own permutation so the check does not
    # depend on hardware tie-order within equal experts.
    flat = expert_idx.flatten().to(torch.int64)
    aligned_rows = (total + 7) // 8 * 8
    sorted_experts = sort_out[:total].to(torch.int64)
    # perm segment starts at the 8-aligned row boundary (vendor harness)
    perm = sort_out[aligned_rows:aligned_rows + total].to(torch.int64)  # perm[dst] = src
    assert bool((sorted_experts == flat[perm]).all())
    assert bool((sorted_experts.sort().values == flat.sort().values).all())
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(total, device=perm.device)
    ref_row_idx = inv.view(N, K).t().contiguous().flatten()  # [k*N + t]
    assert bool((expanded_row_idx.to(torch.int64) == ref_row_idx).all()), (
        expanded_row_idx[:16], ref_row_idx[:16])
    # Attention: The count output is ALWAYS the inclusive cumsum over 
    # expert ids -- this is the group_list the grouped
    # matmul consumes. activeExperts = [active_count, ascending active
    # expert ids...].
    ref_counts = torch.bincount(flat, minlength=E).to(torch.int64)
    ref_cumsum = torch.cumsum(ref_counts, 0)
    assert bool((counts == ref_cumsum).all()), (counts[:8], ref_cumsum[:8])
    ref_active = torch.nonzero(ref_counts > 0).flatten()
    assert int(active_experts[0]) == ref_active.numel(), (
        active_experts[:4], ref_active.numel())
    assert bool((active_experts[1:ref_active.numel() + 1].to(torch.int64)
                 == ref_active).all()), (active_experts[:8], ref_active[:8])
    print(f"[PASS] ascendc_moe_sort ({N}x{K} over {E} experts)")


if __name__ == "__main__":
    main()
