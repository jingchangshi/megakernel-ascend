# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for moe_gating_topk: codegen
# (ascendc_moe_gating_topk_compute) + MoeGatingTopKRegbaseTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (softmax structure + topk agreement).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_moe_gating_topk

import os
import struct

import torch
import torch_npu

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_moe_gating_topk.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("needCoreNum:i64", "rowCount:i64", "TILE_ROWS:i64", "lastCoreRowCount:i64", "expertCount:i64", "addBias:i64", "k:i64", "kGroup:i64", "groupCount:i64", "perGroupExpertCount:i64", "perGroupExpertCountAlign:i64", "groupSelectMode:i64", "renorm:i64", "normType:i64", "outFlag:i64", "vmsCount:i64", "routedScalingFactor", "eps", "hashFlag:u8", ":pad7"))
    assert spec.contract.packed_size == 144
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_moe_gating_topk_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, E, K = 16, 256, 8
    torch.manual_seed(0)
    x = torch.randn(M, E, dtype=torch.float32, device="npu")
    bias = torch.zeros(E, dtype=torch.float32, device="npu")
    # Vendor harness (moe_gating_topk.cpp) allocates workspace as
    # [row, col] F32 zeros.
    workspace = torch.zeros(M, E, dtype=torch.float32, device="npu")
    y = torch.empty(M, K, dtype=torch.float32, device="npu")
    expert_idx = torch.empty(M, K, dtype=torch.int32, device="npu")
    out = torch.empty(M, E, dtype=torch.float32, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_moe_gating_topk(x, bias, workspace, y, expert_idx,
                                         out, k=K)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == args["needCoreNum"] >= 1
    assert (args["rowCount"], args["expertCount"], args["k"]) == (M, E, K)
    assert len(resolved.packed_args) == 144
    print("[OK] ascendc_moe_gating_topk codegen+tiling_data registered")

    builder.run(device_id=device_id)

    x_golden = x.to(torch.bfloat16).to(torch.float32)
    # Attention: The ascendc-ops IGNORES the tiling's routedScalingFactor and
    # hard-sets the member to 1.0 (moe_gating_topk.h:1421 "GLM applies
    # routedScalingFactor after the routed finalize result has been
    # materialized in BF16. Keep the selected top-k weights unscaled so
    # finalize sees the same weights and rounding boundary as Native").
    # Mirror that with factor 1.0.
    y_ref, idx_ref, _ = torch_npu.npu_moe_gating_top_k(
        x_golden, K, bias=bias, k_group=1, group_count=1,
        group_select_mode=1, renorm=0, norm_type=1, out_flag=False,
        routed_scaling_factor=1.0, eps=1e-20)
    y_ref = y_ref.to(torch.bfloat16).to(torch.float32)
    assert bool((idx_ref.to(torch.int32) == expert_idx).all()), (
        expert_idx, idx_ref)

    torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
    print(f"[PASS] ascendc_moe_gating_topk ({M}x{E}, k={K}, sigmoid)")


if __name__ == "__main__":
    main()
