# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for moe_finalize_routing_v2: codegen
# (ascendc_moe_finalize_routing_v2_compute) + MoeFinalizeRoutingV2TilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (tolerant vs scaled gather+skip reference).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_moe_finalize_routing_v2

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_moe_finalize_routing_v2.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("totalCoreNum:i64", "usedCoreNum:i64", "skip2IsNull:i64", "biasRowNum:i64", "totalRowNum:i64", "H:i64", "normalH:i64", "unnormalH:i64", "hSliceNum:i64", "normalK:i64", "unnormalK:i64", "kSliceNum:i64", "K:i64", "TILE_ROWS:i64", "normalCoreLoopNum:i64", "normalCoreHandleNumPerLoop:i64", "normalCoreHandleNumTailLoop:i64", "tailCoreHandleNum:i64", "tailCoreLoopNum:i64", "tailCoreHandleNumPerLoop:i64", "tailCoreHandleNumTailLoop:i64", "tilingKey:i64", "skip1IsNull:i64", "dropPadMode:i64", "scalesIsNull:i64", "workSpaceSize:i64", "nHParallelMode:i64", "scalesDataType:i64", "roundRoutedBeforeSkip:i64"))
    assert spec.contract.packed_size == 232
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_moe_finalize_routing_v2_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    # Mirror the vendor harness configuration EXACTLY (moe_finalize_
    # routing_v2.cpp, A5 branch): numTokens=8 (deliberately fewer than AI
    # cores so the N x H parallel "generic BF16 CutH" path is selected),
    # k=8, hiddenSize=6144, numExperts=4, bf16 skips, [E, H] bf16 bias,
    # fp32 scales, 16 MiB int32 userWS, and the harness's identity-style
    # K-major row map (rowIdx[k*N + t] = t*K + k). Other shapes dispatch
    # to different tilingKey variants with different semantics.
    N, K, H, E = 8, 8, 6144, 4
    torch.manual_seed(0)
    total = N * K
    x = torch.randn(total, H, dtype=torch.bfloat16, device="npu")
    row_idx = torch.arange(total, dtype=torch.int32,
                           device="npu").view(N, K).t().contiguous().flatten()
    skip1 = torch.randn(N, H, dtype=torch.bfloat16, device="npu")
    skip2 = torch.randn(N, H, dtype=torch.bfloat16, device="npu")
    bias = torch.randn(E, H, dtype=torch.bfloat16, device="npu")
    scales = torch.rand(N, K, dtype=torch.float32, device="npu") + 0.5
    expert_idx = torch.randint(0, E, (N, K), dtype=torch.int32,
                               device="npu")
    user_ws = torch.zeros(16 * 1024 * 1024 // 4, dtype=torch.int32,
                          device="npu")
    y = torch.empty(N, H, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_moe_finalize_routing_v2(
        x, row_idx, skip1, skip2, bias, scales, expert_idx, user_ws, y,
        skip2_is_null=1, bias_is_null=1)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == args["usedCoreNum"] >= 1
    assert (args["totalRowNum"], args["H"], args["K"]) == (N, H, K)
    assert args["skip2IsNull"] == 1
    assert args["skip1IsNull"] == 0 and args["scalesIsNull"] == 0
    assert len(resolved.packed_args) == 232
    print("[OK] ascendc_moe_finalize_routing_v2 codegen+tiling_data")

    builder.run(device_id=device_id)
    # Vendor reference (moe_finalize_routing_v2.cpp, A5): y = bf16(
    # skip1.float() + sum_k scales[t, k] * x[rowIdx[k*N + t]].float() ),
    # fp32 accumulate, final round to bf16, tolerance rtol=atol=1e-2.
    # Verified in the ACTUAL running variant (tilingKey 20033 =
    # BF16_CUTH_V2_WITHOUT_BIAS, moe_finalize_routing_v2_bf16_cuth.h:381):
    # dropPadMode 0/1 -> row map addressed K-major in BOTH ping-pong
    # branches.
    rows = row_idx.to(torch.int64).view(K, N).t()
    acc = torch.zeros(N, H, dtype=torch.float32, device="npu")
    for k in range(K):
        acc += scales[:, k:k + 1] * x[rows[:, k]].float()
    ref = (skip1.float() + acc).to(torch.bfloat16)
    diff = (ref.float() - y.float()).abs()
    bad = diff > (1e-2 + 1e-2 * ref.float().abs())
    if bad.any():
        # Error-pattern diagnostics: per-token and per-H-segment counts
        # (tiling: hSliceNum=7 -> 7 x normalH + unnormalH tail) localize
        # a wrong region in one run.
        seg = [0, 816, 1632, 2448, 3264, 4080, 4896, 5712, 6144]
        segs = [f"{seg[i]}:{seg[i+1]}:{int(bad[:, seg[i]:seg[i+1]].sum())}"
                for i in range(len(seg) - 1)]
        worst = diff.flatten().topk(8)
        widx = worst.indices.tolist()
        print(f"[DIAG] bad {int(bad.sum())}/{bad.numel()}, "
              f"per-token {bad.sum(-1).tolist()}")
        print(f"[DIAG] bad by H segment {segs}")
        print(f"[DIAG] worst {worst.values.tolist()} at {widx} "
              f"ref {[ref.flatten()[i].item() for i in widx]} "
              f"got {[y.flatten()[i].item() for i in widx]}")
    assert not bad.any(), f"max abs diff {diff.max().item()}"
    print(f"[PASS] ascendc_moe_finalize_routing_v2 ({N}x{H}, k={K})")


if __name__ == "__main__":
    main()
