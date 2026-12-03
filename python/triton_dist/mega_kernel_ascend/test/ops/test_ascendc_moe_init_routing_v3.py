# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for moe_init_routing_v3: codegen
# (ascendc_moe_init_routing_v3_compute) + MoeInitRoutingV3TilingData packing (field-parity against the ext's own
# struct), then NPU checks: BYTE-EXACT against the vendor golden
# (moe_init_routing_v3.cpp goldenMoeGatherMxfp8).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_moe_init_routing_v3

import os
import struct

import numpy as np
import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def _fp8_e4m3_bits(v):
    """
    fp32 -> e4m3fn with round-to-nearest-even,
    [256, 448] encoding normally (0x78..0x7E), saturation only at
    |v| >= 448 (-> 0x7E/0xFE), rounding into the (15,7) NaN slot clamped
    to 448, subnormals flushed to zero below 2^-9.
    """
    bits = np.ascontiguousarray(v, dtype=np.float32).view(np.uint32)
    sign = ((bits >> 31) & 0x01).astype(np.uint8)
    absb = bits & np.uint32(0x7FFFFFFF)
    e = (absb >> 23).astype(np.int32) - 127
    mant = absb & np.uint32(0x7FFFFF)
    te = e + 7

    out = np.zeros(v.shape, dtype=np.uint8)
    nz = absb != 0
    out[~nz] = sign[~nz] << 7
    sat = nz & (te > 15)
    out[sat] = (sign[sat] << 7) | 0x7E

    norm = nz & ~sat & (te > 0)
    m = mant[norm]
    re = te[norm].astype(np.uint32)
    rm = m >> 20
    rb = (m & np.uint32(1 << 19)) != 0
    st = (m & np.uint32((1 << 19) - 1)) != 0
    bump = rb & (st | ((rm & 1) != 0))
    rm = rm + bump
    carry = rm >= 8
    re = re + carry
    rm[carry] = 0
    res = (sign[norm] << 7) | (re << 3) | (rm & 7)
    # Rounding into (exp 15, mant 7) -- the NaN slot -- clamps to 448.
    sat_mask = (re > 15) | ((re == 15) & (rm == 7))
    res[sat_mask] = (sign[norm][sat_mask] << 7) | 0x7E
    out[norm] = res

    sub = nz & ~sat & (te <= 0)
    e_sub = e[sub]
    sh = (14 - e_sub).astype(np.int64)
    fm = mant[sub] | np.uint32(0x800000)
    # fp8 subnormal grid bottom is 2^-9: anything below flushes to zero.
    zero_out = e_sub < -9
    sh_c = np.clip(sh, 1, 25)
    rm = fm >> sh_c
    half = np.left_shift(1, sh_c - 1).astype(np.uint32)
    rb = (fm & half) != 0
    st = (fm & (half - 1)) != 0
    bump = rb & (st | ((rm & 1) != 0))
    rm = rm + bump
    carry = rm >= 8
    re = carry.astype(np.uint32)
    rm[carry] = 0
    res = (sign[sub] << 7) | (re << 3) | (rm & 7)
    res[zero_out] = sign[sub][zero_out] << 7
    out[sub] = res
    return out


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_moe_init_routing_v3.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("x:i64", "rowIdx:i64", "expertIdx:i64", "expandedX:i64", "expandedRowIdx:i64", "expandedExpertIdx:i64", "workspace:i64", "assist:i64", "expertTokensCount:i64", "coreNum:i64", "n:i64", "cols:i64", "k:i64", "expertEnd:i64", "expertStart:i64", "actualExpertNum:i64", "expertNum:i64", "expertTokensNumType:i64", "expertTokensNumFlag:i64", "dropPadMode:i64", "rowIdxType:i64", "quantMode:i64", "isInputScale:i64", "isInputOffset:i64", "gatherFirstFullload:i64", "activeNum:i64", "expertCapacity:i64", "gor_needCoreNum:i64", "gor_perCoreIndicesElements:i64", "gor_lastCoreIndicesElements:i64", "gor_perCoreIndicesLoops:i64", "gor_perCorePerLoopIndicesElements:i64", "gor_perCoreLastLoopIndicesElements:i64", "gor_lastCoreIndicesLoops:i64", "gor_lastCorePerLoopIndicesElements:i64", "gor_lastCoreLastLoopIndicesElements:i64", "gor_colsLoops:i64", "gor_perLoopCols:i64", "gor_lastLoopCols:i64", "gor_activeNum:i64", "gor_xCopyInQueueBufferNum:i64", "gor_useCompactGatherOutDropPad:i64", "tilingkey:i64"))
    assert spec.contract.packed_size == 344
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_moe_init_routing_v3_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    N, K, H, E = 16, 8, 512, 256
    torch.manual_seed(0)
    x = torch.randn(N, H, dtype=torch.bfloat16, device="npu")
    expert_idx = torch.randint(0, E, (N, K), dtype=torch.int32,
                               device="npu")
    total = N * K
    flat = expert_idx.flatten()
    order = torch.argsort(flat.to(torch.int64), stable=True)
    expanded_row_idx = order.to(torch.int32)
    # SCATTER mode (rowIdxType=1, the tiling default): the kernel reads
    # each output row's source from the expandedRowIdx INPUT
    # (srcRow = value // K). The sort_out scratch mirrors the vendor
    # harness: zero-filled; the perm segment at the 8-aligned row
    # boundary is the GATHER-mode path (unused in SCATTER, harness fills
    # it anyway); and the MANDATORY expertTotalCount at
    # 2*Align(total,4)+Align(E,4) -- the kernel reads GetValue(0) there,
    # and garbage truncates the gather.
    aligned_rows = (total + 7) // 8 * 8
    sort_out = torch.zeros(
        2 * aligned_rows + (E + 7) // 8 * 8 + 1,
        dtype=torch.int32, device="npu")
    sort_out[aligned_rows:aligned_rows + total] = expanded_row_idx
    sort_out[2 * ((total + 3) // 4 * 4) + (E + 3) // 4 * 4] = total
    expanded_x = torch.empty(total, H, dtype=torch.float8_e4m3fn,
                             device="npu")
    expanded_scale = torch.empty(total, (H + 63) // 64, 2,
                                 dtype=torch.float8_e8m0fnu, device="npu")

    builder = ModelBuilder()
    builder.make_ascendc_moe_init_routing_v3(
        x, expert_idx, expanded_row_idx, sort_out, expanded_x,
        expanded_scale, E)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == args["gor_needCoreNum"] >= 1
    assert (args["n"], args["cols"], args["k"]) == (N, H, K)
    assert args["quantMode"] == 3  # MXFP8 E4M3FN
    assert len(resolved.packed_args) == 344
    print("[OK] ascendc_moe_init_routing_v3 codegen+tiling_data registered")

    builder.run(device_id=device_id)

    # SCATTER mode: expanded row i gathers x[order[i] // K]. Per 32-block:
    # amax = max BF16 EXPONENT FIELD (not abs value); scale byte =
    # expBits - 8, or 0 when expBits <= 8 or the block is all zero;
    # invScale = bf16 bits (0x00FE - byte) << 7; the product rounds
    # through bf16; the fp8 cast is RTE with the exp-15 binade saturated
    # to 0x7E. Compare RAW BYTES of y and the scale.
    src_rows = (order // K).cpu().numpy()
    xu = x.cpu().view(torch.uint16).numpy().astype(np.uint32)
    nb = H // 32
    expf = (xu[src_rows] & np.uint32(0x7F80))
    amax = expf.reshape(total, nb, 32).max(axis=2)          # [total, nb]
    exp_bits = (amax >> 7).astype(np.int32)
    byte = np.where(amax == 0, 0,
                    np.where(exp_bits <= 8, 0, exp_bits - 8)).astype(np.uint8)
    inv_bits = ((np.uint32(0x00FE) - byte.astype(np.uint32))
                << 7).astype(np.uint16)
    inv = (inv_bits.astype(np.uint32) << 16).view(np.float32)
    xf = x.cpu().float().numpy()[src_rows]                   # [total, H]
    prod = xf * np.repeat(inv, 32, axis=1)
    prod_bf16 = torch.from_numpy(prod).to(torch.bfloat16).float().numpy()
    y_ref = _fp8_e4m3_bits(prod_bf16)

    y_got = expanded_x.cpu().view(torch.uint8).numpy().reshape(total, H)
    bad_y = y_got != y_ref
    assert not bad_y.any(), (
        int(bad_y.sum()), np.flatnonzero(bad_y.flatten())[:8].tolist(),
        y_got.flatten()[bad_y.flatten()][:4].tolist(),
        y_ref.flatten()[bad_y.flatten()][:4].tolist())
    sc_got = (expanded_scale.cpu().view(torch.uint8).numpy()
              .reshape(total, nb))
    bad_s = sc_got != byte
    assert not bad_s.any(), (
        int(bad_s.sum()), np.flatnonzero(bad_s.flatten())[:8].tolist(),
        sc_got.flatten()[bad_s.flatten()][:4].tolist(),
        byte.flatten()[bad_s.flatten()][:4].tolist())
    print(f"[PASS] ascendc_moe_init_routing_v3 "
          f"({total}x{H} byte-exact expand+quant)")


if __name__ == "__main__":
    main()
