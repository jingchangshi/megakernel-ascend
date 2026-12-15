# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_swiglu_group_quant -> static tiling -> codegen.
# Tensors are auto-declared by ModelBuilder; no declare_tensor needed.
# The bit-level quantization algorithms are covered by
# test_swiglu_group_quant_bits.py (no NPU required); this test checks the
# registered op end to end on the NPU against a torch reference.
#
# Each case runs in its OWN subprocess: the blade driver's device context is
# process-static and only valid for the first aclrt launch (launch() ends with
# aclrtResetDevice while mega_init_device keeps env.inited), so a second
# builder.run() in the same process would bind stale io pointers.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_group_quant
# Card select: SWIGLU_TEST_DEVICE=<id>  (default 0)

import os
import struct
import subprocess
import sys

import torch

from triton_dist.mega_kernel_ascend.kernels.swiglu_group_quant import (
    column_pass,
)
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N = 16, 256            # x [M, 2*N]; y / y_origin [M, N]
G = (N + 31) // 32
DEVICE_ID = int(os.environ.get("SWIGLU_TEST_DEVICE", "0"))


def expected_call(resolved, *, clamp_limit=0.0, has_clamp=0, has_weight=0,
                  has_groups=0, write_origin=1):
    """The codegen line for a resolved tiling (block + column pass)."""
    block = resolved.inner_block
    cols = int(resolved.runtime.args["N"])
    full, tail = column_pass(cols, int(block["BLOCK_N"]))
    return (
        "swiglu_group_quant_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={block['BLOCK_M']}, BLOCK_N={block['BLOCK_N']}, "
        f"N_FULL={full}, BLOCK_N_TAIL={tail}, "
        f"CLAMP_LIMIT={clamp_limit!r}, HAS_CLAMP={has_clamp}, "
        f"HAS_WEIGHT={has_weight}, WRITE_ORIGIN={write_origin}, "
        f"HAS_GROUPS={has_groups}, N_COLS={cols})")


def swiglu_group_quant_ref(x, weight=None, clamp_limit=0.0):
    """CPU reference: (y fp8e4m3, y_scale uint8 E8M0 bits, y_origin bf16).

    The reference keeps y_scale as uint8 bytes; the kernel-side tensor uses
    the float8_e8m0fnu dtype and is byte-viewed before comparison.
    """
    rows, half = x.shape[0], x.shape[1] // 2
    groups = (half + 31) // 32
    xf = x.float().cpu()
    gate, up = xf[:, :half], xf[:, half:]
    if clamp_limit != 0.0:
        gate = torch.minimum(gate, torch.full_like(gate, clamp_limit))
        up = up.clamp(-clamp_limit, clamp_limit)
    y32 = gate * torch.sigmoid(gate) * up
    if weight is not None:
        y32 = y32 * weight.float().cpu()[:, None]
    # Round to bf16 first, then quantize from the bf16 value via the
    # max bf16 exponent field per 32-element group.
    value = y32.to(torch.bfloat16)
    pad = groups * 32
    padded = torch.zeros(rows, pad, dtype=torch.bfloat16)
    padded[:, :half] = value
    vbits = padded.view(torch.uint16).to(torch.int32)
    exp_max = ((vbits >> 7) & 255).view(rows, groups, 32).amax(-1)
    scale = torch.where(exp_max == 255, 255,
                        torch.clamp(exp_max - 8, min=0)).to(torch.uint8)
    scale_i = scale.to(torch.int32)
    inverse_bits = torch.where(
        exp_max == 0, 0,
        torch.where(exp_max == 255, 0x7FC00000, (254 - scale_i) << 23))
    inverse = inverse_bits.contiguous().view(torch.float32)
    scaled = (padded.view(rows, groups, 32).float()
              * inverse[:, :, None]).to(torch.bfloat16).float()
    clipped = torch.where(scaled.isnan(), scaled,
                          scaled.clamp(-448.0, 448.0))
    y8 = clipped.view(rows, pad)[:, :half].to(torch.float8_e4m3fn)
    origin = value
    return y8, scale, origin


def check_outputs(tag, y, y_scale, y_origin, ref):
    """Compare against the torch reference.

    The kernel's tl.exp and torch's sigmoid differ by ulps, so scale bytes are
    allowed to differ by one (a boundary flip) and y is compared dequantized.
    """
    ref_y8, ref_scale, ref_origin = ref
    # Diagnostic 1: origin first -- if origin matches, the swiglu/clamp/weight
    # path produced the right y and the fault is in amax/E8M0 only.
    org_diff = (ref_origin.float() - y_origin.cpu().float()).abs().max()
    print(f"[diag:{tag}] y_origin max abs diff = {float(org_diff)}")
    s_k = (y_scale.cpu().contiguous().view(torch.uint8)
           if y_scale.dtype != torch.uint8 else y_scale.cpu()).to(torch.int32)
    s_r = ref_scale.to(torch.int32)
    scale_gap = int((s_k - s_r).abs().max())
    if scale_gap > 1:
        print(f"[diag:{tag}] scale gap = {scale_gap}")
        print(f"[diag:{tag}] kernel  scale bytes:\n{s_k}")
        print(f"[diag:{tag}] reference scale bytes:\n{s_r}")
        bad = (s_k - s_r).abs()
        idx = (bad == bad.max()).nonzero()[:4]
        for r, g in idx.tolist():
            row = r
            gcols = slice(g * 32, min(g * 32 + 32, y.shape[1]))
            yk = y.cpu().to(torch.float32)[row, gcols]
            yr = ref_origin.float()[row, gcols]
            print(f"[diag:{tag}] worst (row={r}, group={g}): "
                  f"k_scale={int(s_k[r, g])} r_scale={int(s_r[r, g])}, "
                  f"|y_k|max={float(yk.abs().max())} "
                  f"|y_ref|max={float(yr.abs().max())}")
    assert scale_gap <= 1, f"{tag}: scale byte gap {scale_gap}"
    per_elem_k = torch.exp2((s_k - 127).to(torch.float32))
    per_elem_r = torch.exp2((s_r - 127).to(torch.float32))
    dec_k = y.cpu().to(torch.float32) * per_elem_k.repeat_interleave(32, 1)[:, :y.shape[1]]
    dec_r = ref_y8.to(torch.float32) * per_elem_r.repeat_interleave(32, 1)[:, :y.shape[1]]
    torch.testing.assert_close(dec_r, dec_k, rtol=0.15, atol=1e-2,
                               msg=f"{tag}: dequantized y mismatch")
    torch.testing.assert_close(ref_origin.float(), y_origin.cpu().float(),
                               rtol=1e-2, atol=1e-2,
                               msg=f"{tag}: y_origin mismatch")


def run_case(tag, x, weight=None, clamp_limit=0.0, **make_kw):
    rows, two_n = x.shape
    half = two_n // 2
    groups = (half + 31) // 32
    y = torch.empty(rows, half, dtype=torch.float8_e4m3fn, device="npu")
    y_scale = torch.empty(rows, groups, dtype=torch.float8_e8m0fnu,
                          device="npu")
    y_origin = torch.empty(rows, half, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_swiglu_group_quant(
        x, y, y_scale, y_origin, weight=weight, clamp_limit=clamp_limit,
        **make_kw)
    src, op_src = compile_exported(builder)
    resolved = builder.tiling_table()[0]
    print(f"[{tag}] inner_block={dict(resolved.inner_block)} "
          f"tile_geometry={dict(resolved.tile_geometry)} "
          f"tilecnt={resolved.tilecnt} "
          f"packed={struct.unpack('<3i', resolved.packed_args)}")
    builder.run(device_id=DEVICE_ID)

    ref = swiglu_group_quant_ref(x, weight=weight, clamp_limit=clamp_limit)
    check_outputs(tag, y, y_scale, y_origin, ref)
    print(f"[OK] {tag}")
    return src, op_src, resolved


def case_basic():
    torch.npu.set_device(DEVICE_ID)

    # The C++ example configuration (no weight, no clamp).
    x = torch.randn(M, 2 * N, dtype=torch.bfloat16, device="npu")
    src, op_src, resolved = run_case("basic", x)
    assert expected_call(resolved) in op_src
    assert "if dispatch_type == 0:" in src
    tile_rows = int(resolved.tile_geometry["TILE_ROWS"])
    block_m = int(resolved.inner_block["BLOCK_M"])
    assert tile_rows % block_m == 0, (tile_rows, block_m)
    assert resolved.tilecnt == (M + tile_rows - 1) // tile_rows
    assert struct.unpack("<3i", resolved.packed_args) == (M, N, tile_rows)


def case_weight_clamp():
    torch.npu.set_device(DEVICE_ID)

    # Per-row weight + clamp (HAS_WEIGHT=1 / HAS_CLAMP=1 codegen).
    x2 = torch.randn(M, 2 * N, dtype=torch.bfloat16, device="npu") * 3.0
    weight = torch.rand(M, dtype=torch.float32, device="npu") + 0.5
    _, op_src, resolved = run_case(
        "weight+clamp",
        x2,
        weight=weight,
        clamp_limit=7.5,
    )
    assert expected_call(
        resolved, clamp_limit=7.5, has_clamp=1, has_weight=1) in op_src


def case_unaligned():
    torch.npu.set_device(DEVICE_ID)

    # Unaligned shape exercising masking (N not a multiple of 32,
    # M below the compiled row block).
    m3, n3 = 5, 100
    x3 = torch.randn(m3, 2 * n3, dtype=torch.bfloat16, device="npu")
    run_case("unaligned", x3)


def check_grouped_payload(cols):
    torch.npu.set_device(DEVICE_ID)
    rows = 6
    gate = torch.ones((rows, cols), dtype=torch.bfloat16, device="npu")
    up = torch.empty_like(gate)
    up[:, 0::2] = 2.625
    up[:, 1::2] = -2.625
    # One non-finite value should zero all 32 payload bytes in its group.
    up[:, 0] = float("nan")
    up[:, 32] = float("inf")
    x = torch.cat((gate, up), dim=1)
    group = torch.tensor([rows], dtype=torch.int64, device="npu")
    depend = torch.ones_like(group)
    ready = torch.empty_like(group)
    y = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device="npu")
    scale = torch.empty((rows, cols // 64, 2), dtype=torch.uint8, device="npu")
    origin = torch.empty_like(gate)

    builder = ModelBuilder()
    try:
        builder.make_swiglu_group_quant(
            x, y, scale, origin, group_list=group, expert_depend=depend, expert=ready)
        compile_exported(builder)
        builder.run(device_id=DEVICE_ID)
        # The BF16 origin is +/-1.921875, so scale byte 119 maps it to
        # +/-492 before the E4M3 conversion. Both signs must saturate.
        bits = y.view(torch.uint8).cpu()
        scale_bytes = scale.cpu().reshape(rows, cols // 32)
        assert (bits[:, :64] == 0x00).all()
        assert (scale_bytes[:, :2] == 255).all()
        assert (bits[:, 64::2] == 0x7E).all()
        assert (bits[:, 65::2] == 0xFE).all()
        assert (scale_bytes[:, 2:] == 119).all()
        origin_cpu = origin.cpu().float()
        assert origin_cpu[:, 0].isnan().all()
        assert origin_cpu[:, 32].isposinf().all()
    finally:
        builder.finalize()


def case_grouped_saturation():
    check_grouped_payload(2048)  # SIMD on Ascend 950.


def case_grouped_scalar_payload():
    check_grouped_payload(256)  # Below the 512-column SIMD threshold.


CASES = {
    "basic": case_basic,
    "weight_clamp": case_weight_clamp,
    "unaligned": case_unaligned,
    "grouped_saturation": case_grouped_saturation,
    "grouped_scalar_payload": case_grouped_scalar_payload,
}


def main():
    argv = sys.argv[1:]
    if len(argv) == 2 and argv[0] == "--case":
        os.environ["TRITON_MEGAKERNEL"] = "1"
        CASES[argv[1]]()
        return
    if argv:
        raise SystemExit(f"unknown arguments: {argv}; "
                         f"use [--case {'|'.join(CASES)}]")
    failed = []
    for name, case_fn in CASES.items():
        print(f"\n=== [case {name}] fresh subprocess "
              f"({case_fn.__name__}) ===")
        result = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--case", name])
        if result.returncode != 0:
            failed.append(name)
            print(f"[FAIL] {name} (exit {result.returncode})")
        else:
            print(f"[PASS] {name}")
    if failed:
        raise SystemExit(f"FAILED cases: {failed}")
    print(f"\n[OK] megakernel swiglu_group_quant passed all "
          f"{len(CASES)} cases ({M}x{2 * N} bf16, mx group quant e4m3/e8m0, "
          f"device {DEVICE_ID})")


if __name__ == "__main__":
    main()
