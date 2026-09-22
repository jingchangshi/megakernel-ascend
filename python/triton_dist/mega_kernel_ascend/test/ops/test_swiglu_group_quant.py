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

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N = 16, 256            # x [M, 2*N]; y / y_origin [M, N]
G = (N + 31) // 32
TILE_ROWS, BLOCK_N = 8, 256
TILECNT = (M + TILE_ROWS - 1) // TILE_ROWS
DEVICE_ID = int(os.environ.get("SWIGLU_TEST_DEVICE", "0"))


def swiglu_group_quant_ref(x, weight=None, clamp_limit=0.0):
    """CPU reference: (y fp8e4m3, y_scale uint8 E8M0 bits, y_origin bf16)."""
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
    pad = groups * 32
    padded = torch.zeros(rows, pad)
    padded[:, :half] = y32
    amax = padded.abs().view(rows, groups, 32).amax(-1)
    sf = torch.clamp(amax, min=1e-4) * (1.0 / 448.0)
    sfb = sf.contiguous().view(torch.int32)
    e8m0 = (((sfb >> 23) & 0xFF)
            + ((sfb & 0x7FFFFF) != 0).to(torch.int32)).to(torch.uint8)
    inv = torch.exp2((127 - e8m0.to(torch.int32)).to(torch.float32))
    yq = padded.view(rows, groups, 32) * inv[:, :, None]
    y8 = yq.view(rows, pad)[:, :half].to(torch.float8_e4m3fn)
    origin = y32.to(torch.bfloat16)
    return y8, e8m0, origin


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
    s_k = y_scale.cpu().to(torch.int32)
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
    groups = s_k.shape[1]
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
    y_scale = torch.empty(rows, groups, dtype=torch.uint8, device="npu")
    y_origin = torch.empty(rows, half, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_swiglu_group_quant(
        x, y, y_scale, y_origin, weight=weight, clamp_limit=clamp_limit,
        TILE_ROWS=make_kw.pop("TILE_ROWS", TILE_ROWS),
        BLOCK_N=make_kw.pop("BLOCK_N", BLOCK_N), **make_kw)
    src = builder.compile()
    resolved = builder.tiling_table()[0]
    print(f"[{tag}] inner_block={dict(resolved.inner_block)} "
          f"tile_geometry={dict(resolved.tile_geometry)} "
          f"tilecnt={resolved.tilecnt} "
          f"packed={struct.unpack('<3i', resolved.packed_args)}")
    builder.run(device_id=DEVICE_ID)

    ref = swiglu_group_quant_ref(x, weight=weight, clamp_limit=clamp_limit)
    check_outputs(tag, y, y_scale, y_origin, ref)
    print(f"[OK] {tag}")
    return src


def case_basic():
    torch.npu.set_device(DEVICE_ID)

    # The C++ example configuration (no weight, no clamp).
    x = torch.randn(M, 2 * N, dtype=torch.bfloat16, device="npu")
    src = run_case("basic", x, TILE_ROWS=TILE_ROWS, BLOCK_N=BLOCK_N)
    assert ("swiglu_group_quant_compute(ios, args, tileid, tilecnt, "
            "BLOCK_M=8, BLOCK_N=256, CLAMP_LIMIT=0.0, HAS_CLAMP=0, "
            "HAS_WEIGHT=0, WRITE_ORIGIN=1)") in src
    assert "if op_id == 0:" in src
    builder = ModelBuilder()
    builder.make_swiglu_group_quant(
        x, torch.empty(M, N, dtype=torch.float8_e4m3fn, device="npu"),
        torch.empty(M, G, dtype=torch.uint8, device="npu"),
        torch.empty(M, N, dtype=torch.bfloat16, device="npu"),
        TILE_ROWS=TILE_ROWS, BLOCK_N=BLOCK_N)
    resolved = builder.tiling_table()[0]
    assert resolved.inner_block == {"BLOCK_M": 8, "BLOCK_N": BLOCK_N}
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    assert struct.unpack("<3i", resolved.packed_args) == (M, N, TILE_ROWS)


def case_weight_clamp():
    torch.npu.set_device(DEVICE_ID)

    # Per-row weight + clamp (HAS_WEIGHT=1 / HAS_CLAMP=1 codegen).
    x2 = torch.randn(M, 2 * N, dtype=torch.bfloat16, device="npu") * 3.0
    weight = torch.rand(M, dtype=torch.float32, device="npu") + 0.5
    src2 = run_case("weight+clamp", x2, weight=weight, clamp_limit=7.5,
                    TILE_ROWS=TILE_ROWS, BLOCK_N=BLOCK_N)
    assert ("swiglu_group_quant_compute(ios, args, tileid, tilecnt, "
            "BLOCK_M=8, BLOCK_N=256, CLAMP_LIMIT=7.5, HAS_CLAMP=1, "
            "HAS_WEIGHT=1, WRITE_ORIGIN=1)") in src2


def case_unaligned():
    torch.npu.set_device(DEVICE_ID)

    # Unaligned shape exercising masking (N not a multiple of 32,
    # M not a multiple of TILE_ROWS).
    m3, n3 = 5, 100
    x3 = torch.randn(m3, 2 * n3, dtype=torch.bfloat16, device="npu")
    run_case("unaligned", x3, TILE_ROWS=8, BLOCK_N=256)


CASES = {
    "basic": case_basic,
    "weight_clamp": case_weight_clamp,
    "unaligned": case_unaligned,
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
