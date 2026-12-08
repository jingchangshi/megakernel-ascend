# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""dynamic_mx_quant NPU checks: bit-exact against the manual golden.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_dynamic_mx_quant_blade

Golden for the repository AscendC tiled operator (scaleAlg=0, FP8_E4M3FN):
    per 32-element block:  amax = max(|x|)
    finite groups with normal amax: shared_exp = max(-127, floor(log2(amax)) - 8)
    scale byte = shared_exp + 127; y = saturating cast_fp8_e4m3(x / 2^shared_exp)
    zero or subnormal amax: scale byte 0 and signed FP8 zeros
    NaN/Inf in the group: scale byte 255 and FP8 NaNs

Cases n* exercise the 2D op (scale [M, S, 2]); e3d exercises the 3D op with
its [E, M, S, 2] E8M0 pair-packed scale layout (one coarse tile per expert
by default).
"""

import argparse
import os

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

from triton_dist.mega_kernel_ascend.kernels.ascendc.ops import ascendc_dynamic_mx_quant_compute

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)

# Shapes cover row and expert tiling, partial MX groups and UB chunk boundaries.
CASES = {
    "n2048": (69, 2048),
    "n6144": (69, 6144),
    "n1536": (69, 1536),
    "n320": (69, 320),
    "n68": (69, 68),
    "e3d": (69, 1, 6144),
    "e3d_tail": (3, 5, 257),
    "special": (3, 257),
    "bf16_exp_boundary": (8, 320),
    "register_tail": (2, 1025),
    "ub_tail": (3, 32769),
    "ub_aligned": (2, 32832),
}

EMAX = 8.0          # FP8_E4M3FN max-normal exponent
FP8_MAX = 448.0     # FP8_E4M3FN max finite value


def golden_dynamic_mx_quant(x_cpu: torch.Tensor):
    """Golden on the flattened [rows, K] view: y bits + per-row scale bytes.

    Any K: the tail 32-block may be partial (zero-filled lanes do not
    change amax) and an odd block count appends one 0 pad byte to the
    pair-packed scale row, matching the kernel.
    """
    m, n = x_cpu.shape
    nb = (n + 31) // 32
    padded = torch.zeros(m, nb * 32, dtype=torch.float32)
    padded[:, :n] = x_cpu.to(torch.float32)
    blocks = padded.view(m, nb, 32)
    amax = blocks.abs().amax(-1)
    invalid = ~amax.isfinite()
    zero_exp = amax < torch.finfo(torch.bfloat16).tiny
    # frexp returns exponent+1. BF16 exponent-zero groups use a zero multiplier.
    _, exponent = torch.frexp(torch.where(invalid, 0.0, amax))
    shared_exp = (exponent - 1 - int(EMAX)).clamp_min(-127)
    recip = torch.ldexp(torch.ones_like(amax), -shared_exp)
    recip = torch.where(zero_exp, 0.0, torch.where(invalid, torch.nan, recip))
    y = (blocks * recip.unsqueeze(-1)).to(torch.bfloat16).float().clamp(-FP8_MAX, FP8_MAX)
    # Flatten blocks to [m, nb*32] first, then drop the tail padding lanes;
    # slicing dim 1 (nb) instead would break any n that is not a multiple
    # of 32 (n68: reshape [69, 3, 32] -> [69, 68] raises size 6624).
    y_ref = y.to(torch.float8_e4m3fn).reshape(m, nb * 32)[:, :n]
    scale_ref = torch.where(invalid, 255, torch.where(zero_exp, 0, shared_exp + 127)).to(torch.uint8)
    if nb % 2:
        # Odd block count: trailing pad byte of the pair-packed row; the
        # kernel writes 0 (all-masked block degenerates to scale byte 0).
        scale_ref = torch.cat(
            [scale_ref, torch.zeros(m, 1, dtype=torch.uint8)], dim=1)
    return y_ref, scale_ref


@triton.jit
def _ascendc_mx_tile(ios, args, tile_count: tl.constexpr):
    ascendc_dynamic_mx_quant_compute(ios, args, tl.program_id(0), tile_count)


def _check_ascendc_bytes(x, y_bits, scale_bytes):
    rows, cols = x.shape
    y = torch.full_like(x, 42, dtype=torch.uint8).view(torch.float8_e4m3fn)
    scale = torch.full((rows, (cols + 63) // 64, 2), 42, dtype=torch.uint8, device=x.device)
    builder = ModelBuilder()
    try:
        op_id = builder.make_ascendc_dynamic_mx_quant(x, y, scale.view(torch.float8_e8m0fnu))
        tile = builder.tiling_table()[op_id]
        ios = torch.tensor([x.data_ptr(), y.data_ptr(), scale.data_ptr()], dtype=torch.int64, device=x.device)
        args = torch.tensor(list(tile.packed_args), dtype=torch.uint8, device=x.device)
        _ascendc_mx_tile[(tile.tilecnt,)](ios, args, tile.tilecnt)
        assert torch.equal(y_bits, y.view(torch.uint8).cpu()), "TD / AscendC FP8 byte mismatch"
        assert torch.equal(scale_bytes, scale.cpu().view_as(scale_bytes)), "TD / AscendC E8M0 byte mismatch"
    finally:
        builder.finalize()


def run_case(case, device_id=0):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    torch.manual_seed(0)
    device = f"npu:{device_id}"
    shape = CASES[case]
    k = shape[-1]
    rows = 1
    for ext in shape[:-1]:
        rows *= ext
    is_3d = len(shape) == 3

    x_cpu = torch.randn(*shape).to(torch.bfloat16)
    if case == "special":
        x_cpu[:, :32] = 0
        x_cpu[:, 32:64] = torch.finfo(torch.bfloat16).tiny / 2
        x_cpu[:, 64] = torch.nan
        x_cpu[:, 96] = torch.inf
        x_cpu[:, 128] = -torch.inf
        x_cpu[:, 160:192] = torch.finfo(torch.bfloat16).max
        x_cpu[:, 192:224] = -torch.finfo(torch.bfloat16).max
    if case == "bf16_exp_boundary":
        # +/- zero, smallest/middle/largest subnormal, smallest normal, and a mixed group.
        patterns = [0, 0x8000, 1, 0x8001, 0x40, 0x8040, 0x7f, 0x807f, 0x80, 0x8080]
        bits = torch.tensor(patterns, dtype=torch.uint16).repeat_interleave(32).repeat(rows, 1)
        bits[:, -32::2] = 0x40
        x_cpu = bits.view(torch.bfloat16)
    x2_cpu = x_cpu.view(rows, k)
    x = x_cpu.to(device)

    # A finite sentinel also detects unwritten NaN results and scale padding.
    y = torch.full(shape, 42, dtype=torch.uint8).to(device).view(torch.float8_e4m3fn)
    if is_3d:
        e, m, _ = shape
        s_dim = (k + 63) // 64
        scale = torch.full((e, m, s_dim, 2), 42, dtype=torch.uint8).to(device)
    else:
        s_dim = (k + 63) // 64
        scale = torch.full((rows, s_dim, 2), 42, dtype=torch.uint8).to(device)

    # Golden in the original shape: y keeps it; the [rows, 2*S] scale bytes
    # (incl. the trailing pad byte of an odd block count) reshape into
    # [E, M, S, 2] for the 3D case.
    y_ref, scale_ref = golden_dynamic_mx_quant(x2_cpu)
    y_ref = y_ref.view(*shape)
    if is_3d:
        scale_ref = scale_ref.view(e, m, s_dim, 2)

    builder = ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned("950"),
    )
    try:
        if is_3d:
            op_id = builder.make_dynamic_mx_quant_3d(x, y, scale)
        else:
            op_id = builder.make_dynamic_mx_quant(x.view(rows, k), y.view(rows, k), scale)
        resolved = builder.tiling_table()[op_id]
        decision = builder.tiling_report()[op_id]
        print(f"[AUTO] considered {decision.candidate_count} candidates")
        print(
            f"[TILING] {resolved.tile_geometry}, "
            f"tasks={resolved.tilecnt}"
        )
        compile_exported(builder)
        torch.npu.synchronize()
        builder.run(device_id=device_id)

        y_got = y.cpu().view(rows, k)
        scale_got = scale.cpu().view(rows, s_dim * 2)
        y_ref2 = y_ref.cpu().view(rows, k)
        scale_ref2 = scale_ref.cpu().view(rows, s_dim * 2)
        got_bits, ref_bits = y_got.view(torch.uint8), y_ref2.view(torch.uint8)
        bad = got_bits != ref_bits
        if case == "special":
            # E4M3FN encodes both signs of NaN. The sign of 0 * NaN or Inf * NaN
            # is not part of the quantization contract.
            bad &= ~(((got_bits & 0x7f) == 0x7f) & ((ref_bits & 0x7f) == 0x7f))
        y_ok = not bad.any().item()
        scale_ok = torch.equal(scale_got, scale_ref2)
        if not y_ok or not scale_ok:
            count = int(bad.sum())
            brows, bcols = bad.nonzero(as_tuple=True)
            print(f"[DIAG] y mismatches={count}, scale mismatches="
                  f"{int((scale_got != scale_ref2).sum())}")
            for r, c in list(zip(brows.tolist(), bcols.tolist()))[:5]:
                blk = c // 32
                print(f"  row={r} col={c} blk={blk}: "
                      f"got={y_got[r, c].float().item():.6g} "
                      f"ref={y_ref2[r, c].float().item():.6g} "
                      f"amax={x2_cpu[r, blk * 32:(blk + 1) * 32].abs().max().item():.6g} "
                      f"scale_byte={scale_got[r, blk].item()}")
        assert y_ok and scale_ok, f"{case}: quantized output is not bit-exact"
        if case == "bf16_exp_boundary":
            _check_ascendc_bytes(x, got_bits, scale_got)
            print(f"[PASS] TD / AscendC: {got_bits.numel()} FP8 and {scale_got.numel()} E8M0 bytes match")
        detail = "finite y and E8M0 scale bit-exact, NaN groups matched" if case == "special" else "y and E8M0 scale bit-exact"
        print(f"[PASS] {case}: {tuple(shape)}, {detail}")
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
