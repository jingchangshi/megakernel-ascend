# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""dynamic_mx_quant NPU checks: bit-exact against the manual golden.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_dynamic_mx_quant_blade

Golden (aclnn dynamic_mx_quant, scaleAlg=0, OCP MX, dst=FP8_E4M3FN):
    per 32-element block:  amax = max(|x|)
    shared_exp = floor(log2(amax)) - 8      (emax of E4M3FN)
    scale byte = shared_exp + 127           (E8M0)
    y = cast_fp8_e4m3(x / 2^shared_exp)

The pre-cast clamp to [-448, 448] assumes the hardware fp8 cast saturates on
overflow (amax/scale lands in [256, 512) and exceeds 448 when
frac(amax) > 1.75, ~25% of blocks for random data). If the NPU cast emits
NaN instead, the y comparison will fail with the printed diagnostics.

Cases n* exercise the 2D op (scale [M, S, 2]); e3d exercises the 3D op with
its [E, M, S, 2] E8M0 pair-packed scale layout (one coarse tile per expert
by default).
"""

import argparse
import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)

# 2D cases: (M, N); 3D case: (E, M, K). n2048/n6144/n1536 are multiples of
# BLOCK_N=256 (no column tail); n320 exercises the invalid-block scale-store
# mask inside a BLOCK_N tail window; n68 covers the generic-N tail in one
# shot: partial 32-block tail + odd block count (pad byte in the pair-packed
# scale row). Leading dim 69 with auto tiling gives full tiles (no row tail).
# e3d exercises the 3D op, which shares the 2D kernel and row ABI.
CASES = {
    "n2048": (69, 2048),
    "n6144": (69, 6144),
    "n1536": (69, 1536),
    "n320": (69, 320),
    "n68": (69, 68),
    "e3d": (69, 1, 6144),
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
    amax = blocks.abs().amax(-1)  # [m, nb], > 0 for randn data
    shared_exp = torch.floor(torch.log2(amax)) - EMAX
    scale = torch.exp2(shared_exp)
    y = (blocks / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
    # Flatten blocks to [m, nb*32] first, then drop the tail padding lanes;
    # slicing dim 1 (nb) instead would break any n that is not a multiple
    # of 32 (n68: reshape [69, 3, 32] -> [69, 68] raises size 6624).
    y_ref = y.to(torch.float8_e4m3fn).reshape(m, nb * 32)[:, :n]
    scale_ref = (shared_exp + 127.0).to(torch.uint8)
    if nb % 2:
        # Odd block count: trailing pad byte of the pair-packed row; the
        # kernel writes 0 (all-masked block degenerates to scale byte 0).
        scale_ref = torch.cat(
            [scale_ref, torch.zeros(m, 1, dtype=torch.uint8)], dim=1)
    return y_ref, scale_ref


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
    x2_cpu = x_cpu.view(rows, k)
    x = x_cpu.to(device)

    # Pre-fill with 0xFF bytes (an fp8 NaN payload) to catch unwritten
    # regions; torch.full is not implemented for fp8 dtypes on NPU.
    y = torch.empty(*shape, dtype=torch.float8_e4m3fn, device=device)
    y.view(torch.uint8).fill_(0xFF)
    if is_3d:
        e, m, _ = shape
        s_dim = (k + 63) // 64
        scale = torch.full((e, m, s_dim, 2), 0xFF,
                           dtype=torch.uint8, device=device)
    else:
        s_dim = (k + 63) // 64
        scale = torch.full((rows, s_dim, 2), 0xFF,
                           dtype=torch.uint8, device=device)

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
        y_ok = torch.equal(y_got.view(torch.uint8), y_ref2.view(torch.uint8))
        scale_ok = torch.equal(scale_got, scale_ref2)
        if not y_ok or not scale_ok:
            bad = (y_got.view(torch.uint8) != y_ref2.view(torch.uint8))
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
        print(f"[PASS] {case}: {tuple(shape)}, y and E8M0 scale bit-exact")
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
