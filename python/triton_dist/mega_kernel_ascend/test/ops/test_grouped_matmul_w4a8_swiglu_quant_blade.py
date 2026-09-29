# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Ascend 950 numerical tests; each launch runs in a fresh subprocess.

Use ``--auto`` for the analytical tiling path. The independent Torch
reference and input helpers are kept in this file.
"""

import argparse
import os
import subprocess
import sys

import torch

FP4_VALUES = (0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6)


def pack_weight(codes):
    """[G,N,K] E2M1 codes -> [G,K/32,N/16,16,16] packed NZ bytes."""
    groups, n, k = codes.shape
    nz = codes.reshape(groups, n // 16, 16, k // 32, 32).permute(0, 3, 1, 2, 4)
    return (nz[..., ::2] | (nz[..., 1::2] << 4)).contiguous()


def make_inputs(counts, n, k, *, capacity=None, zero=False):
    rows = sum(counts) if capacity is None else capacity
    groups, pairs = len(counts), (k + 63) // 64
    x = (torch.randn(rows, k) * .5).to(torch.float8_e4m3fn)
    if zero:
        x.view(torch.uint8).zero_()
    weight = pack_weight(torch.randint(0, 16, (groups, n, k), dtype=torch.uint8))
    scale_a = torch.randint(124, 128, (rows, pairs, 2), dtype=torch.uint8)
    scale_b = torch.randint(124, 128, (groups, n, pairs, 2), dtype=torch.uint8)
    if k % 64:
        # Poison the paired padding: K-tail masking must not feed E8M0 NaNs
        # into dot_scaled, even though both corresponding data lanes are zero.
        scale_a[:, -1, -1] = 255
        scale_b[:, :, -1, -1] = 255
    return x, weight, torch.tensor(counts, dtype=torch.int64), scale_a, scale_b


def decode_weight(weight):
    """Decode the NZ layout and both signed E2M1 nibbles independently."""
    weight = weight.cpu().view(torch.uint8)
    groups, k_blocks, n_blocks, _, _ = weight.shape
    nz = torch.stack((weight & 15, weight >> 4), -1).flatten(-2)
    codes = nz.permute(0, 2, 3, 1, 4).reshape(groups, n_blocks * 16, k_blocks * 32)
    return torch.tensor(FP4_VALUES, dtype=torch.float64)[codes.long()]


def mx_quantize(values):
    """CANN BF16 exponent-based MX32 quantization, including paired padding.

    CANN rounds the SwiGLU result to BF16, takes the maximum *exponent*
    per 32 values and subtracts 8 for E4M3. This differs from rounding
    ``amax / 448`` upward, as used by the separate swiglu_group_quant op.
    """
    rows, width = values.shape
    pairs = (width + 63) // 64
    padded = torch.zeros(rows, pairs * 64, dtype=torch.bfloat16)
    padded[:, :width] = values.to(torch.bfloat16)
    blocks = padded.reshape(rows, pairs * 2, 32)
    max_exp = ((blocks.view(torch.int16).to(torch.int32) & 0x7F80) >> 7).amax(-1)
    scale = (max_exp - 8).clamp(min=0).to(torch.uint8)
    scale[max_exp == 255] = 255
    inverse = torch.exp2(127.0 - scale.float())
    inverse[max_exp == 0] = 0.0
    inverse[max_exp == 255] = float("nan")
    # The CANN vector multiply is in BF16 before its FP32 -> FP8 cast.
    scaled = (blocks * inverse.to(torch.bfloat16).unsqueeze(-1)).float()
    quantized = scaled.clamp(-448, 448).to(torch.float8_e4m3fn)
    return quantized.reshape(rows, pairs * 64)[:, :width].contiguous(), scale.reshape(rows, pairs, 2)


def reference(x, weight, counts, scale_a, scale_b):
    """Decode on CPU, accumulate in FP64 then apply FP32 SwiGLU and MX32.

    Only the prefix described by group counts is returned. Capacity rows
    beyond this prefix must remain untouched by the device operator.
    """
    k = x.shape[-1]
    x = x.cpu().view(torch.float8_e4m3fn).reshape(-1, k).float().double()
    weights = decode_weight(weight)
    rows, n = x.shape[0], weights.shape[1]
    sa = scale_a.cpu().view(torch.uint8).reshape(rows, -1)
    sb = scale_b.cpu().view(torch.uint8).reshape(weights.shape[0], n, -1)
    a = x * torch.exp2(sa.double() - 127).repeat_interleave(32, -1)[:, :k]
    b = weights * torch.exp2(sb.double() - 127).repeat_interleave(32, -1)[..., :k]
    counts = counts.cpu().tolist()
    result = torch.empty(sum(counts), n, dtype=torch.float32)
    start = 0
    for expert, count in enumerate(counts):
        result[start:start + count] = a[start:start + count] @ b[expert].T
        start += count
    gate, up = result.chunk(2, -1)
    swiglu = gate / (1.0 + torch.exp(-gate)) * up
    return mx_quantize(swiglu)


def dequantize(y, scale):
    y = y.cpu().view(torch.float8_e4m3fn).float()
    scale = scale.cpu().view(torch.uint8).reshape(y.shape[0], -1)
    return y * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)[:, :y.shape[1]]


# N is the full matmul width; the fused output width is N/2.
CASES = {
    "balanced": ([16, 16, 16, 16], 256, 256, None, False),
    "tails-empty": ([0, 3, 0, 17, 1, 0], 160, 96, None, False),
    "unit": ([0, 1, 0], 32, 32, None, False),
    "capacity": ([0, 3, 1, 0], 96, 160, 9, False),
    "zero": ([1, 17, 0], 96, 96, None, True),
    "all-empty": ([0, 0, 0], 32, 32, 7, False),
    "repeated": ([33, 0, 2, 1], 288, 288, None, False),
}


def check_outputs(y, scale, expected):
    ref_y, ref_scale = expected
    active, width = ref_y.shape
    if active == 0:
        return
    got_y, got_scale = y[:active].cpu(), scale[:active].cpu()
    # FP32 Cube accumulation and vector exp can move an exponent boundary.
    # Compare dequantized values, permitting one FP8 rounding step; scale
    # bytes still have an independent bound so layout errors cannot hide.
    scale_gap = (got_scale.int() - ref_scale.int()).abs()
    assert int(scale_gap.max()) <= 1, f"MX scale mismatch: {scale_gap.max()}"
    ref_dequant, got_dequant = dequantize(ref_y, ref_scale), dequantize(got_y, got_scale)
    unit = torch.exp2(ref_scale.reshape(active, -1).float() - 127)
    unit = unit.repeat_interleave(32, -1)[:, :width]
    torch.testing.assert_close(got_dequant / unit, ref_dequant / unit, atol=.125, rtol=.125)
    # Paired output scale padding is deterministic, including N/2=16.
    padding = (width + 31) // 32
    assert torch.all(got_scale.reshape(active, -1)[:, padding:] == 0)
    if torch.all(ref_y.float() == 0):
        assert torch.all(got_y.float() == 0)
        assert torch.all(got_scale == 0)


def run_case(case, *, auto=False, device=0):
    import torch_npu  # noqa: F401

    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile

    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device)
    counts, n, k, capacity, zero = CASES[case]
    rows = sum(counts) if capacity is None else capacity
    width, scale_pairs = n // 2, (n // 2 + 63) // 64
    builder = ModelBuilder(prune=auto, hardware=HardwareProfile.pinned("950"))
    runs = []
    try:
        # Several queued copies exercise Cube/Vector flag reuse within one
        # launch, including workers that handle multiple M/N blocks.
        for repeat in range(4 if case == "repeated" else 1):
            torch.manual_seed(2026 + repeat)
            cpu = make_inputs(counts, n, k, capacity=capacity, zero=zero)
            expected = reference(*cpu)
            inputs = tuple(t.to(f"npu:{device}") for t in cpu)
            guards_y = torch.full((rows + 2, width), 0x35, dtype=torch.uint8, device=f"npu:{device}")
            guards_scale = torch.full(
                (rows + 2, scale_pairs, 2), 0xA5, dtype=torch.uint8, device=f"npu:{device}")
            y = guards_y[1:-1].view(torch.float8_e4m3fn)
            scale = guards_scale[1:-1]
            op = builder.make_grouped_matmul_w4a8_swiglu_quant(*inputs, y, scale)
            resolved = builder.tiling_table()[op]
            assert resolved.tilecnt == len(counts)
            if auto:
                report = builder.tiling_report()[op]
                assert report.candidate_count == 1 and report.fallback_reason is None, report
            runs.append((cpu, inputs, guards_y, guards_scale, y, scale, expected))
        source = builder.compile()
        assert "grouped_matmul_w4a8_swiglu_quant_compute(" in source
        torch.npu.synchronize()
        builder.run(device_id=device)
        for cpu, inputs, guards_y, guards_scale, y, scale, expected in runs:
            check_outputs(y, scale, expected)
            for guard, sentinel in ((guards_y, 0x35), (guards_scale, 0xA5)):
                actual = guard.cpu()
                assert torch.all(actual[0] == sentinel)
                # Includes the final guard and unused capacity rows.
                assert torch.all(actual[sum(counts) + 1:] == sentinel)
            for before, actual in zip(cpu, inputs):
                assert torch.equal(before.view(torch.uint8), actual.cpu().view(torch.uint8))
        print(f"[PASS] {case}: {'auto' if auto else 'static'}, {len(runs)} tasks, guards intact", flush=True)
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()
    if options.case != "all":
        run_case(options.case, auto=options.auto, device=options.device)
        return
    failed = []
    for case in CASES:
        command = [
            sys.executable, "-u", "-m",
            "triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_swiglu_quant_blade",
            "--case", case, "--device", str(options.device),
        ]
        if options.auto:
            command.append("--auto")
        try:
            if subprocess.run(command, timeout=600).returncode:
                failed.append(case)
        except subprocess.TimeoutExpired:
            failed.append(f"{case} (timeout)")
    if failed:
        sys.exit(f"Failed cases: {', '.join(failed)}")
    print(f"[PASS] all {len(CASES)} grouped_matmul_w4a8_swiglu_quant cases")


if __name__ == "__main__":
    main()
