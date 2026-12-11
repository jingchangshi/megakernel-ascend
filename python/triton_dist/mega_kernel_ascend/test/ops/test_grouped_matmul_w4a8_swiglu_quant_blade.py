# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run (Ascend 950, static tiling): python -m triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_swiglu_quant_blade
# Run (Ascend 950, auto tiling): python -m triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_swiglu_quant_blade --auto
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


def raw_npu_bytes(tensor):
    """Read opaque NZ storage without Torch's unsupported format copy."""
    import ctypes

    torch.npu.synchronize(tensor.device)
    size = tensor.numel() * tensor.element_size()
    raw = torch.empty(size, dtype=torch.uint8)
    library = ctypes.CDLL("libascendcl.so")
    copy = library.aclrtMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int]
    copy.restype = ctypes.c_int
    # ACL_MEMCPY_DEVICE_TO_HOST = 2. Preserve physical order, with no cast.
    result = copy(raw.data_ptr(), size, tensor.data_ptr(), size, 2)
    if result != 0:
        raise RuntimeError(f"aclrtMemcpy of NZ weight failed: {result}")
    return raw



def pack_weight(codes, *, packed_k64=False):
    """Pack E2M1 codes into physical K/32 or K/64 NZ fractals."""
    groups, n, k = codes.shape
    block_k = 64 if packed_k64 else 32
    nz = codes.reshape(groups, n // 16, 16, k // block_k, block_k).permute(0, 3, 1, 2, 4)
    return (nz[..., ::2] | (nz[..., 1::2] << 4)).contiguous()


def make_inputs(counts, n, k, *, capacity=None, zero=False, active_ids=None,
                packed_k64=False):
    rows = sum(counts) if capacity is None else capacity
    groups, pairs = len(counts), (k + 63) // 64
    x = (torch.randn(rows, k) * .5).to(torch.float8_e4m3fn)
    if zero:
        x.view(torch.uint8).zero_()
    weight = pack_weight(torch.randint(0, 16, (groups, n, k), dtype=torch.uint8),
                         packed_k64=packed_k64)
    scale_a = torch.randint(124, 128, (rows, pairs, 2), dtype=torch.uint8)
    scale_b = torch.randint(124, 128, (groups, n, pairs, 2), dtype=torch.uint8)
    if k % 64:
        # Poison the paired padding: K-tail masking must not feed E8M0 NaNs
        # into dot_scaled, even though both corresponding data lanes are zero.
        scale_a[:, -1, -1] = 255
        scale_b[:, :, -1, -1] = 255
    group_list = torch.tensor(counts, dtype=torch.int64).cumsum(0)
    if active_ids is None:
        active_ids = [expert for expert, count in enumerate(counts) if count]
    # Poison unused entries: only the prefix selected by the header is valid.
    active_experts = torch.full((groups + 1,), -123, dtype=torch.int32)
    active_experts[0] = len(active_ids)
    active_experts[1:len(active_ids) + 1] = torch.tensor(active_ids, dtype=torch.int32)
    expert_depend = torch.arange(groups, dtype=torch.int64) + 37
    return x, weight, group_list, scale_a, scale_b, active_experts, expert_depend


def decode_weight(weight):
    """Decode the NZ layout and both signed E2M1 nibbles independently."""
    weight = weight.cpu().view(torch.uint8)
    groups, k_blocks, n_blocks, _, packed_k = weight.shape
    k = k_blocks * packed_k * 2
    nz = torch.stack((weight & 15, weight >> 4), -1).flatten(-2)
    codes = nz.permute(0, 2, 3, 1, 4).reshape(groups, n_blocks * 16, k)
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


def reference(x, weight, group_list, scale_a, scale_b, active_experts, expert_depend):
    """Decode on CPU, accumulate in FP64, then BF16 gate/up and FP32 SwiGLU.

    Active IDs select expert ranges from cumulative row ends. Inactive and
    capacity rows must remain untouched, as must the expert dependency token.
    """
    del expert_depend
    k = x.shape[-1]
    x = x.cpu().view(torch.float8_e4m3fn).reshape(-1, k).float().double()
    weights = decode_weight(weight)
    rows, n = x.shape[0], weights.shape[1]
    sa = scale_a.cpu().view(torch.uint8).reshape(rows, -1)
    sb = scale_b.cpu().view(torch.uint8).reshape(weights.shape[0], n, -1)
    a = x * torch.exp2(sa.double() - 127).repeat_interleave(32, -1)[:, :k]
    b = weights * torch.exp2(sb.double() - 127).repeat_interleave(32, -1)[..., :k]
    ends = group_list.cpu().tolist()
    active = active_experts.cpu().tolist()
    result = torch.zeros(rows, n, dtype=torch.float32)
    written_rows = torch.zeros(rows, dtype=torch.bool)
    for expert in active[1:active[0] + 1]:
        start, end = (ends[expert - 1] if expert else 0), ends[expert]
        result[start:end] = a[start:end] @ b[expert].T
        written_rows[start:end] = True
    gate, up = result.to(torch.bfloat16).float().chunk(2, -1)
    swiglu = gate / (1.0 + torch.exp(-gate)) * up
    y, scale = mx_quantize(swiglu)
    return result.to(torch.bfloat16), y, scale, swiglu.to(torch.bfloat16), written_rows


def dequantize(y, scale):
    y = y.cpu().view(torch.float8_e4m3fn).float()
    scale = scale.cpu().view(torch.uint8).reshape(y.shape[0], -1)
    return y * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)[:, :y.shape[1]]


# N is the full matmul width; the fused output width is N/2.
CASES = {
    "expert-stripes": ([1] * 40, 128, 128, None, False),
    "balanced": ([16, 16, 16, 16], 256, 256, None, False),
    "tails-empty": ([0, 3, 0, 17, 1, 0], 160, 96, None, False),
    "unit": ([0, 1, 0], 32, 32, None, False),
    "capacity": ([0, 3, 1, 0], 96, 160, 9, False),
    "zero": ([1, 17, 0], 96, 96, None, True),
    "all-empty": ([0, 0, 0], 32, 32, 7, False),
    "repeated": ([33, 0, 2, 1], 288, 288, None, False),
    "active-subset": ([3, 0, 5, 2, 1], 192, 128, 15, False),
    "physical-k64-unit": ([0, 1, 0], 32, 64, None, False),
    "physical-k64-repeated": ([33, 0, 2, 1], 288, 320, None, False),
    "physical-k64": ([3, 1, 0, 17], 256, 128, None, False),
    "physical-k64-multiblock": ([17, 0, 3], 288, 320, None, False),
    "ascend-nz": ([17, 0, 3], 288, 320, None, False),
}


def check_outputs(gate_up, y, scale, y_origin, expected):
    ref_gate_up, ref_y, ref_scale, ref_origin, written_rows = expected
    active = int(written_rows.sum())
    width = y.shape[1]
    if active == 0:
        return
    torch.testing.assert_close(
        gate_up.cpu()[written_rows].float(), ref_gate_up[written_rows].float(),
        atol=.01, rtol=.01)
    torch.testing.assert_close(
        y_origin.cpu()[written_rows].float(), ref_origin[written_rows].float(),
        atol=.01, rtol=.01)
    # Index byte views because CPU indexing is not implemented for every FP8 dtype.
    got_y = y.cpu().view(torch.uint8)[written_rows].view(torch.float8_e4m3fn)
    got_scale = scale.cpu().view(torch.uint8)[written_rows]
    ref_y = ref_y.view(torch.uint8)[written_rows].view(torch.float8_e4m3fn)
    ref_scale = ref_scale[written_rows]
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
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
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
        for repeat in range(4 if case.endswith("repeated") else 1):
            torch.manual_seed(2026 + repeat)
            cpu = make_inputs(
                counts, n, k, capacity=capacity, zero=zero,
                active_ids=[4, 0] if case == "active-subset" else None,
                packed_k64=case.startswith("physical-k64"))
            expected = reference(*cpu)
            inputs = tuple(t.to(f"npu:{device}") for t in cpu)
            if case == "ascend-nz":
                # Exercise the same opaque conversion used by model weights,
                # not a physical K/64 pack or a CPU reshape-only simulation.
                packed = cpu[1]
                codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
                codes = codes.permute(0, 2, 3, 1, 4).reshape(len(counts), n, k)
                nd = (codes[..., ::2] | (codes[..., 1::2] << 4)).contiguous()
                cast = torch_npu.npu_format_cast(
                    nd.to(f"npu:{device}"), 29, customize_dtype=torch.float8_e4m3fn,
                    input_dtype=torch_npu.float4_e2m1fn_x2)
                inputs = (inputs[0], cast.reshape(len(counts), k // 64, n // 16, 16, 32),
                          *inputs[2:])
            guards_y = torch.full((rows + 2, width), 0x35, dtype=torch.uint8, device=f"npu:{device}")
            guards_scale = torch.full(
                (rows + 2, scale_pairs, 2), 0xA5, dtype=torch.uint8, device=f"npu:{device}")
            guards_gate_up = torch.full(
                (rows + 2, n), -123, dtype=torch.bfloat16, device=f"npu:{device}")
            guards_origin = torch.full(
                (rows + 2, width), -123, dtype=torch.bfloat16, device=f"npu:{device}")
            guards_expert = torch.full(
                (len(counts) + 2,), -456, dtype=torch.int64, device=f"npu:{device}")
            gate_up, y_origin = guards_gate_up[1:-1], guards_origin[1:-1]
            y = guards_y[1:-1].view(torch.float8_e4m3fn)
            scale = guards_scale[1:-1]
            expert = guards_expert[1:-1]
            op = builder.make_grouped_matmul_w4a8_swiglu_quant(
                *inputs, gate_up, y, scale, y_origin, expert,
                weight_layout="k64" if case.startswith("physical-k64") else "k32")
            resolved = builder.tiling_table()[op]
            assert resolved.tilecnt == min(rows, len(counts), 32)
            if auto:
                report = builder.tiling_report()[op]
                assert report.candidate_count == 1 and report.fallback_reason is None, report
            guards = ((guards_gate_up, -123), (guards_y, 0x35),
                      (guards_scale, 0xA5), (guards_origin, -123))
            runs.append((cpu, inputs, guards, guards_expert,
                         (gate_up, y, scale, y_origin), expected))
        source, op_src = compile_exported(builder)
        assert "grouped_matmul_w4a8_swiglu_quant_compute(" in op_src
        torch.npu.synchronize()
        builder.run(device_id=device)
        for cpu, inputs, guards, guards_expert, outputs, expected in runs:
            check_outputs(*outputs, expected)
            for guard, sentinel in guards:
                actual = guard.cpu()
                assert torch.all(actual[0] == sentinel)
                assert torch.all(actual[-1] == sentinel)
                # Covers inactive experts as well as unused capacity rows.
                assert torch.all(actual[1:-1][~expected[-1]] == sentinel)
            # Dependency tokens carry graph edges and have no numerical writes.
            assert torch.all(guards_expert.cpu() == -456)
            print("[CHECK] outputs-and-guards: passed", flush=True)
            for index, (before, actual) in enumerate(zip(cpu, inputs)):
                if case == "ascend-nz" and index == 1:
                    # The opaque cast weight aliases K/32 physical bytes;
                    # .cpu() attempts an unsupported internal-format copy.
                    assert torch.equal(before.flatten(), raw_npu_bytes(actual))
                else:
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
