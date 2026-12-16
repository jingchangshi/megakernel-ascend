# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel check for fused RMSNorm + dynamic MXFP8 quantization.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_dynamic_mxfp8_blade
# CONDITION: ASCEND

import os
import struct
from dataclasses import dataclass

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TileFootprint, get_tiling_spec


M, N = 5, 300
EPSILON = 1e-5
TILE_ROWS, BLOCK_M, BLOCK_N = 3, 8, 256


@dataclass(frozen=True)
class Case:
    name: str
    m: int
    n: int
    tile_rows: int
    epsilon: float = EPSILON
    pattern: str = "random_zero"
    block_m: int = BLOCK_M
    block_n: int = BLOCK_N
    cache_n: int = 0


CASES = (
    Case("resident_single_row", 1, 2048, 1, pattern="random",
         block_m=1, block_n=2048, cache_n=2048),
    Case("resident_multi_row", 69, 2048, 8, block_m=1, block_n=2048, cache_n=2048),
    Case("streamed_aligned", 5, 1024, 3),
    Case("n31", 3, 31, 2),
    Case("n32", 3, 32, 2),
    Case("n33", 3, 33, 2),
    Case("epsilon_zero", 3, 300, 2, epsilon=0.0, pattern="random"),
    Case("gamma_pattern", 5, 300, 3, pattern="gamma_pattern"),
    Case("finite_extremes", 3, 64, 2, pattern="finite_extremes"),
    Case("nan_inf", 2, 64, 1, pattern="nan_inf"),
)


def golden_rms_norm_dynamic_mxfp8(x_cpu, gamma_cpu, epsilon=EPSILON):
    """Return normalized BF16 values, E4M3 values, and flat E8M0 bytes."""
    x_boundary = x_cpu.to(torch.bfloat16).to(torch.float32)
    denominator = torch.sqrt(
        (x_boundary * x_boundary).mean(dim=-1, keepdim=True) + epsilon
    )
    normalized = (x_boundary / denominator) * gamma_cpu.float()[None, :]
    # AscendC CAST_ROUND: nearest with ties away from zero. Keep the
    # input boundary above at PyTorch's default nearest-even rounding.
    normalized_bits = normalized.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded_bits = ((normalized_bits + 0x8000) >> 16).to(torch.uint16)
    normalized_bf16 = torch.where(
        torch.isfinite(normalized),
        rounded_bits.view(torch.bfloat16),
        normalized.to(torch.bfloat16),
    )

    groups = (x_cpu.shape[1] + 31) // 32
    padded = torch.zeros(x_cpu.shape[0], groups * 32, dtype=torch.float32)
    padded[:, :x_cpu.shape[1]] = normalized_bf16.float()
    blocks = padded.view(x_cpu.shape[0], groups, 32)
    amax = blocks.abs().amax(dim=-1)
    shared_exp = torch.floor(torch.log2(amax)) - 8.0
    invalid = torch.isnan(amax) | torch.isinf(amax)
    shared_exp = torch.where(
        amax == 0,
        torch.full_like(shared_exp, -127.0),
        shared_exp,
    ).clamp(-127.0, 127.0)
    safe_exp = torch.where(invalid, torch.zeros_like(shared_exp), shared_exp)
    scale = torch.exp2(safe_exp)
    scale_bytes = torch.where(
        invalid,
        torch.full_like(shared_exp, 255.0),
        shared_exp + 127.0,
    ).to(torch.uint8)
    quantized = (blocks / scale[:, :, None]).clamp(-448.0, 448.0)
    quantized = torch.where(
        invalid[:, :, None],
        torch.full_like(quantized, float("nan")),
        quantized,
    )
    y = quantized.reshape(x_cpu.shape[0], groups * 32)
    y = y[:, :x_cpu.shape[1]].to(torch.float8_e4m3fn)
    return normalized_bf16, y, scale_bytes


def make_inputs(
    device="npu", *, m=M, n=N, pattern="random_zero", seed=0
):
    """Build CPU golden inputs first, with optional edge-value patterns."""
    torch.manual_seed(seed)
    x_cpu = torch.randn(m, n, dtype=torch.float32)
    gamma_cpu = torch.randn(n, dtype=torch.float32).to(torch.bfloat16)

    if pattern == "random_zero":
        x_cpu[0].zero_()
    elif pattern == "gamma_pattern":
        values = torch.tensor([0.0, -16.0, -1.0, 1.0, 16.0])
        gamma_cpu = values.repeat((n + values.numel() - 1) // values.numel())
        gamma_cpu = gamma_cpu[:n].to(torch.bfloat16)
        x_cpu[0].zero_()
    elif pattern == "finite_extremes":
        values = torch.tensor([1e-30, -1e-30, 1e10, -1e10, 1.0, -1.0])
        x_cpu = values.repeat((m * n + values.numel() - 1) // values.numel())
        x_cpu = x_cpu[:m * n].reshape(m, n)
    elif pattern == "nan_inf":
        x_cpu[0].fill_(float("nan"))
        x_cpu[1, 0] = float("inf")
        x_cpu[1, 1] = -float("inf")
        gamma_cpu.fill_(1.0)
    elif pattern != "random":
        raise ValueError(f"unknown input pattern {pattern!r}")

    return x_cpu, gamma_cpu, x_cpu.to(device), gamma_cpu.to(device)


def check_codegen(builder: ModelBuilder, src: str, cases=CASES, *, op_src=None) -> None:
    """Validate every generated branch and its packed row-tiling ABI."""
    if op_src is None:
        op_src = src
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    for op_id, case in enumerate(cases):
        assert (
            "rms_norm_dynamic_mxfp8_compute(ios, args, tileid, tilecnt, "
            f"BLOCK_M={case.block_m}, BLOCK_N={case.block_n}, "
            f"EPSILON={case.epsilon!r}, CACHE_N={case.cache_n})"
        ) in op_src

        resolved = builder.tiling_table()[op_id]
        assert resolved.inner_block == {
            "BLOCK_M": case.block_m,
            "BLOCK_N": case.block_n,
        }
        assert resolved.tile_geometry == {"TILE_ROWS": case.tile_rows}
        expected_tiles = (case.m + case.tile_rows - 1) // case.tile_rows
        assert resolved.tilecnt == expected_tiles
        assert struct.unpack("<3i", resolved.packed_args) == (
            case.m,
            case.n,
            case.tile_rows,
        )


def check_tile_footprints(builder, runtime_cases) -> None:
    spec = get_tiling_spec("rms_norm_dynamic_mxfp8.rows")
    tiling = builder.tiling_table()
    for op_id, (case, _, _, x, _, y, scale) in enumerate(runtime_cases):
        if case.name not in ("streamed_aligned", "n32"):
            continue
        for tensor, role, index in ((x, "input", 0), (y, "output", 0), (scale, "output", 1)):
            width = tensor.shape[-1]
            if case.name == "n32":
                # FP8 rows are aligned here, but E8M0 rows share a DMA block.
                first = TileFootprint.whole(tensor)
                second = TileFootprint((0, 0), (0, 0))
            else:
                first = TileFootprint((0, 0), (3, width))
                second = TileFootprint((3, 0), (2, width))
            assert spec.tile_footprint(tiling[op_id], 0, tensor, role=role, index=index) == first
            assert spec.tile_footprint(tiling[op_id], 1, tensor, role=role, index=index) == second


def check_outputs(
    x_cpu, gamma_cpu, y, y_scale, *, epsilon=EPSILON, expect_zero_row=True
) -> None:
    """Compare E8M0 scales and dequantized output with the CPU golden."""
    normalized_ref, y_ref, scale_ref = golden_rms_norm_dynamic_mxfp8(
        x_cpu, gamma_cpu, epsilon
    )
    scale_got = y_scale.cpu().to(torch.int32)
    scale_ref_i32 = scale_ref.to(torch.int32)
    invalid = scale_ref_i32 == 255
    assert torch.equal(scale_got[invalid], scale_ref_i32[invalid])
    valid = ~invalid
    scale_gap = int(
        (scale_got[valid] - scale_ref_i32[valid]).abs().max()
    ) if bool(valid.any()) else 0
    assert scale_gap <= 1, f"E8M0 scale-byte gap is {scale_gap}"

    n = x_cpu.shape[1]
    scales_got = torch.exp2((scale_got - 127).to(torch.float32))
    scales_ref = torch.exp2((scale_ref_i32 - 127).to(torch.float32))
    dequantized = y.cpu().float() * scales_got.repeat_interleave(32, 1)[:, :n]
    dequantized_ref = (
        y_ref.float() * scales_ref.repeat_interleave(32, 1)[:, :n]
    )
    torch.testing.assert_close(
        dequantized,
        dequantized_ref,
        rtol=0.15,
        atol=0.15,
        equal_nan=True,
    )
    invalid_elements = invalid.repeat_interleave(32, dim=1)[:, :n]
    finite = torch.isfinite(normalized_ref.float()) & ~invalid_elements
    torch.testing.assert_close(
        dequantized[finite],
        normalized_ref.float()[finite],
        rtol=0.15,
        atol=0.15,
    )
    if expect_zero_row:
        assert torch.equal(
            y_scale[0].cpu(), torch.zeros_like(y_scale[0].cpu())
        )
        assert torch.equal(
            y[0].cpu().float(),
            torch.zeros_like(y[0].cpu().float()),
        )


def assert_raises(error_type, function, *args, **kwargs) -> None:
    """Assert a builder validation failure without requiring pytest."""
    try:
        function(*args, **kwargs)
    except error_type:
        return
    raise AssertionError(f"expected {error_type.__name__}")


def check_builder_validation(x, gamma, y, y_scale) -> None:
    """Check RMSNorm-specific shape, dtype, epsilon, and block validation."""
    builder = ModelBuilder()
    try:
        assert_raises(
            ValueError,
            builder.make_rms_norm_dynamic_mxfp8,
            x,
            gamma,
            y,
            y_scale,
            epsilon=float("nan"),
        )
        assert_raises(
            ValueError,
            builder.make_rms_norm_dynamic_mxfp8,
            x,
            gamma,
            y,
            y_scale,
            BLOCK_N=255,
        )
        assert_raises(
            AssertionError,
            builder.make_rms_norm_dynamic_mxfp8,
            x.to(torch.bfloat16),
            gamma,
            y,
            y_scale,
        )
        bad_scale = torch.empty(
            y_scale.shape[0],
            y_scale.shape[1] + 1,
            dtype=torch.uint8,
            device=x.device,
        )
        assert_raises(
            AssertionError,
            builder.make_rms_norm_dynamic_mxfp8,
            x,
            gamma,
            y,
            bad_scale,
        )
    finally:
        builder.finalize()


def main(device_id=0) -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)

    builder = ModelBuilder()
    runtime_cases = []
    try:
        for seed, case in enumerate(CASES):
            x_cpu, gamma_cpu, x, gamma = make_inputs(
                m=case.m,
                n=case.n,
                pattern=case.pattern,
                seed=seed,
            )
            y = torch.empty(
                case.m,
                case.n,
                dtype=torch.float8_e4m3fn,
                device="npu",
            )
            y.view(torch.uint8).fill_(0xFF)
            y_scale = torch.full(
                (case.m, (case.n + 31) // 32),
                0xFF,
                dtype=torch.uint8,
                device="npu",
            )
            builder.make_rms_norm_dynamic_mxfp8(
                x,
                gamma,
                y,
                y_scale,
                epsilon=case.epsilon,
                TILE_ROWS=case.tile_rows,
                BLOCK_M=case.block_m,
                BLOCK_N=case.block_n,
            )
            runtime_cases.append(
                (case, x_cpu, gamma_cpu, x, gamma, y, y_scale)
            )

        first = runtime_cases[0]
        check_builder_validation(first[3], first[4], first[5], first[6])
        check_tile_footprints(builder, runtime_cases)
        src, op_src = compile_exported(builder)
        check_codegen(builder, src, CASES, op_src=op_src)
        builder.run(device_id=device_id)
        for case, x_cpu, gamma_cpu, _, _, y, y_scale in runtime_cases:
            check_outputs(
                x_cpu,
                gamma_cpu,
                y,
                y_scale,
                epsilon=case.epsilon,
                expect_zero_row=case.pattern in {
                    "random_zero",
                    "gamma_pattern",
                },
            )
            print(f"[PASS] {case.name}: {case.m}x{case.n}")
    finally:
        builder.finalize()

    print(
        "[PASS] rms_norm_dynamic_mxfp8 fixed-tiling matrix passed "
        f"({len(CASES)} numerical cases plus builder validation)"
    )


if __name__ == "__main__":
    main()
