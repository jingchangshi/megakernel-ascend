# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for add_rms_norm: codegen
# (ascendc_add_rms_norm_compute) + AddRmsNormForwardTilingData packing
# (byte-parity against the ext's own struct), then NPU numerical checks.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_add_rms_norm
import argparse
import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported

M, N = 189, 6144
# Vendor-validated shape (the original repo's test case). N selects the
# NORMAL mode (numColAlign > 2000 skips MERGE_N) -> tilingkey=30; geometry:
# numCore=min(189,16)=16, blockFactor=ceil(189/16)=12 -> 16 tiles.
# NOTE: N <= 2000 selects MERGE_N (tilingkey=32), a mode the vendor's own
# test never exercised and which fails numerically (12~18.7% vs golden on
# M=128/189/256 x N=768).
TILE_ROWS, TILECNT, TILINGKEY = 12, 16, 30


def check_tiling_unit():
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_add_rms_norm.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == ("M", "N", "TILE_ROWS", "rowFactor", "ubFactor",
                      "epsilon", "avgFactor", "tilingkey")
    assert spec.contract.packed_size == 32
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_add_rms_norm_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def check_tiling_data(builder: ModelBuilder, tensors, eps: float) -> None:
    x1, x2, gamma, y, x, rstd = tensors
    resolved = builder.tiling_table()[0]
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    args = resolved.runtime.args
    assert (args["M"], args["N"], args["TILE_ROWS"]) == (M, N, TILE_ROWS)
    assert args["tilingkey"] == TILINGKEY
    assert args["rowFactor"] > 0 and args["ubFactor"] > 0
    # epsilon rides as its float32 bit pattern
    assert struct.unpack("<i", struct.pack("<f", eps))[0] == args["epsilon"]
    assert len(resolved.packed_args) == 32

    # Byte parity: the builder-resolved packing == the ext's own struct bytes
    # (same ext inputs -> same fields, end-to-end ABI check).
    from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
        load_op_tiling_ext, make_ctx)
    ext = load_op_tiling_ext("add_rms_norm")
    ctx = make_ctx("add_rms_norm", [x1, x2, gamma], [y, x, rstd],
                   attrs={"epsilon": eps})
    td, _ = ext.add_rms_norm_tiling(ctx)
    assert resolved.packed_args == td.pack()
    print("[OK] tiling data: vendor geometry + byte parity vs ext.pack()")


def run_case(tensors, eps: float, tag: str, device_id: int):
    x1, x2, gamma, y, x, rstd = tensors
    builder = ModelBuilder()
    builder.make_ascendc_add_rms_norm(x1, x2, gamma, y, x, rstd, rms_eps=eps)
    builder.compile()
    check_codegen(builder._dsl_src)
    check_tiling_data(builder, tensors, eps)
    print(f"[OK] ascendc_add_rms_norm codegen+tiling registered ({tag})")

    builder.run(device_id=device_id)

    z = x1.float() + x2.float()
    rstd_ref = 1.0 / torch.sqrt((z * z).mean(dim=-1, keepdim=True) + eps)
    x_ref = z.to(torch.bfloat16)
    y_ref = (z * rstd_ref * gamma.float()).to(torch.bfloat16)
    torch.testing.assert_close(x_ref, x, rtol=0, atol=0)  # bf16 add is exact
    torch.testing.assert_close(y_ref, y, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(rstd_ref, rstd, rtol=1e-3, atol=1e-6)
    print(f"[PASS] ascendc_add_rms_norm {tag} ({M}x{N}, bf16, eps={eps})")


def compare_td(device_id):
    torch.manual_seed(20261116)
    device = f"npu:{device_id}"
    builder = ModelBuilder()
    cases = []
    for rows in (1, 8, 16, 17, 50, 65):
        for pattern in ("random", "cancellation", "mixed_scale"):
            x1 = torch.randn(rows, 6144).bfloat16()
            x2 = torch.randn(rows, 6144).bfloat16()
            if pattern == "cancellation":
                x2 = (-x1.float() + x2.float() * 0.01).bfloat16()
            elif pattern == "mixed_scale":
                scale1 = torch.exp2(torch.randint(-10, 11, x1.shape).float())
                scale2 = torch.exp2(torch.randint(-10, 11, x2.shape).float())
                x1 = (x1.float() * scale1).bfloat16()
                x2 = (x2.float() * scale2).bfloat16()
            gamma = torch.randn(6144).bfloat16()
            inputs = tuple(t.to(device) for t in (x1, x2, gamma))
            before = tuple(t.clone() for t in inputs)

            def outputs():
                return (
                    torch.full((rows, 6144), float("nan"), dtype=torch.bfloat16, device=device),
                    torch.full((rows, 6144), float("nan"), dtype=torch.bfloat16, device=device),
                    torch.full((rows, 1), float("nan"), dtype=torch.float32, device=device),
                )

            td, native = outputs(), outputs()
            td_id = builder.make_add_rms_norm(*inputs, *td, rms_eps=1e-6, TILE_ROWS=64)
            expected_block_m = min(32, 1 << (rows - 1).bit_length())
            # The N=6144 prefill shapes with at most 16 rows use the
            # single-row inner block selected by the TD/AscendC tiling rule.
            if rows <= 16:
                expected_block_m = 1
            assert builder.tiling_table()[td_id].inner_block == {
                "BLOCK_M": expected_block_m, "BLOCK_N": 64}
            native_id = builder.make_ascendc_add_rms_norm(*inputs, *native, rms_eps=1e-6)
            resolved = builder.tiling_table()[native_id]
            assert resolved.runtime.args["tilingkey"] == (33 if rows <= 16 else 30)
            cases.append((rows, pattern, inputs, before, td, native))

    try:
        compile_exported(builder)
        builder.run(device_id=device_id)
        torch.npu.synchronize()
        failures = []
        for rows, pattern, inputs, before, td, native in cases:
            y, residual, rstd = (t.cpu() for t in td)
            ref_y, ref_residual, ref_rstd = (t.cpu() for t in native)
            ulps = (rstd.view(torch.int32).long()
                    - ref_rstd.view(torch.int32).long()).abs()
            print(
                f"[PARITY] M={rows} N=6144 pattern={pattern} "
                f"y_unequal={int((y != ref_y).sum())}/{y.numel()} "
                f"residual_unequal={int((residual != ref_residual).sum())} "
                f"rstd_max_abs={float((rstd - ref_rstd).abs().max())} "
                f"rstd_max_ulp={int(ulps.max())}",
                flush=True,
            )
            try:
                for value in (*td, *native):
                    assert bool(torch.isfinite(value).all()), "nonfinite output"
                expected_residual = (before[0].float() + before[1].float()).bfloat16().cpu()
                torch.testing.assert_close(residual, expected_residual, atol=0, rtol=0)
                torch.testing.assert_close(ref_residual, expected_residual, atol=0, rtol=0)
                torch.testing.assert_close(rstd, ref_rstd, atol=0, rtol=0)
                torch.testing.assert_close(y, ref_y, atol=0, rtol=0)
                for value, original in zip(inputs, before):
                    torch.testing.assert_close(value, original, atol=0, rtol=0)
            except AssertionError as error:
                failures.append(f"M={rows} pattern={pattern}: {error}")
        if failures:
            raise AssertionError("\n".join(failures))
        print(f"[PASS] all {len(cases)} TD/AscendC exact-parity cases")
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-td", action="store_true")
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = args.device_id
    torch.npu.set_device(device_id)

    check_tiling_unit()
    if args.compare_td:
        compare_td(device_id)
        return

    x1 = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    x2 = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    gamma = torch.randn(N, dtype=torch.bfloat16, device="npu")
    y = torch.empty_like(x1)
    x = torch.empty_like(x1)
    rstd = torch.empty(M, 1, dtype=torch.float32, device="npu")
    tensors = (x1, x2, gamma, y, x, rstd)

    run_case(tensors, 1e-5, "default-eps", device_id)
    run_case(tensors, 1e-3, "custom-eps", device_id)


if __name__ == "__main__":
    main()
