# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for add_rms_norm: codegen
# (ascendc_add_rms_norm_compute) + AddRmsNormForwardTilingData packing
# (byte-parity against the ext's own struct), then NPU numerical checks.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_add_rms_norm
import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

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
    assert "if op_id == 0:" in src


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


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()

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
