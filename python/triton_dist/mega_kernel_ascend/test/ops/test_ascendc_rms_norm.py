# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for rms_norm: codegen
# (ascendc_rms_norm_compute) + RmsNormForwardTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (tolerant vs fp32 torch reference).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_rms_norm

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_rms_norm.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("numRow", "numCol", "stride", "batchSize", "TILE_ROWS", "rowFactor", "ubFactor", "epsilon", "avgFactor", "tilingkey", "offset", "tileSize"))
    assert spec.contract.packed_size == 48
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_rms_norm_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N, EPS = 189, 6144, 1e-6
    # Vendor standard mode (no head_dim attr): blockFactor = 1 -> one tile
    # per row; BF16 dtypeKey = 3, splitD = 0 (6144 <= ubFactor 10240) ->
    # tilingkey = 30.
    x = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    gamma = torch.randn(N, dtype=torch.bfloat16, device="npu")
    y = torch.empty_like(x)

    builder = ModelBuilder()
    builder.make_ascendc_rms_norm(x, gamma, y, rms_eps=EPS)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == M
    assert (args["numRow"], args["numCol"]) == (M, N)
    assert args["TILE_ROWS"] == 1
    assert args["tilingkey"] == 30
    assert len(resolved.packed_args) == 48
    print("[OK] ascendc_rms_norm codegen+tiling_data registered")

    builder.run(device_id=device_id)
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    ref = (xf * rstd * gamma.float()).to(torch.bfloat16)
    torch.testing.assert_close(ref, y, atol=2e-2, rtol=2e-2)
    print(f"[PASS] ascendc_rms_norm ({M}x{N}, bf16, eps={EPS})")


if __name__ == "__main__":
    main()
