# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for scatter_update: codegen
# (ascendc_scatter_update_compute) + ScatterUpdateTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (exact in-place row overwrite).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_scatter_update

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_scatter_update.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("totalRows", "rowSize", "updateRows", "indicesDim", "dtypeSize", "dtypeKey", "TILE_ROWS", "numCores", "isFp8"))
    assert spec.contract.packed_size == 36
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_scatter_update_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    M, N, K = 64, 128, 8
    data = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    indices = torch.randint(0, M, (K, 1), dtype=torch.int64, device="npu")
    updates = torch.randn(K, N, dtype=torch.bfloat16, device="npu")
    ref = data.clone()
    ref[indices.flatten()] = updates

    builder = ModelBuilder()
    builder.make_ascendc_scatter_update(data, indices, updates)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == args["numCores"] == 1
    assert (args["totalRows"], args["rowSize"], args["updateRows"]) == (
        M, N, K)
    assert args["dtypeKey"] == 2 and args["isFp8"] == 0  # BF16
    assert resolved.packed_args == struct.pack(
        "<9i", M, N, K, 1, 2, 2, K, 1, 0)
    print("[OK] ascendc_scatter_update codegen+tiling_data registered")

    builder.run(device_id=device_id)
    torch.testing.assert_close(ref, data, atol=0, rtol=0)
    print(f"[PASS] ascendc_scatter_update (in-place, {K} rows into {M}x{N})")


if __name__ == "__main__":
    main()
