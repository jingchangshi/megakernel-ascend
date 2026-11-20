# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_add

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

M, N = 128, 256
# Vendor geometry for M=128 (the C++ AddTilingFunc: blockRows =
# ceil(128 / min(128, 24)) = 6 -> cdiv(128, 6) = 22 tiles). The value is
# pinned by make_ascendc_add from the ext and forwarded verbatim by the
# transparent-forward resolve; there is no TILE_ROWS parameter to override
# it (repinning desynchronizes tilecnt from the launch width and leaves
# tiles unexecuted).
TILE_ROWS, TILECNT = 6, 22
BF16_KEY = 3   # AddOpTilingData.dtypeKey: 1=FP16 2=F32 3=BF16 4=I32 5=I64


# ---- device-free checks ------------------------------------------------------


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext.

    Field-value semantics (dtypeKey mapping, broadcast modes) live in the
    ext's AddTilingFunc and are covered by test_add_tiling_cpp.py and the
    e2e check below (resolve forwards them verbatim).
    """
    # Packed ABI == device struct AddOpTilingData (dtypeKey LAST -- the real
    # blade op_host/add_tiling.h order)
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_add.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == ("M", "N", "TILE_ROWS", "x2Broadcast", "dtypeKey")
    assert spec.contract.packed_size == 20
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_add_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def check_tiling_data(builder: ModelBuilder, x2_broadcast: int) -> None:
    """Resolved runtime args must be AddOpTilingData, field-exact."""
    resolved = builder.tiling_table()[0]
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    assert resolved.tilecnt == TILECNT
    args = resolved.runtime.args
    assert args["dtypeKey"] == BF16_KEY
    assert (args["M"], args["N"], args["TILE_ROWS"]) == (M, N, TILE_ROWS)
    assert args["x2Broadcast"] == x2_broadcast
    # PackedLayout.pack validates the exact key set, so byte equality here is
    # an end-to-end ABI check against the device struct layout (dtypeKey last).
    assert resolved.packed_args == struct.pack(
        "<5i", M, N, TILE_ROWS, x2_broadcast, BF16_KEY)
    assert len(resolved.packed_args) == 20


# ---- NPU end-to-end ----------------------------------------------------------


def run_case(lhs, rhs, out, x2_broadcast: int, tag: str, device_id: int):
    builder = ModelBuilder()
    builder.make_ascendc_add(lhs, rhs, out)  # default geometry, like make_add
    builder.compile()
    check_codegen(builder._dsl_src)
    check_tiling_data(builder, x2_broadcast)
    print(f"[OK] ascendc_add codegen+tiling_data registered ({tag})")

    builder.run(device_id=device_id)

    ref = lhs + rhs
    torch.testing.assert_close(ref, out, atol=0, rtol=0)
    print(f"[PASS] ascendc_add {tag} ({M}x{N}, bf16, x2Broadcast={x2_broadcast})")


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()

    lhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")

    # case 1: same-shape rhs (x2Broadcast = 0)
    rhs = torch.randn(M, N, dtype=torch.bfloat16, device="npu")
    out = torch.empty_like(lhs)
    run_case(lhs, rhs, out, 0, "same-shape", device_id)

    # case 2: rhs [1, N] row broadcast (x2Broadcast = 1)
    rhs_b = torch.randn(1, N, dtype=torch.bfloat16, device="npu")
    out_b = torch.empty_like(lhs)
    run_case(lhs, rhs_b, out_b, 1, "broadcast", device_id)


if __name__ == "__main__":
    main()
