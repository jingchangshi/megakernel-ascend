# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_swiglu_group_quant -> auto tiling -> codegen.
# The static counterpart is test_swiglu_group_quant.py.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_group_quant_auto

import os

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.kernels.swiglu_group_quant import (
    column_pass,
)
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops import test_swiglu_group_quant
from triton_dist.mega_kernel_ascend.test.ops.test_swiglu_group_quant import (
    M,
    N,
)


# Pinned so the device-free build path is deterministic.
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert auto's resolved row and column blocks without an NPU."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    block_m = resolved.inner_block["BLOCK_M"]
    block_n = resolved.inner_block["BLOCK_N"]
    full, tail = column_pass(N, block_n)

    # The block is whichever one the spec offered: the AscendC-derived window
    # when the tiling ext is loadable, the operator default otherwise.  What
    # must hold either way is that the codegen bakes exactly that block and
    # that the column pass covers the whole width.
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert (
        "swiglu_group_quant_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={block_m}, BLOCK_N={block_n}, N_FULL={full}, "
        f"BLOCK_N_TAIL={tail}, CLAMP_LIMIT=0.0, HAS_CLAMP=0, "
        f"HAS_WEIGHT=0, WRITE_ORIGIN=1, HAS_GROUPS=0, N_COLS={N})"
    ) in op_src
    assert "if dispatch_type == 0:" in src
    assert full + tail >= N

    assert 0 < tile_rows <= M
    assert block_n % 32 == 0, block_n
    assert tile_rows % block_m == 0, (tile_rows, block_m)
    assert resolved.tilecnt == cdiv(M, tile_rows)
    assert (resolved.tilecnt - 1) * tile_rows < M

    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional", decision.origin
    assert decision.candidate_count > 1, decision.candidate_count
    assert decision.rationale
    assert decision.hardware_source == "pinned", decision.hardware_source


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    x = torch.randn(M, 2 * N, dtype=torch.bfloat16, device="npu")
    y = torch.empty(M, N, dtype=torch.float8_e4m3fn, device="npu")
    y_scale = torch.empty(M, (N + 31) // 32, dtype=torch.float8_e8m0fnu,
                          device="npu")
    y_origin = torch.empty(M, N, dtype=torch.bfloat16, device="npu")

    builder = make_builder()
    builder.make_swiglu_group_quant(x, y, y_scale, y_origin)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    resolved = builder.tiling_table()[0]
    print(f"[OK] megakernel swiglu_group_quant auto tiling chose "
          f"TILE_ROWS={resolved.tile_geometry['TILE_ROWS']}, "
          f"BLOCK_N={resolved.inner_block['BLOCK_N']} -> "
          f"{resolved.tilecnt} tiles ({M}x{2 * N}, bf16)")
    print(src)

    builder.run(device_id=device_id)
    builder.finalize()

    ref = test_swiglu_group_quant.swiglu_group_quant_ref(x)
    test_swiglu_group_quant.check_outputs("auto", y, y_scale, y_origin, ref)
    print("[OK] megakernel swiglu_group_quant auto numerical check passed")


if __name__ == "__main__":
    main()
