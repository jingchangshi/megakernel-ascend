# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_batchmatmul_blade_auto
# CONDITION: ASCEND

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_batchmatmul_blade import (
    BATCH, M, N, K,
    check_result,
    make_inputs,
)


HARDWARE = "950"


def make_builder() -> ModelBuilder:
    """Create a deterministic analytical auto-tiling builder."""
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, op_id: int, *, op_src=None) -> None:
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[op_id]
    decision = builder.tiling_report()[op_id]
    assert "batchmatmul_compute(" in op_src
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.rationale
    assert decision.hardware_source == "pinned"
    for name, value in resolved.inner_block.items():
        assert f"{name}={value}" in op_src
    tile_m = resolved.tile_geometry["TILE_M"]
    tile_n = resolved.tile_geometry["TILE_N"]
    assert tile_m > 0 and tile_m % resolved.inner_block["BLOCK_SIZE_M"] == 0
    assert tile_n > 0 and tile_n % resolved.inner_block["BLOCK_SIZE_N"] == 0
    num_m = (M + tile_m - 1) // tile_m
    num_n = (N + tile_n - 1) // tile_n
    assert resolved.tilecnt == BATCH * num_m * num_n
    assert struct.unpack("<11i", resolved.packed_args) == (
        BATCH, M, N, K, (K + 31) // 32 * 32, (N + 15) // 16 * 16,
        (K + 63) // 64 * 2, tile_m, tile_n, num_m, num_n,
    )
    assert builder.tile_dependency_gap() is None


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    (a, b, scale_a, scale_b, output), cpu_inputs = make_inputs()
    builder = make_builder()
    op_id = builder.make_batchmatmul(a, b, scale_a, scale_b, output)
    source, op_src = compile_exported(builder)
    resolved = builder.tiling_table()[op_id]
    check_codegen(builder, source, op_id, op_src=op_src)

    builder.run(device_id=device_id)
    check_result(output, cpu_inputs)
    builder.finalize()
    print(f"[PASS] batchmatmul auto tiling precision check: {resolved.selection}")


if __name__ == "__main__":
    main()
