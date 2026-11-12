# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_compact_active_experts -> auto tiling -> codegen.
# The static counterpart is test_compact_active_experts_blade.py.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_compact_active_experts_blade_auto
# CONDITION: ASCEND

import os

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops import test_compact_active_experts_blade
from triton_dist.mega_kernel_ascend.test.ops.test_compact_active_experts_blade import (
    BLOCK_N,
    CASE_SIZES,
    TILECNT,
)


# Pinned so the device-free build path is deterministic.
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert auto's single-tile selection and decision records without an NPU."""
    if op_src is None:
        op_src = src
    test_compact_active_experts_blade.check_codegen(builder, src, op_src=op_src)
    report = builder.tiling_report()
    assert len(report) == 2 * len(CASE_SIZES)
    for op_id in builder.tiling_table():
        decision = report[op_id]
        assert decision.origin == "provisional", decision.origin
        # Compaction has one fixed scan width and no outer tiling choice.
        # Auto selection must retain tile zero even for an empty input.
        assert decision.candidate_count == 1, decision.candidate_count
        assert decision.rationale
        assert decision.hardware_source == "pinned", decision.hardware_source


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    cases = test_compact_active_experts_blade.make_cases()
    builder = make_builder()
    try:
        for counts, output in cases:
            builder.make_compact_active_experts(counts, output)
        src, op_src = compile_exported(builder)
        check_codegen(builder, src, op_src=op_src)

        print(f"[OK] megakernel compact_active_experts auto tiling chose "
              f"BLOCK_N={BLOCK_N} -> {TILECNT} tile per op "
              f"(sizes={CASE_SIZES}, int32/int64)")
        print(src)

        test_compact_active_experts_blade.check_numerics(builder, cases, device_id)
    finally:
        builder.finalize()
    print("[OK] megakernel compact_active_experts auto numerical check passed")


if __name__ == "__main__":
    main()
