# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel test: make_moe_finalize_routing_v2 -> auto tiling -> codegen.
#
# Counterpart of test_moe_finalize_routing_v2_blade.py using searched tiling.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_finalize_routing_v2_blade_auto
# CONDITION: ASCEND

import os
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_moe_finalize_routing_v2_blade import (
    _make_src_to_dst,
    golden_moe_finalize_routing_v2,
)


TOKENS, HIDDEN, TOPK, EXPERTS = 53, 257, 2, 4
MOE_SCALE = 2.5
# Pinned so the device-free build path is deterministic.
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    """Auto tiling against a fixed profile, matching the other *_auto tests."""
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert generated source and resolved tiling without a device."""
    if op_src is None:
        op_src = src
    assert "moe_finalize_routing_v2_compute(ios, args, tileid, tilecnt" in op_src
    assert "if dispatch_type == 0:" in src

    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert resolved.inner_block == {"BLOCK_M": 8, "BLOCK_H": 256}
    assert 0 < tile_rows <= TOKENS
    assert resolved.tilecnt == cdiv(TOKENS, tile_rows)
    # Mixed case: skip1/skip2/scales present, bias absent, plain routing.
    assert struct.unpack("<9i", resolved.packed_args) == (
        TOKENS, HIDDEN, TOPK, tile_rows, 0, 0, 1, 0, 0)

    # More than one candidate proves the search path was exercised.
    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional", decision.origin
    assert decision.candidate_count > 1, decision.candidate_count
    assert decision.hardware_source == "pinned", decision.hardware_source


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    generator = torch.Generator().manual_seed(0)

    dtype = torch.bfloat16
    expanded_len = TOKENS * TOPK
    expanded_x = torch.randn(
        expanded_len, HIDDEN, dtype=dtype, generator=generator).to("npu")
    src_to_dst = _make_src_to_dst(
        0, TOKENS, TOPK, expanded_len, generator).to("npu")
    skip1 = torch.randn(
        TOKENS, HIDDEN, dtype=dtype, generator=generator).to("npu")
    skip2 = torch.randn(
        TOKENS, HIDDEN, dtype=dtype, generator=generator).to("npu")
    scales = torch.randn(
        TOKENS, TOPK, dtype=dtype, generator=generator).to("npu")
    out = torch.full((TOKENS, HIDDEN), float("nan"), dtype=dtype, device="npu")

    reference = golden_moe_finalize_routing_v2(
        expanded_x.cpu(), src_to_dst.cpu(), skip1.cpu(), skip2.cpu(),
        None, scales.cpu(), None, TOKENS, TOPK,
        drop_pad_mode=0, round_routed=False, moe_scale=MOE_SCALE)

    builder = make_builder()
    builder.make_moe_finalize_routing_v2(
        expanded_x, src_to_dst, out,
        skip1=skip1, skip2=skip2, scales=scales,
        drop_pad_mode=0, round_routed_before_skip=False, moe_scale=MOE_SCALE)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)
    builder.run(device_id=device_id)
    builder.finalize()

    tolerance = 2e-2
    torch.testing.assert_close(
        out.cpu(), reference, rtol=tolerance, atol=tolerance)
    print(f"[PASS] moe_finalize_routing_v2 auto-tiling precision check passed "
          f"({TOKENS}x{TOPK}x{HIDDEN}, bf16)")


if __name__ == "__main__":
    main()
