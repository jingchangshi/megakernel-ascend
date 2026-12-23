# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_rms_norm_rope_scatter -> auto tiling -> codegen.
# The static counterpart is test_rms_norm_rope_scatter_blade.py.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_rope_scatter_blade_auto

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TileFootprint,
    TilingOptions,
)
from triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_rope_scatter_blade import (
    FP8_SUBNORMAL_STEP,
    FP8_ULP,
    KV_HEAD,
    POISON,
    QUANT_TILE,
    RMS_EPS,
    ROPE_HEAD,
    SCALE_OFF,
    PITCH,
    reference,
)


# Deliberately different from the static test's 37 rows: that one pins a
# partial tail window, this one needs a row count the geometry search can
# actually choose between.
ROW = 200
SLOTS = 320
# Pinned so the device-free build path is deterministic.
HARDWARE = "950"


def make_builder() -> ModelBuilder:
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert auto's resolved geometry and its search, without an NPU."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    block_n = resolved.inner_block["BLOCK_N"]
    block_r = resolved.inner_block["BLOCK_R"]
    block_t = resolved.inner_block["BLOCK_T"]

    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert (
        f"rms_norm_rope_scatter_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_N={block_n}, BLOCK_R={block_r}, "
        f"BLOCK_T={block_t}, EPSILON={RMS_EPS}, "
        f"KV_SIZE={KV_HEAD}, ROPE_SIZE={ROPE_HEAD})"
    ) in op_src
    assert "if dispatch_type == 0:" in src

    # Invariants of whatever the search picked, not the value it picked.
    assert 0 < tile_rows <= ROW
    assert block_n == QUANT_TILE
    assert block_r >= ROPE_HEAD
    assert block_t >= KV_HEAD // QUANT_TILE
    assert resolved.tilecnt == 2 * cdiv(ROW, tile_rows)
    assert (resolved.tilecnt // 2 - 1) * tile_rows < ROW

    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional", decision.origin
    # The spec exposes a single one-row window; auto still records provenance.
    assert decision.candidate_count == 1, decision.candidate_count
    assert decision.rationale
    assert decision.hardware_source == "pinned", decision.hardware_source


def test_paired_activation_windows():
    for m in (1, 8, 120):
        builder = make_builder()
        try:
            x = torch.empty((m, KV_HEAD + ROPE_HEAD))
            gamma = torch.empty(KV_HEAD, dtype=torch.bfloat16)
            sin = torch.empty((m, ROPE_HEAD), dtype=torch.bfloat16)
            slots = torch.empty(m, dtype=torch.int64)
            cache = torch.empty((m, PITCH), dtype=torch.uint8)
            op = builder._register_op(
                "rms_norm_rope_scatter", [[x, gamma, sin, torch.empty_like(sin), cache, slots], [cache]],
                extra_params={"rms_eps": RMS_EPS},
            )
            assert builder.tiling_table()[op].tilecnt == 2 * m
            for tile in range(2 * m):
                row, odd = divmod(tile, 2)
                col = KV_HEAD if m == 120 and odd else 0
                width = (ROPE_HEAD if odd else KV_HEAD) if m == 120 else KV_HEAD + ROPE_HEAD
                assert builder._tile_footprint(op, tile, x, role="input", index=0) == TileFootprint(
                    (row, col), (1, width))
        finally:
            builder.finalize()


def main():
    test_paired_activation_windows()
    device_id = 0
    torch.npu.set_device(device_id)
    torch.manual_seed(0)

    x = torch.randn(ROW, KV_HEAD + ROPE_HEAD, dtype=torch.float32, device="npu")
    x_ref = x.clone()
    gamma = torch.randn(KV_HEAD, dtype=torch.bfloat16, device="npu")
    sin = torch.randn(ROW, ROPE_HEAD, dtype=torch.bfloat16, device="npu")
    cos = torch.randn(ROW, ROPE_HEAD, dtype=torch.bfloat16, device="npu")
    cache_index = torch.randperm(SLOTS, device="npu")[:ROW].to(torch.int64)
    cache = torch.full((SLOTS, PITCH), POISON, dtype=torch.uint8, device="npu")
    poisoned = cache.clone()

    builder = make_builder()
    builder.make_rms_norm_rope_scatter(x, gamma, sin, cos, cache, cache_index,
                                       cache, rms_eps=RMS_EPS)
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    resolved = builder.tiling_table()[0]
    print(f"[OK] megakernel rms_norm_rope_scatter auto tiling chose "
          f"TILE_ROWS={resolved.tile_geometry['TILE_ROWS']} -> "
          f"{resolved.tilecnt} paired tiles ({ROW} rows, fp32)")

    builder.run(device_id=device_id)
    builder.finalize()

    quant_ref, kr_ref, scale_ref = reference(x_ref, gamma, sin, cos)
    got = cache[cache_index]
    got_kv = got[:, :KV_HEAD].contiguous().view(torch.float8_e4m3fn).float()
    got_kr = got[:, KV_HEAD:SCALE_OFF].contiguous().view(torch.bfloat16)
    got_scale = got[:, SCALE_OFF:].contiguous().view(torch.float32)

    torch.testing.assert_close(got_kv, quant_ref,
                               atol=FP8_SUBNORMAL_STEP, rtol=FP8_ULP)
    torch.testing.assert_close(got_kr, kr_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_scale, scale_ref, atol=0.0, rtol=1e-5)

    touched = torch.zeros(SLOTS, dtype=torch.bool, device="npu")
    touched[cache_index] = True
    torch.testing.assert_close(cache[~touched], poisoned[~touched],
                               atol=0, rtol=0)
    torch.testing.assert_close(x, x_ref, atol=0, rtol=0)

    print("[OK] megakernel rms_norm_rope_scatter auto numerical check passed")


if __name__ == "__main__":
    main()
