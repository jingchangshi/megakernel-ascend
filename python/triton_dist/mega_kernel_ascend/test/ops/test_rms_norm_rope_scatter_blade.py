# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel: make_rms_norm_rope_scatter -> codegen
# (op_id if/elif -> rms_norm_rope_scatter_compute) -> run -> torch reference.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_rope_scatter_blade

import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


# 37 rows is not a multiple of TILE_ROWS, so the last row window stays partial.
# The MLA widths are the shapes the Ascend C kernel is written for: a 512-wide
# kv_lora that normalizes and a 64-wide rope head that rotates.
ROW = 37
KV_HEAD = 512
ROPE_HEAD = 64
QUANT_TILE = 128
TILES = KV_HEAD // QUANT_TILE
SCALE_OFF = KV_HEAD + ROPE_HEAD * 2
PITCH = SCALE_OFF + TILES * 4
# More slots than rows, so most of the cache must survive untouched.
SLOTS = 64
RMS_EPS = 1e-6
# Pinned rather than left to the plugin baseline, so the assertions below check
# the contract instead of today's default-geometry policy.
TILE_ROWS = 8
# Every row window dispatches a norm tile and a rope tile.
TILECNT = 2 * cdiv(ROW, TILE_ROWS)
# The byte the cache is poisoned with before the run.
POISON = 0xCD
# The reference below stays exact while the cache holds E4M3, so the two agree
# to one step of the E4M3 grid. Above the smallest normal that step is a
# fraction of the value, one mantissa step wide.
FP8_ULP = 1.0 / 8
# Below it the grid turns uniform: E4M3 subnormals are spaced 2**-9 apart, so a
# relative bound shrinks to nothing exactly where the representation is
# coarsest, and the step has to be stated absolutely instead.
FP8_SUBNORMAL_STEP = 2.0 ** -9


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Assert the generated source and packed-args ABI, which need no device."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    block_n = resolved.inner_block["BLOCK_N"]
    block_r = resolved.inner_block["BLOCK_R"]
    block_t = resolved.inner_block["BLOCK_T"]

    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    # Derived from the resolved selection: codegen must inject what was chosen.
    assert (
        f"rms_norm_rope_scatter_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_N={block_n}, BLOCK_R={block_r}, "
        f"BLOCK_T={block_t}, EPSILON={RMS_EPS}, "
        f"KV_SIZE={KV_HEAD}, ROPE_SIZE={ROPE_HEAD})"
    ) in op_src
    assert "if dispatch_type == 0:" in src

    assert frozenset(resolved.inner_block) == {
        "BLOCK_N", "BLOCK_R", "BLOCK_T"}
    # One column block must reduce to exactly one quant scale, and a row's
    # scales must all fit the single run the kernel writes.
    assert block_n == QUANT_TILE
    assert block_t >= TILES
    assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
    # The pair count, not the row window count, is what gets dispatched.
    assert resolved.tilecnt == TILECNT
    assert resolved.tilecnt % 2 == 0
    # The pinned geometry must cover every row and leave a partial last window.
    assert (resolved.tilecnt // 2 - 1) * TILE_ROWS < ROW
    assert struct.unpack("<5i", resolved.packed_args) == (
        ROW, KV_HEAD, ROPE_HEAD, TILE_ROWS, PITCH)


def reference(x, gamma, sin, cos):
    """Return the kv, rope, and scale regions torch says each row produces.

    Shared with the auto test, so the row count comes from the activation
    rather than this module's pinned shape.
    """
    rows = x.shape[0]
    xf = x.to(torch.bfloat16).float()
    # -- norm half: sqrt then divide, matching the Ascend C operation order.
    kv = xf[:, :KV_HEAD]
    denom = torch.sqrt((kv * kv).mean(dim=-1, keepdim=True) + RMS_EPS)
    y = (kv / denom) * gamma.float().unsqueeze(0)
    tiled = y.to(torch.bfloat16).float().view(rows, TILES, QUANT_TILE)
    amax = tiled.abs().amax(dim=-1).clamp_min(1e-4)
    scale = amax / 448.0
    quant = (tiled / scale[..., None]).view(rows, KV_HEAD)

    # -- rope half: rotate split pairs, then interleave for the native cache ABI.
    rope = xf[:, KV_HEAD:]
    even, odd = rope[:, 0::2], rope[:, 1::2]
    half = ROPE_HEAD // 2
    cos_f, sin_f = cos.float(), sin.float()
    lo = even * cos_f[:, :half] - odd * sin_f[:, :half]
    hi = odd * cos_f[:, half:] + even * sin_f[:, half:]
    kr = torch.stack([lo, hi], dim=-1).flatten(-2).to(torch.bfloat16)
    return quant, kr, scale


def test_cpu_operands_rejected():
    """Reject an all-CPU operand set before registering the NPU kernel."""
    x = torch.zeros((2, KV_HEAD + ROPE_HEAD), dtype=torch.float32, device="cpu")
    gamma = torch.ones((KV_HEAD,), dtype=torch.bfloat16, device="cpu")
    sin = torch.zeros((2, ROPE_HEAD), dtype=torch.bfloat16, device="cpu")
    cos = torch.ones_like(sin)
    cache = torch.full((SLOTS, PITCH), POISON, dtype=torch.uint8, device="cpu")
    cache_index = torch.arange(2, dtype=torch.int64, device="cpu")
    try:
        ModelBuilder.make_rms_norm_rope_scatter(
            None, x, gamma, sin, cos, cache, cache_index, cache)
    except AssertionError as error:
        assert "rms_norm_rope_scatter requires all tensors on one NPU" in str(error)
    else:
        raise AssertionError("All-CPU operands were accepted")
    torch.testing.assert_close(cache, torch.full_like(cache, POISON))


def run_case(storage_dtype=torch.uint8):
    test_cpu_operands_rejected()
    device_id = 0
    torch.npu.set_device(device_id)
    torch.manual_seed(0)

    x = torch.randn(ROW, KV_HEAD + ROPE_HEAD, dtype=torch.float32, device="npu")
    x_ref = x.clone()
    gamma = torch.randn(KV_HEAD, dtype=torch.bfloat16, device="npu")
    sin = torch.randn(ROW, ROPE_HEAD, dtype=torch.bfloat16, device="npu")
    cos = torch.randn(ROW, ROPE_HEAD, dtype=torch.bfloat16, device="npu")
    # Scattered, non-contiguous slots so a kernel that ignores the index or
    # walks the wrong cache pitch lands on the wrong row.
    cache_index = torch.randperm(SLOTS, device="npu")[:ROW].to(torch.int64)
    # Poison the cache so an empty kernel, a wrong pitch, or a missed region
    # all fail instead of reading as zeros.
    cache = torch.full((SLOTS, PITCH), POISON, dtype=torch.uint8, device="npu")
    # Preserve the poisoned bytes while changing the descriptor. The input
    # uses the BSND shape from the AscendC schema, the output a byte view.
    storage = cache.view(storage_dtype).reshape(
        8, 8, 1, PITCH // torch.empty((), dtype=storage_dtype).element_size()
    )
    poisoned = cache.clone()

    builder = ModelBuilder()
    builder.make_rms_norm_rope_scatter(
        x,
        gamma,
        sin,
        cos,
        storage,
        cache_index,
        cache,
        rms_eps=RMS_EPS,
        TILE_ROWS=TILE_ROWS,
    )
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, op_src=op_src)

    print(f"[OK] megakernel rms_norm_rope_scatter codegen registered "
          f"rms_norm_rope_scatter_compute ({ROW}x{KV_HEAD + ROPE_HEAD}, fp32, "
          f"TILE_ROWS={TILE_ROWS} -> {TILECNT} paired tiles)")

    builder.run(device_id=device_id)
    builder.finalize()

    quant_ref, kr_ref, scale_ref = reference(x_ref, gamma, sin, cos)
    got = cache[cache_index]
    got_kv = got[:, :KV_HEAD].contiguous().view(torch.float8_e4m3fn).float()
    got_kr = got[:, KV_HEAD:SCALE_OFF].contiguous().view(torch.bfloat16)
    got_scale = got[:, SCALE_OFF:].contiguous().view(torch.float32)

    # The quantized bytes carry three mantissa bits, so agreement is to one
    # E4M3 step rather than bit for bit. Both bounds are needed: the relative
    # one covers normal values, the absolute one the uniform subnormal grid
    # underneath them, where a normalized column that quantizes near zero ends
    # up and where no relative bound has any width left.
    torch.testing.assert_close(got_kv, quant_ref,
                               atol=FP8_SUBNORMAL_STEP, rtol=FP8_ULP)
    torch.testing.assert_close(got_kr, kr_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_scale, scale_ref, atol=0.0, rtol=1e-5)

    # Slots no row scatters to must keep their poison: this is what catches a
    # cache pitch that disagrees with the row layout.
    touched = torch.zeros(SLOTS, dtype=torch.bool, device="npu")
    touched[cache_index] = True
    torch.testing.assert_close(cache[~touched], poisoned[~touched],
                               atol=0, rtol=0)
    # The activation is read-only.
    torch.testing.assert_close(x, x_ref, atol=0, rtol=0)

    print(
        f"[PASS] rms_norm_rope_scatter precision check passed "
        f"({ROW} rows -> {int(touched.sum())} of {SLOTS} cache slots, "
        f"pitch={PITCH}B, storage={storage_dtype})"
    )


def main():
    for dtype in (torch.uint8, torch.float8_e4m3fn, torch.bfloat16, torch.float32):
        run_case(dtype)


if __name__ == "__main__":
    main()
