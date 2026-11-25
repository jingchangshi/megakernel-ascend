# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel test: make_moe_finalize_routing_v2 -> run -> CPU reference.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_finalize_routing_v2_blade
# CONDITION: ASCEND

"""MoE finalize routing NPU checks against a CPU reference.

Covers the standard skip + routed-weighted-sum path (with optional bias and
skip2), the GLM decode path (BF16 activations with FP32 scales and
round_routed_before_skip, no bias as in the AscendC registration), both
supported ``src_to_dst`` layouts (drop_pad_mode 0 column-major ``[K,
tokens]`` and drop_pad_mode 2 row-major ``[tokens, K]``), and dropped
slots (``src_to_dst == -1`` whose whole routed term is skipped).
"""

import argparse
import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions


INVALID_ROW_INDEX = -1


# name: (tokens, hidden, topk, num_experts, act dtype, scale dtype,
#        has_bias, has_skip2, round_routed, drop_pad_mode, dropped slots)
CASES = {
    "empty": (0, 128, 4, 4, torch.bfloat16, torch.float32, False, False, True, 0, 0),
    "glm": (8, 6144, 8, 4, torch.bfloat16, torch.float32, False, False, True, 0, 0),
    "cut_h_tail": (8, 3136, 3, 6, torch.float32, torch.float32, True, True, False, 2, 3),
    "mixed": (8, 128, 2, 4, torch.bfloat16, torch.bfloat16, False, True, False, 0, 0),
    "fp32": (10, 513, 4, 8, torch.float32, torch.float32, True, True, False, 0, 0),
    "mode2": (12, 96, 3, 4, torch.bfloat16, torch.float32, True, False, False, 2, 5),
    "drop": (8, 64, 4, 4, torch.bfloat16, torch.bfloat16, False, False, False, 0, 3),
}


def _make_src_to_dst(drop_pad_mode, tokens, topk, expanded_len, generator, drops=0):
    """Build the source-row map for drop_pad_mode 0 or 2.

    The logical ``[tokens, topk]`` matrix holds a random permutation of the
    expanded rows; ``drops`` random slots are set to ``-1`` (dropped, the
    whole routed term is skipped).  Mode 0 flattens it column-major
    (``[K, tokens]``, the Ascend reference layout), mode 2 row-major.
    """
    logical = torch.randperm(expanded_len, generator=generator).to(torch.int32)
    logical = logical.reshape(tokens, topk)
    if drops:
        flat = logical.reshape(-1)
        victims = torch.randperm(flat.numel(), generator=generator)[:drops]
        flat[victims] = INVALID_ROW_INDEX
    if drop_pad_mode == 0:
        return logical.t().contiguous().reshape(-1)
    return logical.reshape(-1)


def _round_to_dtype(value, dtype):
    """Round to ``dtype`` and back to FP32, mirroring the kernel's casts."""
    if dtype == torch.bfloat16:
        return value.bfloat16().float()
    return value


def golden_moe_finalize_routing_v2(
    expanded_x,
    src_to_dst,
    skip1,
    skip2,
    bias,
    scales,
    expert,
    tokens,
    topk,
    *,
    drop_pad_mode=0,
    round_routed=False,
    moe_scale=2.5,
):
    """CPU FP32 reference for moe_finalize_routing_v2 (drop_pad_mode 0/2).

    Mirrors the kernel exactly: plain path seeds the accumulator with the
    skips, the round-routed path accumulates the routed sum first and adds
    the skips after the round -> scale -> round chain; dropped slots
    (src_to_dst == -1) contribute nothing.
    """
    if drop_pad_mode == 0:
        dst = src_to_dst.reshape(topk, tokens).t()  # column-major [K, tokens]
    else:
        dst = src_to_dst.reshape(tokens, topk)  # row-major [tokens, K]
    hidden = expanded_x.shape[-1]
    acc = torch.zeros((tokens, hidden), dtype=torch.float32)
    if not round_routed:
        if skip1 is not None:
            acc = acc + skip1.float()
        if skip2 is not None:
            acc = acc + skip2.float()
    for k in range(topk):
        rows = dst[:, k]
        valid = (rows >= 0).float()
        weight = scales[:, k].float()
        term = expanded_x[rows.clamp(min=0)].float() * valid[:, None]
        if bias is not None:
            term = term + bias[expert[:, k].clamp(min=0)].float() * valid[:, None]
        acc = acc + weight[:, None] * term
    if round_routed:
        routed = _round_to_dtype(acc, expanded_x.dtype)
        routed = routed * moe_scale
        routed = _round_to_dtype(routed, expanded_x.dtype)
        acc = routed
        if skip1 is not None:
            acc = acc + skip1.float()
        if skip2 is not None:
            acc = acc + skip2.float()
    return acc.to(expanded_x.dtype)


def check_codegen(builder, src, op_id, *, dtype, cut_h=False, op_src=None):
    """Assert the generated dispatch and the compiled inner block.

    Kept device-free so the same checks run before the NPU numerical result is
    read back, mirroring the other *_blade tests.
    """
    if op_src is None:
        op_src = src
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "moe_finalize_routing_v2_compute(ios, args, tileid, tilecnt" in op_src
    dispatch_type = builder._op_table[op_id].dispatch_type
    # A dispatch type appears in exactly one branch; `if` also matches `elif`.
    assert f"if dispatch_type == {dispatch_type}:" in src
    expected_dtype = (
        "tl.bfloat16" if dtype == torch.bfloat16 else "tl.float32")
    assert f"DTYPE={expected_dtype}" in op_src
    resolved = builder.tiling_table()[op_id]
    if cut_h:
        assert resolved.inner_block == {"BLOCK_M": 1, "BLOCK_H": 2048}
        args = resolved.runtime.args
        assert resolved.tilecnt == args["M"] * ((args["H"] + 2047) // 2048)
    else:
        assert resolved.inner_block == {"BLOCK_M": 8, "BLOCK_H": 256}


def test_finalize_indirect_input_footprints():
    from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_finalize_routing_v2 import MOE_FINALIZE_ROUTING_V2
    from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TilingProblem, TilingRequest, resolve_tiling

    spec = MOE_FINALIZE_ROUTING_V2
    for m, h, workers, width in ((2, 96, 24, 96), (8, 3136, 24, 2048), (32, 8192, 56, 2048)):
        # K=1 still permits a permutation over all source and bias rows.
        data = torch.empty(m, h)
        rows = torch.empty(m, dtype=torch.int32)
        inputs = [data, rows, data, data, data, torch.empty(m, 1), rows.view(m, 1)]
        problem = TilingProblem("moe_finalize_routing_v2", inputs, [data], None, workers, {})
        resolved = resolve_tiling(spec, problem, TilingRequest())
        columns = (h + width - 1) // width
        assert resolved.tilecnt == m * columns
        for tile in range(resolved.tilecnt):
            row, stripe = divmod(tile, columns)
            col = stripe * width
            extent = min(width, h - col)
            out = spec.tile_footprint(resolved, tile, data, role="output")
            assert (out.start_indices, out.sizes) == ((row, col), (1, extent))
            for index in (0, 4):
                read = spec.tile_footprint(resolved, tile, data, index=index)
                assert (read.start_indices, read.sizes) == ((0, col), (m, extent))


def test_finalize_empty_dispatch():
    from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_finalize_routing_v2 import MOE_FINALIZE_ROUTING_V2
    from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TilingProblem, TilingRequest, resolve_tiling

    spec = MOE_FINALIZE_ROUTING_V2
    out = torch.empty(0, 128)
    rows = torch.empty(0, dtype=torch.int32)
    placeholder = torch.empty(1, 128)
    scales = torch.empty(0, 4)
    inputs = [out, rows, placeholder, placeholder, placeholder, scales, rows.reshape(0, 1)]
    for scales_null, expected_k in ((False, 4), (True, 0)):
        attrs = dict(skip1_null=1, skip2_null=1, bias_null=1, scales_null=int(scales_null))
        problem = TilingProblem("moe_finalize_routing_v2", inputs, [out], None, 24, attrs)
        resolved = resolve_tiling(spec, problem, TilingRequest())
        assert resolved.tilecnt == 1 and resolved.runtime.args["K"] == expected_k
        assert spec.estimate_work(problem, resolved.selection, resolved.runtime).tile_volume == 0
        for i, tensor in enumerate(inputs):
            assert not any(spec.tile_footprint(resolved, 0, tensor, index=i).sizes)
        assert not any(spec.tile_footprint(resolved, 0, out, role="output").sizes)


def _noncontiguous_2d(shape, dtype, device):
    """A non-contiguous view with exactly ``shape`` (``.t()`` of the reverse).

    ``x.t().t()`` would *not* work here: transposing twice restores the
    original row-major strides, so the view stays contiguous.  Reversing the
    dimensions first and transposing once leaves strides ``(1, shape[0])``,
    which only matches the expected ``(shape[1], 1)`` when a dimension is 1.
    """
    assert len(shape) == 2 and shape[0] > 1 and shape[1] > 1, shape
    view = torch.randn(shape[1], shape[0], dtype=dtype, device=device).t()
    assert not view.is_contiguous(), (
        f"test bug: {shape} view came out contiguous")
    return view


def check_rejects_noncontiguous(device_id=0):
    """The builder must refuse operands the kernel would address wrongly.

    The compute kernel walks every operand with ``row * H + h`` (and
    ``k * M`` / ``rows * K``) offsets, so a non-contiguous view (transpose,
    slice, expand) must be rejected at the entry point instead of silently
    reading or writing the wrong elements.  Runs on the NPU only to get
    device tensors; the checks themselves are host-side.
    """
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"

    tokens, hidden, topk, experts = 6, 32, 2, 4
    dtype = torch.bfloat16
    expanded_len = tokens * topk

    expanded_x = torch.randn(expanded_len, hidden, dtype=dtype, device=device)
    src_to_dst = torch.arange(expanded_len, dtype=torch.int32, device=device)
    out = torch.empty(tokens, hidden, dtype=dtype, device=device)
    expert = torch.randint(0, experts, (tokens, topk), dtype=torch.int32, device=device)
    scales = torch.randn(tokens, topk, dtype=torch.float32, device=device)

    def builder():
        return ModelBuilder(tiling_options=TilingOptions(prune=False))

    bad_expanded_x = _noncontiguous_2d((expanded_len, hidden), dtype, device)
    bad_out = _noncontiguous_2d((tokens, hidden), dtype, device)
    bad_skip1 = _noncontiguous_2d((tokens, hidden), dtype, device)
    bad_scales = _noncontiguous_2d((tokens, topk), torch.float32, device)
    # ``[:, ::2]`` halves the last dimension and leaves a row stride of 2.
    bad_bias = torch.randn(experts, hidden * 2, dtype=dtype, device=device)[:, ::2]
    assert not bad_bias.is_contiguous(), "test bug: bias view came out contiguous"
    # A 1-D column of a 2-D map is a valid row map whose stride is 2, not 1.
    bad_row_map = torch.arange(
        expanded_len * 2, dtype=torch.int32, device=device
    ).reshape(expanded_len, 2)[:, 0]
    assert not bad_row_map.is_contiguous(), "test bug: row map came out contiguous"

    cases = {
        "expanded_x": dict(
            expanded_x=bad_expanded_x,
            expanded_src_to_dst_row=src_to_dst,
            out=out,
        ),
        "expanded_src_to_dst_row": dict(
            expanded_x=expanded_x,
            expanded_src_to_dst_row=bad_row_map,
            out=out,
        ),
        "out": dict(
            expanded_x=expanded_x,
            expanded_src_to_dst_row=src_to_dst,
            out=bad_out,
        ),
        "skip1": dict(
            expanded_x=expanded_x,
            expanded_src_to_dst_row=src_to_dst,
            out=out,
            skip1=bad_skip1,
        ),
        # bias needs its expert map, otherwise the earlier shape checks raise.
        "bias": dict(
            expanded_x=expanded_x,
            expanded_src_to_dst_row=src_to_dst,
            out=out,
            bias=bad_bias,
            expert_for_source_row=expert,
            scales=scales,
        ),
        "scales": dict(
            expanded_x=expanded_x,
            expanded_src_to_dst_row=src_to_dst,
            out=out,
            scales=bad_scales,
        ),
    }
    for name, kwargs in cases.items():
        try:
            builder().make_moe_finalize_routing_v2(**kwargs)
        except AssertionError as exc:
            assert "contiguous" in str(exc), (
                f"expected a contiguity message for {name}, got: {exc}")
        else:
            raise AssertionError(
                f"make_moe_finalize_routing_v2 must reject a non-contiguous {name}")

    # Cross-device operands must be rejected too: the kernel would hand the
    # runtime a pointer from another device.  With a single visible device the
    # check is a no-op, so only assert the rejection when a second one exists.
    other_device = 1 if torch.npu.device_count() > 1 else device_id
    if other_device != device_id:
        try:
            builder().make_moe_finalize_routing_v2(
                expanded_x,
                src_to_dst,
                out,
                skip1=torch.randn(tokens, hidden, dtype=dtype,
                                  device=f"npu:{other_device}"),
            )
        except AssertionError as exc:
            assert "device" in str(exc), (
                f"expected a device message, got: {exc}")
        else:
            raise AssertionError(
                "make_moe_finalize_routing_v2 must reject cross-device operands")
    print("[PASS] non-contiguous / cross-device operands are rejected")


def run_case(case="mixed", device_id=0, *, tile_rows=None):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    generator = torch.Generator().manual_seed(0)

    (tokens, hidden, topk, experts, dtype, scale_dtype, has_bias, has_skip2,
     round_routed, drop_pad_mode, drops) = CASES[case]
    expanded_len = tokens * topk
    moe_scale = 2.5

    expanded_x = torch.randn(expanded_len, hidden, dtype=dtype, generator=generator).to(device)
    src_to_dst = _make_src_to_dst(
        drop_pad_mode, tokens, topk, expanded_len, generator, drops
    ).to(device)
    skip1 = torch.randn(tokens, hidden, dtype=dtype, generator=generator).to(device)
    skip2 = (
        torch.randn(tokens, hidden, dtype=dtype, generator=generator).to(device)
        if has_skip2
        else None
    )
    bias = (
        torch.randn(experts, hidden, dtype=dtype, generator=generator).to(device)
        if has_bias
        else None
    )
    scales = torch.randn(tokens, topk, dtype=scale_dtype, generator=generator).to(device)
    expert = (
        torch.randint(0, experts, (tokens, topk), dtype=torch.int32, generator=generator).to(device)
        if has_bias
        else None
    )
    out = torch.full((tokens, hidden), float("nan"), dtype=dtype, device=device)

    expanded_cpu = expanded_x.cpu()
    src_cpu = src_to_dst.cpu()
    skip1_cpu = skip1.cpu()
    skip2_cpu = skip2.cpu() if skip2 is not None else None
    bias_cpu = bias.cpu() if bias is not None else None
    scales_cpu = scales.cpu()
    expert_cpu = expert.cpu() if expert is not None else None
    reference = golden_moe_finalize_routing_v2(
        expanded_cpu,
        src_cpu,
        skip1_cpu,
        skip2_cpu,
        bias_cpu,
        scales_cpu,
        expert_cpu,
        tokens,
        topk,
        drop_pad_mode=drop_pad_mode,
        round_routed=round_routed,
        moe_scale=moe_scale,
    )

    builder = ModelBuilder(tiling_options=TilingOptions(prune=False))
    tiling_fields = {"TILE_ROWS": tile_rows} if tile_rows else {}
    try:
        op_id = builder.make_moe_finalize_routing_v2(
            expanded_x,
            src_to_dst,
            out,
            skip1=skip1,
            skip2=skip2,
            bias=bias,
            scales=scales,
            expert_for_source_row=expert,
            drop_pad_mode=drop_pad_mode,
            round_routed_before_skip=round_routed,
            moe_scale=moe_scale,
            **tiling_fields,
        )
        resolved = builder.tiling_table()[op_id]
        print(
            f"[TILING] TILE_ROWS={dict(resolved.tile_geometry)['TILE_ROWS']}, "
            f"tilecnt={resolved.tilecnt}"
        )
        src, op_src = compile_exported(builder)
        check_codegen(builder, src, op_id, dtype=dtype, cut_h=case in ("glm", "cut_h_tail") and tile_rows in (None, 1), op_src=op_src)
        # Blade launches on its own stream; finish input preparation first.
        torch.npu.synchronize()
        builder.run(device_id=device_id)

        tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(out.cpu(), reference, rtol=tolerance, atol=tolerance)
        print(f"[PASS] {case}: {tokens}x{topk}x{hidden} ({dtype}, scales={scale_dtype}, "
              f"bias={has_bias}, skip2={has_skip2}, round_routed={round_routed}, "
              f"drop_pad_mode={drop_pad_mode}, drops={drops})")
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), default="mixed",
                        help="which case to run (default: %(default)s)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tile-rows", type=int, default=None)
    options = parser.parse_args()
    test_finalize_indirect_input_footprints()
    test_finalize_empty_dispatch()
    # Exactly one launch per process: the blade driver keeps process-global
    # device state and only supports a single in-process launch, and the CI
    # device is healthiest for single-launch runs (multi-launch tests, even
    # subprocess-isolated, flake there).  Run the full case matrix locally
    # with ``--case``.
    check_rejects_noncontiguous(options.device)
    run_case(options.case, options.device, tile_rows=options.tile_rows)


if __name__ == "__main__":
    main()
