# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel test: make_moe_finalize_routing_v2 -> run -> CPU reference.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_finalize_routing_v2_blade
# CONDITION: ASCEND

"""CutH BF16 Top-8 device checks, including decode, prefill, column tails and dropped routes."""

import argparse
import ast
import os
import struct

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


INVALID_ROW_INDEX = -1


# tokens, hidden width, top-k, number of dropped routes
CASES = {
    "empty": (0, 128, 4, 0),
    "decode": (1, 6144, 8, 0),
    "glm": (8, 6144, 8, 0),
    "cut_h_tail": (8, 3136, 8, 3),
    "drop": (27, 6144, 8, 3),
    "auto": (53, 6144, 8, 3),
    "prefill": (120, 7168, 8, 0),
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


def check_codegen(builder, src, op_id, *, op_src):
    resolved = builder.tiling_table()[op_id]
    width = resolved.inner_block["BLOCK_H"]
    task = builder._op_table[op_id]
    expected = {"WIDTH": width, "TOP_K": 8, "SKIP1_NULL": bool(task.extra_params["skip1_null"])}
    calls = [node for node in ast.walk(ast.parse(op_src)) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "moe_finalize_routing_v2_compute"]
    assert any({kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg in expected} == expected
               for call in calls), f"missing CutH call with {expected}"
    assert f"if dispatch_type == {builder._op_table[op_id].dispatch_type}:" in src
    args = struct.unpack("<29q", resolved.packed_args)
    assert args[1] == resolved.tilecnt and args[21] == 20033
    assert args[13] == resolved.tile_geometry["TILE_ROWS"]
    assert width == 1 << (max(1, args[6], args[7]) - 1).bit_length()


def test_finalize_indirect_input_footprints():
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import ShapeTensor
    from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_finalize_routing_v2 import MOE_FINALIZE_ROUTING_V2

    builder = ModelBuilder(hardware=HardwareProfile.pinned("950"))
    try:
        for tokens, hidden in ((1, 6144), (27, 6144), (120, 7168)):
            expanded = ShapeTensor((tokens * 8, hidden))
            op = builder.make_moe_finalize_routing_v2(
                expanded, ShapeTensor((tokens * 8,), torch.int32), ShapeTensor((tokens, hidden)),
                skip1=ShapeTensor((tokens, hidden)), scales=ShapeTensor((tokens, 8), torch.float32),
                round_routed_before_skip=True)
            resolved = builder.tiling_table()[op]
            for tile in range(resolved.tilecnt):
                # Any source row can appear in this tile's runtime permutation.
                read = MOE_FINALIZE_ROUTING_V2.tile_footprint(resolved, tile, expanded, index=0)
                assert read.start_indices[0] == 0 and read.sizes[0] == tokens * 8
    finally:
        builder.finalize()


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

    The CutH kernel reads K-major row indices and contiguous hidden columns.
    A non-contiguous view (transpose,
    slice, expand) must be rejected at the entry point instead of silently
    reading or writing the wrong elements.  Runs on the NPU only to get
    device tensors; the checks themselves are host-side.
    """
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"

    tokens, hidden, topk = 8, 6144, 8
    expanded_len = tokens * topk
    def bf16(shape):
        return torch.empty(shape, dtype=torch.bfloat16, device=device)

    valid = dict(expanded_x=bf16((expanded_len, hidden)),
                 expanded_src_to_dst_row=torch.arange(expanded_len, dtype=torch.int32, device=device),
                 out=bf16((tokens, hidden)), skip1=bf16((tokens, hidden)),
                 scales=torch.empty(tokens, topk, dtype=torch.float32, device=device),
                 round_routed_before_skip=True)
    builder = ModelBuilder(hardware=HardwareProfile.pinned("950"))
    try:
        for name in ("expanded_x", "expanded_src_to_dst_row", "out", "skip1", "scales"):
            operand = valid[name]
            if operand.ndim == 1:
                view = torch.arange(expanded_len*2, dtype=operand.dtype, device=device)[::2]
            else:
                view = _noncontiguous_2d(operand.shape, operand.dtype, device)
            try:
                builder.make_moe_finalize_routing_v2(**{**valid, name: view})
            except AssertionError as exc:
                assert "contiguous" in str(exc), str(exc)
            else:
                raise AssertionError(f"accepted non-contiguous {name}")
        if torch.npu.device_count() > 1:
            other = 0 if device_id else 1
            try:
                skip = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=f"npu:{other}")
                builder.make_moe_finalize_routing_v2(**{**valid, "skip1": skip})
            except AssertionError as exc:
                assert "device" in str(exc) or "NPU" in str(exc), str(exc)
            else:
                raise AssertionError("accepted operands from different devices")
        assert not builder._op_table
    finally:
        builder.finalize()


def run_case(case="glm", device_id=0, *, tile_rows=None, prune=False):
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    generator = torch.Generator().manual_seed(0)
    tokens, hidden, topk, drops = CASES[case]
    x = torch.randn(tokens * topk, hidden, generator=generator).bfloat16()
    rows = _make_src_to_dst(0, tokens, topk, tokens * topk, generator, drops)
    skip = torch.randn(tokens, hidden, generator=generator).bfloat16()
    scales = torch.randn(tokens, topk, generator=generator)
    reference = golden_moe_finalize_routing_v2(x, rows, skip, None, None, scales, None, tokens, topk,
                                              drop_pad_mode=0, round_routed=True, moe_scale=2.5)
    x, rows, skip, scales = (v.to(device) for v in (x, rows, skip, scales))
    buf = torch.full((tokens * hidden + 256,), -1776., dtype=torch.bfloat16, device=device)
    out = buf[128:-128].view(tokens, hidden)
    builder = ModelBuilder(hardware=HardwareProfile.pinned("950"), tiling_options=TilingOptions(prune=prune))
    try:
        op_id = builder.make_moe_finalize_routing_v2(x, rows, out, skip1=skip, scales=scales,
                                                    round_routed_before_skip=True, TILE_ROWS=tile_rows)
        src, op_src = compile_exported(builder)
        check_codegen(builder, src, op_id, op_src=op_src)
        torch.npu.synchronize()
        builder.run(device_id=device_id)
        torch.npu.synchronize()
        cpu = buf.cpu()
        assert (cpu[:128] == -1776.).all() and (cpu[-128:] == -1776.).all()
        torch.testing.assert_close(cpu[128:-128].view(tokens,hidden), reference, rtol=.008, atol=.015625)
        print(f"[PASS] CutH {case}: {tokens}x{topk}x{hidden}, drops={drops}")
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), default="glm",
                        help="which case to run (default: %(default)s)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tile-rows", type=int, default=None)
    options = parser.parse_args()
    test_finalize_indirect_input_footprints()
    # Exactly one launch per process: the blade driver keeps process-global
    # device state and only supports a single in-process launch, and the CI
    # device is healthiest for single-launch runs (multi-launch tests, even
    # subprocess-isolated, flake there).  Run the full case matrix locally
    # with ``--case``.
    check_rejects_noncontiguous(options.device)
    run_case(options.case, options.device, tile_rows=options.tile_rows)


if __name__ == "__main__":
    main()
