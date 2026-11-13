# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Analytical auto-tiling and NPU precision checks for Blade matmul_rope."""
from __future__ import annotations

import os
import struct
from collections.abc import Mapping

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
    TilingRequest,
    resolve_selection,
    validate_resolved_tiling,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.hardware import (
    fits_hardware,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_rope import (
    MATMUL_ROPE,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import (
    estimate_resources,
    generate_candidates,
)


DEVICE_ID = 0


def _tensors(*, x_dtype=torch.float32, device="cpu", random=False):
    """Return the tail-shaped tensors used by host and NPU auto checks."""
    # Keep the numerical case deliberately small.  The kernel still exercises
    # both engines, while the complete matrices can be printed below when a
    # precision mismatch needs to be diagnosed by hand.
    m, heads, qc, qn, qr = 2, 2, 8, 8, 8
    make = torch.randn if random else torch.empty
    return (
        make((m, heads * (qc + qr)), dtype=x_dtype, device=device),
        make((heads, qc, qn), dtype=torch.bfloat16, device=device),
        make((m, qr), dtype=torch.bfloat16, device=device),
        make((m, qr), dtype=torch.bfloat16, device=device),
        torch.empty(
            (m, heads, qn + qr), dtype=torch.bfloat16, device=device),
    )


def _builder():
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned("950"),
    )


def test_matmul_rope_analytical_auto_pipeline():
    """Exercise unpinned pruning through builder, ABI, codegen, and TileGraph."""
    x, weight, sin, cos, output = _tensors()
    builder = _builder()
    op_id = builder.make_matmul_rope(x, weight, sin, cos, output)
    resolved = builder.tiling_table()[op_id]
    decision = builder.tiling_report()[op_id]

    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert isinstance(decision.rejected_reasons, Mapping)
    assert decision.rationale
    assert decision.hardware_source == "pinned"

    problem = builder._tiling_problem(
        "matmul_rope", [x, weight, sin, cos], [output])
    candidates = tuple(generate_candidates(
        MATMUL_ROPE, TilingRequest(), 32, problem))
    assert candidates
    for candidate in candidates:
        candidate_resolved = validate_resolved_tiling(
            "matmul_rope",
            MATMUL_ROPE,
            resolve_selection(MATMUL_ROPE, problem, candidate),
            MATMUL_ROPE.contract,
        )
        estimate = estimate_resources(
            MATMUL_ROPE, problem, candidate_resolved.selection)
        fits, reason = fits_hardware(problem.hardware, estimate)
        assert fits, reason

    tile_m = resolved.tile_geometry["TILE_M"]
    tile_heads = resolved.tile_geometry["TILE_HEADS"]
    expected_tiles = cdiv(x.shape[0], tile_m) * cdiv(weight.shape[0], tile_heads)
    assert resolved.tilecnt == expected_tiles
    unpacked = struct.unpack("<8i", resolved.packed_args)
    assert unpacked == tuple(
        resolved.runtime.args[name]
        for name in resolved.contract.packed_layout.fields
    )

    source = builder._code_generator.generate_code(builder._op_table)
    for name, value in resolved.inner_block.items():
        assert f"{name}={value}" in source
    assert "TILE_M=" not in source
    assert "TILE_HEADS=" not in source

    tilegraph = builder._tilegraph()
    assert len(tilegraph.nodes) == resolved.tilecnt
    assert [node.tile_id for node in tilegraph.nodes] == list(
        range(resolved.tilecnt))
    for tile_id in range(resolved.tilecnt):
        footprint = MATMUL_ROPE.tile_footprint(
            resolved, tile_id, output, role="output", index=0)
        token_tile, head_tile = divmod(
            tile_id, resolved.runtime.args["NUM_TILES_HEADS"])
        assert footprint.start_indices == (
            token_tile * tile_m, head_tile * tile_heads, 0)


def test_generic_entry_matches_wrapper_and_rejects_wrong_dtype():
    """The generic catalog entry must enforce the same semantic contract."""
    tensors = _tensors()
    wrapper = _builder()
    wrapper_id = wrapper.make_matmul_rope(*tensors)

    generic = _builder()
    generic_id = generic.make_op("matmul_rope", tensors[:4], tensors[4:])
    assert generic.tiling_table()[generic_id] == wrapper.tiling_table()[wrapper_id]
    assert generic._op_table[generic_id].inner_block == (
        wrapper._op_table[wrapper_id].inner_block)

    bad = _tensors(x_dtype=torch.bfloat16)
    rejected = _builder()
    try:
        rejected.make_op("matmul_rope", bad[:4], bad[4:])
    except ValueError as exc:
        assert "X must have dtype float32" in str(exc)
    else:
        raise AssertionError("generic make_op accepted a BF16 X tensor")


def _torch_reference(x, weight, sin, cos):
    """Match kernel rounding using Torch matmul and FP32 RoPE arithmetic."""
    m, heads, qc, qn = x.shape[0], *weight.shape
    qr = sin.shape[1]
    result = torch.empty(
        (m, heads, qn + qr), dtype=torch.bfloat16, device=x.device)
    head_stride = qc + qr
    for head in range(heads):
        base = head * head_stride
        q_c = x[:, base:base + qc].float()
        q_r = x[:, base + qc:base + head_stride].to(torch.bfloat16).float()
        result[:, head, :qn] = torch.matmul(
            q_c.to(torch.bfloat16).float(), weight[head].float()).to(torch.bfloat16)

        even = q_r[:, 0::2].float()
        odd = q_r[:, 1::2].float()
        half = qr // 2
        result[:, head, qn::2] = (
            even * cos[:, :half].float()
            - odd * sin[:, :half].float()
        ).to(torch.bfloat16)
        result[:, head, qn + 1::2] = (
            odd * cos[:, half:].float()
            + even * sin[:, half:].float()
        ).to(torch.bfloat16)
    return result


def _print_result_regions(actual, expected, matmul_n):
    """Print the two output regions with their producer engine identified.

    ``Y[..., :matmul_n]`` is written by the Cube matmul phase and
    ``Y[..., matmul_n:]`` is written by the Vector RoPE phase.  Move the small
    tensors to CPU before printing so this diagnostic also works with NPU
    tensors and does not enqueue extra device work between the launch and the
    comparison.
    """
    actual_cpu = actual.detach().cpu()
    expected_cpu = expected.detach().cpu()
    print("[DEBUG] Cube result Y[..., :MATMUL_N] (NPU actual):", flush=True)
    print(actual_cpu[..., :matmul_n], flush=True)
    print("[DEBUG] Cube result Y[..., :MATMUL_N] (Torch reference):", flush=True)
    print(expected_cpu[..., :matmul_n], flush=True)
    print("[DEBUG] Vector result Y[..., MATMUL_N:] (NPU actual):", flush=True)
    print(actual_cpu[..., matmul_n:], flush=True)
    print("[DEBUG] Vector result Y[..., MATMUL_N:] (Torch reference):", flush=True)
    print(expected_cpu[..., matmul_n:], flush=True)


def _print_tile_mapping(resolved, m, heads):
    """Print the runtime tile-to-token/head mapping used by the kernel."""
    args = resolved.runtime.args
    tile_m = int(args["TILE_M"])
    tile_heads = int(args["TILE_HEADS"])
    tiles_heads = int(args["NUM_TILES_HEADS"])
    print("[DEBUG] Runtime tiling arguments:", flush=True)
    for name in (
        "M", "NUM_HEADS", "MATMUL_N", "MATMUL_K", "ROPE_K",
        "TILE_M", "TILE_HEADS", "NUM_TILES_HEADS",
    ):
        print(f"[DEBUG]   {name}={args[name]}", flush=True)
    print(f"[DEBUG]   tilecnt={resolved.tilecnt}", flush=True)
    print("[DEBUG] tileid -> token_tile/head_tile/token_start/head_start/rows:", flush=True)
    for tileid in range(int(resolved.tilecnt)):
        token_tile, head_tile = divmod(tileid, tiles_heads)
        token_start = token_tile * tile_m
        head_start = head_tile * tile_heads
        rows = list(range(token_start, min(token_start + tile_m, m)))
        heads_in_tile = list(range(head_start, min(head_start + tile_heads, heads)))
        print(
            f"[DEBUG]   tileid={tileid}: token_tile={token_tile}, "
            f"head_tile={head_tile}, token_start={token_start}, "
            f"head_start={head_start}, rows={rows}, heads={heads_in_tile}",
            flush=True,
        )


def _print_cube_diagnostics(actual, expected, matmul_n, resolved):
    """Print Cube-only difference and the logical output coordinates."""
    actual_cpu = actual.detach().float().cpu()
    expected_cpu = expected.detach().float().cpu()
    cube_actual = actual_cpu[..., :matmul_n]
    cube_expected = expected_cpu[..., :matmul_n]
    diff = (cube_actual - cube_expected).abs()
    print(
        "[DEBUG] Cube diagnostics: "
        f"shape={tuple(cube_actual.shape)}, max_abs={diff.max().item()}, "
        f"mismatch={(diff > 2e-2).sum().item()}/{diff.numel()}, "
        f"actual_min={cube_actual.min().item()}, actual_max={cube_actual.max().item()}",
        flush=True,
    )
    print("[DEBUG] Cube logical coordinates (m, head, n):", flush=True)
    for m_idx in range(cube_actual.shape[0]):
        for head_idx in range(cube_actual.shape[1]):
            print(
                f"[DEBUG]   m={m_idx}, head={head_idx}, "
                f"actual={cube_actual[m_idx, head_idx].tolist()}, "
                f"expected={cube_expected[m_idx, head_idx].tolist()}, "
                f"abs_diff={diff[m_idx, head_idx].tolist()}",
                flush=True,
            )
    _print_tile_mapping(
        resolved, int(cube_actual.shape[0]), int(cube_actual.shape[1]))


def test_matmul_rope_auto_npu_precision():
    """Compile and launch the unpinned auto selection, then compare to Torch."""
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(DEVICE_ID)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(2026)
    device = f"npu:{DEVICE_ID}"

    x, weight, sin, cos, output = _tensors(device=device, random=True)
    qc, qn, qr = weight.shape[1], weight.shape[2], sin.shape[1]
    x[0, qc:qc + 2] = torch.tensor([257.0, 256.0], device=device)
    sin[0, 0] = sin[0, qr // 2] = 1.0
    cos[0, 0] = cos[0, qr // 2] = 1.0
    expected = _torch_reference(x, weight, sin, cos)
    inputs = (x, weight, sin, cos)
    inputs_before = tuple(tensor.clone() for tensor in inputs)

    builder = _builder()
    op_id = builder.make_matmul_rope(x, weight, sin, cos, output)
    source, op_src = compile_exported(builder)
    resolved = builder.tiling_table()[op_id]
    decision = builder.tiling_report()[op_id]
    _print_tile_mapping(resolved, int(x.shape[0]), int(weight.shape[0]))
    assert "matmul_rope_compute(" in op_src
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert resolved.tilecnt > 1

    try:
        builder.run(device_id=DEVICE_ID)
        torch.npu.synchronize()
        _print_result_regions(output, expected, matmul_n=weight.shape[2])
        _print_cube_diagnostics(output, expected, weight.shape[2], resolved)
        torch.testing.assert_close(
            output, expected, atol=2e-2, rtol=2e-2)
        assert output[0, 0, qn].item() == 0.0
        assert output[0, 0, qn + 1].item() == 512.0
        for actual, before in zip(inputs, inputs_before):
            torch.testing.assert_close(actual, before, atol=0, rtol=0)
    finally:
        builder.finalize()

    print(
        "[PASS] matmul_rope auto NPU precision "
        f"selection={resolved.selection} tiles={resolved.tilecnt}",
        flush=True,
    )


if __name__ == "__main__":
    test_matmul_rope_analytical_auto_pipeline()
    test_generic_entry_matches_wrapper_and_rejects_wrong_dtype()
    print("[PASS] matmul_rope analytical auto tiling", flush=True)
    test_matmul_rope_auto_npu_precision()
