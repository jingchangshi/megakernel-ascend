# EXEC: %test_cmd -- --device 0 --case ascendc_7_fp16_fp8_pa_bsnd --query-dtype fp16 --key-dtype fp8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Unified V0/C1/V1/C2 numerical and host-contract tests using Blade tiling.

Smoke test (from the repository root, with triton_dist installed):
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case smoke --query-dtype fp16 --key-dtype int8

All device cases and supported dtypes:
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case all --query-dtype all --key-dtype all

Multi-case device runs isolate each configuration in a fresh process because
the Blade driver caches kernel registrations and device state between launches.
"""

import argparse
import itertools
import os
import struct
import subprocess
import sys
from pathlib import Path

os.environ["TRITON_DISABLE_FFTS"] = "1"

import torch

QUERY_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
KEY_DTYPES = {"int8": "int8", "fp8": "float8_e4m3fn", "hifloat8": "hifloat8"}
PA_CASE = "ascendc_7_fp16_fp8_pa_bsnd"
PREPARE_SHAPES = {
    "smoke": (1, 1, 32, 16),
    "tail": (2, 3, 192, 131),
    "single": (2, 3, 32, 1),
    "repeated_tokens": (2, 3, 32, 259),
    "long_sparse": (1, 1, 32, 2048),
    "pa_bsnd": (16, 3, 256, 128),
}
CASES = {
    "smoke": ("smoke", 1, "both"),
    "tail": ("tail", 17, "both"),
    "single": ("single", 1, "both"),
    "repeated_tokens": ("repeated_tokens", 32, "both"),
    "heads64": ("smoke", 64, "both"),
    "latent_only": ("smoke", 16, "latent"),
    "rope_only": ("smoke", 16, "rope"),
    "causal": ("tail", 17, "both"),
    "empty_causal": ("tail", 17, "both"),
    "long_sparse": ("long_sparse", 1, "both"),
    PA_CASE: ("pa_bsnd", 128, "both"),
}


def build_case(name, query_dtype, key_dtype):
    batch, q_seq, capacity, sparse_count = PREPARE_SHAPES[name]
    generator = torch.Generator().manual_seed(17)
    if key_dtype == "int8":
        quant = torch.randint(-127, 128, (batch, capacity, 512),
                              generator=generator, dtype=torch.int8)
    elif key_dtype == "hifloat8":
        assert query_dtype == torch.float16
        signs = torch.randint(0, 2, (batch, capacity, 512), generator=generator)
        quant = torch.where(signs == 0, 0x88, 0x08).to(torch.uint8)
    else:
        quant = (torch.randn(batch, capacity, 512, generator=generator) * 3).to(torch.float8_e4m3fn)
    rope = torch.randn(batch, capacity, 64, generator=generator).to(query_dtype)
    scales = torch.rand(batch, capacity, 4, generator=generator) * 0.07 + 0.001
    packed = torch.empty(batch, capacity, 656, dtype=torch.uint8)
    packed[..., :512] = quant.contiguous().view(torch.uint8)
    packed[..., 512:640] = rope.contiguous().view(torch.uint8).reshape(batch, capacity, 128)
    packed[..., 640:] = scales.contiguous().view(torch.uint8).reshape(batch, capacity, 16)
    sparse = torch.empty(batch, q_seq, 1, sparse_count, dtype=torch.int32)
    for b in range(batch):
        for q in range(q_seq):
            sparse[b, q, 0] = (torch.arange(sparse_count) * 7 + b * 11 + q * 3) % capacity
    packed = packed.view(torch.int8).unsqueeze(2)
    if name != "pa_bsnd":
        return packed, sparse, torch.zeros(batch, 1, dtype=torch.int32), 0, "BSND"

    block_size = 32
    max_blocks = capacity // block_size
    physical_blocks = batch * max_blocks
    block_table = (
        (torch.arange(physical_blocks, dtype=torch.int32) * 5 + 3)
        % physical_blocks
    ).view(batch, max_blocks)
    # Keep physical storage in its generated order. The non-identity table,
    # rather than a matching pre-permutation of the data, determines which
    # records each logical batch/token observes.
    paged = packed.reshape(physical_blocks, block_size, 1, 656).contiguous()
    return paged, sparse, block_table, block_size, "PA_BSND"


def golden_v0(
    packed, sparse, query_dtype, key_dtype, block_table, block_size, layout_kv
):
    batch, q_seq, _, sparse_count = sparse.shape
    if layout_kv == "PA_BSND":
        max_blocks = block_table.shape[1]
        capacity = max_blocks * block_size
        physical = packed.contiguous().view(torch.uint8).reshape(-1, block_size, 656)
        raw = torch.empty(batch, capacity, 656, dtype=torch.uint8)
        for b in range(batch):
            for logical_block in range(max_blocks):
                physical_block = int(block_table[b, logical_block])
                start = logical_block * block_size
                raw[b, start : start + block_size].copy_(physical[physical_block])
    else:
        capacity = packed.shape[1]
        raw = packed.contiguous().view(torch.uint8).reshape(batch, capacity, 656)
    if key_dtype == "hifloat8":
        quant = torch.where(raw[..., :512] == 0x88, -1.0, 1.0)
    else:
        quant_dtype = torch.int8 if key_dtype == "int8" else torch.float8_e4m3fn
        quant = raw[..., :512].contiguous().view(quant_dtype).float()
    scales = raw[..., 640:].contiguous().view(torch.float32)
    latent = (quant * scales.repeat_interleave(128, dim=-1)).to(query_dtype)
    rope = raw[..., 512:640].contiguous().view(query_dtype)
    k = torch.empty(batch, q_seq, sparse_count, 576, dtype=query_dtype)
    v = torch.empty(batch, q_seq, sparse_count, 512, dtype=query_dtype)
    for b in range(batch):
        for q in range(q_seq):
            tokens = sparse[b, q, 0].long()
            v[b, q] = latent[b, tokens]
            k[b, q, :, :512] = latent[b, tokens]
            k[b, q, :, 512:] = rope[b, tokens]
    return k, v


def build_inputs(name, query_dtype, key_dtype):
    prepare_case, heads, contribution = CASES[name]
    packed, sparse, block_table, block_size, layout_kv = build_case(
        prepare_case, query_dtype, key_dtype
    )
    batch, q_seq, _, sparse_count = sparse.shape
    generator = torch.Generator().manual_seed(29)
    query = (torch.randn(batch, q_seq, heads, 576, generator=generator) * 0.03125).to(query_dtype)
    if contribution == "latent":
        query[..., 512:] = 0
    elif contribution == "rope":
        query[..., :512] = 0
    capacity = PREPARE_SHAPES[prepare_case][2]
    actual_kv = torch.full((batch,), capacity, dtype=torch.int32)
    sparse_mode = 3 if name in ("causal", "empty_causal", PA_CASE) else 0
    if name == "causal":
        actual_kv = torch.arange(batch, dtype=torch.int32) + q_seq + 2
    elif name == "empty_causal":
        actual_kv = torch.arange(batch, dtype=torch.int32)
    elif name == "long_sparse":
        # Positions after actual_kv are padded. Make their records different
        # from the valid prefix so a full-SPARSE_COUNT softmax cannot pass.
        sparse[..., capacity:] = 0
    elif name == PA_CASE:
        actual_kv[1:] -= 51
        for b in range(batch):
            for q in range(q_seq):
                sparse[b, q, 0] = (
                    torch.arange(sparse_count, dtype=torch.int32) * 31
                    + q * 13
                    + b * 17
                ) % actual_kv[b]
    k, v = golden_v0(
        packed, sparse, query_dtype, key_dtype, block_table, block_size, layout_kv
    )
    scores = query.float() @ k.float().transpose(-1, -2)
    return (
        query, packed, sparse, actual_kv, block_table, block_size, layout_kv,
        sparse_mode, (k, v, scores),
    )


def check_cpu_cases():
    regular_cases = tuple(name for name in CASES if name != PA_CASE)
    for name, query_name, key_name in itertools.product(regular_cases, QUERY_DTYPES, KEY_DTYPES):
        if query_name == "bf16" and key_name == "hifloat8":
            continue
        query, _, _, _, _, _, _, _, (k, v, scores) = build_inputs(
            name, QUERY_DTYPES[query_name], key_name
        )
        torch.testing.assert_close(k[..., :512], v, rtol=0, atol=0)
        # Verify both components and the complete raw-dot reference independently.
        latent = query[..., :512].float() @ k[..., :512].float().transpose(-1, -2)
        rope = query[..., 512:].float() @ k[..., 512:].float().transpose(-1, -2)
        torch.testing.assert_close(scores, latent + rope, rtol=2e-4, atol=2e-4)
        assert bool(torch.isfinite(scores).all())
        if name == "latent_only":
            assert bool((rope == 0).all())
        elif name == "rope_only":
            assert bool((latent == 0).all())
        elif name == "repeated_tokens":
            torch.testing.assert_close(scores[..., 0], scores[..., 32], rtol=0, atol=0)
    for name, query_name, key_name, scale in itertools.product(
        regular_cases, QUERY_DTYPES, KEY_DTYPES, (1 / 24, 0.0, 0.25),
    ):
        if query_name == "bf16" and key_name == "hifloat8":
            continue
        _, _, _, actual_kv, _, _, _, sparse_mode, (_, v, scores) = build_inputs(
            name, QUERY_DTYPES[query_name], key_name
        )
        probabilities, valid = golden_v1(scores, actual_kv, sparse_mode, scale, QUERY_DTYPES[query_name])
        check_probabilities(probabilities, valid)
        output = golden_c2(probabilities, v)
        assert bool(torch.isfinite(output).all())
        assert bool((output[~valid.any(-1)] == 0).all())
        if name == "single":
            torch.testing.assert_close(output, v[:, :, :1], rtol=0, atol=0)
        if scale == 0:
            uniform = (valid.float() / valid.sum(-1, keepdim=True).clamp_min(1)).to(probabilities.dtype)
            torch.testing.assert_close(probabilities, uniform, rtol=0, atol=0)
    print(
        f"[PASS] V0/C1/V1/C2 CPU references: "
        f"{len(regular_cases)} cases x 5 dtype combinations x 3 scales"
    )


def golden_c2(probabilities, selected_v):
    return (probabilities.float() @ selected_v.float()).to(probabilities.dtype)


def golden_v1(scores, actual_kv, sparse_mode, scale, query_dtype):
    batch, q_seq, _, sparse_count = scores.shape
    counts = actual_kv[:, None].expand(batch, q_seq).clamp(0, sparse_count)
    if sparse_mode == 3:
        counts = (actual_kv[:, None] - q_seq + torch.arange(q_seq)[None, :] + 1).clamp(0, sparse_count)
    valid = (torch.arange(sparse_count)[None, None, None, :] < counts[:, :, None, None]).expand_as(scores)
    logits = (scores * scale).masked_fill(~valid, -float("inf"))
    # Empty rows are defined as zero, not softmax(all -inf).
    logits = torch.where((counts == 0)[:, :, None, None], torch.zeros_like(logits), logits)
    probabilities = torch.softmax(logits, dim=-1).masked_fill(~valid, 0).to(query_dtype)
    return probabilities, valid


def test_mode0_reference_limits_softmax_to_actual_kv():
    scores = torch.tensor([[[[0.0, 1.0, 8.0, 16.0]]]])
    probabilities, valid = golden_v1(
        scores, torch.tensor([2], dtype=torch.int32), 0, 1.0, torch.float32
    )
    expected = torch.softmax(scores[..., :2], dim=-1)
    torch.testing.assert_close(probabilities[..., :2], expected)
    assert bool((probabilities[..., 2:] == 0).all())
    assert bool((valid[..., :2]).all())
    assert not bool((valid[..., 2:]).any())


def check_probabilities(probabilities, valid):
    assert bool(torch.isfinite(probabilities).all())
    assert bool((probabilities >= 0).all())
    assert bool((probabilities[~valid] == 0).all()), "Masked probabilities must be exactly zero"
    torch.testing.assert_close(
        probabilities.float().sum(-1), valid.any(-1).float(), rtol=0, atol=0.008,
    )


def launch_blade(query, key, sparse, actual_kv, block_table, outputs,
                 sparse_mode, scale, key_name, layout_kv, block_size,
                 device_id, dump_dir, case_label):
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions, cdiv

    builder = ModelBuilder(hardware=HardwareProfile.pinned("950"),
                           tiling_options=TilingOptions(prune=True), mix_mode="mix")
    try:
        op_id = builder.make_kv_quant_sparse_flash_attention(
            query, key, sparse, actual_kv, *outputs, scale_value=scale,
            sparse_mode=sparse_mode, key_dtype=KEY_DTYPES[key_name],
            block_table=block_table, layout_kv=layout_kv,
            block_size=block_size,
        )
        resolved = builder.tiling_table()[op_id]
        batch, q_seq, heads, _ = query.shape
        count = sparse.shape[-1]
        records = resolved.tile_geometry["TILE_RECORDS"]
        tile_sparse = resolved.tile_geometry["TILE_SPARSE"]
        block = resolved.inner_block
        kv_capacity = (
            block_table.shape[1] * block_size
            if layout_kv == "PA_BSND"
            else key.shape[1]
        )
        assert struct.unpack("<15i", resolved.packed_args) == (
            batch, q_seq, kv_capacity, count, records, cdiv(count, records),
            heads, cdiv(heads, block["BLOCK_M"]), cdiv(count, tile_sparse), sparse_mode,
            cdiv(heads, block["PV_BLOCK_M"]), cdiv(512, block["PV_BLOCK_N"]),
            tile_sparse, block_size, block_table.shape[1] if layout_kv == "PA_BSND" else 1,
        )
        assert resolved.tilecnt == query.shape[0] * query.shape[1]
        assert len(builder._op_table) == 1
        source, op_src = compile_exported(builder)
        assert "kv_quant_sparse_flash_attention_compute(" in op_src
        assert f"SOFTMAX_SCALE={scale!r}" in op_src
        for field, value in block.items():
            assert f"{field}={value}" in op_src
        if dump_dir:
            directory = Path(dump_dir) / case_label
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "kernel.py").write_text(source)
        builder.run(device_id=device_id)
        torch.npu.synchronize()
        print(f"[LAUNCH] Blade V0/C1/V1/C2 tasks={resolved.tilecnt}, mix_mode={builder._compiled_mix_mode}")
    finally:
        builder.finalize()


def run_case(name, query_name, key_name, device_id, dump_dir=None, scale=1 / 24):
    print(
        f"[RUN] Blade V0/C1/V1/C2 {name}: "
        f"query_dtype={query_name}, key_dtype={key_name}, device={device_id}, scale={scale}",
        flush=True,
    )
    os.environ["TRITON_MEGAKERNEL"] = "1"
    import torch_npu  # noqa: F401

    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    (
        query_cpu, key_cpu, sparse_cpu, actual_kv_cpu, block_table_cpu,
        block_size, layout_kv, sparse_mode, expected,
    ) = build_inputs(
        name, QUERY_DTYPES[query_name], key_name,
    )
    probabilities_cpu, valid = golden_v1(
        expected[2], actual_kv_cpu, sparse_mode, scale, QUERY_DTYPES[query_name],
    )
    expected = (*expected, probabilities_cpu, golden_c2(probabilities_cpu, expected[1]))
    actual_kv = actual_kv_cpu.to(device)
    query, key, sparse, block_table = [
        tensor.to(device)
        for tensor in (query_cpu, key_cpu, sparse_cpu, block_table_cpu)
    ]
    guard = 32
    backing = [
        torch.full((want.numel() + 2 * guard,), 7, dtype=want.dtype, device=device)
        for want in expected
    ]
    outputs = [
        buf[guard:-guard].view(want.shape) for buf, want in zip(backing, expected)
    ]
    scores = outputs[2]
    for output in outputs:
        output.fill_(-123)
    launch_blade(
        query, key, sparse, actual_kv, block_table, outputs, sparse_mode,
        scale, key_name, layout_kv, block_size, device_id, dump_dir,
        f"{name}_{query_name}_{key_name}",
    )
    torch.npu.synchronize()
    for label, output, want, buf in zip(
        ("K", "V", "QK", "P", "O"), outputs, expected, backing,
    ):
        actual = output.cpu()
        print(f"[OUTPUT] {label}: unchanged={int((actual == -123).sum())}/{actual.numel()}")
        assert bool(torch.isfinite(actual).all()), f"{label} contains NaN/Inf"
        tolerance = 2e-4 if label == "QK" else 0
        if label == "P":
            rtol, atol = (0.002, 2e-5) if query_name == "fp16" else (0.008, 5e-5)
            torch.testing.assert_close(actual, want, rtol=rtol, atol=atol)
            device_reference, _ = golden_v1(
                scores.cpu(), actual_kv_cpu, sparse_mode, scale, QUERY_DTYPES[query_name],
            )
            torch.testing.assert_close(actual, device_reference, rtol=rtol, atol=atol)
            check_probabilities(actual, valid)
        elif label == "O":
            rtol, atol = (0.005, 2e-4) if query_name == "fp16" else (0.016, 0.001)
            if name == PA_CASE:
                close = torch.isclose(actual, want, rtol=0.005, atol=0.000025)
                pass_rate = float((torch.isfinite(actual) & close).float().mean())
                assert pass_rate >= 0.995, (
                    f"Ascend C PA accuracy check failed: pass_rate={pass_rate:.6%}, "
                    "required=99.5%"
                )
            else:
                torch.testing.assert_close(actual, want, rtol=rtol, atol=atol)
            # Isolate C2 from QK/softmax error using its actual GM inputs.
            device_reference = golden_c2(outputs[3].cpu(), outputs[1].cpu())
            rtol = 0.002 if query_name == "fp16" else 0.008
            torch.testing.assert_close(actual, device_reference, rtol=rtol, atol=atol)
            assert bool((actual[~valid.any(-1)] == 0).all()), "Empty attention rows must be zero"
        else:
            torch.testing.assert_close(actual, want, rtol=tolerance, atol=tolerance)
        assert bool((buf[:guard].cpu() == 7).all()), f"{label} leading guard overwritten"
        assert bool((buf[-guard:].cpu() == 7).all()), f"{label} trailing guard overwritten"
    print(f"[PASS] Blade V0/C1/V1/C2 {name}: {query_name} + {key_name}, scale={scale}")


def test_fused_host_contracts():
    import pytest
    import triton
    from unittest.mock import patch
    from triton.backends.compiler import GPUTarget
    from triton_dist.mega_kernel_ascend.models_blade import model_builder
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder, _OP_KERNEL_TYPE
    from triton_dist.mega_kernel_ascend.models_blade.tasks.kv_quant_sparse_flash_attention import (
        codegen_kv_quant_sparse_flash_attention,
    )
    from triton_dist.mega_kernel_ascend.models_blade.tiling import (
        HardwareProfile, TileFootprint, TilingOptions, TilingRequest,
    )
    from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.kv_quant_sparse_flash_attention import (
        KV_QUANT_SPARSE_FLASH_ATTENTION,
    )

    def builder():
        return ModelBuilder(hardware=HardwareProfile.pinned("950"),
                            tiling_options=TilingOptions(prune=True), mix_mode="mix")

    def inputs(dtype, key_name="int8", case="tail"):
        query, key, sparse, lengths, block_table, block_size, layout_kv, _, expected = build_inputs(
            case, dtype, key_name
        )
        return (query, key, sparse, lengths, *expected,
                torch.empty_like(expected[2], dtype=dtype),
                torch.empty((*query.shape[:-1], 512), dtype=dtype),
                block_table, block_size, layout_kv)

    for dtype, key_name, (mode, scale) in itertools.product(
        QUERY_DTYPES.values(), KEY_DTYPES, ((0, 1 / 24), (3, 0.25), (3, 0.0)),
    ):
        if dtype == torch.bfloat16 and key_name == "hifloat8":
            continue
        key_dtype = KEY_DTYPES[key_name]
        tensors = inputs(dtype, key_name)
        op_tensors, block_table, block_size, layout_kv = tensors[:-3], *tensors[-3:]
        model = builder()
        op_id = model.make_kv_quant_sparse_flash_attention(
            *op_tensors, scale_value=scale, sparse_mode=mode, key_dtype=key_dtype,
            block_table=block_table, block_size=block_size, layout_kv=layout_kv,
        )
        assert op_id == 0 and len(model._op_table) == 1
        assert model._op_table[op_id].op_type == "kv_quant_sparse_flash_attention"
        assert model._tiling_specs[op_id].key == "kv_quant_sparse_flash_attention.query"
        resolved = model.tiling_table()[op_id]
        assert resolved.tilecnt == 6
        assert struct.unpack("<15i", resolved.packed_args) == (
            2, 3, 192, 131, 8, 17, 17, 2, 9, mode, 2, 4, 16, 0, 1
        )
        source = codegen_kv_quant_sparse_flash_attention(model._op_table[op_id])
        for name, value in resolved.inner_block.items():
            assert f"{name}={value}" in source
        assert f"SOFTMAX_SCALE={scale!r}" in source
        assert "kv_quant_sparse_flash_attention_compute(" in source
        assert ("QUERY_DTYPE=tl.bfloat16" if dtype == torch.bfloat16 else "QUERY_DTYPE=tl.float16") in source
        kv_type = {"int8": "tl.int8", "float8_e4m3fn": "tl.float8e4nv", "hifloat8": "tl.uint8"}[key_dtype]
        assert f"KV_DTYPE={kv_type}" in source
        assert f"KV_IS_HIFLOAT8={key_dtype == 'hifloat8'}" in source
        assert "KV_IS_PA=False" in source
        assert _OP_KERNEL_TYPE["kv_quant_sparse_flash_attention"] == 2
        dispatch = model._code_generator.generate_code(model._op_table)
        assert "kv_quant_sparse_flash_attention_compute(" in dispatch
        for index, output in enumerate(op_tensors[4:]):
            assert KV_QUANT_SPARSE_FLASH_ATTENTION.tile_footprint(resolved, 5, output, role="output", index=index) == (
                TileFootprint((1, 2, 0, 0), (1, 1, output.shape[2], output.shape[3]))
            )
        assert KV_QUANT_SPARSE_FLASH_ATTENTION.tile_footprint(
            resolved, 5, op_tensors[3], index=3
        ) == TileFootprint((1,), (1,))

    tensors = inputs(torch.float16)
    op_tensors, block_table, block_size, layout_kv = tensors[:-3], *tensors[-3:]
    model = builder()
    op_id = model.make_kv_quant_sparse_flash_attention(
        *op_tensors, scale_value=0.25,
        block_table=block_table, block_size=block_size, layout_kv=layout_kv,
        tiling=TilingRequest(tile_geometry={"TILE_RECORDS": 5}),
    )
    resolved = model.tiling_table()[op_id]
    assert resolved.tilecnt == 6
    assert struct.unpack("<15i", resolved.packed_args)[4:6] == (5, 27)
    long_model = builder()
    long_tensors = inputs(torch.float16, case="long_sparse")
    long_op_tensors, long_block_table, long_block_size, long_layout_kv = (
        long_tensors[:-3], *long_tensors[-3:]
    )
    long_model.make_kv_quant_sparse_flash_attention(
        *long_op_tensors, scale_value=0.25, block_table=long_block_table,
        block_size=long_block_size, layout_kv=long_layout_kv,
    )
    long_tiling = long_model.tiling_table()[0]
    assert long_tiling.tile_geometry == {"TILE_RECORDS": 64, "TILE_SPARSE": 64}
    assert long_tiling.runtime.args["RECORD_BLOCKS"] == 32
    assert long_tiling.runtime.args["SPARSE_BLOCKS"] == 32
    assert struct.unpack("<15i", long_tiling.packed_args)[12] == 64

    # Exact Ascend C case-7 PA address contract, without doing the expensive
    # CPU reference matmuls in this host-only test.
    pa_query = torch.empty((16, 3, 128, 576), dtype=torch.float16)
    pa_key = torch.empty((128, 32, 1, 656), dtype=torch.int8)
    pa_sparse = torch.empty((16, 3, 1, 128), dtype=torch.int32)
    pa_lengths = torch.full((16,), 256, dtype=torch.int32)
    pa_block_table = torch.empty((16, 8), dtype=torch.int32)
    pa_outputs = (
        torch.empty((16, 3, 128, 576), dtype=torch.float16),
        torch.empty((16, 3, 128, 512), dtype=torch.float16),
        torch.empty((16, 3, 128, 128), dtype=torch.float32),
        torch.empty((16, 3, 128, 128), dtype=torch.float16),
        torch.empty((16, 3, 128, 512), dtype=torch.float16),
    )
    pa_model = builder()
    pa_id = pa_model.make_kv_quant_sparse_flash_attention(
        pa_query, pa_key, pa_sparse, pa_lengths, *pa_outputs,
        scale_value=1 / 24, sparse_mode=3, key_dtype="float8_e4m3fn",
        block_table=pa_block_table, layout_kv="PA_BSND", block_size=32,
    )
    pa_tiling = pa_model.tiling_table()[pa_id]
    assert struct.unpack("<15i", pa_tiling.packed_args) == (
        16, 3, 256, 128, 8, 16, 128, 8, 8, 3, 8, 4, 16, 32, 8
    )
    pa_source = codegen_kv_quant_sparse_flash_attention(pa_model._op_table[pa_id])
    assert "KV_IS_PA=True" in pa_source
    assert KV_QUANT_SPARSE_FLASH_ATTENTION.tile_footprint(
        pa_tiling, 47, pa_block_table, index=4
    ) == TileFootprint((15, 0), (1, 8))
    with pytest.raises(AssertionError):
        builder().make_kv_quant_sparse_flash_attention(
            *inputs(torch.bfloat16)[:-3], scale_value=0.25, key_dtype="hifloat8",
        )
    for scale in (float("nan"), float("inf"), -1.0):
        model = builder()
        with pytest.raises(AssertionError):
            model.make_kv_quant_sparse_flash_attention(
                *op_tensors, scale_value=scale, block_table=block_table,
                block_size=block_size, layout_kv=layout_kv,
            )
        assert not model._op_table
    model = builder()
    with pytest.raises(ValueError):
        model.make_kv_quant_sparse_flash_attention(
            *op_tensors, scale_value=0.25,
            block_table=block_table, block_size=block_size, layout_kv=layout_kv,
            tiling=TilingRequest(inner_block={"BLOCK_M": 32}),
        )
    assert not model._op_table

    model = builder()
    model.make_kv_quant_sparse_flash_attention(
        *op_tensors, scale_value=0.25, block_table=block_table,
        block_size=block_size, layout_kv=layout_kv,
    )

    class CompileProbe(Exception):
        pass

    def probe(source, *, target, options):
        assert target.backend == "npu-mega" and source.fn is not None
        assert "enable_dynamic_cv_pipeline" not in options
        assert "auto_tile_and_bind_subblock" not in options
        assert options["disable_auto_inject_block_sync"] is True
        raise CompileProbe

    with patch.object(model_builder, "mega_target", return_value=GPUTarget("npu-mega", "Ascend910_9589", 0)), \
            patch.object(triton, "compile", side_effect=probe):
        with pytest.raises(CompileProbe):
            model.compile()
    print("[PASS] Blade host tiling/codegen contracts")


def test_cpu_references():
    check_cpu_cases()


def test_multi_dtype_process_isolation():
    import pytest
    from unittest.mock import patch

    args = [__file__, "--case", "smoke", "--query-dtype", "all", "--key-dtype", "all",
            "--device", "2", "--softmax-scale", "0.25", "--dump-dir", "/tmp/attention-test"]
    with patch.object(sys, "argv", args), patch.object(subprocess, "run") as launch, \
            patch(f"{__name__}.run_case") as direct:
        main()
        direct.assert_not_called()
        commands = [call.args[0] for call in launch.call_args_list]
        assert len(commands) == 5
        assert {(cmd[cmd.index("--query-dtype") + 1], cmd[cmd.index("--key-dtype") + 1])
                for cmd in commands} == {
                    ("fp16", "int8"), ("fp16", "fp8"), ("fp16", "hifloat8"),
                    ("bf16", "int8"), ("bf16", "fp8"),
                }
        for call in launch.call_args_list:
            command = call.args[0]
            assert command[:2] == [sys.executable, str(Path(__file__).resolve())]
            assert command[command.index("--case") + 1] == "smoke"
            assert command[command.index("--device") + 1] == "2"
            assert command[command.index("--softmax-scale") + 1] == "0.25"
            assert command[command.index("--dump-dir") + 1] == "/tmp/attention-test"
            assert call.kwargs == {"check": True}
    failure = subprocess.CalledProcessError(1, "test")
    with patch.object(sys, "argv", args), \
            patch.object(subprocess, "run", side_effect=failure) as launch:
        with pytest.raises(subprocess.CalledProcessError):
            main()
        assert launch.call_count == 1


def test_single_dtype_runs_directly():
    from unittest.mock import patch

    with patch.object(sys, "argv", [__file__, "--case", "smoke"]), \
            patch.object(subprocess, "run") as launch, patch(f"{__name__}.run_case") as direct:
        main()
        launch.assert_not_called()
        direct.assert_called_once_with("smoke", "fp16", "int8", 0, None, 1 / 24)


def run_test_cases(device_id=0, case="all", query_dtype="all", key_dtype="all",
                   dump_dir=None, scale=1 / 24):
    """Run selected device configurations; default to the complete dtype/case matrix."""
    for value, choices, label in ((case, CASES, "case"), (query_dtype, QUERY_DTYPES, "query dtype"),
                                  (key_dtype, KEY_DTYPES, "key dtype")):
        if value != "all" and value not in choices:
            raise ValueError(f"Unknown {label}: {value}")
    if case == PA_CASE and (query_dtype != "fp16" or key_dtype != "fp8"):
        raise ValueError(f"{PA_CASE} requires --query-dtype fp16 --key-dtype fp8")
    if query_dtype == "bf16" and key_dtype == "hifloat8":
        raise ValueError("HIFLOAT8 requires FP16 queries")
    cases = CASES if case == "all" else (case,)
    queries = QUERY_DTYPES if query_dtype == "all" else (query_dtype,)
    keys = KEY_DTYPES if key_dtype == "all" else (key_dtype,)
    configurations = [
        (name, query_name, key_name)
        for name, query_name, key_name in itertools.product(cases, queries, keys)
        if not (name == PA_CASE and (query_name != "fp16" or key_name != "fp8"))
        and not (query_name == "bf16" and key_name == "hifloat8")
    ]
    for name, query_name, key_name in configurations:
        if len(configurations) == 1:
            run_case(name, query_name, key_name, device_id, dump_dir, scale)
        else:
            command = [sys.executable, str(Path(__file__).resolve()),
                       "--case", name, "--query-dtype", query_name, "--key-dtype", key_name,
                       "--device", str(device_id), "--softmax-scale", str(scale)]
            if dump_dir is not None:
                command.extend(["--dump-dir", dump_dir])
            subprocess.run(command, check=True)


def test_all_case_process_isolation():
    from unittest.mock import patch

    with patch.object(subprocess, "run") as launch, patch(f"{__name__}.run_case") as direct:
        run_test_cases()
        direct.assert_not_called()
        configurations = {
            (cmd[cmd.index("--case") + 1], cmd[cmd.index("--query-dtype") + 1],
             cmd[cmd.index("--key-dtype") + 1])
            for cmd in (call.args[0] for call in launch.call_args_list)
        }
        expected = {
            (name, query, key)
            for name in CASES if name != PA_CASE
            for query, key in (("fp16", "int8"), ("fp16", "fp8"), ("fp16", "hifloat8"),
                               ("bf16", "int8"), ("bf16", "fp8"))
        } | {(PA_CASE, "fp16", "fp8")}
        assert configurations == expected
        assert launch.call_count == len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", choices=(*CASES, "all"), default="smoke")
    parser.add_argument("--query-dtype", choices=(*QUERY_DTYPES, "all"), default="fp16")
    parser.add_argument("--key-dtype", choices=(*KEY_DTYPES, "all"), default="int8")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--cpu-only", action="store_true")
    checks.add_argument("--host-only", action="store_true", help="Check Blade tiling/codegen without compiling or launching")
    parser.add_argument("--dump-dir")
    parser.add_argument("--softmax-scale", type=float, default=1 / 24)
    options = parser.parse_args()
    if options.cpu_only:
        check_cpu_cases()
        return
    if options.host_only:
        test_fused_host_contracts()
        return
    try:
        run_test_cases(options.device, options.case, options.query_dtype, options.key_dtype,
                       options.dump_dir, options.softmax_scale)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
