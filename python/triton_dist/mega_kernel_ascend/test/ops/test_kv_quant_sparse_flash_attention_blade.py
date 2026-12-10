# EXEC: %test_cmd -- --device 0 --case ascendc_7_fp16_fp8_pa_bsnd --query-dtype fp16 --key-dtype fp8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Unified V0/C1/V1/C2 numerical and host-contract tests using Blade tiling.

Smoke test (from the repository root, with triton_dist installed):
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case smoke --query-dtype fp16 --key-dtype int8

Exact BF16 paged decode regression:
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case pa_short_decode --query-dtype bf16 --key-dtype fp8

All device cases and supported dtypes:
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case all --query-dtype all --key-dtype all

Numbered Ascend C cases for the streaming route (run one case per process):
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case ascendc_0_fp16_int8_schedule --query-dtype fp16 --key-dtype int8
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case ascendc_1_fp16_int8_target_verify_s1_3 --query-dtype fp16 --key-dtype int8
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case ascendc_2_bf16_int8 --query-dtype bf16 --key-dtype int8
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case ascendc_3_fp16_fp8_e4m3fn --query-dtype fp16 --key-dtype fp8
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case ascendc_4_bf16_fp8_e4m3fn --query-dtype bf16 --key-dtype fp8
    python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case ascendc_5_fp16_hifloat8 --query-dtype fp16 --key-dtype hifloat8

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
STREAMING_PA_CASE = "streaming_pa_bsnd"
STREAMING_TAIL_CASE = "streaming_tail"
PA_SHORT_DECODE_CASE = "pa_short_decode"
PA_CASES = (PA_CASE, STREAMING_PA_CASE, PA_SHORT_DECODE_CASE)
LIVE_PREFIX_CASE = "live_prefix"
DIRECT_L1_CASE = "direct_l1"
SHORT_CUBE_CASE = "short_cube"
SHORT_SOFTMAX_CASE = "short_softmax"
SHORT_CUBE_CASES = (SHORT_CUBE_CASE, SHORT_SOFTMAX_CASE, PA_SHORT_DECODE_CASE)
LIVE_KV_CASES = (LIVE_PREFIX_CASE, DIRECT_L1_CASE, *SHORT_CUBE_CASES)
CASE_0 = "ascendc_0_fp16_int8_schedule"
CASE_1 = "ascendc_1_fp16_int8_target_verify_s1_3"
CASE_2 = "ascendc_2_bf16_int8"
CASE_3 = "ascendc_3_fp16_fp8_e4m3fn"
CASE_4 = "ascendc_4_bf16_fp8_e4m3fn"
CASE_5 = "ascendc_5_fp16_hifloat8"
PREPARE_SHAPES = {
    "smoke": (1, 1, 32, 16),
    "tail": (2, 3, 192, 131),
    "single": (2, 3, 32, 1),
    "repeated_tokens": (2, 3, 32, 259),
    "long_sparse": (1, 1, 32, 2048),
    CASE_0: (2, 1, 384, 256),
    CASE_1: (1, 3, 256, 256),
    CASE_2: (1, 1, 256, 256),
    CASE_3: (1, 1, 256, 256),
    CASE_4: (1, 1, 256, 256),
    CASE_5: (1, 1, 2048, 2048),
    "pa_bsnd": (16, 3, 256, 128),
    PA_SHORT_DECODE_CASE: (1, 1, 256, 2048),
}
CASES = {
    "smoke": ("smoke", 1, "both"),
    "tail": ("tail", 17, "both"),
    STREAMING_TAIL_CASE: ("tail", 17, "both"),
    "single": ("single", 1, "both"),
    "repeated_tokens": ("repeated_tokens", 32, "both"),
    "heads64": ("smoke", 64, "both"),
    "latent_only": ("smoke", 16, "latent"),
    "rope_only": ("smoke", 16, "rope"),
    "causal": ("tail", 17, "both"),
    "empty_causal": ("tail", 17, "both"),
    LIVE_PREFIX_CASE: ("tail", 17, "both"),
    DIRECT_L1_CASE: ("tail", 17, "both"),
    SHORT_CUBE_CASE: ("tail", 65, "both"),
    SHORT_SOFTMAX_CASE: ("tail", 65, "both"),
    "long_sparse": ("long_sparse", 1, "both"),
    CASE_0: (CASE_0, 128, "both"),
    CASE_1: (CASE_1, 128, "both"),
    CASE_2: (CASE_2, 1, "both"),
    CASE_3: (CASE_3, 1, "both"),
    CASE_4: (CASE_4, 1, "both"),
    CASE_5: (CASE_5, 1, "both"),
    PA_CASE: ("pa_bsnd", 128, "both"),
    STREAMING_PA_CASE: ("pa_bsnd", 128, "both"),
    PA_SHORT_DECODE_CASE: (PA_SHORT_DECODE_CASE, 64, "both"),
}
FIXED_CASE_DTYPES = {
    CASE_0: ("fp16", "int8"),
    CASE_1: ("fp16", "int8"),
    CASE_2: ("bf16", "int8"),
    CASE_3: ("fp16", "fp8"),
    CASE_4: ("bf16", "fp8"),
    CASE_5: ("fp16", "hifloat8"),
    PA_CASE: ("fp16", "fp8"),
    STREAMING_PA_CASE: ("fp16", "fp8"),
    PA_SHORT_DECODE_CASE: ("bf16", "fp8"),
    LIVE_PREFIX_CASE: ("bf16", "fp8"),
    DIRECT_L1_CASE: ("bf16", "fp8"),
    SHORT_CUBE_CASE: ("bf16", "fp8"),
    SHORT_SOFTMAX_CASE: ("bf16", "fp8"),
}
ASCENDC_CASES = (CASE_0, CASE_1, CASE_2, CASE_3, CASE_4, CASE_5)
STREAMING_CASES = (*LIVE_KV_CASES, *ASCENDC_CASES, STREAMING_TAIL_CASE, STREAMING_PA_CASE)


def ascendc_test_module():
    """Load the staged test that transcribes the supplied Ascend C cases."""
    from triton_dist.mega_kernel_ascend.test.ops import (
        test_kv_quant_sparse_flash_attention_cube_blade as staged_test,
    )

    return staged_test


def supported_configurations(cases, queries, keys):
    """Return only dtype combinations supported by each selected case."""
    return [
        (name, query_name, key_name)
        for name, query_name, key_name in itertools.product(cases, queries, keys)
        if (name not in FIXED_CASE_DTYPES or FIXED_CASE_DTYPES[name] == (query_name, key_name))
        and not (query_name == "bf16" and key_name == "hifloat8")
    ]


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


def build_short_pa_decode():
    """Pack two live keys across pages in the GLM single-token decode layout."""
    batch, q_seq, capacity, sparse_count = PREPARE_SHAPES[PA_SHORT_DECODE_CASE]
    heads = CASES[PA_SHORT_DECODE_CASE][1]
    block_size = 128
    pages = capacity // block_size
    cache_shape = (pages, block_size, 1)
    quant = torch.zeros((*cache_shape, 512))
    rope = torch.zeros((*cache_shape, 64), dtype=torch.bfloat16)
    scales = torch.ones((*cache_shape, 4))

    # Logical keys 127 and 128 address the end of physical page 1 and the
    # start of page 0. Equal logits average 1.0 and 1.0078125 into a midpoint.
    signed_pair = torch.tensor([1.0, -1.0])
    quant[1, -1, 0, :2] = signed_pair
    quant[0, 0, 0, :2] = signed_pair
    scales[0, 0, 0, 0] = 1.0078125
    # A different head uses a RoPE logit difference near log(0.3) and
    # opposing values to expose rounding the normalized weights before PV.
    quant[1, -1, 0, 128] = 1.0
    quant[0, 0, 0, 128] = -3.0
    rope[0, 0, 0, 0] = -1.203125
    packed = torch.empty((*cache_shape, 656), dtype=torch.uint8)
    packed[..., :512] = quant.to(torch.float8_e4m3fn).view(torch.uint8)
    packed[..., 512:640] = rope.view(torch.uint8)
    packed[..., 640:] = scales.view(torch.uint8)
    packed = packed.view(torch.int8)
    block_table = torch.tensor([[1, 0]], dtype=torch.int32)
    sparse = torch.zeros((batch, q_seq, 1, sparse_count), dtype=torch.int32)
    sparse[0, 0, 0, :2] = torch.tensor([127, 128], dtype=torch.int32)
    actual_kv = torch.tensor([129], dtype=torch.int32)
    query = torch.zeros((batch, q_seq, heads, 576), dtype=torch.bfloat16)
    query[0, 0, heads // 2, 512] = 24
    k, v = golden_v0(packed, sparse, query.dtype, "fp8", block_table, block_size, "PA_BSND")
    scores = query.float() @ k.float().transpose(-1, -2)
    sparse[..., 2:] = -1
    return query, packed, sparse, actual_kv, block_table, block_size, "PA_BSND", 3, (k, v, scores)


def build_inputs(name, query_dtype, key_dtype):
    if name == PA_SHORT_DECODE_CASE:
        return build_short_pa_decode()
    if name in ASCENDC_CASES:
        staged_test = ascendc_test_module()
        spec = staged_test.CASES[name]
        expected_key_dtype = KEY_DTYPES[key_dtype]
        assert query_dtype == spec["query_dtype"]
        assert expected_key_dtype == spec["key_dtype"]
        build_args = {key: value for key, value in spec.items() if key != "sparse_mode"}
        query, packed, _, _, _, sparse, block_table, _, actual_kv = staged_test.build_inputs(**build_args)
        k, v = golden_v0(packed, sparse, query_dtype, key_dtype, block_table, 0, "BSND")
        scores = query.float() @ k.float().transpose(-1, -2)
        return (
            query, packed, sparse, actual_kv, block_table, 0, "BSND",
            spec["sparse_mode"], (k, v, scores),
        )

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
    if name in (DIRECT_L1_CASE, SHORT_CUBE_CASE):
        # Isolate the separate RoPE handoff on the second Vector worker.
        query[..., -1, :512] = 0
        query[..., -1, 512:] *= 16
    capacity = PREPARE_SHAPES[prepare_case][2]
    if name == SHORT_SOFTMAX_CASE:
        # Two heads have the same relative logits near -128 and +128 at scale 1/24.
        # The last head has both +128 and -128 logits, in a partial head group.
        rope = packed[..., 512:640].view(query_dtype)
        key_ids = torch.arange(capacity)[None, :, None]
        rope[..., 0] = 1
        rope[..., 1] = key_ids % 4
        rope[..., 2] = 2 * (key_ids % 2) - 1
        query[..., (0, 32, 64), :] = 0
        query[..., 0, 512] = -3072
        query[..., 32, 512] = 3072
        query[..., (0, 32), 513] = 24
        query[..., 64, 514] = 3072
    actual_kv = torch.full((batch,), capacity, dtype=torch.int32)
    sparse_mode = 3 if name in ("causal", "empty_causal", *LIVE_KV_CASES, *PA_CASES) else 0
    if name == "causal":
        actual_kv = torch.arange(batch, dtype=torch.int32) + q_seq + 2
    elif name == "empty_causal":
        actual_kv = torch.arange(batch, dtype=torch.int32)
    elif name in LIVE_KV_CASES:
        lengths = [20, 132] if name in SHORT_CUBE_CASES else [132, 4]
        actual_kv = torch.tensor(lengths, dtype=torch.int32)
        sparse.remainder_(actual_kv[:, None, None, None])
    elif name == "long_sparse":
        # Positions after actual_kv are padded. Make their records different
        # from the valid prefix so a full-SPARSE_COUNT softmax cannot pass.
        sparse[..., capacity:] = 0
    elif name in PA_CASES:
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
    if name in LIVE_KV_CASES:
        if name in SHORT_CUBE_CASES:
            # Cross the short-tile boundary, then cover empty, single-key, and GM fallback.
            prefix = torch.tensor([[15, 16, 17], [0, 1, 129]], dtype=torch.int32)
        else:
            # Cross the 128-key boundary and clip the last row to 4 by causality.
            prefix = torch.tensor([[127, 128, 129], [0, 1, 5]], dtype=torch.int32)
        sparse.masked_fill_(torch.arange(sparse_count) >= prefix[:, :, None, None], -1)
    return (
        query, packed, sparse, actual_kv, block_table, block_size, layout_kv,
        sparse_mode, (k, v, scores),
    )


def check_cpu_cases():
    regular_cases = tuple(name for name in CASES if name not in PA_CASES)
    configurations = supported_configurations(regular_cases, QUERY_DTYPES, KEY_DTYPES)
    for name, query_name, key_name in configurations:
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
    for (name, query_name, key_name), scale in itertools.product(
        configurations, (1 / 24, 0.0, 0.25),
    ):
        _, _, sparse, actual_kv, _, _, _, sparse_mode, (_, v, scores) = build_inputs(
            name, QUERY_DTYPES[query_name], key_name
        )
        sparse = sparse if name in LIVE_KV_CASES else None
        probabilities, valid = golden_v1(
            scores, actual_kv, sparse_mode, scale, QUERY_DTYPES[query_name], sparse=sparse,
        )
        online_probabilities, online_valid = golden_online_v1(
            scores, actual_kv, sparse_mode, scale, QUERY_DTYPES[query_name], sparse=sparse,
        )
        assert torch.equal(online_valid, valid)
        online_rtol = 0.01 if query_name == "bf16" else 0.002
        torch.testing.assert_close(online_probabilities, probabilities, rtol=online_rtol, atol=1e-5)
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
        f"{len(configurations)} configurations x 3 scales"
    )


def golden_c2(probabilities, selected_v):
    return (probabilities.float() @ selected_v.float()).to(probabilities.dtype)


def golden_cast_round(values, dtype):
    """Match AscendC's BF16 cast to nearest with ties away from zero."""
    if dtype == torch.bfloat16:
        bits = values.view(torch.int32)
        midpoint = (bits & 0xFFFF) == 0x8000
        finite = (bits & 0x7FFFFFFF) < 0x7F800000
        values = (bits + (midpoint & finite).to(torch.int32)).view(torch.float32)
    return values.to(dtype)


def golden_post_normalized_pv(scores, selected_v, valid, scale, query_dtype):
    """Reference the staged kernel's two weight casts and final normalization."""
    chunks = (scores.float() * scale).masked_fill(~valid, -float("inf")).split(128, dim=-1)
    row_max = torch.amax(torch.stack([chunk.amax(dim=-1, keepdim=True) for chunk in chunks]), dim=0)
    row_max = torch.where(torch.isfinite(row_max), row_max, 0.0)
    weights = []
    denominator = torch.zeros_like(row_max)
    for chunk in chunks:
        chunk_max = chunk.amax(dim=-1, keepdim=True)
        chunk_max = torch.where(torch.isfinite(chunk_max), chunk_max, 0.0)
        exp_scores = torch.exp(chunk - chunk_max)
        chunk_sum = exp_scores.sum(dim=-1, keepdim=True)
        correction = torch.exp(chunk_max - row_max)
        # An empty chunk has a zero sum even when its correction would overflow.
        correction = torch.where(chunk_sum > 0, correction, 0.0)
        denominator += chunk_sum * correction
        rounded_exp = golden_cast_round(exp_scores, query_dtype)
        weights.append((rounded_exp.float() * correction).to(query_dtype))
    accumulator = torch.cat(weights, dim=-1).float() @ selected_v.float()
    result = accumulator / torch.where(denominator > 0, denominator, 1.0)
    return golden_cast_round(result, query_dtype)


def golden_v1(scores, actual_kv, sparse_mode, scale, query_dtype, *, sparse=None):
    batch, q_seq, _, sparse_count = scores.shape
    counts = actual_kv[:, None].expand(batch, q_seq).clamp(0, sparse_count)
    if sparse_mode == 3:
        counts = (actual_kv[:, None] - q_seq + torch.arange(q_seq)[None, :] + 1).clamp(0, sparse_count)
    valid = (torch.arange(sparse_count)[None, None, None, :] < counts[:, :, None, None]).expand_as(scores)
    if sparse is not None:
        valid = valid & (sparse >= 0)
    logits = (scores * scale).masked_fill(~valid, -float("inf"))
    # Empty rows are defined as zero, not softmax(all -inf).
    logits = torch.where(valid.any(dim=-1, keepdim=True), logits, torch.zeros_like(logits))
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


def golden_online_v1(scores, actual_kv, sparse_mode, scale, query_dtype, block_size=128, *, sparse=None):
    """Blockwise online max/sum reference for the optimized fused V1 path."""
    batch, q_seq, heads, sparse_count = scores.shape
    query_idx = torch.arange(q_seq, dtype=torch.int32)[None, :, None]
    if sparse_mode == 3:
        counts = (actual_kv[:, None, None] - q_seq + query_idx + 1).clamp(0, sparse_count)
    else:
        counts = actual_kv[:, None, None].expand(batch, q_seq, 1).clamp(0, sparse_count)
    positions = torch.arange(sparse_count, dtype=torch.int32)[None, None, None, :]
    valid = (positions < counts[..., None]).expand(batch, q_seq, heads, sparse_count)
    if sparse is not None:
        valid = valid & (sparse >= 0)
    scaled = scores.float() * scale

    running_max = torch.zeros((batch, q_seq, heads), dtype=torch.float32)
    running_sum = torch.zeros_like(running_max)
    for start in range(0, sparse_count, block_size):
        stop = min(start + block_size, sparse_count)
        block = scaled[..., start:stop]
        block_valid = valid[..., start:stop]
        masked = block.masked_fill(~block_valid, -float("inf"))
        block_has_values = block_valid.any(dim=-1)
        block_max = masked.max(dim=-1).values
        has_previous = running_sum > 0
        new_max = torch.where(
            block_has_values,
            torch.where(has_previous, torch.maximum(running_max, block_max), block_max),
            running_max,
        )
        old_max = torch.where(has_previous, running_max, new_max)
        old_sum = running_sum * torch.exp(old_max - new_max)
        block_sum = torch.where(
            block_valid, torch.exp(block - new_max[..., None]), 0.0,
        ).sum(dim=-1)
        running_sum = torch.where(block_has_values, old_sum + block_sum, running_sum)
        running_max = new_max

    probabilities = torch.zeros_like(scaled)
    safe_sum = torch.where(running_sum > 0, running_sum, 1.0)
    for start in range(0, sparse_count, block_size):
        stop = min(start + block_size, sparse_count)
        block_valid = valid[..., start:stop]
        probabilities[..., start:stop] = torch.where(
            block_valid,
            torch.exp(scaled[..., start:stop] - running_max[..., None]) / safe_sum[..., None],
            0.0,
        )
    return probabilities.to(query_dtype), valid


def check_probabilities(probabilities, valid):
    assert bool(torch.isfinite(probabilities).all())
    assert bool((probabilities >= 0).all())
    assert bool((probabilities[~valid] == 0).all()), "Masked probabilities must be exactly zero"
    torch.testing.assert_close(
        probabilities.float().sum(-1), valid.any(-1).float(), rtol=0, atol=0.008,
    )


def launch_blade(query, key, sparse, actual_kv, block_table, outputs,
                 sparse_mode, scale, key_name, layout_kv, block_size,
                 device_id, dump_dir, case_label, *, streaming=False,
                 live_kv_only=False, direct_l1_kv=False,
                 short_cube_kv=False):
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions, cdiv
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported

    builder = ModelBuilder(hardware=HardwareProfile.pinned("950"),
                           tiling_options=TilingOptions(prune=True), mix_mode="mix")
    try:
        op_id = builder.make_kv_quant_sparse_flash_attention(
            query, key, sparse, actual_kv, *outputs, scale_value=scale,
            sparse_mode=sparse_mode, key_dtype=KEY_DTYPES[key_name],
            block_table=block_table, layout_kv=layout_kv,
            block_size=block_size, streaming=streaming,
            live_kv_only=live_kv_only, direct_l1_kv=direct_l1_kv,
            short_cube_kv=short_cube_kv,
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
        source, op_source = compile_exported(builder)
        entry = ("kv_quant_sparse_flash_attention_streaming_compute" if streaming
                 else "kv_quant_sparse_flash_attention_compute")
        assert f"{entry}(" in op_source
        assert f"SOFTMAX_SCALE={scale!r}" in op_source
        if short_cube_kv:
            assert "SHORT_CUBE_KV=True" in op_source
        for field, value in block.items():
            assert f"{field}={value}" in op_source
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
    if name in ASCENDC_CASES and scale != 1 / 24:
        raise ValueError(f"{name} requires --softmax-scale {1 / 24}")
    streaming = name in STREAMING_CASES
    live_kv_only = name in LIVE_KV_CASES
    direct_l1_kv = name in (DIRECT_L1_CASE, *SHORT_CUBE_CASES)
    probabilities_cpu, valid = golden_v1(
        expected[2], actual_kv_cpu, sparse_mode, scale, QUERY_DTYPES[query_name],
        sparse=sparse_cpu if live_kv_only else None,
    )
    output_reference = golden_post_normalized_pv(
        expected[2], expected[1], valid, scale, QUERY_DTYPES[query_name],
    )
    if name in ASCENDC_CASES:
        staged_test = ascendc_test_module()
        spec = staged_test.CASES[name]
        build_args = {key: value for key, value in spec.items() if key != "sparse_mode"}
        staged_inputs = staged_test.build_inputs(**build_args)
        output_reference = staged_test.golden(
            staged_inputs[0], staged_inputs[2], staged_inputs[3], staged_inputs[4],
            staged_inputs[5], staged_inputs[8], spec["sparse_mode"],
        )
    expected = (*expected, probabilities_cpu, output_reference)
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
    for output in outputs:
        output.fill_(-123)
    launch_blade(
        query, key, sparse, actual_kv, block_table, outputs, sparse_mode,
        scale, key_name, layout_kv, block_size, device_id, dump_dir,
        f"{name}_{query_name}_{key_name}", streaming=streaming,
        live_kv_only=live_kv_only, direct_l1_kv=direct_l1_kv,
        short_cube_kv=name in SHORT_CUBE_CASES,
    )
    torch.npu.synchronize()
    staged_slots = valid[:, :, 0, :]
    if direct_l1_kv:
        # Only rows above the L1 tile capacity use the GM fallback.
        staged_slots = staged_slots & (staged_slots.sum(-1, keepdim=True) > 128)
    for label, output, want, buf in zip(
        ("K", "V", "QK", "P", "O"), outputs, expected, backing,
    ):
        actual = output.cpu()
        print(f"[OUTPUT] {label}: unchanged={int((actual == -123).sum())}/{actual.numel()}")
        assert bool(torch.isfinite(actual).all()), f"{label} contains NaN/Inf"
        if streaming and label in ("QK", "P"):
            assert bool((actual == -123).all()), (
                "Streaming attention must not materialize QK scores or probabilities in GM"
            )
        elif label == "P":
            rtol, atol = (0.002, 2e-5) if query_name == "fp16" else (0.008, 5e-5)
            torch.testing.assert_close(actual, want, rtol=rtol, atol=atol)
            device_reference, _ = golden_v1(
                outputs[2].cpu(), actual_kv_cpu, sparse_mode, scale, QUERY_DTYPES[query_name],
            )
            torch.testing.assert_close(actual, device_reference, rtol=rtol, atol=atol)
            check_probabilities(actual, valid)
        elif label == "O":
            rtol, atol = (0.005, 2e-4) if query_name == "fp16" else (0.016, 0.001)
            if name == PA_SHORT_DECODE_CASE:
                torch.testing.assert_close(actual, want, rtol=0, atol=0)
            elif name in (*ASCENDC_CASES, *PA_CASES):
                if query_name == "bf16":
                    rtol, atol = 0.0078125, 0.0001
                else:
                    rtol, atol = 0.005, 0.000025
                close = torch.isclose(actual, want, rtol=rtol, atol=atol)
                pass_rate = float((torch.isfinite(actual) & close).float().mean())
                assert pass_rate >= 0.995, (
                    f"Ascend C accuracy check failed: pass_rate={pass_rate:.6%}, "
                    "required=99.5%"
                )
            else:
                torch.testing.assert_close(actual, want, rtol=rtol, atol=atol)
            if not streaming:
                device_reference = golden_post_normalized_pv(
                    outputs[2].cpu(), outputs[1].cpu(), valid, scale, QUERY_DTYPES[query_name],
                )
                torch.testing.assert_close(actual, device_reference, rtol=rtol, atol=atol)
            assert bool((actual[~valid.any(-1)] == 0).all()), "Empty attention rows must be zero"
        elif live_kv_only:
            torch.testing.assert_close(actual[staged_slots], want[staged_slots], rtol=0, atol=0)
            assert bool((actual[~staged_slots] == -123).all()), f"Unexpected writes to GM {label} slots"
        else:
            tolerance = 2e-4 if label == "QK" else 0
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
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder, _op_kernel_type
    from triton_dist.mega_kernel_ascend.models_blade.tasks.kv_quant_sparse_flash_attention import (
        codegen_kv_quant_sparse_flash_attention,
        codegen_kv_quant_sparse_flash_attention_streaming,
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
        assert _op_kernel_type("kv_quant_sparse_flash_attention") == 2
        dispatch = model._code_generator.generate_code(model._op_table)
        assert "kv_quant_sparse_flash_attention_compute(" in dispatch
        graph_op = model._graph._nodes[op_id]
        assert graph_op.op_type == "kv_quant_sparse_flash_attention"
        assert len(graph_op.io_tensors[1]) == 8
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

    for flags in (
        {"streaming": True},
        {"live_kv_only": True, "direct_l1_kv": True, "short_cube_kv": True},
    ):
        model = builder()
        op_id = model.make_kv_quant_sparse_flash_attention(
            *op_tensors, scale_value=0.25, **flags,
        )
        op = model._op_table[op_id]
        assert op.op_type == "kv_quant_sparse_flash_attention_streaming"
        graph_op = model._graph._nodes[op_id]
        assert graph_op.op_type == "kv_quant_sparse_flash_attention"
        graph_inputs, graph_outputs = graph_op.io_tensors
        assert (len(graph_inputs), len(graph_outputs)) == (5, 6)
        pv_workspace, output = graph_outputs[-2:]
        assert pv_workspace.shape == (output.numel() // output.shape[-1] * (512 + 1),)
        assert pv_workspace.dtype == torch.float32 and pv_workspace.is_contiguous()
        assert pv_workspace.device == output.device
        assert output is op_tensors[-1]
        resolved = model.tiling_table()[op_id]
        assert model._tiling_specs[op_id].tile_footprint(
            resolved, 5, pv_workspace, role="output", index=4,
        ) == TileFootprint.whole(pv_workspace)
        assert struct.unpack("<15i", resolved.packed_args) == (
            2, 3, 192, 131, 8, 17, 17, 1, 2, 0, 2, 4, 128, 0, 1
        )
        assert resolved.inner_block["BLOCK_N"] == resolved.inner_block["PV_BLOCK_K"] == 128
        call = codegen_kv_quant_sparse_flash_attention_streaming(op)
        assert "kv_quant_sparse_flash_attention_streaming_compute(" in call
        assert f"SHORT_CUBE_KV={flags.get('short_cube_kv', False)}" in call
        dispatch = model._code_generator.generate_code(model._op_table)
        assert "kv_quant_sparse_flash_attention_streaming_compute(" in dispatch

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


def test_staged_pv_rounds_bfloat16_midpoints_after_normalizing():
    scores = torch.zeros(1, 1, 1, 129)
    values = torch.zeros(1, 1, 129, 2, dtype=torch.bfloat16)
    values[..., 0, :] = torch.tensor([1, -1])
    values[..., 128, :] = torch.tensor([1.0078125, -1.0078125])
    valid = torch.zeros_like(scores, dtype=torch.bool)
    valid[..., 0] = valid[..., 128] = True
    actual = golden_post_normalized_pv(scores, values, valid, 1.0, torch.bfloat16)
    expected = values[..., 128:129, :]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    empty = golden_post_normalized_pv(scores, values, ~torch.ones_like(valid), 1.0, torch.bfloat16)
    torch.testing.assert_close(empty, torch.zeros_like(actual), rtol=0, atol=0)


def test_staged_pv_rounds_bfloat16_exponent_midpoints_before_cube():
    # BF16 nearest-even rounds this exponent down to 0.5, and CAST_ROUND
    # rounds it up to 0.50390625. The weight difference survives final cast.
    midpoint = torch.tensor(0.501953125, dtype=torch.float32)
    scores = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
    scores[..., 1] = midpoint.log()
    assert scores[..., 1].exp().item() == midpoint.item()
    selected_v = torch.tensor([0.0, 1.0], dtype=torch.bfloat16).reshape(1, 1, 2, 1)
    valid = torch.ones_like(scores, dtype=torch.bool)
    actual = golden_post_normalized_pv(scores, selected_v, valid, 1.0, torch.bfloat16)
    assert actual.item() == 0.3359375


def test_short_pa_decode_reference_detects_pre_pv_rounding():
    query, _, sparse, lengths, _, _, _, mode, (_, values, scores) = build_short_pa_decode()
    scale = 1 / 24
    probabilities, valid = golden_v1(scores, lengths, mode, scale, query.dtype, sparse=sparse)
    assert torch.all(valid.sum(-1) == 2)
    staged = golden_post_normalized_pv(scores, values, valid, scale, query.dtype)
    pre_normalized = golden_c2(probabilities, values)
    # The midpoint case exercises the final cast on both signs.
    assert staged[0, 0, 0, :2].tolist() == [1.0078125, -1.0078125]
    assert pre_normalized[0, 0, 0, :2].tolist() == [1.0, -1.0]
    # A separate head and value lane require the unnormalized Cube input.
    assert staged[0, 0, 32, 128].item() == 0.0751953125
    assert pre_normalized[0, 0, 32, 128].item() == 0.078125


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
    if case in FIXED_CASE_DTYPES:
        required_query, required_key = FIXED_CASE_DTYPES[case]
        if query_dtype not in ("all", required_query) or key_dtype not in ("all", required_key):
            raise ValueError(
                f"{case} requires --query-dtype {required_query} --key-dtype {required_key}"
            )
    if query_dtype == "bf16" and key_dtype == "hifloat8":
        raise ValueError("HIFLOAT8 requires FP16 queries")
    cases = CASES if case == "all" else (case,)
    queries = QUERY_DTYPES if query_dtype == "all" else (query_dtype,)
    keys = KEY_DTYPES if key_dtype == "all" else (key_dtype,)
    configurations = supported_configurations(cases, queries, keys)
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
        expected = set(supported_configurations(CASES, QUERY_DTYPES, KEY_DTYPES))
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
