# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_quant_lightning_indexer_blade
# CONDITION: ASCEND

import os
import struct
import time

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


B, S1, G, D = 1, 2, 8, 128
S2, SPARSE_COUNT = 64, 16


def _visible_s2(s1_index, actual_q, actual_k, sparse_mode):
    if sparse_mode != 3:
        return actual_k
    return max(0, min(actual_k - actual_q + s1_index + 1, actual_k))


def _reference(query, logical_key, weights, query_scale, logical_key_scale,
               actual_q, actual_k, sparse_mode, sparse_count):
    result = torch.full((B, S1, 1, sparse_count), -7, dtype=torch.int32)
    is_int8 = query.dtype == torch.int8
    q = query.to(torch.int32 if is_int8 else torch.float32)
    k = logical_key.to(torch.int32 if is_int8 else torch.float32)
    weighted = weights.float() * query_scale.float()
    if is_int8:
        weighted = weighted.to(torch.float16).float()
    for batch in range(B):
        for s1_index in range(S1):
            if s1_index >= int(actual_q[batch]):
                continue
            result[batch, s1_index].fill_(-1)
            visible = _visible_s2(
                s1_index, int(actual_q[batch]), int(actual_k[batch]), sparse_mode)
            out = result[batch, s1_index, 0]
            if visible < sparse_count:
                out[:visible] = torch.arange(visible)
                continue
            qk = (q[batch, s1_index] @ k[batch, :visible].T).float().clamp_min(0)
            if is_int8:
                qk = qk.div(1024.0).to(torch.float16).float()
            # Match BuildCpuGolden's group accumulation and rounding order.
            score = torch.zeros(visible, dtype=torch.float32)
            for group in range(G):
                score += qk[group] * weighted[batch, s1_index, group]
            score *= logical_key_scale[batch, :visible, 0].float()
            if not is_int8:
                score = score.to(torch.bfloat16).float()
            chunk = 6144 if is_int8 else 16384
            indices = torch.empty(0, dtype=torch.int64)
            for start in range(0, visible, chunk):
                merged = torch.cat((indices, torch.arange(start, min(start + chunk, visible))))
                merged = merged[~score[merged].isnan()]
                take = min(sparse_count, merged.numel())
                if take:
                    cutoff = score[merged].topk(take).values[-1]
                    greater = merged[score[merged] > cutoff]
                    equal = merged[score[merged] == cutoff]
                    indices = torch.cat((greater, equal[:take - greater.numel()]))
                else:
                    indices = merged
            out.fill_(torch.iinfo(torch.int32).max)
            out[:indices.numel()] = indices.to(torch.int32)
    return result


def _check_index_sets(actual, expected):
    torch.testing.assert_close(
        actual.sort(dim=-1).values,
        expected.sort(dim=-1).values,
        atol=0,
        rtol=0,
    )


def add_case(builder, key_layout, sparse_mode, qk_kind, s2=S2, query_length=S1,
             key_length=None, *, sparse_count=SPARSE_COUNT, ranked_fixture=False,
             nan_last_query=False, expect_auto=False, score_pattern=None, indices_only=False):
    torch.manual_seed(20260924)
    if ranked_fixture:
        # Constant QK makes the CPU score order depend only on key_scale.
        # Ties span input blocks and output batches. The last two keys win.
        is_int8 = qk_kind == "int8"
        dtype = torch.int8 if is_int8 else torch.float8_e4m3fn
        scale_dtype = torch.float16 if is_int8 else torch.float32
        query_cpu = torch.ones((B, S1, G, D), dtype=dtype)
        logical_key_cpu = torch.ones((B, s2, 1, D), dtype=dtype)
        weights_cpu = torch.ones((B, S1, G), dtype=torch.float16 if is_int8 else torch.bfloat16)
        query_scale_cpu = torch.ones((B, S1, G), dtype=scale_dtype)
        if nan_last_query:
            # No eligible key in this row: every rank must decode to INT32_MAX.
            query_scale_cpu[:, -1].fill_(float("nan"))
        logical_key_scale_cpu = (torch.arange(s2) % 3 + 1).to(scale_dtype).reshape(B, s2, 1)
        logical_key_scale_cpu[:, -2] = 4
        logical_key_scale_cpu[:, -1] = 5
        if score_pattern is not None:
            patterns = {
                "signed": [-3, -2, -1, 1, 2, 3],
                "wide": [-1e20, -1e-20, 1e-20, 1e20],
                "zero_mixed": [0, -3, -2, -1, 1, 2, 3],
                "signed_special": [-0.0, 0.0, -2, 1, float("-inf"), float("inf"), float("nan")],
                "zero": [0],
                # 255 strict winners followed by a full register of ties.
                "append_boundary": [2] * 255 + [1] * 128,
                "nonfinite": [-float("inf"), -1, 1, float("inf"), float("nan")],
                "few_eligible": [float("nan"), float("nan"), float("nan"), 1],
                "few_mixed": [float("nan"), float("nan"), float("nan"), 1, 3],
            }
            pattern = torch.tensor(patterns[score_pattern], dtype=scale_dtype)
            logical_key_scale_cpu = pattern[torch.arange(s2) % pattern.numel()].reshape(B, s2, 1)
    elif qk_kind == "int8":
        query_cpu = torch.randint(-4, 5, (B, S1, G, D), dtype=torch.int8)
        logical_key_cpu = torch.randint(
            -4, 5, (B, s2, 1, D), dtype=torch.int8)
        weights_cpu = (torch.rand(B, S1, G) + 0.25).to(torch.float16)
        query_scale_cpu = (torch.rand(B, S1, G) + 0.25).to(torch.float16)
        logical_key_scale_cpu = (
            torch.rand(B, s2, 1) + 0.25).to(torch.float16)
    else:
        query_cpu = (torch.randint(0, 2, (B, S1, G, D)) * 2 - 1).to(
            torch.float8_e4m3fn)
        logical_key_cpu = (
            torch.randint(0, 2, (B, s2, 1, D)) * 2 - 1).to(
                torch.float8_e4m3fn)
        weights_cpu = (torch.rand(B, S1, G) * 2 - 1).to(torch.bfloat16)
        query_scale_cpu = torch.rand(B, S1, G) + 0.25
        logical_key_scale_cpu = torch.rand(B, s2, 1) + 0.25
    actual_q_cpu = torch.tensor([query_length], dtype=torch.int32)
    actual_k_cpu = torch.tensor(
        [s2 - 3 if key_length is None else key_length], dtype=torch.int32)

    if key_layout == "PA_BSND":
        block_size = 16
        num_blocks = s2 // block_size
        table_cpu = torch.arange(num_blocks - 1, -1, -1, dtype=torch.int32)[None, :]
        key_cpu = torch.empty(
            num_blocks, block_size, 1, D, dtype=logical_key_cpu.dtype)
        key_scale_cpu = torch.empty(
            num_blocks, block_size, 1, dtype=logical_key_scale_cpu.dtype)
        for logical_block, physical_block in enumerate(table_cpu[0].tolist()):
            begin = logical_block * block_size
            end = begin + block_size
            key_cpu[physical_block] = logical_key_cpu[0, begin:end]
            key_scale_cpu[physical_block] = logical_key_scale_cpu[0, begin:end]
    else:
        table_cpu = torch.zeros(B, 1, dtype=torch.int32)
        key_cpu = logical_key_cpu
        key_scale_cpu = logical_key_scale_cpu

    query = query_cpu.npu()
    key = key_cpu.npu()
    weights = weights_cpu.npu()
    query_scale = query_scale_cpu.npu()
    key_scale = key_scale_cpu.npu()
    actual_q = actual_q_cpu.npu()
    actual_k = actual_k_cpu.npu()
    block_table = table_cpu.npu()
    # Padding query rows must remain untouched; valid rows with no keys use -1.
    output = torch.full((B, S1, 1, sparse_count), -7, dtype=torch.int32, device="npu")
    workspace = None if indices_only else torch.empty(B, S1, s2, dtype=torch.float32, device="npu")

    op_id = builder.make_quant_lightning_indexer(
        query, key, weights, query_scale, key_scale, actual_q, actual_k,
        block_table, output, workspace, sparse_count=sparse_count,
        sparse_mode=sparse_mode, key_layout=key_layout,
    )
    resolved = builder.tiling_table()[op_id]
    keep = resolved.inner_block["BLOCK_TOPK_KEEP"]
    block_topk = resolved.inner_block["BLOCK_TOPK"]
    assert keep >= sparse_count and keep & (keep - 1) == 0
    assert block_topk >= keep and block_topk & (block_topk - 1) == 0
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert tile_rows > 0
    assert resolved.tilecnt == B * ((S1 + tile_rows - 1) // tile_rows)
    assert struct.unpack("<11i", resolved.packed_args) == (
        B, S1, G, D, s2, sparse_count, sparse_mode,
        2 if key_layout == "PA_BSND" else 0,
        16 if key_layout == "PA_BSND" else 0,
        num_blocks if key_layout == "PA_BSND" else 0,
        resolved.tile_geometry["TILE_ROWS"],
    )
    if expect_auto:
        decision = builder.tiling_report()[op_id]
        assert decision.origin == "provisional"
        assert tile_rows == (2 if B * S1 <= 64 else 4)
        assert decision.hardware_source == "pinned"
        assert decision.rationale
    expected = _reference(
        query_cpu, logical_key_cpu[:, :, 0], weights_cpu, query_scale_cpu,
        logical_key_scale_cpu, actual_q_cpu, actual_k_cpu, sparse_mode, sparse_count,
    )
    return output, expected


CASES = {
    "indices_only_bf16_keys": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                   s2=641, key_length=641, sparse_count=300, ranked_fixture=True,
                                   score_pattern="signed_special", indices_only=True),
    "indices_only_short_padding": dict(key_layout="PA_BSND", sparse_mode=3, qk_kind="fp8",
                                      s2=128, query_length=1, key_length=8, sparse_count=2048,
                                      ranked_fixture=True, indices_only=True),
    "indices_only_causal_boundary": dict(key_layout="PA_BSND", sparse_mode=3, qk_kind="fp8",
                                         s2=32, key_length=16, sparse_count=16, ranked_fixture=True,
                                         indices_only=True),
    "indices_only_streaming": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                   s2=16385, key_length=16385, sparse_count=300, ranked_fixture=True,
                                   indices_only=True),
    "indices_only_int8": dict(key_layout="BSND", sparse_mode=0, qk_kind="int8", s2=641,
                              key_length=641, sparse_count=300, ranked_fixture=True, indices_only=True),
    "int8_bsnd": dict(key_layout="BSND", sparse_mode=0, qk_kind="int8", s2=8208),
    "fp8_pa_causal": dict(key_layout="PA_BSND", sparse_mode=3, qk_kind="fp8", s2=4112),
    "fp8_short_threshold_order": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                      s2=64, sparse_count=16, ranked_fixture=True),
    "int8_short_threshold_order": dict(key_layout="BSND", sparse_mode=0, qk_kind="int8",
                                       s2=64, sparse_count=16, ranked_fixture=True),
    "fp8_single_to_multiblock": dict(key_layout="BSND", sparse_mode=3, qk_kind="fp8",
                                     s2=257, key_length=257, ranked_fixture=True),
    "fp8_compact_k2048": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                              s2=2303, key_length=2303, sparse_count=2048,
                              ranked_fixture=True, nan_last_query=True),
    "int8_partial_rank_batch": dict(key_layout="BSND", sparse_mode=0, qk_kind="int8",
                                    s2=601, key_length=601, sparse_count=300,
                                    ranked_fixture=True, nan_last_query=True),
    # Adjacent causal rows exercise the last 16-bit index and the first wider one.
    "fp8_index_boundary": dict(key_layout="BSND", sparse_mode=3, qk_kind="fp8",
                               s2=65537, key_length=65537, ranked_fixture=True),
    "fp8_signed_partial": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                      s2=641, key_length=641, sparse_count=300,
                                      ranked_fixture=True, score_pattern="signed"),
    "fp8_wide_score_range": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                    s2=2303, key_length=2303, sparse_count=2048,
                                    ranked_fixture=True, score_pattern="wide"),
    "fp8_zero_mixed": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                    s2=641, key_length=641, sparse_count=300,
                                    ranked_fixture=True, score_pattern="zero_mixed"),
    "fp8_zero_ties": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                 s2=641, key_length=641, sparse_count=300,
                                 ranked_fixture=True, score_pattern="zero"),
    "fp8_nonfinite_threshold": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                    s2=641, key_length=641, sparse_count=300,
                                    ranked_fixture=True, score_pattern="nonfinite"),
    "fp8_fewer_eligible_than_k": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                      s2=641, key_length=641, sparse_count=300,
                                      ranked_fixture=True, score_pattern="few_eligible"),
    "fp8_few_mixed": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8", s2=641,
                          key_length=641, sparse_count=300, ranked_fixture=True, score_pattern="few_mixed"),
    "fp8_append_boundary": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                                s2=2048, key_length=383, sparse_count=256, indices_only=True,
                                ranked_fixture=True, score_pattern="append_boundary"),
    "fp8_histogram_k1": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                             s2=641, key_length=641, sparse_count=1, ranked_fixture=True),
    "fp8_histogram_8192": dict(key_layout="BSND", sparse_mode=0, qk_kind="fp8",
                              s2=8192, key_length=8192, sparse_count=2048,
                              ranked_fixture=True),
    "fp8_histogram_limit": dict(key_layout="BSND", sparse_mode=3, qk_kind="fp8",
                               s2=16385, key_length=16385, sparse_count=300,
                               ranked_fixture=True),
}


def _prefill_case(builder, batches=1, rows=8, heads=32):
    width, page, keep = 128, 128, 2048
    gen = torch.Generator().manual_seed(189)

    def fp8(shape):
        return torch.randint(-2, 3, shape, generator=gen).to(torch.float8_e4m3fn)

    q = fp8((batches, rows, heads, width))
    k = fp8((batches + 1, page, 1, width))
    w = torch.randn((batches, rows, heads), generator=gen).bfloat16()
    qs = torch.rand((batches, rows, heads), generator=gen)
    ks = torch.rand((batches + 1, page, 1), generator=gen)
    lengths = [rows - b for b in range(batches)]
    seq = torch.tensor(lengths, dtype=torch.int32, device="npu")
    pages = torch.arange(batches, 0, -1, dtype=torch.int32)
    output = torch.full((batches, rows, 1, keep), -7, dtype=torch.int32, device="npu")
    scores = torch.full((batches, rows, page), -7.0, device="npu")
    op = builder.make_quant_lightning_indexer(
        q.npu(), k.npu(), w.npu(), qs.npu(), ks.npu(), seq, seq,
        pages[:, None].npu(), output, scores, sparse_count=keep, sparse_mode=3, key_layout="PA_BSND",
    )
    tile_rows = builder.tiling_table()[op].tile_geometry["TILE_ROWS"]
    assert tile_rows == (2 if batches * rows <= 64 else 4)
    assert builder.tiling_table()[op].tilecnt == batches * ((rows + tile_rows - 1) // tile_rows)
    expected_scores = torch.full((batches, rows, page), -7.0)
    expected_ids = torch.full((batches, rows, 1, keep), -7, dtype=torch.int32)
    for b, length in enumerate(lengths):
        for row in range(length):
            visible = row + 1
            qk = (q[b, row].float() @ k[pages[b], :visible, 0].float().T).clamp_min(0)
            values = torch.zeros(visible)
            for h in range(heads):
                values += (w[b, row, h].float() * qs[b, row, h]) * qk[h]
            expected_scores[b, row].fill_(-float("inf"))
            expected_scores[b, row, :visible] = (values * ks[pages[b], :visible, 0]).bfloat16().float()
            expected_ids[b, row].fill_(-1)
            expected_ids[b, row, 0, :visible] = torch.arange(visible)
    return output, scores, expected_ids, expected_scores


def _paged_boundary_case(builder, *, rows=8, actual_q=7, actual_k=2050, pages=18, page=128, indices_only=False):
    heads, width, keep = 32, 128, 2048
    capacity = pages * page
    page_ids = (torch.arange(pages) * 5 + 3) % (pages + 1)
    q = torch.ones((1, rows, heads, width), dtype=torch.float8_e4m3fn)
    k = torch.ones((pages + 1, page, 1, width), dtype=torch.float8_e4m3fn)
    weights = torch.ones((1, rows, heads), dtype=torch.bfloat16)
    # Opposite rankings on adjacent AIVs expose stale or swapped rows.
    weights[:, 1::2] = -1 if indices_only else 2
    qs = torch.ones((1, rows, heads))
    ks = (torch.arange((pages + 1) * page) % 5).float().view(-1, page, 1)
    ids = torch.full((1, rows, 1, keep), -7, device="npu", dtype=torch.int32)
    scores = None if indices_only else torch.full((1, rows, capacity), -7.0, device="npu")
    op = builder.make_quant_lightning_indexer(
        q.npu(), k.npu(), weights.npu(), qs.npu(), ks.npu(),
        torch.tensor([actual_q], dtype=torch.int32, device="npu"),
        torch.tensor([actual_k], dtype=torch.int32, device="npu"),
        page_ids.int().view(1, -1).npu(), ids, scores,
        sparse_count=keep, sparse_mode=3, key_layout="PA_BSND",
    )
    if indices_only:
        resolved = builder.tiling_table()[op]
        assert resolved.inner_block["LOCAL_CAP"] == capacity
        assert resolved.tile_geometry["TILE_ROWS"] == 2
        assert resolved.tilecnt == (rows + 1) // 2
    expected_ids = torch.full((1, rows, 1, keep), -7, dtype=torch.int32)
    expected_scores = torch.full((1, rows, capacity), -7.0)
    logical_scores = (heads * width * ks[page_ids].flatten()).bfloat16().float()
    for row in range(actual_q):
        visible = actual_k - actual_q + row + 1
        row_scores = logical_scores[:visible] * weights[0, row, 0].float()
        expected_scores[0, row].fill_(-float("inf"))
        expected_scores[0, row, :visible] = row_scores
        if visible < keep:
            expected_ids[0, row].fill_(-1)
            expected_ids[0, row, 0, :visible] = torch.arange(visible)
        else:
            cutoff = row_scores.topk(keep).values[-1]
            greater = torch.where(row_scores > cutoff)[0]
            ties = torch.where(row_scores == cutoff)[0]
            expected_ids[0, row, 0] = torch.cat((greater, ties[:keep - greater.numel()]))
    return ids, scores, expected_ids, expected_scores


def run_cases(builder_factory=ModelBuilder, *, expect_auto=False, device_id=0, case_names=None, trace=False):
    def mark(*args):
        if trace:
            print(time.strftime("%T"), "[QLI]", *args, flush=True)

    selected = None if case_names is None else set(case_names)
    mark("device", device_id, "pid", os.getpid(), "cases", case_names or "all")
    torch.npu.set_device(device_id)
    builder = builder_factory()
    try:
        results = []
        for name, case in CASES.items():
            if selected is not None and name not in selected:
                continue
            mark("prepare", name)
            output, expected = add_case(builder, **case, expect_auto=expect_auto)
            results.append((name, output, expected))
        score_factories = (
            ("paired_prefill", lambda: _prefill_case(builder)),
            ("four_row_g24", lambda: _prefill_case(builder, batches=2, rows=35, heads=24)),
            ("paged_boundary", lambda: _paged_boundary_case(builder)),
            ("paged_scale_pair", lambda: _paged_boundary_case(builder, pages=11, page=256, actual_k=2311,
                                                               indices_only=True)),
            ("paged_scale_odd", lambda: _paged_boundary_case(builder, pages=7, page=384, actual_k=2459)),
            ("paged_decode", lambda: _paged_boundary_case(builder, pages=48, actual_q=8, actual_k=3508, indices_only=True)),
            ("paged_mtp_tail", lambda: _paged_boundary_case(builder, pages=48, rows=7, actual_q=7, actual_k=4099,
                                                    indices_only=True)),
            ("paired_multiblock_topk", lambda: _paged_boundary_case(builder, rows=120, actual_q=120, actual_k=2049)),
        )
        score_cases = []
        for name, make in score_factories:
            if selected is None or name in selected:
                mark("prepare", name)
                score_cases.append((name, make()))
        names = [item[0] for item in results + score_cases]
        if not names or (selected is not None and selected != set(names)):
            raise ValueError(f"Invalid QLI selection: {case_names}")
        if trace:
            for name, resolved in zip(names, builder.tiling_table().values()):
                mark("tiling", name, "tiles", resolved.tilecnt, resolved.tile_geometry, resolved.inner_block)
            mark("sync inputs")
            torch.npu.synchronize(device_id)
            mark("compile", names)
        # Like the abs tests, compile all dtype/layout cases into one graph
        # and launch once: the driver retains its first kernel per device.
        source, op_src = compile_exported(builder)
        assert "quant_lightning_indexer_compute(" in op_src
        mark("compiled")
        for case_name, _, _ in results:
            case = CASES[case_name]
            assert f"IS_INT8={int(case['qk_kind'] == 'int8')}" in op_src
            assert f"IS_PA={int(case['key_layout'] == 'PA_BSND')}" in op_src
        for resolved in builder.tiling_table().values():
            for name, value in resolved.inner_block.items():
                assert f"{name}={value}" in op_src
        assert builder.tile_dependency_gap() is None
        mark("builder.run begin")
        builder.run(device_id=device_id)
        if trace:
            mark("builder.run returned, sync begin")
            torch.npu.synchronize(device_id)
            mark("sync complete")
        for name, (ids, scores, reference_ids, reference_scores) in score_cases:
            mark("check", name)
            torch.testing.assert_close(ids.cpu(), reference_ids, atol=0, rtol=0)
            if scores is not None:
                torch.testing.assert_close(scores.cpu(), reference_scores, atol=0, rtol=0)
            checked = "indices and scores" if scores is not None else "indices"
            print(f"[PASS] quant_lightning_indexer {name} {checked}")
        for name, output, expected in results:
            mark("check", name)
            if CASES[name].get("ranked_fixture"):
                torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0,
                                           msg=lambda error: f"{name}: {error}")
            else:
                _check_index_sets(output.cpu(), expected)
            print(f"[PASS] quant_lightning_indexer {name}")
    finally:
        mark("finalize")
        builder.finalize()
        mark("finalized")


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    run_cases()


if __name__ == "__main__":
    main()
