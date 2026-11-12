# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_quant_lightning_indexer_blade
# CONDITION: ASCEND

import os
import struct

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
               actual_q, actual_k, sparse_mode):
    result = torch.full((B, S1, 1, SPARSE_COUNT), -7, dtype=torch.int32)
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
            if visible == 0:
                continue
            products = q[batch, s1_index, :, None, :] * k[batch, None, :visible, :]
            qk = products.sum(-1).float().clamp_min(0)
            if is_int8:
                qk = qk.div(1024.0).to(torch.float16).float()
            # Match BuildCpuGolden's group accumulation and rounding order.
            score = torch.zeros(visible, dtype=torch.float32)
            for group in range(G):
                score += qk[group] * weighted[batch, s1_index, group]
            score *= logical_key_scale[batch, :visible, 0].float()
            if not is_int8:
                score = score.to(torch.bfloat16).float()
            # The C++ golden uses stable_sort: equal scores prefer the lower
            # logical index. torch.topk does not guarantee that tie order.
            indices = torch.argsort(score, descending=True, stable=True)[
                :min(SPARSE_COUNT, visible)].to(torch.int32)
            result[batch, s1_index, 0, :indices.numel()] = indices
    return result


def _check_index_sets(actual, expected):
    torch.testing.assert_close(
        actual.sort(dim=-1).values,
        expected.sort(dim=-1).values,
        atol=0,
        rtol=0,
    )


def add_case(builder, key_layout, sparse_mode, qk_kind, s2=S2, query_length=S1,
             key_length=None, *, expect_auto=False):
    torch.manual_seed(20260924)
    if qk_kind == "int8":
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
    output = torch.full((B, S1, 1, SPARSE_COUNT), -7, dtype=torch.int32, device="npu")
    workspace = torch.empty(B, S1, s2, dtype=torch.float32, device="npu")

    op_id = builder.make_quant_lightning_indexer(
        query, key, weights, query_scale, key_scale, actual_q, actual_k,
        block_table, output, workspace, sparse_count=SPARSE_COUNT,
        sparse_mode=sparse_mode, key_layout=key_layout,
    )
    resolved = builder.tiling_table()[op_id]
    keep = resolved.inner_block["BLOCK_TOPK_KEEP"]
    block_topk = resolved.inner_block["BLOCK_TOPK"]
    assert keep >= SPARSE_COUNT and keep & (keep - 1) == 0
    assert block_topk >= keep and block_topk & (block_topk - 1) == 0
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert tile_rows > 0
    assert resolved.tilecnt == (B * S1 + tile_rows - 1) // tile_rows
    assert struct.unpack("<11i", resolved.packed_args) == (
        B, S1, G, D, s2, SPARSE_COUNT, sparse_mode,
        2 if key_layout == "PA_BSND" else 0,
        16 if key_layout == "PA_BSND" else 0,
        num_blocks if key_layout == "PA_BSND" else 0,
        resolved.tile_geometry["TILE_ROWS"],
    )
    if expect_auto:
        decision = builder.tiling_report()[op_id]
        assert decision.origin == "provisional"
        assert decision.candidate_count > 1
        assert decision.hardware_source == "pinned"
        assert decision.rationale
    expected = _reference(
        query_cpu, logical_key_cpu[:, :, 0], weights_cpu, query_scale_cpu,
        logical_key_scale_cpu, actual_q_cpu, actual_k_cpu, sparse_mode,
    )
    return output, expected


CASES = {
    # Keep the compiled graph small: one random case per dtype/layout path.
    # Both cover two active queries and a masked tail.
    # Cross traversal windows to cover repeated selection and a masked tail.
    "int8_bsnd": ("BSND", 0, "int8", 8208, S1),
    "fp8_pa_causal": ("PA_BSND", 3, "fp8", 4112, S1),
}


def run_cases(builder_factory=ModelBuilder, *, expect_auto=False):
    device_id = 0
    torch.npu.set_device(device_id)
    builder = builder_factory()
    try:
        results = []
        for name, case in CASES.items():
            output, expected = add_case(builder, *case, expect_auto=expect_auto)
            results.append((name, output, expected))
        # Like the abs tests, compile all dtype/layout cases into one graph
        # and launch once: the driver retains its first kernel per device.
        source, op_src = compile_exported(builder)
        assert "quant_lightning_indexer_compute(" in op_src
        for key_layout, _, qk_kind, *_ in CASES.values():
            assert f"IS_INT8={int(qk_kind == 'int8')}" in op_src
            assert f"IS_PA={int(key_layout == 'PA_BSND')}" in op_src
        for resolved in builder.tiling_table().values():
            for name, value in resolved.inner_block.items():
                assert f"{name}={value}" in op_src
        assert builder.tile_dependency_gap() is None
        builder.run(device_id=device_id)
        for name, output, expected in results:
            _check_index_sets(output.cpu(), expected)
            print(f"[PASS] quant_lightning_indexer {name}")
    finally:
        builder.finalize()


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    run_cases()


if __name__ == "__main__":
    main()
