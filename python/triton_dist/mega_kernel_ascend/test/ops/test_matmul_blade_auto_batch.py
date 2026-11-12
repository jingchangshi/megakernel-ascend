# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Batch NPU coverage for Blade matmul automatic tiling. All representative
# shapes are independent graph nodes compiled and launched in one megakernel.

from __future__ import annotations

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)
from triton_dist.mega_triton_kernel.core.op_graph import (
    MemoryPool,
    build_opgraph_from_graph,
)


HARDWARE = "950"
DEVICE_ID = 0
CASES = (
    ("single-row", 1, 64, 64),
    ("all-axis-tail", 17, 96, 130),
    ("multi-tile-tail", 65, 192, 257),
    ("baseline", 128, 256, 256),
    ("wide-output", 32, 512, 1024),
)


def _is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _make_builder() -> ModelBuilder:
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )


def _check_compile(
    builder: ModelBuilder, src: str, op_id: int, m: int, k: int, n: int, *, op_src=None
) -> None:
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[op_id]
    block_m = resolved.inner_block["BLOCK_SIZE_M"]
    block_n = resolved.inner_block["BLOCK_SIZE_N"]
    block_k = resolved.inner_block["BLOCK_SIZE_K"]
    tile_m = resolved.tile_geometry["TILE_M"]
    tile_n = resolved.tile_geometry["TILE_N"]

    assert f"BLOCK_SIZE_M={block_m}" in op_src
    assert f"BLOCK_SIZE_N={block_n}" in op_src
    assert f"BLOCK_SIZE_K={block_k}" in op_src
    assert all(_is_pow2(value) for value in (block_m, block_n, block_k))
    assert resolved.tilecnt == cdiv(m, tile_m) * cdiv(n, tile_n)

    decision = builder.tiling_report()[op_id]
    assert decision.origin == "provisional", decision.origin
    assert decision.candidate_count > 1, decision.candidate_count
    assert decision.rationale
    assert decision.hardware_source == "pinned", decision.hardware_source


def main() -> None:
    device = f"npu:{DEVICE_ID}"
    torch.npu.set_device(DEVICE_ID)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(2026)

    builder = _make_builder()
    runs = []
    for index, (name, m, k, n) in enumerate(CASES):
        a = torch.randn((m, k), dtype=torch.bfloat16, device=device) / 10
        b = torch.randn((k, n), dtype=torch.bfloat16, device=device) / 10
        output = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        expected = torch.matmul(a, b)
        op_id = builder.make_matmul(a, b, output)
        assert op_id == index, (op_id, index)
        runs.append((index, name, m, k, n, output, expected))

    src, op_src = compile_exported(builder)
    # Nodes with identical compile-time blocks share one dispatch body.
    inner_blocks = {
        tuple(resolved.inner_block[key]
              for key in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"))
        for resolved in builder.tiling_table().values()
    }
    assert op_src.count("matmul_compute(") == len(inner_blocks)

    graph = build_opgraph_from_graph(builder._graph)
    for tensor in graph.tensors:
        assert tensor.desc.pool_hint == MemoryPool.External, tensor.name
        assert tensor.desc.external_addr != 0, tensor.name

    for index, name, m, k, n, _, _ in runs:
        _check_compile(builder, src, index, m, k, n, op_src=op_src)
        resolved = builder.tiling_table()[index]
        print(
            f"[CASE] {index}:{name} ({m}x{k}) @ ({k}x{n}) "
            f"tiling={resolved.selection} tiles={resolved.tilecnt}",
            flush=True,
        )

    try:
        builder.run(device_id=DEVICE_ID)
        for index, name, _, _, _, output, expected in runs:
            torch.testing.assert_close(expected, output, atol=2e-2, rtol=2e-2)
            print(f"[PASS] {index}:{name}", flush=True)
    finally:
        builder.finalize()
    print(f"[PASS] all {len(CASES)} matmul auto cases", flush=True)


if __name__ == "__main__":
    main()
