# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Fixed-tiling NPU smoke for BF16-input/FP32-output NK matmul."""

import struct
import argparse
from dataclasses import replace

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.mega_kernel_ascend.kernels.matmul_f32_bf16 import F32_COMPILER_OPTIONS
from triton_dist.mega_kernel_ascend.models_blade.tiling import get_tiling_spec


M, K, N = 130, 193, 257
BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 64, 128, 64
TILE_M, TILE_N = 128, 256
# (M, K, N, BM, BN, BK, TILE_M, TILE_N). Keep the K-tail fallback and
# cover full-K direct, row/column loops, partial outer tiles and production K.
CASES = (
    (M, K, N, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, TILE_M, TILE_N),
    (9, 512, 256, 16, 16, 64, 16, 16),
    (120, 512, 256, 16, 16, 64, 64, 64),
    (35, 512, 259, 16, 16, 64, 32, 64),
    (1, 6144, 256, 16, 16, 1024, 16, 16),
    (9, 8192, 17, 16, 16, 1024, 16, 32),
    (9, 64, 17, 16, 16, 64, 16, 32),
)


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None, case=CASES[0]) -> None:
    """Check Cube codegen and the shared six-int runtime ABI."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert registry.get_op_mapping("matmul_f32_bf16").compiler_options == F32_COMPILER_OPTIONS
    m, k, n, bm, bn, bk, tm, tn = case
    assert "matmul_f32_bf16_compute(ios, args, tileid, tilecnt," in op_src
    assert f"K={k})" in op_src
    assert f"BLOCK_SIZE_M={bm}" in op_src
    assert f"BLOCK_SIZE_N={bn}" in op_src
    assert f"BLOCK_SIZE_K={bk}" in op_src
    assert resolved.tilecnt == cdiv(m, tm) * cdiv(n, tn)
    assert struct.unpack("<6i", resolved.packed_args) == (
        m, n, k, tm, tn, cdiv(n, tn))


def main(device_id=0) -> None:
    """Exercise BF16 inputs, FP32 stores and event reuse on repeated launches."""
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    torch.manual_seed(20260929)
    for case in CASES:
        m, k, n, bm, bn, bk, tm, tn = case
        a = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        b = torch.empty((n, k), dtype=torch.bfloat16, device=device)
        output = torch.empty((m, n), dtype=torch.float32, device=device)
        builder = ModelBuilder(platform="950")
        try:
            # Exercise compute specializations through the public test override;
            # the production plugin deliberately fixes blocks for pinned geometry.
            spec = get_tiling_spec("matmul.f32_bf16.kn")
            builder.set_tiling_spec("matmul_f32_bf16", replace(
                spec, fixed_inner_block=dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk)))
            builder.make_matmul_f32_bf16(
                a, b, output, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn,
                BLOCK_SIZE_K=bk, TILE_M=tm, TILE_N=tn)
            src, op_src = compile_exported(builder, options={"*": {"debug": True}})
            check_codegen(builder, src, op_src=op_src, case=case)
            for replay in range(3):
                # Integer products have an exact FP32 reference. Fractional
                # inputs additionally detect accidental BF16 output rounding.
                if replay < 2:
                    host_a = torch.randint(-4, 5, (m, k)).bfloat16()
                    host_b = torch.randint(-4, 5, (n, k)).bfloat16()
                else:
                    host_a = torch.randn(m, k).bfloat16()
                    host_b = torch.randn(n, k).bfloat16()
                expected = host_a.float() @ host_b.float().T
                a.copy_(host_a)
                b.copy_(host_b)
                output.fill_(float("nan"))
                builder.run(device_id=device_id)
                torch.testing.assert_close(
                    output.cpu(), expected, atol=0 if replay < 2 else 0.002,
                    rtol=0 if replay < 2 else 0.002, equal_nan=False)
            print(f"[PASS] matmul_f32_bf16 case={case} replays=3", flush=True)
        finally:
            builder.finalize()
    print("[PASS] matmul_f32_bf16 fixed tiling", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-id", type=int, default=0)
    main(parser.parse_args().device_id)
