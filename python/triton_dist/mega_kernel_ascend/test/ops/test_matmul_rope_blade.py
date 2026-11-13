# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""NPU numerical test for the Ascend-C-compatible Blade matmul_rope op."""
from __future__ import annotations

import os
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingRequest


CASES = (
    # Exact inner blocks and exact outer tiles, while still dispatching >1 tile.
    ("exact", 16, 4, 64, 128, 64, 16, 2),
    # Tails in token, head, matmul K/N, RoPE, and both outer tile dimensions.
    ("all-axis-tail", 3, 5, 70, 130, 96, 2, 2),
    # Representative model shape from the original fixed-tiling smoke test.
    ("representative", 3, 32, 192, 512, 64, 2, 4),
    ("rope-bf16-boundary", 1, 2, 192, 512, 64, 1, 1),
)


def reference(x, weight, sin, cos, qc, qr):
    """Pure-Torch reference with the kernel's BF16/FP32 rounding points."""
    m, heads = x.shape[0], weight.shape[0]
    qn = weight.shape[2]
    result = torch.empty(
        (m, heads, qn + qr), dtype=torch.bfloat16, device=x.device)
    head_stride = qc + qr
    for head in range(heads):
        base = head * head_stride
        # The AscendC path casts FP32 X to BF16 before the Cube product.
        q_c = x[:, base:base + qc].float()
        q_r = x[:, base + qc:base + head_stride].to(torch.bfloat16).float()
        result[:, head, :qn] = torch.matmul(
            q_c.to(torch.bfloat16).float(), weight[head].float()).to(torch.bfloat16)
        even = q_r[:, 0::2].float()
        odd = q_r[:, 1::2].float()
        result[:, head, qn::2] = (
            even * cos[:, :qr // 2].float()
            - odd * sin[:, :qr // 2].float()
        ).to(torch.bfloat16)
        result[:, head, qn + 1::2] = (
            odd * cos[:, qr // 2:].float()
            + even * sin[:, qr // 2:].float()
        ).to(torch.bfloat16)
    return result


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(2026)

    device = f"npu:{device_id}"

    builder = ModelBuilder()
    runs = []
    for index, case in enumerate(CASES):
        name, m, heads, qc, qn, qr, tile_m, tile_heads = case
        x = torch.randn(
            (m, heads * (qc + qr)), dtype=torch.float32, device=device)
        weight = torch.randn(
            (heads, qc, qn), dtype=torch.bfloat16, device=device)
        sin = torch.randn((m, qr), dtype=torch.bfloat16, device=device)
        cos = torch.randn((m, qr), dtype=torch.bfloat16, device=device)
        if name == "rope-bf16-boundary":
            x.zero_()
            rotary = x.reshape(m, heads, qc + qr)[..., qc:]
            rotary[..., 0::2] = 257.0
            rotary[..., 1::2] = 256.0
            weight.zero_()
            sin.fill_(1.0)
            cos.fill_(1.0)
        output = torch.empty(
            (m, heads, qn + qr), dtype=torch.bfloat16, device=device)
        expected = reference(x, weight, sin, cos, qc, qr)
        if name == "rope-bf16-boundary":
            assert bool((expected[..., qn::2] == 0).all())
            assert bool((expected[..., qn + 1::2] == 512).all())
        inputs_before = tuple(
            tensor.clone() for tensor in (x, weight, sin, cos))

        op_id = builder.make_matmul_rope(
            x, weight, sin, cos, output,
            tiling=TilingRequest(tile_geometry={
                "TILE_M": tile_m,
                "TILE_HEADS": tile_heads,
            }),
        )
        assert op_id == index, (op_id, index)
        runs.append((
            index, name, m, heads, tile_m, tile_heads,
            (x, weight, sin, cos), inputs_before, output, expected,
        ))

    source, _ = compile_exported(builder)
    for run in runs:
        index, _, m, heads, tile_m, tile_heads, *_ = run
        resolved = builder.tiling_table()[index]
        assert resolved.tilecnt == (
            cdiv(m, tile_m) * cdiv(heads, tile_heads))
        assert resolved.tilecnt > 1
        assert resolved.tile_geometry == {
            "TILE_M": tile_m, "TILE_HEADS": tile_heads}
        assert struct.unpack("<8i", resolved.packed_args) == tuple(
            resolved.runtime.args[field]
            for field in resolved.contract.packed_layout.fields
        )

    try:
        builder.run(device_id=device_id)
        for run in runs:
            index, name, _, _, _, _, inputs, inputs_before, output, expected = run
            torch.testing.assert_close(
                output, expected, atol=2e-2, rtol=2e-2,
                msg=lambda msg: f"{index}:{name} precision mismatch: {msg}")
            if name == "rope-bf16-boundary":
                qn = inputs[1].shape[2]
                assert bool((output[..., qn::2] == 0).all())
                assert bool((output[..., qn + 1::2] == 512).all())
            for input_index, (actual, before) in enumerate(
                zip(inputs, inputs_before)
            ):
                torch.testing.assert_close(
                    actual, before, atol=0, rtol=0,
                    msg=lambda msg, input_index=input_index: (
                        f"{index}:{name} input {input_index} mutated: {msg}"))
            print(f"[PASS] {index}:{name}", flush=True)
    finally:
        builder.finalize()
    print(f"[PASS] all {len(CASES)} matmul_rope numerical cases")


if __name__ == "__main__":
    main()
