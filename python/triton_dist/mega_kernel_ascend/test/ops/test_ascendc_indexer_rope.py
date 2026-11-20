# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route smoke for indexer_rope: codegen
# (ascendc_indexer_rope_compute) + IndexerRopeTilingData packing (field-parity against the ext's own
# struct), then NPU numerical checks (exact bf16 interleave RoPE + NoPE passthrough).
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_indexer_rope

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def check_tiling_unit():
    """Host-side contract checks: no NPU, no ModelBuilder, no ext."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    spec = tiling_specs()["ascendc_indexer_rope.rows"]
    fields = spec.contract.packed_layout.fields
    assert fields == (("numTokens:i64", "numQHeads:i64", "numKHeads:i64", "headDim:i64", "ropeDim:i64", "queryStride:i64", "keyStride:i64", "cacheStride:i64"))
    assert spec.contract.packed_size == 64
    print("[OK] tiling plugin unit checks (packed ABI)")


def check_codegen(src: str) -> None:
    """The dispatch branch must route to the AscendC wrapper kernel."""
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "ascendc_indexer_rope_compute(ios, args, tileid, tilecnt)" in src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = 0
    torch.npu.set_device(device_id)

    check_tiling_unit()
    T, QH, KH, MAXPOS = 16, 2, 1, 4096
    position = torch.randint(0, MAXPOS, (T,), dtype=torch.int64,
                             device="npu")
    query = torch.randn(T, QH * 128, dtype=torch.bfloat16, device="npu")
    key = torch.randn(T, KH * 128, dtype=torch.bfloat16, device="npu")
    cache = torch.randn(MAXPOS, 64, dtype=torch.bfloat16, device="npu")
    q_out = torch.empty_like(query)
    k_out = torch.empty_like(key)

    builder = ModelBuilder()
    builder.make_ascendc_indexer_rope(position, query, key, cache,
                                      q_out, k_out)
    builder.compile()
    check_codegen(builder._dsl_src)
    resolved = builder.tiling_table()[0]
    args = resolved.runtime.args
    assert resolved.tilecnt == T
    assert resolved.packed_args == struct.pack(
        "<8q", T, QH, KH, 128, 64, QH * 128, KH * 128, 64)
    print("[OK] ascendc_indexer_rope codegen+tiling_data registered")

    builder.run(device_id=device_id)

    def rope_ref(x, cs):
        # out[2i] = x[2i]*cos[i] - x[2i+1]*sin[i];
        # out[2i+1] = x[2i+1]*cos[i] + x[2i]*sin[i]; x[64:] NoPE.
        t, s = x.shape
        xf = x.view(t, s // 128, 128).float()
        c = cs.float()
        cos, sin = c[:, :32], c[:, 32:]
        ev, od = xf[:, :, 0:64:2], xf[:, :, 1:64:2]
        out = xf.clone()
        out[:, :, 0:64:2] = ev * cos[:, None, :] - od * sin[:, None, :]
        out[:, :, 1:64:2] = od * cos[:, None, :] + ev * sin[:, None, :]
        return out.view(t, s).to(torch.bfloat16)

    cs = cache[position]
    torch.testing.assert_close(rope_ref(query, cs), q_out, atol=0, rtol=0)
    torch.testing.assert_close(rope_ref(key, cs), k_out, atol=0, rtol=0)
    print(f"[PASS] ascendc_indexer_rope ({T} tokens, {QH}Q/{KH}K heads)")


if __name__ == "__main__":
    main()
