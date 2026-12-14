# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""NPU regression for cached A reuse across native repeated MXFP8 workers."""
import argparse

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported


def check_repeated_workers(device_id):
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    for m, n, k, budget in ((1025, 3072, 6144, 32), (2049, 3072, 6144, 32),
                            (120, 512, 6144, 4), (1, 6144, 2048, 24)):
        torch.manual_seed(20261212 + m)
        a = (torch.randn(m, k) / 4).to(torch.float8_e4m3fn)
        b = (torch.randn(n, k) / 4).to(torch.float8_e4m3fn)
        sa = torch.randint(124, 129, (m, k // 32), dtype=torch.uint8)
        sb = torch.randint(124, 129, (n, k // 32), dtype=torch.uint8)
        scaled_a = a.float() * torch.exp2(sa.float() - 127).repeat_interleave(32, 1)
        scaled_b = b.float() * torch.exp2(sb.float() - 127).repeat_interleave(32, 1)
        expected = (scaled_a @ scaled_b.T).to(torch.bfloat16).to(device)
        inputs = [t.to(device) for t in (a, b, sa, sb)]
        output = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        builder = ModelBuilder(platform="950")
        try:
            builder.make_matmul_mxfp8_colmajor(*inputs, output, tile_count=budget)
            _, op_src = compile_exported(builder)
            resolved = builder.tiling_table()[0]
            tn = resolved.tile_geometry["TILE_N"]
            blocks = ((m + 15) // 16) * ((n + tn - 1) // tn)
            if m > 16:
                assert blocks > resolved.tilecnt, "must exercise worker reuse"
                assert tn > resolved.inner_block["BLOCK_SIZE_N"]
            else:
                assert tn == resolved.inner_block["BLOCK_SIZE_N"]
            assert "CACHE_A=True" in op_src
            # Exercise repeated and single-panel workers, including partial M rows.
            for _ in range(3):
                output.fill_(float("nan"))
                torch.npu.synchronize()
                builder.run(device_id=device_id)
                torch.npu.synchronize()
                assert torch.isfinite(output).all().item()
                torch.testing.assert_close(output, expected, atol=0.03125, rtol=0.02)
        finally:
            builder.finalize()
        print(f"[PASS] cached A repeated workers M={m}, tiles={resolved.tilecnt}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    check_repeated_workers(parser.parse_args().device)
