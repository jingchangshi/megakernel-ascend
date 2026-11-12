# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""NPU numerical tests: python -m triton_dist.mega_kernel_ascend.test.ops.test_indexer_rope_blade."""
import argparse
import os
import struct
import subprocess
import sys

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


CASES = {'unit': (1, 1, 1, 8, 0), 'tail': (53, 3, 2, 8, 0),
         'padded': (19, 5, 1, 3, 16), 'many-heads': (130, 64, 1, 8, 32)}


def reference(x, position, cache):
    """Independent PyTorch interleaved formula, using rounded BF16 inputs."""
    xf = x.float()
    trig = cache[position.long()].float()
    cos, sin = trig[:, None, :32], trig[:, None, 32:64]
    even, odd = xf[..., :64:2], xf[..., 1:64:2]
    result = x.clone()
    result[..., :64:2] = (even * cos - odd * sin).to(x.dtype)
    result[..., 1:64:2] = (odd * cos + even * sin).to(x.dtype)
    return result


def guarded_heads(tokens, heads, padding, device, fill):
    """Pad token strides and put guard rows before/after the logical tensor."""
    backing = torch.full((tokens+2, heads*128+padding), fill,
                         dtype=torch.bfloat16, device=device)
    view = backing[1:-1, :heads*128].view(tokens, heads, 128)
    return backing, view


def run_case(case, auto=False):
    os.environ['TRITON_MEGAKERNEL'] = '1'
    torch.manual_seed(2026)
    m, qh, kh, rows, padding = CASES[case]
    positions = torch.arange(m, dtype=torch.int64) % 17
    positions[0] = 16
    if m > 1:
        positions[-1] = 0  # repeated and non-monotonic positions
    angles = torch.randn(17, 32)
    cache_cpu = torch.cat((angles.cos(), angles.sin()), dim=1).to(torch.bfloat16)
    cache_cpu[0, :32] = 1
    cache_cpu[0, 32:] = 0
    cache_cpu[16, :32] = 0
    cache_cpu[16, 32:] = 1  # exact quarter rotation catches sign/order mistakes
    q_cpu = torch.randn(m, qh, 128, dtype=torch.bfloat16)
    k_cpu = torch.randn(m, kh, 128, dtype=torch.bfloat16)
    # Preserve signed zero in NoPE as well as ordinary finite values.
    q_cpu[..., 64] = -0.0
    k_cpu[..., 65] = -0.0
    expected_q, expected_k = reference(q_cpu, positions, cache_cpu), reference(k_cpu, positions, cache_cpu)
    qb, q = guarded_heads(m, qh, padding, 'npu', 11)
    kb, k = guarded_heads(m, kh, padding, 'npu', 13)
    qob, qo = guarded_heads(m, qh, 2*padding, 'npu', 37)
    kob, ko = guarded_heads(m, kh, 3*padding, 'npu', 41)
    q.copy_(q_cpu)
    k.copy_(k_cpu)
    cb = torch.full((17, 64+padding), 7, dtype=torch.bfloat16, device='npu')
    cache = cb[:, :64]
    cache.copy_(cache_cpu)
    position = positions.to('npu')
    originals = [t.cpu().clone() for t in (position, qb, kb, cb)]
    builder = ModelBuilder(tiling_options=TilingOptions(prune=auto), hardware=HardwareProfile.pinned('950'))
    try:
        op = builder.make_indexer_rope(position, q, k, cache, qo, ko,
                                      **({} if auto else {'TILE_ROWS': rows}))
        r = builder.tiling_table()[op]
        chosen = r.tile_geometry['TILE_ROWS']
        assert r.tilecnt == (m+chosen-1)//chosen
        assert struct.unpack('<10i', r.packed_args) == (
            m, qh, kh, q.stride(0), k.stride(0), cache.stride(0),
            qo.stride(0), ko.stride(0), 17, chosen)
        if auto:
            report = builder.tiling_report()[op]
            assert report.origin == 'provisional' and report.candidate_count > 1
            assert report.hardware_source == 'pinned' and report.fallback_reason is None
        else:
            assert chosen == rows
            assert m % rows != 0
        src, op_src = compile_exported(builder)
        assert "indexer_rope_compute(ios, args, tileid, tilecnt, BLOCK_N=128)" in op_src
        builder.run(device_id=q.device.index)
        torch.npu.synchronize()
        for actual, expected in ((qo, expected_q), (ko, expected_k)):
            actual = actual.cpu()
            # FP32 operation contraction may differ at BF16 rounding boundaries.
            torch.testing.assert_close(actual[..., :64], expected[..., :64], rtol=1e-2, atol=1e-2)
            assert torch.equal(actual[..., 64:].contiguous().view(torch.int16),
                               expected[..., 64:].contiguous().view(torch.int16))
            for token in (0, m-1):
                if positions[token].item() in (0, 16):
                    assert torch.equal(actual[token].contiguous().view(torch.int16),
                                       expected[token].contiguous().view(torch.int16))
        for backing, heads, sentinel in ((qob, qh, 37), (kob, kh, 41)):
            host = backing.cpu()
            assert torch.all(host[0] == sentinel) and torch.all(host[-1] == sentinel)
            assert torch.all(host[1:-1, heads*128:] == sentinel)
        for actual, expected in zip((position, qb, kb, cb), originals):
            assert torch.equal(actual.cpu(), expected)
        print(f'[PASS] indexer_rope {case}: auto={auto}, tiles={r.tilecnt}')
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('all', *CASES), default='all')
    parser.add_argument('--auto', action='store_true')
    args = parser.parse_args()
    if args.case != 'all':
        run_case(args.case, args.auto)
        return
    for case in CASES:
        # test.sh invokes this file directly, so __package__ can be None.
        command = [
            sys.executable, '-m',
            'triton_dist.mega_kernel_ascend.test.ops.test_indexer_rope_blade',
            '--case', case,
        ]
        if args.auto:
            command.append('--auto')
        subprocess.run(command, check=True, timeout=240)


if __name__ == '__main__':
    main()
