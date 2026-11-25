# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_sort_qli_blade
# CONDITION: ASCEND
"""Check QLI and MoE routing sort in the same exported MIX graph."""

import argparse
import os

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.test.ops.test_moe_sort_expertidx_and_token_count_blade import (
    E_LOCAL,
    check_metadata,
)
from triton_dist.mega_kernel_ascend.test.ops.test_quant_lightning_indexer_blade import (
    add_case,
)


def run_case(device_id=0, repeat=1):
    torch.npu.set_device(device_id)
    device = torch.device("npu", device_id)
    builder = ModelBuilder()
    try:
        # Two rows of 32 indices in [0, 64) are valid expert IDs. Consume
        # QLI's actual output so the graph also exercises the dependency.
        short, short_ref = add_case(
            builder, "BSND", 0, "fp8", s2=64, key_length=64,
            sparse_count=32, ranked_fixture=True,
        )
        expert_idx = short.reshape(8, 8)
        n = expert_idx.numel()
        workspace = torch.empty(2 * n + E_LOCAL + 1, dtype=torch.int32, device=device)
        row_map = torch.empty(n, dtype=torch.int32, device=device)
        counts = torch.empty(E_LOCAL, dtype=torch.int64, device=device)
        active = torch.empty(E_LOCAL + 1, dtype=torch.int32, device=device)
        builder.make_moe_sort_expertidx_and_token_count(
            expert_idx, workspace, row_map, counts, active)
        # Include the long-row sort/merge variant in the linked graph too.
        long, long_ref = add_case(
            builder, "BSND", 0, "fp8", s2=2303, key_length=2303,
            sparse_count=2048, ranked_fixture=True,
        )
        compile_exported(builder)
        for iteration in range(repeat):
            short.fill_(-7)
            long.fill_(-7)
            workspace.zero_()
            workspace[2 * n:].fill_(-1)
            row_map.fill_(-1)
            counts.fill_(-1)
            active.fill_(-1)
            torch.npu.synchronize()
            builder.run(device_id=device_id)
            torch.npu.synchronize()
            torch.testing.assert_close(short.cpu(), short_ref, atol=0, rtol=0)
            torch.testing.assert_close(long.cpu(), long_ref, atol=0, rtol=0)
            check_metadata(
                short_ref.reshape(8, 8), workspace.cpu(), row_map.cpu(),
                counts.cpu(), active.cpu(),
            )
            print(f"[PASS] QLI short/long + MoE metadata run={iteration + 1}", flush=True)
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error("--repeat must be positive")
    os.environ["TRITON_MEGAKERNEL"] = "1"
    run_case(options.device, options.repeat)


if __name__ == "__main__":
    main()
