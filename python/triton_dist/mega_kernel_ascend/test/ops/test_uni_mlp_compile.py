# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Unified Blade API compile smoke: same make_fc1 -> silu_mul_up -> fc2 sequence
# as mega_triton_kernel test_mlp_layer, with no manual tensor declarations.
# This deliberately does not launch: silu_mul_up_compute and cross-op TileGraph
# synchronization are not runtime-ready yet.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_uni_mlp_compile
from __future__ import annotations

import os

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend import ModelBuilder
from triton_dist.mega_triton_kernel.core.op_graph import (
    MemoryPool,
    build_opgraph_from_graph,
)


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"

    batch, seq_len = 1, 1
    hidden_size = 512
    intermediate_size = 1024
    dtype = torch.bfloat16

    fc1_weight = torch.randn(
        (intermediate_size * 2, hidden_size), dtype=dtype, device=device
    ) / 10
    fc2_weight = torch.randn(
        (hidden_size, intermediate_size), dtype=dtype, device=device
    ) / 10
    mlp_in = torch.randn(
        (batch * seq_len, hidden_size), dtype=dtype, device=device
    )
    fc1_out = torch.zeros(
        (batch * seq_len, intermediate_size * 2), dtype=dtype, device=device
    )
    act_out = torch.zeros(
        (batch * seq_len, intermediate_size), dtype=dtype, device=device
    )
    fc2_out = torch.zeros(
        (batch * seq_len, hidden_size), dtype=dtype, device=device
    )

    builder = ModelBuilder()  # default backend=blade
    id0 = builder.make_fc1(mlp_in, fc1_weight, fc1_out)
    id1 = builder.make_silu_mul_up(fc1_out, act_out)
    id2 = builder.make_fc2(act_out, fc2_weight, fc2_out)
    assert (id0, id1, id2) == (0, 1, 2)

    # The Blade runtime consumes these addresses directly. All three make_*
    # registrations use external=True, including their shared intermediate IO.
    graph = build_opgraph_from_graph(builder._graph)
    for tensor in graph.tensors:
        assert tensor.desc.pool_hint == MemoryPool.External, tensor.name
        assert tensor.desc.external_addr != 0, tensor.name

    src, op_src = compile_exported(builder)
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "if dispatch_type == 0:" in src
    assert "elif dispatch_type == 1:" in src
    assert "elif dispatch_type == 2:" in src
    assert op_src.count("matmul_colmajor_compute(") == 2
    assert op_src.count("silu_mul_up_compute(") == 1
    print("[OK] uni API mlp compile: fc1 -> silu_mul_up -> fc2 (op_id 0/1/2)")


if __name__ == "__main__":
    main()
