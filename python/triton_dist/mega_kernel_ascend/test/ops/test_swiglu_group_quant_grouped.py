# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke for the GROUPED swiglu_group_quant entry used by the
# MoE layer: int64 group_list cumulative expert boundaries + int64
# expert_depend and expert graph dependency slots. Dispatch
# follows the vendor: min(32, experts) tiles, each striping the lanes.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_swiglu_group_quant_grouped

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.swiglu_group_quant_config import column_pass
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N2, G = 256, 1024, 4          # x [M, 2N]; G expert lanes
N = N2 // 2
GROUP_LIST = [64, 128, 192, 256]  # int64 cumulative lane boundaries


def expected_call(resolved):
    """The codegen line for a resolved tiling (block + column pass)."""
    block = resolved.inner_block
    cols = int(resolved.runtime.args["N"])
    full, tail = column_pass(cols, int(block["BLOCK_N"]))
    return (
        "swiglu_group_quant_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={block['BLOCK_M']}, BLOCK_N={block['BLOCK_N']}, "
        f"N_FULL={full}, BLOCK_N_TAIL={tail}, CLAMP_LIMIT=0.0, HAS_CLAMP=0, "
        f"HAS_WEIGHT=0, WRITE_ORIGIN=1, HAS_GROUPS=1, N_COLS={cols})")


def check_codegen(src: str, *, op_src=None, resolved=None) -> None:
    if op_src is None:
        op_src = src
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert expected_call(resolved) in op_src
    assert "if dispatch_type == 0:" in src


def main():
    device_id = int(os.environ.get("SWIGLU_TEST_DEVICE", "0"))
    torch.npu.set_device(device_id)

    torch.manual_seed(0)
    x = torch.randn(M, N2, dtype=torch.bfloat16, device="npu")
    group_list = torch.tensor(GROUP_LIST, dtype=torch.int64, device="npu")
    expert_depend = torch.zeros(G, dtype=torch.int64, device="npu")
    y = torch.empty(M, N, dtype=torch.float8_e4m3fn, device="npu")
    # AscendC pair layout: [M, ceil(N/64), 2] E8M0 bytes.
    y_scale = torch.empty(M, (N + 63) // 64, 2, dtype=torch.float8_e8m0fnu,
                          device="npu")
    y_origin = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    expert = torch.full((G,), -1, dtype=torch.int64, device="npu")

    builder = ModelBuilder()
    op_id = builder.make_swiglu_group_quant(
        x, y, y_scale, y_origin,
        group_list=group_list, expert_depend=expert_depend, expert=expert)
    resolved = builder.tiling_table()[op_id]
    src, op_src = compile_exported(builder)

    check_codegen(src, op_src=op_src, resolved=resolved)
    assert dict(resolved.tile_geometry) == {}
    assert resolved.tilecnt == min(32, G), resolved.tilecnt
    expected_args = dict(M=M, N=N, GROUPS=G, ROW_FACTOR=26, D_FACTOR=N,
                         D_LOOP=1, TAIL_D_FACTOR=N)
    assert resolved.runtime.args == expected_args, resolved.runtime.args
    assert struct.unpack("<7i", resolved.packed_args) == tuple(expected_args.values())
    print(f"[OK] grouped codegen+tiling: block={dict(resolved.inner_block)} "
          f"{resolved.tilecnt} tiles, "
          f"packed={struct.unpack('<7i', resolved.packed_args)}")

    builder.run(device_id=device_id, synchronize=True)

    # Lane rows are a partition of [0, M): every row must be quantized from
    # its own SwiGLU value regardless of which lane owned it.
    g, u = x[:, :N].float(), x[:, N:].float()
    ref_origin = (g * torch.sigmoid(g) * u).to(torch.bfloat16)
    torch.testing.assert_close(ref_origin, y_origin, atol=2e-2, rtol=2e-2)

    s = torch.exp2(y_scale.view(torch.uint8).float() - 127.0).view(M, -1)
    srep = s.repeat_interleave(32, dim=1)
    deq = y.float() * srep
    err = (y_origin.float() - deq).abs()
    q = (y_origin.float() / srep).abs()
    ulp = torch.exp2(torch.floor(torch.log2(q.clamp(min=1e-30))) - 3)
    sat = (q - 448.0).clamp(min=0.0)
    tol = (ulp + sat) * srep + 2e-2 + 1e-6
    assert bool((err <= tol).all()), (
        f"max dequant err {err.max().item()} exceeds {tol.max().item()}")

    # AscendC uses this output only for tile-graph edges.
    assert bool((expert == -1).all()), expert.cpu()

    print(f"[PASS] grouped swiglu_group_quant ({M}x{N2}, {G} expert lanes)")


if __name__ == "__main__":
    main()
