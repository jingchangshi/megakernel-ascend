# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Reproduce UB corruption with independent VEC and MIX ops on one core group.

See issue 36
"""

import argparse
import os
from pathlib import Path
import runpy

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from triton_dist.mega_kernel_ascend.core.registry import OpIOPolicy, registry
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingRequest
from triton_dist.tools.ascend_exports import build

TILES = 257
WIDTH = 8192
SIDE = 32


@triton.jit
def ub_vector_compute(ios, args, tileid, tilecnt, WIDTH: tl.constexpr,
                      ROUNDS: tl.constexpr):
    with al.scope(core_mode="vector"):
        io = ios.to(tl.pointer_type(tl.uint64))
        x = tl.load(io).to(tl.pointer_type(tl.float32))
        y = tl.load(io + 1).to(tl.pointer_type(tl.float32))
        out = tl.load(io + 2).to(tl.pointer_type(tl.float32))
        offsets = tileid * WIDTH + tl.arange(0, WIDTH)
        value = tl.load(x + offsets)
        delta = tl.load(y + offsets)
        # Keep a vector live across enough work for the cube to enter MIX.
        for _ in range(ROUNDS):
            value = tl.abs(value - delta)
        tl.store(out + offsets, value)


@triton.jit
def ub_mix_compute(ios, args, tileid, tilecnt, SIDE: tl.constexpr):
    io = ios.to(tl.pointer_type(tl.uint64))
    a = tl.load(io).to(tl.pointer_type(tl.float16))
    b = tl.load(io + 1).to(tl.pointer_type(tl.float16))
    out = tl.load(io + 2).to(tl.pointer_type(tl.float32))
    r = tl.arange(0, SIDE)
    offsets = tileid * SIDE * SIDE + r[:, None] * SIDE + r[None, :]
    lhs = tl.load(a + offsets)
    rhs = tl.load(b + offsets)
    # Cube produces the accumulator; vector consumes it through UB.
    value = tl.dot(lhs, rhs)
    tl.store(out + offsets, tl.abs(value) + 1.0)


def _vector_call(task):
    return (f"ub_vector_compute(ios, args, tileid, tilecnt, "
            f"WIDTH={task.io_tensors[1][0].shape[1]}, "
            f"ROUNDS={task.extra_params['rounds']})")


def _mix_call(task):
    return (f"ub_mix_compute(ios, args, tileid, tilecnt, "
            f"SIDE={task.extra_params['side']})")


for _name, _compute, _codegen in (
    ("ub_vector_probe", ub_vector_compute, _vector_call),
    ("ub_mix_probe", ub_mix_compute, _mix_call),
):
    registry.register_op(
        op_type=_name, compute=_compute, codegen_func=_codegen,
        tiling_spec_key="add.rows", io_policy=OpIOPolicy(external=True),
        compiler_options={"num_stages": 1},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--block-dim", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    if min(options.block_dim, options.rounds, options.repeats) < 1:
        parser.error("--block-dim, --rounds and --repeats must be positive")
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.set_num_threads(4)
    torch.npu.set_device(options.device)
    device = f"npu:{options.device}"

    # VEC: repeat abs(x - 7). Compute the reference for the 29 input values.
    indices = torch.arange(TILES * WIDTH).reshape(TILES, WIDTH) % 29
    x = indices.float()
    reference = torch.arange(29).float()
    for _ in range(options.rounds):
        reference = (reference - 7).abs()
    vector_expected = reference[indices]
    vector_inputs = [x.to(device), torch.full_like(x, 7, device=device)]
    vector_out = torch.empty_like(x, device=device)

    # MIX: abs(A @ I) + 1. Multiplication by identity gives an exact reference.
    a = ((torch.arange(TILES * SIDE * SIDE).reshape(TILES, SIDE * SIDE) % 17) - 8).half()
    b = torch.eye(SIDE).half().repeat(TILES, 1, 1).reshape(TILES, SIDE * SIDE)
    mix_expected = a.float().abs() + 1
    mix_inputs = [a.to(device), b.to(device)]
    mix_out = torch.empty_like(mix_expected, device=device)

    print(f"[UB_CONFIG] device={options.device} block_dim={options.block_dim} "
          f"tiles_per_op={TILES} logical_tasks={2 * TILES} "
          f"rounds={options.rounds} repeats={options.repeats}", flush=True)
    builder = ModelBuilder(intended_block_dim=options.block_dim)
    try:
        # Two independent graph nodes, one row per tile: no dependency between them.
        builder.make_op(
            "ub_vector_probe", vector_inputs, [vector_out],
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}),
            attrs={"rounds": options.rounds},
        )
        builder.make_op(
            "ub_mix_probe", mix_inputs, [mix_out],
            tiling=TilingRequest(tile_geometry={"TILE_ROWS": 1}),
            attrs={"side": SIDE},
        )

        # Export the two ops, then compile the dispatch that calls them.
        directory = Path("build/ub_overlap") / (
            f"d{options.device}_g{options.block_dim}_t{TILES}_r{options.rounds}")
        directory.mkdir(parents=True, exist_ok=True)
        manifest = builder.export_ops(directory / "exports.py")
        artifacts = directory / "artifacts"
        for name, spec in runpy.run_path(str(manifest))["EXPORTS"].items():
            build(name, spec, artifacts)
        (directory / "caller.py").write_text(builder.compile(export_dir=artifacts))

        for repeat in range(options.repeats):
            vector_out.fill_(float("nan"))
            mix_out.fill_(float("nan"))
            torch.npu.synchronize()
            builder.run(device_id=options.device, aicpu_block_dim=1)
            torch.npu.synchronize()
            for name, actual, expected in (
                ("VEC", vector_out, vector_expected), ("MIX", mix_out, mix_expected),
            ):
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
                print(f"[UB_RESULT] repeat={repeat + 1} op={name} PASS", flush=True)
    finally:
        builder.finalize()


if __name__ == "__main__":
    main()
