# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compile and lower an add -> add graph directly through the L0-L3 target GraphIR chain.

Demonstrates target-path graph authoring, L2 JointPlanner compilation, L1-B
CompiledImageCache + DeviceBackendExecutor lowering, and L3 Session replay
without importing legacy ModelBuilder.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from triton_dist.mega_kernel_ascend.models_blade.ir import GraphBuilder
from triton_dist.mega_kernel_ascend.models_blade.planning import CompileRequest
from triton_dist.mega_kernel_ascend.models_blade.serving import (
    Session,
    make_device_executor,
    make_image_cache,
    make_image_compiler,
    make_torch_arena_allocator,
)
from triton_dist.mega_kernel_ascend.models_blade.target import DType, TargetSpec


def build_add_chain_program(rows: int = 33, cols: int = 256):
    """Author a direct GraphIR add -> add program."""
    g = GraphBuilder(entry="add_chain")
    x = g.input("x", (rows, cols), DType.BF16)
    y = g.input("y", (rows, cols), DType.BF16)
    mid = g.add(x, y, name="intermediate")
    out = g.add(mid, y, name="output")
    g.output("output", out)
    return g.finish()


def prepare_add_chain_session(
    x: torch.Tensor,
    y: torch.Tensor,
    output: torch.Tensor,
    *,
    target: TargetSpec,
    cache_dir: str | Path = "build/add_graph/ops",
    execution_backend: str = "decentralized",
    launch_hook=None,
):
    """Compile and prepare an add -> add target Session with real L1-B image compiler & torch arena."""
    prog = build_add_chain_program(int(x.shape[0]), int(x.shape[1]))
    executor = make_device_executor(
        arena_allocator=make_torch_arena_allocator(str(x.device)),
        launch_hook=launch_hook,
    )
    cache = make_image_cache(cache_dir)
    session = Session(
        executor=executor,
        image_cache=cache,
        image_compiler=make_image_compiler(cache_dir),
    )
    session.register_program(prog)
    req = CompileRequest(
        target=target,
        execution_backend=execution_backend,  # type: ignore[arg-type]
        op_constraints={"add": {"TILE_ROWS": 16}},
    )

    def _bind(t: torch.Tensor):
        return (int(t.data_ptr()), int(t.numel() * t.element_size()), t)

    prepared = session.prepare(
        prog.entry,
        req,
        {"x": _bind(x), "y": _bind(y), "output": _bind(output)},
    )
    return session, executor, prepared


def main():
    import torch_npu  # noqa: F401

    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"

    x_cpu = torch.randn(33, 256, dtype=torch.bfloat16)
    y_cpu = torch.randn_like(x_cpu)
    x, y = x_cpu.to(device), y_cpu.to(device)
    output = torch.empty_like(x)

    session, _executor, _prepared = prepare_add_chain_session(
        x, y, output, target=TargetSpec.ascend_950(), cache_dir="build/add_graph/ops"
    )
    try:
        session.freeze()
        session.run("add_chain", stream_id=0)
        torch.npu.synchronize()

        torch.testing.assert_close(
            output.cpu(), (x_cpu + y_cpu) + y_cpu, rtol=0, atol=0,
        )
        print("PASS: add -> add")
    finally:
        session.close()


if __name__ == "__main__":
    main()
