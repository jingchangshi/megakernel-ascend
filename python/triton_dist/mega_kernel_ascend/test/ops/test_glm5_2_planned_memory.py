# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_glm5_2_planned_memory
# CONDITION: ASCEND
"""GLM runtime capture/replay with mixed Triton and AscendC operators."""


def check_mixed_capture_and_replay():
    import os
    from unittest.mock import patch

    import torch
    import torch_npu  # noqa: F401

    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimeModelBuilder, RuntimePlan
    from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool

    torch.npu.set_device(0)
    with patch.dict(os.environ, MK_DISABLE_MEMORY_REUSE="0"):
        context = RuntimeContext({}, device="npu:0")
        builder = RuntimeModelBuilder(
            context=context, communication=None, prune=False,
            op_backends={"add": "td"},
            runtime_plan=RuntimePlan(callback="libprint_callback.so", static_fusion=True))
        x = torch.ones((1, 256), dtype=torch.bfloat16, device="npu:0")
        other = torch.ones_like(x)
        try:
            with context.capture(builder):
                value = context.tensor(x.shape, x.dtype)
                builder.make_add(x, other, value)
                view = value.detach().reshape(1, 16, 16)
                raw = value.view(torch.uint8)
                context.retain_output(view)
                context.retain_output(raw)
                for provider in ("ascendc", "td", "ascendc"):
                    output = context.tensor(x.shape, x.dtype)
                    builder.provider_policy["add"] = provider
                    builder.make_add(value, other, output)
                    value = output
                context.record("logits", value)
            assert not builder._graph.is_released(view)
            assert not builder._graph.is_released(raw)
            builder.compile_pipeline(outputs=(value,))
            report = builder.memory_report()
            assert report["reuse"] is (not report["capture"]["tensor_dump_enabled"])
            assert any(t["pool"] == int(MemoryPool.External) for t in report["tensors"])
            if not report["capture"]["tensor_dump_enabled"]:
                assert report["pools"]["Recyclable"] > 0
                assert report["capture"]["released_tensor_count"] >= 2
            assert {task.op_type for task in builder._op_table.values()} == {"add", "ascendc_add"}
            assert len(builder._execution_program()._op_table) == 1
            for step in range(2):
                x.fill_(step - 2)
                builder.run_pipeline(device_id=0)
                first = x + other
                torch.testing.assert_close(builder.resolve(view), first.reshape(view.shape), atol=0, rtol=0)
                torch.testing.assert_close(builder.resolve(raw), first.view(torch.uint8), atol=0, rtol=0)
                torch.testing.assert_close(builder.resolve(value), torch.full_like(value, step + 2), atol=0, rtol=0)
        finally:
            builder.close()


def main():
    import argparse
    import sys

    if __package__:
        from ._memory_test_runner import run_command
    else:
        from _memory_test_runner import run_command

    cases = {
        "mixed": check_mixed_capture_and_replay,
        "cube": check_cube_provider_replay,
        "async": check_async_graph_switch,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=cases, help="run one case in the current process")
    args = parser.parse_args()
    if args.case:
        import torch
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
        cases[args.case]()
        print(f"[PASS] {args.case}", flush=True)
        return

    # The AICPU runtime retains core state when switching from MIX to Vector.
    # Isolate cases while keeping graph/stream switching within the async case.
    for name in cases:
        print(f"[RUN] {name}", flush=True)
        command = [sys.executable, "-u", "-m",
                   "triton_dist.mega_kernel_ascend.test.ops.test_glm5_2_planned_memory",
                   "--case", name]
        status = run_command(command, 240)
        if status:
            print(f"[FAIL] {name}: exit={status}", file=sys.stderr, flush=True)
            raise SystemExit(status)
    print("[PASS] GLM runtime planned memory, mixed providers and replay", flush=True)


def check_cube_provider_replay():
    import torch

    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimeModelBuilder, RuntimePlan

    context = RuntimeContext({}, device="npu:0")
    builder = RuntimeModelBuilder(
        context=context, communication=None, prune=False,
        op_backends={"matmul_colmajor": "td"},
        runtime_plan=RuntimePlan(callback="libprint_callback.so"))
    x = torch.ones((16, 128), dtype=torch.bfloat16, device="npu:0")
    weight = torch.ones((128, 128), dtype=x.dtype, device=x.device)
    try:
        with context.capture(builder):
            intermediate = context.tensor(x.shape, x.dtype)
            builder.make_matmul_colmajor(x, weight, intermediate)
            builder.provider_policy["matmul_colmajor"] = "ascendc"
            output = context.tensor(x.shape, x.dtype)
            builder.make_matmul_colmajor(intermediate, weight, output)
            context.record("logits", output)
        builder.compile_pipeline(outputs=(output,))
        assert builder._execution_program()._needs_cube_event_isolation()
        for value in (1, 2):
            x.fill_(value)
            builder.run_pipeline(device_id=0)
            torch.testing.assert_close(builder.resolve(output),
                                       torch.full_like(output, value * 128 * 128), atol=0, rtol=0)
    finally:
        builder.close()


def check_async_graph_switch():
    import os
    from unittest.mock import patch

    import torch

    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimeModelBuilder, RuntimePlan

    x = torch.ones((4, 256), dtype=torch.bfloat16, device="npu:0")
    rhs = torch.ones_like(x)
    cases = []
    try:
        for depth in (2, 3):
            context = RuntimeContext({}, device=x.device)
            builder = RuntimeModelBuilder(context=context, communication=None, prune=False,
                                          op_backends={"add": "td"},
                                          runtime_plan=RuntimePlan(callback="libprint_callback.so"))
            cases.append((builder, depth, None))
            with context.capture(builder):
                value = x
                for _ in range(depth):
                    output = context.tensor(x.shape, x.dtype)
                    builder.make_add(value, rhs, output)
                    value = output
                context.record("logits", value)
            builder.compile_pipeline(outputs=(value,))
            cases[-1] = builder, depth, value
        origin = torch.npu.current_stream(x.device)
        for stream in (origin, torch.npu.Stream(device=x.device)):
            stream.wait_stream(origin)
            with torch.npu.stream(stream), patch.dict(os.environ, GLM52_TRACE_REPLAY="0"):
                snapshots = []
                for step in (1, 2):
                    x.fill_(step)
                    for index in (0, 1, 0):
                        builder, depth, output = cases[index]
                        builder.run_pipeline(device_id=0)
                        snapshots.append((output.clone(), step + depth))
                        builder.record_consumer(stream)
                for actual, expected in snapshots:
                    torch.testing.assert_close(actual, torch.full_like(actual, expected), atol=0, rtol=0)
    finally:
        for builder, _, _ in cases:
            builder.close()


if __name__ == "__main__":
    main()
