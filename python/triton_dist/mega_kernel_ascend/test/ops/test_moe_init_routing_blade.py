# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Representative moe_init_routing NPU cases with replay and output guards.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_init_routing_blade
"""

import argparse
import importlib.util
import os
import json
import traceback
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions

MODULE = "triton_dist.mega_kernel_ascend.test.ops.test_moe_init_routing_blade"
# case: (dtype, tiling mode); avoid a full shape/dtype/mode Cartesian product.
INVALID_INDICES = (
    "row_negative",
    "row_upper",
    "row_duplicate",
    "row_int_min",
    "expert_negative",
    "expert_upper",
    "expert_int_max",
)

# Numeric case names describe real route counts, not the padded sort width.
CASES = {
    "routing_max_routes": ("float32", "prune"),
    "routing_tail_max": ("float32", "prune"),
    "routing_sort32": ("float16", "baseline"),
    "routing_sort31": ("float32", "prune"),
    "routing_sort33": ("bfloat16", "prune"),
    "routing_sort128": ("float32", "prune"),
    "routing_tiny": ("float32", "baseline"),
    "routing_permuted": ("float16", "prune"),
    "routing_partition": ("bfloat16", "prune"),
    "routing_skew": ("float32", "prune"),
    "routing_equal": ("bfloat16", "prune"),
    "routing_wide": ("float16", "prune"),
    "routing_boundaries": ("float32", "prune"),
    "routing_large": ("bfloat16", "prune"),
}


def make_case(case, dtype, step=0):
    import torch

    g = torch.Generator().manual_seed(30191 + step)
    rand = lambda shape: (torch.randn(shape, generator=g) * 0.25).to(dtype)
    t, h, k, e = {
        "routing_max_routes": (512, 1, 4, 4096),
        "routing_tail_max": (2047, 1, 1, 4096),
        "routing_sort32": (16, 33, 2, 4),
        "routing_sort31": (31, 1, 1, 4),
        "routing_sort33": (11, 65, 3, 4),
        "routing_sort128": (32, 33, 4, 4096),
        "routing_tiny": (1, 1, 1, 1),
        "routing_permuted": (5, 33, 3, 7),
        "routing_partition": (65, 17, 3, 9),
        "routing_skew": (129, 1, 1, 64),
        "routing_equal": (7, 129, 2, 4),
        "routing_wide": (17, 513, 3, 23),
        "routing_boundaries": (43, 65, 3, 64),
        "routing_large": (257, 17, 4, 64),
    }[case]
    x = rand((t, h))
    rows = torch.arange(t * k, dtype=torch.int32).reshape(k, t).T.contiguous()
    if case.startswith("routing_sort") or case in (
        "routing_tail_max",
        "routing_permuted",
        "routing_equal",
        "routing_wide",
        "routing_boundaries",
        "routing_large",
    ):
        rows = torch.randperm(t * k, generator=g).int().reshape(t, k)
    ids = torch.randint(e, (t, k), generator=g, dtype=torch.int32)
    if case in ("routing_skew", "routing_equal"):
        ids.fill_(step % e)
    if case == "routing_sort128":
        ids.flatten()[::2] = 4095
        ids.flatten()[1::2] = 0
    order = ids.flatten().argsort(stable=True)
    source_ids = rows.flatten()[order].long()
    inverse = torch.empty(t * k, dtype=torch.int32)
    inverse[source_ids] = torch.arange(t * k, dtype=torch.int32)
    return (
        "moe_init_routing",
        dict(input=x, row_idx=rows, expert_idx=ids),
        dict(
            expanded_x=x[source_ids % t].clone(),
            expanded_row_idx=inverse,
            expanded_expert_idx=ids.flatten()[order].clone(),
        ),
        dict(num_experts=e),
    )


def register_case(builder, inputs, outputs, attrs, **options):
    return builder.make_moe_init_routing(**inputs, **outputs, **attrs, **options)


def check_sort_workspace(task, fresh):
    scratch = task.io_tensors[1][3].cpu()
    width = scratch.shape[1]
    ids = fresh["expert_idx"].flatten().long()
    rows = fresh["row_idx"].flatten().long()
    n = ids.numel()
    lanes = torch.arange(width)
    padded_ids = torch.full((width,), task.extra_params["num_experts"], dtype=torch.int64)
    padded_ids[:n] = ids
    padded_rows = lanes.clone()
    padded_rows[:n] = rows
    expert_keys = -(padded_ids * width + lanes)
    order = expert_keys.argsort(descending=True)
    route_keys = -(order * width + lanes)
    route_ordered = route_keys.sort(descending=True).values
    source_keys = -(padded_rows * width + (-route_ordered) % width)
    source_ordered = source_keys.sort(descending=True).values
    # Compare every dummy lane too; padding is an identity permutation now.
    expected = torch.stack(
        (expert_keys[order], route_keys, route_ordered, source_keys, source_ordered, expert_keys)
    ).int()
    if not torch.equal(scratch, expected):
        # Keep exact validation, but report the first broken producer/consumer
        # boundary without requiring a separate diagnostic NPU run.
        names = ("expert_sorted", "route_keys", "route_sorted", "source_keys", "source_sorted", "expert_keys")
        report = {}
        for i in (5, 0, 1, 2, 3, 4):
            bad = (scratch[i] != expected[i]).nonzero().flatten()
            sample = bad[:6]
            report[names[i]] = dict(
                mismatches=bad.numel(),
                indices=sample.tolist(),
                actual=scratch[i, sample].tolist(),
                expected=expected[i, sample].tolist(),
            )
        derived = -(((-scratch[0, :n].long()) % width) * width + lanes[:n])
        report["route_keys_vs_stored_expert_sorted"] = int((scratch[1, :n].long() != derived).sum())
        real_order = order[:n]
        source = rows[real_order]
        inverse = torch.empty(n, dtype=torch.int32)
        inverse[source] = lanes[:n].int()
        references = (fresh["input"][source % fresh["input"].shape[0]], inverse, ids[real_order])
        report["public_output_mismatches"] = {
            name: int((out.cpu() != reference).sum())
            for name, out, reference in zip(
                ("expanded_x", "inverse", "sorted_experts"), task.io_tensors[1][:3], references
            )
        }
        print("[routing workspace diagnostics] " + json.dumps(report, indent=2), flush=True)
        artifact = os.getenv("ROUTING_SORT_ARTIFACT_DIR")
        if artifact:
            Path(artifact).mkdir(parents=True, exist_ok=True)
            Path(artifact, "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.testing.assert_close(scratch, expected, atol=0, rtol=0)


def corrupt_indices(inputs, kind, num_experts):
    rows, experts = inputs["row_idx"].view(-1), inputs["expert_idx"].view(-1)
    if kind == "row_negative":
        rows[0] = -1
    elif kind == "row_upper":
        rows[0] = rows.numel()
    elif kind == "row_duplicate":
        rows[0] = rows[1]
    elif kind == "row_int_min":
        rows[0] = -2147483648
    elif kind == "expert_negative":
        experts[0] = -1
    elif kind == "expert_upper":
        experts[0] = num_experts
    elif kind == "expert_int_max":
        experts[0] = 2147483647
    else:
        raise ValueError(kind)


def run_case(case, *, device_id=0, mode=None, invalid=None):
    import torch_npu  # noqa: F401

    os.environ.update(TRITON_MEGAKERNEL="1", TRITON_ALL_BLOCKS_PARALLEL="0")
    torch.npu.set_device(device_id)
    dtype_name, default_mode = CASES[case]
    dtype = getattr(torch, dtype_name)
    _, cpu, references, attrs = make_case(case, dtype)
    device = f"npu:{device_id}"
    inputs = {name: value.to(device) if value is not None else None for name, value in cpu.items()}
    storage = {
        name: torch.full((value.numel() + 64,), 19, dtype=value.dtype, device=device)
        for name, value in references.items()
    }
    outputs = {name: storage[name][32:-32].view(value.shape) for name, value in references.items()}
    builder = ModelBuilder(
        intended_block_dim=24,
        tiling_options=TilingOptions(prune=(mode or default_mode) == "prune", fallback="error"),
    )
    artifact = os.getenv("ROUTING_SORT_ARTIFACT_DIR")
    context = dict(
        case=case,
        mode=mode or default_mode,
        pid=os.getpid(),
        device=device_id,
        stage="register",
        passed=False,
        invalid=invalid,
        valid_replays=0,
        expected_validation_failure=False,
    )

    def record(stage):
        context["stage"] = stage
        context["binary"] = getattr(builder, "_megakernel_o_path", None)
        if artifact:
            Path(artifact).mkdir(parents=True, exist_ok=True)
            Path(artifact, "result.json").write_text(json.dumps(context, indent=2) + "\n")

    try:
        record("register")
        register_case(builder, inputs, outputs, attrs)
        assert len(builder._op_table) == 1
        task = next(iter(builder._op_table.values()))
        assert len(task.io_tensors[0]) == 3 and len(task.io_tensors[1]) == 4
        assert not builder.tile_dependency_gap()
        context["sort_implementation"] = "max_reduction" if task.inner_block["BLOCK_R"] <= 256 else "al.sort"
        print(f"[ROUTING SORT] {context['sort_implementation']}", flush=True)
        print(f"[TILING] {case}: {builder.tiling_report()}", flush=True)
        print(f"[routing single] {case}/{mode or default_mode}: compile.start", flush=True)
        record("compile")
        source = builder.compile()
        if artifact:
            Path(artifact, "kernel.source").write_text(source)
        for step in range(3):
            _, fresh, references, _ = make_case(case, dtype, step)
            if invalid is not None and step == 1:
                corrupt_indices(fresh, invalid, attrs["num_experts"])
            for name, value in inputs.items():
                if value is not None:
                    value.copy_(fresh[name])
            for task in builder._op_table.values():
                for value in task.io_tensors[1]:
                    value.fill_(torch.nan if value.is_floating_point() else -313)
                # Distinguish stale reads from each GM stage and each replay.
                # No scratch region is a kernel input; all must be overwritten.
                for region, value in enumerate(task.io_tensors[1][3]):
                    value.fill_(-(313 + step * 101 + region * 17))
            torch.npu.synchronize()
            print(f"[routing single] {case}/{mode or default_mode}: run.start replay={step}", flush=True)
            context["step"] = step
            record("launch")
            builder.run(device_id=device_id)
            record("synchronize")
            torch.npu.synchronize()
            record("compare")
            check_sort_workspace(task, fresh)
            for name, actual in outputs.items():
                expected = references[name]
                actual = actual.cpu()
                bits = torch.int16 if actual.element_size() == 2 else torch.int32
                torch.testing.assert_close(actual.view(bits), expected.view(bits), atol=0, rtol=0)
                for guard in (storage[name][:32], storage[name][-32:]):
                    assert torch.all(guard.cpu() == 19)
            for name, actual in inputs.items():
                expected = fresh[name]
                bits = torch.int16 if actual.element_size() == 2 else torch.int32
                torch.testing.assert_close(actual.cpu().view(bits), expected.view(bits), atol=0, rtol=0)
            if invalid is not None and step == 1:
                raise AssertionError("invalid indices were not rejected")
            context["valid_replays"] += 1
            print(f"[PASS] {case}: replay {step}", flush=True)
        context["passed"] = True
        record("done")
    except Exception as exc:
        context["expected_validation_failure"] = (
            invalid is not None
            and context["valid_replays"] == 1
            and context.get("step") == 1
            and context["stage"] in ("launch", "synchronize")
            and isinstance(exc, RuntimeError)
        )
        context["traceback"] = traceback.format_exc()
        record(context["stage"])
        raise
    finally:
        builder.finalize()


def command(case, device_id=0, mode=None):
    result = [
        sys.executable,
        "-u",
        "-m",
        MODULE,
        "--case",
        case,
        "--device",
        str(device_id),
    ]
    return result if mode is None else [*result, "--mode", mode]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mode", ("baseline", "prune"))
def test_precision_and_replay(case, mode, tmp_path):
    if importlib.util.find_spec("torch_npu") is None:
        if os.getenv("MOE_PRIMITIVES_REQUIRE_NPU") == "1":
            pytest.fail("torch_npu is unavailable")
        pytest.skip("requires Ascend NPU and torch_npu")
    env = {**os.environ, "ROUTING_SORT_ARTIFACT_DIR": str(tmp_path)}
    print(f"[routing sort artifacts] {tmp_path}", flush=True)
    subprocess.run(command(case, int(os.getenv("DEVICE_ID", "0")), mode), check=True, timeout=1200, env=env)


@pytest.mark.parametrize("invalid", INVALID_INDICES)
def test_invalid_indices_are_rejected_on_replay(invalid, tmp_path):
    if importlib.util.find_spec("torch_npu") is None:
        if os.getenv("MOE_PRIMITIVES_REQUIRE_NPU") == "1":
            pytest.fail("torch_npu is unavailable")
        pytest.skip("requires Ascend NPU and torch_npu")
    env = {**os.environ, "TRITON_DEBUG": "1", "ROUTING_SORT_ARTIFACT_DIR": str(tmp_path)}
    result = subprocess.run(
        [*command("routing_sort33", int(os.getenv("DEVICE_ID", "0"))), "--invalid", invalid],
        env=env,
        text=True,
        capture_output=True,
        timeout=1200,
    )
    (tmp_path / "worker.log").write_text(result.stdout + result.stderr)
    path = tmp_path / "result.json"
    context = json.loads(path.read_text()) if path.exists() else {}
    # First require a correct replay of the same compiled kernel. Compile
    # failures and comparison failures must not count as input rejection.
    assert context.get("expected_validation_failure"), f"{invalid}: {context}; log={tmp_path / 'worker.log'}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--device", type=int, default=int(os.getenv("DEVICE_ID", "0")))
    parser.add_argument("--mode", choices=("baseline", "prune"))
    parser.add_argument("--invalid", choices=INVALID_INDICES)
    options = parser.parse_args()
    if options.case == "all":
        for case in CASES:
            subprocess.run(command(case, options.device, options.mode), check=True, timeout=1200)
    else:
        run_case(options.case, device_id=options.device, mode=options.mode, invalid=options.invalid)


if __name__ == "__main__":
    main()
