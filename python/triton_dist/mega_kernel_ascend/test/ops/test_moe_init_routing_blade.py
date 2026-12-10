# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Representative moe_init_routing NPU cases with replay and output guards.

The default script includes v3 AscendC/TD comparisons in both tiling modes.
Use --case quantized to run only those comparisons; pytest shares their runner.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_init_routing_blade
"""

import argparse
import importlib.util
import json
import math
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import pytest
import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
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
        source, _ = compile_exported(builder)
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
    parser.add_argument("--case", choices=("all", "quantized", *CASES), default="all")
    parser.add_argument("--device", type=int, default=int(os.getenv("DEVICE_ID", "0")))
    parser.add_argument("--mode", choices=("baseline", "prune"))
    parser.add_argument("--invalid", choices=INVALID_INDICES)
    options = parser.parse_args()
    if options.case == "all":
        for case in CASES:
            subprocess.run(command(case, options.device, options.mode), check=True, timeout=1200)
    elif options.case != "quantized":
        run_case(options.case, device_id=options.device, mode=options.mode, invalid=options.invalid)
    if options.case in ("all", "quantized"):
        os.environ["DEVICE_ID"] = str(options.device)
        root = Path(tempfile.mkdtemp(prefix="routing-v3-"))
        for mode in ((options.mode,) if options.mode else ("baseline", "prune")):
            for case in QUANTIZED_CASES:
                directory = root / f"{mode}-{case}"
                directory.mkdir()
                run_quantized_routing(case, mode, directory)


def _compare_capture_child_error(target, args, error_path):
    try:
        target(*args)
    except BaseException as error:
        record = {"exception_type": type(error).__name__, "message": str(error),
                  "traceback": traceback.format_exc()}
        try:
            Path(error_path).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass  # retain the original exception and stderr if artifact IO fails
        raise


def _compare_child_failure_message(case, mode, status, error_path):
    prefix = f"{case}/{mode} worker failed: {status}"
    try:
        record = json.loads(Path(error_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return prefix + "; no Python exception artifact (see child stderr)"
    message = record["message"]
    summary = message.splitlines()[0] if message else ""
    return (f"{prefix}: {record['exception_type']}: {summary[:1000]}\n"
            f"Full child traceback: {error_path}\n{record['traceback'][-16000:]}")


def _compare_allocate(source, device):
    """Keep physical strides and guard every hole as well as the storage tail."""
    span = 1 + sum((n - 1) * stride for n, stride in zip(source.shape, source.stride()))
    storage = torch.full((span + 64,), 17, dtype=source.dtype, device=device)
    view = storage.as_strided(source.shape, source.stride())
    mask = torch.ones(span + 64, dtype=torch.bool)
    mask.as_strided(source.shape, source.stride()).fill_(False)
    return view, (storage, mask)


def _compare_bind(cpu, device, guards):
    result = {}
    for key, source in cpu.items():
        if source is None:
            result[key] = None
        else:
            result[key], guard = _compare_allocate(source, device)
            guards.append(guard)
    return result


def _compare_check_guards(guards):
    for storage, mask in guards:
        actual = storage.cpu()[mask]
        torch.testing.assert_close(actual, torch.full_like(actual, 17), atol=0, rtol=0)


def _compare_poison(tensor):
    tensor.fill_(float("nan") if tensor.is_floating_point() else -313)


def _compare_check_readonly(actual, expected):
    dtype = torch.int16 if expected.element_size() == 2 else torch.int32
    torch.testing.assert_close(actual.cpu().contiguous().view(dtype), expected.contiguous().view(dtype), atol=0, rtol=0)


def _compare_stop_owned_process(process):
    if not process.is_alive():
        return
    group = None
    try:
        if os.getpgid(process.pid) == process.pid:
            group = process.pid
            os.killpg(group, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        pass
    process.join(5)
    if group is not None:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.is_alive():
        process.kill()
    process.join(5)



def _compare_run_npu_case(target, args, *, case, mode="", error_path=None, timeout_env="BLADE_RUNTIME_CASE_TIMEOUT"):
    """One bounded spawn, preserved traceback, and cleanup of owned compiler children."""
    missing = [name for name in ("torch_npu", "triton") if importlib.util.find_spec(name) is None]
    if missing or not hasattr(os, "setsid"):
        reason = f"Ascend/POSIX required; missing={missing}"
        if os.getenv("BLADE_REQUIRE_NPU") == "1" or os.getenv("MOE_PRIMITIVES_REQUIRE_NPU") == "1": pytest.fail(reason)
        pytest.skip(reason)
    timeout = float(os.getenv(timeout_env, "600"))
    if not math.isfinite(timeout) or timeout <= 0: raise ValueError("timeout must be finite and positive")
    if error_path is None:
        error_path = Path(tempfile.mkdtemp(prefix="blade-npu-")) / "child-error.json"
    path = str(error_path)
    process = multiprocessing.get_context("spawn").Process(target=_compare_capture_child_error, args=(target, args, path))
    process.start()
    try:
        process.join(timeout)
        timed_out = process.is_alive()
    finally:
        _compare_stop_owned_process(process)
        status = process.exitcode
        process.close()
    assert not timed_out, f"{case}/{mode} exceeded {timeout:g}s setup/compile/run/check budget; artifacts={path}"
    assert status == 0, _compare_child_failure_message(case, mode, status, path)


QUANTIZED_CASES = {"reference": (16, 6144, 8), "prefill8": (8, 6144, 8), "decode": (1, 6144, 8),
                   "subnormal": (2, 6144, 8), "rounding": (2, 6144, 8),
                   "native_nonfinite": (2, 6144, 8), "native_active_prefix": (16, 6144, 8)}


def _quantized_inputs(case):
    t, h, k = QUANTIZED_CASES[case]
    result = []
    for step in range(3):
        rng = torch.Generator().manual_seed(2961 + step)
        x = (torch.randn(t, h, generator=rng) * .25).bfloat16()
        x[:, :8] = torch.tensor([0., -0., 2**-20, -2**-20, 1.0625, -1.0625, 1.1875, -1.1875]).bfloat16()
        if step == 1:
            x[0].zero_()
        if case == "subnormal":
            x[:, :32] = 0
            # Construct BF16 subnormals by bits; no host floating conversion.
            tiny = torch.tensor([1, 127, 0x8001, 0x807F] * 8, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
            x[:, 32:64] = tiny
            x[:, 64:96] = tiny
            x[:, 64] = 1  # Normal and subnormal values in the same block.
        if case == "rounding":
            # Maximum=1 gives inverse=256. Include FP8 underflow midpoints,
            # their neighbors and signed ties; a separate block tests saturation.
            x[:, :32] = 0
            x[:, :9] = torch.tensor([1., 2**-19, 2**-18, 3*2**-19, 3*2**-18,
                                     -2**-19, -2**-18, -3*2**-19, -3*2**-18]).bfloat16()
            x[:, 32:64] = 1.875
            x[:, 32:36] = torch.tensor([1.75, -1.75, 1.875, -1.875]).bfloat16()
        if case in ("nonfinite", "native_nonfinite"):
            row = step % t
            x[row, 0], x[row, 32], x[row, 64] = float("inf"), -float("inf"), float("nan")
        ids = torch.randint(0, 256, (t, k), generator=rng, dtype=torch.int32)
        if step == 2:
            ids.fill_(255)  # Replay must observe a changed active set and permutation.
        result.append(dict(x=x, ids=ids))
    return result


def _quantized_worker(case, mode, backend, directory):
    os.setsid()
    root = Path(directory)
    os.environ.update(TRITON_MEGAKERNEL="1", TRITON_ALL_BLOCKS_PARALLEL="0",
                      TRITON_CACHE_DIR=str(root / "cache"))
    record = dict(pid=os.getpid(), backend=backend, passed=False, stage="setup")
    def save():
        (root / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    try:
        import torch_npu  # noqa: F401

        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
        from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions
        device_id = int(os.getenv("DEVICE_ID", "0"))
        torch.npu.set_device(device_id)
        device = f"npu:{device_id}"
        t, h, k = QUANTIZED_CASES[case]
        n = t * k
        guards = []
        inputs = _compare_bind(_quantized_inputs(case)[0], device, guards)
        outputs = _compare_bind(dict(order=torch.empty(2 * n + 512, dtype=torch.int32),
                            inverse=torch.empty(n, dtype=torch.int32), counts=torch.empty(256, dtype=torch.int64),
                            active=torch.empty(257, dtype=torch.int32),
                            y=torch.empty(n, h, dtype=torch.uint8),
                            scale=torch.empty(n, h // 64, 2, dtype=torch.uint8)), device, guards)
        outputs["y"] = outputs["y"].view(torch.float8_e4m3fn)
        b = ModelBuilder(tiling_options=TilingOptions(prune=mode == "prune", fallback="error"))
        if case not in ("active_prefix", "native_active_prefix"):
            b.make_ascendc_moe_sort_expertidx_and_token_count(
                inputs["ids"], outputs["order"], outputs["inverse"], outputs["counts"], outputs["active"])
        if backend == "ascendc":
            b.make_ascendc_moe_init_routing_v3(inputs["x"], inputs["ids"], outputs["inverse"],
                                            outputs["order"], outputs["y"], outputs["scale"],
                                            num_experts=256)
        else:
            b.make_moe_init_routing_v3(inputs["x"], inputs["ids"], outputs["inverse"], outputs["order"],
                                       outputs["y"], outputs["scale"])
        assert not b.tile_dependency_gap()
        record.update(stage="compile", tiling=str(b.tiling_report()))
        save()
        compile_exported(b)
        record["binary"] = b._megakernel_o_path
        for step, fresh in enumerate(_quantized_inputs(case)):
            for key, value in inputs.items():
                value.copy_(fresh[key])
            for value in outputs.values():
                if value.dtype == torch.float8_e4m3fn:
                    value.view(torch.uint8).fill_(255)
                elif value.dtype == torch.uint8:
                    value.fill_(255)
                else:
                    _compare_poison(value)
            written_rows = (n, n // 2, 1)[step] if case in ("active_prefix", "native_active_prefix") else n
            if case in ("active_prefix", "native_active_prefix"):
                # Consumer-only fixture: no sort kernel is changed or run.
                # Replay updates the count in-place, exercising metadata replay.
                ids = fresh["ids"].flatten().long()
                perm = ids.argsort(stable=True)
                inverse = torch.empty(n, dtype=torch.int32)
                inverse[perm] = torch.arange(n, dtype=torch.int32)
                count = torch.bincount(ids, minlength=256)
                active = count.nonzero().flatten()
                order = torch.zeros_like(outputs["order"], device="cpu")
                aligned_n = (n + 7) // 8 * 8
                order[:n] = ids[perm].int()
                order[aligned_n:aligned_n+n] = perm.int()
                order[2 * aligned_n + 256] = written_rows
                outputs["order"].copy_(order)
                outputs["inverse"].copy_(inverse.reshape(t, k).t().contiguous().flatten())
                outputs["counts"].copy_(count.cumsum(0))
                outputs["active"][0] = active.numel()
                outputs["active"][1:1+active.numel()].copy_(active.int())
            torch.npu.synchronize()
            record.update(stage="run", replay=step, written_rows=written_rows)
            save()
            b.run(device_id=device_id)
            torch.npu.synchronize()
            record["stage"] = "check"
            save()
            cpu = {key: value.cpu() for key, value in outputs.items()}
            if bool(torch.isfinite(fresh["x"].float()).all()):
                assert bool(torch.isfinite(cpu["y"][:written_rows].float()).all()), "nonfinite or unwritten FP8 output"
                assert bool((cpu["scale"][:written_rows] != 255).all()), "invalid or unwritten E8M0 scale"
            if case in ("active_prefix", "native_active_prefix"):
                assert bool((cpu["y"].view(torch.uint8)[written_rows:] == 255).all()), "inactive FP8 rows were overwritten"
                assert bool((cpu["scale"][written_rows:] == 255).all()), "inactive scale rows were overwritten"
                torch.testing.assert_close(cpu["order"], order, atol=0, rtol=0)
            aligned_n = (n + 7) // 8 * 8
            perm = cpu["order"][aligned_n:aligned_n+n].long()
            assert torch.equal(perm.sort().values, torch.arange(n))
            inv = cpu["inverse"].reshape(k, t).t().flatten().long()
            assert torch.equal(inv[perm], torch.arange(n))
            expected_ids = fresh["ids"].flatten().long()[perm]
            assert torch.equal(cpu["order"][:n].long(), expected_ids)
            assert bool((expected_ids[1:] >= expected_ids[:-1]).all())
            counts = torch.bincount(fresh["ids"].flatten().long(), minlength=256)
            torch.testing.assert_close(cpu["counts"], counts.cumsum(0), atol=0, rtol=0)
            active = counts.nonzero().flatten()
            assert int(cpu["active"][0]) == active.numel()
            # AscendC uses tiling.actualExpertNum=256, not active_count.
            total_slot = 2 * aligned_n + 256
            assert int(cpu["order"][total_slot]) == written_rows, (
                f"expertTotalCount at {total_slot}: got {int(cpu['order'][total_slot])}, expected {written_rows}"
            )
            assert torch.equal(cpu["active"][1:1+active.numel()].long(), active)
            torch.save(dict(y=cpu["y"].view(torch.uint8)[inv], scale=cpu["scale"][inv]),
                       root / f"replay_{step}.pt")
            for key, value in inputs.items():
                _compare_check_readonly(value, fresh[key])
            _compare_check_guards(guards)
        b.finalize()
        record.update(passed=True, stage="done")
    finally:
        save()


def run_quantized_routing(case, mode, tmp_path):
    print(f"[ROUTING V3 ARTIFACTS] {case}/{mode}: {tmp_path}", flush=True)
    # Keep the producer native in both arms: this compares init-routing-v3,
    # independently of the separate TD sort/count replay issue.
    backends = ("ascendc", "triton")
    for backend in backends:
        directory = tmp_path / backend
        directory.mkdir()
        _compare_run_npu_case(_quantized_worker, (case, mode, backend, str(directory)), case=case, mode=backend,
                     error_path=directory / "child-error.json", timeout_env="BLADE_RUNTIME_CASE_TIMEOUT")
    results = []
    for step in range(3):
        for candidate in backends[1:]:
            a, b = [torch.load(tmp_path / backend / f"replay_{step}.pt", weights_only=True)
                    for backend in ("ascendc", candidate)]
            for key in ("y", "scale"):
                different = a[key] != b[key]
                raw_bad = int(different.sum())
                bad = different.flatten().nonzero().flatten()
                ix = bad[:8]
                results.append(dict(replay=step, output=candidate + "_" + key, bad=bad.numel(), raw_bad=raw_bad, indices=ix.tolist(),
                                    ascendc=a[key].flatten()[ix].tolist(), triton=b[key].flatten()[ix].tolist()))
            if case in ("nonfinite", "native_nonfinite"):
                x = _quantized_inputs(case)[step]["x"].float()
                invalid_blocks = ~torch.isfinite(x.reshape(x.shape[0], -1, 32)).all(-1)
                invalid_blocks = invalid_blocks.repeat_interleave(QUANTIZED_CASES[case][2], dim=0)
                for name, actual in (("ascendc", a), ("triton", b)):
                    scale_bad = (actual["scale"].reshape_as(invalid_blocks) == 255) != invalid_blocks
                    invalid_elements = invalid_blocks.repeat_interleave(32, dim=1)
                    # Device-observed AscendC OCP contract: invalid scale, +0
                    # payload. Valid blocks must still contain finite data.
                    data_bad = torch.where(invalid_elements, actual["y"] != 0, (actual["y"] & 127) == 127)
                    results.append(dict(replay=step, output=name + "_nonfinite_contract",
                                        bad=int(scale_bad.sum() + data_bad.sum())))
    (tmp_path / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    assert not any(r["bad"] for r in results), f"byte mismatch: {tmp_path / 'comparison.json'}"
    print(f"[ROUTING V3 PASS] {case}/{mode}: FP8/scale bytes match exactly across 3 replays", flush=True)


@pytest.mark.parametrize("case", QUANTIZED_CASES)
@pytest.mark.parametrize("mode", ["baseline", "prune"])
def test_quantized_routing(case, mode, tmp_path):
    run_quantized_routing(case, mode, tmp_path)


if __name__ == "__main__":
    main()
