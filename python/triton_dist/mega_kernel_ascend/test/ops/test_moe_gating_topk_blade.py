# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single-compute gating NPU cases with replay, workspace and output checks.

The default script runs the legacy cases and the AscendC/TD comparison.
Use --case ascendc_compare to run only the comparison; pytest shares its runner.

Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_gating_topk_blade
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions
from triton_dist.mega_kernel_ascend.test.ops.test_moe_init_routing_blade import _compare_run_npu_case

MODULE = "triton_dist.mega_kernel_ascend.test.ops.test_moe_gating_topk_blade"
# case: (dtype, tiling mode); avoid a full shape/dtype/mode Cartesian product.
CASES = {
    "gating_glm_top8": ("float32", "baseline"),
    "gating_sigmoid_rounding": ("float32", "baseline"),
    "gating_glm_full_outputs": ("float32", "prune"),
    "gating_prefill": ("float32", "prune"),
}


def make_case(case, dtype, step=0):
    tokens = {"gating_glm_top8": 8, "gating_sigmoid_rounding": 8,
              "gating_glm_full_outputs": 16, "gating_prefill": 120}[case]
    rng = torch.Generator().manual_seed(30191 + step)
    x = torch.randn(tokens, 256, generator=rng, dtype=dtype) * 0.25
    bias = torch.randn(256, generator=rng, dtype=dtype) * 0.25
    x[0].zero_()
    bias[::16] = 2.0  # Tie across SIMD lanes at the eighth winner.
    if case == "gating_sigmoid_rounding":
        # Captured GLM verify logits: ordinary sigmoid division rounds the
        # fourth normalized weight to 0.1259765625 instead of 0.125.
        bias.zero_()
        x[3].zero_()
        x[3, :8] = torch.tensor([
            5.437687397003174, 4.422603607177734, 3.881467580795288, 3.6290700435638428,
            3.509225606918335, 3.106710910797119, 3.0039992332458496, 2.810213088989258,
        ], dtype=dtype)
    scores = x.bfloat16().float().sigmoid()
    ids = torch.argsort(scores + bias, dim=-1, descending=True, stable=True)[:, :8]
    selected = scores.gather(1, ids)
    weights = (selected / (selected.sum(1, keepdim=True) + 1e-20)).bfloat16().float()
    return ("moe_gating_topk", dict(input=x, bias=bias),
            dict(y=weights, expert_idx=ids.int(), out=scores),
            dict(k=8, norm_type=1, routed_scaling_factor=1.0, round_bf16_io=True))


def register_case(builder, inputs, outputs, attrs, **options):
    return builder.make_moe_gating_topk(**inputs, **outputs, **attrs, **options)


def assert_gating_value(actual, expected, *, exact=False):
    if expected.is_floating_point():
        assert torch.isfinite(expected).all(), "gating reference contains NaN/Inf"
        assert torch.isfinite(actual).all(), "gating output contains NaN/Inf"
    atol, rtol = (
        (0, 0)
        if exact
        else (0.002, 0.01)
        if expected.dtype == torch.bfloat16
        else (0.0002, 0.002)
        if expected.dtype == torch.float16
        else (2e-05, 0.0003)
    )
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, equal_nan=False)


def check_workspace(task, cpu):
    params = task.extra_params
    x = cpu["input"]
    if params.get("round_bf16_io", False):
        x = x.bfloat16().float()
    t, e = x.shape
    groups, stride = params["group_count"], params["group_stride"]
    expected_x = torch.zeros((t, groups, stride), dtype=torch.float32)
    expected_x[..., : e // groups] = x.float().reshape(t, groups, e // groups)
    expected = [expected_x]
    if params["has_bias"]:
        expected_bias = torch.zeros_like(expected_x)
        expected_bias[..., : e // groups] = cpu["bias"].float().reshape(1, groups, e // groups)
        expected.append(expected_bias)
    public_count = 2 + (params["out_mode"] != 0)
    workspace = task.io_tensors[1][public_count:]
    assert len(workspace) == len(expected)
    for actual, ref in zip(workspace, expected):
        torch.testing.assert_close(actual.cpu().view(torch.int32), ref.view(torch.int32), atol=0, rtol=0)


def run_case(case, *, device_id=0, mode=None):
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
    try:
        register_case(builder, inputs, outputs, attrs)
        assert len(builder._op_table) == 1
        task = next(iter(builder._op_table.values()))
        assert task.op_type == "moe_gating_topk"
        assert not builder.tile_dependency_gap()
        print(f"[TILING] {case}: {builder.tiling_report()}", flush=True)
        print(f"[gating single] {case}/{mode or default_mode}: compile.start", flush=True)
        compile_exported(builder)
        for step in range(3):
            _, fresh, references, _ = make_case(case, dtype, step)
            for name, value in inputs.items():
                if value is not None:
                    value.copy_(fresh[name])
            for task in builder._op_table.values():
                for value in task.io_tensors[1]:
                    value.fill_(torch.nan if value.is_floating_point() else -313)
            torch.npu.synchronize()
            print(f"[gating single] {case}/{mode or default_mode}: run.start replay={step}", flush=True)
            builder.run(device_id=device_id)
            torch.npu.synchronize()
            check_workspace(task, fresh)
            for name, actual in outputs.items():
                expected = references[name]
                actual = actual.cpu()
                assert_gating_value(actual, expected, exact=name in ("y", "expert_idx"))
                for guard in (storage[name][:32], storage[name][-32:]):
                    assert torch.all(guard.cpu() == 19)
            print(f"[PASS] {case}: replay {step}", flush=True)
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
def test_precision_and_replay(case, mode):
    if importlib.util.find_spec("torch_npu") is None:
        if os.getenv("MOE_PRIMITIVES_REQUIRE_NPU") == "1":
            pytest.fail("torch_npu is unavailable")
        pytest.skip("requires Ascend NPU and torch_npu")
    subprocess.run(command(case, int(os.getenv("DEVICE_ID", "0")), mode), check=True, timeout=1200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", "ascendc_compare", *CASES), default="all")
    parser.add_argument("--device", type=int, default=int(os.getenv("DEVICE_ID", "0")))
    parser.add_argument("--mode", choices=("baseline", "prune"))
    options = parser.parse_args()
    if options.case == "all":
        for case in CASES:
            subprocess.run(command(case, options.device, options.mode), check=True, timeout=1200)
    elif options.case != "ascendc_compare":
        run_case(options.case, device_id=options.device, mode=options.mode)
    if options.case in ("all", "ascendc_compare"):
        os.environ["DEVICE_ID"] = str(options.device)
        run_ascendc_comparison(Path(tempfile.mkdtemp(prefix="gating-ascendc-")))


def _gating_compare_inputs(step):
    rng = torch.Generator().manual_seed(26480 + step)
    x = torch.randn(8, 256, generator=rng)
    bias = torch.zeros(256) if step == 0 else torch.randn(256, generator=rng) * .01
    if step == 2:
        x *= 8
    return x, bias


def _gating_compare_worker(backend, directory):
    os.setsid()
    root = Path(directory)
    os.environ.update(TRITON_MEGAKERNEL="1", TRITON_ALL_BLOCKS_PARALLEL="0",
                      TRITON_CACHE_DIR=str(root / "cache"))
    state = dict(pid=os.getpid(), backend=backend, stage="setup", passed=False)
    def save():
        (root / "result.json").write_text(json.dumps(state, indent=2) + "\n")
    save()
    try:
        import torch_npu  # noqa: F401

        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
        device_id = int(os.getenv("DEVICE_ID", "0"))
        torch.npu.set_device(device_id)
        device = f"npu:{device_id}"
        x = torch.empty(8, 256, dtype=torch.float32, device=device)
        bias = torch.empty(256, dtype=torch.float32, device=device)
        scratch = torch.zeros_like(x)
        b = ModelBuilder()
        weights = torch.empty(8, 8, dtype=torch.float32, device=device)
        ids = torch.empty(8, 8, dtype=torch.int32, device=device)
        if backend == "ascendc":
            scores = torch.empty_like(x)
            b.make_ascendc_moe_gating_topk(x, bias, scratch, weights, ids, scores, k=8)
        else:
            b.make_moe_gating_topk(x, weights, ids, k=8, bias=bias, out=torch.empty_like(x), norm_type=1,
                                  routed_scaling_factor=1.0, round_bf16_io=True)
        state.update(stage="compile", tiling=str(b.tiling_report()))
        save()
        compile_exported(b)
        state["binary"] = b._megakernel_o_path
        for step in range(3):
            a, c = _gating_compare_inputs(step)
            x.copy_(a)
            bias.copy_(c)
            weights.fill_(float("nan"))
            ids.fill_(-1)
            torch.npu.synchronize()
            state.update(stage="run", replay=step)
            save()
            b.run(device_id=device_id)
            torch.npu.synchronize()
            result = dict(weights=weights.cpu(), ids=ids.cpu())
            torch.save(result, root / f"replay_{step}.pt")
            assert bool(torch.isfinite(result["weights"]).all())
            assert bool(((result["ids"] >= 0) & (result["ids"] < 256)).all())
            torch.testing.assert_close(x.cpu(), a, atol=0, rtol=0)
            torch.testing.assert_close(bias.cpu(), c, atol=0, rtol=0)
        b.finalize()
        state.update(passed=True, stage="done")
    finally:
        save()


def run_ascendc_comparison(tmp_path):
    print(f"[GATING ARTIFACTS] {tmp_path}", flush=True)
    for backend in ("ascendc", "td"):
        root = tmp_path / backend
        root.mkdir()
        _compare_run_npu_case(_gating_compare_worker, (backend, str(root)), case="gating_bf16_rounding", mode=backend,
                     error_path=root / "child-error.json")
    reports = []
    for step in range(3):
        a, b = [torch.load(tmp_path / name / f"replay_{step}.pt", weights_only=True)
                for name in ("ascendc", "td")]
        reports.append(dict(replay=step, id_mismatches=int((a["ids"] != b["ids"]).sum()),
                            weight_mismatches=int((a["weights"] != b["weights"]).sum()),
                            max_abs=float((a["weights"] - b["weights"]).abs().max()),
                            ascendc=a["weights"].tolist(), td=b["weights"].tolist(),
                            ascendc_ids=a["ids"].tolist(), td_ids=b["ids"].tolist()))
    (tmp_path / "comparison.json").write_text(json.dumps(reports, indent=2) + "\n")
    assert all(not r["id_mismatches"] and not r["weight_mismatches"] for r in reports), (
        f"BF16-rounded gating differs: {tmp_path / 'comparison.json'}")
    print("[GATING PASS] IDs and BF16-rounded weights match across 3 replays", flush=True)


def test_ascendc_comparison(tmp_path):
    run_ascendc_comparison(tmp_path)


if __name__ == "__main__":
    main()
