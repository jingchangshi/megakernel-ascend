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
    "gating_single": ("float16", "baseline"),
    "gating_glm_top8": ("float32", "baseline"),
    "gating_missing": ("float32", "baseline"),
    "gating_wide_k": ("float32", "prune"),
    "gating_round_all": ("float32", "baseline"),
    "gating_round_selected": ("float32", "baseline"),
    "gating_groups": ("float32", "baseline"),
    "gating_top2": ("bfloat16", "prune"),
    "gating_tail": ("float32", "prune"),
    "gating_top1": ("float16", "prune"),
    "gating_ties": ("bfloat16", "prune"),
    "gating_softplus2": ("float32", "prune"),
    "gating_out_disabled": ("float16", "prune"),
    "gating_frontier": ("bfloat16", "prune"),
    "gating_range": ("float32", "baseline"),
    "gating_stable_large": ("float32", "baseline"),
    "gating_stable_negative": ("float32", "prune"),
    "gating_stable_norm0": ("float32", "baseline"),
    "gating_stable_boundary": ("float32", "prune"),
    "gating_stable_group_bias": ("float32", "prune"),
    "gating_stable_fp16": ("float16", "baseline"),
    "gating_stable_bf16": ("bfloat16", "prune"),
    "gating_singleton_groups": ("float32", "prune"),
    "gating_all_singleton_groups": ("float16", "baseline"),
    "gating_aligned": ("float32", "baseline"),
    "gating_many_rows": ("bfloat16", "prune"),
    "gating_wide": ("float16", "prune"),
}


def sqrt_softplus_reference(x):
    # Independent high-precision oracle: do not mirror the kernel's
    # exp/log1p formula or its negative-tail approximation.
    values = x.double()
    return torch.logaddexp(values, torch.zeros_like(values)).sqrt()


def make_case(case, dtype, step=0):
    import torch

    g = torch.Generator().manual_seed(30191 + step)
    rand = lambda shape: (torch.randn(shape, generator=g) * 0.25).to(dtype)
    t, e, k, groups, kg, mode, norm, renorm, out_mode = {
        "gating_single": (3, 17, 3, 1, 1, 0, 1, 0, "selected"),
        "gating_glm_top8": (8, 256, 8, 1, 1, 0, 1, 0, "none"),
        "gating_missing": (3, 8, 4, 2, 1, 0, 1, 0, "selected"),
        "gating_wide_k": (3, 384, 33, 3, 2, 1, 1, 0, "selected"),
        "gating_round_all": (2, 6, 3, 1, 1, 0, 1, 0, "all"),
        "gating_round_selected": (2, 6, 3, 1, 1, 0, 1, 0, "selected"),
        "gating_groups": (2, 36, 4, 4, 2, 0, 0, 1, "all"),
        "gating_top2": (3, 40, 3, 5, 2, 1, 1, 0, "all"),
        "gating_tail": (1, 390, 7, 3, 2, 1, 0, 0, "all"),
        "gating_ties": (2, 512, 8, 8, 2, 1, 0, 0, "selected"),
        "gating_top1": (3, 17, 1, 1, 1, 0, 1, 0, "none"),
        "gating_softplus2": (2, 36, 4, 4, 2, 0, 2, 0, "all"),
        "gating_out_disabled": (2, 17, 3, 1, 1, 0, 1, 0, "disabled"),
        "gating_range": (1, 6, 3, 1, 1, 0, 0, 0, "all"),
        "gating_stable_large": (2, 6, 3, 1, 1, 0, 2, 0, "all"),
        "gating_stable_negative": (2, 6, 3, 1, 1, 0, 2, 0, "all"),
        "gating_stable_norm0": (2, 6, 3, 1, 1, 0, 0, 1, "all"),
        "gating_stable_boundary": (2, 10, 10, 1, 1, 0, 2, 0, "all"),
        "gating_stable_group_bias": (2, 12, 3, 3, 2, 1, 2, 0, "selected"),
        "gating_stable_fp16": (2, 6, 3, 1, 1, 0, 2, 0, "all"),
        "gating_stable_bf16": (2, 6, 3, 1, 1, 0, 2, 0, "all"),
        "gating_frontier": (2, 257, 3, 1, 1, 0, 1, 0, "selected"),
        "gating_singleton_groups": (3, 4, 2, 4, 2, 0, 1, 0, "selected"),
        "gating_all_singleton_groups": (2, 4, 2, 4, 4, 0, 1, 0, "all"),
        "gating_aligned": (3, 128, 8, 1, 1, 0, 1, 0, "all"),
        "gating_many_rows": (53, 36, 4, 4, 2, 0, 1, 0, "all"),
        "gating_wide": (2, 2048, 8, 8, 2, 1, 1, 0, "all"),
    }[case]
    x = rand((t, e))
    bias = None if case in ("gating_top1", "gating_range") else rand((e,)).float()
    if case == "gating_top2":
        bias = bias.to(dtype)
    if case == "gating_ties":
        x.zero_()
        bias.zero_()
    if case == "gating_range":
        x.copy_(torch.tensor([[100.0, 80.0, 0.0, -20.0, -100.0, -1.0]], dtype=dtype))
    if case.startswith("gating_stable"):
        bias = None
        if case == "gating_stable_negative":
            values = [[-22, -20, -21, -40, -100, -160], [-100, -120, -140, -160, -130, -110]]
        elif case == "gating_stable_boundary":
            values = [
                [-17, -16.001, -16, -15.999, -15, -1, 0, 1, 80, 100],
                # Both sides of exp(-abs(x)) == 1/8, plus small log1p
                # arguments that previously lost precision on device.
                [-2.080, -2.0794415, -2.079, 2.079, 2.0794415, 2.080, -10, -12, -14, 16],
            ]
        elif case == "gating_stable_group_bias":
            values = [
                [90, 110, 100, 80, 120, 125, 115, 130, -20, -22, -21, -23],
                [-20, -22, -21, -23, 90, 110, 100, 80, 120, 125, 115, 130],
            ]
            bias = torch.zeros(e, dtype=torch.float32)
            bias[0], bias[8] = 40.0, 50.0
        else:
            values = [[90, 110, 100, 80, -20, -100], [10000, 1000, 100, 9, -20, -1]]
        x.copy_(torch.tensor(values, dtype=dtype).roll(step, dims=-1))
    if case == "gating_frontier":
        x[0].zero_()
        bias.zero_()
        winners = ([0, 1, 2], [256], [63, 128, 256])[step % 3]
        bias[winners] = 4.0
    round_bf16_io = case.startswith("gating_round")
    if round_bf16_io:
        bias = None
        x.copy_(torch.tensor([[3.007, -3.007, 1.003, -1.003, 0.501, -0.501],
                              [-3.007, 3.007, -1.003, 1.003, -0.501, 0.501]]).roll(step, dims=-1))
    if case == "gating_glm_top8":
        round_bf16_io = True
        x[0].zero_()
        bias[::16] = 2.0  # Tie across octets at the eighth winner.
    if case == "gating_missing":
        # The selected group has zero, two tied, or four valid experts.
        x.fill_(float("nan"))
        start = (step % 2) * 4
        x[1, start:start + 4:2] = 0
        x[2].zero_()
        bias.zero_()
    activation_input = x.bfloat16().float() if round_bf16_io else x.float()
    # Ranking and normalization use FP32 scores, independently computed from
    # the FP64 oracle for the sqrt-softplus modes.
    scores = activation_input.sigmoid() if norm == 1 else sqrt_softplus_reference(activation_input).float()
    choice = scores if bias is None else scores + bias
    if kg == groups:
        mask = torch.ones_like(choice, dtype=torch.bool)
    else:
        grouped = choice.masked_fill(choice.isnan(), -torch.inf).reshape(t, groups, e // groups)
        ordered = grouped.sort(dim=-1, descending=True, stable=True).values
        group_scores = ordered[..., : mode + 1].sum(-1)
        group_ids = group_scores.argsort(dim=-1, descending=True, stable=True)[:, :kg]
        mask = (
            torch.zeros((t, groups), dtype=torch.bool)
            .scatter_(1, group_ids, True)
            .repeat_interleave(e // groups, dim=1)
        )
    indices = torch.full((t, k), -1, dtype=torch.int64)
    for row in range(t):
        candidates = (mask[row] & ~choice[row].isnan()).nonzero().flatten()
        winners = candidates[choice[row, candidates].argsort(descending=True, stable=True)[:k]]
        indices[row, :winners.numel()] = winners
    selected = torch.where(indices >= 0, scores.gather(-1, indices.clamp_min(0)), 0.0)
    weighted = selected / (selected.sum(-1, keepdim=True) + 1e-20) if norm or renorm else selected
    weights = weighted * 2.5
    if round_bf16_io:
        weights = weights.bfloat16().float()
    outputs = dict(y=weights.to(dtype), expert_idx=indices.int())
    if out_mode != "none":
        outputs["out"] = (selected if out_mode == "selected" else scores).to(dtype).clone()
    if out_mode == "disabled":
        outputs["out"].fill_(-313)
    return (
        "moe_gating_topk",
        dict(input=x, bias=bias),
        outputs,
        dict(
            k=k,
            group_count=groups,
            k_group=kg,
            group_select_mode=mode,
            norm_type=norm,
            renorm=renorm,
            routed_scaling_factor=2.5,
            round_bf16_io=round_bf16_io,
            out_mode="selected" if out_mode == "selected" else "all",
            out_flag=False if out_mode == "disabled" else None,
        ),
    )


def register_case(builder, inputs, outputs, attrs, **options):
    return builder.make_moe_gating_topk(**inputs, **outputs, **attrs, **options)


def assert_gating_value(actual, expected, *, exact=False, strict=False):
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
    # A broad absolute tolerance would accept zero for the nonzero score at
    # -20 (or -100). Boundary cases require relative accuracy even there.
    if strict:
        atol = 0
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
            if attrs.get("out_flag") is False:
                outputs["out"].copy_(references["out"])
            torch.npu.synchronize()
            print(f"[gating single] {case}/{mode or default_mode}: run.start replay={step}", flush=True)
            builder.run(device_id=device_id)
            torch.npu.synchronize()
            check_workspace(task, fresh)
            for name, actual in outputs.items():
                expected = references[name]
                actual = actual.cpu()
                exact = not expected.is_floating_point() or (attrs.get("out_flag") is False and name == "out")
                assert_gating_value(
                    actual,
                    expected,
                    exact=exact,
                    strict=case == "gating_range" or case.startswith("gating_stable"),
                )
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
            b.make_moe_gating_topk(x, weights, ids, k=8, bias=bias, norm_type=1,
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
