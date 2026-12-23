# EXEC: timeout --signal=KILL 7200s %test_cmd
# CONDITION: ASCEND
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Milestone 5 Blade NPU correctness checks for DynamicQuantV2.

The runner compares both symmetric and asymmetric operations against the CPU
oracle, including FP8 bytes, FP32 scale/offset values, input preservation, and
output guards.  Manual and automatic row tiling are exercised separately.

Run from the repository root with this checkout installed in the active Python
environment. Preserve the configured CANN/Megakernel environment and PYTHONPATH:

    python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_blade.py

Blade resets device state after a launch, so the default command runs each
shape/tiling combination in a fresh subprocess.  A single subprocess contains
both quantization modes to avoid compiling the same shape twice.

Hosted CI and the default local command run both tiling strategies through this
single entry point. Use --tiling manual or --tiling automatic to run just one.
"""

import argparse
import os
import subprocess
import sys


if __package__:
    from .test_dynamic_quant_v2_direct import fixtures
else:
    from test_dynamic_quant_v2_direct import fixtures


def _fixture_map():
    cases = {}
    for label, tensor in fixtures():
        name = label if label in {
            "constants", "rounding", "positive-tail", "negative-tail",
        } else "x".join(str(dim) for dim in tensor.shape)
        cases[name] = tensor
    return cases


CASES = _fixture_map()


def _configure_runtime():
    # Match the launch settings from the validated standalone A5 runner.
    for name, value in {
        "TRITON_MEGAKERNEL": "1",
        "TRITON_COMPILE_ONLY": "0",
        "TRITON_REGISTER_TENSOR_MSPROF": "0",
        "TRITON_DISABLE_FFTS": "1",
        "ASCEND_LAUNCH_BLOCKING": "1",
    }.items():
        os.environ[name] = value


def _make_outputs(torch, x_cpu, device):
    x_numel = x_cpu.numel()
    y_storage = torch.full(
        (x_numel + 64,), 0x55, dtype=torch.uint8, device="cpu"
    ).to(device)
    y = y_storage[32:-32].view(torch.float8_e4m3fn).reshape(x_cpu.shape)

    scale_storage = torch.full(
        (x_cpu.shape[0] + 64,), -12345.0, dtype=torch.float32, device="cpu"
    ).to(device)
    offset_storage = torch.full(
        (x_cpu.shape[0] + 64,), -12345.0, dtype=torch.float32, device="cpu"
    ).to(device)
    return (
        y,
        scale_storage[32:-32],
        offset_storage[32:-32],
        y_storage,
        scale_storage,
        offset_storage,
    )


def run_case(name, *, automatic, device_id=0):
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
    _configure_runtime()

    import torch
    import torch_npu  # noqa: F401

    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import (
        HardwareProfile,
        TilingOptions,
    )
    from triton_dist.mega_kernel_ascend.test.ops.dynamic_quant_v2_reference import (
        dynamic_quant_v2_reference,
    )

    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    x_cpu = CASES[name]
    x = x_cpu.to(device)

    outputs = {}
    references = {}
    for mode in (False, True):
        tensors = _make_outputs(torch, x_cpu, device)
        outputs[mode] = tensors
        references[mode] = dynamic_quant_v2_reference(x_cpu, mode)

    if automatic:
        builder = ModelBuilder(
            tiling_options=TilingOptions(prune=True),
            hardware=HardwareProfile.pinned("950"),
        )
    else:
        builder = ModelBuilder(
            prune=False,
            hardware=HardwareProfile.pinned("950"),
        )

    try:
        op_ids = {}
        for mode in (False, True):
            y, scale, offset = outputs[mode][:3]
            fields = {} if automatic else {"TILE_ROWS": 3}
            op_id = builder.make_dynamic_quant_v2(
                x, y, scale, offset, is_symmetrical=mode, **fields
            )
            op_ids[mode] = op_id

        for mode, op_id in op_ids.items():
            resolved = builder.tiling_table()[op_id]
            if automatic:
                decision = builder.tiling_report()[op_id]
                assert decision.origin == "provisional", decision.origin
                if not mode and x.shape[1] == 128:
                    assert resolved.tilecnt == min(x.shape[0], 24)
                    assert decision.candidate_count == 1
                else:
                    assert decision.candidate_count > 1, decision.candidate_count
                assert decision.fallback_reason is None, decision.fallback_reason
                assert decision.hardware_source == "pinned", decision.hardware_source
            else:
                assert resolved.tile_geometry["TILE_ROWS"] == 3
            print(
                f"[TILING] {name} symmetric={mode} "
                f"automatic={automatic} "
                f"TILE_ROWS={resolved.tile_geometry['TILE_ROWS']} "
                f"tasks={resolved.tilecnt}",
                flush=True,
            )

        compile_exported(builder)
        torch.npu.synchronize()
        builder.run(device_id=device_id)
        torch.npu.synchronize()

        for mode in (False, True):
            y, scale, offset, y_storage, scale_storage, offset_storage = outputs[mode]
            y_ref, scale_ref, offset_ref = references[mode]

            assert torch.equal(y.cpu().view(torch.uint8), y_ref.view(torch.uint8)), (
                f"{name}: y mismatch, symmetric={mode}"
            )
            assert torch.equal(scale.cpu(), scale_ref), (
                f"{name}: scale mismatch, symmetric={mode}"
            )
            assert torch.equal(offset.cpu(), offset_ref), (
                f"{name}: offset mismatch, symmetric={mode}"
            )
            assert torch.equal(y_storage.cpu()[:32], torch.full((32,), 0x55, dtype=torch.uint8))
            assert torch.equal(y_storage.cpu()[-32:], torch.full((32,), 0x55, dtype=torch.uint8))
            assert torch.equal(scale_storage.cpu()[:32], torch.full((32,), -12345.0))
            assert torch.equal(scale_storage.cpu()[-32:], torch.full((32,), -12345.0))
            assert torch.equal(offset_storage.cpu()[:32], torch.full((32,), -12345.0))
            assert torch.equal(offset_storage.cpu()[-32:], torch.full((32,), -12345.0))

        assert torch.equal(x.cpu(), x_cpu), f"{name}: input was modified"
        print(
            f"[PASS] {name}: Blade manual/automatic={not automatic}/{automatic}, "
            "both modes bit-exact; guards and input intact",
            flush=True,
        )
    finally:
        builder.finalize()


def _run_subprocess(name, automatic, device_id):
    command = [
        sys.executable,
        "-u",
        "-m",
        "triton_dist.mega_kernel_ascend.test.ops.test_dynamic_quant_v2_blade",
        "--case",
        name,
        "--tiling",
        "automatic" if automatic else "manual",
        "--device",
        str(device_id),
    ]
    return subprocess.run(command, timeout=600).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument(
        "--tiling",
        choices=("both", "manual", "automatic"),
        default="both",
    )
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args(argv)

    if options.case != "all":
        if options.tiling == "both":
            failures = []
            for automatic in (False, True):
                try:
                    returncode = _run_subprocess(
                        options.case, automatic, options.device
                    )
                except subprocess.TimeoutExpired:
                    returncode = 124
                if returncode:
                    failures.append(
                        f"{options.case}/"
                        f"{'automatic' if automatic else 'manual'}"
                    )
            if failures:
                raise SystemExit("Failed cases: " + ", ".join(failures))
        else:
            run_case(
                options.case,
                automatic=options.tiling == "automatic",
                device_id=options.device,
            )
        return

    tilings = {
        "manual": False,
        "automatic": True,
    }
    selected = (
        tilings.items()
        if options.tiling == "both"
        else ((options.tiling, tilings[options.tiling]),)
    )
    failures = []
    for tiling_name, automatic in selected:
        for name in CASES:
            print(f"[RUN] {name} tiling={tiling_name}", flush=True)
            try:
                returncode = _run_subprocess(name, automatic, options.device)
            except subprocess.TimeoutExpired:
                returncode = 124
            if returncode:
                failures.append(f"{name}/{tiling_name}")
    if failures:
        raise SystemExit("Failed cases: " + ", ".join(failures))
    tiling_summary = (
        "manual and automatic tiling"
        if options.tiling == "both"
        else f"{options.tiling} tiling"
    )
    print(
        f"[PASS] {len(CASES)} shapes across {tiling_summary} "
        "(both symmetric and asymmetric modes)",
        flush=True,
    )


if __name__ == "__main__":
    main()
