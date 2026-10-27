# EXEC: timeout --signal=KILL 3600s %test_cmd
# CONDITION: ASCEND
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A5 direct-kernel correctness and output guard tests against the CPU oracle.

Run from the repository root with the configured CANN/Megakernel environment:
    python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_direct.py

The standalone launch wrapper lives in this test module, not production code.
It is loaded lazily for device execution and offline compilation, so importing
the CPU fixtures does not import Triton or Blade. This correctness runner uses
synchronized CPU-initialized buffers and compares outputs against the CPU
oracle; it does not measure performance or validate asynchronous composition.

Hosted CI uses this one entry script for all direct-kernel coverage. Its default
CI suite runs the same full, focused, and transformed-input configurations that
were previously represented by separate entry scripts. Use ``--suite single``
with the mode, case, block width, and input-variant arguments for a focused run.
"""
import importlib.util
import argparse
import os
from pathlib import Path
import sys
import tempfile

import torch

if __package__:
    from .dynamic_quant_v2_reference import (
        SOURCE_EXAMPLE_SHAPES, SOURCE_PYTHON_TEST_SHAPE,
        dynamic_quant_v2_reference, source_example_input, source_python_test_input,
    )
else:
    from dynamic_quant_v2_reference import (
        SOURCE_EXAMPLE_SHAPES, SOURCE_PYTHON_TEST_SHAPE,
        dynamic_quant_v2_reference, source_example_input, source_python_test_input,
    )


def fixtures():
    # Yield source examples together with small, boundary, and tail shapes.
    for shape in SOURCE_EXAMPLE_SHAPES + ((1, 1), (3, 7), (19, 513), (2, 4097)):
        yield str(shape), source_example_input(shape)
    yield str(SOURCE_PYTHON_TEST_SHAPE), source_python_test_input()
    yield "constants", torch.tensor([0., 7., -7., 2**30], dtype=torch.bfloat16)[:, None].expand(4, 513).contiguous()
    yield "rounding", torch.tensor([[
        -448, 448, 1.0625, 1.1875, -1.0625, -1.1875,
        1.0546875, 1.0703125, 0.5, 2**-10, 3 * 2**-10, -2**-10, 416, 432,
    ],
        # Exact BF16 min/value/max triples from reported source-example
        # mismatches. Keep them as small, deterministic regression rows.
        [-7.40625] * 12 + [4.1875, 4.84375],
        [-3.625] * 12 + [6.0, 7.375],
        [-6.875] * 12 + [5.59375, 7.375],
        [-6.125] * 12 + [1.890625, 7.375],
    ], dtype=torch.bfloat16)
    # Nonzero tails must not reduce against masked zero lanes.
    yield "positive-tail", torch.arange(1, 514).reshape(1, -1).to(torch.bfloat16)
    yield "negative-tail", -torch.arange(1, 514).reshape(1, -1).to(torch.bfloat16)


DIAGNOSTIC_INPUT_ROWS = {
    "first56": (0, 56),
    "last13": (56, 69),
    "duplicate_columns": (0, 69),
    "rows112": (0, 69),
}


CI_CONFIGURATIONS = (
    {
        "name": "symmetric",
        "mode": "symmetric",
        "case": None,
        "block_n": 256,
        "input_variant": None,
        "disable_auto_block_mapping": False,
    },
    {
        "name": "asymmetric-block128",
        "mode": "asymmetric",
        "case": None,
        "block_n": 128,
        "input_variant": None,
        "disable_auto_block_mapping": False,
    },
    {
        "name": "69x128-block64",
        "mode": "asymmetric",
        "case": "69x128",
        "block_n": 64,
        "input_variant": None,
        "disable_auto_block_mapping": False,
    },
    {
        "name": "69x128-block128",
        "mode": "asymmetric",
        "case": "69x128",
        "block_n": 128,
        "input_variant": None,
        "disable_auto_block_mapping": False,
    },
    {
        "name": "69x128-first56-block256",
        "mode": "asymmetric",
        "case": "69x128",
        "block_n": 256,
        "input_variant": "first56",
        "disable_auto_block_mapping": False,
    },
    {
        "name": "69x128-last13-block256",
        "mode": "asymmetric",
        "case": "69x128",
        "block_n": 256,
        "input_variant": "last13",
        "disable_auto_block_mapping": False,
    },
    {
        "name": "69x128-duplicate-columns-block256",
        "mode": "asymmetric",
        "case": "69x128",
        "block_n": 256,
        "input_variant": "duplicate_columns",
        "disable_auto_block_mapping": False,
    },
    {
        "name": "69x128-rows112-block256-no-auto-mapping",
        "mode": "asymmetric",
        "case": "69x128",
        "block_n": 256,
        "input_variant": "rows112",
        "disable_auto_block_mapping": True,
    },
    {
        "name": "asymmetric-block256-no-auto-mapping",
        "mode": "asymmetric",
        "case": None,
        "block_n": 256,
        "input_variant": None,
        "disable_auto_block_mapping": True,
    },
)


def make_diagnostic_input(original, variant):
    """Copy/repeat original 69x128 BF16 values; never regenerate them."""
    if variant not in DIAGNOSTIC_INPUT_ROWS:
        raise ValueError(f"unknown input variant {variant!r}")
    if tuple(original.shape) != (69, 128):
        raise ValueError("diagnostic input variants require the original 69x128 input")
    if variant == "duplicate_columns":
        return torch.cat((original, original), dim=1)
    if variant == "rows112":
        # Keep known failing rows 56:69 at their original positions. Fill the
        # rest of a second 56-row group with copies, not newly generated data.
        return torch.cat((original, original[:43]), dim=0)
    start, stop = DIAGNOSTIC_INPUT_ROWS[variant]
    return original[start:stop].clone()


def check_outputs(actual, expected):
    torch.testing.assert_close(actual[0].view(torch.uint8), expected[0].view(torch.uint8), rtol=0, atol=0)
    # Compare the per-row scale and offset outputs after checking FP8 bytes.
    for got, ref in zip(actual[1:], expected[1:]):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


def report_cpu_mismatches(x_cpu, actual, expected, *, include_matching_rows=False):
    """Report actual/reference row values using tensors already copied to CPU."""
    raw, ref_raw = actual[0].view(torch.uint8), expected[0].view(torch.uint8)
    bad = raw != ref_raw
    scale_bad = actual[1] != expected[1]
    offset_bad = actual[2] != expected[2]
    print(f"[DIAG] mismatches: y={int(bad.sum())} "
          f"scale={int(scale_bad.sum())} offset={int(offset_bad.sum())}", flush=True)
    y_bad_rows = bad.any(dim=1)
    # Report mismatch rows independently for the quantized, scale, and offset outputs.
    for name, mask in (("y", y_bad_rows), ("scale", scale_bad), ("offset", offset_bad)):
        rows = mask.nonzero().flatten().tolist()
        suffix = f" ... ({len(rows)} total)" if len(rows) > 32 else ""
        print(f"[DIAG] {name} mismatch rows: {rows[:32]}{suffix}", flush=True)
    if include_matching_rows:
        rows = list(range(x_cpu.shape[0]))
        print(f"[DIAG] row values (actual/reference): all {len(rows)} rows", flush=True)
    else:
        rows = (y_bad_rows | scale_bad | offset_bad).nonzero().flatten().tolist()
        print(f"[DIAG] row values (actual/reference): first {min(len(rows), 16)} "
              f"of {len(rows)} mismatching rows", flush=True)
        rows = rows[:16]
    # Print details for every selected row, capped to the first 16 mismatches.
    for row in rows:
        values = x_cpu[row].float()
        print(f"[DIAG] row={row} y_mismatches={int(bad[row].sum())} "
              f"input_min={values.amin().item():.9g} input_max={values.amax().item():.9g} "
              f"scale(actual/reference)={actual[1][row].item():.9g}/{expected[1][row].item():.9g} "
              f"offset(actual/reference)={actual[2][row].item():.9g}/{expected[2][row].item():.9g}",
              flush=True)
    # Show a bounded sample of mismatching output elements.
    for row, col in bad.nonzero()[:3].tolist():
        print(f"[DIAG] output({row},{col}) bytes(actual/reference)="
              f"0x{int(raw[row, col]):02x}/0x{int(ref_raw[row, col]):02x}", flush=True)
    return bad


def validate_outputs(x_cpu, actual, expected, *, report_rows=False):
    """Keep exact checks fatal while reporting failures from CPU results."""
    try:
        check_outputs(actual, expected)
    except AssertionError:
        try:
            report_cpu_mismatches(x_cpu, actual, expected, include_matching_rows=report_rows)
        except Exception as error:
            print(f"[DIAG] diagnostics unavailable: {error}", flush=True)
        raise
    if report_rows:
        report_cpu_mismatches(x_cpu, actual, expected, include_matching_rows=True)


def load_direct_kernel():
    """Build the test-only launch wrapper without importing the Blade package."""
    import triton
    import triton.language as tl
    import triton.language.extra.cann.extension as al

    path = Path(__file__).resolve().parents[2] / "kernels" / "dynamic_quant_v2.py"
    spec = importlib.util.spec_from_file_location("dqv2_direct_kernel", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _dynamic_quant_v2_fp8_row = module._dynamic_quant_v2_fp8_row

    @triton.jit
    def dynamic_quant_v2_direct(
        x_ptr, y_ptr, scale_ptr, offset_ptr,
        N: tl.constexpr, BLOCK_N: tl.constexpr = 256,
        IS_SYMMETRICAL: tl.constexpr = False,
    ):
        """Launch one program per BF16 row; outputs are FP8 y and FP32 scale/offset.

        Caller supplies contiguous [M, N], [M, N], [M], [M] tensors and grid (M,).
        Launch with enable_fp_fusion=False to preserve the oracle's FP32 order.
        """
        tl.static_assert(N > 0)
        tl.static_assert(BLOCK_N > 0 and (BLOCK_N & (BLOCK_N - 1)) == 0)
        with al.scope(core_mode="vector"):
            _dynamic_quant_v2_fp8_row(
                x_ptr, y_ptr, scale_ptr, offset_ptr,
                tl.program_id(0), N, BLOCK_N, IS_SYMMETRICAL,
            )

    return dynamic_quant_v2_direct


def _run_cases(cases, modes, *, block_n=256, report_rows=False,
               disable_auto_block_mapping=False):
    # Apply after the shell wrapper's setup, before backend loading/compilation.
    # Leave inherited mapping settings unchanged unless explicitly requested.
    if disable_auto_block_mapping:
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "0"
    mapping = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL", "<unset>")
    source = "test option" if disable_auto_block_mapping else "inherited environment"
    print(f"[CONFIG] TRITON_ALL_BLOCKS_PARALLEL={mapping} source={source}", flush=True)
    # Apply the runtime settings required for synchronized A5 direct execution.
    # Do not inherit compile-only or profiling-only settings.
    for key, value in {
        "TRITON_COMPILE_ONLY": "0",
        "TRITON_REGISTER_TENSOR_MSPROF": "0",
        "TRITON_DISABLE_FFTS": "1",
        "ASCEND_LAUNCH_BLOCKING": "1",
    }.items():
        os.environ[key] = value
    cache = tempfile.mkdtemp(prefix="dqv2-direct-")
    os.environ["TRITON_CACHE_DIR"] = cache
    print(f"CACHE: {cache}", flush=True)
    import torch_npu  # noqa: F401

    dynamic_quant_v2_direct = load_direct_kernel()

    if not torch.npu.is_available():
        raise RuntimeError("A5 NPU required for direct execution; use the offline compile test on CPU hosts")
    torch.npu.set_device(0)
    count = 0
    # Run every input fixture in each requested quantization mode.
    for name, x_cpu in cases:
        # Evaluate the current fixture in each selected symmetric/asymmetric mode.
        for mode in modes:
            x = x_cpu.to("npu")
            # Initialize on CPU, transfer, then finish initialization before
            # launching Triton.
            y_storage = torch.full((x.numel() + 64,), 0x55, dtype=torch.uint8, device="cpu").to(x.device)
            y = y_storage[32:-32].view(torch.float8_e4m3fn).reshape(x.shape)
            scale_storage = torch.full((x.shape[0] + 64,), -12345., dtype=torch.float32, device="cpu").to(x.device)
            offset_storage = torch.full((x.shape[0] + 64,), -12345., dtype=torch.float32, device="cpu").to(x.device)
            scale, offset = scale_storage[32:-32], offset_storage[32:-32]
            torch.npu.synchronize()
            print(f"[RUN] {name} symmetric={mode} BLOCK_N={block_n}", flush=True)
            dynamic_quant_v2_direct[(x.shape[0],)](
                x, y, scale, offset, N=x.shape[1], BLOCK_N=block_n,
                IS_SYMMETRICAL=mode, enable_fp_fusion=False,
            )
            torch.npu.synchronize()
            actual = (y.view(torch.uint8).cpu().view(torch.float8_e4m3fn), scale.cpu(), offset.cpu())
            # Verify the sentinel padding around each output buffer remains untouched.
            for storage, sentinel in ((y_storage, 0x55), (scale_storage, -12345.), (offset_storage, -12345.)):
                guard = storage.cpu()
                assert (guard[:32] == sentinel).all() and (guard[-32:] == sentinel).all(), name
            torch.testing.assert_close(x.cpu(), x_cpu, rtol=0, atol=0)
            expected = dynamic_quant_v2_reference(x_cpu, mode)
            validate_outputs(x_cpu, actual, expected, report_rows=report_rows)
            print(f"[PASS] {name} symmetric={mode}", flush=True)
            count += 1
    return count


def _restore_mapping_setting(value):
    if value is None:
        os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
    else:
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = value


def _select_cases(case=None, input_variant=None):
    cases = [(name, x) for name, x in fixtures()
             if case is None or case in (name, "x".join(map(str, x.shape)))]
    if not cases:
        raise ValueError(f"unknown case {case!r}")
    if input_variant is None:
        return cases

    transformed_cases = []
    for _, original in cases:
        transformed = make_diagnostic_input(original, input_variant)
        start, stop = DIAGNOSTIC_INPUT_ROWS[input_variant]
        appended = " appended_source_rows=0:43" if input_variant == "rows112" else ""
        print(f"[INPUT] variant={input_variant} source_shape={tuple(original.shape)} "
              f"input_shape={tuple(transformed.shape)} source_rows={start}:{stop}{appended}", flush=True)
        source_shape = "x".join(map(str, original.shape))
        transformed_cases.append((f"{source_shape}/{input_variant}", transformed))
    return transformed_cases


def _run_configuration(configuration, *, inherited_mapping, report_rows=False):
    _restore_mapping_setting(inherited_mapping)
    cases = _select_cases(configuration["case"], configuration["input_variant"])
    mode = configuration["mode"]
    modes = (False, True) if mode == "both" else (mode == "symmetric",)
    count = _run_cases(
        cases,
        modes,
        block_n=configuration["block_n"],
        report_rows=report_rows,
        disable_auto_block_mapping=configuration["disable_auto_block_mapping"],
    )
    summary = f"[PASS] {count} direct cases ({mode})"
    if configuration["block_n"] != 256:
        summary += f" BLOCK_N={configuration['block_n']}"
    if configuration["input_variant"] is not None:
        summary += f" input_variant={configuration['input_variant']}"
    if configuration["disable_auto_block_mapping"]:
        summary += " auto_block_mapping=disabled"
    print(f"{summary} configuration={configuration['name']} on {torch.npu.get_device_name(0)}", flush=True)
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("ci", "single"), default="ci",
                        help="Run the complete CI suite (default) or one configured run")
    parser.add_argument("--case", help="Run only a test name or shape, e.g. '69x128'")
    parser.add_argument("--mode", choices=("both", "symmetric", "asymmetric"), default="both")
    parser.add_argument("--block-n", type=int, choices=(64, 128, 256), default=256,
                        help="Test-only column block width (default: 256)")
    parser.add_argument("--input-variant", choices=tuple(DIAGNOSTIC_INPUT_ROWS),
                        help="Transform the selected 69x128 fixture before execution")
    parser.add_argument("--report-rows", action="store_true",
                        help="Print CPU-side actual/reference values for every row, even on a pass")
    parser.add_argument("--disable-auto-block-mapping", action="store_true",
                        help="Test-only: set TRITON_ALL_BLOCKS_PARALLEL=0 before backend loading")
    args = parser.parse_args(argv)
    inherited_mapping = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")

    if args.suite == "ci":
        if any((args.case is not None, args.mode != "both", args.block_n != 256,
                args.input_variant is not None, args.disable_auto_block_mapping)):
            parser.error("configuration arguments require --suite single")
        total = sum(
            _run_configuration(configuration, inherited_mapping=inherited_mapping,
                               report_rows=args.report_rows)
            for configuration in CI_CONFIGURATIONS
        )
        print(f"[PASS] {total} direct cases across {len(CI_CONFIGURATIONS)} configurations "
              f"on {torch.npu.get_device_name(0)}", flush=True)
        return

    configuration = {
        "name": "single",
        "mode": args.mode,
        "case": args.case,
        "block_n": args.block_n,
        "input_variant": args.input_variant,
        "disable_auto_block_mapping": args.disable_auto_block_mapping,
    }
    try:
        _run_configuration(configuration, inherited_mapping=inherited_mapping,
                           report_rows=args.report_rows)
    except (KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
