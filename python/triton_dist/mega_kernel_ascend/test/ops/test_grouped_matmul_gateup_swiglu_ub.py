# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compare the separate TLA UB gate/up operator with its native AscendC counterpart.

Requires the feature/megakernel native UB op bundle and a TLA-capable compiler.
Event intervals include runtime scheduling and host submission overhead.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
from tempfile import mkdtemp

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_w4a8_blade import make_inputs

CASES = {
    "balanced": ([8, 8, 8, 8], 512, 256),
    "empty-experts": ([0, 1, 0, 17, 3, 0], 128, 320),
    "wide": ([3, 5], 1152, 576),
    "m-tiles": ([0, 1, 15, 16, 17, 31, 32, 33], 640, 320),
    "decode": ([1] * 8, 512, 7168),
    "glm52-prefill": ([120] * 8, 512, 6144),
    "glm52-boundary": ([63, 64, 65, 0, 127, 128, 129], 512, 6144),
    "glm52-skew": ([257, 0, 255], 512, 6144),
    "glm52-decode": ([1] * 8, 512, 6144),
    "glm52-extend": ([9] * 8, 512, 6144),
    "glm52-extend-sparse": ([1] * 72, 512, 6144),
    "glm52-extend-skew": ([1] * 32 + [40], 512, 6144),
    "glm-tp8": ([120] * 8, 512, 7168),
}


def run_backend(backend, cpu, args):
    device = f"npu:{args.device}"
    inputs = [t.to(device) for t in cpu]
    if cpu[6] is cpu[5]:
        inputs[6] = inputs[5]
    m, k = inputs[0].shape
    g, _, nb, _, _ = inputs[1].shape
    n = nb * 16
    # Distinct guarded buffers catch incorrect public-output aliasing/stores.
    shapes = ((m, n), (m, n // 2), (m, n // 128, 2), (m, n // 2), (g,))
    dtypes = (torch.bfloat16, torch.float8_e4m3fn, torch.uint8, torch.bfloat16, torch.int64)
    guards, outputs = [], []
    for shape, dtype in zip(shapes, dtypes):
        count = 1
        for dim in shape:
            count *= dim
        raw = torch.full((count * torch.empty((), dtype=dtype).element_size() + 256,),
                         0x5a, dtype=torch.uint8, device=device)
        outputs.append(raw[128:-128].view(dtype).reshape(shape))
        guards.append(raw)
    builder = ModelBuilder(prune=False, hardware=HardwareProfile.pinned("950"))
    try:
        attrs = dict(dump_intermediates=1, pipeline_depth=args.pipeline_depth,
                     fused_tile_n=args.tile_n)
        if getattr(args, "tile_count", None) is not None:
            attrs["fused_tile_count"] = args.tile_count
        if backend == "tla":
            builder.make_grouped_matmul_gateup_swiglu_ub_w4a8(*inputs, *outputs, **attrs)
        else:
            builder._register_op("ascendc_grouped_matmul_w4a8_swiglu_ub", [inputs, outputs],
                tiling_fields={"TILE_ROWS": m}, extra_params=attrs,
                input_shape_overrides={1: (g, k // 32, n // 16, 16, 32)})
        compile_exported(builder)
        for _ in range(args.warmup + 1):
            builder.run(device_id=args.device)
            torch.npu.synchronize()
        result = [out.cpu().contiguous().view(torch.uint8).clone() for out in outputs[:4]]
        intervals = []
        for _ in range(args.repeat):
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            builder.run(device_id=args.device)
            end.record()
            end.synchronize()
            intervals.append(start.elapsed_time(end) * 1000)
            for actual, saved in zip(outputs[:4], result):
                assert torch.equal(actual.cpu().contiguous().view(torch.uint8), saved), "Repeated launch changed outputs"
        for raw in guards:
            assert (raw[:128].cpu() == 0x5a).all() and (raw[-128:].cpu() == 0x5a).all(), "Guard corrupted"
        for actual, saved in zip(inputs, cpu):
            assert torch.equal(actual.cpu().contiguous().view(torch.uint8), saved.contiguous().view(torch.uint8)), "Input mutated"
        return result, statistics.median(intervals)
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", choices=CASES, default="balanced")
    parser.add_argument("--tile-n", choices=(128, 256), type=int, default=256)
    parser.add_argument("--tile-count", type=int, choices=range(1, 33), help="Use the same worker count for both backends")
    parser.add_argument("--pipeline-depth", choices=(1, 2), type=int, default=2)
    parser.add_argument("--dependency", choices=("active", "ready"), default="active",
                        help="Use GLM's active-list dependency alias (default), or an int64 ready vector")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--backend", choices=("both", "ascendc", "tla"), default="both")
    parser.add_argument("--timeout", type=int, default=240, help="Timeout per backend worker in seconds")
    parser.add_argument("--capture-dir", help="Keep both backend outputs and differences.json here")
    parser.add_argument("--output", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if args.repeat <= 0 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    if args.backend == "both":
        counts, n, k = CASES[args.case]
        lanes = args.tile_count or min(32, sum(counts) * ((n // 2 + 255) // 256))
        print(f"AscendC/TLA: M={sum(counts)}, N={n}, K={k}, workers={lanes}", flush=True)
        results = {}
        if args.capture_dir:
            folder = Path(args.capture_dir).resolve()
            folder.mkdir(parents=True, exist_ok=False)
        else:
            folder = Path(mkdtemp(prefix="gateup-ub-compare-", dir=Path.cwd()))
        print(f"Capture: {folder}", flush=True)
        for backend in ("ascendc", "tla"):
            output = Path(folder) / f"{backend}.pt"
            command = [sys.executable, "-u", "-m",
                "triton_dist.mega_kernel_ascend.test.ops.test_grouped_matmul_gateup_swiglu_ub",
                *sys.argv[1:], "--backend", backend, "--output", str(output)]
            print(f"Running {backend}; timeout={args.timeout}s", flush=True)
            process = subprocess.Popen(command, start_new_session=True)
            try:
                status = process.wait(timeout=args.timeout)
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
            if status:
                raise RuntimeError(f"{backend} worker exited with status {status}")
            results[backend] = torch.load(output, map_location="cpu", weights_only=True)
        reference, actual = (results[b]["outputs"] for b in ("ascendc", "tla"))
        native_us, tla_us = (results[b]["median_us"] for b in ("ascendc", "tla"))
        differences = {}
        for name, expected, result in zip(("gate_up", "quant", "scale", "swiglu"), reference, actual):
            if name in ("gate_up", "swiglu"):
                expected, result = expected.view(torch.bfloat16), result.view(torch.bfloat16)
            if name in ("gate_up", "swiglu"):
                bad = (expected.view(torch.int16) != result.view(torch.int16)).nonzero()
            else:
                bad = (expected != result).nonzero()
            differences[name] = dict(mismatched_elements=len(bad), shape=list(expected.shape),
                examples=[dict(index=index, ascendc=expected[tuple(index)].item(),
                               tla=result[tuple(index)].item()) for index in bad[:8].tolist()])
            print(f"{name}: {len(bad)} mismatched elements; {differences[name]['examples']}", flush=True)
        for example in differences["quant"]["examples"]:
            row, col = example["index"]
            half_n = reference[1].shape[1]
            gu = reference[0].view(torch.bfloat16)
            example.update(gate=gu[row, col].item(), up=gu[row, half_n + col].item(),
                ascendc_swiglu=reference[3].view(torch.bfloat16)[row, col].item(),
                tla_swiglu=actual[3].view(torch.bfloat16)[row, col].item(),
                ascendc_scale=reference[2].reshape(len(gu), -1)[row, col // 32].item(),
                tla_scale=actual[2].reshape(len(gu), -1)[row, col // 32].item())
            print(f"Quant rounding context: {example}", flush=True)
        (folder / "differences.json").write_text(json.dumps(differences, indent=2))
        print(f"AscendC={native_us:.3f} us; TLA={tla_us:.3f} us; TLA/AscendC={tla_us/native_us:.3f}")
        if any(value["mismatched_elements"] for value in differences.values()):
            raise AssertionError(f"Output mismatch; see {folder / 'differences.json'}")
        print("[PASS] All four numerical outputs bitwise exact; guards and inputs intact")
        return
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(args.device)
    torch.manual_seed(2026)
    counts, n, k = CASES[args.case]
    cpu = list(make_inputs(counts, n, k))
    # Native routing lists only non-empty experts, even when the group
    # endpoints have repetitions. Keep the original expert IDs.
    ids = [i for i, count in enumerate(counts) if count]
    cpu[5].zero_()
    cpu[5][:len(ids) + 1] = torch.tensor([len(ids), *ids], dtype=torch.int32)
    # Keep projections finite while retaining genuine packed FP4/MX inputs.
    # Vary both axes to expose pitch errors in blocked MX scale loads.
    cpu[3].random_(120, 125)
    cpu[4].random_(120, 125)
    cpu[6].zero_()
    if args.dependency == "active":
        # Match EP1 MoeInitRouting: preserve the populated active list and
        # alias it into the ordering-only port after clearing separate ready.
        cpu[6] = cpu[5]
    outputs, elapsed_us = run_backend(args.backend, cpu, args)
    if args.output:
        torch.save({"outputs": outputs, "median_us": elapsed_us}, args.output)
    print(f"{args.backend}: guards, inputs and repeated outputs passed; {elapsed_us:.3f} us")



if __name__ == "__main__":
    main()
