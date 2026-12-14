# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Standalone GLM 5.2 (TP=2, 32-layer, 120-token) precision & perf suite for matmul_rope.

Runs the AscendC (`make_ascendc_matmul_rope`) and Blade Triton (`make_matmul_rope`)
implementations independently or side-by-side under exact GLM 5.2 shapes derived
from :class:`ModelArgsGLM5`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
import traceback
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from triton_dist.mega_kernel_ascend.models_blade.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ModelArgsGLM5,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
    TilingRequest,
)


BACKENDS = ("ascendc", "triton")
BF16_DTYPE_BYTES = 2
FP32_DTYPE_BYTES = 4
DEFAULT_REPORT_PATH = Path.home() / ".cache" / "megakernel_matmul_rope" / "latest_suite_report.json"


@dataclass(frozen=True)
class Glm52MatmulRopeScenario:
    """Frozen GLM 5.2 matmul_rope shape and workload contract."""

    tp_size: int = 2
    layers: int = 32
    tokens: int = 120
    num_heads: int = 32
    matmul_k: int = 192
    matmul_n: int = 512
    rope_k: int = 64

    @classmethod
    def from_model_args(
        cls,
        *,
        tp_size: int = 2,
        layers: int = 32,
        tokens: int = 120,
        args: Optional[ModelArgsGLM5] = None,
    ) -> "Glm52MatmulRopeScenario":
        """Derive validated per-rank tensor geometry from ModelArgsGLM5."""
        if tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_size}")
        if layers <= 0:
            raise ValueError(f"layers must be positive, got {layers}")
        if tokens <= 0:
            raise ValueError(f"tokens must be positive, got {tokens}")
        base = args or ModelArgsGLM5(num_hidden_layers=layers, tp_size=tp_size)
        if base.num_attention_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({base.num_attention_heads}) must divide tp_size ({tp_size})"
            )
        if base.qk_rope_head_dim % 2 != 0 or base.qk_rope_head_dim < 2:
            raise ValueError(f"qk_rope_head_dim must be even >= 2, got {base.qk_rope_head_dim}")
        return cls(
            tp_size=tp_size,
            layers=layers,
            tokens=tokens,
            num_heads=base.num_attention_heads // tp_size,
            matmul_k=base.qk_nope_head_dim,
            matmul_n=base.kv_lora_rank,
            rope_k=base.qk_rope_head_dim,
        )

    @property
    def x_shape(self) -> tuple[int, int]:
        return (self.tokens, self.num_heads * (self.matmul_k + self.rope_k))

    @property
    def weight_shape(self) -> tuple[int, int, int]:
        return (self.num_heads, self.matmul_k, self.matmul_n)

    @property
    def rope_coeff_shape(self) -> tuple[int, int]:
        return (self.tokens, self.rope_k)

    @property
    def output_shape(self) -> tuple[int, int, int]:
        return (self.tokens, self.num_heads, self.matmul_n + self.rope_k)

    @property
    def workspace_shape(self) -> tuple[int, int]:
        return (self.tokens, self.num_heads * self.matmul_k)

    @property
    def matmul_flops_per_layer(self) -> int:
        return 2 * self.tokens * self.num_heads * self.matmul_k * self.matmul_n

    @property
    def io_bytes_per_layer(self) -> int:
        x_bytes = math.prod(self.x_shape) * FP32_DTYPE_BYTES
        w_bytes = math.prod(self.weight_shape) * BF16_DTYPE_BYTES
        coeff_bytes = 2 * math.prod(self.rope_coeff_shape) * BF16_DTYPE_BYTES
        y_bytes = math.prod(self.output_shape) * BF16_DTYPE_BYTES
        return x_bytes + w_bytes + coeff_bytes + y_bytes


@dataclass(frozen=True)
class RegionMetrics:
    """Numerical error summary for one output slice."""

    passed: bool
    max_abs: float
    mean_abs: float
    rmse: float
    cosine_sim: float
    mismatch_count: int
    total_elements: int


@dataclass(frozen=True)
class PrecisionReport:
    """Split precision report covering Cube matmul and Vector RoPE regions."""

    full: RegionMetrics
    matmul: RegionMetrics
    rope: RegionMetrics
    inputs_unchanged: bool

    @property
    def passed(self) -> bool:
        return self.full.passed and self.matmul.passed and self.rope.passed and self.inputs_unchanged


def reference_matmul_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    *,
    matmul_k: int,
    rope_k: int,
) -> torch.Tensor:
    """Compute exact-rounding pure-Torch reference for matmul_rope.

    Matches both AscendC and Blade Triton rounding points:
    1. ``q_c`` (FP32) is rounded to BF16 before FP32-accumulated matmul, then cast to BF16.
    2. ``q_r`` (FP32) is rounded FP32 -> BF16 -> FP32, then split into even/odd lanes and
       interleaved back to BF16.
    """
    m = int(x.shape[0])
    heads, weight_k, matmul_n = (int(v) for v in weight.shape)
    if weight_k != matmul_k or int(sin.shape[1]) != rope_k or int(cos.shape[1]) != rope_k:
        raise ValueError("weight/sin/cos shapes do not match matmul_k and rope_k")
    head_stride = matmul_k + rope_k
    if tuple(x.shape) != (m, heads * head_stride):
        raise ValueError(f"expected X shape {(m, heads * head_stride)}, got {tuple(x.shape)}")

    x_heads = x.reshape(m, heads, head_stride)
    q_c = x_heads[..., :matmul_k].to(torch.bfloat16).float()
    # [M, H, K] -> [H, M, K] @ [H, K, N] -> [H, M, N] -> [M, H, N]
    mm_out = torch.matmul(q_c.permute(1, 0, 2), weight.float()).permute(1, 0, 2).to(torch.bfloat16)

    q_r = x_heads[..., matmul_k:].to(torch.bfloat16).float()
    half = rope_k // 2
    even = q_r[..., 0::2]
    odd = q_r[..., 1::2]
    cos_f = cos.float().unsqueeze(1)
    sin_f = sin.float().unsqueeze(1)
    rope_even = (even * cos_f[..., :half] - odd * sin_f[..., :half]).to(torch.bfloat16)
    rope_odd = (odd * cos_f[..., half:] + even * sin_f[..., half:]).to(torch.bfloat16)

    result = torch.empty((m, heads, matmul_n + rope_k), dtype=torch.bfloat16, device=x.device)
    result[..., :matmul_n] = mm_out
    result[..., matmul_n::2] = rope_even
    result[..., matmul_n + 1::2] = rope_odd
    return result


def _region_metrics(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> RegionMetrics:
    actual_f = actual.detach().float()
    expected_f = expected.detach().float()
    diff = (actual_f - expected_f).abs()
    tol = atol + rtol * expected_f.abs()
    mismatch = int((diff > tol).sum().item())
    total = int(actual_f.numel())
    max_abs = float(diff.max().item()) if total > 0 else 0.0
    mean_abs = float(diff.mean().item()) if total > 0 else 0.0
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item()) if total > 0 else 0.0
    a_flat = actual_f.reshape(-1)
    e_flat = expected_f.reshape(-1)
    if a_flat.norm().item() == 0.0 and e_flat.norm().item() == 0.0:
        cosine = 1.0
    elif a_flat.norm().item() == 0.0 or e_flat.norm().item() == 0.0:
        cosine = 0.0
    else:
        cosine = float(F.cosine_similarity(a_flat.unsqueeze(0), e_flat.unsqueeze(0)).item())
    return RegionMetrics(
        passed=(mismatch == 0),
        max_abs=max_abs,
        mean_abs=mean_abs,
        rmse=rmse,
        cosine_sim=cosine,
        mismatch_count=mismatch,
        total_elements=total,
    )


def evaluate_precision(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    matmul_n: int,
    atol: float = 2e-2,
    rtol: float = 2e-2,
    inputs_unchanged: bool = True,
) -> PrecisionReport:
    """Evaluate full, matmul-only, and RoPE-only accuracy against expected."""
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch: actual={tuple(actual.shape)}, expected={tuple(expected.shape)}")
    return PrecisionReport(
        full=_region_metrics(actual, expected, atol=atol, rtol=rtol),
        matmul=_region_metrics(actual[..., :matmul_n], expected[..., :matmul_n], atol=atol, rtol=rtol),
        rope=_region_metrics(actual[..., matmul_n:], expected[..., matmul_n:], atol=atol, rtol=rtol),
        inputs_unchanged=inputs_unchanged,
    )


def _triton_tiling_request(args: argparse.Namespace) -> Optional[TilingRequest]:
    inner_block: dict[str, int] = {}
    tile_geometry: dict[str, int] = {}
    if args.block_m is not None:
        inner_block["BLOCK_SIZE_M"] = int(args.block_m)
    if args.block_n is not None:
        inner_block["BLOCK_SIZE_N"] = int(args.block_n)
    if args.block_k is not None:
        inner_block["BLOCK_SIZE_K"] = int(args.block_k)
    if args.block_rope is not None:
        inner_block["BLOCK_ROPE"] = int(args.block_rope)
    if args.tile_m is not None:
        tile_geometry["TILE_M"] = int(args.tile_m)
    if args.tile_heads is not None:
        tile_geometry["TILE_HEADS"] = int(args.tile_heads)
    if not inner_block and not tile_geometry:
        return None
    return TilingRequest(
        inner_block=inner_block or None,
        tile_geometry=tile_geometry or None,
    )


def allocate_layer_tensors(
    scenario: Glm52MatmulRopeScenario,
    *,
    num_layers: int,
    device: str | torch.device,
    seed: int = 2026,
    scale: float = 0.02,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
    """Allocate distinct per-layer (x, weight, output) and shared (sin, cos) tensors."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sin_cpu = torch.randn(scenario.rope_coeff_shape, generator=gen, dtype=torch.bfloat16)
    cos_cpu = torch.randn(scenario.rope_coeff_shape, generator=gen, dtype=torch.bfloat16)
    sin = sin_cpu.to(device=device)
    cos = cos_cpu.to(device=device)

    layers_io: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for _ in range(num_layers):
        x = (torch.randn(scenario.x_shape, generator=gen, dtype=torch.float32) * scale).to(device=device)
        w = (torch.randn(scenario.weight_shape, generator=gen, dtype=torch.bfloat16) * scale).to(device=device)
        y = torch.empty(scenario.output_shape, dtype=torch.bfloat16, device=device)
        layers_io.append((x, w, y))
    return layers_io, sin, cos


def build_backend_graph(
    *,
    backend: str,
    layers_io: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sin: torch.Tensor,
    cos: torch.Tensor,
    tiling_request: Optional[TilingRequest] = None,
    prune_tiling: bool = False,
    hardware: Optional[HardwareProfile] = None,
) -> tuple[ModelBuilder, list[int], list[torch.Tensor]]:
    """Register a 1-layer or N-layer matmul_rope graph for ``ascendc`` or ``triton``."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
    builder = ModelBuilder(
        tiling_options=TilingOptions(prune=prune_tiling),
        hardware=hardware or HardwareProfile.pinned("950"),
    )
    op_ids: list[int] = []
    workspaces: list[torch.Tensor] = []
    try:
        for layer_id, (x, w, y) in enumerate(layers_io):
            if backend == "ascendc":
                ws_shape = (int(x.shape[0]), int(w.shape[0]) * int(w.shape[1]))
                ws = torch.empty(ws_shape, dtype=torch.bfloat16, device=x.device)
                workspaces.append(ws)
                op_id = builder.make_ascendc_matmul_rope(
                    x, w, sin, cos, y, ws, layer_id=layer_id,
                )
            else:
                op_id = builder.make_matmul_rope(
                    x, w, sin, cos, y, tiling=tiling_request,
                )
            op_ids.append(op_id)
    except Exception:
        builder.finalize()
        raise
    return builder, op_ids, workspaces


def _summarize_timings(
    times_ms: Sequence[float],
    *,
    scenario: Glm52MatmulRopeScenario,
    num_layers: int,
) -> dict[str, float]:
    ordered = sorted(float(t) * 1000.0 for t in times_ms)
    n = len(ordered)
    mean_us = sum(ordered) / n
    median_us = ordered[n // 2] if n % 2 == 1 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    p95_us = ordered[p95_idx]
    min_us = ordered[0]
    max_us = ordered[-1]
    per_layer_us = mean_us / num_layers
    total_flops = scenario.matmul_flops_per_layer * num_layers
    total_bytes = scenario.io_bytes_per_layer * num_layers
    mean_s = mean_us * 1e-6
    return {
        "mean_us": round(mean_us, 3),
        "median_us": round(median_us, 3),
        "p95_us": round(p95_us, 3),
        "min_us": round(min_us, 3),
        "max_us": round(max_us, 3),
        "per_layer_us": round(per_layer_us, 3),
        "tflops": round((total_flops / mean_s) / 1e12, 3) if mean_s > 0 else 0.0,
        "gb_s": round((total_bytes / mean_s) / 1e9, 3) if mean_s > 0 else 0.0,
    }


def _check_bf16_rope_boundary(
    *,
    backend: str,
    device: str,
    device_id: int,
    tiling_request: Optional[TilingRequest],
    prune_tiling: bool,
) -> bool:
    """Verify exact BF16 rounding before RoPE on (257.0, 256.0) boundary inputs."""
    m, heads, kc, kn, kr = 1, 2, 192, 512, 64
    x = torch.zeros((m, heads * (kc + kr)), dtype=torch.float32, device=device)
    rotary = x.reshape(m, heads, kc + kr)[..., kc:]
    rotary[..., 0::2] = 257.0
    rotary[..., 1::2] = 256.0
    w = torch.zeros((heads, kc, kn), dtype=torch.bfloat16, device=device)
    sin = torch.ones((m, kr), dtype=torch.bfloat16, device=device)
    cos = torch.ones((m, kr), dtype=torch.bfloat16, device=device)
    y = torch.empty((m, heads, kn + kr), dtype=torch.bfloat16, device=device)
    builder, _, _ = build_backend_graph(
        backend=backend,
        layers_io=((x, w, y),),
        sin=sin,
        cos=cos,
        tiling_request=tiling_request,
        prune_tiling=prune_tiling,
    )
    try:
        compile_exported(builder)
        builder.run(device_id=device_id)
        torch.npu.synchronize()
    finally:
        builder.finalize()
    even_ok = bool((y[..., kn::2] == 0).all().item())
    odd_ok = bool((y[..., kn + 1::2] == 512).all().item())
    return even_ok and odd_ok


def run_backend_benchmark(
    *,
    backend: str,
    scenario: Glm52MatmulRopeScenario,
    num_layers: int,
    device_id: int,
    warmup: int,
    iters: int,
    atol: float,
    rtol: float,
    seed: int,
    tiling_request: Optional[TilingRequest] = None,
    prune_tiling: bool = False,
    check_boundary: bool = False,
) -> dict[str, Any]:
    """Compile, verify accuracy, and benchmark one backend on NPU."""
    device = f"npu:{device_id}"
    layers_io, sin, cos = allocate_layer_tensors(
        scenario, num_layers=num_layers, device=device, seed=seed,
    )
    # Check input immutability on layer 0 and the last layer to keep overhead low.
    watch_indices = sorted({0, num_layers - 1})
    watched_before = {
        idx: (layers_io[idx][0].clone(), layers_io[idx][1].clone())
        for idx in watch_indices
    }
    sin_before = sin.clone()
    cos_before = cos.clone()

    builder, op_ids, _ = build_backend_graph(
        backend=backend,
        layers_io=layers_io,
        sin=sin,
        cos=cos,
        tiling_request=tiling_request,
        prune_tiling=prune_tiling,
    )
    try:
        t_compile_0 = time.monotonic()
        compile_exported(builder)
        compile_s = round(time.monotonic() - t_compile_0, 3)

        resolved0 = builder.tiling_table()[op_ids[0]]
        tiling_info = {
            "tilecnt": int(resolved0.tilecnt),
            "inner_block": dict(resolved0.inner_block),
            "tile_geometry": dict(resolved0.tile_geometry),
            "runtime_args": {k: int(v) for k, v in resolved0.runtime.args.items()},
        }

        # Accuracy verification pass before timing loop.
        builder.run(device_id=device_id)
        torch.npu.synchronize()

        inputs_unchanged = torch.equal(sin, sin_before) and torch.equal(cos, cos_before)
        for idx, (x0, w0) in watched_before.items():
            if not (torch.equal(layers_io[idx][0], x0) and torch.equal(layers_io[idx][1], w0)):
                inputs_unchanged = False

        # Verify numerical accuracy across sampled layers (first, middle, last) or all if <= 4.
        check_indices = (
            list(range(num_layers))
            if num_layers <= 4
            else sorted({0, num_layers // 2, num_layers - 1})
        )
        worst_report: Optional[PrecisionReport] = None
        layer_outputs: dict[int, torch.Tensor] = {}
        for idx in check_indices:
            x_i, w_i, y_i = layers_io[idx]
            expected_i = reference_matmul_rope(
                x_i, w_i, sin, cos,
                matmul_k=scenario.matmul_k, rope_k=scenario.rope_k,
            )
            rep_i = evaluate_precision(
                y_i, expected_i, matmul_n=scenario.matmul_n,
                atol=atol, rtol=rtol, inputs_unchanged=inputs_unchanged,
            )
            layer_outputs[idx] = y_i.detach().cpu()
            if worst_report is None or rep_i.full.max_abs > worst_report.full.max_abs or not rep_i.passed:
                worst_report = rep_i
                if not rep_i.passed:
                    break

        assert worst_report is not None
        boundary_ok = (
            _check_bf16_rope_boundary(
                backend=backend,
                device=device,
                device_id=device_id,
                tiling_request=tiling_request,
                prune_tiling=prune_tiling,
            )
            if check_boundary
            else None
        )

        # Warmup and timed iterations using NPU events.
        for _ in range(warmup):
            builder.run(device_id=device_id)
        torch.npu.synchronize()

        times_ms: list[float] = []
        for _ in range(iters):
            start_ev = torch.npu.Event(enable_timing=True)
            end_ev = torch.npu.Event(enable_timing=True)
            start_ev.record()
            builder.run(device_id=device_id)
            end_ev.record()
            torch.npu.synchronize()
            times_ms.append(float(start_ev.elapsed_time(end_ev)))

        perf = _summarize_timings(times_ms, scenario=scenario, num_layers=num_layers)
    finally:
        builder.finalize()

    passed = worst_report.passed and (boundary_ok is not False)
    return {
        "backend": backend,
        "num_layers": num_layers,
        "compile_seconds": compile_s,
        "tiling": tiling_info,
        "passed": passed,
        "bf16_boundary_ok": boundary_ok,
        "precision": {
            "full": asdict(worst_report.full),
            "matmul": asdict(worst_report.matmul),
            "rope": asdict(worst_report.rope),
            "inputs_unchanged": worst_report.inputs_unchanged,
            "checked_layers": check_indices,
        },
        "performance": perf,
        "sample_outputs": layer_outputs,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GLM 5.2 (TP=2, 32-layer, 120-token) matmul_rope precision & perf suite.",
    )
    parser.add_argument("--backend", choices=("ascendc", "triton", "both"), default="both")
    parser.add_argument("--mode", choices=("single", "layers", "both"), default="both")
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument(
        "--device-id",
        type=int,
        default=int(os.environ.get("DEVICE_ID", "0")),
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tile-m", type=int, default=None)
    parser.add_argument("--tile-heads", type=int, default=None)
    parser.add_argument("--block-m", type=int, default=None)
    parser.add_argument("--block-n", type=int, default=None)
    parser.add_argument("--block-k", type=int, default=None)
    parser.add_argument("--block-rope", type=int, default=None)
    parser.add_argument("--prune-tiling", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args(argv)


def _print_summary(mode_name: str, results: dict[str, dict[str, Any]], matmul_n: int) -> None:
    print(f"\n=== matmul_rope [{mode_name}] ===", flush=True)
    for backend, res in results.items():
        p = res["precision"]
        perf = res["performance"]
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"  [{status}] {backend:7s} | layers={res['num_layers']:2d} "
            f"| tilecnt={res['tiling']['tilecnt']:3d} "
            f"| mean={perf['mean_us']:8.2f} us ({perf['per_layer_us']:6.2f} us/layer) "
            f"| p95={perf['p95_us']:8.2f} us | {perf['tflops']:5.2f} TFLOPS | {perf['gb_s']:6.2f} GB/s",
            flush=True,
        )
        print(
            f"           precision: full_max={p['full']['max_abs']:.4g} "
            f"(matmul_max={p['matmul']['max_abs']:.4g}, rope_max={p['rope']['max_abs']:.4g}, "
            f"cos={p['full']['cosine_sim']:.6f}, boundary={res['bf16_boundary_ok']})",
            flush=True,
        )
    if "ascendc" in results and "triton" in results:
        a_us = results["ascendc"]["performance"]["mean_us"]
        t_us = results["triton"]["performance"]["mean_us"]
        ratio = t_us / a_us if a_us > 0 else float("nan")
        a_out0 = results["ascendc"]["sample_outputs"].get(0)
        t_out0 = results["triton"]["sample_outputs"].get(0)
        pairwise_msg = ""
        if a_out0 is not None and t_out0 is not None:
            pair = evaluate_precision(t_out0, a_out0, matmul_n=matmul_n)
            pairwise_msg = (
                f" | triton_vs_ascendc(max_abs={pair.full.max_abs:.4g}, "
                f"matmul_max={pair.matmul.max_abs:.4g}, rope_max={pair.rope.max_abs:.4g})"
            )
        print(
            f"  [COMPARE] triton/ascendc latency ratio = {ratio:.3f}x "
            f"(ascendc={a_us:.2f} us, triton={t_us:.2f} us){pairwise_msg}",
            flush=True,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    os.environ["TRITON_MEGAKERNEL"] = "1"
    scenario = Glm52MatmulRopeScenario.from_model_args(
        tp_size=args.tp_size,
        layers=args.layers,
        tokens=args.tokens,
    )
    torch.npu.set_device(args.device_id)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(args.seed)

    selected_backends = BACKENDS if args.backend == "both" else (args.backend,)
    modes: list[tuple[str, int, bool]] = []
    if args.mode in ("single", "both"):
        modes.append(("single", 1, True))
    if args.mode in ("layers", "both"):
        modes.append((f"{scenario.layers}layers", scenario.layers, False))

    tiling_request = _triton_tiling_request(args)
    all_passed = True
    payload: dict[str, Any] = {
        "scenario": asdict(scenario),
        "device_id": args.device_id,
        "modes": {},
    }

    print(
        f"GLM 5.2 matmul_rope suite: tp={scenario.tp_size}, layers={scenario.layers}, "
        f"M={scenario.tokens}, H={scenario.num_heads}, K={scenario.matmul_k}, "
        f"N={scenario.matmul_n}, R={scenario.rope_k}, device=npu:{args.device_id}",
        flush=True,
    )

    for mode_name, num_layers, check_boundary in modes:
        mode_results: dict[str, dict[str, Any]] = {}
        mode_errors: dict[str, str] = {}
        for backend in selected_backends:
            print(f"[RUN] mode={mode_name} backend={backend}", flush=True)
            try:
                res = run_backend_benchmark(
                    backend=backend,
                    scenario=scenario,
                    num_layers=num_layers,
                    device_id=args.device_id,
                    warmup=args.warmup,
                    iters=args.iters,
                    atol=args.atol,
                    rtol=args.rtol,
                    seed=args.seed,
                    tiling_request=tiling_request if backend == "triton" else None,
                    prune_tiling=args.prune_tiling if backend == "triton" else False,
                    check_boundary=check_boundary,
                )
                mode_results[backend] = res
                all_passed = all_passed and bool(res["passed"])
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"[ERROR] mode={mode_name} backend={backend} failed:\n{tb}", flush=True)
                mode_errors[backend] = f"{type(exc).__name__}: {exc}\n{tb}"
                all_passed = False
        if mode_results:
            _print_summary(mode_name, mode_results, scenario.matmul_n)
        serializable: dict[str, Any] = {}
        for backend, res in mode_results.items():
            entry = dict(res)
            entry.pop("sample_outputs", None)
            serializable[backend] = entry
        for backend, err_text in mode_errors.items():
            serializable[backend] = {"passed": False, "error": err_text}
        if "ascendc" in mode_results and "triton" in mode_results:
            a_us = mode_results["ascendc"]["performance"]["mean_us"]
            t_us = mode_results["triton"]["performance"]["mean_us"]
            comp: dict[str, Any] = {
                "triton_over_ascendc_ratio": round(t_us / a_us, 4) if a_us > 0 else None,
            }
            a_out0 = mode_results["ascendc"]["sample_outputs"].get(0)
            t_out0 = mode_results["triton"]["sample_outputs"].get(0)
            if a_out0 is not None and t_out0 is not None:
                pair = evaluate_precision(t_out0, a_out0, matmul_n=scenario.matmul_n)
                comp["pairwise_triton_vs_ascendc"] = {
                    "full": asdict(pair.full),
                    "matmul": asdict(pair.matmul),
                    "rope": asdict(pair.rope),
                }
            serializable["comparison"] = comp
        payload["modes"][mode_name] = serializable

    env_report = (os.environ.get("MATMUL_ROPE_SUITE_OUTPUT_JSON") or "").strip()
    output_json = args.output_json or (Path(env_report) if env_report else DEFAULT_REPORT_PATH)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
