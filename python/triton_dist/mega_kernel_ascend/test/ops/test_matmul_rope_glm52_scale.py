# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Expanded GLM 5.2 full-model-scale AscendC vs TLA Triton verification and benchmark."""
from __future__ import annotations

from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
from typing import Any

import torch

from triton_dist.mega_kernel_ascend.test.ops.test_matmul_rope_glm52_suite import (
    Glm52MatmulRopeScenario,
    evaluate_precision,
    run_backend_benchmark,
)


SCALE_CASES: tuple[tuple[str, int, int, int], ...] = (
    ("tp1_L78_M1", 1, 78, 1),
    ("tp1_L78_M8", 1, 78, 8),
    ("tp2_L78_M32", 2, 78, 32),
    ("tp8_L78_M120", 8, 78, 120),
    ("tp4_L78_M120", 4, 78, 120),
    ("tp2_L78_M120", 2, 78, 120),
    ("tp1_L78_M120", 1, 78, 120),
    ("tp2_L1_M512", 2, 1, 512),
    ("tp2_L32_M512", 2, 32, 512),
    ("tp1_L1_M512", 1, 1, 512),
    ("tp1_L16_M512", 1, 16, 512),
    ("tp2_L1_M1024", 2, 1, 1024),
    ("tp2_L16_M1024", 2, 16, 1024),
    ("tp1_L1_M1024", 1, 1, 1024),
    ("tp1_L8_M1024", 1, 8, 1024),
    ("tp2_L1_M2048", 2, 1, 2048),
    ("tp2_L8_M2048", 2, 8, 2048),
    ("tp1_L1_M2048", 1, 1, 2048),
    ("tp1_L4_M2048", 1, 4, 2048),
    ("tp1_L1_M4096", 1, 1, 4096),
)

DEFAULT_SCALE_REPORT_PATH = (
    Path.home() / ".cache" / "megakernel_matmul_rope" / "glm52_scale_report.json"
)


def _compact_backend(res: dict[str, Any]) -> dict[str, Any]:
    out = dict(res)
    out.pop("sample_outputs", None)
    return out


def main() -> int:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device_id)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(2026)

    cases_out: list[dict[str, Any]] = []
    all_passed = True

    for name, tp_size, layers, tokens in SCALE_CASES:
        scenario = Glm52MatmulRopeScenario.from_model_args(
            tp_size=tp_size, layers=layers, tokens=tokens,
        )
        print(
            f"[SCALE] {name}: tp={tp_size}, L={layers}, M={tokens}, H={scenario.num_heads}, "
            f"K={scenario.matmul_k}, N={scenario.matmul_n}, R={scenario.rope_k}",
            flush=True,
        )
        asc = run_backend_benchmark(
            backend="ascendc",
            scenario=scenario,
            num_layers=layers,
            device_id=device_id,
            warmup=3,
            iters=10,
            atol=2e-2,
            rtol=2e-2,
            seed=2026,
            check_boundary=(layers == 1 and tokens == 1),
        )
        trt = run_backend_benchmark(
            backend="triton",
            scenario=scenario,
            num_layers=layers,
            device_id=device_id,
            warmup=3,
            iters=10,
            atol=2e-2,
            rtol=2e-2,
            seed=2026,
            check_boundary=(layers == 1 and tokens == 1),
        )

        a_out0 = asc["sample_outputs"].get(0)
        t_out0 = trt["sample_outputs"].get(0)
        pairwise = None
        if a_out0 is not None and t_out0 is not None:
            pair = evaluate_precision(t_out0, a_out0, matmul_n=scenario.matmul_n)
            pairwise = {
                "full": asdict(pair.full),
                "matmul": asdict(pair.matmul),
                "rope": asdict(pair.rope),
            }

        a_us = asc["performance"]["mean_us"]
        t_us = trt["performance"]["mean_us"]
        ratio = round(t_us / a_us, 4) if a_us > 0 else None
        case_ok = bool(asc["passed"]) and bool(trt["passed"]) and (
            pairwise is None or bool(pairwise["full"]["passed"])
        )
        all_passed = all_passed and case_ok

        print(
            f"  ascendc={a_us:.2f} us ({asc['performance']['per_layer_us']:.2f} us/L, "
            f"tiles={asc['tiling']['tilecnt']}, pass={asc['passed']}) | "
            f"triton={t_us:.2f} us ({trt['performance']['per_layer_us']:.2f} us/L, "
            f"tiles={trt['tiling']['tilecnt']}, geom={trt['tiling']['tile_geometry']}, "
            f"bm={trt['tiling']['inner_block'].get('BLOCK_SIZE_M')}, pass={trt['passed']}) | "
            f"ratio={ratio}",
            flush=True,
        )

        cases_out.append({
            "name": name,
            "scenario": asdict(scenario),
            "passed": case_ok,
            "triton_over_ascendc_ratio": ratio,
            "pairwise_triton_vs_ascendc": pairwise,
            "ascendc": _compact_backend(asc),
            "triton": _compact_backend(trt),
        })

        del asc, trt, a_out0, t_out0
        gc.collect()
        torch.npu.empty_cache()

    report_path = DEFAULT_SCALE_REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "device_id": device_id,
                "all_passed": all_passed,
                "cases": cases_out,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] wrote {report_path} (all_passed={all_passed})", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
