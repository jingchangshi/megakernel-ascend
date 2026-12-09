# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AICPU loaded-library build-info probe and ring dispatch stress regression."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import torch

from triton_dist.mega_kernel_ascend.models_blade.driver import MegaKernelDriver
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported


EXPECTED_MAGIC = 0x4D4B423150303101


def _resolve_aicpu_so(cli_so: Path | None) -> Path | None:
    if cli_so is not None:
        return cli_so
    val = os.environ.get("MK_AICPU_SO", "").strip()
    if val:
        return Path(val)
    for home_key in ("MEGAKERNEL_NPU_RUNTIME_HOME", "MEGA_KERNEL_HOME"):
        home = os.environ.get(home_key, "").strip()
        if home:
            p = Path(home) / "libaicpu_manager.so"
            if p.exists():
                return p
    return None


def _read_elf_build_id(so_path: Path) -> str:
    res = subprocess.run(
        ["readelf", "-n", str(so_path)], capture_output=True, text=True, check=True
    )
    m = re.search(r"Build ID:\s*([0-9a-fA-F]+)", res.stdout)
    assert m, f"Missing GNU Build ID in {so_path}"
    return m.group(1).lower()


def _collect_plog_evidence() -> list[str]:
    roots = [Path.home() / "ascend" / "log", Path("/var/log/npu/slog")]
    hits: list[str] = []
    candidates: list[Path] = []
    for root in roots:
        if root.exists():
            candidates.extend(root.rglob("*.log"))
    candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    for path in candidates[:12]:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if "libaicpu_manager.so" in line or "cann-overlay" in line or "mkQueryBuildInfo" in line:
                hits.append(f"{path}: {line.strip()[:240]}")
                if len(hits) >= 12:
                    return hits
    return hits


def run_ring_dispatch_stress(device_id: int) -> dict:
    """Empirical ring dispatch stress: 10,000-tile dispatch + 200-replay mutation."""
    os.environ["TRITON_MEGAKERNEL"] = "1"
    # 50 tiles * 200 replays = 10,000 tiles through cache flush + MMIO doorbell
    rows, cols = 50 * 32, 256
    lhs = torch.randn(rows, cols, dtype=torch.bfloat16, device="npu")
    rhs = torch.randn(rows, cols, dtype=torch.bfloat16, device="npu")
    out = torch.empty(rows, cols, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_add(lhs, rhs, out, TILE_ROWS=32)
    compile_exported(builder)
    try:
        replays = 200
        for step in range(replays):
            val_a = float((step % 17) - 8) * 0.25
            val_b = float(((step * 3) % 13) - 6) * 0.5
            lhs.fill_(val_a)
            rhs.fill_(val_b)
            out.zero_()
            torch.npu.synchronize()
            builder.run(device_id=device_id, synchronize=True)
            if step in (0, 1, 99, 100, 199):
                torch.testing.assert_close(out, lhs + rhs, atol=0, rtol=0)
        torch.testing.assert_close(out, lhs + rhs, atol=0, rtol=0)
        return {
            "status": "PASS",
            "tiles_per_replay": 50,
            "replays": replays,
            "total_tiles": 50 * replays,
            "note": "Empirical AICPU->AICore HBM/MMIO stress; does not replace hardware spec proof for activeExperts[0] dynamic coherence",
        }
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID") or os.environ.get("NPU_ID") or "0"))
    parser.add_argument("--aicpu-so", type=Path, default=None)
    parser.add_argument("--artifact-out", type=Path, default=None)
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    drv = MegaKernelDriver()
    info = drv.utils.module.query_aicpu_build_info(args.device)
    print(f"[AICPU_BUILD_INFO] {json.dumps(info)}", flush=True)

    assert info["magic"] == EXPECTED_MAGIC, f"Bad magic: {info}"
    assert info["version"] == 1, f"Bad version: {info}"
    assert isinstance(info.get("build_tag"), str) and info["build_tag"], f"Empty build_tag: {info}"
    expected_tag = os.environ.get("MK_EXPECTED_BUILD_TAG", "").strip()
    if expected_tag:
        assert info["build_tag"] == expected_tag, f"Unexpected build_tag: {info['build_tag']} != {expected_tag}"

    expected_so = _resolve_aicpu_so(args.aicpu_so)
    expected_id = None
    if expected_so is not None:
        assert expected_so.exists(), f"Missing libaicpu_manager.so at {expected_so}"
        expected_id = _read_elf_build_id(expected_so)
        assert info["build_id_hex"].lower() == expected_id, (
            f"Loaded libaicpu_manager.so Build ID mismatch! "
            f"device={info['build_id_hex']} expected({expected_so})={expected_id}"
        )

    ring_stats = run_ring_dispatch_stress(args.device)
    plog_hits = _collect_plog_evidence()

    variant = "pre_on" if info["pre_dispatch_enabled"] else "pre_off"
    out_dir_env = os.environ.get("MK_AUDIT_OUT_DIR", "").strip()
    out_dir = args.artifact_out if args.artifact_out is not None else (Path(out_dir_env) if out_dir_env else None)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"aicpu_build_info_probe_{variant}.json"
        payload = {
            "probe": info,
            "expected_so": str(expected_so) if expected_so else None,
            "expected_build_id_hex": expected_id,
            "build_id_match": expected_id is not None,
            "plog_hits": plog_hits,
            "ring_dispatch_stress": ring_stats,
        }
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[PASS] test_aicpu_build_info_and_ring_stress_blade ({variant}): "
        f"build_id={info['build_id_hex']}, total_tiles={ring_stats['total_tiles']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
