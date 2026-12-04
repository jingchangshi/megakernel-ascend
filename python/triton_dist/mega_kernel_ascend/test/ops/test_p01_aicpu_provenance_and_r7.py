# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""B1 loaded-library provenance proof via mkQueryBuildInfo HBM probe + R7 hardware stress."""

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


PRIMARY_AICPU_SO = Path(
    "/home/s00653124/workspace/megakernel-npu-work-p01/megakernel-p01/output/libaicpu_manager.so"
)
NOPRE_AICPU_SO = Path(
    "/home/s00653124/workspace/megakernel-npu-work-p01/megakernel-p01-nopre/output/libaicpu_manager.so"
)
ARTIFACTS_DIR = Path("/home/s00653124/workspace/megakernel-npu-work-p01/artifacts")
EXPECTED_MAGIC = 0x4D4B423150303101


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


def run_r7_ring_litmus(device_id: int) -> dict:
    """Empirical R7 hardware litmus: 10,000-tile ring dispatch + 200-replay mutation."""
    os.environ["TRITON_MEGAKERNEL"] = "1"
    # 50 tiles * 200 replays = 10,000 tiles through dc civac + dsb sy + MMIO doorbell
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
            "note": "Empirical AICPU->AICore HBM/MMIO stress; does not replace ARM/Ascend spec proof for activeExperts[0] dynamic coherence",
        }
    finally:
        builder.finalize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    drv = MegaKernelDriver()
    info = drv.utils.module.query_aicpu_build_info(args.device)
    print(f"[AICPU_BUILD_INFO] {json.dumps(info)}", flush=True)

    assert info["magic"] == EXPECTED_MAGIC, f"Bad magic: {info}"
    assert info["version"] == 1, f"Bad version: {info}"
    assert info["build_tag"] == "p01-b1", f"Unexpected build_tag: {info}"

    expected_so = PRIMARY_AICPU_SO if info["pre_dispatch_enabled"] else NOPRE_AICPU_SO
    expected_id = _read_elf_build_id(expected_so)
    assert info["build_id_hex"].lower() == expected_id, (
        f"Loaded libaicpu_manager.so Build ID mismatch! "
        f"device={info['build_id_hex']} expected({expected_so})={expected_id}"
    )

    r7_stats = run_r7_ring_litmus(args.device)
    plog_hits = _collect_plog_evidence()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    variant = "pre_on" if info["pre_dispatch_enabled"] else "pre_off"
    out_file = ARTIFACTS_DIR / f"aicpu_build_info_probe_{variant}.json"
    payload = {
        "probe": info,
        "expected_so": str(expected_so),
        "expected_build_id_hex": expected_id,
        "build_id_match": True,
        "plog_hits": plog_hits,
        "r7_ring_litmus": r7_stats,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PASS] test_p01_aicpu_provenance_and_r7 ({variant}): build_id={expected_id}, total_tiles={r7_stats['total_tiles']}",
          flush=True)


if __name__ == "__main__":
    main()
