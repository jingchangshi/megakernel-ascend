"""Compare Blade reference and TD EP outputs produced by the two EP runners.

Example::

    python .../compare_glm52.py \
        --blade runs/blade_ep2 --td runs/td_ep2

The script only compares ``final_hidden.pt`` and ``logits.pt`` per rank,
checks that all ranks agree, prints the first failure, and writes
``comparison.json``.  It does not import the old golden pipeline.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import unicodedata

import torch

_DECODE_NAME_RE = re.compile(r"^decode_(\d+)_(?:final_hidden|logits)$")


def _rank_dirs(root: Path):
    dirs = []
    for path in root.iterdir():
        if path.is_dir() and path.name.startswith("rank_"):
            suffix = path.name[len("rank_"):]
            if suffix.isdigit():
                dirs.append((int(suffix), path))
    return [path for _, path in sorted(dirs)]


def _discover_decode_names(*roots):
    names = set()
    for root in roots:
        for rank_dir in _rank_dirs(root):
            for path in rank_dir.glob("decode_*.pt"):
                if _DECODE_NAME_RE.match(path.stem):
                    names.add(path.stem)
    return sorted(
        names,
        key=lambda name: (
            int(_DECODE_NAME_RE.match(name).group(1)),
            name.endswith("_final_hidden"),
            name,
        ),
    )


def _load_outputs(rank_dir: Path, names) -> dict:
    values = {}
    for name in names:
        path = rank_dir / f"{name}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"missing output tensor: {path}")
        values[name] = torch.load(path, map_location="cpu", weights_only=True)
    return values


def _compare_tensors(name: str, actual: torch.Tensor, expected: torch.Tensor,
                     atol: float, rtol: float) -> dict:
    row = {
        "name": name,
        "actual_shape": list(actual.shape),
        "expected_shape": list(expected.shape),
        "actual_dtype": str(actual.dtype),
        "expected_dtype": str(expected.dtype),
        "actual_numel": int(actual.numel()),
    }
    if tuple(actual.shape) != tuple(expected.shape):
        row.update(passed=False, error=f"shape {tuple(actual.shape)} != {tuple(expected.shape)}")
        return row
    if actual.numel() == 0:
        row.update(passed=True, max_abs_error=0.0, mismatched_elements=0,
                   total_elements=0, nonfinite_elements=0)
        return row
    a = actual.detach().float()
    b = expected.detach().float()
    finite = torch.isfinite(a) & torch.isfinite(b)
    close = torch.isclose(a, b, atol=atol, rtol=rtol) & finite
    diff = (a - b).abs()
    mismatch = ~close
    row.update(
        max_abs_error=float(diff[finite].max()) if bool(finite.any()) else None,
        mismatched_elements=int(mismatch.sum()),
        total_elements=int(a.numel()),
        nonfinite_elements=int((~finite).sum()),
        passed=bool(close.all()),
    )
    if row["mismatched_elements"]:
        index = tuple(int(v) for v in mismatch.nonzero()[0].tolist())
        row["first_bad_index"] = list(index)
        row["actual_at_first_bad"] = float(a[index])
        row["expected_at_first_bad"] = float(b[index])
    if not row["passed"]:
        if row["nonfinite_elements"]:
            row["error"] = "nonfinite values"
        elif row["mismatched_elements"]:
            row["error"] = (
                f"{row['mismatched_elements']}/{row['total_elements']} "
                f"elements differ (max_abs_error={row['max_abs_error']})"
            )
        else:
            row["error"] = "tensor comparison failed"
    return row


def _compare_rank(actual_dir: Path, expected_dir: Path, rank: int,
                  names, atol: float, rtol: float) -> dict:
    result = {"rank": rank, "passed": True, "checks": []}
    try:
        actual = _load_outputs(actual_dir, names)
        expected = _load_outputs(expected_dir, names)
    except Exception as exc:
        result.update(passed=False, error=str(exc))
        return result
    for name in names:
        row = _compare_tensors(name, actual[name], expected[name], atol, rtol)
        result["checks"].append(row)
        if not row["passed"]:
            result["passed"] = False
    return result


def _latency_stats(values_ms):
    values = sorted(float(value) for value in values_ms)
    if not values:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    return {
        "count": len(values),
        "mean_ms": sum(values) / len(values),
        "p50_ms": values[math.ceil(len(values) * 0.50) - 1],
        "p95_ms": values[math.ceil(len(values) * 0.95) - 1],
    }


def _call_order(call):
    phase = call["phase"]
    return (0 if phase == "prefill" else 1, int(call["step"]))


def _aggregate_performance(root: Path) -> dict:
    rank_dirs = _rank_dirs(root)
    ranks, missing = [], []
    for path in rank_dirs:
        rank = int(path.name.split("_", 1)[1])
        performance_path = path / "performance.json"
        if not performance_path.is_file():
            missing.append(rank)
            continue
        try:
            ranks.append(json.loads(performance_path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            missing.append(rank)
    if missing or not ranks:
        return {"available": False, "missing_ranks": missing, "ranks": ranks}
    by_rank = [{(call["phase"], int(call["step"])): call
                for call in row.get("calls", [])} for row in ranks]
    common = set.intersection(*(set(entries) for entries in by_rank))
    calls = []
    for key in sorted(common, key=lambda item: (0 if item[0] == "prefill" else 1, item[1])):
        peers = [entries[key] for entries in by_rank]
        elapsed_s = max(float(call["elapsed_s"]) for call in peers)
        calls.append({
            "phase": key[0],
            "step": key[1],
            "elapsed_s": elapsed_s,
            "elapsed_ms": elapsed_s * 1000.0,
            "cache_reused": all(bool(call.get("cache_reused")) for call in peers),
            "rows": peers[0].get("rows"),
            "timing_source": peers[0].get("timing_source"),
        })
    calls.sort(key=_call_order)
    prefill = [call for call in calls if call["phase"] == "prefill"]
    decode = [call for call in calls if call["phase"] == "decode"]

    def maximum(field):
        values = [row.get(field) for row in ranks if row.get(field) is not None]
        return max(values) if values else None

    return {
        "available": True,
        "ranks": ranks,
        "calls": calls,
        "prefill_ms": prefill[0]["elapsed_ms"] if prefill else None,
        "decode_first_ms": decode[0]["elapsed_ms"] if decode else None,
        "decode_all": _latency_stats(call["elapsed_ms"] for call in decode),
        "decode_cached": _latency_stats(
            call["elapsed_ms"] for call in decode if call["cache_reused"]),
        "decode_cache_misses": sum(not call["cache_reused"] for call in decode),
        "setup_s": maximum("setup_s"),
        "inference_loop_s": maximum("inference_loop_s"),
        "worker_before_cleanup_s": maximum("worker_before_cleanup_s"),
        "npu_peak_allocated_bytes_per_rank": maximum("npu_peak_allocated_bytes"),
        "npu_peak_reserved_bytes_per_rank": maximum("npu_peak_reserved_bytes"),
        "host_peak_rss_bytes_per_rank": maximum("host_peak_rss_bytes"),
    }


def _matched_decode_cached_mean(blade: dict, td: dict):
    if not blade.get("available") or not td.get("available"):
        return None, None
    blade_calls = {(call["phase"], call["step"]): call
                   for call in blade.get("calls", [])}
    td_calls = {(call["phase"], call["step"]): call
                for call in td.get("calls", [])}
    keys = sorted(
        key for key in set(blade_calls) & set(td_calls)
        if key[0] == "decode"
        and blade_calls[key].get("cache_reused")
        and td_calls[key].get("cache_reused"))
    if not keys:
        return None, None
    left = _latency_stats(blade_calls[key]["elapsed_ms"] for key in keys)
    right = _latency_stats(td_calls[key]["elapsed_ms"] for key in keys)
    return left["mean_ms"], right["mean_ms"]


def _print_performance_table(blade: dict, td: dict):
    print("", flush=True)
    for name, report in (("golden", blade), ("td", td)):
        if not report.get("available"):
            missing = report.get("missing_ranks") or []
            print(f"[PERF] {name}: unavailable; missing ranks={missing}", flush=True)
    if not blade.get("available") or not td.get("available"):
        return

    def duration(value):
        if value is None:
            return "n/a"
        return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.2f} ms"

    def memory(value):
        return "n/a" if value is None else f"{value / 2**30:.3f}GiB"

    def ratio(td_value, golden_value, percent=False):
        if td_value is None or golden_value in (None, 0):
            return "n/a"
        if percent:
            return f"{(td_value / golden_value - 1) * 100:+.1f}%"
        return f"{td_value / golden_value:.2f}×"

    tpot_blade, tpot_td = _matched_decode_cached_mean(blade, td)
    metrics = (
        ("Prefill", blade.get("prefill_ms"), td.get("prefill_ms"), False),
        ("缓存命中 TPOT", tpot_blade, tpot_td, False),
        ("NPU 进程显存观测峰值（下界）", None, None, True),
        ("PyTorch allocated 峰值",
         blade.get("npu_peak_allocated_bytes_per_rank"),
         td.get("npu_peak_allocated_bytes_per_rank"), True),
        ("CPU RSS 峰值",
         blade.get("host_peak_rss_bytes_per_rank"),
         td.get("host_peak_rss_bytes_per_rank"), True),
    )
    table_rows = [("指标", "Blade", "TD", "TD/Blade")]
    for label, blade_value, td_value, is_memory in metrics:
        left = memory(blade_value) if is_memory else duration(blade_value)
        right = memory(td_value) if is_memory else duration(td_value)
        delta = ratio(td_value, blade_value, percent=is_memory)
        table_rows.append((label, left, right, delta))

    def display_width(value):
        return sum(2 if unicodedata.east_asian_width(char) in "WFA" else 1
                   for char in str(value))

    widths = [max(display_width(row[index]) for row in table_rows)
              for index in range(4)]
    aligns = ("left", "right", "right", "right")

    def pad(value, width, align):
        value = str(value)
        spaces = " " * max(0, width - display_width(value))
        return value + spaces if align == "left" else spaces + value

    def render(row):
        cells = [pad(value, widths[index], aligns[index])
                 for index, value in enumerate(row)]
        return "[PERF] | " + " | ".join(cells) + " |"

    print(render(table_rows[0]), flush=True)
    separators = []
    for width, align in zip(widths, aligns):
        if align == "right":
            separators.append("-" * max(2, width - 1) + ":")
        else:
            separators.append(":" + "-" * max(2, width - 1))
    print("[PERF] | " + " | ".join(separators) + " |", flush=True)
    for row in table_rows[1:]:
        print(render(row), flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blade", "--reference", dest="blade", type=Path, required=True,
                        help="reference output directory from test_glm52_ep_blade.py")
    parser.add_argument("--td", "--actual", dest="td", type=Path, required=True,
                        help="TD output directory from test_glm52_ep.py")
    parser.add_argument("--atol", type=float, default=0.05)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--names", default="final_hidden,logits",
                        help="comma-separated prefill tensor names to compare; "
                             "decode_*_final_hidden/logits outputs are discovered automatically")
    parser.add_argument("--report", type=Path, default=None,
                        help="comparison JSON path (default: <td>/comparison.json)")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.atol < 0 or args.rtol < 0:
        raise SystemExit("tolerances must be nonnegative")
    names = [name.strip() for name in args.names.split(",") if name.strip()]
    if not names:
        raise SystemExit("--names must not be empty")
    blade = args.blade.expanduser().resolve()
    td = args.td.expanduser().resolve()
    blade_ranks = _rank_dirs(blade)
    td_ranks = _rank_dirs(td)
    if not blade_ranks:
        raise SystemExit(f"no rank_* directories found under {blade}")
    if not td_ranks:
        raise SystemExit(f"no rank_* directories found under {td}")
    for name in _discover_decode_names(blade, td):
        if name not in names:
            names.append(name)
    blade_ranks_by_id = {int(path.name.split("_", 1)[1]): path for path in blade_ranks}
    reference_rank = blade_ranks[0]

    report = {
        "blade": str(blade),
        "td": str(td),
        "names": names,
        "atol": float(args.atol),
        "rtol": float(args.rtol),
        "reference_rank": int(reference_rank.name.split("_", 1)[1]),
        "ranks": [],
        "passed": True,
    }

    # Reference ranks are expected to contain the same replicated result.
    for path in blade_ranks[1:]:
        rank = int(path.name.split("_", 1)[1])
        row = _compare_rank(path, reference_rank, rank, names, args.atol, args.rtol)
        row["kind"] = "blade_rank_consistency"
        report["ranks"].append(row)
        if not row["passed"]:
            report["passed"] = False

    for path in td_ranks:
        rank = int(path.name.split("_", 1)[1])
        expected = blade_ranks_by_id.get(rank, reference_rank)
        row = _compare_rank(path, expected, rank, names, args.atol, args.rtol)
        row["kind"] = "td_vs_blade"
        row["expected_rank"] = int(expected.name.split("_", 1)[1])
        report["ranks"].append(row)
        if not row["passed"]:
            report["passed"] = False
        for check in row.get("checks", []):
            status = "PASS" if check["passed"] else "FAIL"
            print(
                f"[{status}] rank={rank} {check['name']}: "
                f"bad={check.get('mismatched_elements')}/{check.get('total_elements')} "
                f"max_abs={check.get('max_abs_error')} "
                f"first_bad={check.get('first_bad_index')}",
                flush=True,
            )
            if not check["passed"]:
                print(f"        {check.get('error')}", flush=True)
        if row.get("error"):
            print(f"[FAIL] rank={rank}: {row['error']}", flush=True)

    blade_performance = _aggregate_performance(blade)
    td_performance = _aggregate_performance(td)
    report["performance"] = {
        "blade": blade_performance,
        "td": td_performance,
    }
    _print_performance_table(blade_performance, td_performance)
    output = args.report.expanduser().resolve() if args.report else td / "comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    performance_output = output.with_name("performance_summary.json")
    performance_output.write_text(
        json.dumps(report["performance"], indent=2), encoding="utf-8")
    print(f"[{'PASS' if report['passed'] else 'FAIL'}] report={output}", flush=True)
    print(f"[PERF] report={performance_output}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
