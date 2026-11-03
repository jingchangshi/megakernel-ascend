"""Compare named TD semantic outputs with explicitly mapped reference tensors."""
import argparse
import json
from pathlib import Path
import re

import torch


def _boundary_order(name):
    """Put layer inputs before downstream boundaries and final outputs for diagnosis."""
    if name == "embedding":
        return (-1, 0, name)
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
    if match:
        stages = (
            "input_norm", "self_attn.q_a", "self_attn.q_a_quantized", "self_attn.q_a_scale",
            "self_attn.q", "self_attn.kv_a", "self_attn.indexer.rope_q", "self_attn.indexer.rope_k",
            "self_attn.topk", "self_attn.latent", "self_attn.value_projection", "attention",
            "residual", "post_attention_norm", "mlp.gate.logits", "mlp.gate.expert_ids",
            "mlp.gate.topk_weights", "mlp.experts.counts", "mlp.experts.row_indices",
            "mlp.gate_up", "mlp.swiglu", "mlp.experts.gate_up", "mlp.experts.swiglu",
            "mlp.experts.down", "mlp.shared_experts.gate_up", "mlp.shared_experts.swiglu",
            "mlp.shared_experts.output", "mlp.experts.output", "mlp.output", "hidden")
        suffix = match[2]
        return (int(match[1]), stages.index(suffix) if suffix in stages else len(stages), name)
    return (2**31, {"final_hidden": 0, "logits": 1}.get(name, 2), name)


def compare_directories(actual_dir, reference_dir, *, atol=0.1, rtol=0.02, name_map=None):
    """Report all boundaries before failing; persist diagnostics even on precision failure."""
    actual, reference = Path(actual_dir), Path(reference_dir)
    mapping = dict(name_map or {})
    files = sorted((*reference.glob("*.pt"), *reference.glob("*.npy")),
                   key=lambda path: _boundary_order(mapping.get(path.stem, path.stem)))
    if not files:
        raise ValueError("reference directory must contain semantic .pt or .npy tensors")
    reports = []
    failures = []
    for path in files:
        name = mapping.get(path.stem, path.stem)
        target = actual / f"{name}.pt"
        if not target.is_file():
            message = f"no matching boundary for reference {path.name}: {target}"
            reports.append({"name": name, "passed": False, "error": message})
            failures.append((name, message))
            print(f"[FAIL] {name}: {message}", flush=True)
            continue
        if path.suffix == ".npy":
            import numpy as np
            expected = torch.from_numpy(np.load(path, allow_pickle=False))
        else:
            expected = torch.load(path, map_location="cpu", weights_only=True)
        observed = torch.load(target, map_location="cpu", weights_only=True)
        row = {"name": name, "actual_shape": list(observed.shape), "reference_shape": list(expected.shape),
               "actual_dtype": str(observed.dtype), "reference_dtype": str(expected.dtype),
               "dtype_match": observed.dtype == expected.dtype}
        if tuple(expected.shape) != tuple(observed.shape):
            message = f"shape {observed.shape} != reference {expected.shape}"
            row.update(passed=False, error=message)
            reports.append(row)
            failures.append((name, message))
            print(f"[FAIL] {name}: {message}", flush=True)
            continue
        floating = expected.is_floating_point()
        a, b = (observed.float(), expected.float()) if floating else (observed.double(), expected.double())
        finite = torch.isfinite(a) & torch.isfinite(b)
        close = torch.isclose(a, b, atol=atol if floating else 0, rtol=rtol if floating else 0) & finite
        difference = (a - b).abs()
        maximum = float(difference.max()) if a.numel() and finite.all() else (None if a.numel() else 0.0)
        row.update(max_abs_error=maximum, mismatched_elements=int((~close).sum()),
                   elements=a.numel(), nonfinite_elements=int((~finite).sum()))
        try:
            if floating:
                if not finite.all():
                    raise AssertionError("nonfinite comparison tensors")
                torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            else:
                torch.testing.assert_close(observed, expected, atol=0, rtol=0, check_dtype=True)
        except AssertionError as error:
            row.update(passed=False, error=str(error))
            failures.append((name, str(error)))
            if (~close).any():
                index = tuple((~close).nonzero()[0].tolist())
                row.update(first_bad_index=list(index), actual_at_first_bad=float(a[index]),
                           reference_at_first_bad=float(b[index]))
        else:
            row["passed"] = True
        reports.append(row)
        print(f"[{'PASS' if row['passed'] else 'FAIL'}] {name}: "
              f"bad={row['mismatched_elements']}/{a.numel()} max_abs_error={maximum} "
              f"dtype_match={row['dtype_match']} first_bad={row.get('first_bad_index')}", flush=True)
    (actual / "comparison.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"[COMPARISON_SUMMARY] checked={len(reports)} failed={len(failures)} "
          f"first_failed_boundary={failures[0][0] if failures else 'none'}", flush=True)
    if failures:
        name, message = failures[0]
        raise AssertionError(f"{len(failures)} boundary comparisons failed; first checked failure: {name}\n"
                             f"{message}\nAll boundary reports: {actual / 'comparison.json'}")
    return reports


def main():
    """Accept a name mapping when blockrt and TD use different diagnostic labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual")
    parser.add_argument("reference")
    parser.add_argument("--name-map", default=None)
    parser.add_argument("--atol", type=float, default=0.1)
    parser.add_argument("--rtol", type=float, default=0.02)
    args = parser.parse_args()
    mapping = json.loads(Path(args.name_map).read_text()) if args.name_map else None
    compare_directories(args.actual, args.reference, atol=args.atol, rtol=args.rtol, name_map=mapping)


if __name__ == "__main__":
    main()
