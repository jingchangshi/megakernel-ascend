"""Compare named TD semantic outputs with explicitly mapped reference tensors."""
import argparse
import json
from pathlib import Path
import re

import torch


def _natural_order(name):
    """Compare numbered operator invocations and IO slots numerically."""
    return tuple((1, int(part)) if part.isdigit() else (0, part)
                 for part in re.split(r"(\d+)", name))


def _operator_io(name):
    """Split the shared <operator>.input_N/output_N diagnostic convention.

    An unqualified semantic boundary denotes an output. This also lets a
    named output and its explicit input_N boundaries share one operator rank.
    """
    match = re.fullmatch(r"(.+)\.(input|output)_(\d+)", name)
    if match:
        return match[1], 0 if match[2] == "input" else 1, int(match[3])
    return name, 1, -1


def _model_boundary_order(name):
    """Order semantic producers before consumers, and each operator's inputs first.

    The layer stages cover the existing semantic dumps. For arbitrary explicit
    IO dumps (including normalization), the same role/slot rule applies without
    requiring an operator-specific exception. Undumped inputs cannot be inferred
    from output filenames.
    """
    operation, role, slot = _operator_io(name)
    if operation == "embedding":
        return (-1, 0, (), role, slot, _natural_order(name))
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", operation)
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
        return (int(match[1]), stages.index(suffix) if suffix in stages else len(stages),
                _natural_order(suffix), role, slot, _natural_order(name))
    # Compare explicit per-operator diagnostics before aggregate model outputs.
    return (2**31, {"final_hidden": 1, "logits": 2}.get(operation, 0),
            _natural_order(operation), role, slot, _natural_order(name))


def _boundary_order(name):
    # Compare execution rounds numerically: decode_10 must follow decode_9.
    match = re.match(r"decode_(\d+)\.(.*)", name)
    step, name = (int(match[1]) + 1, match[2]) if match else (0, name)
    phase, draft_step = 0, -1
    if name.startswith(("mtp_prefill.", "mtp_decode.")):
        phase, name = 1, name.split(".", 1)[1]
    elif name in ("mtp_prefill_hidden", "mtp_decode_hidden"):
        phase, name = 1, "final_hidden"
    elif name.startswith("mtp"):
        phase = 2
        match = re.match(r"mtp_attention\.step_(\d+)\.(.*)", name)
        if match:
            draft_step, name = int(match[1]), match[2]
            # Translate legacy attention labels into the shared operator IO
            # convention; ordering itself is independent of the operator type.
            labels = {"query": "input_0", "indices": "input_1", "block_table": "input_2",
                      "query_lengths": "input_3", "kv_lengths": "input_4", "latent": "output_0"}
            name = "attention." + labels.get(name, name)
        else:
            draft_step = 2**31
            if name.startswith("mtp_sequence."):
                name = name.split(".", 1)[1]
            elif name in ("mtp_final_hidden", "mtp_final_positions"):
                name = name.removeprefix("mtp_")
    return (step, phase, draft_step, *_model_boundary_order(name))


def compare_directories(actual_dir, reference_dir, *, atol=0.1, rtol=0.02, name_map=None,
                        verbose=True, stop_on_first_failure=False, strict_dtype=False):
    """Compare values with strict integer metadata and optional float dtypes.

    BlockRT .npy exports convert BF16 to FP32. Keep standalone comparisons
    compatible with that format; ``strict_dtype`` controls whether floating
    point storage dtypes must match. Integer semantic tensors always require
    matching dtypes, regardless of ``strict_dtype``.
    """
    def emit(message, **kwargs):
        if verbose:
            print(message, **kwargs)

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
            emit(f"[FAIL] {name}: {message}", flush=True)
            if stop_on_first_failure:
                break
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
            emit(f"[FAIL] {name}: {message}", flush=True)
            if stop_on_first_failure:
                break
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
                if strict_dtype and not row["dtype_match"]:
                    raise AssertionError(
                        f"dtype {observed.dtype} != reference {expected.dtype}"
                    )
                if not finite.all():
                    raise AssertionError("nonfinite comparison tensors")
                torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            else:
                # Integer semantic boundaries (indices, lengths, block tables,
                # and routing metadata) must retain the original dtype check.
                # Only floating-point .npy exports are allowed to differ in
                # storage dtype because BlockRT serializes BF16 as FP32.
                torch.testing.assert_close(observed, expected, atol=0, rtol=0,
                                           check_dtype=True)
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
        emit(f"[{'PASS' if row['passed'] else 'FAIL'}] {name}: "
              f"bad={row['mismatched_elements']}/{a.numel()} max_abs_error={maximum} "
              f"dtype_match={row['dtype_match']} first_bad={row.get('first_bad_index')}", flush=True)
        if stop_on_first_failure and not row["passed"]:
            break
    (actual / "comparison.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    emit(f"[COMPARISON_SUMMARY] checked={len(reports)} failed={len(failures)} "
          f"first_failed_boundary={failures[0][0] if failures else 'none'}", flush=True)
    if failures:
        name, message = failures[0]
        raise AssertionError(f"{len(failures)} boundary comparisons failed; first checked failure: {name}\n"
                             f"{message}\nBoundary reports: {actual / 'comparison.json'}")
    return reports


def main():
    """Accept a name mapping when blockrt and TD use different diagnostic labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual")
    parser.add_argument("reference")
    parser.add_argument("--name-map", default=None)
    parser.add_argument("--atol", type=float, default=0.1)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--strict-dtype", action="store_true", help="also require matching tensor dtypes")
    args = parser.parse_args()
    mapping = json.loads(Path(args.name_map).read_text()) if args.name_map else None
    compare_directories(args.actual, args.reference, atol=args.atol, rtol=args.rtol,
                        name_map=mapping, strict_dtype=args.strict_dtype)


if __name__ == "__main__":
    main()
