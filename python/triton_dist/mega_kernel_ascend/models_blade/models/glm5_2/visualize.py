# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side graph visualization and tiling diagnostics for GLM5.2.

The shared ``dev_tools.graph_svg`` renderer is used by the builder's
``save_opgraph`` and ``save_tilegraph`` methods.  This module provides one
convenience entry point that emits both SVG views and a JSON tiling snapshot.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping


def _jsonable(value: Any) -> Any:
    """Convert tiling dataclasses, mappings, and bytes to JSON-safe values."""
    if isinstance(value, bytes):
        return value.hex()
    if dataclasses.is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "name") and not isinstance(value, (str, bytes)):
        return getattr(value, "name")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def tiling_report_json(builder) -> dict[str, Any]:
    """Return a stable, human-readable snapshot of builder tiling decisions."""
    reports = builder.tiling_report()
    op_table = getattr(builder, "_op_table", {})
    decisions = []
    for op_id in sorted(reports):
        decision = reports[op_id]
        resolved = decision.resolved
        task = op_table.get(op_id)
        decisions.append({
            "op_id": int(op_id),
            "op_type": getattr(task, "op_type", None),
            "origin": decision.origin,
            "rationale": decision.rationale,
            "candidate_count": int(decision.candidate_count),
            "score": _jsonable(getattr(decision, "score", None)),
            "hardware_key": decision.hardware_key,
            "hardware_source": decision.hardware_source,
            "fallback_reason": decision.fallback_reason,
            "rejected_reasons": _jsonable(decision.rejected_reasons),
            "inner_block": _jsonable(resolved.inner_block),
            "tile_geometry": _jsonable(resolved.tile_geometry),
            "tilecnt": int(resolved.tilecnt),
            "packed_args": resolved.packed_args.hex(),
        })
    return {"op_count": len(decisions), "decisions": decisions}


def dump_model_visualizations(builder, output_dir: str | Path, *,
                              stem: str = "glm5_2",
                              include_tilegraph: bool = True) -> dict[str, Path]:
    """Write OpGraph/TileGraph SVGs and tiling JSON for ``builder``.

    This consumes an already-built host graph.  It does not compile or launch
    a device kernel.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    opgraph = output / f"{stem}_opgraph.bin"
    builder.save_opgraph(str(opgraph), svg=True)
    paths["opgraph"] = opgraph
    paths["opgraph_svg"] = opgraph.with_suffix(".svg")

    if include_tilegraph:
        tilegraph = output / f"{stem}_tilegraph.bin"
        builder.save_tilegraph(str(tilegraph), svg=True)
        paths["tilegraph"] = tilegraph
        paths["tilegraph_svg"] = tilegraph.with_suffix(".svg")

    report = output / f"{stem}_tiling.json"
    report.write_text(json.dumps(tiling_report_json(builder), indent=2,
                                  ensure_ascii=False) + "\n", encoding="utf-8")
    paths["tiling_json"] = report
    return paths


def main() -> None:
    """Build a GLM5.2 graph and write visualization artifacts."""
    from .glm5_2_model import ModelArgsGLM5, build_glm5_2_graph

    parser = argparse.ArgumentParser(description="Dump GLM5.2 graph SVGs and tiling JSON")
    parser.add_argument("--out-dir", default="glm5_2_debug")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=6144)
    parser.add_argument("--vocab-size", type=int, default=154880)
    parser.add_argument("--hardware", default="950")
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--skip-attention", action="store_true")
    cli = parser.parse_args()
    config = ModelArgsGLM5(hidden_size=cli.hidden_size, vocab_size=cli.vocab_size,
                           num_hidden_layers=cli.layers)
    builder, logits = build_glm5_2_graph(
        config, tokens=cli.tokens, hardware=cli.hardware,
        prune=not cli.no_prune, run_attention=not cli.skip_attention)
    paths = dump_model_visualizations(builder, cli.out_dir)
    print(f"[INFO] logits_shape={logits.shape}")
    for kind, path in paths.items():
        print(f"[OK] {kind}: {path}")


if __name__ == "__main__":
    main()
