# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side graph visualization and tiling diagnostics for GLM5.2."""
from __future__ import annotations

import argparse
from pathlib import Path

from ...engine.visualize import (
    _jsonable,
    dump_model_visualizations as _dump_model_visualizations,
    tiling_report_json,
)


def dump_model_visualizations(builder, output_dir: str | Path, *,
                              stem: str = "glm5_2",
                              include_tilegraph: bool = True) -> dict[str, Path]:
    """Write OpGraph/TileGraph SVGs and tiling JSON for ``builder``."""
    return _dump_model_visualizations(
        builder, output_dir, stem=stem, include_tilegraph=include_tilegraph,
    )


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

__all__ = ["_jsonable", "tiling_report_json", "dump_model_visualizations", "main"]
