# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compile a Blade graph through separately built TA operators."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def compile_exported(builder, *, options=None, directory=None):
    """Export and build the selected operators, then compile and link the graph."""
    from . import model_builder

    if directory is None:
        # TODO: Clean automatic directories on success; retain failures and explicit directories.
        directory = tempfile.mkdtemp(prefix="mk-exports-")
    directory = Path(directory).resolve()
    manifest = builder.export_ops(directory / "exports.py", options=options)
    artifacts = directory / "artifacts"
    env = dict(os.environ, TRITON_COMPILE_ONLY="1")
    print(f"[EXPORT] {manifest}", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m", "triton_dist.tools.ascend_exports",
            "--manifest", str(manifest),
            "--output-dir", str(artifacts),
            "--arch", str(model_builder.mega_target().arch),
        ],
        check=True,
        env=env,
    )
    source = builder.compile(export_dir=artifacts)
    (directory / "caller.py").write_text(source)
    return source, manifest.read_text() + "\n" + source
