# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compile a Blade graph and retain source for the existing codegen checks."""

from pathlib import Path
import tempfile

from ..core.code_generator import _generate_for_each_task


def compile_exported(builder, *, options=None, directory=None):
    """Compile graph operators, then the dispatch; return both sources."""
    if directory is None:
        # TODO: Clean automatic directories on success; retain failures and explicit directories.
        directory = tempfile.mkdtemp(prefix="mk-exports-")
    directory = Path(directory).resolve()
    builder.compile_ops(directory / "ops", options=options)
    source = builder.compile()
    (directory / "caller.py").write_text(source)
    operators = "\n".join(_generate_for_each_task(op) for op in builder._op_table.values())
    return source, operators + "\n" + source
