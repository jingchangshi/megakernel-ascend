# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Auto-collect script-style tests under test/ops with pytest.

Most tests in this directory are executable scripts with a ``main()`` entry
instead of pytest test functions.  Files that define pytest/unittest tests are
left to pytest's normal collector; every other ``test_*.py`` file becomes a
single test that runs the script in a subprocess.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

try:
    import triton  # noqa: F401
except ImportError:
    pass


_REPO_ROOT = Path(__file__).resolve().parents[5]
_REPO_PYTHON = (_REPO_ROOT / "python").resolve()
_EXCLUDED_FILES = {
    "test_all_gather_blade_dist.py",
    "test_bench_all_gather_cli.py",
}


def pytest_ignore_collect(collection_path, config):
    return collection_path.name in _EXCLUDED_FILES


def _normalize_sys_path():
    repo_root = str(_REPO_ROOT)
    if repo_root in sys.path:
        sys.path.remove(repo_root)
    sys.path.insert(0, repo_root)
    sys.path[:] = [
        entry for entry in sys.path
        if not entry or Path(entry).resolve() != _REPO_PYTHON
    ]


def _subprocess_env():
    env = os.environ.copy()
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    existing = [p for p in existing if Path(p).resolve() != _REPO_PYTHON]
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT), *existing])
    return env


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    _normalize_sys_path()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    _normalize_sys_path()


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _base_name(node.value)
    return ""


def _defines_pytest_tests(path: Path) -> bool:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError):
        return False

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                return True
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("Test"):
                return True
            if any(_base_name(base).endswith("TestCase") for base in node.bases):
                return True
    return False


class ScriptTestItem(pytest.Item):
    def __init__(self, *, script_path: Path, **kwargs):
        super().__init__(**kwargs)
        self.script_path = script_path

    def runtest(self):
        result = subprocess.run(
            [sys.executable, str(self.script_path)],
            cwd=_REPO_ROOT,
            env=_subprocess_env(),
        )
        if result.returncode != 0:
            raise AssertionError(
                f"{self.script_path.name} exited with status {result.returncode}"
            )

    def reportinfo(self):
        return self.script_path, 0, f"script {self.script_path.name}"

    def repr_failure(self, excinfo, style=None):
        if isinstance(excinfo.value, AssertionError):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style=style)


class ScriptTestFile(pytest.File):
    def collect(self):
        yield ScriptTestItem.from_parent(self, name=self.path.stem, script_path=self.path)


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    if (
        module_path.suffix == ".py"
        and module_path.name.startswith("test_")
        and not _defines_pytest_tests(module_path)
    ):
        return ScriptTestFile.from_parent(parent, path=module_path)
    return None
