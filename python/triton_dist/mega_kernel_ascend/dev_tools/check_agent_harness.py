#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Zero-dependency mechanical harness sensor for MegaKernel Ascend.

Enforces evergreen documentation budgets, vendor-neutral repository hygiene,
setup.py packaging completeness, host/ops test hygiene, and git-diff PR mode
boundaries using Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable, Optional, Sequence

ROOT_AGENTS_REL = Path("AGENTS.md")
ARCH_DOC_REL = Path(
    "python/triton_dist/mega_kernel_ascend/docs/models_blade_architecture.md"
)
SETUP_PY_REL = Path("python/setup.py")
MODELS_BLADE_REL = Path("python/triton_dist/mega_kernel_ascend/models_blade")
TEST_ROOT_REL = Path("python/triton_dist/mega_kernel_ascend/test")
TEST_HOST_REL = TEST_ROOT_REL / "host"

ROOT_AGENTS_MAX_LINES = 120
ROOT_AGENTS_MAX_BYTES = 5500
ARCH_DOC_MAX_LINES = 220
ARCH_DOC_MAX_BYTES = 12000

FORBIDDEN_VENDOR_DIRS = frozenset({".agents", ".claude", ".cursor", ".windsurf"})
FORBIDDEN_VENDOR_FILES = frozenset({"CLAUDE.md", ".cursorrules", ".windsurfrules"})
SHADOW_SUFFIXES = (
    ".bak",
    ".orig",
    ".rej",
    "~",
    "_backup.py",
    "_copy.py",
    "_old.py",
    "_tmp.py",
)
STALE_FACADE_PATCHES = (
    "model_builder._assert_same_npu",
    "model_builder._assert_no_io_overlap",
)
SKIP_WALK_DIRS = frozenset({
    ".git",
    "3rdparty",
    "build",
    "dist",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
})
PROTECTED_RATCHET_FILES = frozenset({
    "AGENTS.md",
    "CODEOWNERS",
    "python/triton_dist/mega_kernel_ascend/docs/models_blade_architecture.md",
    "python/triton_dist/mega_kernel_ascend/dev_tools/check_agent_harness.py",
    "python/triton_dist/mega_kernel_ascend/test/host/test_blade_layering_and_parity.py",
    "python/triton_dist/mega_kernel_ascend/test/host/test_model_builder_architecture.py",
    "python/triton_dist/mega_kernel_ascend/test/host/test_agent_harness_hygiene.py",
})

_TEMP_BRANCH_RE = re.compile(r"\b(?:refactor|feat|fix|pr)/[A-Za-z0-9._-]+")
_MR_REF_RE = re.compile(r"(?:^|[\s(\[（【`\"'])!\d{2,}\b")
_PR_REF_RE = re.compile(r"\bPR\s*#\d+\b", re.IGNORECASE)
_HOST_ABS_PATH_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")

_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_KNOWN_ROOT_FILES = frozenset({
    "AGENTS.md",
    "CODEOWNERS",
    "CMakeLists.txt",
    "Makefile",
    ".clang-format",
    "code-format.sh",
    ".pre-commit-config.yaml",
})
_KNOWN_ROOT_PREFIXES = (
    "python/",
    "csrc/",
    "include/",
    "lib/",
    "shmem/",
    "3rdparty/",
    "docs/",
    "docs_ascend/",
    "tools/",
    "unittest/",
    "perf_unified/",
)

_SKIP_DECORATOR_RE = re.compile(
    r"^@\s*(?:unittest\.skip(?:If|Unless)?|skip(?:If|Unless)?|"
    r"unittest\.expectedFailure|expectedFailure|"
    r"pytest\.mark\.(?:skip|skipif|xfail))\b"
)
_SKIP_CALL_RE = re.compile(r"\b(?:self\.skipTest|pytest\.skip|pytest\.xfail)\s*\(")
_HARNESS_ALLOW_RE = re.compile(r"#\s*harness-allow:\s*(\S.+)$")
_TOL_RE = re.compile(
    r"\b(atol|rtol)\s*=\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
)

MODE_DESCRIPTIONS = {
    "R": "Mode-R（纯结构重构：禁改数学逻辑、调度、精度或 ABI）",
    "K": "Mode-K（算子核/Tiling/构建与路由：禁模型硬编码与隐式拷贝）",
    "C": "Mode-C（编译运行时/C++/MLIR/双调度：禁塞模型特判）",
    "M": "Mode-M（模型隔离舱：核心层 0 行为修改，零跨模型互导）",
    "B": "Mode-B（缺陷根因修复：须附 Fail-Before/Pass-After 回归单测）",
    "I": "Mode-I（基建/门禁/文档/评测：零单工具私有锁定）",
}


@dataclass(frozen=True)
class Finding:
    check: str
    severity: str
    path: str
    message: str
    remediation: str
    line: Optional[int] = None

    def format_line(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        tag = "ERROR" if self.severity == "error" else "WARN"
        return f"[{tag}] ({self.check}) {loc}: {self.message}\n  [REMEDIATION] {self.remediation}"


@dataclass
class DocBudget:
    path: str
    exists: bool
    lines: int
    max_lines: int
    utf8_bytes: int
    max_bytes: int

    @property
    def ok(self) -> bool:
        return (
            self.exists
            and self.lines <= self.max_lines
            and self.utf8_bytes <= self.max_bytes
        )


@dataclass
class DiffReport:
    diff_base: Optional[str]
    changed_files: list[str] = field(default_factory=list)
    detected_mode: str = "I"
    effective_mode: str = "I"
    categories: dict[str, list[str]] = field(default_factory=dict)
    ratchet_files_touched: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)


def _run_git(repo_root: Path, args: Sequence[str]) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _is_git_repo(repo_root: Path) -> bool:
    return (repo_root / ".git").exists()


def _iter_repo_files(repo_root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_WALK_DIRS
        )
        base = Path(dirpath)
        for name in sorted(filenames):
            yield base / name


def _list_tracked_files(repo_root: Path) -> Optional[list[str]]:
    if not _is_git_repo(repo_root):
        return None
    out = _run_git(repo_root, ["ls-files", "-z"])
    if out is None:
        return None
    return [entry for entry in out.split("\0") if entry]


def _measure_doc_budget(
    repo_root: Path, rel_path: Path, max_lines: int, max_bytes: int
) -> DocBudget:
    full = repo_root / rel_path
    if not full.is_file():
        return DocBudget(
            path=rel_path.as_posix(),
            exists=False,
            lines=0,
            max_lines=max_lines,
            utf8_bytes=0,
            max_bytes=max_bytes,
        )
    raw = full.read_bytes()
    text = raw.decode("utf-8")
    return DocBudget(
        path=rel_path.as_posix(),
        exists=True,
        lines=len(text.splitlines()),
        max_lines=max_lines,
        utf8_bytes=len(raw),
        max_bytes=max_bytes,
    )


def _extract_concrete_doc_paths(text: str) -> list[tuple[int, str]]:
    """Extract deterministic repo-relative paths referenced in a Markdown doc."""
    found: list[tuple[int, str]] = []
    in_fence = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        candidates: list[str] = []
        if in_fence:
            for tok in stripped.split():
                candidates.append(tok.strip("\"'`,;()[]"))
        else:
            for match in _BACKTICK_RE.finditer(line):
                candidates.append(match.group(1).strip())
        for raw in candidates:
            if not raw or any(ch in raw for ch in ("*", "<", ">", "{", "}", "...", "$", " ", "\t")):
                continue
            token = raw.rstrip("/")
            if token in _KNOWN_ROOT_FILES or any(
                raw.startswith(prefix) for prefix in _KNOWN_ROOT_PREFIXES
            ):
                found.append((lineno, token))
    return found


def check_evergreen_and_vendor_neutral(
    repo_root: Path,
) -> tuple[list[Finding], dict[str, DocBudget]]:
    """Check dual budgets, single-root AGENTS.md, vendor neutrality, evergreen text, and links."""
    findings: list[Finding] = []
    budgets = {
        "root_agents": _measure_doc_budget(
            repo_root, ROOT_AGENTS_REL, ROOT_AGENTS_MAX_LINES, ROOT_AGENTS_MAX_BYTES
        ),
        "arch_doc": _measure_doc_budget(
            repo_root, ARCH_DOC_REL, ARCH_DOC_MAX_LINES, ARCH_DOC_MAX_BYTES
        ),
    }

    for key, budget in budgets.items():
        if not budget.exists:
            findings.append(
                Finding(
                    check="evergreen",
                    severity="error",
                    path=budget.path,
                    message="required evergreen contract document is missing",
                    remediation=f"Create {budget.path} within <= {budget.max_lines} lines and <= {budget.max_bytes} UTF-8 bytes.",
                )
            )
            continue
        if budget.lines > budget.max_lines:
            findings.append(
                Finding(
                    check="evergreen",
                    severity="error",
                    path=budget.path,
                    message=f"line count {budget.lines} exceeds budget {budget.max_lines}",
                    remediation=f"Trim {budget.path} to <= {budget.max_lines} lines by moving subsystem details to domain docs.",
                )
            )
        if budget.utf8_bytes > budget.max_bytes:
            findings.append(
                Finding(
                    check="evergreen",
                    severity="error",
                    path=budget.path,
                    message=(
                        f"UTF-8 byte size {budget.utf8_bytes} exceeds budget "
                        f"{budget.max_bytes} (lines={budget.lines})"
                    ),
                    remediation=(
                        f"Reduce {budget.path} below {budget.max_bytes} UTF-8 bytes "
                        "without packing long single lines."
                    ),
                )
            )

    # 1. Forbid nested AGENTS.md anywhere under repo_root.
    for path in _iter_repo_files(repo_root):
        if path.name == "AGENTS.md":
            rel = path.relative_to(repo_root).as_posix()
            if rel != ROOT_AGENTS_REL.as_posix():
                findings.append(
                    Finding(
                        check="evergreen",
                        severity="error",
                        path=rel,
                        message="nested AGENTS.md is forbidden; only root AGENTS.md is allowed",
                        remediation=f"Delete {rel} and route subsystem rules via root AGENTS.md to a doc under docs/.",
                    )
                )

    # 2. Forbid tracked vendor-specific agent configs (fallback to fs scan outside git).
    tracked = _list_tracked_files(repo_root)
    if tracked is not None:
        candidate_rels = tracked
    else:
        candidate_rels = [
            p.relative_to(repo_root).as_posix() for p in _iter_repo_files(repo_root)
        ]

    for rel in candidate_rels:
        parts = Path(rel).parts
        if any(part in FORBIDDEN_VENDOR_DIRS for part in parts[:-1]) or (
            parts and parts[-1] in FORBIDDEN_VENDOR_FILES
        ):
            findings.append(
                Finding(
                    check="vendor_neutral",
                    severity="error",
                    path=rel,
                    message="vendor-specific private agent configuration must not be committed",
                    remediation=f"Remove {rel} from git tracking and keep repo rules tool-agnostic in root AGENTS.md.",
                )
            )

    # 3. Evergreen purity & concrete path existence checks for contract docs.
    for doc_rel in (ROOT_AGENTS_REL, ARCH_DOC_REL):
        doc_path = repo_root / doc_rel
        if not doc_path.is_file():
            continue
        text = doc_path.read_text(encoding="utf-8")
        rel_str = doc_rel.as_posix()
        for lineno, line in enumerate(text.splitlines(), start=1):
            m_branch = _TEMP_BRANCH_RE.search(line)
            if m_branch:
                findings.append(
                    Finding(
                        check="evergreen",
                        severity="error",
                        path=rel_str,
                        line=lineno,
                        message=f"temporary branch name {m_branch.group(0)!r} found in evergreen doc",
                        remediation=f"Remove {m_branch.group(0)!r} from {rel_str} so the contract describes steady-state architecture only.",
                    )
                )
            m_mr = _MR_REF_RE.search(line)
            if m_mr:
                findings.append(
                    Finding(
                        check="evergreen",
                        severity="error",
                        path=rel_str,
                        line=lineno,
                        message=f"concrete MR/PR reference {m_mr.group(0).strip()!r} found in evergreen doc",
                        remediation=f"Remove MR/PR numbers from {rel_str} to keep documentation evergreen.",
                    )
                )
            m_pr = _PR_REF_RE.search(line)
            if m_pr:
                findings.append(
                    Finding(
                        check="evergreen",
                        severity="error",
                        path=rel_str,
                        line=lineno,
                        message=f"concrete PR reference {m_pr.group(0)!r} found in evergreen doc",
                        remediation=f"Remove {m_pr.group(0)!r} from {rel_str} to keep documentation evergreen.",
                    )
                )
            m_abs = _HOST_ABS_PATH_RE.search(line)
            if m_abs:
                findings.append(
                    Finding(
                        check="evergreen",
                        severity="error",
                        path=rel_str,
                        line=lineno,
                        message=f"personal host absolute path {m_abs.group(0)!r} found in evergreen doc",
                        remediation=f"Replace {m_abs.group(0)!r} in {rel_str} with a repository-relative path.",
                    )
                )

        seen_paths: set[tuple[int, str]] = set()
        for lineno, ref in _extract_concrete_doc_paths(text):
            if (lineno, ref) in seen_paths:
                continue
            seen_paths.add((lineno, ref))
            if not (repo_root / ref).exists():
                findings.append(
                    Finding(
                        check="evergreen",
                        severity="error",
                        path=rel_str,
                        line=lineno,
                        message=f"referenced repository path does not exist: {ref!r}",
                        remediation=f"Fix or remove dead path {ref!r} in {rel_str}.",
                    )
                )

    return findings, budgets


def _extract_setup_packages(setup_py: Path) -> set[str]:
    tree = ast.parse(setup_py.read_text(encoding="utf-8"), filename=str(setup_py))
    packages: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_packages":
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    val = child.value.strip()
                    if "/" in val or "." in val:
                        packages.add(val.replace(".", "/"))
    return packages


def check_workspace_hygiene(repo_root: Path) -> list[Finding]:
    """Block shadow/backup junk files and verify setup.py packages core models_blade subpackages."""
    findings: list[Finding] = []

    for path in _iter_repo_files(repo_root):
        name = path.name
        if any(name.endswith(suffix) for suffix in SHADOW_SUFFIXES):
            rel = path.relative_to(repo_root).as_posix()
            findings.append(
                Finding(
                    check="workspace_hygiene",
                    severity="error",
                    path=rel,
                    message=f"shadow/backup artifact {name!r} is forbidden in repository",
                    remediation=f"Delete {rel} instead of keeping backup or shadow copies.",
                )
            )

    setup_py = repo_root / SETUP_PY_REL
    mb_root = repo_root / MODELS_BLADE_REL
    if setup_py.is_file() and mb_root.is_dir():
        declared = _extract_setup_packages(setup_py)
        py_root = repo_root / "python"
        for init_py in sorted(mb_root.rglob("__init__.py")):
            pkg_dir = init_py.parent
            rel_to_mb = pkg_dir.relative_to(mb_root)
            if "__pycache__" in rel_to_mb.parts:
                continue
            pkg_rel = pkg_dir.relative_to(py_root).as_posix()
            if pkg_rel not in declared:
                findings.append(
                    Finding(
                        check="workspace_hygiene",
                        severity="error",
                        path=SETUP_PY_REL.as_posix(),
                        message=f"models_blade package {pkg_rel!r} is missing from get_packages()",
                        remediation=f"Register {pkg_rel!r} inside get_packages() in {SETUP_PY_REL.as_posix()}.",
                    )
                )

    return findings


def _iter_docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def check_test_hygiene(repo_root: Path) -> list[Finding]:
    """Verify test/host import/naming hygiene and block stale facade patches across test/."""
    findings: list[Finding] = []
    host_dir = repo_root / TEST_HOST_REL
    if host_dir.is_dir():
        for py_file in sorted(host_dir.glob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            if not (py_file.name.startswith("test_") or py_file.name.startswith("_")):
                findings.append(
                    Finding(
                        check="test_hygiene",
                        severity="error",
                        path=rel,
                        message=f"helper module {py_file.name!r} in test/host/ must start with '_' or 'test_'",
                        remediation=f"Rename {rel} to start with '_' (helper) or 'test_' (unittest module).",
                    )
                )
            try:
                tree = ast.parse(
                    py_file.read_text(encoding="utf-8"), filename=str(py_file)
                )
            except SyntaxError as exc:
                findings.append(
                    Finding(
                        check="test_hygiene",
                        severity="error",
                        path=rel,
                        line=exc.lineno,
                        message=f"syntax error in host test file: {exc.msg}",
                        remediation=f"Fix Python syntax error in {rel}.",
                    )
                )
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "triton_dist.mega_kernel_ascend.test" or alias.name.startswith(
                            "triton_dist.mega_kernel_ascend.test."
                        ):
                            findings.append(
                                Finding(
                                    check="test_hygiene",
                                    severity="error",
                                    path=rel,
                                    line=node.lineno,
                                    message=f"forbidden package import {alias.name!r} in test/host/",
                                    remediation=(
                                        "Load sibling test modules via "
                                        "`from _file_import import load_module_from_path` "
                                        "because setup.py excludes test/ from wheels."
                                    ),
                                )
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    bad = (
                        mod == "triton_dist.mega_kernel_ascend.test"
                        or mod.startswith("triton_dist.mega_kernel_ascend.test.")
                        or (
                            mod == "triton_dist.mega_kernel_ascend"
                            and any(a.name == "test" for a in node.names)
                        )
                    )
                    if bad:
                        findings.append(
                            Finding(
                                check="test_hygiene",
                                severity="error",
                                path=rel,
                                line=node.lineno,
                                message=f"forbidden package import from {mod!r} in test/host/",
                                remediation=(
                                    "Load sibling test modules via "
                                    "`from _file_import import load_module_from_path` "
                                    "because setup.py excludes test/ from wheels."
                                ),
                            )
                        )

    test_root = repo_root / TEST_ROOT_REL
    if test_root.is_dir():
        for py_file in sorted(test_root.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(repo_root).as_posix()
            try:
                tree = ast.parse(
                    py_file.read_text(encoding="utf-8"), filename=str(py_file)
                )
            except SyntaxError:
                continue
            doc_ids = _iter_docstring_node_ids(tree)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in doc_ids
                ):
                    for stale in STALE_FACADE_PATCHES:
                        if stale in node.value:
                            replacement = stale.replace(
                                "model_builder.", "op_builders._checks."
                            )
                            findings.append(
                                Finding(
                                    check="test_hygiene",
                                    severity="error",
                                    path=rel,
                                    line=node.lineno,
                                    message=f"stale facade patch target {stale!r} detected",
                                    remediation=f"Anchor patch target at real defining module {replacement!r}.",
                                )
                            )
                elif isinstance(node, ast.Attribute) and node.attr in (
                    "_assert_same_npu",
                    "_assert_no_io_overlap",
                ):
                    val = node.value
                    is_mb = (
                        isinstance(val, ast.Name) and val.id == "model_builder"
                    ) or (
                        isinstance(val, ast.Attribute) and val.attr == "model_builder"
                    )
                    if is_mb:
                        findings.append(
                            Finding(
                                check="test_hygiene",
                                severity="error",
                                path=rel,
                                line=node.lineno,
                                message=f"stale attribute reference model_builder.{node.attr}",
                                remediation=f"Reference models_blade.op_builders._checks.{node.attr} directly.",
                            )
                        )

    return findings


def _detect_diff_base(repo_root: Path) -> Optional[str]:
    if not _is_git_repo(repo_root):
        return None
    head = (_run_git(repo_root, ["rev-parse", "HEAD"]) or "").strip()
    if not head:
        return None
    for ref in (
        "origin/feature/megakernel",
        "feature/megakernel",
        "origin/main",
        "main",
        "origin/master",
        "master",
    ):
        mb = (_run_git(repo_root, ["merge-base", ref, "HEAD"]) or "").strip()
        if mb and mb != head:
            return mb
    # If HEAD is at base, inspect working tree against HEAD if dirty, else HEAD~1.
    dirty = (_run_git(repo_root, ["status", "--porcelain"]) or "").strip()
    if dirty:
        return "HEAD"
    parent = (_run_git(repo_root, ["rev-parse", "--verify", "HEAD~1"]) or "").strip()
    return parent or "HEAD"


def _classify_path(rel: str) -> str:
    if (
        rel in (
            "AGENTS.md",
            "CODEOWNERS",
            "Makefile",
            ".clang-format",
            "code-format.sh",
            ".editorconfig",
            ".gitignore",
            ".pre-commit-config.yaml",
            ".readthedocs.yaml",
            "requirements.txt",
        )
        or rel.endswith(".md")
        or rel.startswith((
            "docs/",
            "docs_ascend/",
            "tools/",
            "perf_unified/",
            "scripts/",
            ".github/",
            ".gitcode/",
        ))
        or rel.startswith((
            "python/triton_dist/mega_kernel_ascend/docs/",
            "python/triton_dist/mega_kernel_ascend/dev_tools/",
            "python/triton_dist/mega_kernel_ascend/tools/",
        ))
        or rel == "python/triton_dist/mega_kernel_ascend/test/Makefile"
        or rel == "python/triton_dist/mega_kernel_ascend/test/host/test_agent_harness_hygiene.py"
    ):
        return "infra_doc"
    if rel.startswith((
        "python/triton_dist/mega_kernel_ascend/models_blade/models/",
        "python/triton_dist/mega_kernel_ascend/test/models/",
    )):
        return "model"
    if rel in ("CMakeLists.txt",) or rel.startswith((
        "csrc/",
        "include/",
        "lib/",
        "shmem/",
        "3rdparty/",
        "python/triton_dist/mega_kernel_ascend/core/",
    )):
        return "compiler_runtime"
    if rel.startswith((
        "python/triton_dist/mega_kernel_ascend/kernels/",
        "python/triton_dist/mega_kernel_ascend/models_blade/tasks/",
        "python/triton_dist/mega_kernel_ascend/models_blade/tiling/",
        "python/triton_dist/mega_kernel_ascend/models_blade/op_builders/",
        "python/triton_dist/mega_kernel_ascend/models_blade/providers/",
        "python/triton_dist/mega_kernel_ascend/test/ops/",
    )) or rel == "python/triton_dist/mega_kernel_ascend/models_blade/op_registry.py":
        return "kernel_op"
    if rel.startswith("python/triton_dist/mega_kernel_ascend/models_blade/"):
        return "blade_core"
    if rel in ("python/setup.py",) or rel.startswith((
        "python/triton_dist/mega_kernel_ascend/test/",
        "unittest/",
    )):
        return "packaging_test"
    return "other"


def _infer_mode(
    repo_root: Path,
    diff_base: Optional[str],
    changed_files: list[str],
    categories: dict[str, list[str]],
) -> str:
    if not changed_files:
        return "I"
    active = {k for k, v in categories.items() if v}
    if active <= {"infra_doc"}:
        return "I"

    # Check commit subjects since diff_base for refactor/fix intent signals.
    subjects: list[str] = []
    if diff_base and _is_git_repo(repo_root):
        out = _run_git(repo_root, ["log", "--format=%s", f"{diff_base}..HEAD"])
        if out:
            subjects = [line.strip() for line in out.splitlines() if line.strip()]

    if subjects and all(
        s.startswith(("refactor", "test", "chore"))
        for s in subjects
    ) and "compiler_runtime" not in active:
        return "R"
    if active <= {"model", "packaging_test", "infra_doc"} and "model" in active:
        return "M"
    if "compiler_runtime" in active:
        return "C"
    if "kernel_op" in active and "blade_core" not in active:
        return "K"
    if subjects and all(s.startswith(("fix", "test")) for s in subjects):
        return "B"
    if "blade_core" in active:
        return "R" if subjects and any(s.startswith("refactor") for s in subjects) else "C"
    if active <= {"infra_doc", "packaging_test"}:
        return "I"
    return "B"


def _is_test_path(rel: str) -> bool:
    return (
        rel.startswith(("python/triton_dist/mega_kernel_ascend/test/", "unittest/"))
        or "/test/" in rel
    )


def _inspect_added_test_line(
    findings: list[Finding],
    current_file: str,
    lineno: int,
    body: str,
    severity: str,
) -> tuple[bool, Optional[str]]:
    """Inspect a single added test line for skip/xfail directives.

    Returns ``(has_valid_allow, allow_reason)``. Valid ``# harness-allow: <reason>``
    downgrades to a visible warning rather than silent suppression.
    """
    m_allow = _HARNESS_ALLOW_RE.search(body)
    allow_reason = m_allow.group(1).strip() if m_allow else None
    stripped = body.lstrip()
    is_skip = bool(_SKIP_DECORATOR_RE.match(stripped)) or (
        not stripped.startswith("#") and bool(_SKIP_CALL_RE.search(body))
    )
    if is_skip:
        eff_sev = "warning" if allow_reason else severity
        msg = (
            f"test skip/xfail with explicit exemption ({allow_reason}): {stripped!r}"
            if allow_reason
            else f"newly added test skip/xfail directive: {stripped!r}"
        )
        findings.append(
            Finding(
                check="diff_test_weakening",
                severity=eff_sev,
                path=current_file,
                line=lineno,
                message=msg,
                remediation=(
                    "Remove skip/xfail directive and fix the underlying failure "
                    "(never buy green tests by skipping)."
                ),
            )
        )
    return bool(allow_reason), allow_reason


def _check_diff_test_weakening(
    repo_root: Path,
    diff_base: str,
    severity: str,
    untracked_files: Sequence[str] = (),
) -> list[Finding]:
    findings: list[Finding] = []
    diff_text = _run_git(repo_root, ["diff", "-U1", "--no-color", diff_base])
    if diff_text:
        current_file: Optional[str] = None
        removed_tols: dict[str, list[float]] = {"atol": [], "rtol": []}
        added_tols: dict[str, list[tuple[int, float, Optional[str]]]] = {
            "atol": [],
            "rtol": [],
        }
        new_lineno = 0

        def flush_hunk() -> None:
            if not current_file or not _is_test_path(current_file):
                return
            for key in ("atol", "rtol"):
                if removed_tols[key] and added_tols[key]:
                    old_max = max(removed_tols[key])
                    for lineno, new_val, allow_reason in added_tols[key]:
                        if new_val > old_max:
                            eff_sev = "warning" if allow_reason else severity
                            suffix = (
                                f" (explicit exemption: {allow_reason})"
                                if allow_reason
                                else ""
                            )
                            findings.append(
                                Finding(
                                    check="diff_test_weakening",
                                    severity=eff_sev,
                                    path=current_file,
                                    line=lineno,
                                    message=(
                                        f"tolerance {key} loosened from "
                                        f"{old_max:g} to {new_val:g}{suffix}"
                                    ),
                                    remediation=(
                                        f"Restore {key} <= {old_max:g} and fix the numerical root cause "
                                        "(never loosen tolerances to buy green tests)."
                                    ),
                                )
                            )

        for raw_line in diff_text.splitlines():
            if raw_line.startswith("diff --git "):
                flush_hunk()
                removed_tols = {"atol": [], "rtol": []}
                added_tols = {"atol": [], "rtol": []}
                parts = raw_line.split()
                current_file = (
                    parts[3][2:]
                    if len(parts) >= 4 and parts[3].startswith("b/")
                    else None
                )
                continue
            if raw_line.startswith("@@ "):
                flush_hunk()
                removed_tols = {"atol": [], "rtol": []}
                added_tols = {"atol": [], "rtol": []}
                m = re.search(r"\+(\d+)", raw_line)
                new_lineno = int(m.group(1)) if m else 0
                continue
            if not current_file or not _is_test_path(current_file):
                continue
            if raw_line.startswith(("---", "+++")):
                continue
            if raw_line.startswith("-"):
                body = raw_line[1:]
                for k, v in _TOL_RE.findall(body):
                    removed_tols[k].append(float(v))
            elif raw_line.startswith("+"):
                body = raw_line[1:]
                _, allow_reason = _inspect_added_test_line(
                    findings, current_file, new_lineno, body, severity
                )
                for k, v in _TOL_RE.findall(body):
                    added_tols[k].append((new_lineno, float(v), allow_reason))
                new_lineno += 1
            else:
                new_lineno += 1

        flush_hunk()

    # Also scan newly added untracked test files so skip/xfail cannot slip in.
    for rel in untracked_files:
        if not rel.endswith(".py") or not _is_test_path(rel):
            continue
        full = repo_root / rel
        if not full.is_file():
            continue
        for lineno, body in enumerate(
            full.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            _inspect_added_test_line(findings, rel, lineno, body, severity)

    return findings


def analyze_git_diff(
    repo_root: Path,
    diff_base: Optional[str] = None,
    mode: str = "auto",
    strict_diff: bool = False,
) -> DiffReport:
    """Inspect git diff against diff_base, classify PR mode, and enforce boundaries."""
    resolved_base = diff_base if diff_base is not None else _detect_diff_base(repo_root)
    report = DiffReport(diff_base=resolved_base)
    if not resolved_base or not _is_git_repo(repo_root):
        report.effective_mode = "I" if mode == "auto" else mode
        return report

    changed: set[str] = set()
    name_status = _run_git(repo_root, ["diff", "--name-status", resolved_base])
    if name_status:
        for line in name_status.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                changed.add(parts[-1].strip())
    untracked_list: list[str] = []
    untracked = _run_git(repo_root, ["ls-files", "--others", "--exclude-standard"])
    if untracked:
        for line in untracked.splitlines():
            if line.strip():
                untracked_list.append(line.strip())
                changed.add(line.strip())

    report.changed_files = sorted(changed)
    categories: dict[str, list[str]] = {}
    for rel in report.changed_files:
        cat = _classify_path(rel)
        categories.setdefault(cat, []).append(rel)
    report.categories = categories
    report.ratchet_files_touched = [
        rel for rel in report.changed_files if rel in PROTECTED_RATCHET_FILES
    ]
    report.detected_mode = _infer_mode(
        repo_root, resolved_base, report.changed_files, categories
    )
    report.effective_mode = (
        report.detected_mode if mode == "auto" else mode
    )

    boundary_severity = "error" if (strict_diff or mode != "auto") else "warning"

    if report.effective_mode == "M":
        for rel in report.changed_files:
            allowed = (
                rel.startswith((
                    "python/triton_dist/mega_kernel_ascend/models_blade/models/",
                    "python/triton_dist/mega_kernel_ascend/test/models/",
                    "python/triton_dist/mega_kernel_ascend/test/host/",
                    "python/triton_dist/mega_kernel_ascend/docs/",
                    "docs/",
                ))
                or rel in ("python/setup.py", "CODEOWNERS")
            )
            if not allowed:
                report.findings.append(
                    Finding(
                        check="mode_boundary",
                        severity=boundary_severity,
                        path=rel,
                        message="Mode-M PR must not modify core layer files outside models/<arch>/",
                        remediation=(
                            f"Split changes to {rel} into a prerequisite Mode-K/Mode-C PR "
                            "and keep Mode-M strictly inside models/<arch>/."
                        ),
                    )
                )
    elif report.effective_mode == "I":
        for rel in report.changed_files:
            if _classify_path(rel) not in ("infra_doc", "packaging_test"):
                report.findings.append(
                    Finding(
                        check="mode_boundary",
                        severity=boundary_severity,
                        path=rel,
                        message="Mode-I PR must not modify runtime/kernel/model production code",
                        remediation=(
                            f"Move production changes in {rel} to a dedicated Mode-R/K/C/M/B PR."
                        ),
                    )
                )
    elif report.effective_mode == "R" and mode == "R":
        for rel in report.changed_files:
            if rel.startswith((
                "csrc/",
                "include/",
                "lib/",
                "shmem/",
                "3rdparty/",
                "python/triton_dist/mega_kernel_ascend/kernels/",
            )):
                report.findings.append(
                    Finding(
                        check="mode_boundary",
                        severity=boundary_severity,
                        path=rel,
                        message="Mode-R refactor PR should not alter C++/kernel math or ABI files",
                        remediation=(
                            f"Split kernel/C++ edits in {rel} into a separate Mode-K or Mode-C PR."
                        ),
                    )
                )

    weak_severity = "error" if strict_diff else "warning"
    report.findings.extend(
        _check_diff_test_weakening(
            repo_root, resolved_base, weak_severity, untracked_files=untracked_list
        )
    )
    return report


def render_receipt(
    budgets: dict[str, DocBudget],
    static_findings: list[Finding],
    diff_report: DiffReport,
) -> str:
    root_b = budgets["root_agents"]
    arch_b = budgets["arch_doc"]
    root_line_pct = 100.0 * root_b.lines / root_b.max_lines if root_b.max_lines else 0.0
    root_byte_pct = 100.0 * root_b.utf8_bytes / root_b.max_bytes if root_b.max_bytes else 0.0
    all_findings = [*static_findings, *diff_report.findings]
    errors = sum(1 for f in all_findings if f.severity == "error")
    warnings = sum(1 for f in all_findings if f.severity == "warning")

    def _status(check_names: set[str]) -> str:
        errs = sum(
            1 for f in all_findings if f.check in check_names and f.severity == "error"
        )
        warns = sum(
            1 for f in all_findings if f.check in check_names and f.severity == "warning"
        )
        if errs:
            return f"FAIL ({errs} errors)"
        if warns:
            return f"PASS ({warns} warnings)"
        return "PASS (0 violations)"

    ratchets = (
        ", ".join(f"`{p}`" for p in diff_report.ratchet_files_touched)
        if diff_report.ratchet_files_touched
        else "None"
    )
    lines = [
        "### Agent Harness Mechanical Receipt",
        "",
        "| Check Item | Status / Value |",
        "| :--- | :--- |",
        f"| Effective PR Mode | `Mode-{diff_report.effective_mode}` ({MODE_DESCRIPTIONS.get(diff_report.effective_mode, '')}) |",
        f"| Diff Base | `{diff_report.diff_base or 'N/A'}` ({len(diff_report.changed_files)} files changed) |",
        f"| Root `AGENTS.md` Budget | `{root_b.lines}/{root_b.max_lines}` lines ({root_line_pct:.1f}%), `{root_b.utf8_bytes}/{root_b.max_bytes}` UTF-8 bytes ({root_byte_pct:.1f}%) |",
        f"| `models_blade_architecture.md` Budget | `{arch_b.lines}/{arch_b.max_lines}` lines, `{arch_b.utf8_bytes}/{arch_b.max_bytes}` UTF-8 bytes |",
        f"| Evergreen & Vendor-Neutral | {_status({'evergreen', 'vendor_neutral'})} |",
        f"| Workspace & `setup.py` Hygiene | {_status({'workspace_hygiene'})} |",
        f"| Host / Ops Test Hygiene | {_status({'test_hygiene'})} |",
        f"| Diff Boundary & Anti-Cheating | {_status({'mode_boundary', 'diff_test_weakening'})} |",
        f"| Protected Ratchets Touched | {ratchets} |",
        f"| Overall Verdict | **{'PASS' if errors == 0 else 'FAIL'}** (`errors={errors}`, `warnings={warnings}`) |",
    ]
    return "\n".join(lines)


def render_review_brief(diff_report: DiffReport) -> str:
    mode = diff_report.effective_mode
    focus_by_mode = {
        "R": [
            "核查每处代码搬迁/拆分是否存在隐性行为、签名、默认值或序列化字节漂移。",
            "核查上三角逆向导入、Tarjan SCC 环与 Mixin 方法名冲突是否被机械门禁全覆盖。",
            "核查所有新增子包是否已登记到 `python/setup.py` `get_packages()`，且旧路径 shim 未夹带新逻辑。",
        ],
        "K": [
            "核查算子核/Tiling/op_builders/providers 全链路登记是否完整，核心层无模型硬编码词。",
            "核查路由层未偷偷插入隐式 dtype cast 或拷贝节点，且片上预算/双后端误差断言完整。",
        ],
        "C": [
            "核查 C++/MLIR/双调度改造是否存在并发竞争、队列溢出死锁或模型特判泄漏。",
            "核查原生编译产物、Host 不变量单测及多卡回归覆盖情况。",
        ],
        "M": [
            "核查非 `models/` 核心层行为改动是否为 0，且无跨 `models/<other_arch>/` 互导或复制。",
            "核查新模型标识已单向追加至 `_FORBIDDEN_MODEL_TOKENS` 且 `WeightDeriver` 无显存泄漏。",
        ],
        "B": [
            "核查修复是否直击根因、无宽泛 `try/except` 吞错或静默 fallback。",
            "核查是否包含 Fail-Before / Pass-After 最小复现回归单测。",
        ],
        "I": [
            "核查文档与门禁脚本是否 100% 常青（无临时分支名/PR 号/个人路径）且零单工具私有锁定。",
            "核查新增门禁是否具备正反例单测（含双预算绕过、越界、测试弱化等负例）且无假阳性。",
        ],
    }
    lines = [
        "# Cold-Start Adversarial Review Brief",
        "",
        "请以**全新只读上下文**逐文件对抗审阅当前分支变更，所有问题按 `file:line` 指出（无问题则明确声明未发现阻断缺陷）：",
        "",
        f"- **Diff Base**: `{diff_report.diff_base or 'HEAD~1'}`",
        f"- **Effective Mode**: `Mode-{mode}` — {MODE_DESCRIPTIONS.get(mode, '')}",
        f"- **Changed Files ({len(diff_report.changed_files)})**:",
    ]
    for cat, paths in sorted(diff_report.categories.items()):
        lines.append(f"  - `{cat}` ({len(paths)}): " + ", ".join(f"`{p}`" for p in paths[:15]) + (" ..." if len(paths) > 15 else ""))
    if diff_report.ratchet_files_touched:
        lines.append("")
        lines.append("- **CODEOWNERS / Ratchet Files Touched (必须逐行审阅是否仅单向收紧)**:")
        for p in diff_report.ratchet_files_touched:
            lines.append(f"  - `{p}`")
    lines.append("")
    lines.append(f"## Mode-{mode} 重点对抗检视清单")
    for idx, item in enumerate(focus_by_mode.get(mode, focus_by_mode["I"]), start=1):
        lines.append(f"{idx}. {item}")
    lines.append("")
    lines.append("建议只读核查命令：")
    lines.append(f"```bash\ngit diff --stat {diff_report.diff_base or 'HEAD~1'}\n```")
    return "\n".join(lines)


def run_all_checks(
    repo_root: Path,
    *,
    diff_base: Optional[str] = None,
    mode: str = "auto",
    strict_diff: bool = False,
) -> tuple[list[Finding], dict[str, DocBudget], DiffReport]:
    ev_findings, budgets = check_evergreen_and_vendor_neutral(repo_root)
    ws_findings = check_workspace_hygiene(repo_root)
    test_findings = check_test_hygiene(repo_root)
    static_findings = [*ev_findings, *ws_findings, *test_findings]
    diff_report = analyze_git_diff(
        repo_root, diff_base=diff_base, mode=mode, strict_diff=strict_diff
    )
    return static_findings, budgets, diff_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-dependency mechanical harness sensor for MegaKernel Ascend."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to enclosing git root).",
    )
    parser.add_argument(
        "--diff-base",
        type=str,
        default=None,
        help="Git ref to diff against (defaults to merge-base with upstream branch or HEAD~1).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "R", "K", "C", "M", "B", "I"),
        default="auto",
        help="PR change mode for boundary checks (default: auto).",
    )
    parser.add_argument(
        "--strict-diff",
        action="store_true",
        help="Treat diff policy and test-weakening violations as hard errors.",
    )
    parser.add_argument(
        "--receipt",
        action="store_true",
        help="Print Markdown mechanical receipt table.",
    )
    parser.add_argument(
        "--review-brief",
        action="store_true",
        help="Print cold-start adversarial review brief for the current diff.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON summary.",
    )
    return parser


def _default_repo_root() -> Path:
    candidate = Path(__file__).resolve().parents[4]
    git_top = _run_git(candidate, ["rev-parse", "--show-toplevel"])
    if git_top and git_top.strip():
        return Path(git_top.strip())
    return candidate


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    repo_root = (args.repo_root or _default_repo_root()).resolve()
    static_findings, budgets, diff_report = run_all_checks(
        repo_root,
        diff_base=args.diff_base,
        mode=args.mode,
        strict_diff=args.strict_diff,
    )
    all_findings = [*static_findings, *diff_report.findings]
    errors = [f for f in all_findings if f.severity == "error"]

    if args.json:
        payload = {
            "repo_root": str(repo_root),
            "status": "PASS" if not errors else "FAIL",
            "budgets": {k: asdict(v) for k, v in budgets.items()},
            "diff": {
                "diff_base": diff_report.diff_base,
                "changed_files": diff_report.changed_files,
                "detected_mode": diff_report.detected_mode,
                "effective_mode": diff_report.effective_mode,
                "ratchet_files_touched": diff_report.ratchet_files_touched,
            },
            "findings": [asdict(f) for f in all_findings],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if not errors else 1

    if args.review_brief:
        print(render_review_brief(diff_report))
        if not args.receipt and not all_findings:
            return 0

    if all_findings:
        for finding in all_findings:
            stream = sys.stderr if finding.severity == "error" else sys.stdout
            print(finding.format_line(), file=stream)

    if args.receipt:
        print(render_receipt(budgets, static_findings, diff_report))
    elif not args.review_brief and not all_findings:
        print(
            f"[PASS] agent harness checks passed "
            f"(mode=Mode-{diff_report.effective_mode}, "
            f"AGENTS.md={budgets['root_agents'].lines}L/{budgets['root_agents'].utf8_bytes}B)"
        )

    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
