# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for the zero-dependency agent harness sensor."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from _file_import import load_module_from_path

REPO_ROOT = Path(__file__).resolve().parents[5]
HARNESS_PATH = (
    Path(__file__).resolve().parents[2] / "dev_tools" / "check_agent_harness.py"
)
harness = load_module_from_path("check_agent_harness_under_test", HARNESS_PATH)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _make_clean_synthetic_repo(root: Path, *, init_git: bool = False) -> Path:
    (root / "AGENTS.md").write_text(
        "# AGENTS\n\nSee `python/triton_dist/mega_kernel_ascend/docs/models_blade_architecture.md`.\n",
        encoding="utf-8",
    )
    arch_doc = (
        root
        / "python/triton_dist/mega_kernel_ascend/docs/models_blade_architecture.md"
    )
    arch_doc.parent.mkdir(parents=True, exist_ok=True)
    arch_doc.write_text("# Architecture\n\nSee `python/setup.py`.\n", encoding="utf-8")

    mb = root / "python/triton_dist/mega_kernel_ascend/models_blade"
    (mb / "engine").mkdir(parents=True, exist_ok=True)
    (mb / "__init__.py").write_text("", encoding="utf-8")
    (mb / "engine/__init__.py").write_text("", encoding="utf-8")
    (mb / "model_builder.py").write_text("class ModelBuilder:\n    pass\n", encoding="utf-8")

    setup_py = root / "python/setup.py"
    setup_py.write_text(
        "def get_packages():\n"
        "    return [\n"
        '        "triton_dist/mega_kernel_ascend/models_blade",\n'
        '        "triton_dist/mega_kernel_ascend/models_blade/engine",\n'
        "    ]\n",
        encoding="utf-8",
    )

    host_dir = root / "python/triton_dist/mega_kernel_ascend/test/host"
    host_dir.mkdir(parents=True, exist_ok=True)
    (host_dir / "_helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (host_dir / "test_sample.py").write_text(
        "import unittest\n\n"
        "class SampleTest(unittest.TestCase):\n"
        "    def test_tol(self):\n"
        "        atol = 1e-5\n"
        "        self.assertGreater(atol, 0)\n",
        encoding="utf-8",
    )

    if init_git:
        _git(root, "init")
        _git(root, "config", "user.email", "test@example.com")
        _git(root, "config", "user.name", "Test User")
        _git(root, "add", ".")
        _git(root, "commit", "-m", "chore: initial baseline")
    return root


class AgentHarnessHygieneTests(unittest.TestCase):
    def test_real_repository_passes_static_checks(self):
        ev_findings, budgets = harness.check_evergreen_and_vendor_neutral(REPO_ROOT)
        ws_findings = harness.check_workspace_hygiene(REPO_ROOT)
        test_findings = harness.check_test_hygiene(REPO_ROOT)

        self.assertEqual(ev_findings, [], [f.format_line() for f in ev_findings])
        self.assertEqual(ws_findings, [], [f.format_line() for f in ws_findings])
        self.assertEqual(test_findings, [], [f.format_line() for f in test_findings])
        self.assertTrue(budgets["root_agents"].ok)
        self.assertTrue(budgets["arch_doc"].ok)

    def test_rejects_root_agents_under_line_limit_but_over_byte_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_clean_synthetic_repo(Path(tmp))
            # Only 30 lines, but one bloated line exceeds 5,500 UTF-8 bytes.
            lines = ["# AGENTS"] + ["short line"] * 28 + ["A" * 5600]
            (root / "AGENTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

            findings, budgets = harness.check_evergreen_and_vendor_neutral(root)
            self.assertEqual(budgets["root_agents"].lines, 30)
            self.assertGreater(budgets["root_agents"].utf8_bytes, 5500)
            self.assertTrue(
                any("UTF-8 byte size" in f.message and f.remediation for f in findings),
                [f.format_line() for f in findings],
            )

    def test_rejects_nested_agents_and_tracked_vendor_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_clean_synthetic_repo(Path(tmp), init_git=True)
            nested = root / "python/AGENTS.md"
            nested.write_text("# nested\n", encoding="utf-8")
            vendor_dir = root / ".agents"
            vendor_dir.mkdir()
            (vendor_dir / "config.toml").write_text("x = 1\n", encoding="utf-8")
            (root / "CLAUDE.md").write_text("# private\n", encoding="utf-8")
            _git(root, "add", ".agents/config.toml", "CLAUDE.md")

            findings, _ = harness.check_evergreen_and_vendor_neutral(root)
            paths = {f.path for f in findings}
            self.assertIn("python/AGENTS.md", paths)
            self.assertIn(".agents/config.toml", paths)
            self.assertIn("CLAUDE.md", paths)

    def test_rejects_evergreen_leaks_and_dead_doc_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_clean_synthetic_repo(Path(tmp))
            bad_branch = "refactor" + "/temp-work"
            bad_mr = "!" + "568"
            bad_pr = "PR " + "#42"
            bad_abs = "/home/" + "alice/project/foo.py"
            (root / "AGENTS.md").write_text(
                f"# AGENTS\n"
                f"Branch {bad_branch} merged {bad_mr} and {bad_pr}.\n"
                f"Host path: {bad_abs}\n"
                f"Missing doc: `python/triton_dist/does_not_exist.py`.\n",
                encoding="utf-8",
            )

            findings, _ = harness.check_evergreen_and_vendor_neutral(root)
            messages = "\n".join(f.message for f in findings)
            self.assertIn("temporary branch name", messages)
            self.assertIn("MR/PR reference", messages)
            self.assertIn("PR reference", messages)
            self.assertIn("personal host absolute path", messages)
            self.assertIn("does not exist", messages)

    def test_rejects_shadow_files_and_unregistered_setup_subpackage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_clean_synthetic_repo(Path(tmp))
            (root / "python/foo_backup.py").write_text("x = 1\n", encoding="utf-8")
            (root / "notes.bak").write_text("old\n", encoding="utf-8")
            unreg = root / "python/triton_dist/mega_kernel_ascend/models_blade/new_pkg"
            unreg.mkdir(parents=True)
            (unreg / "__init__.py").write_text("", encoding="utf-8")

            findings = harness.check_workspace_hygiene(root)
            paths = {f.path for f in findings}
            self.assertIn("python/foo_backup.py", paths)
            self.assertIn("notes.bak", paths)
            self.assertTrue(
                any("new_pkg" in f.message for f in findings),
                [f.format_line() for f in findings],
            )

    def test_rejects_host_test_package_imports_bad_helpers_and_stale_facade_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_clean_synthetic_repo(Path(tmp))
            host_dir = root / "python/triton_dist/mega_kernel_ascend/test/host"
            (host_dir / "helper.py").write_text("X = 1\n", encoding="utf-8")
            (host_dir / "test_bad_import.py").write_text(
                "from triton_dist.mega_kernel_ascend.test.host import _helper\n",
                encoding="utf-8",
            )
            ops_dir = root / "python/triton_dist/mega_kernel_ascend/test/ops"
            ops_dir.mkdir(parents=True, exist_ok=True)
            stale_target = (
                "triton_dist.mega_kernel_ascend.models_blade."
                + "model_builder."
                + "_assert_same_npu"
            )
            (ops_dir / "test_stale_patch.py").write_text(
                f'from unittest.mock import patch\nTARGET = "{stale_target}"\n',
                encoding="utf-8",
            )

            findings = harness.check_test_hygiene(root)
            messages = "\n".join(f.format_line() for f in findings)
            self.assertIn("helper.py", messages)
            self.assertIn("forbidden package import", messages)
            self.assertIn("stale facade patch target", messages)
            self.assertIn("[REMEDIATION]", messages)

    def test_rejects_mode_m_core_edits_and_diff_test_weakening(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_clean_synthetic_repo(Path(tmp), init_git=True)
            # Modify core layer file (forbidden under Mode-M)
            mb_file = (
                root / "python/triton_dist/mega_kernel_ascend/models_blade/model_builder.py"
            )
            mb_file.write_text("class ModelBuilder:\n    x = 1\n", encoding="utf-8")

            # Weaken test with skip decorator, skipTest call, and loosened atol
            test_file = (
                root / "python/triton_dist/mega_kernel_ascend/test/host/test_sample.py"
            )
            skip_dec = "@" + "unittest.skip('temporary')"
            skip_call = "self." + "skipTest('bypass')"
            test_file.write_text(
                "import unittest\n\n"
                "class SampleTest(unittest.TestCase):\n"
                f"    {skip_dec}\n"
                "    def test_tol(self):\n"
                f"        {skip_call}\n"
                "        atol = 1e-2\n"
                "        self.assertGreater(atol, 0)\n",
                encoding="utf-8",
            )

            report = harness.analyze_git_diff(
                root, diff_base="HEAD", mode="M", strict_diff=True
            )
            checks = {f.check for f in report.findings}
            messages = "\n".join(f.message for f in report.findings)
            self.assertIn("mode_boundary", checks)
            self.assertIn("diff_test_weakening", checks)
            self.assertIn("skip/xfail", messages)
            self.assertIn("skipTest", messages)
            self.assertIn("loosened", messages)

            # Empty `# harness-allow:` must still be rejected as error; with reason, emits warning.
            test_file.write_text(
                "import unittest\n\n"
                "class SampleTest(unittest.TestCase):\n"
                f"    {skip_dec}  # harness-allow:\n"
                "    def test_tol(self):\n"
                "        atol = 1e-5\n"
                "        self.assertGreater(atol, 0)\n",
                encoding="utf-8",
            )
            rep_empty = harness.analyze_git_diff(
                root, diff_base="HEAD", mode="auto", strict_diff=True
            )
            self.assertTrue(
                any(f.severity == "error" and f.check == "diff_test_weakening" for f in rep_empty.findings)
            )

            # Non-enumerated root file must not falsely trigger Mode-I boundary errors under auto mode.
            (root / ".clang-format").write_text("BasedOnStyle: LLVM\n", encoding="utf-8")
            (root / "custom_note.txt").write_text("hello\n", encoding="utf-8")
            rep_other = harness.analyze_git_diff(
                root, diff_base="HEAD", mode="auto", strict_diff=True
            )
            self.assertFalse(
                any(f.check == "mode_boundary" for f in rep_other.findings),
                [f.format_line() for f in rep_other.findings],
            )

    def test_cli_json_receipt_and_review_brief(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_clean_synthetic_repo(Path(tmp), init_git=True)
            buf_receipt = io.StringIO()
            with redirect_stdout(buf_receipt):
                rc = harness.main(["--repo-root", str(root), "--strict-diff", "--receipt"])
            self.assertEqual(rc, 0)
            self.assertIn("AGENTS.md", buf_receipt.getvalue())
            self.assertIn("PASS", buf_receipt.getvalue())

            buf_brief = io.StringIO()
            with redirect_stdout(buf_brief):
                rc_brief = harness.main(["--repo-root", str(root), "--review-brief"])
            self.assertEqual(rc_brief, 0)
            self.assertIn("file:line", buf_brief.getvalue())

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc_json = harness.main(["--repo-root", str(root), "--strict-diff", "--json"])
            self.assertEqual(rc_json, 0)
            payload = json.loads(buf_json.getvalue())
            self.assertEqual(payload["status"], "PASS")
            self.assertTrue(payload["budgets"]["root_agents"]["exists"])
            self.assertEqual(payload["findings"], [])


if __name__ == "__main__":
    unittest.main()
