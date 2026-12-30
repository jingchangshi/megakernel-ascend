# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host closure ratchets for S5: single-truth DSM (L0-L4) with negative fixtures, evergreen docs, and wheel coverage."""
from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest

from _file_import import load_module_from_path
from triton_dist.mega_kernel_ascend.models_blade.target import dsm_policy

_S1_MOD = load_module_from_path("_target_s1_dsm_closure", Path(__file__).with_name("test_target_s1_contracts.py"))
audit_target_dsm = _S1_MOD.audit_target_dsm

REPO_ROOT = Path(__file__).resolve().parents[5]
MEGA_ROOT = REPO_ROOT / "python" / "triton_dist" / "mega_kernel_ascend"
MODELS_BLADE_ROOT = MEGA_ROOT / "models_blade"
TARGET_ARCH_DOC = MEGA_ROOT / "docs" / "architecture.md"


class TargetS5ClosureTests(unittest.TestCase):
    def test_single_truth_dsm_whitelist_covers_l0_through_l4(self):
        """Every clean target file across L0-L3 and L4 model pods passes the single-truth DSM whitelist audit."""
        violations = audit_target_dsm(MODELS_BLADE_ROOT)
        self.assertEqual(violations, [], "Single-truth DSM whitelist violations:\n" + "\n".join(violations))

    def test_l4_dsm_whitelist_negative_fixtures_catch_all_forbidden_edges(self):
        """Q5 #4 negative fixtures: L4 -> operators, L4 -> legacy sibling (.weight_loader), and L4 cross-model."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pkg in ("target", "ir", "planning", "operators", "scheduling", "runtime", "serving"):
                (root / pkg).mkdir()
                (root / pkg / "__init__.py").write_text("", encoding="utf-8")
            (root / "models" / "glm5_2").mkdir(parents=True)
            (root / "models" / "rankmixer").mkdir(parents=True)
            (root / "models" / "__init__.py").write_text("", encoding="utf-8")
            (root / "models" / "glm5_2" / "__init__.py").write_text("", encoding="utf-8")
            (root / "models" / "rankmixer" / "__init__.py").write_text("", encoding="utf-8")

            # Clean L4 target file inside glm5_2 importing 3 forbidden categories:
            # 1) L4 -> L1-A (operators)
            # 2) L4 -> non-whitelisted legacy sibling (.runtime, .symmetric_memory, .context)
            # 3) L4 -> sibling model pod (..rankmixer)
            (root / "models" / "glm5_2" / "target_program.py").write_text(
                "from ...operators import contracts\n"
                "from .runtime import Glm52Runtime\n"
                "from .symmetric_memory import ShmemHelper\n"
                "from ..rankmixer import config\n",
                encoding="utf-8",
            )
            # Also verify two-dot relative `from ..operators import contracts` in a clean pod is caught.
            (root / "models" / "rankmixer" / "program.py").write_text(
                "from ..operators import contracts\n"
                "from ...operators import catalog\n"
                "from ..glm5_2 import target_program\n",
                encoding="utf-8",
            )

            violations = audit_target_dsm(root)
            joined = "\n".join(violations)
            self.assertIn("DSM violation L4 (models) -> L1-A (operators)", joined)
            self.assertIn("non-whitelisted L4 sibling module 'models_blade.models.glm5_2.runtime'", joined)
            self.assertIn("non-whitelisted L4 sibling module 'models_blade.models.glm5_2.symmetric_memory'", joined)
            self.assertIn("cross-model L4 import glm5_2 -> rankmixer", joined)
            self.assertIn("cross-model L4 import rankmixer -> glm5_2", joined)
            self.assertIn("cross-model L4 import rankmixer -> operators", joined)

    def test_evergreen_target_architecture_doc_and_setup_manifest(self):
        """Target docs/architecture.md is evergreen and setup.py packages all target subpackages."""
        self.assertTrue(TARGET_ARCH_DOC.is_file(), f"missing {TARGET_ARCH_DOC}")
        doc_text = TARGET_ARCH_DOC.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"PR\s*#\d+|pr-\d+", doc_text, re.IGNORECASE))
        self.assertIsNone(re.search(r"202[4-9]-\d{2}-\d{2}", doc_text))
        for forbidden_tok in ("refactor/", "feat/", "claude", ".cursor", ".agents", "BLOCKED_POLICY"):
            self.assertNotIn(forbidden_tok, doc_text)
        self.assertIn("dsm_policy.py", doc_text)
        for pkg in sorted(dsm_policy.TARGET_SUBPACKAGES):
            self.assertIn(f"models_blade/{pkg}", doc_text)

        setup_text = (REPO_ROOT / "python" / "setup.py").read_text(encoding="utf-8")
        for pkg in (*sorted(dsm_policy.TARGET_SUBPACKAGES), "models/rankmixer"):
            entry = f'"triton_dist/mega_kernel_ascend/models_blade/{pkg}"'
            self.assertIn(entry, setup_text, f"setup.py missing {entry}")
        self.assertNotIn('"triton_dist/mega_kernel_ascend/test"', setup_text)


if __name__ == "__main__":
    unittest.main()
