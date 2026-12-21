# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Unit and repository invariants for cosmos_framework/ file ownership and surviving hf_cli helper wiring."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

CI_DIR = Path(__file__).resolve().parent
REPO_ROOT = CI_DIR.parent
if str(CI_DIR) not in sys.path:
    sys.path.insert(0, str(CI_DIR))

import check_cosmos_framework_ownership as ownership  # noqa: E402


class CosmosFrameworkOwnershipTest(unittest.TestCase):
    def test_repository_has_zero_unowned_or_stale_cosmos_framework_files(self) -> None:
        findings = ownership.check_ownership(REPO_ROOT)
        self.assertEqual(
            findings,
            [],
            msg="Unowned or stale cosmos_framework/ files:\n"
            + "\n".join(f"  {f.path} [{f.kind}]: {f.detail}" for f in findings[:25]),
        )

    def test_dockerfile_keeps_apex_default_and_hf_cli_callers_use_checkpoint_hf_cli(self) -> None:
        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(
            dockerfile,
            re.compile(r"^ARG\s+INSTALL_APEX=1\s*$", re.MULTILINE),
            "Default Dockerfile build must keep INSTALL_APEX=1 while posttrain fusedadam requires Apex.",
        )
        surviving_hf_cli = REPO_ROOT / "cosmos_framework" / "checkpoint" / "hf_cli"
        self.assertTrue((surviving_hf_cli / "pyproject.toml").is_file())
        self.assertTrue((surviving_hf_cli / "uv.lock").is_file())
        self.assertFalse((REPO_ROOT / "cosmos_framework" / "utils" / "hf_cli").exists())
        ckpt_db_src = (REPO_ROOT / "cosmos_framework" / "utils" / "checkpoint_db.py").read_text(encoding="utf-8")
        self.assertIn('Path(__file__).resolve().parents[1] / "checkpoint" / "hf_cli"', ckpt_db_src)
        self.assertNotIn('.with_name("hf_cli")', ckpt_db_src)

    def test_detects_unowned_orphan_and_stale_manifest_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cosmos_framework" / "pkg" / "owned_sub").mkdir(parents=True)
            (root / "cosmos_framework" / "pkg" / "mapped.py").write_text("x = 1\n", encoding="utf-8")
            (root / "cosmos_framework" / "pkg" / "orphan.py").write_text("y = 2\n", encoding="utf-8")
            (root / "cosmos_framework" / "pkg" / "owned_sub" / "mod.py").write_text("z = 3\n", encoding="utf-8")
            (root / ".file_mapping.json").write_text(
                json.dumps(
                    {
                        "files": {
                            "src/pkg/mapped.py": {
                                "destination": "cosmos_framework/pkg/mapped.py",
                                "sha256": "0" * 64,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            policy = root / "ci" / "oss_owned_paths.json"
            policy.parent.mkdir(parents=True)
            policy.write_text(
                json.dumps(
                    {
                        "owned_subtrees": [
                            {"prefix": "cosmos_framework/pkg/owned_sub", "reason": "owned"},
                            {"prefix": "cosmos_framework/pkg/missing_sub", "reason": "stale"},
                        ],
                        "owned_files": ["cosmos_framework/pkg/missing_file.py"],
                    }
                ),
                encoding="utf-8",
            )

            findings = ownership.check_ownership(root, policy)
            by_kind = {(f.kind, f.path) for f in findings}
            self.assertIn(("unowned-orphan", "cosmos_framework/pkg/orphan.py"), by_kind)
            self.assertIn(("stale-owned-subtree", "cosmos_framework/pkg/missing_sub"), by_kind)
            self.assertIn(("stale-owned-file", "cosmos_framework/pkg/missing_file.py"), by_kind)


if __name__ == "__main__":
    unittest.main()
