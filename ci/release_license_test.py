# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Regression tests for release notices, inheritance and narrow exceptions."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("release_license", Path(__file__).with_name("check_release_license.py"))
assert SPEC and SPEC.loader
gate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gate
SPEC.loader.exec_module(gate)

# Assemble examples to avoid putting contradictory release notices in this file.
NOTICE = " ".join(("NVIDIA", "proprietary", "and", "confidential."))
NC = "-".join(("non", "commercial"))
COPYRIGHT = "# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.\n"
SPDX = "SPDX-" + "License-Identifier: "


class ReleaseLicenseTests(unittest.TestCase):
    def test_conflicting_notices_in_all_release_paths(self):
        for path in ("docs/a.md", ".agents/skills/cookbooks/a.md", "examples/a.py", "new/README", "data/a.json"):
            with self.subTest(path=path):
                self.assertTrue(gate.scan_file(path, NOTICE))

    def test_wrapped_and_formatted_notice(self):
        words = NOTICE.rstrip(".").split()
        for text in (
            "# " + words[0] + "\n# " + " ".join(words[1:3]) + "\n# " + words[3] + ".",
            " ".join(f"**{word}**" for word in words) + ".",
            "<!-- " + words[0] + "\n" + " ".join(words[1:]) + ". -->",
            "// " + words[0] + "\n// " + " ".join(words[1:]) + ".",
        ):
            with self.subTest(text=text):
                findings = gate.scan_text("doc.md", text)
                self.assertTrue(findings)
                self.assertEqual(findings[0].location, "1")

    def test_private_and_restricted_use_notices(self):
        for text in (
            "PRIVATE",
            "CONFIDENTIAL",
            "This document is " + "private.",
            "Private " + "use only.",
            "Internal " + "use only.",
            "Not for " + "distribution.",
            "Do not " + "distribute.",
            "For " + NC + " use only.",
            "For " + NC.replace("-", "‑") + " use only.",
            "Research " + "use only.",
            "Commercial use is " + "not permitted.",
        ):
            with self.subTest(text=text):
                self.assertTrue(gate.scan_text("docs/a.md", text))

    def test_operational_language_is_not_a_license_notice(self):
        for text in (
            "Use a private endpoint.",
            "Do not upload confidential data.",
            "private:",
            "def _private_method(): pass",
            "All rights reserved.",
            "A callback must not publish the next checkpoint's digest.",
            "The model contains proprietary third-party components.",
        ):
            with self.subTest(text=text):
                self.assertEqual(gate.scan_text("docs/a.md", text), [])

    def test_nvidia_spdx_must_match_root(self):
        text = COPYRIGHT + "# " + SPDX + "Apache-2.0\n"
        self.assertEqual(gate.scan_text("docs/a.md", text)[0].rule, "nvidia-license-override")
        self.assertEqual(gate.scan_text("docs/a.md", text.replace("Apache-2.0", gate.LICENSE)), [])
        self.assertTrue(gate.scan_text("docs/new.md", "<!-- " + SPDX + "MIT -->"))

    def test_missing_file_header_inherits_root(self):
        self.assertEqual(gate.scan_text("docs/a.md", "# Usage\nRun the public recipe.\n"), [])

    def test_third_party_and_mixed_headers_are_preserved(self):
        external = "# Copyright (c) 2025 Example Authors\n# " + SPDX + "MIT\n"
        self.assertEqual(gate.scan_text("vendor/a.py", external), [])
        self.assertEqual(gate.scan_text("vendor/a.py", COPYRIGHT + external), [])
        self.assertTrue(gate.scan_text("vendor/a.py", external + NOTICE))

    def test_skill_license_frontmatter(self):
        for value in ("Apache-2.0", '"Apache-2.0"', "'Apache-2.0'"):
            self.assertTrue(gate.scan_text("SKILL.md", f"---\nlicense: {value}\n---\n"))
        self.assertEqual(gate.scan_text("SKILL.md", f"---\nlicense: {gate.LICENSE}\n---\n"), [])

    def test_notebook_cells_and_outputs(self):
        for cell_type in ("markdown", "code"):
            notebook = {"cells": [{"cell_type": cell_type, "source": [NOTICE], "outputs": []}]}
            self.assertTrue(gate.scan_file("example.ipynb", json.dumps(notebook)))
        for output in ({"text": [NOTICE]}, {"traceback": [NOTICE]}, {"data": {"text/plain": [NOTICE]}}):
            notebook = {"cells": [{"source": [], "outputs": [output]}]}
            self.assertTrue(gate.scan_file("example.ipynb", json.dumps(notebook)))

    def test_invalid_notebook_fails_closed(self):
        for text in ("{", '{"cells": {}}', '{"cells": [{}]}'):
            self.assertEqual(gate.scan_file("example.ipynb", text)[0].rule, "unreadable-notebook")

    def test_package_metadata(self):
        for value in ('"Apache-2.0"', '{text = "Apache-2.0"}', '"OpenMDW-1.1 OR LicenseRef-Restricted"'):
            self.assertTrue(gate.scan_file("pyproject.toml", f"[project]\nlicense = {value}\n"))
        self.assertEqual(gate.scan_file("pyproject.toml", '[project]\nlicense = "OpenMDW-1.1 AND Apache-2.0"\n'), [])
        self.assertEqual(gate.scan_file("pyproject.toml", '[project]\nlicense = "LicenseRef-OpenMDW-1.1"\n'), [])

    def test_exceptions_are_bound_to_path_rule_text_and_count(self):
        finding = gate.scan_text("docs/data.md", "Dataset: " + NC)[0]
        key = (finding.path, finding.rule, finding.sha256)
        exceptions = {key: {"count": 1}}
        self.assertEqual(gate.apply_exceptions([finding], exceptions), ([], []))
        self.assertEqual(len(gate.apply_exceptions([finding, finding], exceptions)[0]), 1)
        for path, text in (("docs/ours.md", "Dataset: " + NC), ("docs/data.md", "Our code: " + NC)):
            self.assertTrue(gate.apply_exceptions(gate.scan_text(path, text), exceptions)[0])
        self.assertTrue(gate.apply_exceptions([], exceptions)[1])

    def test_exception_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "exceptions.json"
            base = {
                "path": "docs/data.md",
                "rule": "restricted-use",
                "sha256": "0" * 64,
                "source": "https://example.org/LICENSE",
                "reason": "External dataset terms",
            }
            for changes in ({"path": "docs/*"}, {"reason": ""}, {"source": ""}, {"count": 0}, {"sha256": "bad"}):
                path.write_text(json.dumps({"exceptions": [{**base, **changes}]}))
                with self.assertRaises(ValueError):
                    gate.load_exceptions(path)

    def test_cli_blocks_new_tracked_doc_and_ignores_untracked_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", tmp], check=True)
            (root / "LICENSE").write_text("OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)\n")
            (root / "doc.md").write_text(NOTICE)
            (root / "exceptions.json").write_text('{"exceptions": []}')
            subprocess.run(["git", "-C", tmp, "add", "LICENSE"], check=True)
            command = [sys.executable, gate.__file__, "--root", tmp, "--exceptions", str(root / "exceptions.json")]
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
            subprocess.run(["git", "-C", tmp, "add", "doc.md"], check=True)
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("doc.md:1", result.stdout)
            self.assertNotIn(NOTICE, result.stdout)

    def test_wrong_root_license_is_not_inherited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", tmp], check=True)
            (root / "LICENSE").write_text("MIT License")
            subprocess.run(["git", "-C", tmp, "add", "LICENSE"], check=True)
            self.assertIn("root-license", [f.rule for f in gate.scan_repo(root)])


if __name__ == "__main__":
    unittest.main()
