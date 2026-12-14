# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for check_docs_and_imports, skill provenance pins, and layout-migration compatibility shims."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_docs_and_imports

REPO_ROOT = Path(__file__).resolve().parents[1]


class CheckDocsAndImportsTest(unittest.TestCase):
    def test_cookbook_and_dotted_doc_refs_and_converter_sha_are_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "cosmos_framework" / "runtime"
            pkg.mkdir(parents=True)
            (root / "cosmos_framework" / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "serialization.py").write_text("def load_callable(name):\n    return name\n", encoding="utf-8")

            scripts_dir = root / "cosmos_framework" / "scripts"
            scripts_dir.mkdir(parents=True)
            (scripts_dir / "convert_model_to_dcp.py").write_text("x = 1\n", encoding="utf-8")

            # 1. Cookbook Python file (no longer skipped) with broken import
            cb = root / ".agents" / "skills" / "cookbooks" / "demo" / "proc.py"
            cb.parent.mkdir(parents=True)
            cb.write_text("from cosmos_framework.missing.mod import helper\n", encoding="utf-8")

            # 2. Dual-era try/except import where fallback resolves -> must NOT flag
            dual = root / ".agents" / "skills" / "demo" / "dual.py"
            dual.parent.mkdir(parents=True)
            dual.write_text(
                "try:\n"
                "    from cosmos_framework.nonexistent.mod import load_callable\n"
                "except ModuleNotFoundError:\n"
                "    from cosmos_framework.runtime.serialization import load_callable\n",
                encoding="utf-8",
            )

            # 3. Stale converter SHA-256 pin
            prep = root / ".agents" / "skills" / "demo" / "prepare_nano_dcp.py"
            prep.write_text(
                'CONVERTER_MODULE = "cosmos_framework.scripts.convert_model_to_dcp"\n'
                'CONVERTER_SHA256 = "' + ("0" * 64) + '"\n',
                encoding="utf-8",
            )

            # 4. Markdown with broken backticked dotted name + broken multiline python -c + valid ref
            doc = root / "docs" / "guide.md"
            doc.parent.mkdir(parents=True)
            doc.write_text(
                "Valid: `cosmos_framework.runtime.serialization.load_callable(x)`\n"
                "Broken dotted: `cosmos_framework.old_pkg.missing.fn`\n"
                "```bash\n"
                "python -c \\\n"
                '  "from cosmos_framework.old_pkg.missing import fn"\n'
                "```\n",
                encoding="utf-8",
            )

            findings = check_docs_and_imports.scan_repo(root)
            rules_and_targets = {(f.path, f.rule, f.target) for f in findings}

            self.assertIn(
                (".agents/skills/cookbooks/demo/proc.py", "broken-import", "cosmos_framework.missing.mod"),
                rules_and_targets,
            )
            self.assertFalse(any(f.path.endswith("dual.py") for f in findings))
            self.assertTrue(
                any(f.rule == "stale-converter-sha256" and f.path.endswith("prepare_nano_dcp.py") for f in findings)
            )
            self.assertIn(
                ("docs/guide.md", "broken-doc-dotted-ref", "cosmos_framework.old_pkg.missing.fn"),
                rules_and_targets,
            )
            self.assertIn(
                ("docs/guide.md", "broken-doc-code-import", "cosmos_framework.old_pkg.missing"),
                rules_and_targets,
            )

    def test_external_skills_scan_catches_broken_json_receipt_path_and_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fw = base / "fw"
            (fw / "cosmos_framework" / "datasets").mkdir(parents=True)
            (fw / "cosmos_framework" / "datasets" / "stats.json").write_text("{}", encoding="utf-8")

            ext = base / "cosmos_skills"
            (ext / "bimanual").mkdir(parents=True)
            (ext / "bimanual" / "receipt.json").write_text(
                json.dumps({"ok": "cosmos_framework/datasets/stats.json", "bad": "cosmos_framework/data/stats.json"}),
                encoding="utf-8",
            )
            (ext / "bimanual" / "helper.py").write_text(
                "from cosmos_framework.missing_mod import thing\n",
                encoding="utf-8",
            )

            findings = check_docs_and_imports.scan_external_skills(fw, ext)
            triples = {(f.path, f.rule, f.target) for f in findings}
            self.assertEqual(
                triples,
                {
                    ("external:bimanual/helper.py", "broken-import", "cosmos_framework.missing_mod"),
                    ("external:bimanual/receipt.json", "missing-doc-file-path", "cosmos_framework/data/stats.json"),
                },
            )

    def test_prepare_nano_dcp_converter_sha256_matches_current_forwarder(self) -> None:
        prep = REPO_ROOT / ".agents/skills/cosmos3-post-train-simulation-transfer/scripts/prepare_nano_dcp.py"
        conv = REPO_ROOT / "cosmos_framework/scripts/convert_model_to_dcp.py"
        text = prep.read_text(encoding="utf-8")
        actual = hashlib.sha256(conv.read_bytes()).hexdigest()
        self.assertIn(f'CONVERTER_SHA256 = "{actual}"', text)

    def test_failuregen_code_provenance_hashes_and_legacy_fallback_imports(self) -> None:
        skill_dir = REPO_ROOT / ".agents/skills/cosmos3-failuregen-yam-bimanual"
        prov = json.loads((skill_dir / "assets/failuregen/docs/code-provenance.json").read_text(encoding="utf-8"))
        for entry in prov["files"]:
            fp = skill_dir / entry["path"]
            self.assertTrue(fp.is_file(), f"Missing provenance file: {entry['path']}")
            actual = hashlib.sha256(fp.read_bytes()).hexdigest()
            self.assertEqual(actual, entry["sha256"], f"Stale SHA-256 for {entry['path']}")

        # Verify register_domain falls back cleanly when post-PR469 cosmos_framework.datasets is absent
        fake_cf = types.ModuleType("cosmos_framework")
        fake_data = types.ModuleType("cosmos_framework.data")
        fake_gen = types.ModuleType("cosmos_framework.data.generator")
        fake_act = types.ModuleType("cosmos_framework.data.generator.action")
        fake_utils = types.ModuleType("cosmos_framework.data.generator.action.utils")
        fake_dom = types.ModuleType("cosmos_framework.data.generator.action.utils.domain_utils")
        fake_dom.EMBODIMENT_TO_DOMAIN_ID = {"xdof_yam": 16}
        fake_dom.EMBODIMENT_TO_RAW_ACTION_DIM = {"xdof_yam": 20}

        src_root = str(skill_dir / "assets/failuregen/src")
        fake_failuregen = types.ModuleType("failuregen")
        fake_failuregen.__path__ = [str(skill_dir / "assets/failuregen/src/failuregen")]
        patched_modules = {
            "failuregen": fake_failuregen,
            "numpy": types.ModuleType("numpy"),
            "cosmos_framework": fake_cf,
            "cosmos_framework.datasets": None,
            "cosmos_framework.datasets.generator": None,
            "cosmos_framework.datasets.generator.action": None,
            "cosmos_framework.datasets.generator.action.utils": None,
            "cosmos_framework.datasets.generator.action.utils.domain_utils": None,
            "cosmos_framework.data": fake_data,
            "cosmos_framework.data.generator": fake_gen,
            "cosmos_framework.data.generator.action": fake_act,
            "cosmos_framework.data.generator.action.utils": fake_utils,
            "cosmos_framework.data.generator.action.utils.domain_utils": fake_dom,
        }
        sys.path.insert(0, src_root)
        try:
            with mock.patch.dict(sys.modules, patched_modules):
                sys.modules.pop("failuregen.yam_training", None)
                sys.modules.pop("failuregen.yam_training.contract", None)
                import failuregen.yam_training as yt

                yt.register_domain("eef")
                yt.register_domain("joint")
                self.assertEqual(fake_dom.EMBODIMENT_TO_DOMAIN_ID.get("yam_reel_joint_delta"), 32)
        finally:
            sys.path.remove(src_root)
            for mod_name in list(sys.modules):
                if mod_name == "failuregen" or mod_name.startswith("failuregen."):
                    sys.modules.pop(mod_name, None)

    def test_compat_shims_declare_expected_reexports_statically(self) -> None:
        unified_shim = REPO_ROOT / "cosmos_framework/model/generator/mot/unified_mot.py"
        tree = ast.parse(unified_shim.read_text(encoding="utf-8"))
        imported_names = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        for required in (
            "Nemotron3DenseVLMoTConfig",
            "Nemotron3DenseVLTextForCausalLM",
            "Qwen3MoTConfig",
            "Qwen3VLMoTConfig",
            "Qwen3VLMoeMoTConfig",
            "Qwen3VLTextForCausalLM",
            "PackedAttentionMoT",
            "MoTDecoderLayer",
        ):
            self.assertIn(required, imported_names)

        inf_shim = REPO_ROOT / "cosmos_framework/scripts/inference.py"
        inf_tree = ast.parse(inf_shim.read_text(encoding="utf-8"))
        inf_names = {
            alias.asname or alias.name
            for node in ast.walk(inf_tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        self.assertIn("InferenceArgs", inf_names)
        self.assertIn("main", inf_names)


if __name__ == "__main__":
    unittest.main()
