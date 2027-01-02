# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for check_docs_and_imports, skill provenance pins, and layout-migration compatibility shims."""

from __future__ import annotations

import ast
import hashlib
import json
import runpy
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
    def test_type_checking_guards_only_skip_type_only_imports(self) -> None:
        cases = [
            ("if TYPE_CHECKING:\n    pass\nelse:\n    ", True),
            ("if not TYPE_CHECKING:\n    ", True),
            ("if typing.TYPE_CHECKING:\n    ", False),
            ("if not typing.TYPE_CHECKING:\n    pass\nelse:\n    ", False),
            ("if TYPE_CHECKING or enabled:\n    ", True),
            ("if TYPE_CHECKING and enabled:\n    pass\nelse:\n    ", True),
            ("if ENABLE_TYPE_CHECKING:\n    ", True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for guard, runtime in cases:
                with self.subTest(guard=guard):
                    source = guard + "import cosmos_framework.absent, wandb\n"
                    broken = check_docs_and_imports._broken_imports_in_source(root, source)
                    self.assertEqual(broken, ["cosmos_framework.absent"] if runtime else [])
                    imports, wandb = check_docs_and_imports._collect_top_level_imports(("demo.py",), source)
                    self.assertEqual(wandb, runtime)
                    self.assertEqual("cosmos_framework.absent" in imports, runtime)

    def test_lazy_exports_do_not_mask_removed_config_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "cosmos_framework/utils"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text(
                'def __getattr__(name):\n    if name == "log":\n        return object()\n    raise AttributeError(name)\n',
                encoding="utf-8",
            )
            (pkg / "dynamic.py").write_text("def __getattr__(key):\n    return globals()[key]\n", encoding="utf-8")
            doc = root / "docs/sft_config.md"
            doc.parent.mkdir()
            doc.write_text("Calls `cosmos_framework.utils.config.load_config(path, overrides)`", encoding="utf-8")
            test = root / "cosmos_framework/config_test.py"
            test.write_text(
                "from cosmos_framework.utils import log, config_helper\n"
                "from cosmos_framework.utils.dynamic import plugin\n",
                encoding="utf-8",
            )
            self.assertEqual(
                [finding.target for finding in check_docs_and_imports.scan_repo(root)],
                ["cosmos_framework.utils.config_helper", "cosmos_framework.utils.config.load_config"],
            )

    def test_examples_check_docstrings_but_ignore_arbitrary_strings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            example = root / "examples/integration/demo.py"
            example.parent.mkdir(parents=True)
            example.write_text(
                '"""See `cosmos_framework/data/generator/sequence_packing.py`."""\n'
                'def train():\n    """Use `cosmos_framework.utils.generator.parallelism.ParallelDims`."""\n'
                '    return "cosmos_framework/other.py"\n',
                encoding="utf-8",
            )
            self.assertEqual(
                [finding.target for finding in check_docs_and_imports.scan_repo(root)],
                [
                    "cosmos_framework.utils.generator.parallelism.ParallelDims",
                    "cosmos_framework/data/generator/sequence_packing.py",
                ],
            )

    def test_posttrain_configs_check_imported_trainer_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "cosmos_framework"
            trainer = pkg / "trainer"
            trainer.mkdir(parents=True)
            (trainer / "__init__.py").write_text("", encoding="utf-8")
            (trainer / "trainer.py").write_text("class Trainer: pass\n", encoding="utf-8")
            config = pkg / "posttrain/config/config.py"
            config.parent.mkdir(parents=True)
            config.write_text("from cosmos_framework.trainer import ImaginaireTrainer as Trainer\n", encoding="utf-8")
            self.assertEqual(
                [finding.target for finding in check_docs_and_imports.scan_repo(root)],
                ["cosmos_framework.trainer.ImaginaireTrainer"],
            )
            config.write_text("from cosmos_framework.trainer.trainer import Trainer\n", encoding="utf-8")
            self.assertEqual(check_docs_and_imports.scan_repo(root), [])

    def test_star_reexports_reject_missing_and_local_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "cosmos_framework"
            pkg.mkdir()
            (pkg / "source.py").write_text(
                "class Available: pass\ndef f():\n    local = 1\nclass Hidden: pass\n__all__ = ['Available', 'f']\n",
                encoding="utf-8",
            )
            (pkg / "shim.py").write_text("from .source import *\n", encoding="utf-8")
            check = check_docs_and_imports._make_symbol_checker(root)
            self.assertTrue(check("cosmos_framework.shim", "Available"))
            self.assertFalse(check("cosmos_framework.shim", "Missing"))
            self.assertFalse(check("cosmos_framework.shim", "Hidden"))
            self.assertFalse(check("cosmos_framework.source", "local"))
            targets = json.dumps(
                [
                    {"_target_": "cosmos_framework.shim.Available"},
                    {"_target_": "cosmos_framework.shim.Missing.from_json_file"},
                ]
            )
            findings = check_docs_and_imports._scan_doc_or_script_text(root, "targets.json", ".json", targets, check)
            self.assertEqual([f.target for f in findings], ["cosmos_framework.shim.Missing.from_json_file"])

    def test_external_scan_requires_inputs_and_expires_changed_exceptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skills = root / "skills"
            with self.assertRaisesRegex(ValueError, "No supported external skill files"):
                check_docs_and_imports.scan_external_skills(root, skills)
            skills.mkdir()
            (skills / "readme.txt").write_text("no recipes", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No supported external skill files"):
                check_docs_and_imports.scan_external_skills(root, skills)
            doc = skills / "guide.md"
            doc.write_text("`cosmos_framework.old_pkg.missing`", encoding="utf-8")
            (finding,) = check_docs_and_imports.scan_external_skills(root, skills)
            original = check_docs_and_imports._finding_key(finding, skills)
            doc.write_text("Edited: `cosmos_framework.old_pkg.missing`", encoding="utf-8")
            self.assertNotEqual(check_docs_and_imports._finding_key(finding, skills), original)

    def test_exported_lidar_paths_work_from_a_shallow_checkout(self) -> None:
        source = REPO_ROOT / "cosmos_framework/runtime/io/tokenizer/lidar_paths.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            shallow = root / source.relative_to(REPO_ROOT)
            shallow.parent.mkdir(parents=True)
            shallow.write_bytes(source.read_bytes())
            asset = root / "test-credential-path.txt"
            asset.touch()
            sys.path.insert(0, str(REPO_ROOT))
            try:
                module = runpy.run_path(str(shallow))
            finally:
                sys.path.remove(str(REPO_ROOT))
            self.assertEqual(module["_REPO_ROOT"], root)
            with mock.patch.dict("os.environ", {"LIDAR_TOKENIZER_CREDENTIAL_PATH": ""}):
                self.assertEqual(module["resolve_credential_path"](asset.name), str(asset))

    def test_claude_skills_and_package_docs_are_scanned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                ".claude/skills/run/SKILL.md": "python -m cosmos_framework.absent_cli",
                ".claude/skills/run/demo.py": "from cosmos_framework.absent_lib import run",
                "cosmos_framework/docs/data.md": "See `cosmos_framework/io/missing.py`",
                "packages/demo/README.md": "See `cosmos_framework/io/missing.py`",
                "cosmos_framework/tools/export/README.md": "python -m cosmos_framework.old_export",
                "cookbooks/demo/run.sh": "python -m cosmos_framework.missing_book",
            }
            for path, text in files.items():
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8")
            self.assertEqual({f.path for f in check_docs_and_imports.scan_repo(root)}, set(files))

    def test_skill_links_and_claude_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "docs/start.md"
            doc.parent.mkdir()
            doc.write_text("[Guide](../.claude/skills/demo/SKILL.md#start)", encoding="utf-8")
            skill = root / ".agents/skills/demo/SKILL.md"
            skill.parent.mkdir(parents=True)
            skill.write_text("[Script](run.py)", encoding="utf-8")
            mirror = root / ".claude/skills"
            mirror.parent.mkdir()
            mirror.symlink_to("../.agents/skills")
            self.assertEqual([f.target for f in check_docs_and_imports.scan_repo(root)], ["run.py"])
            (skill.parent / "run.py").touch()
            self.assertEqual(check_docs_and_imports.scan_repo(root), [])
            mirror.unlink()
            mirror.symlink_to("../missing")
            self.assertEqual(
                {f.rule for f in check_docs_and_imports.scan_repo(root)}, {"broken-skill-mirror", "missing-skill-link"}
            )

    def test_declared_claude_mirror_requires_a_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "AGENTS.md").write_text("[Skills](./.claude/skills)", encoding="utf-8")
            mirror = root / ".claude/skills"
            mirror.parent.mkdir()
            self.assertEqual([f.rule for f in check_docs_and_imports.scan_repo(root)], ["broken-skill-mirror"])
            mirror.write_text("../.agents/skills", encoding="utf-8")
            self.assertEqual([f.rule for f in check_docs_and_imports.scan_repo(root)], ["broken-skill-mirror"])
            mirror.unlink()
            mirror.mkdir()
            (mirror / "SKILL.md").write_text("Agent setup", encoding="utf-8")
            self.assertEqual(check_docs_and_imports.scan_repo(root), [])

    def test_distillation_launchers_check_quoted_modules_and_distinct_parser_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "cosmos_framework/scripts"
            (scripts / "training").mkdir(parents=True)
            (scripts / "training/train_yaml.py").write_text(
                'class Args:\n    output_dir: Annotated[str, tyro.conf.arg(aliases=("-o",))]\n'
                "    config_file: str\n    resume: bool = True\n",
                encoding="utf-8",
            )
            (scripts / "export_vlm_dcp.py").write_text(
                'parser.add_argument("--output-dir")\nparser.add_argument("--checkpoint-path")\n',
                encoding="utf-8",
            )
            script = root / ".agents/skills/cookbooks/example/common.sh"
            script.parent.mkdir(parents=True)
            script.write_text(
                'run_command "${TORCHRUN_BIN}" \\\n  "--nnodes=${NNODES}" -m "cosmos_framework.scripts.training.train_yaml" '
                "-o out --config-file x.yaml --no-resume --sft-toml=x\n"
                '"${PYTHON_BIN}" -m cosmos_framework.scripts.export_vlm_dcp --checkpoint-path dir --output-dir out -o typo\n'
                "python -m torch.distributed.run --nproc-per-node 2 --module 'cosmos_framework.scripts.missing'\n"
                '"${PYTHON_BIN}" -m "cosmos_framework.bad_python"\n'
                '"${TORCHRUN_BIN}" --standalone -m cosmos_framework.bad_torchrun\n',
                encoding="utf-8",
            )
            self.assertEqual(
                {f.target for f in check_docs_and_imports.scan_repo(root)},
                {
                    "cosmos_framework.scripts.training.train_yaml --sft-toml",
                    "cosmos_framework.scripts.export_vlm_dcp -o",
                    "cosmos_framework.scripts.missing",
                    "cosmos_framework.bad_python",
                    "cosmos_framework.bad_torchrun",
                },
            )

    def test_diffusers_selector_cannot_bypass_a_missing_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            check = check_docs_and_imports._make_cli_checker(Path(tmp))
            self.assertEqual(
                check("cosmos_framework.inference", "--backend diffusers --height 512"),
                {"--backend", "--height"},
            )

    def test_inference_flags_follow_the_leading_backend_selector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inference = root / "cosmos_framework/inference"
            inference.mkdir(parents=True)
            (inference / "__main__.py").touch()
            (inference / "runner.py").write_text("class InferenceArgs:\n    native_only: bool", encoding="utf-8")
            (inference / "diffusers.py").write_text(
                'parser.add_argument("--backend")\n'
                'parser.add_argument("--guidance-scale")\n'
                'parser.add_argument("--future-option", "-f")\n',
                encoding="utf-8",
            )
            (root / "README.md").write_text(
                "python -m cosmos_framework.inference --backend diffusers \\\n"
                "  --guidance-scale 4 --future-option x && echo --ignored\n"
                "python -m cosmos_framework.inference --backend=diffusers -f x --guidance-scale=4\n"
                "python -m cosmos_framework.inference --native_only\n",
                encoding="utf-8",
            )
            self.assertEqual(list(check_docs_and_imports.scan_repo(root)), [])
            check = check_docs_and_imports._make_cli_checker(root)
            module = "cosmos_framework.inference"
            self.assertEqual(
                check(module, "--backend diffusers --guidance_scale 4 --native-only --typo -- --ignored"),
                {"--guidance_scale", "--native-only", "--typo"},
            )
            self.assertEqual(check(module, "--guidance-scale 4"), {"--guidance-scale"})
            self.assertEqual(check(module, "--native-only --backend=diffusers -f x"), {"--backend", "-f"})
            self.assertEqual(check(module, "--backend typo -f x"), {"--backend", "-f"})
            self.assertEqual(
                check("cosmos_framework.scripts.inference", "--backend diffusers -f x"), {"--backend", "-f"}
            )
            self.assertEqual(check(module, "--backend=diffusers --bad 'unfinished"), {"--bad"})

    def test_cli_flags_follow_declared_training_and_inference_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                "scripts/train.py": 'p.add_argument("--sft-toml")',
                "scripts/inference.py": "",
                "inference/__main__.py": "",
                "inference/runner.py": "class InferenceArgs:\n    resume: bool = False",
                "inference/preprocessing/omni_requests.py": "class OmniSampleOverrides(SampleOverrides): pass",
                "inference/preprocessing/requests.py": "class SampleOverrides:\n    num_steps: int",
                "scripts/eval.py": "class EvalArgs:\n    predictions_dir: Path",
                "inference/preprocessing/dataset_requests.py": "class DatasetArgs:\n    model_mode: str",
            }
            for name, text in files.items():
                path = root / "cosmos_framework" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            doc = root / "README.md"
            doc.write_text(
                "torchrun --module cosmos_framework.scripts.train --sft-toml=a --bad-train -- --override\n"
                "python3.13 -u -m cosmos_framework.scripts.inference --resume --num-steps 2 --bad-mode\n"
                "python -m cosmos_framework.scripts.eval --predictions-dir p --dataset.model-mode vision --bad-dir\n"
                "python -m cosmos_framework.inference --no-resume --num-steps=1\n"
                "python -m cosmos_framework.scripts.<name>\n"
                "python -m cosmos_framework.scripts\n",
                encoding="utf-8",
            )
            self.assertEqual(
                {f.target for f in check_docs_and_imports.scan_repo(root)},
                {
                    "cosmos_framework.scripts.train --bad-train",
                    "cosmos_framework.scripts.inference --bad-mode",
                    "cosmos_framework.scripts.eval --bad-dir",
                    "cosmos_framework.scripts",
                },
            )

    def test_multiline_module_commands_and_removed_export_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "cosmos_framework/scripts"
            scripts.mkdir(parents=True)
            (scripts / "export_model.py").touch()
            module = "cosmos_framework.scripts.export_model"
            continuation = " " + chr(92) + "\n  "
            (root / "AGENTS.md").write_text(
                f"`python -m {module} --src <dcp> --dst <hf>`\n"
                f"python3{continuation}-m cosmos_framework.missing_py\n"
                f"torchrun --nproc-per-node=2{continuation}-m{continuation}cosmos_framework.missing_dist\n",
                encoding="utf-8",
            )
            self.assertEqual(
                {(f.rule, f.target) for f in check_docs_and_imports.scan_repo(root)},
                {
                    ("missing-doc-module-cli", "cosmos_framework.missing_py"),
                    ("missing-doc-module-cli", "cosmos_framework.missing_dist"),
                    ("invalid-doc-cli-flag", f"{module} --src"),
                    ("invalid-doc-cli-flag", f"{module} --dst"),
                },
            )
            (root / "AGENTS.md").write_text(
                f"torchrun --standalone{continuation}-m {module}{continuation}--src=x --dst=y\n",
                encoding="utf-8",
            )
            self.assertEqual(
                {f.target for f in check_docs_and_imports.scan_repo(root)}, {f"{module} --src", f"{module} --dst"}
            )

    def test_export_flags_are_scoped_to_the_current_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "cosmos_framework/scripts"
            scripts.mkdir(parents=True)
            (scripts / "export_model.py").touch()
            impl = root / "cosmos_framework/tools/export/export_model.py"
            impl.parent.mkdir(parents=True)
            impl.write_text(
                "class Args:\n    checkpoint_path: str\n    config_file: str\n"
                '    output_dir: Annotated[str, tyro.conf.arg(aliases=("-o",))]\n',
                encoding="utf-8",
            )
            (scripts / "copy.py").touch()
            export = "python -m cosmos_framework.scripts.export_model"
            (root / "README.md").write_text(
                f"{export} --checkpoint-path dcp --config-file config.yaml -o model\n"
                f"{export} --help # migrate --src and --dst\n"
                f"`{export}` does not support `--src` or `--dst`.\n"
                f"{export} --help && python -m cosmos_framework.scripts.copy --src one --dst two\n",
                encoding="utf-8",
            )
            self.assertEqual(check_docs_and_imports.scan_repo(root), [])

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

    def test_prepare_nano_dcp_pins_both_the_forwarder_and_implementation(self) -> None:
        prep = REPO_ROOT / ".agents/skills/cosmos3-post-train-simulation-transfer/scripts/prepare_nano_dcp.py"
        text = prep.read_text(encoding="utf-8")
        for prefix, module in (("CONVERTER", "scripts"), ("CONVERTER_IMPL", "tools.export")):
            with self.subTest(module=module):
                path = f"cosmos_framework.{module}.convert_model_to_dcp"
                self.assertIn(f'{prefix}_MODULE = "{path}"', text)
                actual = hashlib.sha256((REPO_ROOT / (path.replace(".", "/") + ".py")).read_bytes()).hexdigest()
                self.assertIn(f'{prefix}_SHA256 = "{actual}"', text)
                broken = text.replace(actual, "0" * 64)
                findings = check_docs_and_imports._converter_findings(REPO_ROOT, str(prep), broken)
                self.assertEqual(len(findings), 1)
                self.assertIn(path, findings[0].target)

    def test_failuregen_code_provenance_hashes_and_legacy_fallback_imports(self) -> None:
        skill_dir = REPO_ROOT / ".agents/skills/cosmos3-failuregen-yam-bimanual"
        prov = json.loads((skill_dir / "assets/failuregen/docs/code-provenance.json").read_text(encoding="utf-8"))
        for entry in prov["files"]:
            fp = skill_dir / entry["path"]
            self.assertTrue(fp.is_file(), f"Missing provenance file: {entry['path']}")
            actual = hashlib.sha256(fp.read_bytes()).hexdigest()
            self.assertEqual(actual, entry["sha256"], f"Stale SHA-256 for {entry['path']}")

        # The YAM skill pins a checkout predating datasets and model.common.
        fake_cf = types.ModuleType("cosmos_framework")
        fake_data = types.ModuleType("cosmos_framework.data")
        fake_gen = types.ModuleType("cosmos_framework.data.generator")
        fake_act = types.ModuleType("cosmos_framework.data.generator.action")
        fake_utils = types.ModuleType("cosmos_framework.data.generator.action.utils")
        fake_dom = types.ModuleType("cosmos_framework.data.generator.action.utils.domain_utils")
        fake_dom.EMBODIMENT_TO_DOMAIN_ID = {"xdof_yam": 16}
        fake_dom.EMBODIMENT_TO_RAW_ACTION_DIM = {"xdof_yam": 20}
        transforms = types.SimpleNamespace(ActionTransformPipeline=object())
        legacy_linear = types.SimpleNamespace(DomainAwareLinear=types.SimpleNamespace)

        src_root = str(skill_dir / "assets/failuregen/src")
        fake_failuregen = types.ModuleType("failuregen")
        fake_failuregen.__path__ = [str(skill_dir / "assets/failuregen/src/failuregen")]
        patched_modules = {
            "failuregen": fake_failuregen,
            "numpy": types.ModuleType("numpy"),
            "torch": types.SimpleNamespace(nn=types.SimpleNamespace(Module=object)),
            "torch.utils.data": types.SimpleNamespace(IterableDataset=object, get_worker_info=mock.Mock()),
            "cosmos_framework": fake_cf,
            "cosmos_framework.datasets": None,
            "cosmos_framework.datasets.generator": None,
            "cosmos_framework.datasets.generator.action": None,
            "cosmos_framework.datasets.generator.action.utils": None,
            "cosmos_framework.datasets.generator.action.utils.domain_utils": None,
            "cosmos_framework.datasets.generator.action.utils.transforms": None,
            "cosmos_framework.model.common.domain_aware_linear": None,
            "cosmos_framework.model.generator.mot.domain_aware_linear": legacy_linear,
            "cosmos_framework.data": fake_data,
            "cosmos_framework.data.generator": fake_gen,
            "cosmos_framework.data.generator.action": fake_act,
            "cosmos_framework.data.generator.action.utils": fake_utils,
            "cosmos_framework.data.generator.action.utils.domain_utils": fake_dom,
            "cosmos_framework.data.generator.action.utils.transforms": transforms,
        }
        sys.path.insert(0, src_root)
        try:
            with mock.patch.dict(sys.modules, patched_modules):
                sys.modules.pop("failuregen.yam_training", None)
                sys.modules.pop("failuregen.yam_training.contract", None)
                sys.modules.pop("failuregen.yam_training.dataset", None)
                sys.modules.pop("failuregen.yam_training.expand", None)
                import failuregen.yam_training as yt
                from failuregen.yam_training import dataset, expand

                yt.register_domain("eef")
                yt.register_domain("joint")
                self.assertEqual(fake_dom.EMBODIMENT_TO_DOMAIN_ID.get("yam_reel_joint_delta"), 32)
                self.assertIs(dataset.ActionTransformPipeline, transforms.ActionTransformPipeline)
                # The projector type check runs after the lazy import and before accessing any tensors.
                layer = legacy_linear.DomainAwareLinear(num_domains=16)
                net = types.SimpleNamespace(action2llm=layer, llm2action=layer)
                with self.assertRaisesRegex(ValueError, "Expansion must append rows after all 16 existing domains"):
                    expand.expand_action_domains(net, new_count=16)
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
