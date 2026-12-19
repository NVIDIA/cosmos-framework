# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise published setup instructions and the DROID launcher before allocating GPUs."""

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents/skills"


def guide(name):
    return (SKILLS / name / "SKILL.md").read_text()


class SkillCommandsTest(unittest.TestCase):
    def test_droid_cookbook_starts_torchrun_only_with_packaged_config(self):
        script = SKILLS / "cosmos3-post-train-action/references/finetune/launch_sft_action_fd_droid_posttrain.sh"
        config = Path("cosmos_framework/model/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for split in ("success", "failure"):
                meta = work / split / "meta"
                meta.mkdir(parents=True)
                (meta / "info.json").write_text("{}")
            (work / "vae").touch()
            torchrun = work / "torchrun"
            torchrun.write_text('#!/bin/sh\necho "$@" > "$OUTPUT_ROOT/args"\n')
            torchrun.chmod(0o755)
            env = dict(
                PATH=f"{work}:{os.defpath}",
                DATASET_PATH=tmp,
                BASE_CHECKPOINT_PATH=tmp,
                WAN_VAE_PATH=str(work / "vae"),
                OUTPUT_ROOT=tmp,
                COSMOS_FRAMEWORK_ROOT=tmp,
            )

            def launch():
                return subprocess.run(
                    ["bash", str(script)], cwd=tmp, env=env, capture_output=True, text=True, timeout=15
                )

            missing = launch()
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("cannot resolve cosmos-framework model configs", missing.stderr)
            self.assertFalse((work / "args").exists())
            (work / config).parent.mkdir(parents=True)
            shutil.copyfile(ROOT / config, work / config)
            (work / "examples").mkdir()
            shutil.copyfile(ROOT / "examples/_sft_launcher_common.sh", work / "examples/_sft_launcher_common.sh")
            # Keep this launcher test independent of the GPU training environment.
            (work / "python").symlink_to(sys.executable)
            job_config = work / "cosmos_framework/configs/core/config.py"
            job_config.parent.mkdir(parents=True)
            job_config.write_text("class JobConfig:\n    path_local = '/other/output'\n")
            conflict = launch()
            self.assertNotEqual(conflict.returncode, 0)
            self.assertIn("Conflicting trainer output", conflict.stdout + conflict.stderr)
            self.assertFalse((work / "args").exists())
            job_config.write_text("import os\nclass JobConfig:\n    path_local = os.environ['OUTPUT_ROOT']\n")
            result = launch()
            self.assertEqual(result.returncode, 0, result.stderr)
            args = (work / "args").read_text()
            self.assertIn("-m cosmos_framework.scripts.train", args)
            self.assertIn("action_fd_droid_posttrain.toml", args)

    def test_token_diagnostic_only_reports_presence(self):
        setup = guide("cosmos3-setup")
        line = next(line for line in setup.splitlines() if "HUGGING_FACE_HUB_TOKEN" in line and "HF_TOKEN" in line)
        command = line.split("`")[-2]
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            result = subprocess.run(
                ["bash", "-c", command],
                capture_output=True,
                text=True,
                env={"PATH": os.defpath, key: "synthetic-secret"},
                timeout=10,
            )
            self.assertNotIn("synthetic-secret", result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0)
            self.assertIn(key + " is set", result.stdout)

    def test_documented_config_locations_and_defaults(self):
        nav = guide("cosmos3-codebase-nav")
        for doc in (nav, guide("cosmos-framework-docs")):
            self.assertNotIn("cosmos_framework/inference/args.py", doc)
            self.assertIn("inference/preprocessing/omni_requests.py", doc)
        for mode in ("text2image", "text2video", "image2video"):
            path = f"cosmos_framework/defaults/{mode}/sample_args.json"
            row = next(line for line in nav.splitlines() if path in line)
            for key in ("guidance", "shift", "num_frames"):
                self.assertIn(f"{key}={json.loads((ROOT / path).read_text())[key]}", row)
        self.assertIn("[job].experiment", nav)
        recipes = list((ROOT / "examples/toml/sft_config").glob("*.toml"))
        self.assertTrue(recipes)
        for recipe in recipes:
            self.assertTrue(tomllib.loads(recipe.read_text())["job"]["experiment"])
        for label in ("Models", "Modes"):
            self.assertIn("docs/inference.md` § " + label, guide("cosmos3-inference"))
            self.assertIn("\n## " + label + "\n", (ROOT / "docs/inference.md").read_text())

    def test_setup_keeps_library_paths_and_uses_installed_version(self):
        training = guide("cosmos3-post-training")
        self.assertNotIn("export LD_LIBRARY_PATH=", training)
        self.assertNotIn("${ENV:", training)
        self.assertIn("oc.env", training)
        self.assertIn("launch-time", training)
        diagnostics = guide("cosmos3-env-troubleshoot")
        self.assertNotIn("cosmos_framework.__version__", diagnostics)
        self.assertIn("importlib.metadata", diagnostics)

    def test_packaged_failuregen_provenance_and_pinned_init_api(self):
        root = SKILLS / "cosmos3-failuregen-yam-bimanual"
        manifest = json.loads((root / "assets/failuregen/docs/code-provenance.json").read_text())
        files = {row["path"]: row["sha256"] for row in manifest["files"]}
        self.assertTrue(files)
        for path, expected in files.items():
            self.assertEqual(hashlib.sha256((root / path).read_bytes()).hexdigest(), expected, path)
        for name in ("cli.py", "yam_training/convert.py"):
            path = "assets/failuregen/src/failuregen/" + name
            self.assertIn(path, files)
            calls = [
                node
                for node in ast.walk(ast.parse((root / path).read_text()))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "init_script"
            ]
            self.assertTrue(calls)
            for call in calls:
                self.assertNotIn("cli", [arg.arg for arg in call.keywords], "The pinned Framework predates cli=")

    def test_audio_inference_can_install_its_reader_without_training_extras(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertTrue(any(re.match(r"^soundfile(?:$|[<>=!~\s;])", dep, re.I) for dep in project["dependencies"]))

    def test_external_scan_reads_multiline_imports_without_running_examples(self):
        sys.path.insert(0, str(ROOT / "ci"))
        self.addCleanup(sys.path.pop, 0)
        from skill_imports import framework_references

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = root / "cosmos3-inference-example"
            recipe.mkdir()
            (recipe / "example.md").write_text(
                "    from cosmos_framework.api import (\n        Item as I,\n        Config,\n    )\n"
                "import cosmos_framework, unrelated; raise RuntimeError()\n"
            )
            refs = list(framework_references(root))
            self.assertEqual(
                [x[1:] for x in refs], [("cosmos_framework.api", ["Item", "Config"]), ("cosmos_framework", [])]
            )
