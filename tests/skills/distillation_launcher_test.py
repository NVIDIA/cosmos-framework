# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import os
import shlex
import shutil
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / ".agents/skills/cosmos3-distillation-generation/references/distill"


class DistillationLauncherTest(unittest.TestCase):
    def test_reject_changed_job_before_download(self):
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory) / "recipes"
            shutil.copytree(RECIPES, recipes)
            recipe = recipes / "toml/distillation_i2v.toml"
            recipe.write_text(recipe.read_text().replace('group = "distillation"', 'group = "other"'))
            env = dict(
                os.environ,
                DISTILL_ROOT=directory,
                COSMOS_FRAMEWORK_ROOT=str(ROOT),
                NODE_RANK="0",
                MASTER_ADDR="localhost",
                MASTER_PORT="29500",
                NNODES="8",
                NPROC_PER_NODE="4",
                DRY_RUN="0",
                PYTHON_BIN=sys.executable,
                UVX_BIN="false",
                TORCHRUN_BIN="false",
            )
            result = subprocess.run(
                ["bash", str(recipes / "launch_distillation_i2v.sh")],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("original mode and job identity", result.stderr)
            self.assertFalse((Path(directory) / "data").exists())

    def test_protect_existing_run(self):
        for location in (
            "outputs/train/cosmos3/distillation/cosmos3_super_i2v_dmd2_smoke",
            "outputs/invocations/i2v/cosmos3_super_i2v_dmd2_smoke",
            "configs/distillation_i2v.yaml",
        ):
            with self.subTest(location=location), tempfile.TemporaryDirectory() as directory:
                saved = Path(directory) / location
                saved.parent.mkdir(parents=True)
                saved.write_text("previous run")
                env = dict(
                    os.environ,
                    DISTILL_ROOT=directory,
                    NODE_RANK="0",
                    MASTER_ADDR="localhost",
                    MASTER_PORT="29500",
                    NNODES="8",
                    NPROC_PER_NODE="4",
                    DRY_RUN="0",
                    PYTHON_BIN="false",
                    UVX_BIN="false",
                    TORCHRUN_BIN="false",
                )
                result = subprocess.run(
                    ["bash", str(RECIPES / "launch_distillation_i2v.sh")],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Refusing to overwrite", result.stderr)
                self.assertEqual(saved.read_text(), "previous run")

    def test_yaml_training_phases(self):
        for mode in ("t2i", "i2v"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                env = {
                    **os.environ,
                    "DISTILL_ROOT": directory,
                    "DRY_RUN": "1",
                    "MASTER_ADDR": "localhost",
                    "MASTER_PORT": "29500",
                    "NODE_RANK": "0",
                    "NNODES": "8",
                    "NPROC_PER_NODE": "4",
                    "TORCHRUN_BIN": "torchrun",
                }
                output = subprocess.check_output(
                    ["bash", str(RECIPES / f"launch_distillation_{mode}.sh")], env=env, text=True
                )
                commands = [shlex.split(line) for line in output.splitlines() if line.startswith("+ ")]
                phases = [cmd[cmd.index("-m") + 1 :] for cmd in commands if "--torchrun" in cmd]
                common = [
                    "cosmos_framework.scripts.training.train_yaml",
                    "-o",
                    str(root / "outputs/invocations" / mode),
                    "--config-file",
                    str(root / "configs" / f"distillation_{mode}.yaml"),
                ]
                self.assertEqual(
                    phases,
                    [
                        [*common, "--no-resume", "--config-overrides", "trainer.max_iter=5"],
                        [*common, "--resume", "--config-overrides", "trainer.max_iter=6"],
                    ],
                )


if __name__ == "__main__":
    unittest.main()
