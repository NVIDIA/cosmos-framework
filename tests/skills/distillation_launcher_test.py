# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COOKBOOK = ROOT / ".agents/skills/cookbooks/cosmos3/generator/audiovisual/distill"


class DistillationLauncherTest(unittest.TestCase):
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
                    ["bash", str(COOKBOOK / f"launch_distillation_{mode}.sh")], env=env, text=True
                )
                commands = [shlex.split(line) for line in output.splitlines() if line.startswith("+ ")]
                phases = [cmd[cmd.index("-m") + 1 :] for cmd in commands if "torchrun" in cmd]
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
