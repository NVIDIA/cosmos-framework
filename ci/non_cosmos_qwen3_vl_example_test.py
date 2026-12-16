# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check the public adapter validation launcher and documented resume paths without ML dependencies."""

import os
import subprocess
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cosmos_framework.posttrain.checkpoint.io import resolve_resume
from cosmos_framework.posttrain.utils.entry import out_dir

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/non_cosmos_qwen3_vl"


class NonCosmosQwen3VLExampleTest(unittest.TestCase):
    def test_launcher_uses_explicit_interpreter_and_collects_example(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            interpreter = root / "python with spaces"
            capture = root / "arguments"
            interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$PWD" "$PYTHONPATH" "$@" >> "$CHECK_CAPTURE"\n')
            interpreter.chmod(0o755)
            result = subprocess.run(
                ["bash", str(EXAMPLE / "validate_cpu.sh"), str(interpreter), "--collect-only", "-q"],
                cwd=root,
                env={**os.environ, "CHECK_CAPTURE": str(capture)},
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            arguments = capture.read_text().splitlines()
            self.assertEqual(arguments.count(str(ROOT)), 2)
            self.assertIn(("-o", "addopts="), pairwise(arguments))
            self.assertIn("examples/non_cosmos_qwen3_vl/validate_adapter.py", arguments)
            self.assertIn("--confcutdir=examples/non_cosmos_qwen3_vl", arguments)
            self.assertEqual(arguments[-2:], ["--collect-only", "-q"])
            self.assertTrue((EXAMPLE / "validate_adapter.py").is_file())
            self.assertIn("validate_cpu.sh", (EXAMPLE / "README.md").read_text())

    def test_launcher_stops_when_dependency_check_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            interpreter = Path(directory) / "wrong-python"
            interpreter.write_text("#!/bin/sh\nexit 42\n")
            interpreter.chmod(0o755)
            result = subprocess.run(["bash", str(EXAMPLE / "validate_cpu.sh"), str(interpreter)], check=False)
            self.assertEqual(result.returncode, 42)

    def test_public_output_paths_and_explicit_resume(self):
        guide = (EXAMPLE / "README.md").read_text()
        with patch.dict(os.environ, {}, clear=True), tempfile.TemporaryDirectory() as directory:
            for name, timestamp in (("resume-A", "20261216000001"), ("resume-B", "20261216000002")):
                config = SimpleNamespace(
                    job=SimpleNamespace(project="posttrain_sft", group="qwen3_vl_8b_robovqa", name=name),
                    rl=SimpleNamespace(run_ts=timestamp),
                )
                actual = out_dir(config)
                self.assertIn(actual, guide)
                self.assertIn(f"job.name={name}", guide)
                self.assertIn(f"rl.run_ts={timestamp}", guide)
            checkpoint = Path(directory) / "copied" / "iter_000010"
            checkpoint.mkdir(parents=True)
            fresh = str(Path(directory) / "branch-b" / "checkpoints")
            self.assertIsNone(resolve_resume("auto", fresh))
            self.assertEqual(resolve_resume(str(checkpoint), fresh), str(checkpoint))
            with self.assertRaises(FileNotFoundError):
                resolve_resume(str(checkpoint / "missing"), fresh)
        self.assertIn('"rl.resume=$COPIED_CHECKPOINT"', guide)


if __name__ == "__main__":
    unittest.main()
