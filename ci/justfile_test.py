# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Check recipe environment propagation without syncing the training environment."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class JustfileTest(unittest.TestCase):
    def test_recipes_inherit_library_path(self):
        justfile = (Path(__file__).resolve().parents[1] / "justfile").read_text()
        # Every recipe inherits this path, including when just is absent in CI.
        self.assertNotRegex(justfile, r"(?m)^\s*(?:export\s+)?LD_LIBRARY_PATH\s*(?::=|=)")
        self.assertNotRegex(justfile, r"(?m)^\s*unset\s+LD_LIBRARY_PATH\b")

    def test_run_preserves_library_path(self):
        just = shutil.which("just")
        if just is None:
            self.skipTest("just is required for the live recipe environment check")

        with tempfile.TemporaryDirectory() as directory:
            # Replace uv so both recipe steps run without installing dependencies.
            uv = Path(directory) / "uv"
            uv.write_text('#!/bin/sh\n[ "$1" = sync ] && exit 0\nshift 2\nexec "$@"\n')
            uv.chmod(0o755)
            for library_path in (None, "", "/opt/cuda-compat/lib:/opt/platform/lib"):
                with self.subTest(library_path=library_path):
                    env = os.environ.copy()
                    env["PATH"] = f"{directory}{os.pathsep}{env['PATH']}"
                    env.pop("LD_LIBRARY_PATH", None)
                    if library_path is not None:
                        env["LD_LIBRARY_PATH"] = library_path

                    result = subprocess.run(
                        [
                            just,
                            "--justfile",
                            str(Path(__file__).resolve().parents[1] / "justfile"),
                            "--no-dotenv",
                            "run",
                            shlex.quote(sys.executable),
                            "-c",
                            shlex.quote('import json, os; print(json.dumps(os.environ.get("LD_LIBRARY_PATH")))'),
                        ],
                        env=env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )

                    self.assertEqual(json.loads(result.stdout), library_path)


if __name__ == "__main__":
    unittest.main()
