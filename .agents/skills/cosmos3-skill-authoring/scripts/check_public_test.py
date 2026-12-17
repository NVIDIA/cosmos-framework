# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise the publication checker with synthetic files in a disposable Git repository."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECK = Path(__file__).with_name("check_public.py").resolve()
PRIVATE = "fixture-" + "private"
HOST = "https://example." + "internal"
TOKEN = "SYNTHETIC_" + "VALUE_123456789"


class CheckPublicTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = {"HOME": temp.name, "PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1"}
        self.run_command("git", "init", "-q")

    def run_command(self, *args, code=0):
        result = subprocess.run(args, cwd=self.root, env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def check(self, *args, code=0):
        output = self.run_command(sys.executable, CHECK, *args, code=code)
        for value in (PRIVATE, HOST, TOKEN):
            self.assertNotIn(value, output)
        return output

    def test_index_is_authoritative_in_both_directions(self):
        path = self.root / "sample name.md"
        path.write_text("sample\npassword=" + TOKEN)
        self.run_command("git", "add", "--", path.name)
        path.write_text("public")
        self.assertIn("credential at line 2", self.check("--staged", code=1))
        self.run_command("git", "add", "--", path.name)
        path.write_text(HOST)
        self.check("--staged")
        self.assertIn("internal location", self.check(path.name, code=1))

    def test_index_only_includes_requested_changes_and_checks_names(self):
        for name in ("ok.md", PRIVATE + ".md"):
            (self.root / name).write_text("ok")
        self.run_command("git", "add", ".")
        self.check("--staged", "ok.md")
        self.assertIn("in filename", self.check("--staged", code=1))
        self.run_command("git", "rm", "-q", "-f", PRIVATE + ".md")
        self.check("--staged")

    def test_escaped_notebook_output_metadata_and_attachment(self):
        book = {"metadata": {"origin": PRIVATE}, "cells": [{"outputs": [{"text": HOST}], "attachments": {}}]}
        path = self.root / "example.ipynb"
        path.write_text(json.dumps(book).replace(".", "\\u002e").replace("-", "\\u002d"))
        self.run_command("git", "add", ".")
        result = self.check("--staged", code=1)
        self.assertIn("notebook outputs", result)
        self.assertIn("non-public source", result)
        self.assertIn("internal location", result)
        path.write_text(json.dumps({"cells": [{"attachments": {"photo": "fixture"}}]}))
        self.assertIn("review", self.check(path.name))

    def test_review_artifacts_and_do_not_follow_symlinks(self):
        (self.root / "assets").mkdir()
        (self.root / "assets" / "file.bin").write_bytes(b"\0binary")
        (self.root / "other").write_text(HOST)
        (self.root / "assets" / "link").symlink_to("../other")
        self.assertIn("binary artifact", self.check("assets"))
        self.run_command("git", "add", "assets")
        self.assertIn("manual review", self.check("--staged"))

    def test_public_examples_and_pull_request_pins(self):
        path = self.root / "recipe.md"
        path.write_text("https://github.com/example/project/pull/42\n$HOME/cache\nAPI_KEY=$API_KEY\n")
        self.check(path.name)
        path.write_text("git fetch origin refs/" + "pull/42/head")
        self.assertIn("unmerged dependency", self.check(path.name, code=1))

    def test_public_paths_and_sample_credentials(self):
        path = self.root / ".env.example"
        path.write_text("NVIDIA_API_KEY=${NVIDIA_API_KEY}\n")
        self.check(path)
        path.write_text("NVIDIA_API_KEY=" + TOKEN)
        self.assertIn("credential", self.check(path, code=1))
        self.check("--" + TOKEN, code=2)

    def test_large_media_and_lfs_pointers_need_manual_review(self):
        large = self.root / "media.bin"
        with large.open("wb") as f:
            f.truncate(40 * 1024 * 1024)
        pointer = self.root / "weights"
        pointer.write_text("version https://git-lfs.github.com/spec/v1\n")
        result = self.check(".")
        self.assertIn("large file", result)
        self.assertIn("Git LFS object", result)

    def test_malformed_or_missing_inputs_do_not_leak(self):
        path = self.root / "broken.ipynb"
        path.write_text(TOKEN)
        self.check(path.name, code=2)
        self.check(TOKEN, code=2)


if __name__ == "__main__":
    unittest.main()
