# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Static, credential-free contracts for the engine-base build context."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text()
GLOBAL_BLOCK = DOCKERFILE.split("\nFROM ", 1)[0]
ARG_PATTERN = re.compile(r'^ARG ([A-Z0-9_]+)="([^"]*)"$', re.MULTILINE)
GLOBAL_ARGS = dict(ARG_PATTERN.findall(GLOBAL_BLOCK))
SAGEATTENTION_PATCH = "sageattention-blackwell-fixes-and-gpu-less-build.patch"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EngineBaseContextTests(unittest.TestCase):
    def test_patch_files_match_pinned_hashes(self) -> None:
        patch_pins = {
            "dflash-qwen3vl-mrope-runtime-rmsnorm-rounding.patch": (
                "DFLASH_PATCH_SHA256"
            ),
            "dflash-discarded-request-kv.patch": (
                "DFLASH_DISCARDED_REQUEST_PATCH_SHA256"
            ),
            "stable-libtorch-only.patch": "STABLE_LIBTORCH_ONLY_PATCH_SHA256",
            "dflash-partial-prefill-backup.patch": "DFLASH_BACKUP_PATCH_SHA256",
            "evs-mrope-chunk-boundary.patch": "EVS_MROPE_PATCH_SHA256",
            "mmap-readonly-cosmos3.patch": "MMAP_READONLY_PATCH_SHA256",
            SAGEATTENTION_PATCH: "SAGEATTENTION_PATCH_SHA256",
        }
        for filename, pin_name in patch_pins.items():
            self.assertEqual(
                sha256(ROOT / "patches" / filename),
                GLOBAL_ARGS[pin_name],
            )

    def test_image_verifier_checks_every_installed_vllm_patch(self) -> None:
        verifier = runpy.run_path(str(ROOT / "scripts/verify_image.py"))
        self.assertEqual(
            set(verifier["PATCH_FILES"].values()),
            {path.name for path in (ROOT / "patches").glob("*.patch")}
            - {SAGEATTENTION_PATCH},
        )

    def test_python_helpers_parse(self) -> None:
        for path in sorted((ROOT / "scripts").glob("*.py")):
            compile(path.read_text(), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
