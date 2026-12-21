# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""The engine-base recipe is published with the open-source serving image."""

from __future__ import annotations

from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(r"(?<![a-z])nim(?![a-z])|nimlib|LicenseRef-[A-Za-z0-9.-]*Proprietary", re.IGNORECASE)


class PublishableTest(unittest.TestCase):
    def test_no_nim_wording_or_proprietary_license(self) -> None:
        for path in ROOT.rglob("*"):
            if path.is_dir() or "__pycache__" in path.parts or path == Path(__file__).resolve():
                continue
            for number, line in enumerate(path.read_text(errors="ignore").splitlines(), start=1):
                self.assertIsNone(FORBIDDEN.search(line), f"{path.relative_to(ROOT)}:{number}: {line.strip()}")


if __name__ == "__main__":
    unittest.main()
