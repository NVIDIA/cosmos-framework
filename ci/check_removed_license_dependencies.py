# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Catch regressions in the specific dependency removals covered by the license audit."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOVED = {"plyfile", "pyyaml-include", "polygon3", "distance", "levenshtein", "unidecode", "pymupdf"}


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    packages = {normalize(package["name"]) for package in lock["package"]}
    failures = sorted(packages & REMOVED)
    if failures:
        details = "\n".join(f"uv.lock: {name}" for name in failures)
        raise SystemExit(f"Previously removed dependencies reappeared:\n{details}")
    print("Previously removed dependencies are absent from the Framework lockfile.")


if __name__ == "__main__":
    main()
