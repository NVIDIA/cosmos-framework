# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Load the local API named in public inference recipes. Never execute downloaded examples."""

import argparse
import ast
import codeop
import importlib
import re
import sys
from pathlib import Path


def references(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        if not re.match(r"^\s*(?:from|import)\s+cosmos_framework\b", line):
            continue
        source = line.strip()
        for continuation in lines[number:]:
            if codeop.compile_command(source) is not None:
                break
            source += "\n" + continuation
        for node in ast.parse(source).body:
            if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                yield number, node.module, [item.name for item in node.names]
            elif isinstance(node, ast.Import):
                for name in node.names:
                    yield number, name.name, []


def framework_references(skills):
    for path in sorted(skills.glob("cosmos3-inference-*/**/*")):
        if path.is_symlink() or not path.is_file() or path.suffix not in {".py", ".md", ".sh"}:
            continue
        if not path.resolve().is_relative_to(skills.resolve()):
            raise ValueError(f"Invalid skill path {path}")
        for line, name, symbols in references(path):
            if name == "cosmos_framework" or name.startswith("cosmos_framework."):
                yield f"{path.relative_to(skills)}:{line}", name, symbols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skills", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    refs = list(framework_references(args.skills))
    if not refs:
        raise SystemExit("No public inference imports found")
    for location, name, symbols in refs:
        try:
            module = importlib.import_module(name)
            if not Path(module.__file__).resolve().is_relative_to(root / "cosmos_framework"):
                raise ImportError(f"{name} resolved outside the checkout")
            for symbol in symbols:
                if symbol != "*":
                    getattr(module, symbol)
        except Exception as exc:
            raise RuntimeError(f"{location}: failed to load {name} {symbols}") from exc
    print(f"Verified {len(refs)} inference skill imports against {root}")


if __name__ == "__main__":
    main()
