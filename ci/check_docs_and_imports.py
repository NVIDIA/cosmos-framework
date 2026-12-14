# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify static cosmos_framework imports across Python files and path/snippet references in docs & skills."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")

_CODE_AREAS = ("cosmos_framework", "examples", "tests", "tools")
_SKIP_DOC_PREFIXES = (
    ".agents/skills/evaluation/cosmos3/reasoner/vlmevalkit/",
    ".agents/skills/cookbooks/",
)
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(cosmos_framework/[A-Za-z0-9_./-]+\.(?:py|toml|yaml|yml|json|txt|sh|md))"
)
_MOD_CLI_RE = re.compile(r"(?:python(?:3)?|torchrun[^#\n]*?)\s+-m\s+(cosmos_framework\.[A-Za-z0-9_.]+)")
_FENCED_PY_RE = re.compile(r"```(?:python|py)\n(.*?)```", re.DOTALL)
_HEREDOC_PY_RE = re.compile(r"python(?:3)?\s+-\s+<<['\"]?PY['\"]?\n(.*?)\nPY\b", re.DOTALL)


@dataclass(frozen=True)
class RefFinding:
    path: str
    rule: str
    target: str


def _tracked_files(root: Path) -> list[Path]:
    try:
        out = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True, stderr=subprocess.DEVNULL)
        return [root / rel for rel in out.splitlines() if rel]
    except (OSError, subprocess.CalledProcessError):
        return sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)


def _module_exists(root: Path, mod: str) -> bool:
    parts = mod.split(".")
    as_file = root / ("/".join(parts) + ".py")
    as_dir = root / "/".join(parts)
    return as_file.is_file() or as_dir.is_dir()


def _broken_imports_in_source(root: Path, text: str) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    broken: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("cosmos_framework") and not _module_exists(root, alias.name):
                    broken.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module and node.module.startswith("cosmos_framework"):
                if not _module_exists(root, node.module):
                    broken.append(node.module)
    return broken


def scan_repo(root: Path) -> list[RefFinding]:
    findings: list[RefFinding] = []
    tracked = _tracked_files(root)

    # 1. Static AST import check across all Python files in code areas + skill asset Python files
    for path in tracked:
        if not path.is_file() or path.suffix != ".py":
            continue
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in _SKIP_DOC_PREFIXES):
            continue
        in_scope = any(rel.startswith(area + "/") for area in _CODE_AREAS) or rel.startswith(".agents/skills/")
        if not in_scope:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for mod in _broken_imports_in_source(root, text):
            findings.append(RefFinding(path=rel, rule="broken-import", target=mod))

    # 2. Docs & Skills file path, CLI module, and fenced Python snippet import checks
    for path in tracked:
        if not path.is_file() or path.suffix != ".md":
            continue
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in _SKIP_DOC_PREFIXES):
            continue
        in_doc_scope = (
            rel in {"AGENTS.md", "README.md"}
            or rel.startswith("docs/")
            or (rel.startswith(".agents/skills/") and path.name == "SKILL.md")
        )
        if not in_doc_scope:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")

        for match in _FILE_PATH_RE.finditer(text):
            target = match.group(1).rstrip(".,;:`'\")")
            if any(ch in target for ch in "*<{}$") or target.endswith("/my_vlm.py"):
                continue
            if not (root / target).exists():
                findings.append(RefFinding(path=rel, rule="missing-doc-file-path", target=target))

        for match in _MOD_CLI_RE.finditer(text):
            mod = match.group(1).rstrip(".,;:`'\")")
            if any(ch in mod for ch in "*<{}$"):
                continue
            if not _module_exists(root, mod):
                findings.append(RefFinding(path=rel, rule="missing-doc-module-cli", target=mod))

        for snippet_re in (_FENCED_PY_RE, _HEREDOC_PY_RE):
            for match in snippet_re.finditer(text):
                for mod in _broken_imports_in_source(root, match.group(1)):
                    if ".my_" in mod:
                        continue
                    findings.append(RefFinding(path=rel, rule="broken-doc-code-import", target=mod))

    return sorted(set(findings), key=lambda f: (f.path, f.rule, f.target))


def _finding_key(f: RefFinding) -> list[str]:
    return [f.path, f.rule, f.target]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline and fail on all findings.")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON.")
    args = parser.parse_args()

    findings = scan_repo(args.root)

    if args.update_baseline:
        data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.is_file() else {}
        data["docs_and_imports"] = [list(x) for x in sorted({tuple(_finding_key(f)) for f in findings})]
        args.baseline.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Updated docs_and_imports baseline with {len(data['docs_and_imports'])} entries in {args.baseline}.")
        return 0

    baseline_keys: set[tuple[str, str, str]] = set()
    if not args.no_baseline and args.baseline.is_file():
        raw = json.loads(args.baseline.read_text(encoding="utf-8")).get("docs_and_imports", [])
        baseline_keys = {(item[0], item[1], item[2]) for item in raw}

    new_findings = [f for f in findings if tuple(_finding_key(f)) not in baseline_keys]
    baselined_count = len(findings) - len(new_findings)

    print(
        f"docs-and-imports: {len(new_findings)} new finding(s), {baselined_count} tracked in baseline "
        f"(total {len(findings)})."
    )
    for f in new_findings:
        print(f"REF {f.path} [{f.rule}] -> {f.target}")

    if new_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
