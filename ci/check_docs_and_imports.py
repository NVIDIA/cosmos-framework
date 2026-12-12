# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify static cosmos_framework imports across Python files and path/snippet references in docs & skills."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
from collections import deque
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
_PARENTS_INDEX_RE = re.compile(r"(?:pathlib\.)?Path\(__file__\)(?:\.resolve\(\))?\.parents\[(\d+)\]")
_TARGET_REF_RE = re.compile(r"""['"]?_target_['"]?\s*[:=]\s*['"]?(cosmos_framework(?:\.[A-Za-z0-9_]+){2,})['"]?""")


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


def _target_resolves(root: Path, target: str) -> bool:
    parts = target.split(".")
    for trim in (0, 1):
        if len(parts) - trim >= 2 and _module_exists(root, ".".join(parts[: len(parts) - trim])):
            return True
    if len(parts) - 2 >= 2:
        as_file = root / ("/".join(parts[: len(parts) - 2]) + ".py")
        if as_file.is_file():
            return True
    return False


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


def _collect_top_level_imports(rel_parts: tuple[str, ...], text: str) -> tuple[set[str], bool]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set(), False

    def visit_stmts(stmts: list[ast.stmt]) -> tuple[set[str], bool]:
        imps: set[str] = set()
        has_wandb = False
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(node, ast.If):
                if "TYPE_CHECKING" in ast.unparse(node.test):
                    continue
                for branch in (node.body, node.orelse):
                    sub_i, sub_w = visit_stmts(branch)
                    imps.update(sub_i)
                    has_wandb = has_wandb or sub_w
                continue
            if isinstance(node, ast.Try):
                catches_imp = any(
                    h.type is None
                    or any(t in ast.unparse(h.type) for t in ("ImportError", "ModuleNotFoundError", "Exception"))
                    for h in node.handlers
                )
                if not catches_imp:
                    sub_i, sub_w = visit_stmts(node.body)
                    imps.update(sub_i)
                    has_wandb = has_wandb or sub_w
                for branch in (node.orelse, node.finalbody):
                    sub_i, sub_w = visit_stmts(branch)
                    imps.update(sub_i)
                    has_wandb = has_wandb or sub_w
                continue
            if isinstance(node, ast.ClassDef):
                sub_i, sub_w = visit_stmts(node.body)
                imps.update(sub_i)
                has_wandb = has_wandb or sub_w
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "wandb" or alias.name.startswith("wandb."):
                        has_wandb = True
                    if alias.name.startswith("cosmos_framework"):
                        imps.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level > 0:
                    pkg_parts = rel_parts[:-1]
                    up = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                    base = ".".join(up) + ("." + base if base else "")
                if base == "wandb" or base.startswith("wandb."):
                    has_wandb = True
                if base.startswith("cosmos_framework"):
                    imps.add(base)
                    for alias in node.names:
                        imps.add(f"{base}.{alias.name}")
        return imps, has_wandb

    return visit_stmts(tree.body)


def scan_repo(root: Path) -> list[RefFinding]:
    findings: list[RefFinding] = []
    tracked = _tracked_files(root)
    mod_imports: dict[str, set[str]] = {}
    mod_to_rel: dict[str, str] = {}
    unguarded_wandb_mods: set[str] = set()

    # 1. Static AST import & shallow-checkout parents[N] checks across Python files
    for path in tracked:
        if not path.is_file() or path.suffix != ".py":
            continue
        rel_obj = path.relative_to(root)
        rel = rel_obj.as_posix()
        if any(rel.startswith(prefix) for prefix in _SKIP_DOC_PREFIXES):
            continue
        in_scope = any(rel.startswith(area + "/") for area in _CODE_AREAS) or rel.startswith(".agents/skills/")
        if not in_scope:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for mod in _broken_imports_in_source(root, text):
            findings.append(RefFinding(path=rel, rule="broken-import", target=mod))

        depth_to_root = len(rel_obj.parts) - 1
        for lineno, line in enumerate(text.splitlines(), 1):
            for match in _PARENTS_INDEX_RE.finditer(line):
                idx = int(match.group(1))
                if idx > depth_to_root:
                    findings.append(
                        RefFinding(
                            path=rel,
                            rule="shallow-checkout-parents",
                            target=f"line {lineno}: parents[{idx}] > repo_root parents[{depth_to_root}]",
                        )
                    )

        if rel.startswith("cosmos_framework/"):
            stem_parts = rel_obj.with_suffix("").parts
            mod_name = ".".join(stem_parts[:-1] if stem_parts[-1] == "__init__" else stem_parts)
            imps, has_wandb = _collect_top_level_imports(rel_obj.parts, text)
            mod_imports[mod_name] = imps
            mod_to_rel[mod_name] = rel
            if has_wandb:
                unguarded_wandb_mods.add(mod_name)

    # 1b. Verify inference modules do not reach unguarded top-level wandb imports
    for start_mod in sorted(mod_imports):
        if start_mod not in {"cosmos_framework.inference", "cosmos_framework.inference2"} and not start_mod.startswith(
            ("cosmos_framework.inference.", "cosmos_framework.inference2.")
        ):
            continue
        if start_mod.endswith("_test"):
            continue
        queue = deque([start_mod])
        visited = {start_mod}
        while queue:
            cur = queue.popleft()
            if cur in unguarded_wandb_mods:
                findings.append(
                    RefFinding(
                        path=mod_to_rel[start_mod],
                        rule="unguarded-inference-wandb",
                        target=cur,
                    )
                )
            candidates = set(mod_imports.get(cur, ()))
            parts = cur.split(".")
            for i in range(1, len(parts)):
                parent_mod = ".".join(parts[:i])
                candidates.add(parent_mod)
                candidates.update(mod_imports.get(parent_mod, ()))
            for nxt in sorted(candidates):
                if nxt in mod_imports and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

    # 1c. Verify Hydra/LazyConfig _target_ string module references across Python/YAML/TOML configs
    for path in tracked:
        if not path.is_file() or path.suffix not in {".py", ".yaml", ".yml", ".toml"}:
            continue
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in _SKIP_DOC_PREFIXES):
            continue
        if rel.startswith("tests/") or "/tests/" in rel or rel.endswith("_test.py"):
            continue
        if not any(rel.startswith(area + "/") for area in ("cosmos_framework", "examples", "tools")):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in _TARGET_REF_RE.finditer(text):
            target = match.group(1)
            if not _target_resolves(root, target):
                findings.append(RefFinding(path=rel, rule="broken-target-reference", target=target))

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
