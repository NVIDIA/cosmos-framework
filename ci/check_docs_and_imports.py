# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify static cosmos_framework imports, skill pins, and path/dotted references across docs, skills, and cookbooks."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")
DEFAULT_EXTERNAL_BASELINE = Path(__file__).with_name("cosmos_skills_baseline.json")

_CODE_AREAS = ("cosmos_framework", "examples", "tests", "tools")
_SKIP_DOC_PREFIXES = (".agents/skills/evaluation/cosmos3/reasoner/vlmevalkit/",)
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(cosmos_framework/[A-Za-z0-9_./-]+\.(?:py|toml|yaml|yml|json|txt|sh|md|ckpt|pth|safetensors))"
)
_MOD_CLI_RE = re.compile(r"(?:python(?:3)?|torchrun[^#\n]*?)\s+-m\s+(cosmos_framework\.[A-Za-z0-9_.]+)")
_FENCED_PY_RE = re.compile(r"```(?:python|py)\n(.*?)```", re.DOTALL)
_HEREDOC_PY_RE = re.compile(r"python(?:3)?\s+-\s+<<['\"]?PY['\"]?\n(.*?)\nPY\b", re.DOTALL)
_INLINE_PY_C_RE = re.compile(
    r"""(?:python(?:3)?|"\$python"|"\$\{?[A-Za-z0-9_]+\}?")\s+-c\s+(?:\\\n\s*)?(?:"((?:[^"\\]|\\.)*)"|'([^']*)')""",
    re.DOTALL,
)
_BACKTICK_DOTTED_RE = re.compile(r"`(cosmos_framework(?:\.[A-Za-z0-9_]+){2,})(?:\([^`\n]*\))?`")
_CONVERTER_MOD_RE = re.compile(r'^\s*CONVERTER_MODULE\s*=\s*["\'](cosmos_framework\.[A-Za-z0-9_.]+)["\']', re.MULTILINE)
_CONVERTER_SHA_RE = re.compile(r'^\s*CONVERTER_SHA256\s*=\s*["\']([0-9a-f]{64})["\']', re.MULTILINE)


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


def _make_symbol_checker(root: Path):
    cache: dict[Path, tuple[bool, set[str]]] = {}

    def defines_or_exports(mod: str, attr: str) -> bool:
        if _module_exists(root, f"{mod}.{attr}"):
            return True
        parts = mod.split(".")
        py_file = root / ("/".join(parts) + ".py")
        if not py_file.is_file():
            py_file = root / "/".join(parts) / "__init__.py"
        if not py_file.is_file():
            return False
        if py_file not in cache:
            text = py_file.read_text(encoding="utf-8", errors="ignore")
            try:
                tree = ast.parse(text)
            except SyntaxError:
                cache[py_file] = (True, set())
                return True
            names: set[str] = set()
            dynamic = False
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                    if node.name == "__getattr__":
                        dynamic = True
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        names.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name == "*":
                            dynamic = True
                        else:
                            names.add(alias.asname or alias.name)
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            names.add(tgt.id)
                        elif isinstance(tgt, (ast.Tuple, ast.List)):
                            for elt in tgt.elts:
                                if isinstance(elt, ast.Name):
                                    names.add(elt.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    names.add(node.target.id)
            cache[py_file] = (dynamic, names)
        dynamic, names = cache[py_file]
        return dynamic or (attr in names)

    return defines_or_exports


def _dotted_resolves(root: Path, dotted: str, defines_or_exports) -> bool:
    parts = dotted.split(".")
    if _module_exists(root, dotted):
        return True
    if len(parts) >= 3 and _module_exists(root, ".".join(parts[:-1])):
        return defines_or_exports(".".join(parts[:-1]), parts[-1])
    if len(parts) >= 4 and _module_exists(root, ".".join(parts[:-2])):
        return defines_or_exports(".".join(parts[:-2]), parts[-2])
    return False


def _broken_imports_in_source(
    root: Path,
    text: str,
    *,
    check_symbols: bool = False,
    defines_or_exports=None,
) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    if check_symbols and defines_or_exports is None:
        defines_or_exports = _make_symbol_checker(root)

    def visit_stmts(stmts: list[ast.stmt]) -> list[str]:
        broken: list[str] = []
        for node in stmts:
            if isinstance(node, ast.If):
                if "TYPE_CHECKING" in ast.unparse(node.test):
                    continue
                broken.extend(visit_stmts(node.body))
                broken.extend(visit_stmts(node.orelse))
                continue
            if isinstance(node, ast.Try):
                catches_imp = any(
                    h.type is None
                    or any(t in ast.unparse(h.type) for t in ("ImportError", "ModuleNotFoundError", "Exception"))
                    for h in node.handlers
                )
                body_broken = visit_stmts(node.body)
                if not catches_imp:
                    broken.extend(body_broken)
                elif body_broken:
                    handler_has_cf = False
                    handler_ok = False
                    for h in node.handlers:
                        has_cf = any(
                            (isinstance(n, ast.Import) and any(a.name.startswith("cosmos_framework") for a in n.names))
                            or (isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("cosmos_framework"))
                            for n in ast.walk(h)
                        )
                        if has_cf:
                            handler_has_cf = True
                            if not visit_stmts(h.body):
                                handler_ok = True
                    if not (handler_has_cf and handler_ok):
                        broken.extend(body_broken)
                for branch in (node.orelse, node.finalbody):
                    broken.extend(visit_stmts(branch))
                continue
            if isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.With,
                    ast.AsyncWith,
                    ast.For,
                    ast.AsyncFor,
                    ast.While,
                ),
            ):
                broken.extend(visit_stmts(node.body))
                if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                    broken.extend(visit_stmts(node.orelse))
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("cosmos_framework") and not _module_exists(root, alias.name):
                        broken.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module and node.module.startswith("cosmos_framework"):
                    if not _module_exists(root, node.module):
                        broken.append(node.module)
                    elif check_symbols and defines_or_exports is not None:
                        for alias in node.names:
                            if alias.name != "*" and not defines_or_exports(node.module, alias.name):
                                broken.append(f"{node.module}.{alias.name}")
        return broken

    return visit_stmts(tree.body)


def _scan_doc_or_script_text(
    root: Path,
    rel: str,
    suffix: str,
    text: str,
    defines_or_exports,
) -> list[RefFinding]:
    findings: list[RefFinding] = []

    for match in _FILE_PATH_RE.finditer(text):
        target = match.group(1).rstrip(".,;:`'\")")
        if any(ch in target for ch in "*<{}$") or target.endswith("/my_vlm.py"):
            continue
        if not (root / target).exists():
            findings.append(RefFinding(path=rel, rule="missing-doc-file-path", target=target))

    if suffix in {".md", ".sh", ".sbatch"}:
        for match in _MOD_CLI_RE.finditer(text):
            mod = match.group(1).rstrip(".,;:`'\")")
            if any(ch in mod for ch in "*<{}$"):
                continue
            if not _module_exists(root, mod):
                findings.append(RefFinding(path=rel, rule="missing-doc-module-cli", target=mod))

        for snippet_re in (_FENCED_PY_RE, _HEREDOC_PY_RE):
            for match in snippet_re.finditer(text):
                for mod in _broken_imports_in_source(
                    root, match.group(1), check_symbols=True, defines_or_exports=defines_or_exports
                ):
                    if ".my_" in mod:
                        continue
                    findings.append(RefFinding(path=rel, rule="broken-doc-code-import", target=mod))

        for match in _INLINE_PY_C_RE.finditer(text):
            raw_code = (match.group(1) or match.group(2) or "").replace('\\"', '"').replace("\\n", "\n")
            for mod in _broken_imports_in_source(
                root, raw_code, check_symbols=True, defines_or_exports=defines_or_exports
            ):
                if ".my_" in mod:
                    continue
                findings.append(RefFinding(path=rel, rule="broken-doc-code-import", target=mod))

    if suffix == ".md":
        for match in _BACKTICK_DOTTED_RE.finditer(text):
            dotted = match.group(1)
            if any(tok in dotted for tok in (".my_", "*")):
                continue
            if not _dotted_resolves(root, dotted, defines_or_exports):
                findings.append(RefFinding(path=rel, rule="broken-doc-dotted-ref", target=dotted))

    return findings


def scan_repo(root: Path) -> list[RefFinding]:
    findings: list[RefFinding] = []
    tracked = _tracked_files(root)
    defines_or_exports = _make_symbol_checker(root)

    # 1. Static AST import & converter SHA-256 pin check across Python files in code areas + skills/cookbooks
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
        check_symbols = not rel.startswith("cosmos_framework/") or rel.endswith("_test.py")
        for mod in _broken_imports_in_source(
            root, text, check_symbols=check_symbols, defines_or_exports=defines_or_exports
        ):
            findings.append(RefFinding(path=rel, rule="broken-import", target=mod))

        if rel.startswith(".agents/skills/"):
            mod_match = _CONVERTER_MOD_RE.search(text)
            sha_match = _CONVERTER_SHA_RE.search(text)
            if mod_match and sha_match:
                conv_mod = mod_match.group(1)
                expected_sha = sha_match.group(1)
                conv_file = root / ("/".join(conv_mod.split(".")) + ".py")
                if not conv_file.is_file():
                    findings.append(RefFinding(path=rel, rule="stale-converter-sha256", target=f"{conv_mod} missing"))
                else:
                    actual_sha = hashlib.sha256(conv_file.read_bytes()).hexdigest()
                    if actual_sha != expected_sha:
                        findings.append(
                            RefFinding(
                                path=rel,
                                rule="stale-converter-sha256",
                                target=f"{conv_mod}: pinned {expected_sha[:12]} != actual {actual_sha[:12]}",
                            )
                        )

    # 2. Docs, examples, skills, and cookbooks (.md, .sh, .sbatch, .json) checks
    for path in tracked:
        if not path.is_file() or path.suffix not in {".md", ".sh", ".sbatch", ".json"}:
            continue
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in _SKIP_DOC_PREFIXES):
            continue
        in_doc_scope = rel in {"AGENTS.md", "README.md"} or rel.startswith(("docs/", "examples/", ".agents/skills/"))
        if not in_doc_scope:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        findings.extend(_scan_doc_or_script_text(root, rel, path.suffix, text, defines_or_exports))

    return sorted(set(findings), key=lambda f: (f.path, f.rule, f.target))


def scan_external_skills(framework_root: Path, skills_dir: Path) -> list[RefFinding]:
    """Validate an external skills tree (e.g. NVIDIA/cosmos/skills) against ``framework_root``."""
    findings: list[RefFinding] = []
    defines_or_exports = _make_symbol_checker(framework_root)
    files = _tracked_files(skills_dir)

    for path in files:
        if not path.is_file():
            continue
        rel = f"external:{path.relative_to(skills_dir).as_posix()}"
        if path.suffix == ".py":
            text = path.read_text(encoding="utf-8", errors="ignore")
            for mod in _broken_imports_in_source(
                framework_root, text, check_symbols=True, defines_or_exports=defines_or_exports
            ):
                findings.append(RefFinding(path=rel, rule="broken-import", target=mod))
            findings.extend(_scan_doc_or_script_text(framework_root, rel, path.suffix, text, defines_or_exports))
        elif path.suffix in {".md", ".sh", ".sbatch", ".json"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            findings.extend(_scan_doc_or_script_text(framework_root, rel, path.suffix, text, defines_or_exports))

    return sorted(set(findings), key=lambda f: (f.path, f.rule, f.target))


def _finding_key(f: RefFinding) -> list[str]:
    return [f.path, f.rule, f.target]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--external-skills-dir",
        type=Path,
        default=None,
        help="Optional external skills directory (e.g. NVIDIA/cosmos/skills) to validate against --root.",
    )
    parser.add_argument("--external-baseline", type=Path, default=DEFAULT_EXTERNAL_BASELINE)
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline and fail on all findings.")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON.")
    args = parser.parse_args()

    if args.external_skills_dir is not None:
        findings = scan_external_skills(args.root, args.external_skills_dir)
        baseline_file = args.external_baseline
        baseline_section = "external_cosmos_skills"
        label = "external-cosmos-skills"
    else:
        findings = scan_repo(args.root)
        baseline_file = args.baseline
        baseline_section = "docs_and_imports"
        label = "docs-and-imports"

    if args.update_baseline:
        data = json.loads(baseline_file.read_text(encoding="utf-8")) if baseline_file.is_file() else {}
        data[baseline_section] = [list(x) for x in sorted({tuple(_finding_key(f)) for f in findings})]
        baseline_file.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Updated {baseline_section} baseline with {len(data[baseline_section])} entries in {baseline_file}.")
        return 0

    baseline_keys: set[tuple[str, str, str]] = set()
    if not args.no_baseline and baseline_file.is_file():
        raw = json.loads(baseline_file.read_text(encoding="utf-8")).get(baseline_section, [])
        baseline_keys = {(item[0], item[1], item[2]) for item in raw}

    new_findings = [f for f in findings if tuple(_finding_key(f)) not in baseline_keys]
    baselined_count = len(findings) - len(new_findings)

    print(
        f"{label}: {len(new_findings)} new finding(s), {baselined_count} tracked in baseline (total {len(findings)})."
    )
    for f in new_findings:
        print(f"REF {f.path} [{f.rule}] -> {f.target}")

    if new_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
