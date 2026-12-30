# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify static cosmos_framework imports, skill pins, and path/dotted references across docs, skills, and cookbooks."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shlex
import subprocess
import symtable
from collections import deque
from dataclasses import dataclass
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")
DEFAULT_EXTERNAL_BASELINE = Path(__file__).with_name("cosmos_skills_baseline.json")

_CODE_AREAS = ("cosmos_framework", "examples", "tests", "tools")
_SKILL_AREAS = (".agents/skills/", ".claude/", "cookbooks/")
_SKIP_DOC_PREFIXES = (".agents/skills/evaluation/cosmos3/reasoner/vlmevalkit/",)
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(cosmos_framework/[A-Za-z0-9_./-]+\.(?:py|toml|yaml|yml|json|txt|sh|md|ckpt|pth|safetensors))"
)
# Fold shell continuations before matching. Distributed launchers consume
# their own options before selecting the user module with -m or --module.
_MOD_CLI_RE = re.compile(
    r"""(?:python(?:3(?:\.\d+)?)?["']?(?:[ \t]+-[BIuO]+)*|\$\{?(?:PYTHON_BIN|PYTHON|python)\}?["']?"""
    r"""|(?:torchrun|torch\.distributed\.run|\$\{?TORCHRUN_BIN\}?)[^#\n;`|&]*?)"""
    r"""[ \t]+(?:-m[ \t]+|--module(?:[ \t]+|=))(?P<quote>["']?)(?P<module>cosmos_framework\.[A-Za-z0-9_.]+)(?P=quote)"""
)
_FENCED_PY_RE = re.compile(r"```(?:python|py)\n(.*?)```", re.DOTALL)
_HEREDOC_PY_RE = re.compile(r"python(?:3)?\s+-\s+<<['\"]?PY['\"]?\n(.*?)\nPY\b", re.DOTALL)
_PARENTS_INDEX_RE = re.compile(r"(?:pathlib\.)?Path\(__file__\)(?:\.resolve\(\))?\.parents\[(\d+)\]")
_TARGET_REF_RE = re.compile(r"""['"]?_target_['"]?\s*[:=]\s*['"]?(cosmos_framework(?:\.[A-Za-z0-9_]+){2,})['"]?""")
_INLINE_PY_C_RE = re.compile(
    r"""(?:python(?:3)?|"\$python"|"\$\{?[A-Za-z0-9_]+\}?")\s+-c\s+(?:\\\n\s*)?(?:"((?:[^"\\]|\\.)*)"|'([^']*)')""",
    re.DOTALL,
)
_DOC_LINK_RE = re.compile(r"\]\(([^\s()#?:]+\.(?:md|sh|sbatch|py|json|toml|yaml|yml))(?:[?#][^)]*)?\)")
_BACKTICK_DOTTED_RE = re.compile(r"`(cosmos_framework(?:\.[A-Za-z0-9_]+){2,})(?:\([^`\n]*\))?`")
_CONVERTER_PIN_RE = re.compile(r"""^\s*(CONVERTER(?:_IMPL)?)_(MODULE|SHA256)\s*=\s*["']([^"']*)["']""", re.MULTILINE)
_JSON_TARGET_RE = re.compile(r'"_target_?"\s*:\s*"(cosmos_framework(?:\.[A-Za-z0-9_]+)+)"')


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


def _literal_getattr_exports(node: ast.FunctionDef) -> set[str] | None:
    """Recognize lazy exports guarded by literal names. Leave dynamic loaders unresolved."""
    args = node.args.posonlyargs + node.args.args
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if not args or len(body) < 2:
        return None
    match body[-1]:
        case ast.Raise(exc=ast.Call(func=ast.Name(id="AttributeError")) | ast.Name(id="AttributeError")):
            pass
        case _:
            return None
    exports = set()
    for branch in body[:-1]:
        if not isinstance(branch, ast.If) or branch.orelse:
            return None
        match branch.test:
            case ast.Compare(left=ast.Name(id=arg), ops=[ast.Eq()], comparators=[ast.Constant(value=str(name))]) if (
                arg == args[0].arg
            ):
                exports.add(name)
            case _:
                return None
    return exports


def _make_symbol_checker(root: Path):
    cache: dict[Path, tuple[set[str], list[str], set[str] | None, bool]] = {}

    def defines_or_exports(mod: str, attr: str, seen: tuple[str, ...] = (), *, via_star: bool = False) -> bool:
        if mod in seen:
            return False
        if _module_exists(root, f"{mod}.{attr}"):
            return not via_star
        parts = mod.split(".")
        py_file = root / ("/".join(parts) + ".py")
        if not py_file.is_file():
            py_file = root / "/".join(parts) / "__init__.py"
        if not py_file.is_file():
            return False
        if py_file not in cache:
            text = py_file.read_text(encoding="utf-8", errors="ignore")
            try:
                table = symtable.symtable(text, str(py_file), "exec")
                tree = ast.parse(text)
            except SyntaxError:
                return False
            # Function locals and class members are not module exports. Follow local
            # wildcard shims without importing their optional GPU dependencies.
            names = {s.get_name() for s in table.get_symbols() if s.is_imported() or s.is_assigned()}
            dynamic = "__getattr__" in names
            stars = []
            public = None
            package = mod if py_file.name == "__init__.py" else mod.rpartition(".")[0]
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                    exports = _literal_getattr_exports(node)
                    if exports is not None:
                        names.update(exports)
                        dynamic = False
                if isinstance(node, ast.ImportFrom) and node.names[0].name == "*":
                    source = resolve_name("." * node.level + (node.module or ""), package)
                    if source.startswith("cosmos_framework."):
                        stars.append(source)
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
                ):
                    if isinstance(node.value, (ast.List, ast.Tuple)) and all(
                        isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.value.elts
                    ):
                        public = {item.value for item in node.value.elts}
            cache[py_file] = (names, stars, public, dynamic)
        names, stars, public, dynamic = cache[py_file]
        if via_star and (attr not in public if public is not None else attr.startswith("_")):
            return False
        if attr in names or dynamic:
            return True
        return any(defines_or_exports(source, attr, (*seen, mod), via_star=True) for source in stars)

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


def _runtime_branches(node: ast.If) -> tuple[list[ast.stmt], ...]:
    """Only a direct type guard makes one branch statically unreachable at runtime."""
    test = node.test
    negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
    if negated:
        test = test.operand
    if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id in {"typing", "typing_extensions"}
    ):
        return (node.body if negated else node.orelse,)
    return node.body, node.orelse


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
                for branch in _runtime_branches(node):
                    broken.extend(visit_stmts(branch))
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


# Follow the documented entry points to their parser declarations. Read only
# Python syntax so this check also runs in the dependency-free compliance job.
_TYRO_SCHEMAS = {
    "scripts.training.train_yaml": ("scripts/training/train_yaml", "Args"),
    "scripts.export_model": ("tools/export/export_model", "Args", "CheckpointOverrides"),
    "tools.export.export_model": ("tools/export/export_model", "Args", "CheckpointOverrides"),
    "scripts.convert_model_to_dcp": ("tools/export/convert_model_to_dcp", "Args", "CheckpointOverrides"),
    "tools.export.convert_model_to_dcp": ("tools/export/convert_model_to_dcp", "Args", "CheckpointOverrides"),
    "scripts.inference": ("inference/runner", "InferenceArgs", "OmniSampleOverrides"),
    "inference": ("inference/runner", "InferenceArgs", "OmniSampleOverrides"),
    "scripts.eval": ("scripts/eval", "EvalArgs", "SetupOverrides", "dataset.DatasetArgs"),
}
_ARGPARSE_MODULES = {
    "scripts.export_vlm_dcp": "scripts/export_vlm_dcp",
    "scripts.train": "scripts/train",
    "scripts.train_experiment": "scripts/training/train",
    "scripts.training.train": "scripts/training/train",
}


def _make_cli_checker(root: Path):
    @cache
    def parse(source: str) -> ast.Module:
        path = root / "cosmos_framework" / (source + ".py")
        return ast.parse(path.read_text(encoding="utf-8") if path.is_file() else "", filename=str(path))

    @cache
    def argparse_options(source: str) -> set[str]:
        return {
            value.value
            for node in ast.walk(parse(source))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
            for value in node.args
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.startswith("-")
        }

    @cache
    def options(entry: str) -> set[str] | None:
        if entry in _ARGPARSE_MODULES:
            return argparse_options(_ARGPARSE_MODULES[entry])
        if entry not in _TYRO_SCHEMAS:
            return None
        source, *pending = _TYRO_SCHEMAS[entry]
        sources = [source, "inference/preprocessing/requests"]
        if source == "inference/runner":
            sources.append("inference/preprocessing/omni_requests")
        if entry == "scripts.eval":
            sources.append("inference/preprocessing/dataset_requests")
        classes = {c.name: c for path in sources for c in parse(path).body if isinstance(c, ast.ClassDef)}
        seen = set()
        flags = set()
        while pending:
            name = pending.pop()
            prefix, _, cls = name.rpartition(".")
            if name in seen or cls not in classes:
                continue
            seen.add(name)
            prefix = prefix + "." if prefix else ""
            pending.extend(prefix + base.id for base in classes[cls].bases if isinstance(base, ast.Name))
            for field in classes[cls].body:
                if not isinstance(field, ast.AnnAssign) or not isinstance(field.target, ast.Name):
                    continue
                annotation = ast.unparse(field.annotation)
                if field.target.id.startswith("_") or "Suppress[" in annotation:
                    continue
                key = prefix + field.target.id.replace("_", "-")
                flags.add("--" + key)
                if "bool" in annotation:
                    flags.add("--" + prefix + "no-" + field.target.id.replace("_", "-"))
                for node in ast.walk(field.annotation):
                    if isinstance(node, ast.keyword) and node.arg == "aliases":
                        flags.update(
                            v.value
                            for v in ast.walk(node.value)
                            if isinstance(v, ast.Constant) and isinstance(v.value, str)
                        )
        if source == "inference/runner":
            # The runner rewrites this legacy switch before calling Tyro.
            for fn in parse(source).body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "_normalize_batched_cfg_flags":
                    flags.update(
                        node.value
                        for node in ast.walk(fn)
                        if isinstance(node, ast.Constant)
                        and isinstance(node.value, str)
                        and node.value.startswith("--")
                    )
        return flags

    def invalid_flags(mod: str, arguments: str) -> set[str]:
        entry = mod.removeprefix("cosmos_framework.")
        lexer = shlex.shlex(arguments, posix=True, punctuation_chars=";&|`")
        lexer.whitespace_split = True
        argv = []
        try:
            for token in lexer:
                if token == "--" or token.startswith((";", "&", "|", "`")):
                    break
                argv.append(token)
        except ValueError:
            # A Markdown excerpt can end in an unmatched quote. Keep complete tokens already read.
            pass

        # Mirror inference/__main__.py: only a leading selector routes to argparse.
        if entry == "inference" and (argv[:2] == ["--backend", "diffusers"] or argv[:1] == ["--backend=diffusers"]):
            allowed = argparse_options("inference/diffusers")
            tyro = False
        else:
            allowed = options(entry)
            if allowed is None:
                return set()
            tyro = entry in _TYRO_SCHEMAS
        invalid = set()
        for token in argv:
            flag = token.partition("=")[0]
            if re.fullmatch(r"--[A-Za-z][\w.-]*|-[a-zA-Z]", flag) and flag not in {"--help", "-h"}:
                if flag not in allowed and not (tyro and flag.replace("_", "-") in allowed):
                    invalid.add(flag)
        return invalid

    return invalid_flags


def _scan_doc_or_script_text(
    root: Path,
    rel: str,
    suffix: str,
    text: str,
    defines_or_exports,
    check_cli=None,
) -> list[RefFinding]:
    findings: list[RefFinding] = []

    for match in _FILE_PATH_RE.finditer(text):
        target = match.group(1).rstrip(".,;:`'\")")
        if any(ch in target for ch in "*<{}$") or target.endswith("/my_vlm.py"):
            continue
        if not (root / target).exists():
            findings.append(RefFinding(path=rel, rule="missing-doc-file-path", target=target))

    if suffix in {".md", ".sh", ".sbatch"}:
        # Shell continuations can occur before or after -m and between CLI arguments.
        commands = re.sub(r"\\\r?\n", "", text)
        for match in _MOD_CLI_RE.finditer(commands):
            mod = match["module"].rstrip(".")
            if match["module"].endswith(".") and commands[match.end() :].startswith(("<", "$", "{", "*")):
                continue
            # A package is executable via -m only when it contains __main__.py.
            module = root.joinpath(*mod.split("."))
            if not (module.with_suffix(".py").is_file() or (module / "__main__.py").is_file()):
                findings.append(RefFinding(path=rel, rule="missing-doc-module-cli", target=mod))
            else:
                end = commands.find("\n", match.end())
                args = commands[match.end() : end if end >= 0 else None]
                for flag in (check_cli or _make_cli_checker(root))(mod, args):
                    findings.append(RefFinding(path=rel, rule="invalid-doc-cli-flag", target=f"{mod} {flag}"))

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
        # Check actionable links without treating migration tables of retired paths as instructions.
        if not rel.startswith("external:"):
            for target in _DOC_LINK_RE.findall(text):
                if target.startswith("/") or not (
                    rel.startswith(_SKILL_AREAS) or any(area in target for area in _SKILL_AREAS)
                ):
                    continue
                try:
                    resolved = (root / rel).parent.joinpath(target).resolve()
                    exists = resolved.is_relative_to(root.resolve()) and resolved.is_file()
                except (OSError, RuntimeError):
                    exists = False
                if not exists:
                    findings.append(RefFinding(path=rel, rule="missing-skill-link", target=target))

        for match in _BACKTICK_DOTTED_RE.finditer(text):
            dotted = match.group(1)
            if any(tok in dotted for tok in (".my_", "*")):
                continue
            if not _dotted_resolves(root, dotted, defines_or_exports):
                findings.append(RefFinding(path=rel, rule="broken-doc-dotted-ref", target=dotted))

    if suffix == ".json":
        for target in _JSON_TARGET_RE.findall(text):
            if not _dotted_resolves(root, target, defines_or_exports):
                findings.append(RefFinding(path=rel, rule="broken-json-target", target=target))

    return findings


def _converter_findings(root: Path, rel: str, text: str) -> list[RefFinding]:
    pins: dict[str, dict[str, str]] = {}
    for prefix, key, value in _CONVERTER_PIN_RE.findall(text):
        pins.setdefault(prefix, {})[key] = value
    findings = []
    for prefix, fields in pins.items():
        module = fields.get("MODULE", "")
        expected = fields.get("SHA256", "")
        if not re.fullmatch(r"cosmos_framework(?:\.\w+)+", module):
            reason = f"{prefix}_MODULE missing or invalid"
        else:
            path = root / (module.replace(".", "/") + ".py")
            if not path.is_file():
                reason = f"{module} missing"
            else:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if expected == actual:
                    continue
                reason = f"{module}: pinned {expected[:12]} != actual {actual[:12]}"
        findings.append(RefFinding(path=rel, rule="stale-converter-sha256", target=reason))
    return findings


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
                for branch in _runtime_branches(node):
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
    defines_or_exports = _make_symbol_checker(root)
    check_cli = _make_cli_checker(root)
    mirror = root / ".claude/skills"
    declared = any(
        path.is_file() and ".claude/skills" in path.read_text(encoding="utf-8")
        for path in (root / "AGENTS.md", root / "README.md")
    )
    if mirror.is_symlink() and mirror.readlink() != Path("../.agents/skills"):
        findings.append(RefFinding(path=".claude/skills", rule="broken-skill-mirror", target=str(mirror.readlink())))
    elif (declared or mirror.is_symlink()) and not mirror.is_dir():
        findings.append(RefFinding(path=".claude/skills", rule="broken-skill-mirror", target="missing skill directory"))

    mod_imports: dict[str, set[str]] = {}
    mod_to_rel: dict[str, str] = {}
    unguarded_wandb_mods: set[str] = set()

    # 1. Check Python imports, converter pins, and shallow-checkout paths.
    for path in tracked:
        if not path.is_file() or path.suffix != ".py":
            continue
        rel_obj = path.relative_to(root)
        rel = rel_obj.as_posix()
        if any(rel.startswith(prefix) for prefix in _SKIP_DOC_PREFIXES):
            continue
        in_scope = any(rel.startswith(area + "/") for area in _CODE_AREAS) or rel.startswith(_SKILL_AREAS)
        if not in_scope:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        # Public posttrain recipes are consumed by the skills, but their independent
        # test suite is excluded from the framework GPU job. Check their imports here.
        check_symbols = (
            not rel.startswith("cosmos_framework/")
            or rel.startswith(("cosmos_framework/posttrain/config/", "cosmos_framework/posttrain/configs/"))
            or rel.endswith("_test.py")
        )
        for mod in _broken_imports_in_source(
            root, text, check_symbols=check_symbols, defines_or_exports=defines_or_exports
        ):
            findings.append(RefFinding(path=rel, rule="broken-import", target=mod))

        if rel.startswith(_SKILL_AREAS):
            findings.extend(_converter_findings(root, rel, text))
        if rel.startswith("examples/") and "cosmos_framework" in text:
            # Several integration walkthroughs document paths inside Python docstrings.
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(node)
                    if doc and "cosmos_framework" in doc:
                        findings.extend(_scan_doc_or_script_text(root, rel, ".md", doc, defines_or_exports, check_cli))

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

    # 2. Docs, examples, skills, and cookbooks (.md, .sh, .sbatch, .json) checks
    for path in tracked:
        if not path.is_file() or path.suffix not in {".md", ".sh", ".sbatch", ".json"}:
            continue
        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(prefix) for prefix in _SKIP_DOC_PREFIXES):
            continue
        in_doc_scope = (
            rel == "AGENTS.md"
            or path.name in {"README.md", "SKILL.md"}
            or rel.startswith(("docs/", "examples/", "packages/", *_SKILL_AREAS))
            or (rel.startswith("cosmos_framework/") and path.suffix == ".md")
        )
        if not in_doc_scope:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        findings.extend(_scan_doc_or_script_text(root, rel, path.suffix, text, defines_or_exports, check_cli))

    return sorted(set(findings), key=lambda f: (f.path, f.rule, f.target))


def scan_external_skills(framework_root: Path, skills_dir: Path) -> list[RefFinding]:
    """Validate an external skills tree (e.g. NVIDIA/cosmos/skills) against ``framework_root``."""
    findings: list[RefFinding] = []
    defines_or_exports = _make_symbol_checker(framework_root)
    check_cli = _make_cli_checker(framework_root)
    files = _tracked_files(skills_dir)
    if not any(p.is_file() and p.suffix in {".py", ".md", ".sh", ".sbatch", ".json"} for p in files):
        raise ValueError(f"No supported external skill files found in {skills_dir}")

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
            findings.extend(
                _scan_doc_or_script_text(framework_root, rel, path.suffix, text, defines_or_exports, check_cli)
            )
        elif path.suffix in {".md", ".sh", ".sbatch", ".json"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            findings.extend(
                _scan_doc_or_script_text(framework_root, rel, path.suffix, text, defines_or_exports, check_cli)
            )

    return sorted(set(findings), key=lambda f: (f.path, f.rule, f.target))


def _finding_key(f: RefFinding, external_dir: Path | None = None) -> list[str]:
    key = [f.path, f.rule, f.target]
    if external_dir is not None:
        # An exception for a known upstream reference expires when its source changes.
        source = external_dir / f.path.removeprefix("external:")
        key.append(hashlib.sha256(source.read_bytes()).hexdigest())
    return key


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
        try:
            findings = scan_external_skills(args.root, args.external_skills_dir)
        except ValueError as exc:
            parser.error(str(exc))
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
        data[baseline_section] = [
            list(x) for x in sorted({tuple(_finding_key(f, args.external_skills_dir)) for f in findings})
        ]
        baseline_file.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Updated {baseline_section} baseline with {len(data[baseline_section])} entries in {baseline_file}.")
        return 0

    baseline_keys: set[tuple[str, ...]] = set()
    if not args.no_baseline and baseline_file.is_file():
        raw = json.loads(baseline_file.read_text(encoding="utf-8")).get(baseline_section, [])
        baseline_keys = {tuple(item) for item in raw}

    new_findings = [f for f in findings if tuple(_finding_key(f, args.external_skills_dir)) not in baseline_keys]
    baselined_count = len(findings) - len(new_findings)

    print(
        f"{label}: {len(new_findings)} new finding(s), {baselined_count} tracked in baseline (total {len(findings)})."
    )
    for f in new_findings:
        print(f"REF {f.path} [{f.rule}] -> {f.target}")
    if args.external_skills_dir and baselined_count:
        for f in findings:
            if f not in new_findings:
                print(f"KNOWN {f.path} [{f.rule}] -> {f.target}")

    if new_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
