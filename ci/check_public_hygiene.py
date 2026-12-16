# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public-repository hygiene scanner for Cosmos-Framework.

Self-contained (Python standard library only) so it can be run both directly in
GitHub Actions and imported standalone by upstream release tooling via the
``load_rules`` / ``read_text`` / ``scan_line`` contract.

Findings are always reported in redacted form (``path:line [rule] sha256=...``)
and never print raw matched source text.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import ipaddress
import json
import re
import subprocess
import tokenize
import urllib.parse
import warnings
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULES = Path(__file__).with_name("public_hygiene_rules.json")
DEFAULT_BASELINE = Path(__file__).with_name("oss_compliance_baseline.json")

_TEXT_SUFFIXES = {
    ".cfg",
    ".config",
    ".dockerfile",
    ".ini",
    ".ipynb",
    ".json",
    ".md",
    ".py",
    ".rst",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
_PROSE_SUFFIXES = {".md", ".rst", ".txt"}

_URL_RE = re.compile(r"https?://[^\s<>'\"`)\]}]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@nvidia\.com\b", re.IGNORECASE)
_INTERNAL_ENV_RE = re.compile(r"\b(?:IMAGINAIRE_[A-Z0-9_]+|I4_[A-Z0-9_]+)\b")
_IPV4_RE = re.compile(r"(?<![\w.=<>~!-])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_IPV6_RE = re.compile(r"(?<![0-9a-fA-F:])[0-9a-fA-F]{0,4}(?::[0-9a-fA-F]{0,4}){2,7}(?:%[\w.-]+)?(?![0-9a-fA-F:])")
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",
        "fc00::/7",
        "fe80::/10",
    )
)
_VERSION_CONTEXT_RE = re.compile(
    r"(?:==|>=|<=|~=|!=|version\s*[:=]\s*['\"]?|\bv)(?=\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CompiledRule:
    id: str
    pattern: re.Pattern[str]
    message: str
    prose_only: bool = False
    approved_owners: frozenset[str] | None = None


@dataclass(frozen=True)
class HygieneConfig:
    rules: tuple[CompiledRule, ...]
    approved_public_nvidia_hosts: frozenset[str]
    approved_public_nvidia_emails: frozenset[str]
    skip_paths: frozenset[str]
    skip_prefixes: tuple[str, ...]
    skip_filenames: frozenset[str]


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    line_sha256: str


def load_rules(path: Path = DEFAULT_RULES) -> HygieneConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    compiled: list[CompiledRule] = []
    for raw in data.get("rules", []):
        owners = raw.get("approved_owners")
        compiled.append(
            CompiledRule(
                id=raw["id"],
                pattern=re.compile(raw["pattern"]),
                message=raw.get("message", ""),
                prose_only=bool(raw.get("prose_only", False)),
                approved_owners=frozenset(o.casefold() for o in owners) if owners is not None else None,
            )
        )
    return HygieneConfig(
        rules=tuple(compiled),
        approved_public_nvidia_hosts=frozenset(h.casefold() for h in data.get("approved_public_nvidia_hosts", [])),
        approved_public_nvidia_emails=frozenset(e.casefold() for e in data.get("approved_public_nvidia_emails", [])),
        skip_paths=frozenset(data.get("skip_paths", [])),
        skip_prefixes=tuple(data.get("skip_prefixes", [])),
        skip_filenames=frozenset(data.get("skip_filenames", [])),
    )


def read_text(data: bytes) -> str | None:
    if b"\x00" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _has_private_address(line: str) -> bool:
    if "." in line:
        for match in _IPV4_RE.finditer(line):
            prefix = line[max(0, match.start() - 16) : match.start()]
            if _VERSION_CONTEXT_RE.search(prefix + match.group()):
                continue
            try:
                addr = ipaddress.ip_address(match.group())
            except ValueError:
                continue
            if any(isinstance(net, ipaddress.IPv4Network) and addr in net for net in _PRIVATE_NETWORKS):
                return True
    if "::" in line or line.count(":") >= 2:
        for match in _IPV6_RE.finditer(line):
            raw = match.group().split("%", 1)[0]
            try:
                addr = ipaddress.ip_address(raw)
            except ValueError:
                continue
            if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
                addr = addr.ipv4_mapped
            if any(
                (isinstance(addr, ipaddress.IPv4Address) and isinstance(net, ipaddress.IPv4Network) and addr in net)
                or (isinstance(addr, ipaddress.IPv6Address) and isinstance(net, ipaddress.IPv6Network) and addr in net)
                for net in _PRIVATE_NETWORKS
            ):
                return True
    return False


def _has_non_public_nvidia_url(line: str, config: HygieneConfig) -> bool:
    for match in _URL_RE.finditer(line):
        url = match.group().rstrip(".,;:")
        try:
            host = (urllib.parse.urlsplit(url).hostname or "").casefold()
        except ValueError:
            continue
        if host.endswith(".nvidia.com") and host not in config.approved_public_nvidia_hosts:
            return True
    return False


def _has_personal_nvidia_email(line: str, config: HygieneConfig) -> bool:
    for match in _EMAIL_RE.finditer(line):
        if match.group().casefold() not in config.approved_public_nvidia_emails:
            return True
    return False


def _should_skip(dest: str, config: HygieneConfig) -> bool:
    if dest in config.skip_paths:
        return True
    if Path(dest).name in config.skip_filenames:
        return True
    return any(dest.startswith(prefix) for prefix in config.skip_prefixes)


def scan_line(dest: str, line_number: int, line: str, config: HygieneConfig) -> list[Finding]:
    """Scan a single line and return redacted findings."""
    if _should_skip(dest, config):
        return []
    digest = hashlib.sha256(line.strip().encode("utf-8")).hexdigest()
    matched_rules: set[str] = set()
    is_prose_file = Path(dest).suffix.lower() in _PROSE_SUFFIXES

    for rule in config.rules:
        if rule.prose_only and not is_prose_file:
            # For Python/code files, scan_line checks inline comments conservatively.
            if "#" not in line and '"""' not in line and "'''" not in line:
                continue
        matches = list(rule.pattern.finditer(line))
        if rule.approved_owners is not None:
            matches = [m for m in matches if m.group("owner").casefold() not in rule.approved_owners]
        if matches:
            matched_rules.add(rule.id)

    lower = line.lower()
    if "nvidia.com" in lower and _has_non_public_nvidia_url(line, config):
        matched_rules.add("internal-link")
    if "@nvidia.com" in lower and _has_personal_nvidia_email(line, config):
        matched_rules.add("personal-contact")
    if _has_private_address(line):
        matched_rules.add("private-address-literal")

    return [Finding(path=dest, line=line_number, rule=r, line_sha256=digest) for r in sorted(matched_rules)]


def _python_prose_lines(text: str) -> dict[int, str]:
    prose: dict[int, str] = {}
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError):
        return prose
    spans: list[tuple[tuple[int, int], tuple[int, int]]] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
        lines = text.splitlines(keepends=True)

        def pos(lineno: int, col: int) -> tuple[int, int]:
            return lineno, len(lines[lineno - 1].encode("utf-8")[:col].decode("utf-8", errors="ignore"))

        for node in ast.walk(tree):
            if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
                continue
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                val = first.value
                if val.end_lineno is not None and val.end_col_offset is not None:
                    spans.append((pos(val.lineno, val.col_offset), pos(val.end_lineno, val.end_col_offset)))
    except SyntaxError:
        pass

    for tok in tokens:
        if tok.type == tokenize.COMMENT or (
            tok.type == tokenize.STRING and any(s <= tok.start and tok.end <= e for s, e in spans)
        ):
            for idx, frag in enumerate(tok.string.splitlines()):
                ln = tok.start[0] + idx
                prose[ln] = (prose.get(ln, "") + "\n" + frag).strip()
    return prose


def _notebook_text_chunks(text: str) -> list[str]:
    chunks: list[str] = []
    data = json.loads(text)
    for cell in data.get("cells", []):
        source = cell.get("source", [])
        chunks.append("".join(source) if isinstance(source, list) else str(source))
        for output in cell.get("outputs", []):
            for key in ("text", "traceback"):
                val = output.get(key)
                if val:
                    chunks.append("".join(val) if isinstance(val, list) else str(val))
            out_data = output.get("data", {})
            if isinstance(out_data, dict):
                for mime, content in out_data.items():
                    if mime.startswith("text/"):
                        chunks.append("".join(content) if isinstance(content, list) else str(content))
    return chunks


def _line_number_at(line_starts: list[int], offset: int) -> int:
    lo, hi = 0, len(line_starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if line_starts[mid] <= offset:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi + 1


def _scan_text(dest: str, text: str, config: HygieneConfig) -> list[Finding]:
    """Fast whole-file regex scan that yields the same Findings as line-by-line ``scan_line``."""
    if _should_skip(dest, config):
        return []
    candidate_lines: set[int] = set()
    lines = text.splitlines()
    if not lines:
        return []

    line_starts: list[int] | None = None

    def mark_offset(offset: int) -> None:
        nonlocal line_starts
        if line_starts is None:
            line_starts = [0]
            pos = 0
            for raw_line in text.splitlines(keepends=True):
                pos += len(raw_line)
                line_starts.append(pos)
        candidate_lines.add(_line_number_at(line_starts, offset))

    for rule in config.rules:
        for match in rule.pattern.finditer(text):
            if rule.approved_owners is not None and match.group("owner").casefold() in rule.approved_owners:
                continue
            mark_offset(match.start())

    if "nvidia.com" in text.lower():
        for match in _URL_RE.finditer(text):
            if "nvidia.com" in match.group().lower():
                mark_offset(match.start())
        for match in _EMAIL_RE.finditer(text):
            mark_offset(match.start())

    if "." in text:
        for match in _IPV4_RE.finditer(text):
            mark_offset(match.start())

    if "::" in text:
        for match in _IPV6_RE.finditer(text):
            mark_offset(match.start())

    if not candidate_lines:
        return []

    prose_rule_ids = {r.id for r in config.rules if r.prose_only}
    prose_map: dict[int, str] | None = None
    findings: list[Finding] = []
    for lineno in sorted(candidate_lines):
        if not 1 <= lineno <= len(lines):
            continue
        hits = scan_line(dest, lineno, lines[lineno - 1], config)
        if hits and dest.endswith(".py") and any(h.rule in prose_rule_ids for h in hits):
            if prose_map is None:
                prose_map = _python_prose_lines(text)
            hits = [h for h in hits if h.rule not in prose_rule_ids or lineno in prose_map]
        findings.extend(hits)
    return findings


def _tracked_files(root: Path) -> list[Path]:
    try:
        out = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True, stderr=subprocess.DEVNULL)
        return [root / rel for rel in out.splitlines() if rel]
    except (OSError, subprocess.CalledProcessError):
        return sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)


def scan_tree(root: Path, config: HygieneConfig) -> list[Finding]:
    all_findings: list[Finding] = []
    seen_keys: set[tuple[str, int, str, str]] = set()

    def add(items: list[Finding]) -> None:
        for item in items:
            key = (item.path, item.line, item.rule, item.line_sha256)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(item)

    for path in _tracked_files(root):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if _should_skip(rel, config):
            continue
        suffix = path.suffix.lower()
        if suffix not in _TEXT_SUFFIXES and path.name != "Dockerfile":
            continue
        text = read_text(path.read_bytes())
        if text is None:
            continue
        add(_scan_text(rel, text, config))
        if _INTERNAL_ENV_RE.search(text):
            for lineno, raw_line in enumerate(text.splitlines(), 1):
                if _INTERNAL_ENV_RE.search(raw_line):
                    digest = hashlib.sha256(raw_line.strip().encode("utf-8")).hexdigest()
                    add([Finding(path=rel, line=lineno, rule="internal-env-var", line_sha256=digest)])
        if suffix == ".ipynb":
            try:
                for chunk in _notebook_text_chunks(text):
                    add(_scan_text(rel, chunk, config))
            except (ValueError, KeyError, TypeError, AttributeError):
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                add([Finding(path=rel, line=0, rule="notebook-unverified", line_sha256=digest)])
    return sorted(all_findings, key=lambda f: (f.path, f.line, f.rule, f.line_sha256))


def _finding_key(f: Finding) -> list[str]:
    return [f.path, f.rule, f.line_sha256]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--no-baseline", action="store_true", help="Ignore baseline and fail on all findings.")
    parser.add_argument("--update-baseline", action="store_true", help="Write current findings to baseline JSON.")
    args = parser.parse_args()

    config = load_rules(args.rules)
    findings = scan_tree(args.root, config)

    if args.update_baseline:
        data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.is_file() else {}
        data["public_hygiene"] = sorted({tuple(_finding_key(f)) for f in findings})
        data["public_hygiene"] = [list(x) for x in data["public_hygiene"]]
        args.baseline.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Updated public_hygiene baseline with {len(data['public_hygiene'])} entries in {args.baseline}.")
        return 0

    baseline_keys: set[tuple[str, str, str]] = set()
    if not args.no_baseline and args.baseline.is_file():
        raw = json.loads(args.baseline.read_text(encoding="utf-8")).get("public_hygiene", [])
        baseline_keys = {(item[0], item[1], item[2]) for item in raw}

    new_findings = [f for f in findings if tuple(_finding_key(f)) not in baseline_keys]
    baselined_count = len(findings) - len(new_findings)

    print(
        f"public-hygiene: {len(new_findings)} new finding(s), {baselined_count} tracked in baseline "
        f"(total {len(findings)})."
    )
    for f in new_findings:
        print(f"HYGIENE {f.path}:{f.line} [{f.rule}] sha256={f.line_sha256}")

    if new_findings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
