# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for the lightweight OSS compliance CI scripts under ``ci/``."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest import mock

import tomllib

CI_DIR = Path(__file__).resolve().parent


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, CI_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hygiene = _load_module("ci_check_public_hygiene", "check_public_hygiene.py")
spdx = _load_module("ci_check_spdx_and_licenses", "check_spdx_and_licenses.py")
deps = _load_module("ci_check_removed_license_dependencies", "check_removed_license_dependencies.py")
docs_imports = _load_module("ci_check_docs_and_imports", "check_docs_and_imports.py")
uv_audit = _load_module("ci_check_uv_audit", "check_uv_audit.py")
lock_lic = _load_module("ci_check_lockfile_licenses", "check_lockfile_licenses.py")


class PublicHygieneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = hygiene.load_rules(CI_DIR / "public_hygiene_rules.json")

    def test_upstream_hygiene_gate_contract(self) -> None:
        """Verify load_rules / read_text / scan_line contract expected by upstream hygiene_gate.py."""
        self.assertEqual(hygiene.read_text(b"hello\n"), "hello\n")
        self.assertIsNone(hygiene.read_text(b"\x00\x01binary"))
        hits = hygiene.scan_line("cosmos_framework/foo.py", 7, "# See /lustre/internal/run", self.config)
        self.assertTrue(any(h.rule == "internal-resource" and h.line == 7 and len(h.line_sha256) == 64 for h in hits))

    def test_private_ipv4_cgnat_and_ipv6_detection(self) -> None:
        for line in (
            "host = '10.12.34.56'",
            "host = '172.20.1.2'",
            "host = '192.168.10.5'",
            "host = '100.64.12.34'",
            "host = 'fc00::1'",
            "host = 'fe80::1'",
        ):
            hits = hygiene.scan_line("cosmos_framework/net.py", 1, line, self.config)
            self.assertIn("private-address-literal", {h.rule for h in hits}, msg=line)

    def test_version_pins_not_flagged_as_private_ips(self) -> None:
        for line in (
            '"nvidia-curand-cu12==10.3.9.90",',
            '"nvidia-cusparse==10.4.0.35",',
            "version = '10.1.2.3'",
        ):
            hits = hygiene.scan_line("pyproject.toml", 1, line, self.config)
            self.assertNotIn("private-address-literal", {h.rule for h in hits}, msg=line)

    def test_public_vs_internal_nvidia_urls_and_emails(self) -> None:
        pub = hygiene.scan_line(
            "docs/a.md", 1, "See https://docs.nvidia.com/cosmos and security@nvidia.com", self.config
        )
        self.assertEqual(pub, [])

        priv_url = hygiene.scan_line("docs/a.md", 2, "See https://internal-tool.nvidia.com/dashboard", self.config)
        self.assertIn("internal-link", {h.rule for h in priv_url})

        priv_email = hygiene.scan_line("docs/a.md", 3, "Contact someone@nvidia.com", self.config)
        self.assertIn("personal-contact", {h.rule for h in priv_email})

    def test_legacy_internal_name_and_pre_merge_pr_wording(self) -> None:
        legacy = hygiene.scan_line(
            "nim/schemas/multiview.py", 43, "# Follows the Imaginaire4 sampler recipe", self.config
        )
        self.assertIn("legacy-internal-name", {h.rule for h in legacy})

        pre_merge = hygiene.scan_line("nim/README.md", 26, "Until the PR is merged, run gh pr checkout.", self.config)
        self.assertIn("release-wording", {h.rule for h in pre_merge})

    def test_notebook_output_scanning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nb = {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": ["print('ok')\n"],
                        "outputs": [{"output_type": "stream", "text": ["Traceback in /lustre/team/run.py\n"]}],
                    }
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
            (root / "demo.ipynb").write_text(json.dumps(nb), encoding="utf-8")
            (root / "leak.py").write_text("out = os.environ.get('IMAGINAIRE_OUTPUT_ROOT')\n", encoding="utf-8")
            findings = hygiene.scan_tree(root, self.config)
            self.assertIn("internal-resource", {f.rule for f in findings})
            self.assertIn("internal-env-var", {f.rule for f in findings})
            # Upstream scan_line contract must stay unaffected by repo-tree internal-env-var ratcheting.
            self.assertEqual(
                hygiene.scan_line("cosmos_framework/a.py", 1, "x = 'IMAGINAIRE_OUTPUT_ROOT'", self.config), []
            )


class SpdxAndLicensesTests(unittest.TestCase):
    def test_missing_spdx_third_party_override_binary_weight_and_nested_pyproject(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "NOTICE").write_text("Cosmos\n", encoding="utf-8")
            pkg = root / "cosmos_framework"
            pkg.mkdir(parents=True)
            (pkg / "good.py").write_text(
                "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.\n"
                "# SPDX-License-Identifier: OpenMDW-1.1\n",
                encoding="utf-8",
            )
            (pkg / "missing.py").write_text(
                "# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.\n",
                encoding="utf-8",
            )
            (pkg / "third_party.py").write_text(
                "# SPDX-FileCopyrightText: Copyright (c) 2025 Example Corp\n# SPDX-License-Identifier: OpenMDW-1.1\n",
                encoding="utf-8",
            )
            (pkg / "weights.pt").write_bytes(b"fake-weights")
            (pkg / "pyproject.toml").write_text(
                '[project]\nname = "x"\nlicense = { text = "Apache-2.0" }\n', encoding="utf-8"
            )
            (root / "tests" / "data").mkdir(parents=True)
            (root / "tests" / "data" / "golden.pt").write_bytes(b"ok")

            findings = {(f.path, f.rule) for f in spdx.scan_repo(root)}
            self.assertNotIn(("cosmos_framework/good.py", "missing-spdx-header"), findings)
            self.assertNotIn(("tests/data/golden.pt", "unapproved-binary-weight"), findings)
            self.assertIn(("cosmos_framework/missing.py", "missing-spdx-header"), findings)
            self.assertIn(("cosmos_framework/third_party.py", "third-party-license-override"), findings)
            self.assertIn(("cosmos_framework/third_party.py", "missing-notice-attribution"), findings)
            self.assertIn(("cosmos_framework/weights.pt", "unapproved-binary-weight"), findings)
            self.assertIn(("cosmos_framework/pyproject.toml", "duplicate-package-manifest"), findings)
            self.assertIn(("cosmos_framework/pyproject.toml", "license-metadata-conflict"), findings)

    def test_proprietary_header_and_compound_spdx_and_missing_pkg_license(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "NOTICE").write_text("Cosmos\ncosmos_framework/adapted.py\n", encoding="utf-8")
            pkg = root / "cosmos_framework"
            pkg.mkdir(parents=True)
            (pkg / "leaked.py").write_text(
                "# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
                "# NVIDIA proprietary and confidential.\n",
                encoding="utf-8",
            )
            (pkg / "adapted.py").write_text(
                "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.\n"
                "# SPDX-FileCopyrightText: Copyright (c) 2025 Physical Intelligence\n"
                "# SPDX-License-Identifier: OpenMDW-1.1 AND Apache-2.0\n",
                encoding="utf-8",
            )
            subpkg = root / "packages" / "demo"
            subpkg.mkdir(parents=True)
            (subpkg / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")

            findings = {(f.path, f.rule) for f in spdx.scan_repo(root)}
            self.assertIn(("cosmos_framework/leaked.py", "proprietary-confidential-header"), findings)
            self.assertNotIn(("cosmos_framework/adapted.py", "third-party-license-override"), findings)
            self.assertNotIn(("cosmos_framework/adapted.py", "missing-notice-attribution"), findings)
            self.assertIn(("packages/demo/pyproject.toml", "missing-package-license"), findings)

            # Verify proprietary-confidential-header cannot be suppressed via baseline JSON.
            baseline = root / "baseline.json"
            baseline.write_text(
                json.dumps(
                    {
                        "spdx_and_licenses": [
                            ["cosmos_framework/leaked.py", "proprietary-confidential-header"],
                            ["cosmos_framework/leaked.py", "missing-spdx-header"],
                            ["packages/demo/pyproject.toml", "missing-package-license"],
                        ]
                    }
                ),
                encoding="utf-8",
            )
            old_argv = sys.argv
            try:
                sys.argv = ["check_spdx_and_licenses.py", "--root", str(root), "--baseline", str(baseline)]
                self.assertEqual(spdx.main(), 1)
            finally:
                sys.argv = old_argv

    def test_scans_outer_packages_and_subpackage_third_party_notices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "NOTICE").write_text("Cosmos\n", encoding="utf-8")
            nim = root / "nim"
            (nim / "cosmos3_serving" / "streaming").mkdir(parents=True)
            (nim / "tests").mkdir(parents=True)
            (nim / "THIRD_PARTY_NOTICES.md").write_text(
                "The following modules in `cosmos3_serving/streaming/`:\n- `serving.py`\n",
                encoding="utf-8",
            )
            (nim / "cosmos3_serving" / "streaming" / "serving.py").write_text(
                "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"
                "# SPDX-License-Identifier: Apache-2.0\n",
                encoding="utf-8",
            )
            (nim / "tests" / "test_unlisted.py").write_text(
                "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"
                "# SPDX-License-Identifier: Apache-2.0\n",
                encoding="utf-8",
            )
            (nim / "tests" / "missing_spdx.py").write_text("x = 1\n", encoding="utf-8")

            findings = {(f.path, f.rule) for f in spdx.scan_repo(root)}
            self.assertNotIn(("nim/cosmos3_serving/streaming/serving.py", "missing-notice-attribution"), findings)
            self.assertIn(("nim/tests/test_unlisted.py", "missing-notice-attribution"), findings)
            self.assertIn(("nim/tests/missing_spdx.py", "missing-spdx-header"), findings)


class DependencyAuditTests(unittest.TestCase):
    def test_scans_nested_uv_lock_and_unapproved_git_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "skills" / "demo"
            sub.mkdir(parents=True)
            (sub / "uv.lock").write_text(
                '[[package]]\nname = "pyyaml-include"\nversion = "1.4.1"\n\n'
                '[[package]]\nname = "frozendict"\nversion = "2.4.7"\n',
                encoding="utf-8",
            )
            (sub / "pyproject.toml").write_text(
                '[project]\nname = "demo"\ndependencies = ["plyfile>=1.0"]\n'
                '[tool.uv.sources]\nfoo = { git = "https://github.com/random-user/foo.git" }\n'
                'bar = { git = "https://github.com/NVIDIA/Megatron-LM.git" }\n',
                encoding="utf-8",
            )
            findings = set(deps.scan_dependencies(root))
            self.assertIn(("skills/demo/uv.lock", "removed-dependency:pyyaml-include"), findings)
            self.assertIn(("skills/demo/uv.lock", "lgpl-dependency:frozendict"), findings)
            self.assertIn(("skills/demo/pyproject.toml", "removed-dependency:plyfile"), findings)
            self.assertIn(("skills/demo/pyproject.toml", "unapproved-git-source:foo:random-user"), findings)
            self.assertNotIn(("skills/demo/pyproject.toml", "unapproved-git-source:bar:NVIDIA"), findings)

            # Verify Dockerfiles & shell scripts are also scanned for banned pip installs and unapproved git sources.
            (root / "nim").mkdir()
            (root / "nim" / "Dockerfile").write_text(
                'ARG EXTRA_REPO="https://github.com/unapproved-org/fancy.git"\n'
                'ARG OK_REPO="https://github.com/vllm-project/vllm.git"\n'
                "RUN pip install --no-cache-dir \\\n    pyyaml-include==1.4.1\n",
                encoding="utf-8",
            )
            docker_findings = set(deps.scan_dependencies(root))
            self.assertIn(("nim/Dockerfile", "removed-dependency:pyyaml-include"), docker_findings)
            self.assertIn(("nim/Dockerfile", "unapproved-git-source:fancy:unapproved-org"), docker_findings)
            self.assertNotIn(("nim/Dockerfile", "unapproved-git-source:vllm:vllm-project"), docker_findings)

            # Verify removed-dependency cannot be suppressed via baseline JSON.
            baseline = root / "baseline.json"
            baseline.write_text(
                json.dumps(
                    {
                        "removed_license_dependencies": [
                            ["skills/demo/uv.lock", "removed-dependency:pyyaml-include"],
                            ["skills/demo/uv.lock", "lgpl-dependency:frozendict"],
                            ["skills/demo/pyproject.toml", "removed-dependency:plyfile"],
                            ["skills/demo/pyproject.toml", "unapproved-git-source:foo:random-user"],
                        ]
                    }
                ),
                encoding="utf-8",
            )
            old_argv = sys.argv
            try:
                sys.argv = [
                    "check_removed_license_dependencies.py",
                    "--root",
                    str(root),
                    "--baseline",
                    str(baseline),
                ]
                self.assertEqual(deps.main(), 1)
            finally:
                sys.argv = old_argv


class DocsAndImportsTests(unittest.TestCase):
    def test_detects_broken_imports_and_doc_references(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cosmos_framework" / "ok").mkdir(parents=True)
            (root / "cosmos_framework" / "ok" / "mod.py").write_text("x = 1\n", encoding="utf-8")
            (root / "cosmos_framework" / "bad.py").write_text(
                "from cosmos_framework.ok import mod\nfrom cosmos_framework.gone import nope\n",
                encoding="utf-8",
            )
            (root / "docs").mkdir()
            (root / "docs" / "guide.md").write_text(
                "See `cosmos_framework/ok/mod.py` and `cosmos_framework/missing.py`.\n"
                "Run `python -m cosmos_framework.not_here`.\n"
                "```python\nfrom cosmos_framework.removed_util import fn\n```\n",
                encoding="utf-8",
            )
            findings = {(f.path, f.rule, f.target) for f in docs_imports.scan_repo(root)}
            self.assertIn(("cosmos_framework/bad.py", "broken-import", "cosmos_framework.gone"), findings)
            self.assertIn(("docs/guide.md", "missing-doc-file-path", "cosmos_framework/missing.py"), findings)
            self.assertIn(("docs/guide.md", "missing-doc-module-cli", "cosmos_framework.not_here"), findings)
            self.assertIn(("docs/guide.md", "broken-doc-code-import", "cosmos_framework.removed_util"), findings)

    def test_detects_shallow_checkout_parents_and_inference_wandb_coupling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cosmos_framework" / "inference").mkdir(parents=True)
            (root / "cosmos_framework" / "runtime").mkdir(parents=True)
            (root / "cosmos_framework" / "subpkg").mkdir(parents=True)
            (root / "cosmos_framework" / "runtime" / "bad_wandb.py").write_text("import wandb\n", encoding="utf-8")
            (root / "cosmos_framework" / "runtime" / "good_wandb.py").write_text(
                "try:\n    import wandb\nexcept ImportError:\n    wandb = None\n",
                encoding="utf-8",
            )
            (root / "cosmos_framework" / "subpkg" / "__init__.py").write_text("import wandb\n", encoding="utf-8")
            (root / "cosmos_framework" / "subpkg" / "leaf.py").write_text("X = 1\n", encoding="utf-8")
            (root / "cosmos_framework" / "inference" / "__init__.py").write_text(
                "from cosmos_framework.subpkg import leaf\n",
                encoding="utf-8",
            )
            (root / "cosmos_framework" / "inference" / "entry.py").write_text(
                "from pathlib import Path\n"
                "from cosmos_framework.runtime import bad_wandb, good_wandb\n"
                "from cosmos_framework.subpkg import leaf\n"
                "_BAD_ROOT = Path(__file__).resolve().parents[4]\n",
                encoding="utf-8",
            )
            (root / "cosmos_framework" / "configs").mkdir(parents=True)
            (root / "cosmos_framework" / "configs" / "exp.yaml").write_text(
                "model:\n"
                "  _target_: cosmos_framework.runtime.good_wandb.SomeClass.from_cfg\n"
                "broken:\n"
                "  _target_: cosmos_framework.missing_pkg.old_mod.DeadClass\n"
                "deleted_in_existing_pkg:\n"
                "  _target_: cosmos_framework.runtime.deleted_mod.DeletedClass\n",
                encoding="utf-8",
            )
            findings = {(f.path, f.rule, f.target) for f in docs_imports.scan_repo(root)}
            self.assertIn(
                (
                    "cosmos_framework/inference/entry.py",
                    "shallow-checkout-parents",
                    "line 4: parents[4] > repo_root parents[2]",
                ),
                findings,
            )
            self.assertIn(
                (
                    "cosmos_framework/inference/__init__.py",
                    "unguarded-inference-wandb",
                    "cosmos_framework.subpkg",
                ),
                findings,
            )
            self.assertIn(
                (
                    "cosmos_framework/inference/entry.py",
                    "unguarded-inference-wandb",
                    "cosmos_framework.runtime.bad_wandb",
                ),
                findings,
            )
            self.assertIn(
                (
                    "cosmos_framework/inference/entry.py",
                    "unguarded-inference-wandb",
                    "cosmos_framework.subpkg",
                ),
                findings,
            )
            self.assertIn(
                (
                    "cosmos_framework/configs/exp.yaml",
                    "broken-target-reference",
                    "cosmos_framework.missing_pkg.old_mod.DeadClass",
                ),
                findings,
            )
            self.assertIn(
                (
                    "cosmos_framework/configs/exp.yaml",
                    "broken-target-reference",
                    "cosmos_framework.runtime.deleted_mod.DeletedClass",
                ),
                findings,
            )
            self.assertNotIn(
                (
                    "cosmos_framework/configs/exp.yaml",
                    "broken-target-reference",
                    "cosmos_framework.runtime.good_wandb.SomeClass.from_cfg",
                ),
                findings,
            )


class UvAuditTests(unittest.TestCase):
    def test_root_audit_baseline_tracks_only_locked_packages(self) -> None:
        baseline = json.loads(uv_audit.DEFAULT_BASELINE.read_text(encoding="utf-8"))["uv_audit"]
        lock = tomllib.loads((uv_audit.ROOT / "uv.lock").read_text(encoding="utf-8"))
        locked = {pkg["name"] for pkg in lock["package"]}
        self.assertEqual({name for _, name, _ in baseline} - locked, set())

    def test_temporary_exceptions_match_lock_and_do_not_overlap(self) -> None:
        data = json.loads(uv_audit.DEFAULT_BASELINE.read_text(encoding="utf-8"))
        lock = tomllib.loads((uv_audit.ROOT / "uv.lock").read_text(encoding="utf-8"))
        pinned = {(pkg["name"], pkg["version"]) for pkg in lock["package"]}
        baseline = {tuple(row) for row in data["uv_audit"]}
        entries = uv_audit._temporary_exceptions(data.get("uv_audit_exceptions", []), baseline)
        for kind, package, advisory, version in entries:
            self.assertEqual(kind, "vuln")
            self.assertIn((package, version), pinned)
            self.assertNotIn((kind, package, advisory), baseline)

    def test_retired_vllm_stack_advisories_are_not_suppressed(self) -> None:
        config = tomllib.loads((uv_audit.ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        ignored = config["tool"]["uv"].get("audit", {}).get("ignore", [])
        data = json.loads(uv_audit.DEFAULT_BASELINE.read_text(encoding="utf-8"))
        suppressed = set(ignored) | {identifier for _, _, identifier in data["uv_audit"]}
        suppressed.update(row["advisory"] for row in data.get("uv_audit_exceptions", []))
        # Let the audit evaluate any future vLLM or diskcache dependency.
        retired = {"GHSA-83vm-p52w-f9pw", "GHSA-hpv8-x276-m59f", "GHSA-w8v5-vhqr-4h9v"}
        self.assertEqual(suppressed & (retired | {"GHSA-v267-gpq6-pvhv", "CVE-2026-59719"}), set())

    def test_default_torch_matches_cu130(self) -> None:
        # Dropping the last unqualified Torch pin can silently select the opt-in 2.13 build.
        uv = shutil.which("uv")
        if not uv or sys.version_info[:2] != (3, 13):
            self.skipTest("CUDA group resolution requires uv and Python 3.13")
        with tempfile.TemporaryDirectory() as tmp:
            for group, expected in [
                (None, "2.10.0+cu130"),
                ("cu130", "2.10.0+cu130"),
                ("cu130-torch213", "2.13.0+cu130"),
            ]:
                with self.subTest(group=group):
                    cmd = [uv, "sync", "--frozen", "--offline", "--dry-run", "--python", sys.executable]
                    cmd.extend(["--python-platform", "x86_64-manylinux_2_35"])
                    if group:
                        cmd.extend(["--group", group])
                    result = subprocess.run(
                        cmd,
                        cwd=uv_audit.ROOT,
                        env={
                            **os.environ,
                            "UV_PROJECT_ENVIRONMENT": str(Path(tmp) / "venv"),
                            "UV_CACHE_DIR": str(Path(tmp) / "cache"),
                            "NO_COLOR": "1",
                        },
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f"+ torch=={expected}", result.stderr)

    def test_parses_vulnerabilities_and_adverse_statuses(self) -> None:
        sample = json.dumps(
            {
                "vulnerabilities": [
                    {
                        "dependency": {"name": "vllm", "version": "0.19.1"},
                        "id": "GHSA-test-1234",
                        "summary": "Example advisory",
                    }
                ],
                "adverse_statuses": [{"name": "rsa", "status": "archived", "reason": None}],
            }
        )
        findings = uv_audit.parse_uv_audit_json(sample)
        keys = {(f.kind, f.package, f.identifier) for f in findings}
        self.assertEqual(keys, {("vuln", "vllm", "GHSA-test-1234"), ("adverse", "rsa", "archived")})

    def test_rejects_incomplete_json_reports(self) -> None:
        for bad_payload in (
            "{}",
            '{"vulnerabilities": []}',
            '{"adverse_statuses": []}',
            '{"vulnerabilities": null, "adverse_statuses": []}',
            '{"vulnerabilities": [{"dependency": {}, "id": "GHSA-1"}], "adverse_statuses": []}',
            "[]",
        ):
            with self.assertRaises(ValueError, msg=bad_payload):
                uv_audit.parse_uv_audit_json(bad_payload)

    def test_rejects_unexpected_exit_code_and_empty_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Simulated exit code 2 with {} must raise RuntimeError, not succeed as zero findings.
            fake_err = mock.Mock(returncode=2, stdout="{}", stderr="network error")
            with mock.patch.object(uv_audit.subprocess, "run", return_value=fake_err):
                with self.assertRaises(RuntimeError):
                    uv_audit.run_uv_audit(root)

            # Exit code 1 with zero findings indicates a failed/incomplete audit report.
            fake_empty_fail = mock.Mock(
                returncode=1, stdout='{"vulnerabilities": [], "adverse_statuses": []}', stderr=""
            )
            with mock.patch.object(uv_audit.subprocess, "run", return_value=fake_empty_fail):
                with self.assertRaises(RuntimeError):
                    uv_audit.run_uv_audit(root)

            # Exit code 0 with complete empty report succeeds cleanly.
            fake_clean = mock.Mock(returncode=0, stdout='{"vulnerabilities": [], "adverse_statuses": []}', stderr="")
            with mock.patch.object(uv_audit.subprocess, "run", return_value=fake_clean):
                self.assertEqual(uv_audit.run_uv_audit(root), [])


class TemporaryAuditExceptionTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "baseline.json"
        self.row = {
            "package": "example",
            "version": "1.2.3",
            "advisory": "GHSA-example",
            "owner": "maintainer",
            "reason": "Upstream patch pending",
            "review_by": "2027-01-12",
        }
        self.legacy = ["adverse", "other", "archived"]
        self.data = {"uv_audit": [self.legacy], "uv_audit_exceptions": [self.row]}
        self.exact = uv_audit.AuditFinding("vuln", "example", "1.2.3", "GHSA-example")
        self.old = uv_audit.AuditFinding("adverse", "other", "", "archived")

    def check(self, findings, *flags, today=date(2027, 1, 11)) -> int:
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        with (
            mock.patch.object(sys, "argv", ["audit", "--baseline", str(self.path), *flags]),
            mock.patch.object(uv_audit, "run_uv_audit", return_value=findings) as scan,
            mock.patch.object(uv_audit, "datetime") as clock,
        ):
            clock.now.return_value.date.return_value = today
            result = uv_audit.main()
            scan.assert_called_once_with(uv_audit.ROOT, uv_bin="uv")
            return result

    def test_only_exact_vulnerability_passes(self) -> None:
        self.assertEqual(self.check([self.old, self.exact]), 0)
        self.assertEqual(self.check([self.exact], "--no-baseline"), 1)
        for change in (
            {"version": "1.2.4"},
            {"version": ""},
            {"identifier": "GHSA-new"},
            {"package": "other"},
            {"kind": "adverse"},
        ):
            with self.subTest(change=change):
                self.assertEqual(self.check([self.exact, replace(self.exact, **change)]), 1)

    def test_expires_on_review_date(self) -> None:
        for day in (12, 13):
            self.assertEqual(self.check([self.exact], today=date(2027, 1, day)), 1)
        self.assertEqual(self.check([self.old], today=date(2027, 1, 12)), 0)

    def test_refresh_never_promotes_a_temporary_acceptance(self) -> None:
        self.assertEqual(self.check([self.exact, self.old], "--update-baseline"), 0)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), self.data)
        for finding in (replace(self.exact, version="1.2.4"), replace(self.exact, identifier="GHSA-new")):
            with self.assertRaises(ValueError):
                self.check([finding], "--update-baseline")
        with self.assertRaises(ValueError):
            self.check([self.exact], "--update-baseline", today=date(2027, 1, 12))
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), self.data)

    def test_invalid_or_overlapping_rules_are_rejected(self) -> None:
        for field in self.row:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.data["uv_audit_exceptions"] = [dict(self.row, **{field: " "})]
                self.check([self.exact])
        for invalid in (None, [dict(self.row, review_by="unknown")], [self.row, self.row]):
            with self.assertRaises(ValueError):
                self.data["uv_audit_exceptions"] = invalid
                self.check([self.exact])
        self.data["uv_audit_exceptions"] = [self.row]
        self.data["uv_audit"].append(["vuln", "example", "GHSA-example"])
        with self.assertRaises(ValueError):
            self.check([self.exact])


class LockfileLicenseAuditTests(unittest.TestCase):
    def test_classifies_spdx_expressions_classifiers_and_dual_licenses(self) -> None:
        self.assertEqual(lock_lic.classify_pypi_metadata("foo", {"license_expression": "MIT"})[0], None)
        self.assertEqual(lock_lic.classify_pypi_metadata("foo", {"license_expression": "MIT OR GPL-3.0-only"})[0], None)
        self.assertEqual(
            lock_lic.classify_pypi_metadata("foo", {"license_expression": "GPL-3.0-or-later WITH GCC-exception-3.1"})[
                0
            ],
            None,
        )
        self.assertEqual(
            lock_lic.classify_pypi_metadata("foo", {"license_expression": "GPL-3.0-only"})[0],
            "disallowed-copyleft",
        )
        self.assertEqual(
            lock_lic.classify_pypi_metadata("foo", {"license_expression": "AGPL-3.0-or-later"})[0],
            "disallowed-copyleft",
        )
        self.assertEqual(
            lock_lic.classify_pypi_metadata("foo", {"license_expression": "CC-BY-NC-4.0"})[0],
            "disallowed-copyleft",
        )
        self.assertEqual(
            lock_lic.classify_pypi_metadata("foo", {"license_expression": "LGPL-3.0-only"})[0],
            "lgpl-dependency",
        )
        self.assertEqual(
            lock_lic.classify_pypi_metadata(
                "foo",
                {"classifiers": ["License :: OSI Approved :: GNU General Public License v3 (GPLv3)"]},
            )[0],
            "disallowed-copyleft",
        )
        self.assertEqual(
            lock_lic.classify_pypi_metadata(
                "foo",
                {
                    "classifiers": [
                        "License :: OSI Approved :: Apache Software License",
                        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
                    ]
                },
            )[0],
            None,
        )
        self.assertEqual(
            lock_lic.classify_pypi_metadata(
                "nvidia-cudnn-cu13",
                {"license": "NVIDIA Proprietary Non-Commercial"},
            )[0],
            None,
        )

    def test_audit_lockfiles_and_non_baselinable_copyleft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "uv.lock").write_text(
                '[[package]]\nname = "bad-gpl"\nversion = "1.0.0"\n'
                'source = { registry = "https://pypi.org/simple" }\n\n'
                '[[package]]\nname = "some-lgpl"\nversion = "2.0.0"\n'
                'source = { registry = "https://pypi.org/simple" }\n',
                encoding="utf-8",
            )
            fake_meta = {
                ("bad-gpl", "1.0.0"): {"license_expression": "GPL-3.0-only"},
                ("some-lgpl", "2.0.0"): {"license_expression": "LGPL-3.0-only"},
            }
            findings, count = lock_lic.audit_lockfiles(root, fetcher=lambda n, v: fake_meta[(n, v)])
            self.assertEqual(count, 2)
            self.assertEqual(
                {(f.lockfile, f.rule, f.package) for f in findings},
                {
                    ("uv.lock", "disallowed-copyleft", "bad-gpl"),
                    ("uv.lock", "lgpl-dependency", "some-lgpl"),
                },
            )


if __name__ == "__main__":
    unittest.main()
