# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests for the engine overlay dependency boundary."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "verify_python_dependencies.py"
SPEC = importlib.util.spec_from_file_location(
    "cosmos3_engine_dependency_verifier", MODULE_PATH
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot import {MODULE_PATH}")
DEPENDENCIES = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DEPENDENCIES
SPEC.loader.exec_module(DEPENDENCIES)


def distribution(
    name: str,
    version: str,
    *requirements: str,
    extras: tuple[str, ...] = (),
):
    return DEPENDENCIES.DistributionInfo(
        name=name,
        version=version,
        requirements=tuple(requirements),
        provided_extras=frozenset(extras),
    )


def environment(*distributions):
    return {item.canonical_name: item for item in distributions}


class DependencyVerifierTests(unittest.TestCase):
    def test_uv_override_is_effective_and_base_packages_are_preserved(
        self,
    ) -> None:
        torch = distribution(
            "torch", "2.13.0+cu130", "nvidia-nccl-cu13==2.29.7"
        )
        nccl = distribution("nvidia-nccl-cu13", "2.30.7")
        ffi = distribution("apache-tvm-ffi", "0.1.11")
        base = environment(torch, nccl, ffi)
        overlay = environment(
            torch,
            nccl,
            ffi,
            distribution("flash-attn-4", "4.0.0b33", "apache-tvm-ffi>=0.1.12,<0.2"),
            distribution("accelerate", "1.12.0", "torch>=2.0.0"),
            distribution(
                "vllm-omni", "0.28.0", "accelerate==1.12.0", "flash-attn-4==4.0.0b33"
            ),
        )

        with tempfile.TemporaryDirectory() as directory:
            override_path = Path(directory) / "uv-overrides.txt"
            override_path.write_text("apache-tvm-ffi==0.1.11\nnvidia-nccl-cu13==2.30.7\n")
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=base
            ):
                DEPENDENCIES.snapshot(
                    baseline_path,
                    overrides_path=override_path,
                    preserve=("torch", "nvidia-nccl-cu13", "apache-tvm-ffi"),
                )
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=overlay
            ):
                report = DEPENDENCIES.verify(
                    baseline_path,
                    "vllm-omni",
                    report_path,
                    overrides_path=override_path,
                )

        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["closure"]["unsatisfied"], [])
        self.assertEqual(
            report["overrides"]["requirements"],
            ["apache-tvm-ffi==0.1.11", "nvidia-nccl-cu13==2.30.7"],
        )
        self.assertEqual(report["preserved_versions"]["changed"], [])
        self.assertEqual(
            report["preserved_versions"]["actual"],
            {
                "apache-tvm-ffi": "0.1.11",
                "nvidia-nccl-cu13": "2.30.7",
                "torch": "2.13.0+cu130",
            },
        )

    def test_unsatisfied_uv_override_fails_omni_closure(self) -> None:
        installed = environment(
            distribution(
                "vllm-omni", "0.28.0", "accelerate==1.12.0"
            ),
            distribution("accelerate", "1.12.0", "torch>=2.0.0"),
            distribution(
                "torch", "2.13.0+cu130", "nvidia-nccl-cu13==2.29.7"
            ),
            distribution("nvidia-nccl-cu13", "2.29.7"),
        )

        with tempfile.TemporaryDirectory() as directory:
            override_path = Path(directory) / "uv-overrides.txt"
            override_path.write_text("nvidia-nccl-cu13==2.30.7\n")
            overrides, _ = DEPENDENCIES.load_overrides(override_path)
            closure = DEPENDENCIES.verify_closure(
                "vllm-omni", installed, overrides=overrides
            )

        self.assertEqual(len(closure["unsatisfied"]), 1)
        self.assertEqual(
            closure["unsatisfied"][0]["dependency"], "nvidia-nccl-cu13"
        )
        self.assertEqual(
            closure["unsatisfied"][0]["requirement"],
            "nvidia-nccl-cu13==2.30.7",
        )

    def test_override_cannot_weaken_explicit_closure_root(self) -> None:
        installed = environment(distribution("vllm-omni", "0.27.0"))
        overrides = {
            "vllm-omni": DEPENDENCIES.Requirement("vllm-omni==0.27.0")
        }

        closure = DEPENDENCIES.verify_closure(
            "vllm-omni==0.28.0", installed, overrides=overrides
        )

        self.assertEqual(len(closure["unsatisfied"]), 1)
        self.assertEqual(
            closure["unsatisfied"][0]["requirement"],
            "vllm-omni==0.28.0",
        )

    def test_override_requires_version_and_rejects_extras_and_urls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            override_path = Path(directory) / "uv-overrides.txt"
            for override in (
                "nvidia-nccl-cu13",
                "nvidia-nccl-cu13[extra]==2.30.7",
                "nvidia-nccl-cu13 @ https://example.invalid/nccl.whl",
            ):
                with self.subTest(override=override):
                    override_path.write_text(override + "\n")
                    with self.assertRaisesRegex(
                        RuntimeError, "version specifier without extras"
                    ):
                        DEPENDENCIES.load_overrides(override_path)

    def test_marker_selects_one_platform_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            override_path = Path(directory) / "uv-overrides.txt"
            override_path.write_text(
                "nvidia-nccl-cu13==2.30.7; platform_machine == 'x86_64'\n"
                "nvidia-nccl-cu13==2.31.0; platform_machine == 'aarch64'\n"
            )
            marker_environment = {
                **DEPENDENCIES.default_environment(),
                "platform_machine": "x86_64",
            }
            overrides, contract = DEPENDENCIES.load_overrides(
                override_path, marker_environment
            )

        self.assertEqual(
            str(overrides["nvidia-nccl-cu13"]),
            'nvidia-nccl-cu13==2.30.7; platform_machine == "x86_64"',
        )
        self.assertEqual(
            contract["requirements"], [str(next(iter(overrides.values())))]
        )

    def test_changed_preserved_distribution_fails(self) -> None:
        base = environment(
            distribution("torch", "2.13.0+cu130"),
            distribution("nvidia-nccl-cu13", "2.30.7"),
        )
        overlay = environment(
            distribution("torch", "2.13.0+cu130"),
            distribution("nvidia-nccl-cu13", "2.29.7"),
            distribution("vllm-omni", "0.28.0"),
        )

        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=base
            ):
                DEPENDENCIES.snapshot(
                    baseline_path,
                    preserve=("torch", "nvidia-nccl-cu13"),
                )
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=overlay
            ):
                report = DEPENDENCIES.verify(
                    baseline_path, "vllm-omni", report_path
                )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(
            report["preserved_versions"]["changed"],
            [
                {
                    "actual": "2.29.7",
                    "expected": "2.30.7",
                    "name": "nvidia-nccl-cu13",
                }
            ],
        )

    def test_changed_override_file_is_rejected(self) -> None:
        installed = environment(distribution("vllm-omni", "0.28.0"))

        with tempfile.TemporaryDirectory() as directory:
            override_path = Path(directory) / "uv-overrides.txt"
            override_path.write_text("nvidia-nccl-cu13==2.30.7\n")
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=installed
            ):
                DEPENDENCIES.snapshot(
                    baseline_path, overrides_path=override_path
                )
            override_path.write_text("nvidia-nccl-cu13==2.29.7\n")
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=installed
            ):
                with self.assertRaisesRegex(RuntimeError, "contract changed"):
                    DEPENDENCIES.verify(
                        baseline_path,
                        "vllm-omni",
                        report_path,
                        overrides_path=override_path,
                    )

    def test_inherited_global_issues_are_allowed_when_omni_closure_is_clean(
        self,
    ) -> None:
        vllm = distribution(
            "vllm",
            "0.28.0",
            "opencv-python-headless>=4.13.0",
            "torchcodec>=0.14",
        )
        base = environment(vllm)
        overlay = environment(
            vllm,
            distribution("vllm-omni", "0.28.0", "diffusers==0.40.0"),
            distribution("diffusers", "0.40.0"),
        )

        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=base
            ):
                DEPENDENCIES.snapshot(baseline_path)
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=overlay
            ):
                report = DEPENDENCIES.verify(
                    baseline_path, "vllm-omni", report_path
                )

        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["closure"]["unsatisfied"], [])
        self.assertEqual(
            report["post_install"]["new_global_unsatisfied"], []
        )
        self.assertEqual(
            {
                issue["dependency"]
                for issue in report["post_install"]["global_unsatisfied"]
            },
            {"opencv-python-headless", "torchcodec"},
        )

    def test_new_global_issue_fails_even_outside_omni_closure(self) -> None:
        base = environment(distribution("vllm", "0.28.0"))
        overlay = environment(
            distribution("vllm", "0.28.0"),
            distribution("vllm-omni", "0.28.0"),
            distribution("new-overlay-package", "1.0", "missing-package>=2"),
        )

        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=base
            ):
                DEPENDENCIES.snapshot(baseline_path)
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=overlay
            ):
                report = DEPENDENCIES.verify(
                    baseline_path, "vllm-omni", report_path
                )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(
            [
                issue["dependency"]
                for issue in report["post_install"]["new_global_unsatisfied"]
            ],
            ["missing-package"],
        )

    def test_omni_closure_must_be_clean_even_for_an_inherited_issue(self) -> None:
        shared = distribution("shared", "1.0", "missing-runtime>=1")
        base = environment(shared)
        overlay = environment(
            shared,
            distribution("vllm-omni", "0.28.0", "shared==1.0"),
        )

        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=base
            ):
                DEPENDENCIES.snapshot(baseline_path)
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=overlay
            ):
                report = DEPENDENCIES.verify(
                    baseline_path, "vllm-omni", report_path
                )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(
            report["post_install"]["new_global_unsatisfied"], []
        )
        self.assertEqual(
            [issue["dependency"] for issue in report["closure"]["unsatisfied"]],
            ["missing-runtime"],
        )

    def test_dependency_extras_are_propagated_recursively(self) -> None:
        installed = environment(
            distribution(
                "vllm-omni", "0.28.0", "imageio[ffmpeg]>=2.37.2"
            ),
            distribution(
                "imageio",
                "2.37.2",
                'imageio-ffmpeg>=0.6; extra == "ffmpeg"',
                extras=("ffmpeg",),
            ),
        )

        closure = DEPENDENCIES.verify_closure("vllm-omni", installed)

        self.assertEqual(
            [issue["dependency"] for issue in closure["unsatisfied"]],
            ["imageio-ffmpeg"],
        )
        imageio_state = next(
            item for item in closure["distributions"] if item["name"] == "imageio"
        )
        self.assertEqual(imageio_state["active_extras"], ["ffmpeg"])

    def test_unselected_optional_extra_is_not_part_of_closure(self) -> None:
        installed = environment(
            distribution("vllm-omni", "0.28.0", "imageio>=2.37.2"),
            distribution(
                "imageio",
                "2.37.2",
                'imageio-ffmpeg>=0.6; extra == "ffmpeg"',
                extras=("ffmpeg",),
            ),
        )

        closure = DEPENDENCIES.verify_closure("vllm-omni", installed)

        self.assertEqual(closure["unsatisfied"], [])

    def test_environment_markers_and_version_constraints_are_enforced(self) -> None:
        installed = environment(
            distribution(
                "vllm-omni",
                "0.28.0",
                'cuda-helper>=2; platform_machine == "x86_64"',
            ),
            distribution("cuda-helper", "1.0"),
        )
        arm_environment = {
            **DEPENDENCIES.default_environment(),
            "platform_machine": "aarch64",
        }
        amd_environment = {
            **DEPENDENCIES.default_environment(),
            "platform_machine": "x86_64",
        }

        self.assertEqual(
            DEPENDENCIES.verify_closure(
                "vllm-omni", installed, arm_environment
            )["unsatisfied"],
            [],
        )
        amd_issues = DEPENDENCIES.verify_closure(
            "vllm-omni", installed, amd_environment
        )["unsatisfied"]
        self.assertEqual(len(amd_issues), 1)
        self.assertEqual(amd_issues[0]["reason"], "version-mismatch")

    def test_requested_but_undeclared_extra_is_rejected(self) -> None:
        installed = environment(
            distribution("vllm-omni", "0.28.0", "imageio[ffmpeg]>=2"),
            distribution("imageio", "2.37.2"),
        )

        issues = DEPENDENCIES.verify_closure(
            "vllm-omni", installed
        )["unsatisfied"]

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["reason"], "missing-extra:ffmpeg")

    def test_extra_reached_after_plain_dependency_is_still_checked(self) -> None:
        installed = environment(
            distribution(
                "vllm-omni",
                "0.28.0",
                "imageio>=2",
                "adapter==1",
            ),
            distribution("adapter", "1", "imageio[ffmpeg]>=2"),
            distribution(
                "imageio",
                "2.37.2",
                'imageio-ffmpeg>=0.6; extra == "ffmpeg"',
                extras=("ffmpeg",),
            ),
        )

        closure = DEPENDENCIES.verify_closure("vllm-omni", installed)

        self.assertEqual(
            [issue["dependency"] for issue in closure["unsatisfied"]],
            ["imageio-ffmpeg"],
        )
        imageio_states = [
            tuple(item["active_extras"])
            for item in closure["distributions"]
            if item["name"] == "imageio"
        ]
        self.assertEqual(imageio_states, [("ffmpeg",)])

    def test_same_version_changed_owner_contract_is_not_grandfathered(self) -> None:
        base = environment(
            distribution("inherited-package", "1.0", "missing-runtime>=1")
        )
        overlay = environment(
            distribution(
                "inherited-package",
                "1.0",
                "missing-runtime>=1",
                "new-requirement>=1",
            ),
            distribution("vllm-omni", "0.28.0"),
            distribution("new-requirement", "1.0"),
        )

        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=base
            ):
                DEPENDENCIES.snapshot(baseline_path)
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=overlay
            ):
                report = DEPENDENCIES.verify(
                    baseline_path, "vllm-omni", report_path
                )

        new_issues = report["post_install"]["new_global_unsatisfied"]
        self.assertEqual(report["status"], "failed")
        self.assertEqual(len(new_issues), 1)
        self.assertEqual(new_issues[0]["dependency"], "missing-runtime")

    def test_intentionally_absent_distribution_is_enforced(self) -> None:
        base = environment(distribution("vllm", "0.28.0"))
        overlay = environment(
            distribution("vllm", "0.28.0"),
            distribution("vllm-omni", "0.28.0"),
            distribution("torchcodec", "0.14.0"),
        )

        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=base
            ):
                DEPENDENCIES.snapshot(baseline_path)
            with mock.patch.object(
                DEPENDENCIES, "discover_environment", return_value=overlay
            ):
                report = DEPENDENCIES.verify(
                    baseline_path,
                    "vllm-omni",
                    report_path,
                    required_absent=("torchcodec",),
                )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(
            report["required_absent"]["unexpectedly_present"],
            [{"name": "torchcodec", "version": "0.14.0"}],
        )

    def test_tampered_baseline_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            report_path = Path(directory) / "report.json"
            baseline_path.write_text(
                json.dumps(
                    {
                        "global_unsatisfied": [],
                        "global_unsatisfied_fingerprint": "not-the-hash",
                        "mode": "snapshot",
                        "schema_version": DEPENDENCIES.SCHEMA_VERSION,
                    }
                )
            )
            with self.assertRaisesRegex(RuntimeError, "fingerprint"):
                DEPENDENCIES.verify(
                    baseline_path, "vllm-omni", report_path
                )


if __name__ == "__main__":
    unittest.main()
