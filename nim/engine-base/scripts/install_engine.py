#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Install patched vLLM artifacts and write engine-base provenance."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
from pathlib import Path


NATIVE_NAME = "_C_stable_libtorch.abi3.so"
PYTHON_FILES = (
    "vllm/multimodal/video_prune/evs.py",
    "vllm/v1/worker/gpu/model_states/mm_pruning.py",
    "vllm/model_executor/model_loader/weight_utils.py",
    "vllm/v1/spec_decode/dflash.py",
    "vllm/v1/spec_decode/llm_base_proposer.py",
    "vllm/v1/spec_decode/utils.py",
)
REQUIRED_ENV = (
    "DYNAMO_BASE_IMAGE",
    "VLLM_TAG",
    "VLLM_COMMIT",
    "VLLM_OMNI_COMMIT",
    "VLLM_OMNI_VERSION",
    "DIFFUSERS_VERSION",
    "TRANSFORMERS_VERSION",
    "SAGEATTENTION_VERSION",
    "SAGEATTENTION_COMMIT",
    "SAGEATTENTION_PATCH_SHA256",
    "SAGEATTENTION_REPOSITORY",
    "SAGEATTN3_VERSION",
    "SAGEATTN3_CUDA_ARCH_LIST",
    "CUTLASS_COMMIT",
    "SAGEATTENTION_CUDA_ARCH_LIST",
    "DFLASH_PATCH_SHA256",
    "DFLASH_DISCARDED_REQUEST_PATCH_SHA256",
    "DFLASH_BACKUP_PATCH_SHA256",
    "STABLE_LIBTORCH_ONLY_PATCH_SHA256",
    "EVS_MROPE_PATCH_SHA256",
    "MMAP_READONLY_PATCH_SHA256",
    "ENGINE_BASE_VERSION",
)
OMNI_COSMOS_PIPELINE = (
    "vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py"
)
OMNI_FORK_MARKERS = {
    OMNI_COSMOS_PIPELINE: (
        "return _cosmos3_media_output(",
        "preserve_input_dtype=True,",
        "self._set_mixed_precision_step(step_index, len(timesteps))",
        "sampling_dtype: ClassVar[torch.dtype] = torch.float32",
        "return _to_sampling_dtype(prediction)",
        "def _begin_cache_evaluation(",
        "self._begin_cache_evaluation(branches)",
    ),
    "vllm_omni/diffusion/cache/seacache/backend.py": (
        "class SeaCacheBackend(CacheBackend):",
        "pipeline._cache_begin_step = hook.begin_step",
    ),
    "vllm_omni/diffusion/cache/seacache/hook.py": (
        "class SeaCacheRootHook(ModelHook):",
        "def begin_step(",
        "if branches != self._active_branches or self._last_evaluation_step != step - 1:",
    ),
    "vllm_omni/diffusion/cache/teacache/extractors.py": (
        '"sea_cache_latents": [hidden_states]',
    ),
    "vllm_omni/diffusion/models/cosmos3/mixed_precision/checkpoint.py": (
        "def resolve_mixed_precision_config(",
    ),
    "vllm_omni/diffusion/models/cosmos3/mixed_precision/runtime.py": (
        "class Cosmos3MixedPrecisionRuntime:",
    ),
    "vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py": (
        "self.mixed_precision_runtime.install(self)",
    ),
    "vllm_omni/diffusion/diffusion_engine.py": (
        "self._unclaimed_async_outputs: dict[asyncio.Queue[DiffusionOutput], set[str]] = {}",
    ),
    "vllm_omni/diffusion/executor/multiproc_executor.py": (
        "class _DropPlaceholder(concurrent.futures.Future):",
        'raise EngineDeadError(f"Result pump thread {thread.name} is dead")',
    ),
    "vllm_omni/entrypoints/async_omni.py": (
        "final_stage_id=final_stage_id_for_e2e,",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_root(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"installed package is missing: {name}")
    roots = list(spec.submodule_search_locations)
    if len(roots) != 1:
        raise RuntimeError(f"expected one installed {name} root, found {roots}")
    return Path(roots[0]).resolve()


def attention_wheel_provenance(name: str, wheel: Path) -> dict:
    distribution = importlib.metadata.distribution(name)
    files = {
        str(path): sha256(Path(distribution.locate_file(path)))
        for path in distribution.files or ()
        if str(path).endswith((".py", ".so"))
    }
    if not any(path.endswith(".so") for path in files):
        raise RuntimeError(f"{name} wheel contains no native kernels")
    return {
        "version": distribution.version,
        "wheel_sha256": sha256(wheel),
        "installed_files": files,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--omni-wheel", type=Path, required=True)
    parser.add_argument("--sageattention-wheel", type=Path, required=True)
    parser.add_argument("--sageattn3-wheel", type=Path, required=True)
    parser.add_argument("--dependency-report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    values = {name: os.environ.get(name, "") for name in REQUIRED_ENV}
    missing = sorted(name for name, value in values.items() if not value)
    if missing:
        raise RuntimeError(f"required build metadata is missing: {missing}")

    expected_versions = {
        "vllm": values["VLLM_TAG"].removeprefix("v"),
        "vllm-omni": values["VLLM_OMNI_VERSION"],
        "diffusers": values["DIFFUSERS_VERSION"],
        "transformers": values["TRANSFORMERS_VERSION"],
        "sageattention": values["SAGEATTENTION_VERSION"],
        "sageattn3": values["SAGEATTN3_VERSION"],
    }
    actual_versions = {
        name: importlib.metadata.version(name) for name in expected_versions
    }
    if actual_versions != expected_versions:
        raise RuntimeError(
            "engine package versions do not match the Dockerfile pins: "
            f"actual={actual_versions}, expected={expected_versions}"
        )

    dependency_report_path = args.dependency_report.resolve()
    if not dependency_report_path.is_file():
        raise RuntimeError(
            f"dependency verification report is missing: {dependency_report_path}"
        )
    dependency_report = json.loads(dependency_report_path.read_text())
    if dependency_report.get("schema_version") != 2:
        raise RuntimeError("unsupported dependency verification report schema")
    if dependency_report.get("mode") != "verify":
        raise RuntimeError("dependency report was not produced in verify mode")
    if dependency_report.get("status") != "verified":
        raise RuntimeError("dependency verification did not pass")
    closure = dependency_report.get("closure", {})
    post_install = dependency_report.get("post_install", {})
    required_absent = dependency_report.get("required_absent", {})
    override_contract = dependency_report.get("overrides", {})
    preserved_versions = dependency_report.get("preserved_versions", {})
    if closure.get("root") != f'vllm-omni[fa4]=={values["VLLM_OMNI_VERSION"]}':
        raise RuntimeError("dependency closure root differs from the Omni pin")
    if closure.get("unsatisfied"):
        raise RuntimeError("vLLM-Omni dependency closure is not satisfied")
    if post_install.get("new_global_unsatisfied"):
        raise RuntimeError("Omni overlay introduced a new global dependency defect")
    expected_absent = {"opencv-python-headless", "torchcodec"}
    if set(required_absent.get("names", ())) != expected_absent:
        raise RuntimeError("dependency report lacks the intentional absence contract")
    if required_absent.get("unexpectedly_present"):
        raise RuntimeError("an intentionally absent media package was installed")
    if (
        not isinstance(preserved_versions, dict)
        or set(preserved_versions) != {"actual", "changed", "expected"}
    ):
        raise RuntimeError("dependency report has invalid preserved package state")
    expected_preserved = preserved_versions["expected"]
    actual_preserved = preserved_versions["actual"]
    if (
        not isinstance(expected_preserved, dict)
        or set(expected_preserved) != {"torch", "nvidia-nccl-cu13", "apache-tvm-ffi"}
        or not all(
            isinstance(version, str) and version
            for version in expected_preserved.values()
        )
        or not isinstance(actual_preserved, dict)
    ):
        raise RuntimeError("dependency report lacks the preserved base packages")
    if (
        actual_preserved != expected_preserved
        or preserved_versions["changed"] != []
    ):
        raise RuntimeError("a preserved base package changed during Omni install")
    for name, expected_version in expected_preserved.items():
        if importlib.metadata.version(name) != expected_version:
            raise RuntimeError(f"preserved package version differs: {name}")
    expected_override_requirements = [
        "apache-tvm-ffi==0.1.11",
        f'nvidia-nccl-cu13=={expected_preserved["nvidia-nccl-cu13"]}'
    ]
    if (
        not isinstance(override_contract, dict)
        or set(override_contract) != {"requirements", "sha256"}
        or override_contract.get("requirements")
        != expected_override_requirements
        or not isinstance(override_contract.get("sha256"), str)
        or len(override_contract["sha256"]) != 64
    ):
        raise RuntimeError("dependency report has an invalid uv override contract")
    override_path = Path(os.environ.get("UV_OVERRIDE", ""))
    if (
        override_path != Path("/etc/uv-overrides.txt")
        or not override_path.is_file()
        or sha256(override_path) != override_contract["sha256"]
    ):
        raise RuntimeError("installed uv override differs from dependency report")

    staging_root = args.staging_root.resolve()
    native_provenance_path = staging_root / "provenance.json"
    staged_native = staging_root / "vllm" / NATIVE_NAME
    if not native_provenance_path.is_file() or not staged_native.is_file():
        raise RuntimeError("target-only native build output is incomplete")
    native_provenance = json.loads(native_provenance_path.read_text())
    if native_provenance.get("source_commit") != values["VLLM_COMMIT"]:
        raise RuntimeError("native build source commit does not match VLLM_COMMIT")
    if sha256(staged_native) != native_provenance["native_extension"]["sha256"]:
        raise RuntimeError("staged native extension differs from build provenance")

    share_root = Path("/usr/share/cosmos3-engine-base")
    dflash_patch = (
        share_root / "patches/dflash-qwen3vl-mrope-runtime-rmsnorm-rounding.patch"
    )
    dflash_discarded_request_patch = (
        share_root / "patches/dflash-discarded-request-kv.patch"
    )
    target_only_patch = share_root / "patches/stable-libtorch-only.patch"
    dflash_backup_patch = share_root / "patches/dflash-partial-prefill-backup.patch"
    evs_patch = share_root / "patches/evs-mrope-chunk-boundary.patch"
    mmap_patch = share_root / "patches/mmap-readonly-cosmos3.patch"
    patch_hashes = {
        "dflash": sha256(dflash_patch),
        "dflash_discarded_request_kv": sha256(dflash_discarded_request_patch),
        "dflash_partial_prefill_backup": sha256(dflash_backup_patch),
        "stable_libtorch_only": sha256(target_only_patch),
        "evs_mrope_chunk_boundary": sha256(evs_patch),
        "mmap_readonly": sha256(mmap_patch),
    }
    expected_patch_hashes = {
        "dflash": values["DFLASH_PATCH_SHA256"],
        "dflash_discarded_request_kv": values[
            "DFLASH_DISCARDED_REQUEST_PATCH_SHA256"
        ],
        "stable_libtorch_only": values["STABLE_LIBTORCH_ONLY_PATCH_SHA256"],
        "dflash_partial_prefill_backup": values["DFLASH_BACKUP_PATCH_SHA256"],
        "evs_mrope_chunk_boundary": values["EVS_MROPE_PATCH_SHA256"],
        "mmap_readonly": values["MMAP_READONLY_PATCH_SHA256"],
    }
    if patch_hashes != expected_patch_hashes:
        raise RuntimeError(
            "installed source patches do not match Dockerfile pins: "
            f"actual={patch_hashes}, expected={expected_patch_hashes}"
        )

    installed_vllm = package_root("vllm")
    installed_native = installed_vllm / NATIVE_NAME
    if not installed_native.is_file():
        raise RuntimeError(f"Dynamo base is missing {installed_native}")
    base_native_sha256 = sha256(installed_native)
    patched_native_sha256 = sha256(staged_native)
    if base_native_sha256 == patched_native_sha256:
        raise RuntimeError("rebuilt native extension is identical to the stock base")
    shutil.copy2(staged_native, installed_native)
    installed_native.chmod(0o755)

    installed_files = {f"vllm/{NATIVE_NAME}": sha256(installed_native)}
    for relative_path in PYTHON_FILES:
        staged_path = staging_root / "python" / relative_path
        installed_path = installed_vllm.parent / relative_path
        if not staged_path.is_file() or not installed_path.parent.is_dir():
            raise RuntimeError(f"cannot install patched Python file {relative_path}")
        shutil.copy2(staged_path, installed_path)
        if sha256(staged_path) != sha256(installed_path):
            raise RuntimeError(f"installed Python file differs: {relative_path}")
        installed_files[relative_path] = sha256(installed_path)

    omni_root = package_root("vllm_omni")
    omni_package_parent = omni_root.parent
    for relative_path, markers in OMNI_FORK_MARKERS.items():
        installed_path = omni_package_parent / relative_path
        if not installed_path.is_file():
            raise RuntimeError(f"fork source file is missing: {installed_path}")
        source = installed_path.read_text()
        missing_markers = [marker for marker in markers if marker not in source]
        if missing_markers:
            raise RuntimeError(
                f"installed Omni file {relative_path} lacks pinned fork behavior: "
                f"{missing_markers}"
            )
    omni_pipeline = omni_package_parent / OMNI_COSMOS_PIPELINE

    omni_wheel = args.omni_wheel.resolve()
    if not omni_wheel.is_file():
        raise RuntimeError(f"Omni wheel is missing: {omni_wheel}")

    python_distributions = sorted(
        (
            {
                "name": str(distribution.metadata.get("Name") or ""),
                "version": distribution.version,
            }
            for distribution in importlib.metadata.distributions()
            if distribution.metadata.get("Name")
        ),
        key=lambda item: (item["name"].lower(), item["version"]),
    )

    manifest = {
        "schema_version": 1,
        "engine_base": {
            "version": values["ENGINE_BASE_VERSION"],
        },
        "dynamo": {"image": values["DYNAMO_BASE_IMAGE"]},
        "vllm": {
            "tag": values["VLLM_TAG"],
            "commit": values["VLLM_COMMIT"],
            "version": actual_versions["vllm"],
            "patches": patch_hashes,
            "native_build": native_provenance,
            "native_base_sha256": base_native_sha256,
            "native_installed_sha256": patched_native_sha256,
            "installed_files": installed_files,
        },
        "vllm_omni": {
            "commit": values["VLLM_OMNI_COMMIT"],
            "version": actual_versions["vllm-omni"],
            "wheel_sha256": sha256(omni_wheel),
            "cosmos_pipeline_sha256": sha256(omni_pipeline),
        },
        "sageattention": {
            **attention_wheel_provenance("sageattention", args.sageattention_wheel),
            "repository": values["SAGEATTENTION_REPOSITORY"],
            "commit": values["SAGEATTENTION_COMMIT"],
            "patch_sha256": values["SAGEATTENTION_PATCH_SHA256"],
            "cuda_arch_list": values["SAGEATTENTION_CUDA_ARCH_LIST"],
        },
        "sageattn3": {
            **attention_wheel_provenance("sageattn3", args.sageattn3_wheel),
            "repository": values["SAGEATTENTION_REPOSITORY"],
            "commit": values["SAGEATTENTION_COMMIT"],
            "patch_sha256": values["SAGEATTENTION_PATCH_SHA256"],
            "cuda_arch_list": values["SAGEATTN3_CUDA_ARCH_LIST"],
            "cutlass_commit": values["CUTLASS_COMMIT"],
        },
        "dependencies": {
            "diffusers": actual_versions["diffusers"],
            "transformers": actual_versions["transformers"],
            "verification": {
                "baseline_global_unsatisfied_count": len(
                    dependency_report["baseline"]["global_unsatisfied"]
                ),
                "baseline_global_unsatisfied_fingerprint": dependency_report[
                    "baseline"
                ]["global_unsatisfied_fingerprint"],
                "closure_distribution_count": len(closure["distributions"]),
                "closure_requirements_checked": closure["requirements_checked"],
                "closure_root": closure["root"],
                "post_global_unsatisfied_count": len(
                    post_install["global_unsatisfied"]
                ),
                "report_path": str(dependency_report_path),
                "report_sha256": sha256(dependency_report_path),
                "required_absent": required_absent["names"],
                "preserved_versions": expected_preserved,
                "override_requirements": override_contract["requirements"],
                "override_sha256": override_contract["sha256"],
                "resolved_global_unsatisfied_count": len(
                    post_install["resolved_global_unsatisfied"]
                ),
                "status": dependency_report["status"],
            },
            "python_distributions": python_distributions,
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        "Installed Cosmos3 engine artifacts: "
        f"vLLM {actual_versions['vllm']} at {values['VLLM_COMMIT']}, "
        f"vLLM-Omni {actual_versions['vllm-omni']} at "
        f"{values['VLLM_OMNI_COMMIT']}"
    )


if __name__ == "__main__":
    main()
