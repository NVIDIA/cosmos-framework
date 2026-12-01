#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Fail closed when the installed Cosmos3 engine differs from provenance."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path


NATIVE_NAME = "_C_stable_libtorch.abi3.so"
PATCH_FILES = {
    "dflash": "dflash-qwen3vl-mrope-runtime-rmsnorm-rounding.patch",
    "dflash_discarded_request_kv": "dflash-discarded-request-kv.patch",
    "dflash_partial_prefill_backup": "dflash-partial-prefill-backup.patch",
    "stable_libtorch_only": "stable-libtorch-only.patch",
    "evs_mrope_chunk_boundary": "evs-mrope-chunk-boundary.patch",
    "mmap_readonly": "mmap-readonly-cosmos3.patch",
}
PYTHON_MARKERS = {
    "vllm/v1/worker/gpu/model_states/mm_pruning.py": (
        "def _window_features(",
        "self.encoder_cache.encoder_outputs[feature.identifier]",
        "delta -= start - int(prepend_anchor)",
    ),
    "vllm/multimodal/video_prune/evs.py": (
        "vision_start_indices[media_mask[following]]",
        "cursor = num_computed_tokens",
        "if mm_pos.shape[1] == 0:",
        "cursor = int(local_end)",
    ),
    "vllm/model_executor/model_loader/weight_utils.py": (
        "def _checkpoint_mmap_readonly_enabled()",
        "def _map_file_readonly(path: str)",
        "VLLM_CHECKPOINT_MMAP_READONLY",
    ),
    "vllm/v1/spec_decode/llm_base_proposer.py": (
        'if self.method == "dflash":',
        "self.backup_next_token_ids.np[:num_reqs].fill(",
    ),
    "vllm/v1/spec_decode/utils.py": (
        "(token_ids >= 0) & (token_ids < vocab_size) & token_mask",
        "has_valid_ctx = num_valid_ctx > 0",
        "mask=has_valid_ctx",
        "slot = tl.where(has_slot, slot, PAD_SLOT_ID)",
        "PAD_SLOT_ID: tl.constexpr = -1",
    ),
}
NATIVE_SYMBOL_MARKERS = (
    b"rms_norm_kernel",
    b"fused_add_rms_norm_kernel",
    b"rms_norm_static_fp8_quant_kernel",
    b"fused_add_rms_norm_static_fp8_quant_kernel",
)
REQUIRED_OPS = (
    "rms_norm",
    "fused_add_rms_norm",
    "rms_norm_static_fp8_quant",
    "fused_add_rms_norm_static_fp8_quant",
)
OMNI_PIPELINE = "vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py"
OMNI_FORK_MARKERS = {
    OMNI_PIPELINE: (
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
ENV_TO_MANIFEST = {
    "COSMOS3_ENGINE_BASE_VERSION": ("engine_base", "version"),
    "COSMOS3_ENGINE_BASE_DYNAMO_IMAGE": ("dynamo", "image"),
    "COSMOS3_ENGINE_BASE_VLLM_TAG": ("vllm", "tag"),
    "COSMOS3_ENGINE_BASE_VLLM_COMMIT": ("vllm", "commit"),
    "COSMOS3_ENGINE_BASE_VLLM_OMNI_COMMIT": ("vllm_omni", "commit"),
    "COSMOS3_ENGINE_BASE_VLLM_OMNI_VERSION": ("vllm_omni", "version"),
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/usr/share/cosmos3-engine-base/provenance.json"),
    )
    parser.add_argument(
        "--load-native",
        action="store_true",
        help="import the native extension and verify registered torch ops",
    )
    parser.add_argument(
        "--allow-missing-env",
        action="store_true",
        help="allow a scratch-flattened derivative to omit parent image ENV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.manifest.is_file():
        raise RuntimeError(f"engine provenance is missing: {args.manifest}")
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema_version") != 1:
        raise RuntimeError("unsupported engine provenance schema")
    if "@sha256:" not in manifest["dynamo"]["image"]:
        raise RuntimeError("Dynamo base is not digest-pinned")

    expected_versions = {
        "vllm": manifest["vllm"]["version"],
        "vllm-omni": manifest["vllm_omni"]["version"],
        "diffusers": manifest["dependencies"]["diffusers"],
        "transformers": manifest["dependencies"]["transformers"],
        "sageattention": manifest["sageattention"]["version"],
        "sageattn3": manifest["sageattn3"]["version"],
    }
    actual_versions = {
        name: importlib.metadata.version(name) for name in expected_versions
    }
    if actual_versions != expected_versions:
        raise RuntimeError(
            "installed engine package versions differ from provenance: "
            f"actual={actual_versions}, expected={expected_versions}"
        )

    for env_name, (section, key) in ENV_TO_MANIFEST.items():
        actual = os.environ.get(env_name)
        expected = manifest[section][key]
        if actual is None and args.allow_missing_env:
            continue
        if actual != expected:
            raise RuntimeError(
                f"{env_name} differs from provenance: {actual!r} != {expected!r}"
            )
    build_commit = os.environ.get("VLLM_BUILD_COMMIT")
    if not (build_commit is None and args.allow_missing_env) and (
        build_commit != manifest["vllm"]["commit"]
    ):
        raise RuntimeError("VLLM_BUILD_COMMIT differs from engine provenance")

    share_root = args.manifest.parent
    for name in ("sageattention", "sageattn3"):
        distribution = importlib.metadata.distribution(name)
        recorded = manifest[name]["installed_files"]
        installed = {str(path) for path in distribution.files or ()
                     if str(path).endswith((".py", ".so"))}
        if installed != set(recorded) or not any(path.endswith(".so") for path in installed):
            raise RuntimeError(f"{name} Python/native file inventory differs from provenance")
        for relative_path, expected_hash in recorded.items():
            if sha256(Path(distribution.locate_file(relative_path))) != expected_hash:
                raise RuntimeError(f"{name} installed file differs from provenance: {relative_path}")
    dependency_verification = manifest["dependencies"]["verification"]
    dependency_report_path = share_root / "dependency-verification.json"
    if dependency_verification["report_path"] != str(dependency_report_path):
        raise RuntimeError("dependency report path differs from provenance")
    if not dependency_report_path.is_file():
        raise RuntimeError("dependency verification report is missing")
    if sha256(dependency_report_path) != dependency_verification["report_sha256"]:
        raise RuntimeError("dependency verification report differs from provenance")
    dependency_report = json.loads(dependency_report_path.read_text())
    closure = dependency_report.get("closure", {})
    post_install = dependency_report.get("post_install", {})
    required_absent = dependency_report.get("required_absent", {})
    override_contract = dependency_report.get("overrides", {})
    preserved_versions = dependency_report.get("preserved_versions", {})
    if (
        not isinstance(preserved_versions, dict)
        or set(preserved_versions) != {"actual", "changed", "expected"}
    ):
        raise RuntimeError("recorded preserved package contract is invalid")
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
        raise RuntimeError("recorded preserved package contract is invalid")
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
        raise RuntimeError("recorded uv override contract is invalid")
    override_path = Path(os.environ.get("UV_OVERRIDE", ""))
    if (
        override_path != Path("/etc/uv-overrides.txt")
        or not override_path.is_file()
        or sha256(override_path) != override_contract["sha256"]
    ):
        raise RuntimeError("installed uv override differs from provenance")
    if (
        dependency_report.get("schema_version") != 2
        or dependency_report.get("mode") != "verify"
        or dependency_report.get("status") != "verified"
        or closure.get("unsatisfied")
        or post_install.get("new_global_unsatisfied")
        or required_absent.get("unexpectedly_present")
        or preserved_versions["changed"] != []
        or actual_preserved != expected_preserved
    ):
        raise RuntimeError("recorded dependency verification did not pass")
    for name, expected_version in expected_preserved.items():
        if importlib.metadata.version(name) != expected_version:
            raise RuntimeError(f"preserved package version differs: {name}")
    expected_dependency_verification = {
        "baseline_global_unsatisfied_count": len(
            dependency_report["baseline"]["global_unsatisfied"]
        ),
        "baseline_global_unsatisfied_fingerprint": dependency_report["baseline"][
            "global_unsatisfied_fingerprint"
        ],
        "closure_distribution_count": len(closure["distributions"]),
        "closure_requirements_checked": closure["requirements_checked"],
        "closure_root": closure["root"],
        "post_global_unsatisfied_count": len(
            post_install["global_unsatisfied"]
        ),
        "preserved_versions": expected_preserved,
        "override_requirements": override_contract["requirements"],
        "override_sha256": override_contract["sha256"],
        "report_path": str(dependency_report_path),
        "report_sha256": sha256(dependency_report_path),
        "required_absent": required_absent["names"],
        "resolved_global_unsatisfied_count": len(
            post_install["resolved_global_unsatisfied"]
        ),
        "status": dependency_report["status"],
    }
    if dependency_verification != expected_dependency_verification:
        raise RuntimeError("dependency verification summary differs from provenance")

    patch_hashes = {
        name: sha256(share_root / "patches" / filename)
        for name, filename in PATCH_FILES.items()
    }
    if patch_hashes != manifest["vllm"]["patches"]:
        raise RuntimeError("installed patch hashes differ from provenance")

    vllm_root = package_root("vllm")
    native_path = vllm_root / NATIVE_NAME
    native_sha256 = sha256(native_path)
    if native_sha256 != manifest["vllm"]["native_installed_sha256"]:
        raise RuntimeError("installed native extension differs from provenance")
    if native_sha256 == manifest["vllm"]["native_base_sha256"]:
        raise RuntimeError("stock native extension is still installed")
    native_bytes = native_path.read_bytes()
    missing_native_markers = [
        marker.decode()
        for marker in NATIVE_SYMBOL_MARKERS
        if marker not in native_bytes
    ]
    if missing_native_markers:
        raise RuntimeError(
            f"native extension lacks DFlash symbols: {missing_native_markers}"
        )

    for relative_path, markers in PYTHON_MARKERS.items():
        installed_path = vllm_root.parent / relative_path
        expected_hash = manifest["vllm"]["installed_files"][relative_path]
        if sha256(installed_path) != expected_hash:
            raise RuntimeError(f"installed file hash mismatch: {relative_path}")
        source = installed_path.read_text()
        missing = [marker for marker in markers if marker not in source]
        if missing:
            raise RuntimeError(f"{relative_path} lacks DFlash markers: {missing}")

    obsolete_sidecar = vllm_root / "_layernorm_patch.abi3.so"
    if obsolete_sidecar.exists():
        raise RuntimeError("obsolete DFlash sidecar is installed")

    omni_root = package_root("vllm_omni")
    omni_package_parent = omni_root.parent
    omni_pipeline = omni_package_parent / OMNI_PIPELINE
    if sha256(omni_pipeline) != manifest["vllm_omni"]["cosmos_pipeline_sha256"]:
        raise RuntimeError("installed Omni Cosmos3 pipeline differs from provenance")
    for relative_path, markers in OMNI_FORK_MARKERS.items():
        installed_path = omni_package_parent / relative_path
        if not installed_path.is_file():
            raise RuntimeError(f"fork source file is missing: {installed_path}")
        source = installed_path.read_text()
        missing_markers = [marker for marker in markers if marker not in source]
        if missing_markers:
            raise RuntimeError(
                f"installed Omni file {relative_path} lacks fork markers: "
                f"{missing_markers}"
            )

    if args.load_native:
        import torch
        import vllm._C_stable_libtorch  # noqa: F401

        for module in (
            "sageattention._fused", "sageattention._qattn_sm80",
            "sageattention._qattn_sm89", "sageattention._qattn_sm90",
            "fp4attn_cuda", "fp4quant_cuda",
        ):
            importlib.import_module(module)

        missing_ops = [
            name for name in REQUIRED_OPS if not hasattr(torch.ops._C, name)
        ]
        if missing_ops:
            raise RuntimeError(f"native extension lacks torch ops: {missing_ops}")

    print(
        json.dumps(
            {
                "engine_base_version": manifest["engine_base"]["version"],
                "vllm_commit": manifest["vllm"]["commit"],
                "vllm_omni_commit": manifest["vllm_omni"]["commit"],
                "native_sha256": native_sha256,
                "status": "verified",
                "verification_mode": (
                    "static-and-native-load" if args.load_native else "static"
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
