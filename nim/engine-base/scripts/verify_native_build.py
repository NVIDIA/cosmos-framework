#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify patched inputs and vLLM's target-only native build output."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

EXPECTED_SOURCE_MARKERS = {
    "csrc/layernorm_kernels.cu": (
        "scalar_t normalized = static_cast<scalar_t>(x * s_variance);",
        "dst.val[j] = normalized * src2.val[j];",
        "Converter::convert(x * s_variance) * w.data[j]",
        "(scalar_t)(x * s_variance) * weight[idx]",
    ),
    "csrc/layernorm_quant_kernels.cu": (
        "static_cast<scalar_t>(x * s_variance) * src2.val[j]",
        "Converter::convert(x * s_variance) * w.data[i]",
        "static_cast<scalar_t>(x * s_variance) * weight[idx]",
    ),
}

NATIVE_SYMBOL_MARKERS = (
    b"rms_norm_kernel",
    b"fused_add_rms_norm_kernel",
    b"rms_norm_static_fp8_quant_kernel",
    b"fused_add_rms_norm_static_fp8_quant_kernel",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--build-requirements", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def command_version(*command: str) -> str:
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    output = completed.stdout or completed.stderr
    return output.splitlines()[0].strip()


def pinned_torch_requirement(path: Path) -> Requirement:
    """Return the one exact Torch pin declared by vLLM's build requirements."""
    requirements = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        requirement = Requirement(line)
        if canonicalize_name(requirement.name) == "torch":
            requirements.append(requirement)
    if len(requirements) != 1:
        raise RuntimeError(
            "expected one Torch build requirement, found "
            f"{[str(requirement) for requirement in requirements]}"
        )
    requirement = requirements[0]
    specifiers = list(requirement.specifier)
    if (
        requirement.url is not None
        or requirement.marker is not None
        or requirement.extras
        or len(specifiers) != 1
        or specifiers[0].operator != "=="
        or "*" in specifiers[0].version
    ):
        raise RuntimeError(
            f"Torch must have one unconditional exact build pin: {requirement}"
        )
    return requirement


def cuda_major_minor(version: str) -> tuple[int, int]:
    try:
        components = version.split(".")
        return int(components[0]), int(components[1])
    except (IndexError, ValueError) as error:
        raise RuntimeError(f"invalid CUDA version: {version!r}") from error


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_dir = args.output_dir.resolve()
    build_requirements = args.build_requirements.resolve()
    source_hashes: dict[str, str] = {}

    if not build_requirements.is_file():
        raise RuntimeError(
            f"vLLM build requirements are missing: {build_requirements}"
        )
    torch_requirement = pinned_torch_requirement(build_requirements)

    for relative_path, markers in EXPECTED_SOURCE_MARKERS.items():
        source_path = source_root / relative_path
        if not source_path.is_file():
            raise RuntimeError(f"patched source is missing: {source_path}")
        source_text = source_path.read_text()
        missing_markers = [marker for marker in markers if marker not in source_text]
        if missing_markers:
            raise RuntimeError(
                f"{relative_path} is missing patch markers: {missing_markers}"
            )
        source_hashes[relative_path] = sha256(source_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    native_output = args.native.resolve()
    if not native_output.is_file():
        raise RuntimeError(
            f"target-only build did not produce {native_output}"
        )

    native_bytes = native_output.read_bytes()
    missing_symbols = [
        marker.decode()
        for marker in NATIVE_SYMBOL_MARKERS
        if marker not in native_bytes
    ]
    if missing_symbols:
        raise RuntimeError(
            f"rebuilt extension is missing affected kernel symbols: {missing_symbols}"
        )

    source_commit = os.environ.get("VLLM_SOURCE_COMMIT", "")
    build_image = os.environ.get("VLLM_BUILD_IMAGE", "")
    targetarch = os.environ.get("VLLM_BUILD_TARGETARCH", "")
    cuda_version = os.environ.get("VLLM_BUILD_CUDA_VERSION", "")
    missing_metadata = [
        name
        for name, value in (
            ("VLLM_SOURCE_COMMIT", source_commit),
            ("VLLM_BUILD_IMAGE", build_image),
            ("VLLM_BUILD_TARGETARCH", targetarch),
            ("VLLM_BUILD_CUDA_VERSION", cuda_version),
        )
        if not value
    ]
    if missing_metadata:
        raise RuntimeError(f"missing native build metadata: {missing_metadata}")
    expected_machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(
        targetarch
    )
    if expected_machine is None or platform.machine() != expected_machine:
        raise RuntimeError(
            "native build architecture mismatch: "
            f"targetarch={targetarch}, machine={platform.machine()}"
        )

    torch_version = importlib.metadata.version("torch")
    if not torch_requirement.specifier.contains(torch_version, prereleases=True):
        raise RuntimeError(
            "installed build Torch does not satisfy the source pin: "
            f"{torch_version} not in {torch_requirement}"
        )
    torch_cuda = __import__("torch").version.cuda
    if not torch_cuda or cuda_major_minor(torch_cuda) != cuda_major_minor(
        cuda_version
    ):
        raise RuntimeError(
            "build Torch CUDA differs from the native toolchain: "
            f"torch={torch_cuda!r}, toolchain={cuda_version!r}"
        )

    provenance = {
        "build_scope": "single-cmake-target",
        "build_target": "_C_stable_libtorch",
        "build_requirements": {
            "path": "requirements/build/cuda.txt",
            "sha256": sha256(build_requirements),
            "torch_requirement": str(torch_requirement),
        },
        "source_commit": source_commit,
        "toolchain": {
            "builder_image": build_image,
            "targetarch": targetarch,
            "machine": platform.machine(),
            "cuda_version": cuda_version,
            "python": platform.python_version(),
            "torch": torch_version,
            "torch_cuda": torch_cuda,
            "cmake": command_version("cmake", "--version"),
            "gcc": command_version("gcc", "--version"),
            "nvcc": command_version("/usr/local/cuda/bin/nvcc", "--version"),
        },
        "source_files": source_hashes,
        "native_extension": {
            "installed_name": "_C_stable_libtorch.abi3.so",
            "sha256": sha256(native_output),
            "size": native_output.stat().st_size,
            "kernel_symbol_markers": [
                marker.decode() for marker in NATIVE_SYMBOL_MARKERS
            ],
        },
    }
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )

    print(
        "Verified target-only vLLM native extension "
        f"{provenance['native_extension']['sha256']}"
    )


if __name__ == "__main__":
    main()
