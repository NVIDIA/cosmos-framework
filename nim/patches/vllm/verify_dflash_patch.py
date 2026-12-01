#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Record the installed vLLM against the Cosmos3 DFlash patch.

The patch is CUDA-only and compiled in ``cosmos3-engine-base``, whose
``verify_image.py`` checks the staged patch hash against provenance. This
records the installed vLLM version, the patch, and the native-library hash for
container provenance.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

EXPECTED_VLLM_VERSION = "0.32.0"
DEFAULT_PATCH = Path(
    "/usr/share/cosmos3-engine-base/patches/"
    "dflash-qwen3vl-mrope-runtime-rmsnorm-rounding.patch"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "size": path.stat().st_size if path.is_file() else None,
        "sha256": _sha256_file(path) if path.is_file() else None,
    }


def _resolve_vllm_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.resolve()
    else:
        spec = importlib.util.find_spec("vllm")
        locations = list(spec.submodule_search_locations or []) if spec else []
        if len(locations) != 1:
            raise RuntimeError(
                f"Expected one importable vllm package root, found {locations}"
            )
        root = Path(locations[0]).resolve()
    if not (root / "__init__.py").is_file():
        raise RuntimeError(f"Not a vllm package root: {root}")
    return root


def _package_candidates(package: str) -> list[str]:
    candidates: list[str] = []
    for entry in sys.path:
        root = Path(entry or os.getcwd())
        package_dir = root / package
        package_module = root / f"{package}.py"
        if package_dir.is_dir():
            candidates.append(str(package_dir.resolve()))
        if package_module.is_file():
            candidates.append(str(package_module.resolve()))
    return candidates


def _native_library_record() -> dict[str, Any]:
    spec = importlib.util.find_spec("vllm._C_stable_libtorch")
    if spec is None or not spec.origin:
        raise RuntimeError("Installed vLLM native library is not import-resolvable")
    record = _file_record(Path(spec.origin).resolve())
    if not record["exists"]:
        raise RuntimeError(
            f"Installed vLLM native library is missing: {record['path']}"
        )
    return record


def verify_installation(
    *,
    patch_path: Path,
    vllm_root: Path | None,
) -> dict[str, Any]:
    version = importlib.metadata.version("vllm")
    if version != EXPECTED_VLLM_VERSION:
        raise RuntimeError(f"Expected vLLM {EXPECTED_VLLM_VERSION}, found {version}")
    root = _resolve_vllm_root(vllm_root)
    candidates = _package_candidates("vllm")
    if str(root) not in candidates:
        raise RuntimeError(
            f"Resolved vLLM root {root} is absent from sys.path candidates "
            f"{candidates}"
        )

    if not patch_path.is_file():
        raise FileNotFoundError(patch_path)
    return {
        "schema_version": 1,
        "vllm_version": version,
        "vllm_root": str(root),
        "vllm_candidates_on_sys_path": candidates,
        "patch": _file_record(patch_path),
        "native_library": _native_library_record(),
        "native_verification": (
            "hash-recorded-only; CUDA hunk provenance belongs to the "
            "cosmos3-engine-base image"
        ),
        "verified": True,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", type=Path, default=DEFAULT_PATCH)
    parser.add_argument(
        "--vllm-root",
        type=Path,
        help="installed vllm package directory (default: import resolution)",
    )
    parser.add_argument("--output", type=Path, help="write JSON manifest here")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = verify_installation(
            patch_path=args.patch.resolve(),
            vllm_root=args.vllm_root,
        )
        encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded, encoding="utf-8")
        print(encoded, end="")
    except BaseException as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
