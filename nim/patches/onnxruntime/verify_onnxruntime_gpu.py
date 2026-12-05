#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify that only the qualified GPU ONNX Runtime distribution is active.

Both the CPU and GPU distributions provide the ``onnxruntime`` import, so check
installed distributions rather than the import. Without ``--metadata-only``, the
CUDA execution provider must also be available (which needs a GPU).
"""

import argparse
import re
from importlib import metadata
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    version_source = parser.add_mutually_exclusive_group(required=True)
    version_source.add_argument("--expected-version")
    version_source.add_argument("--expected-version-file", type=Path)
    parser.add_argument("--metadata-only", action="store_true", help="do not import onnxruntime")
    args = parser.parse_args()

    expected = args.expected_version or args.expected_version_file.read_text(encoding="utf-8").strip()
    if not expected:
        raise RuntimeError("expected onnxruntime-gpu version is empty")
    installed = {
        re.sub(r"[-_.]+", "-", name).lower()
        for distribution in metadata.distributions()
        if (name := distribution.metadata.get("Name"))
    }
    if "onnxruntime" in installed:
        raise RuntimeError("CPU onnxruntime distribution remains installed")
    if "onnxruntime-gpu" not in installed:
        raise RuntimeError("onnxruntime-gpu distribution is not installed")
    version = metadata.version("onnxruntime-gpu")
    if version != expected:
        raise RuntimeError(f"unexpected onnxruntime-gpu version: {version} != {expected}")
    if args.metadata_only:
        print(f"ONNX Runtime GPU distribution verified: version={version}")
        return

    import onnxruntime as ort

    providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"CUDAExecutionProvider is unavailable; providers={sorted(providers)}")
    print(f"ONNX Runtime GPU verified: version={version}, providers={providers}")


if __name__ == "__main__":
    main()
