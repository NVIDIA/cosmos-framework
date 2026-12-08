# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Materialize the frozen VideoMAE tower from an official V-RAE checkpoint."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _sha256(path: Path, chunk_size: int = 32 * 1024 * 1024) -> str:
    """Return one file's SHA-256 digest without staging it in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _restricted_load(path: Path) -> Mapping[str, Any]:
    """Load the official checkpoint with only its required NumPy value types."""
    safe_globals: list[object] = [
        (np.core.multiarray._reconstruct, "numpy._core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        np.dtypes.UInt32DType,
        np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(safe_globals):
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(payload, Mapping):
        raise TypeError(f"V-RAE checkpoint must contain a mapping: {path}")
    return payload


def materialize_backbone(source: Path, destination: Path, expected_source_sha256: str = "") -> dict[str, Any]:
    """Extract only the frozen HF-layout VideoMAE backbone into a compact file."""
    source_digest = _sha256(source)
    if expected_source_sha256 and source_digest != expected_source_sha256:
        raise ValueError(f"V-RAE source SHA-256 mismatch: expected {expected_source_sha256}, got {source_digest}.")
    payload = _restricted_load(source)
    adversarial_state = payload.get("gan")
    if not isinstance(adversarial_state, Mapping):
        raise KeyError("V-RAE checkpoint does not contain the expected 'gan' state mapping.")
    source_prefix = "module.backbone."
    backbone_state = {
        str(key).removeprefix(source_prefix): value.detach().cpu()  # same shape as source tensor
        for key, value in adversarial_state.items()
        if isinstance(key, str) and key.startswith(source_prefix) and isinstance(value, torch.Tensor)
    }
    if not backbone_state:
        raise ValueError("V-RAE checkpoint contains no module.backbone.* tensors.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    materialized = {
        "model": backbone_state,
        "metadata": {
            "format": "uniae-videomae-backbone-v1",
            "source": str(source),
            "source_sha256": source_digest,
            "source_step": int(payload.get("step", -1)),
            "source_task": str(payload.get("task", "")),
            "tensor_count": len(backbone_state),
        },
    }
    torch.save(materialized, destination)
    result = dict(materialized["metadata"])
    result["destination"] = str(destination)
    result["destination_sha256"] = _sha256(destination)
    return result


def main() -> None:
    """Parse paths, extract the backbone, and print immutable provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", default="")
    args = parser.parse_args()
    result = materialize_backbone(
        args.source,
        args.destination,
        expected_source_sha256=args.expected_source_sha256,
    )
    for key, value in sorted(result.items()):
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
