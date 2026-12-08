# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Self-validating dataset content identity built by tokenizer data and reused by evaluation."""

from __future__ import annotations

import hashlib
import json


def _canonical_json_sha256(value: object) -> str:
    """Hash one JSON-compatible value with stable key ordering."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def build_dataset_identity(kind: str, **identity_fields: object) -> dict[str, object]:
    """Build a compact self-validating identity for immutable evaluation input bytes."""
    if not kind:
        raise ValueError("Evaluation dataset identity kind must be non-empty.")
    if "identity_sha256" in identity_fields:
        raise ValueError("identity_sha256 is computed and cannot be supplied as an identity field.")
    identity = {"kind": kind, **identity_fields}
    identity["identity_sha256"] = _canonical_json_sha256(identity)
    return identity
