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

"""Immutable selection manifests for tokenizer VQA Lance replay caches."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LANCE_VQA_SELECTION_FORMAT = "cosmos3-tokenizer-lance-vqa-selection-v1"


@dataclass(frozen=True)
class LanceVQASelectionEntry:
    """One exact VLM DB dataset included in a tokenizer training population."""

    dataset_name: str
    dataset_uuid: str
    data_collection: str
    num_conversations: int

    def __post_init__(self) -> None:
        for field_name in ("dataset_name", "dataset_uuid", "data_collection"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Lance VQA selection {field_name} must be a non-empty string.")
        try:
            parsed_uuid = uuid.UUID(self.dataset_uuid)
        except ValueError as error:
            raise ValueError(f"Invalid Lance VQA dataset_uuid {self.dataset_uuid!r}.") from error
        if str(parsed_uuid) != self.dataset_uuid:
            raise ValueError(f"Lance VQA dataset_uuid must use canonical lowercase form: {self.dataset_uuid!r}.")
        if (
            isinstance(self.num_conversations, bool)
            or not isinstance(self.num_conversations, int)
            or self.num_conversations < 1
        ):
            raise ValueError(
                f"Lance VQA selection num_conversations must be a positive integer, got {self.num_conversations!r}."
            )

    def to_payload(self) -> dict[str, Any]:
        """Return the canonical JSON-compatible entry payload."""
        return {
            "data_collection": self.data_collection,
            "dataset_name": self.dataset_name,
            "dataset_uuid": self.dataset_uuid,
            "num_conversations": self.num_conversations,
        }


@dataclass(frozen=True)
class LanceVQASelectionManifest:
    """Exact VLM DB snapshots and dataset rows used to build one replay cache."""

    selection_name: str
    datasets_table_uri: str
    datasets_table_version: int
    conversations_table_uri: str
    conversations_table_version: int
    media_root_uri: str
    entries: tuple[LanceVQASelectionEntry, ...]
    format_version: str = LANCE_VQA_SELECTION_FORMAT

    def __post_init__(self) -> None:
        for field_name in (
            "selection_name",
            "datasets_table_uri",
            "conversations_table_uri",
            "media_root_uri",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Lance VQA manifest {field_name} must be a non-empty string.")
        for field_name in ("datasets_table_version", "conversations_table_version"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"Lance VQA manifest {field_name} must be a positive integer, got {value!r}.")
        if self.format_version != LANCE_VQA_SELECTION_FORMAT:
            raise ValueError(
                f"Unsupported Lance VQA selection format {self.format_version!r}; "
                f"expected {LANCE_VQA_SELECTION_FORMAT!r}."
            )
        if not self.entries:
            raise ValueError("Lance VQA selection manifest must contain at least one dataset entry.")
        sorted_entries = tuple(sorted(self.entries, key=lambda entry: (entry.dataset_name, entry.dataset_uuid)))
        if self.entries != sorted_entries:
            raise ValueError("Lance VQA selection entries must be sorted by dataset_name and dataset_uuid.")
        dataset_names = [entry.dataset_name for entry in self.entries]
        dataset_uuids = [entry.dataset_uuid for entry in self.entries]
        if len(dataset_names) != len(set(dataset_names)):
            raise ValueError("Lance VQA selection manifest contains duplicate dataset names.")
        if len(dataset_uuids) != len(set(dataset_uuids)):
            raise ValueError("Lance VQA selection manifest contains duplicate dataset UUIDs.")

    @property
    def row_count(self) -> int:
        """Return the exact expected conversation-row count."""
        return sum(entry.num_conversations for entry in self.entries)

    def identity_payload(self) -> dict[str, Any]:
        """Return the complete canonical identity payload, excluding its digest."""
        return {
            "conversations_table_uri": self.conversations_table_uri,
            "conversations_table_version": self.conversations_table_version,
            "datasets": [entry.to_payload() for entry in self.entries],
            "datasets_table_uri": self.datasets_table_uri,
            "datasets_table_version": self.datasets_table_version,
            "format_version": self.format_version,
            "media_root_uri": self.media_root_uri,
            "selection_name": self.selection_name,
        }

    @property
    def identity_sha256(self) -> str:
        """Return the lowercase SHA256 of the untruncated canonical manifest."""
        payload = json.dumps(self.identity_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_payload(self) -> dict[str, Any]:
        """Return the persisted payload including its self-verifying digest."""
        return {**self.identity_payload(), "identity_sha256": self.identity_sha256}

    @classmethod
    def from_payload(cls, payload: Any) -> LanceVQASelectionManifest:
        """Parse a strict persisted manifest and verify its identity digest."""
        if not isinstance(payload, dict):
            raise ValueError("Lance VQA selection manifest must be a JSON object.")
        expected_keys = {
            "conversations_table_uri",
            "conversations_table_version",
            "datasets",
            "datasets_table_uri",
            "datasets_table_version",
            "format_version",
            "identity_sha256",
            "media_root_uri",
            "selection_name",
        }
        if set(payload) != expected_keys:
            raise ValueError(
                "Lance VQA selection manifest fields do not match the contract: "
                f"missing={sorted(expected_keys - set(payload))}, unexpected={sorted(set(payload) - expected_keys)}."
            )
        raw_entries = payload["datasets"]
        if not isinstance(raw_entries, list):
            raise ValueError("Lance VQA selection datasets must be a list.")
        entry_keys = {"data_collection", "dataset_name", "dataset_uuid", "num_conversations"}
        entries: list[LanceVQASelectionEntry] = []
        for entry_index, raw_entry in enumerate(raw_entries):
            if not isinstance(raw_entry, dict) or set(raw_entry) != entry_keys:
                raise ValueError(f"Lance VQA selection dataset entry {entry_index} has invalid fields.")
            entries.append(LanceVQASelectionEntry(**raw_entry))
        manifest = cls(
            selection_name=payload["selection_name"],
            datasets_table_uri=payload["datasets_table_uri"],
            datasets_table_version=payload["datasets_table_version"],
            conversations_table_uri=payload["conversations_table_uri"],
            conversations_table_version=payload["conversations_table_version"],
            media_root_uri=payload["media_root_uri"],
            entries=tuple(entries),
            format_version=payload["format_version"],
        )
        if payload["identity_sha256"] != manifest.identity_sha256:
            raise ValueError(
                "Lance VQA selection identity_sha256 does not match the canonical manifest: "
                f"stored={payload['identity_sha256']!r}, computed={manifest.identity_sha256!r}."
            )
        return manifest


def load_lance_vqa_selection_manifest(path: str | Path) -> LanceVQASelectionManifest:
    """Load and validate one Lance VQA selection manifest from disk."""
    manifest_path = Path(path)
    try:
        payload = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in Lance VQA selection manifest {manifest_path}.") from error
    return LanceVQASelectionManifest.from_payload(payload)


__all__ = [
    "LANCE_VQA_SELECTION_FORMAT",
    "LanceVQASelectionEntry",
    "LanceVQASelectionManifest",
    "load_lance_vqa_selection_manifest",
]
