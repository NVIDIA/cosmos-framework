# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Row references within one TransferQueue launch."""

from __future__ import annotations

from dataclasses import dataclass

STORAGE_URI_SCHEME = "sp://"


def is_storage_uri(value: str | None) -> bool:
    return isinstance(value, str) and value.startswith(STORAGE_URI_SCHEME)


@dataclass(frozen=True)
class RowRef:
    """Pure TQ key pointer (`namespace` partition, `shard_id`, `key`)."""

    namespace: str
    shard_id: int
    key: str


@dataclass(frozen=True)
class StorageUri:
    """A row URI retains its launch identity across process boundaries."""

    launch_id: str
    namespace: str
    target: str  # "<shard_id>:<key>"

    def __str__(self) -> str:
        return f"{STORAGE_URI_SCHEME}{self.launch_id}/{self.namespace}/row/{self.target}"

    def to_row_ref(self) -> RowRef:
        shard_str, sep, key_str = self.target.partition(":")
        if not sep or not key_str:
            raise ValueError(f"Malformed row target in StorageUri: {self}")
        return RowRef(namespace=self.namespace, shard_id=int(shard_str), key=key_str)

    @classmethod
    def for_row(cls, launch_id: str, row_ref: RowRef) -> StorageUri:
        return cls(
            launch_id=launch_id,
            namespace=row_ref.namespace,
            target=f"{row_ref.shard_id}:{row_ref.key}",
        )

    @classmethod
    def parse(cls, uri: str) -> StorageUri:
        if not is_storage_uri(uri):
            raise ValueError(f"Not a posttrain.storage URI: {uri!r}")
        rest = uri[len(STORAGE_URI_SCHEME) :]
        parts = rest.split("/", 3)
        if len(parts) != 4 or not all(parts[:3]) or parts[2] != "row":
            raise ValueError(f"Malformed StorageUri: {uri!r}")
        return cls(launch_id=parts[0], namespace=parts[1], target=parts[3])
