# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Dataset-owned temporary files for S3 SFT media; HF still owns decoding."""

from __future__ import annotations

import copy
import hashlib
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any


class S3SFTMedia:
    """Fetch each distinct S3 object once per dataset, preserving its encoded bytes.

    The temporary directory follows TMPDIR and is removed on close or collection of the
    owner. It is never part of the dataset identity and is not reused across instances:
    a new source must read the actual bytes, not trust a size/ETag cache on resume.
    """

    def __init__(self, credentials: str) -> None:
        self.credentials: str = credentials
        self.paths: dict[str, str] = {}
        self.hashes: dict[str, str] = {}
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._client: Any = None

    def download(self, uri: str) -> str:
        """Return a processor-readable file and bind its SHA-256 to the source URI."""
        if uri in self.paths:
            return self.paths[uri]
        if not self.credentials:
            raise ValueError("SFT S3 media requires a credentials path")
        from cosmos_framework.posttrain.utils.object_store import build_s3_client, parse_s3_url

        bucket, key = parse_s3_url(uri)
        if self._client is None:
            self._client = build_s3_client(self.credentials)
        if self._directory is None:
            self._directory = tempfile.TemporaryDirectory(prefix="sft-media-")
        path = Path(self._directory.name) / (hashlib.sha256(uri.encode()).hexdigest() + Path(key).suffix)
        digest = hashlib.sha256()
        response = self._client.get_object(Bucket=bucket, Key=key)
        try:
            with closing(response["Body"]) as body, path.open("wb") as handle:
                for chunk in iter(lambda: body.read(1024 * 1024), b""):
                    digest.update(chunk)
                    handle.write(chunk)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self.paths[uri] = str(path)
        self.hashes[uri] = digest.hexdigest()
        return str(path)

    def materialize(self, row: dict[str, Any]) -> dict[str, Any]:
        """Copy a normalized row, replacing S3 references with owned temporary files."""
        result = copy.deepcopy(row)
        for message in result["messages"]:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                kind = part["type"]
                if kind in {"image", "video"} and part[kind].startswith("s3://"):
                    part[kind] = self.download(part[kind])
        return result

    def close(self) -> None:
        """Release downloaded files after the dataset's consumers have finished."""
        if self._directory is not None:
            self._directory.cleanup()
