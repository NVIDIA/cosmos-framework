# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``CampaignStore`` over an S3-compatible bucket, GCS's S3-interop endpoint included.

Built on ``utils/object_store.py``: create-only writes go through ``put_bytes_write_once`` (a signed
GCS XML request with ``x-goog-if-generation-match: 0`` on GCS, ``IfNoneMatch`` elsewhere), package
uploads through ``upload_prefix`` with sha256 verification, and throttling is retried by the client
``build_s3_client`` returns. Needs ``boto3`` only, so it runs in whichever process holds the role
body, including the simulator's.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Mapping

from cosmos_framework.posttrain.utils import object_store


class ObjectCampaignStore:
    """A :class:`~embodied.campaign_store.CampaignStore` rooted at ``s3://bucket/prefix``."""

    def __init__(self, uri: str, *, credentials: str = object_store.DEFAULT_CREDENTIALS, client: Any = None) -> None:
        self.bucket, prefix = object_store.parse_s3_url(uri)
        self.prefix = prefix.strip("/")
        self._credentials = credentials
        self._client = client if client is not None else object_store.build_s3_client(credentials)
        self._clock_key = f"_work/clock/{os.uname().nodename}-{uuid.uuid4().hex[:12]}"

    def _full(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{self._full(key)}"

    def create(self, key: str, body: bytes) -> bool:
        # No HEAD guard: the store's precondition alone decides, so ``prove_exclusion`` tests what claims rely on.
        try:
            object_store.put_bytes_write_once(
                self._client, self.bucket, self._full(key), body, credentials=self._credentials, check_absent=False
            )
        except FileExistsError:
            return False
        return True

    def put(self, key: str, body: bytes) -> None:
        self._client.put_object(Bucket=self.bucket, Key=self._full(key), Body=body)

    def read(self, key: str) -> bytes | None:
        from botocore.exceptions import ClientError

        try:
            response = self._client.get_object(Bucket=self.bucket, Key=self._full(key))
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in ("NoSuchKey", "404", "NotFound") or status == 404:
                return None
            raise
        return response["Body"].read()

    def list(self, prefix: str) -> list[tuple[str, float]]:
        full = self._full(prefix)
        strip = len(self._full(""))
        out: list[tuple[str, float]] = []
        token = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": full, "MaxKeys": 1000}
            if token:
                kwargs["ContinuationToken"] = token
            page = self._client.list_objects_v2(**kwargs)
            out += [(obj["Key"][strip:], obj["LastModified"].timestamp()) for obj in page.get("Contents", [])]
            if not page.get("IsTruncated"):
                return out
            token = page["NextContinuationToken"]

    def now(self) -> float:
        """Write a probe object and read back the time the store stamped on it."""
        self.put(self._clock_key, b"")
        return self._client.head_object(Bucket=self.bucket, Key=self._full(self._clock_key))["LastModified"].timestamp()

    def upload(self, local_dir: str, files: Mapping[str, str], prefix: str) -> None:
        object_store.upload_prefix(
            local_dir,
            self.bucket,
            self._full(prefix),
            self._credentials,
            relative_paths=list(files),
            object_metadata={name: {"sha256": digest} for name, digest in files.items()},
            verify_sha256=True,
        )


def build_campaign_store(*, uri: str, credentials: str | None = None) -> ObjectCampaignStore:
    """From a collect config's ``store`` section."""
    return ObjectCampaignStore(uri) if credentials is None else ObjectCampaignStore(uri, credentials=credentials)
