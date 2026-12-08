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

"""Stage the existing FireRed GCS mirror on node-local disk, never on Lustre."""

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    ReadTimeoutError,
    ResponseStreamingError,
)
from filelock import FileLock
from PIL import Image
from urllib3.exceptions import HTTPError as StreamingHTTPError


def storage_client(credentials: str, *, total_max_attempts: int = 4) -> Any:
    """Use the same GCS HMAC credential format as Cosmos training loaders."""
    raw = json.loads(Path(credentials).read_text())
    allowed = {"aws_access_key_id", "aws_secret_access_key", "aws_session_token", "endpoint_url", "region_name"}
    return boto3.client(
        "s3",
        **{key: value for key, value in raw.items() if key in allowed},
        config=Config(
            retries={"mode": "standard", "total_max_attempts": total_max_attempts},
            max_pool_connections=8,
            # GCS rejects the optional streaming checksums enabled by recent
            # botocore defaults; match the existing Cosmos GCS clients.
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def checkpoint_inventory(uri: str, credentials: str) -> dict[str, Any]:
    """Read only object metadata; include ETags to detect changes to the mirror."""
    parsed = urlsplit(uri)
    if parsed.scheme != "gs" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError("Expected a non-root gs://bucket/prefix checkpoint URI")
    prefix = parsed.path.strip("/") + "/"
    client = storage_client(credentials)
    files = []
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=parsed.netloc, Prefix=prefix):
        for item in page.get("Contents", []):
            name = item["Key"][len(prefix) :]
            if not name or name.endswith("/"):
                continue
            if ".." in PurePosixPath(name).parts or name.startswith("/"):
                raise ValueError(f"Unsafe checkpoint object path: {name}")
            files.append(dict(name=name, size=item["Size"], etag=item["ETag"]))
    files.sort(key=lambda item: item["name"])
    names = {item["name"] for item in files}
    required = {
        "model_index.json",
        "transformer/config.json",
        "vae/config.json",
        "text_encoder/config.json",
        "scheduler/scheduler_config.json",
    }
    if not required <= names or not any(name.endswith(".safetensors") for name in names):
        raise ValueError("Incomplete FireRed mirror: missing pipeline components or weights")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(
        uri=uri.rstrip("/"),
        bucket=parsed.netloc,
        prefix=prefix,
        files=files,
        digest=digest,
        total_bytes=sum(item["size"] for item in files),
    )


def stage_checkpoint(uri: str, credentials: str, cache_root: str, workers: int = 4) -> tuple[Path, str]:
    """Download once per node with bounded retries, ETag preconditions and a completion receipt."""
    root = Path(cache_root).expanduser().resolve()
    if any("lustre" in part.lower() for part in root.parts):
        raise ValueError("Model weights must be cached on node-local disk, not Lustre")
    inventory = checkpoint_inventory(uri, credentials)
    destination = root / inventory["digest"]
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock"):
        destination.mkdir(exist_ok=True)
        receipt = destination / "mirror_receipt.json"
        try:
            saved = json.loads(receipt.read_text())
        except (OSError, ValueError):
            # A missing or unreadable receipt cannot certify the cached files.
            saved = None
        if saved == inventory and all(
            (destination / item["name"]).is_file() and (destination / item["name"]).stat().st_size == item["size"]
            for item in inventory["files"]
        ):
            return destination, inventory["digest"]
        client = storage_client(credentials, total_max_attempts=1)

        def download(item: dict[str, Any]) -> None:
            path = destination / item["name"]
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".partial")
            for attempt in range(5):
                try:
                    response = client.get_object(
                        Bucket=inventory["bucket"],
                        Key=inventory["prefix"] + item["name"],
                        IfMatch=item["etag"],
                    )
                    with response["Body"] as body, temporary.open("wb") as output:
                        # The GCP training image's boto3 patch returns urllib3.HTTPResponse,
                        # while stock boto3 returns StreamingBody; both implement read().
                        for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
                            output.write(chunk)
                    if temporary.stat().st_size != item["size"]:
                        raise ConnectionError(f"Incomplete checkpoint object: {item['name']}")
                    temporary.replace(path)
                    return
                except ClientError as error:
                    if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") not in {
                        408,
                        429,
                        500,
                        502,
                        503,
                        504,
                    }:
                        raise  # Authentication, permission and changed-ETag failures are not transient.
                    if attempt == 4:
                        raise
                except (
                    StreamingHTTPError,
                    ReadTimeoutError,
                    ResponseStreamingError,
                    ConnectionClosedError,
                    EndpointConnectionError,
                    TimeoutError,
                    ConnectionError,
                ):
                    if attempt == 4:
                        raise
                print(
                    json.dumps(dict(event="checkpoint_stream_retry", file=item["name"], attempt=attempt + 1)),
                    flush=True,
                )
                time.sleep(2 ** (attempt + 1))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(download, inventory["files"]))
        # Diffusers also validates the shard indices when loading the staged checkpoint.
        for index in destination.glob("*/*.safetensors.index.json"):
            for shard in set(json.loads(index.read_text())["weight_map"].values()):
                if not (index.parent / shard).is_file():
                    raise ValueError(f"Missing weight shard referenced by {index.name}: {shard}")
        temporary_receipt = receipt.with_suffix(".json.partial")
        temporary_receipt.write_text(json.dumps(inventory, indent=2) + "\n")
        temporary_receipt.replace(receipt)
    return destination, inventory["digest"]


def object_location(uri: str) -> tuple[str, str]:
    parsed = urlsplit(uri)
    if parsed.scheme != "gs" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError("Expected a non-root GCS URI")
    return parsed.netloc, parsed.path.strip("/")


def image_size(image: Image.Image, pixels: int) -> tuple[int, int]:
    """Preserve the whole image and aspect ratio; round to Qwen's 32-pixel grid."""
    if pixels < 32 * 32 or image.width < 1 or image.height < 1:
        raise ValueError("Invalid pixel budget or empty image")
    ratio = image.width / image.height
    return max(32, round(math.sqrt(pixels * ratio) / 32) * 32), max(32, round(math.sqrt(pixels / ratio) / 32) * 32)
