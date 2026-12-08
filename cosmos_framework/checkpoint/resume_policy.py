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

import json
import subprocess
from pathlib import Path
from typing import Any, Literal

import boto3
from botocore.exceptions import ClientError

ResumeMode = bool | Literal["Auto"]

_CHECKPOINT_BUCKET = "bucket"
_CHECKPOINT_CREDENTIALS = "credentials/gcp_checkpoint.secret"
_JOB_PROJECT = "cosmos_reason2"
_REMOTE_MISSING_MARKER_EXIT_CODE = 3
_REMOTE_MARKER_READ_SCRIPT = """\
import sys
from pathlib import Path

marker_path = Path(bytes.fromhex(sys.argv[1]).decode("utf-8"))
try:
    value = marker_path.read_text()
except FileNotFoundError:
    raise SystemExit(3)
except OSError as error:
    print(f"{type(error).__name__}: {error}", file=sys.stderr)
    raise SystemExit(4)
sys.stdout.write(value)
"""


def _read_latest_checkpoint(marker_key: str) -> str | None:
    credentials = json.loads(Path(_CHECKPOINT_CREDENTIALS).read_text())
    client_kwargs: dict[str, Any] = {
        "endpoint_url": credentials["endpoint_url"],
        "region_name": credentials["region_name"],
        "aws_access_key_id": credentials["aws_access_key_id"],
        "aws_secret_access_key": credentials["aws_secret_access_key"],
    }
    if session_token := credentials.get("aws_session_token"):
        client_kwargs["aws_session_token"] = session_token
    client = boto3.client("s3", **client_kwargs)
    try:
        response = client.get_object(Bucket=_CHECKPOINT_BUCKET, Key=marker_key)
    except ClientError as error:
        error_code = str(error.response.get("Error", {}).get("Code", ""))
        if error_code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    return response["Body"].read().decode().strip()


def _read_local_latest_checkpoint(marker_path: Path) -> str | None:
    try:
        return marker_path.read_text().strip()
    except FileNotFoundError:
        return None


def _remote_marker_read_command(marker_path: Path) -> str:
    """Return a CSH-safe command whose Python program arrives over stdin."""
    encoded_marker_path = str(marker_path).encode("utf-8").hex()
    return f"python3 - {encoded_marker_path}"


def _read_remote_local_latest_checkpoint(marker_path: Path, cluster: str) -> str | None:
    """Read a local-checkpoint marker on the selected cluster before scheduling."""
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        cluster,
        _remote_marker_read_command(marker_path),
    ]
    try:
        result = subprocess.run(
            command,
            input=_REMOTE_MARKER_READ_SCRIPT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Timed out reading checkpoint marker {marker_path} on {cluster}") from error
    if result.returncode == 0:
        return result.stdout.strip()
    if result.returncode == _REMOTE_MISSING_MARKER_EXIT_CODE:
        return None
    detail = result.stderr.strip() or result.stdout.strip() or "no error output"
    raise RuntimeError(
        f"Failed to read checkpoint marker {marker_path} on {cluster} (exit code {result.returncode}): {detail}"
    )


def enforce_checkpoint_resume_policy(
    resume: ResumeMode,
    *,
    job_group: str,
    job_name: str,
    local_output_root: str | None = None,
    local_checkpoint_cluster: str | None = None,
) -> bool:
    """Validate same-job checkpoint expectations against the configured save backend."""
    if resume is not True and resume is not False and resume != "Auto":
        raise ValueError(f"resume must be True, False, or 'Auto', got {resume!r}")

    marker_key = f"{_JOB_PROJECT}/{job_group}/{job_name}/checkpoints/latest_checkpoint.txt"
    if local_output_root is None:
        marker_location = f"s3://{_CHECKPOINT_BUCKET}/{marker_key}"
        latest_checkpoint = _read_latest_checkpoint(marker_key)
    else:
        marker_path = Path(local_output_root) / marker_key
        marker_location = (
            str(marker_path) if local_checkpoint_cluster is None else f"{local_checkpoint_cluster}:{marker_path}"
        )
        latest_checkpoint = (
            _read_local_latest_checkpoint(marker_path)
            if local_checkpoint_cluster is None
            else _read_remote_local_latest_checkpoint(marker_path, local_checkpoint_cluster)
        )
    checkpoint_exists = latest_checkpoint is not None

    if resume is True and not checkpoint_exists:
        raise FileNotFoundError(f"resume=True requires an existing checkpoint marker at {marker_location}")
    if resume is False and checkpoint_exists:
        raise FileExistsError(
            f"resume=False requires a new job name, but {marker_location} points to {latest_checkpoint}"
        )

    if checkpoint_exists:
        print(f"Checkpoint policy {resume!r}: resuming {latest_checkpoint} from {marker_location}")
    else:
        print(f"Checkpoint policy {resume!r}: no checkpoint at {marker_location}; training from scratch")
    return checkpoint_exists
