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
"""Object-store credentials and the bounded Rust S3 store of the tokenizer Lance VQA media worker.

Split from ``tokenizer/uniae/datasets/lance_vqa_media_worker.py`` (RF-021-DATA-U handoff approved by RF-056 MR-O
Q-20). The data module :mod:`cosmos_framework.data.tokenizer.visual.lance_vqa_media_worker` serves the requests and the tool
:mod:`cosmos_framework.tools.tokenizer.visual.lance_vqa_media_worker` is the process entry point.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from obstore.store import ObjectStore, S3Store

_VQA_MEDIA_CONNECT_TIMEOUT = timedelta(seconds=5)
_VQA_MEDIA_REQUEST_TIMEOUT = timedelta(seconds=10)
_VQA_MEDIA_POOL_IDLE_TIMEOUT = timedelta(seconds=30)
_VQA_MEDIA_RETRY_TIMEOUT = timedelta(seconds=25)
_VQA_MEDIA_INTERNAL_RETRIES = 2


def _load_secret(creds_path: str | Path) -> dict[str, Any]:
    """Load one explicit S3-compatible credential document."""
    with open(creds_path) as credential_file:
        raw = json.load(credential_file)
    if not isinstance(raw, dict):
        raise ValueError("VQA media credential document must be a JSON object.")
    return raw


def build_vqa_object_store(creds_path: str | Path, bucket: str) -> ObjectStore:
    """Build a bounded Rust object store for one media bucket."""
    if not bucket:
        raise ValueError("VQA media object-store bucket must be non-empty.")
    raw = _load_secret(creds_path)
    access_key_id = raw.get("aws_access_key_id")
    secret_access_key = raw.get("aws_secret_access_key")
    if not isinstance(access_key_id, str) or not access_key_id:
        raise ValueError("VQA media credentials are missing aws_access_key_id.")
    if not isinstance(secret_access_key, str) or not secret_access_key:
        raise ValueError("VQA media credentials are missing aws_secret_access_key.")
    config: dict[str, Any] = {
        "access_key_id": access_key_id,
        "secret_access_key": secret_access_key,
        "virtual_hosted_style_request": False,
    }
    endpoint = raw.get("endpoint_url")
    if endpoint is not None:
        if not isinstance(endpoint, str) or not endpoint:
            raise ValueError("VQA media credential endpoint_url must be a non-empty string.")
        config["endpoint"] = endpoint
        if "storage.googleapis.com" in endpoint:
            config["unsigned_payload"] = True
    region = raw.get("region_name")
    if region is not None:
        if not isinstance(region, str) or not region:
            raise ValueError("VQA media credential region_name must be a non-empty string.")
        config["region"] = region
    session_token = raw.get("aws_session_token")
    if session_token is not None:
        if not isinstance(session_token, str) or not session_token:
            raise ValueError("VQA media credential aws_session_token must be a non-empty string.")
        config["session_token"] = session_token
    return S3Store(
        bucket,
        config=config,
        client_options={
            "connect_timeout": _VQA_MEDIA_CONNECT_TIMEOUT,
            "timeout": _VQA_MEDIA_REQUEST_TIMEOUT,
            "pool_idle_timeout": _VQA_MEDIA_POOL_IDLE_TIMEOUT,
        },
        retry_config={
            "max_retries": _VQA_MEDIA_INTERNAL_RETRIES,
            "retry_timeout": _VQA_MEDIA_RETRY_TIMEOUT,
        },
    )
