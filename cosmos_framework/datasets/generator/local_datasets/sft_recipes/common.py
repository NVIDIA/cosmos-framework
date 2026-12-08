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
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import boto3

from cosmos_framework.datasets.generator.local_datasets.helper import client_config, download_from_s3

# ---------------------------------------------------------------------------
# Caption sampler type
# ---------------------------------------------------------------------------
# Caption-sampling logic is recipe-specific: each recipe module defines its own
# module-level ``sample_video_caption`` or ``sample_image_caption`` functions.
# These are assigned to each ``TarEntry`` or ``SftEntry`` via the ``caption_sampler``
# field. This module only exposes the shared callable signature.

CaptionSamplerFn = Callable[..., tuple[str, str]]


@dataclass
class TarEntry:
    """One tar shard from a wdinfo-based WebDataset collection."""

    data_keys: list[str]
    root: str
    tar_key: str
    bucket: str
    credential_path: str
    # For image shards: hint for which metadata key holds the caption (e.g. "prompts",
    # "qwen2p5_7b_v4"). None means video data with standard caption_* keys.
    caption_type: str | None = None
    # Caption sampler — a function ``(metadata, window=None) -> (caption, key)``.
    # Optional: ``json_dataset`` ignores this and uses its own module-level
    # ``sample_caption`` based on per-record ``caption_weights``. Legacy
    # recipes used with ``midtrain_dataset`` still set it explicitly.
    caption_sampler: CaptionSamplerFn | None = field(default=None, kw_only=True)
    # Optional per-record metadata preprocessor. Called on each extracted
    # tar-record's metadata dict before ``process_one_sample`` consumes it.
    # Used by recipes whose wdinfo metadata schema does not natively carry
    # ``t2w_windows`` / ``caption_weights`` (e.g. action / egocentric data) —
    # the preprocessor returns a new dict with those fields populated so the
    # downstream code stays uniform.
    metadata_preprocessor: Callable[[dict[str, Any]], dict[str, Any]] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        assert "metas" in self.data_keys, f"TarEntry requires 'metas' in data_keys, got {self.data_keys}"

    @property
    def content_subdir(self) -> str:
        """The non-'metas' subdir holding the actual data (e.g. 'video', 'image', 'jpg')."""
        for key in self.data_keys:
            if key != "metas":
                return key
        raise ValueError(f"No content subdir found in data_keys: {self.data_keys}")

    @property
    def metas_s3_path(self) -> str:
        return f"s3://{self.bucket.strip('/')}/{self.root.strip('/')}/metas/{self.tar_key.strip('/')}"

    @property
    def content_s3_path(self) -> str:
        return f"s3://{self.bucket.strip('/')}/{self.root.strip('/')}/{self.content_subdir}/{self.tar_key.strip('/')}"

    @property
    def captions_s3_path(self) -> str | None:
        if self.caption_type is None:
            return None
        return f"s3://{self.bucket.strip('/')}/{self.root.strip('/')}/captions_{self.caption_type}/{self.tar_key.strip('/')}"


@dataclass
class SftEntry:
    """One individual video from an SFT JSONL datasource."""

    uuid: str
    s3_path: str
    metadata: dict[str, Any]
    credential_path: str
    # Caption sampler — a function ``(metadata, window=None) -> (caption, key)``.
    # Optional: see ``TarEntry.caption_sampler`` for the rationale.
    caption_sampler: CaptionSamplerFn | None = field(default=None, kw_only=True)


def s3_client_from_credential_path(credential_path: str) -> Any:
    with open(credential_path, encoding="utf-8") as f:
        cred_info = json.load(f)
    return boto3.client("s3", **cred_info, config=client_config)


def _multithread_load_wdinfos(wdinfos: list[dict[str, Any]], max_workers: int = 128) -> dict[str, dict[str, Any]]:
    """Download wdinfo JSONs in parallel.

    Wdinfos that 404 (or otherwise fail to download) are silently skipped —
    the recipe DB occasionally lists keys that no longer exist in the bucket
    (e.g. partial backfills). Callers must therefore tolerate missing entries
    in the returned dict.
    """

    def _load_wdinfo(
        wdinfo_path: str,
        bucket: str,
        client: Any,
    ) -> tuple[str, dict[str, Any] | None]:
        s3_url = f"s3://{bucket}/{wdinfo_path}"
        data = download_from_s3(client, s3_url)
        if data is None:
            return wdinfo_path, None
        return wdinfo_path, json.loads(data.decode("utf-8"))

    all_wdinfos: dict[str, dict[str, Any]] = {}
    credential_path_to_client: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for w in wdinfos:
            credential_path = w["credential_path"]
            bucket = w["bucket"]
            if credential_path not in credential_path_to_client:
                credential_path_to_client[credential_path] = s3_client_from_credential_path(credential_path)
            client = credential_path_to_client[credential_path]
            futures.append(
                executor.submit(
                    _load_wdinfo,
                    w["wdinfo_path"],
                    bucket,
                    client,
                )
            )
        n_missing = 0
        for fut in as_completed(futures):
            wdinfo_path, wdinfo = fut.result()
            if wdinfo is None:
                n_missing += 1
                continue
            all_wdinfos[wdinfo_path] = wdinfo
    if n_missing:
        from cosmos_framework.runtime.logging import log

        log.warning(f"_multithread_load_wdinfos: {n_missing}/{len(futures)} wdinfos missing (skipped)")
    return all_wdinfos


def _wdinfo_key_to_path_segments(wdinfo_key: str) -> tuple[str, str, str]:
    """Map a wdinfo object key to path segment strings (keep in sync with ``wdinfo_key_to_path_segments`` in ``midtrain_wds_browser_app``)."""
    key = wdinfo_key.strip().lstrip("/")
    # Some object stores (e.g. ``gcp_action``) nest the standard
    # ``webdataset/wdinfo/`` layout under an arbitrary bucket-side prefix
    # (e.g. ``cosmos3_action_data/embodiment_a/webdataset/wdinfo/...``). Strip any
    # such prefix so the remaining path matches the recipe layout.
    for marker in ("webdataset/wdinfo/", "wdinfo/"):
        idx = key.find(marker)
        if idx != -1:
            key = key[idx + len(marker) :]
            break
    else:
        raise AssertionError(f"wdinfo_key must contain 'wdinfo/' (or 'webdataset/wdinfo/' for gen_cap): {wdinfo_key}")
    parts = key.split("/")
    resolution = next((p for p in parts if p.startswith("resolution_")), None)
    aspect_ratio = next((p for p in parts if p.startswith("aspect_ratio_")), None)
    frames_seg = next((p for p in parts if p.startswith("frames_")), None)
    duration_seg = next((p for p in parts if p.startswith("duration_")), None)
    frames_or_duration = frames_seg or duration_seg
    assert resolution is not None, f"resolution is None for {wdinfo_key}"
    assert aspect_ratio is not None, f"aspect_ratio is None for {wdinfo_key}"
    assert frames_or_duration is not None, f"frames_or_duration is None for {wdinfo_key}"
    return resolution, aspect_ratio, frames_or_duration
