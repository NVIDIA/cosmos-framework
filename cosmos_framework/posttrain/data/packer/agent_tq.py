# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Read the selected Agent GRPO episodes and materialize just the requested training inputs."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.data.agent.rows import (
    INDEX_FIELD,
    SEGMENT_FIELDS,
    EpisodeData,
    Segment,
    decode_segment,
    locate,
    segment_key,
    validate_ref,
)
from cosmos_framework.posttrain.data.agent.tensors import fetch
from cosmos_framework.posttrain.storage import RowRef, StorageUri, get_storage_client

if TYPE_CHECKING:
    import torch

    from cosmos_framework.posttrain.storage import StorageClient


def _segments(client: StorageClient, requests: list[tuple[RowRef, str, int, str]]) -> dict[tuple[RowRef, int], Segment]:
    """Batch by shard. One trainer request only fetches the selected segment."""
    groups = defaultdict(list)
    specs = defaultdict(list)
    for ref, sid, index, digest in requests:
        group = (ref.shard_id, ref.namespace, SEGMENT_FIELDS)
        groups[group].append(segment_key(sid, index, digest))
        specs[group].append((ref, index, digest))
    result = {}
    batches = client.tensor_batches(groups)
    for group, batch in batches.items():
        columns = [batch[name].unbind() for name in SEGMENT_FIELDS]
        for (ref, index, digest), ids, mask, probs, desc in zip(specs[group], *columns, strict=True):
            result[ref, index] = decode_segment(ids, mask, probs, desc, digest=digest)
    return result


def load_row(uri: str | StorageUri, sid: str, index: int, digest: str) -> Segment:
    client = get_storage_client()
    ref, session = locate(uri, client)
    if session != sid:
        raise ValueError("Unexpected TQ session")
    return _segments(client, [(ref, sid, index, digest)])[ref, index]


def _load_indices(client: StorageClient, uris: Sequence[str | StorageUri]) -> dict[str, tuple[RowRef, dict]]:
    identities = [locate(uri, client) for uri in uris]
    indices = {}
    rows = client.get_rows_raw_cols([ref for ref, _ in identities], [INDEX_FIELD])
    for uri, (ref, sid), fields in zip(uris, identities, rows, strict=True):
        body = json.loads(fields[INDEX_FIELD])
        trace = body["trace"]
        if (
            trace["session_id"] != sid
            or trace["metadata"]["tq_collection"] != ref.namespace
            or "subagent_response_ids" not in trace
            or len(trace["segments"]) != len(body["digests"])
        ):
            raise ValueError("Invalid TQ episode identity")
        indices[str(uri)] = ref, body
    return indices


def load_failed_inputs(uri: str | StorageUri) -> EpisodeData:
    """Read refusal inputs from the episode index without materializing unrelated segments."""
    _, body = _load_indices(get_storage_client(), [uri])[str(uri)]
    return EpisodeData(str(uri), body["trace"], [], body["failed_inputs"])


def load_episodes(uris: Sequence[str | StorageUri]) -> dict[str, EpisodeData]:
    if not uris:
        return {}
    client = get_storage_client()
    indices = _load_indices(client, uris)
    specs = [
        (ref, body["trace"]["session_id"], i, digest)
        for ref, body in indices.values()
        for i, digest in enumerate(body["digests"])
    ]
    segments = _segments(client, specs)
    return {
        u: EpisodeData(
            u,
            b["trace"],
            [segments[ref, i] for i in range(len(b["digests"]))],
            b["failed_inputs"],
        )
        for u, (ref, b) in indices.items()
    }


def decoded_images(ns: str, images: Sequence[Mapping[str, Any]]) -> list[bytes]:
    """Batch the selected teacher images, preserving repeated occurrences and prompt order."""
    client = get_storage_client()
    refs = []
    for image in images:
        key = f"decoded/{image['sha256']}"
        locator = image["tq"]
        validate_ref(locator, ns, key, client.launch_id)
        if locator["shard"] != client.pick_shard(key):
            raise ValueError("Unexpected TQ decoded image shard")
        refs.append(RowRef(ns, locator["shard"], key))
    return [row["decoded"] for row in client.get_rows_raw_cols(refs, ["decoded"])]


def training_inputs(
    ns: str, sid: str, pieces: Sequence[Mapping[str, Any]], features: Mapping[str, Any]
) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
    import torch

    refs = features.get("kwargs_refs") or {}
    routing, images = fetch(ns, sid, pieces, refs.get("image", []))
    if not images:
        return routing, {}
    pixels, grids = zip(*images, strict=True)
    return routing, {
        "pixel_values": pixels[0] if len(pixels) == 1 else torch.cat(pixels),
        "image_grid_thw": torch.stack(grids).to(torch.long),
    }
