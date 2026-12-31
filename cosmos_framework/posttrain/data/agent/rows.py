# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Agent episode identities, column layouts and tensor codecs shared by producers and readers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.storage import RowRef, StorageUri

if TYPE_CHECKING:
    import torch

    from cosmos_framework.posttrain.storage import StorageClient

SEGMENT_FIELDS = ("rl_ids", "rl_mask", "rl_logprobs", "rl_descriptor")
INDEX_FIELD = "rl_episode"
IMAGE_FIELDS = ("pixel_values", "image_grid_thw")
ROUTE_FIELDS = ("routing",)


def encode(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def training_storage_metadata(collection: str, *, save_sft_trajectory: bool) -> dict[str, Any]:
    """Only training sessions in a Full TQ launch use collection-scoped payloads."""
    if os.environ.get("POSTTRAIN_TQ_TRAJECTORY") != "1":
        return {}
    return {"tq_collection": collection, **({"tq_sft": True} if save_sft_trajectory else {})}


def tensor_digest(*values: torch.Tensor) -> str:
    """Hash layout and raw CPU storage, including BF16 without a NumPy dtype conversion."""
    import torch

    digest = hashlib.sha256()
    for tensor in values:
        digest.update(f"{tensor.dtype}:{tuple(tensor.shape)};".encode())
        digest.update(memoryview(tensor.contiguous().view(torch.uint8).numpy()))
    return digest.hexdigest()


def validate_ref(ref: Mapping[str, Any], ns: str | None, key: str, launch: str) -> None:
    if ref["launch"] != launch or ref["key"] != key or (ns is not None and ref["namespace"] != ns):
        raise ValueError(f"Stale or mismatched TQ reference for {key}")


def check_episode_uri(uri: str, namespace: str, sid: str) -> None:
    """Validate a handover against its collection and session without contacting storage."""
    ref = StorageUri.parse(uri).to_row_ref()
    if ref.namespace != namespace or ref.key.rpartition("/")[0] != f"episode/{sid}":
        raise ValueError("Invalid TQ episode identity")


def locate(uri: str | StorageUri, client: StorageClient) -> tuple[RowRef, str]:
    address = StorageUri.parse(uri) if isinstance(uri, str) else uri
    ref = address.to_row_ref()
    kind, sid, _ = ref.key.split("/")
    if kind != "episode" or address.launch_id != client.launch_id or ref.shard_id != client.pick_shard(sid):
        raise ValueError("Stale or mismatched TQ episode")
    return ref, sid


@dataclass(frozen=True)
class Segment:
    meta: dict
    prompt_length: int
    features: dict
    ids: torch.Tensor
    mask: torch.Tensor
    logprobs: torch.Tensor
    digest: str
    media: tuple[dict, ...] = ()

    def admission_view(self) -> dict:
        return {
            **self.meta,
            "token_ids": self.ids.tolist(),
            "loss_mask": self.mask.tolist(),
            "token_logprobs": self.logprobs.tolist(),
        }


@dataclass(frozen=True)
class EpisodeData:
    uri: str
    trace: dict
    segments: list[Segment]
    failed_inputs: dict

    def __str__(self) -> str:
        return self.uri


def segment_key(sid: str, index: int, digest: str) -> str:
    return f"segment/{sid}/{index}/{digest}"


def encode_segment(segment: dict, prepared: dict) -> dict[str, torch.Tensor]:
    import torch

    data = dict(segment)
    ids, mask, probs = (
        data.pop("token_ids"),
        data.pop("loss_mask"),
        data.pop("token_logprobs"),
    )
    prompt = prepared["token_ids"]
    if not 0 < len(prompt) < len(ids) or ids[: len(prompt)] != prompt or not all(mask[len(prompt) :]):
        raise ValueError("Last prompt is not the recorded segment prefix")
    if any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Invalid recorded token")
    # Session constructs the binary mask. Check sampled values before tensor conversion.
    values = []
    for keep, prob in zip(mask, probs, strict=True):
        if keep and type(prob) not in (float, int):
            raise ValueError("Invalid sampled logprob")
        values.append(prob if keep else 0.0)
    descriptor = encode(
        {
            "segment": data,
            "features": prepared.get("features") or {},
            "prompt_length": len(prompt),
            **({"media": prepared["media"]} if prepared.get("media") else {}),
        }
    )
    # Preserve original float precision for admission's comparison with the sampled outputs.
    return {
        "rl_ids": torch.tensor(ids, dtype=torch.long),
        "rl_mask": torch.tensor(mask, dtype=torch.bool),
        "rl_logprobs": torch.tensor(values, dtype=torch.float64),
        "rl_descriptor": torch.frombuffer(bytearray(descriptor), dtype=torch.uint8),
    }


def decode_segment(ids, mask, probs, desc, *, digest: str) -> Segment:
    meta = json.loads(desc.contiguous().numpy().tobytes())
    return Segment(
        meta["segment"], meta["prompt_length"], meta["features"], ids, mask, probs, digest, tuple(meta.get("media", ()))
    )
