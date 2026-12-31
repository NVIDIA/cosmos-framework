# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Export processed media, R3 and sealed rollout evidence to a live collection."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.data.agent.rows import (
    INDEX_FIELD,
    ROUTE_FIELDS,
    encode,
    encode_segment,
    segment_key,
    tensor_digest,
    validate_ref,
)
from cosmos_framework.posttrain.storage import RowRef, StorageUri, get_storage_client

if TYPE_CHECKING:
    import torch

    from cosmos_framework.posttrain.storage import StorageClient

HEADER = "x-posttrain-collection"
SFT_HEADER = "x-posttrain-sft"
DECODED_HEADER = "x-posttrain-decoded-images"
_ROUTING_DTYPES = ("uint8", "uint16", "int8", "int16", "int32", "int64")
CAPTURE_SFT: ContextVar[bool] = ContextVar("tq_capture_sft", default=False)
RENDER_COLLECTION: ContextVar[str | None] = ContextVar("tq_render_collection", default=None)
_ORIGINALS: ContextVar[dict[str, tuple[bytes, dict]] | None] = ContextVar("tq_sft_originals", default=None)
_DECODED: ContextVar[dict[str, tuple[bytes, dict]] | None] = ContextVar("tq_decoded_images", default=None)


@contextmanager
def render_collection(name: str | None, *, capture_sft: bool = False, capture_decoded: bool = False) -> Iterator[None]:
    token = RENDER_COLLECTION.set(name)
    export = CAPTURE_SFT.set(capture_sft and name is not None)
    pending = _ORIGINALS.set({} if CAPTURE_SFT.get() and os.environ.get("POSTTRAIN_ASYNC_PUBLICATION") == "1" else None)
    decoded = _DECODED.set({} if capture_decoded and name is not None else None)
    try:
        yield
    finally:
        _DECODED.reset(decoded)
        _ORIGINALS.reset(pending)
        CAPTURE_SFT.reset(export)
        RENDER_COLLECTION.reset(token)


def _store(
    ns: str,
    key: str,
    hint: str,
    fields: Mapping[str, bytes | torch.Tensor],
    *,
    dedup: bool,
    background: bool = False,
) -> dict[str, Any]:
    client = get_storage_client()
    shard = client.pick_shard(hint)
    ref = RowRef(namespace=ns, shard_id=shard, key=key)
    locator = {"launch": client.launch_id, "namespace": ns, "shard": shard, "key": key}
    if dedup and client.tensor_fields_ready(ref, tuple(fields)):
        return locator
    if background and client.put_async(ref, fields):
        locator["async_write"] = True
    else:
        client.put_row_at_key(shard, ns, key, fields)
    return locator


def capture_decoded_image(frames: Any) -> dict | None:
    """Retain the connector's exact pixels for strict vLLM teachers, independently of SFT."""
    pending = _DECODED.get()
    if pending is None:
        return None
    import io

    import numpy as np

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(frames), allow_pickle=False)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    return pending.setdefault(digest, (payload, {"sha256": digest, "size": len(payload)}))[1]


def store_captured_decoded(ns: str) -> None:
    """Publish on the feature worker. A missing teacher image invalidates the training input."""
    pending = _DECODED.get()
    if not pending:
        return
    for digest, (payload, descriptor) in pending.items():
        key = f"decoded/{digest}"
        descriptor["tq"] = _store(ns, key, key, {"decoded": payload}, dedup=True)
    pending.clear()


def sft_original(ns: str, payload: bytes, digest: str, *, shared: bool = False) -> dict[str, Any]:
    """Keep source bytes for the optional SFT export. RL requires only processed pixels."""
    key = f"sft/{digest}"
    try:
        if shared:
            client = get_storage_client()
            shard = client.pick_shard(key)
            client.put_sft_row(RowRef(ns, shard, key), payload)
            ref = {"launch": client.launch_id, "namespace": ns, "shard": shard, "key": key}
        else:
            ref = _store(ns, key, key, {"blob": payload}, dedup=True)
    except Exception:  # noqa: BLE001 -- an optional archive failure must not reject an RL draw
        logging.getLogger(__name__).exception("SFT source capture failed for %s", key)
        return {"sha256": digest}
    return {"sha256": digest, "size": len(payload), "tq": ref}


def read_sft_original(ns: str, original: Mapping[str, Any], *, client: StorageClient | None = None) -> bytes:
    """Read the original bytes before the controller releases the collection."""
    client = client or get_storage_client()
    digest = original["sha256"]
    ref = original.get("tq")
    if ref is None:
        raise ValueError("Missing original image for TQ SFT export")
    validate_ref(ref, ns, f"sft/{digest}", client.launch_id)
    (row,) = client.get_rows_raw_cols([RowRef(ns, ref["shard"], ref["key"])], ["blob"])
    raw = row["blob"]
    if len(raw) != original["size"] or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("TQ SFT source image changed after capture")
    return raw


def sft_namespace(collection: str) -> str:
    """SFT files can still be pending after the training collection has been retired."""
    if not isinstance(collection, str) or collection in ("", ".", "..") or "/" in collection:
        raise ValueError("Invalid SFT collection name")
    return f"sft-{collection}"


def capture_original(ns: str, url: str, payload: bytes, digest: str) -> dict:
    """Reuse the connector's original bytes. Each occurrence points at one descriptor per render."""
    pending = _ORIGINALS.get()
    if pending is None:
        return {"sha256": digest} if url.startswith("data:") else sft_original(ns, payload, digest)
    return pending.setdefault(digest, (payload, {"sha256": digest}))[1]


def store_captured_originals(collection: str) -> None:
    """Run on the feature worker, never on the HTTP event loop. Failure only invalidates SFT."""
    pending = _ORIGINALS.get()
    if not pending:
        return
    from cosmos_framework.posttrain.roles.rollout.serving.sft_export import image_mime

    ns = sft_namespace(collection)
    for digest, (payload, descriptor) in pending.items():
        try:
            mime = image_mime(payload)
            descriptor.update(sft_original(ns, payload, digest, shared=True), mime=mime)
        except Exception:  # noqa: BLE001 -- optional SFT cannot reject an RL request
            logging.getLogger(__name__).exception("SFT original capture failed for %s", digest)
    pending.clear()


def _check_image(client: StorageClient, ns: str, digest: str, image: dict) -> None:
    key = f"sft/{digest}"
    ref = image["tq"]
    validate_ref(ref, ns, key, client.launch_id)
    if (
        image["sha256"] != digest
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or type(image["size"]) is not int
        or image["size"] <= 0
        or ref["shard"] != client.pick_shard(key)
    ):
        raise ValueError("Invalid SFT image reference")


def publish_sft_snapshot(collection: str, trace: dict, segments: list[dict], media: dict[str, dict]) -> dict:
    """Publish the index last. Its messages reference the captured originals, never the RL rows."""
    client = get_storage_client()
    ns = sft_namespace(collection)
    sid = trace["session_id"]
    for digest, image in media.items():
        _check_image(client, ns, digest, image)
    body = json.dumps(
        {"trace": trace, "segments": segments, "media": media}, separators=(",", ":"), allow_nan=False
    ).encode()
    key = f"snapshot/{sid}/{hashlib.sha256(body).hexdigest()}"
    uri = client.put_sft_row(RowRef(ns, client.pick_shard(sid), key), body)
    return {
        "session_id": sid,
        "sft_uri": str(uri),
        "complete": trace["complete"],
        "snapshot_bytes": len(body),
        "image_bytes": sum(item["size"] for item in media.values()),
        "image_count": len(media),
    }


def check_sft_uri(uri: str, collection: str, session_id: str, *, client: StorageClient | None = None) -> None:
    """The HTTP caller can check identity without a storage connection. The writer also checks placement."""
    address = StorageUri.parse(uri)
    ref = address.to_row_ref()
    prefix, _, digest = ref.key.rpartition("/")
    if (
        not session_id
        or "/" in session_id
        or prefix != f"snapshot/{session_id}"
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or ref.namespace != sft_namespace(collection)
        or ref.shard_id < 0
        or (client and (address.launch_id != client.launch_id or ref.shard_id != client.pick_shard(session_id)))
    ):
        raise ValueError("Stale or mismatched SFT snapshot reference")


def load_sft_snapshot(
    sft_uri: str,
    *,
    client: StorageClient | None = None,
    collection: str | None = None,
    session_id: str | None = None,
) -> dict:
    from cosmos_framework.posttrain.roles.rollout.serving.sft_export import SFT_TRACE_PROTOCOL

    client = client or get_storage_client()
    ref = StorageUri.parse(sft_uri).to_row_ref()
    _, sid, digest = ref.key.split("/")
    check_sft_uri(
        sft_uri,
        ref.namespace.removeprefix("sft-") if collection is None else collection,
        sid if session_id is None else session_id,
        client=client,
    )
    (row,) = client.get_rows_raw_cols([ref], ["sft_snapshot"])
    body = row["sft_snapshot"]
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError("SFT snapshot content changed after publication")
    snapshot = json.loads(body)
    trace = snapshot["trace"]
    if trace["session_id"] != sid or trace["state"] != "SEALED" or trace["protocol"] != SFT_TRACE_PROTOCOL:
        raise ValueError("Invalid SFT snapshot session")
    if trace["segments"] != [segment["segment_id"] for segment in snapshot["segments"]]:
        raise ValueError("Invalid SFT snapshot segment order")
    for image_digest, item in snapshot["media"].items():
        _check_image(client, ref.namespace, image_digest, item)
    return snapshot


def load_sft_image(ref: dict, *, client: StorageClient | None = None) -> bytes:
    """Resolve only source bytes already bound to this launch by a checked SFT index."""
    client = client or get_storage_client()
    ns = ref["tq"]["namespace"]
    if not ns.startswith("sft-"):
        raise ValueError("Expected a separate SFT partition")
    _check_image(client, ns, ref["sha256"], ref)
    return read_sft_original(ns, ref, client=client)


def store_image(ns: str, pixels: torch.Tensor, grid: torch.Tensor, *, digest: str) -> dict[str, Any]:
    """Use the renderer's processed-item identity for storage and generation cache lookups."""
    if pixels.shape[0] != int(grid.prod()):
        raise ValueError("Processed image patches disagree with image_grid_thw")
    key = f"image/{digest}"
    ref = _store(ns, key, key, {"pixel_values": pixels, "image_grid_thw": grid}, dedup=True)
    return {"tq": ref, "sha256": digest, "grid_thw": grid.tolist()}


@dataclass(frozen=True)
class RoutingRef:
    """Evidence checked by the session without fetching the expert choices onto the proxy."""

    locator: dict[str, Any]
    shape: tuple[int, int, int]
    dtype: str

    @classmethod
    def parse(cls, value: Mapping[str, Any], ns: str, sid: str, rid: str) -> RoutingRef:
        validate_ref(value["tq"], ns, f"route/{sid}/{rid}", get_storage_client().launch_id)
        rows, layers, top_k = value["shape"]
        if any(type(n) is not int for n in (rows, layers, top_k)) or rows < 0 or min(layers, top_k) < 1:
            raise ValueError("Invalid TQ routing shape")
        if value["dtype"] not in _ROUTING_DTYPES:
            raise ValueError("Invalid TQ routing dtype")
        return cls(value["tq"], (rows, layers, top_k), value["dtype"])


def store_routing(ns: str, sid: str, rid: str, experts: Any) -> dict[str, Any]:
    import torch

    tensor = torch.as_tensor(experts).detach().cpu().contiguous()
    dtype = str(tensor.dtype).removeprefix("torch.")
    if tensor.ndim != 3 or dtype not in _ROUTING_DTYPES:
        raise ValueError("Expected integer routing [positions, layers, top_k]")
    background = os.environ.get("POSTTRAIN_TQ_ASYNC_R3") == "1"
    if background:
        if os.environ.get("POSTTRAIN_TQ_TRAJECTORY") != "1":
            raise ValueError("Asynchronous routing requires the full-trajectory publication barrier")
        # as_tensor() may share the engine's reusable NumPy buffer after this call returns.
        tensor = tensor.clone()
    ref = _store(ns, f"route/{sid}/{rid}", sid, {"routing": tensor}, dedup=False, background=background)
    return {"tq": ref, "shape": list(tensor.shape), "dtype": dtype}


def wait_for_routing(client: StorageClient, shard: int, ns: str, keys: list[str], *, timeout: float = 5.0) -> None:
    """Do not expose an episode until its asynchronous routing fields are ready."""
    try:
        client.wait_ready(shard, ns, keys, ROUTE_FIELDS, timeout=timeout)
    except TimeoutError as exc:
        raise TimeoutError(f"Unpublished R3 rows in {ns}: {exc}") from exc


def publish(trace: dict, segments: list[dict], inputs: dict[str, dict]) -> str:
    """Make the episode addressable only after the segment PUTs have completed."""
    client = get_storage_client()
    ns = trace["metadata"]["tq_collection"]
    sid = trace["session_id"]
    shard = client.pick_shard(sid)
    if [s["segment_id"] for s in segments] != trace["segments"]:
        raise ValueError("Unexpected TQ segment order")
    for prepared in inputs.values():
        features = prepared.get("features") or {}
        refs = features.get("kwargs_refs") or {}
        if features.get("kwargs_data") or set(refs) - {"image"}:
            raise ValueError("Only referenced TQ images are allowed")
        for image in refs.get("image", []):
            validate_ref(image["tq"], ns, "image/" + image["sha256"], client.launch_id)
        if trace["metadata"].get("rl_decoded_images"):
            media = prepared.get("media") or []
            if len(media) != len(refs.get("image", [])):
                raise ValueError("Missing decoded TQ teacher images")
            for item in media:
                decoded = item["artifacts"]["decoded"]
                validate_ref(decoded["tq"], ns, "decoded/" + decoded["sha256"], client.launch_id)
    digests = []
    pending = []
    for index, s in enumerate(segments):
        for piece in s.get("routing") or []:
            ref = piece["tq"]
            if ref.get("async_write"):
                if ref["shard"] != shard:
                    raise ValueError("Asynchronous R3 and its session must share a shard")
                pending.append(ref["key"])
        fields = encode_segment(s, inputs[s["requests"][-1]])
        digest = tensor_digest(*fields.values())
        client.put_row_at_key(shard, ns, segment_key(sid, index, digest), fields)
        digests.append(digest)
    if pending:
        wait_for_routing(client, shard, ns, pending)
    failures = {
        r["request_id"]: inputs[r["request_id"]]
        for r in trace["requests"]
        if r["status"] == "failed" and r.get("output_token_ids")
    }
    body = encode({"trace": trace, "digests": digests, "failed_inputs": failures})
    key = f"episode/{sid}/{hashlib.sha256(body).hexdigest()}"
    return str(client.put_row_at_key(shard, ns, key, {INDEX_FIELD: body}))
