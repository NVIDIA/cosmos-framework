# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Official render endpoint bridge, request-local decoded-media recording and processed-media objects.

The renderer owns preprocessing. Live training collections publish processed image
tensors to TQ. File mode records the decoded frames and stores processed media in
AGENT_MEDIA_ROOT. Engines resolve either kind of kwargs_refs through processed_item.
TITO owns subsequent token continuity and loss masks, independently of this API.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import io
import json
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Never, Protocol, cast
from uuid import uuid4

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send
    from vllm.inputs import EngineInput
    from vllm.multimodal.media.base import MediaWithBytes
    from vllm.renderers.base import BaseRenderer

    from cosmos_framework.posttrain.roles.rollout.serving.vision import VisionIssue, VisionValidator


from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject


def _readonly(*args: object, **kwargs: object) -> Never:
    raise TypeError("validated media layout is read-only")


# Retain JSON wire compatibility and list equality with the engine's echo. Only fresh render
# data is frozen; inherited objects are already immutable and can be shared by identity.
class _MediaDict(dict):
    __setitem__ = __delitem__ = __ior__ = _readonly
    clear = pop = popitem = setdefault = update = _readonly

    def __deepcopy__(self, memo: dict[int, object]) -> _MediaDict:
        return self


class _MediaList(list):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _readonly
    append = clear = extend = insert = pop = remove = reverse = sort = _readonly

    def __deepcopy__(self, memo: dict[int, object]) -> _MediaList:
        return self


def _freeze(value: Any) -> Any:
    if isinstance(value, (_MediaDict, _MediaList)):
        return value
    if isinstance(value, dict):
        return _MediaDict((key, _freeze(item)) for key, item in value.items())
    if isinstance(value, list):
        return _MediaList(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class MediaOccurrence:
    message_index: int
    part_index: int
    modality: str
    source_digest: str
    semantic_sha256: str
    artifacts: JsonObject


@dataclass(frozen=True)
class RenderedPrompt:
    token_ids: tuple[int, ...]
    features: JsonObject | None
    sampling_params: JsonObject
    media: tuple[MediaOccurrence, ...]

    def freeze_media(self) -> RenderedPrompt:
        if not self.media and self.features is None:
            return self
        return replace(
            self,
            features=_freeze(self.features),
            media=tuple(
                item if isinstance(item.artifacts, _MediaDict) else replace(item, artifacts=_freeze(item.artifacts))
                for item in self.media
            ),
        )

    def validate_vision(self, validator: VisionValidator) -> VisionIssue | None:
        grids: dict[str, list[list[int]]] = {}
        for item in self.media:
            processed = cast(dict, item.artifacts["processed"])
            grids.setdefault(item.modality, []).append(processed[f"{item.modality}_grid_thw"])
        return validator.validate_prompt_tokens(
            self.token_ids, grids=grids, placeholders=cast(dict, (self.features or {}).get("mm_placeholders") or {})
        )


class RenderTransport(Protocol):
    async def render(self, request: JsonObject) -> JsonObject:
        """POST ``request`` to an engine's ``/v1/chat/completions/render`` and return its JSON payload
        (``proxy.RenderRoute``: the session's engine, timed)."""
        ...


_capture: ContextVar[list[JsonObject] | None] = ContextVar("agent_render_media", default=None)


@contextmanager
def capture_media() -> Iterator[list[JsonObject]]:
    """The serving render call owns the context; concurrent requests cannot mix."""
    records: list[JsonObject] = []
    token = _capture.set(records)
    try:
        yield records
    finally:
        _capture.reset(token)


class CollectionMiddleware:
    """Scope media to the entire render request, including feature extraction after capture_media exits."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] != "/v1/chat/completions/render":
            await self.app(scope, receive, send)
            return
        from starlette.datastructures import Headers

        from cosmos_framework.posttrain.roles.rollout.serving.tq_export import (
            DECODED_HEADER,
            HEADER,
            SFT_HEADER,
            render_collection,
        )

        headers = Headers(scope=scope)
        with render_collection(
            headers.get(HEADER),
            capture_sft=headers.get(SFT_HEADER) == "1",
            capture_decoded=headers.get(DECODED_HEADER) == "1",
        ):
            await self.app(scope, receive, send)


def _save(payload: bytes, suffix: str) -> JsonObject:
    from cosmos_framework.posttrain.checkpoint.io import fsync_directory

    digest = hashlib.sha256(payload).hexdigest()
    root = Path(os.environ["AGENT_MEDIA_ROOT"])
    root.mkdir(parents=True, exist_ok=True)
    target = root / (digest + suffix)
    if not target.exists():
        temporary = root / (digest + "." + uuid4().hex + ".partial")
        with temporary.open("xb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, target)
        fsync_directory(str(root))
    return {"path": str(target.resolve()), "sha256": digest, "size": len(payload)}


async def render_features(
    engine_input: Any, extract: Callable[[Any], Any], renderer: BaseRenderer, processor_kwargs: JsonObject
) -> tuple[Any, JsonObject]:
    """Build the features and processing summary from the same rendered items."""
    from cosmos_framework.posttrain.roles.rollout.serving.tq_export import RENDER_COLLECTION

    ns = RENDER_COLLECTION.get()
    if ns is None:
        features = store_processed_items(extract(engine_input))
        return features, describe_processed_media(engine_input, renderer, processor_kwargs)
    if engine_input.get("type") != "multimodal":
        return None, {}
    from vllm.entrypoints.scale_out.token_in_token_out.mm_features import placeholder_ranges_from_engine_input
    from vllm.entrypoints.scale_out.token_in_token_out.protocol import MultiModalFeatures

    placeholders = placeholder_ranges_from_engine_input(engine_input)
    if placeholders is None:
        raise ValueError("Missing multimodal placeholders for TQ image inputs")
    refs, processing = await asyncio.to_thread(_store_images, ns, engine_input, renderer, processor_kwargs)
    features = MultiModalFeatures(
        mm_hashes=engine_input["mm_hashes"],
        mm_placeholders=placeholders,
        kwargs_refs={"image": refs},
    )
    return features, processing


def _store_images(
    ns: str, engine_input: Any, renderer: BaseRenderer, processor_kwargs: JsonObject
) -> tuple[list[JsonObject], JsonObject]:
    from vllm.multimodal.inputs import MultiModalBatchedField, MultiModalFlatField

    from cosmos_framework.posttrain.roles.rollout.serving.tq_export import (
        store_captured_decoded,
        store_captured_originals,
        store_image,
    )

    kwargs = engine_input["mm_kwargs"]
    if set(kwargs) != {"image"}:
        raise ValueError("Native Agent GRPO only supports image inputs")
    processing = describe_processed_media(engine_input, renderer, processor_kwargs)
    refs = []
    summaries = cast(list[JsonObject], processing["image"])
    for item, summary in zip(kwargs["image"], summaries, strict=True):
        if set(item) != {"pixel_values", "image_grid_thw"}:
            raise ValueError("Expected complete processed image tensors")
        p, g = item["pixel_values"], item["image_grid_thw"]
        if (
            not isinstance(p.field, MultiModalFlatField)
            or p.field.dim != 0
            or not isinstance(g.field, MultiModalBatchedField)
        ):
            raise ValueError("Unsupported processed image field layout")
        ref = store_image(ns, p.data, g.data, digest=cast(str, summary["semantic_sha256"]))
        ref["keep_on_cpu"] = [p.field.keep_on_cpu, g.field.keep_on_cpu]
        refs.append(ref)
    store_captured_decoded(ns)
    store_captured_originals(ns)
    return refs, processing


_native_cache: OrderedDict[tuple[str, str, str], tuple[Any, Any]] = OrderedDict()
_native_bytes = 0
_native_lock = threading.Lock()


def _generation_tensors(ref: JsonObject) -> tuple[Any, Any]:
    from cosmos_framework.posttrain.data.agent.rows import validate_ref
    from cosmos_framework.posttrain.data.agent.tensors import fetch
    from cosmos_framework.posttrain.storage import get_storage_client

    client = get_storage_client()
    global _native_bytes
    digest, locator = ref["sha256"], ref["tq"]
    if not isinstance(digest, str) or not isinstance(locator, dict):
        raise ValueError("Invalid TQ image reference")
    namespace = locator.get("namespace")
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("Missing TQ image namespace")
    launch = client.launch_id
    key = (launch, namespace, digest)
    with _native_lock:
        hit = _native_cache.get(key)
        if hit is not None:
            validate_ref(locator, None, f"image/{digest}", launch)
            _native_cache.move_to_end(key)
            return hit
    _, images = fetch(None, "", (), [ref])
    hit = images[0]
    limit = int(os.environ["AGENT_MEDIA_CACHE_BYTES"])
    with _native_lock:
        if key not in _native_cache:
            _native_cache[key] = hit
            _native_bytes += sum(t.nbytes for t in hit)
        while _native_bytes > limit and _native_cache:
            _, old = _native_cache.popitem(last=False)
            _native_bytes -= sum(t.nbytes for t in old)
    return hit


def _native_item(ref: JsonObject) -> Any:
    from vllm.multimodal.inputs import (
        MultiModalBatchedField,
        MultiModalFieldElem,
        MultiModalFlatField,
        MultiModalKwargsItem,
    )

    flags = ref["keep_on_cpu"]
    if not isinstance(flags, list) or len(flags) != 2:
        raise ValueError("Invalid TQ image field placement")
    keep_p, keep_g = flags
    if not isinstance(keep_p, bool) or not isinstance(keep_g, bool):
        raise ValueError("Expected boolean keep_on_cpu flags for TQ image fields")
    pixels, grid = _generation_tensors(ref)
    return MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                data=pixels, field=MultiModalFlatField(slices=[slice(0, len(pixels))], dim=0, keep_on_cpu=keep_p)
            ),
            "image_grid_thw": MultiModalFieldElem(data=grid, field=MultiModalBatchedField(keep_on_cpu=keep_g)),
        }
    )


def store_processed_items(features: Any) -> Any:
    """Render side: each processed item's inline base64 (``kwargs_data``) becomes a stored object (``kwargs_refs``).

    The object is vLLM's msgpack encoding of the item, written once per content (``_save``); ``features`` is the
    render's ``MultiModalFeatures``, or None for a text-only prompt.
    """
    if features is None or features.kwargs_data is None:
        return features
    references = {}
    for modality, items in features.kwargs_data.items():
        if any(item is None for item in items):
            raise ValueError("Agent renderer must return full processed media, not cache references")
        references[modality] = [_save(base64.b64decode(item), ".mm") for item in items]
    return features.model_copy(update={"kwargs_data": None, "kwargs_refs": references})


_SHA256 = re.compile(r"[0-9a-f]{64}")
# Generate side: raw bytes of recently read processed items, least recently used first, at most
# ``AGENT_MEDIA_CACHE_BYTES`` in total (one item larger than that is still read, then dropped).
_processed: OrderedDict[str, bytes] = OrderedDict()
_processed_bytes = 0
_decoder = None


def processed_item(reference: JsonObject) -> Any:
    """Resolve a prepared single-turn item, a TQ image or a file-backed Harbor item.

    File-backed objects must match their recorded size and SHA-256.
    """
    if "prepared_prompt_id" in reference:
        from cosmos_framework.posttrain.roles.rollout.serving.prepared_prompt import worker_item

        return worker_item(reference)
    if "tq" in reference:
        return _native_item(reference)
    global _processed_bytes, _decoder
    from vllm.multimodal.inputs import MultiModalKwargsItem
    from vllm.v1.serial_utils import MsgpackDecoder

    digest = reference["sha256"]
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ValueError(f"processed media reference has no SHA-256 name: {digest!r}")
    data = _processed.pop(digest, None)
    if data is None:
        data = (Path(os.environ["AGENT_MEDIA_ROOT"]) / (digest + ".mm")).read_bytes()
        if len(data) != reference["size"] or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"processed media object {digest}.mm is missing bytes or changed")
        _processed_bytes += len(data)
    _processed[digest] = data
    limit = int(os.environ["AGENT_MEDIA_CACHE_BYTES"])
    while _processed_bytes > limit and _processed:
        _processed_bytes -= len(_processed.popitem(last=False)[1])
    if _decoder is None:
        _decoder = MsgpackDecoder(t=MultiModalKwargsItem)
    return _decoder.decode(data)


def record_decoded_media(modality: str, url: str, result: MediaWithBytes, io_config: JsonObject) -> None:
    """Called only after the official connector decoded the actual request media."""
    records = _capture.get()
    if records is None:
        return
    import numpy as np

    from cosmos_framework.posttrain.roles.rollout.serving.tq_export import RENDER_COLLECTION

    if modality == "video":
        frames, metadata = result.media
        indices = metadata.get("frames_indices")
        if indices is None or len(indices) != len(frames):
            raise ValueError("Decoded video must report an original frame index for every frame")
    else:
        frames = result.media
        metadata = {"width": result.media.width, "height": result.media.height, "mode": result.media.mode}
    decoded = None
    if (ns := RENDER_COLLECTION.get()) is not None:
        from cosmos_framework.posttrain.roles.rollout.serving.tq_export import (
            CAPTURE_SFT,
            capture_decoded_image,
            capture_original,
        )

        # TITO needs identities only. SFT can also retain the exact encoded source.
        digest = hashlib.sha256(result.original_bytes).hexdigest()
        original: JsonObject = {"sha256": digest}
        if modality == "image":
            decoded = capture_decoded_image(frames)
            if CAPTURE_SFT.get():
                original = capture_original(ns, url, result.original_bytes, digest)
    else:
        original = _save(result.original_bytes, ".source")
        buffer = io.BytesIO()
        np.save(buffer, np.asarray(frames), allow_pickle=False)
        decoded = _save(buffer.getvalue(), ".npy")
    # Round-trip with strict JSON to reject unrecordable decoder metadata.
    metadata = json.loads(json.dumps(metadata, allow_nan=False))
    records.append(
        {
            "modality": modality,
            "url_sha256": hashlib.sha256(url.encode()).hexdigest(),
            "original": original,
            **({"decoded": decoded} if decoded is not None else {}),
            "metadata": metadata,
            "media_io_kwargs": io_config,
        }
    )


def describe_processed_media(
    engine_input: EngineInput, renderer: BaseRenderer, processor_kwargs: JsonObject
) -> JsonObject:
    """Record per-item tensor identity and actual qualified-processor metadata."""
    if engine_input.get("type") != "multimodal":
        return {}
    from vllm.multimodal.hasher import MultiModalHasher
    from vllm.multimodal.inputs import MultiModalBatchedField, MultiModalFlatField, MultiModalSharedField

    result: JsonObject = {}
    for modality, items in engine_input["mm_kwargs"].items():
        summaries = []
        for item in items:
            if item is None:
                raise ValueError("Agent renderer must return full processed media, not cache references")
            fields: dict[str, JsonObject] = {}
            data = {}
            for key in sorted(item):
                element = item[key]
                field = element.field
                if type(field) not in (MultiModalBatchedField, MultiModalFlatField, MultiModalSharedField):
                    raise ValueError(f"Unsupported multimodal field at {modality}.{key}: {type(field).__name__}")
                fields[key] = {"type": type(field).__name__, "keep_on_cpu": field.keep_on_cpu}
                if isinstance(field, MultiModalFlatField):
                    fields[key]["dim"] = field.dim
                # slices and SharedField.batch_size describe the source batch.
                # The already-split data and these reduction semantics own item identity.
                data[key] = element.data
            # HF to_dict() contains processor defaults; call-time overrides are
            # recorded separately because they need not mutate that config.
            summary: JsonObject = {
                "processor_kwargs": processor_kwargs,
                "semantic_sha256": MultiModalHasher.hash_kwargs(
                    "sha256", schema="vllm-mm-item-v1", modality=modality, data=data, fields=fields
                ),
            }
            for key in ("image_grid_thw", "video_grid_thw", "timestamps", "second_per_grid_ts"):
                if key in item:
                    data = item[key].data
                    summary[key] = data.tolist() if hasattr(data, "tolist") else data
            if modality == "video":
                processor = renderer.get_mm_processor().info.get_hf_processor(**processor_kwargs).video_processor
                summary["temporal_patch_size"] = processor.temporal_patch_size
                summary["processor"] = processor.to_dict()
            summaries.append(summary)
        result[modality] = summaries
    return result


async def render(client: RenderTransport, chat: JsonObject) -> RenderedPrompt:
    """Render a normalized Chat request without generating or committing state.

    ``client`` reaches the session's qualified engine. Video sampling is
    performed by the official decoder, never a second time in the processor.
    """
    request = dict(chat)
    # Rendering discovers context length. The proxy sets the output budget only
    # after reconstructing the exact TITO prefix; reserving it here rejects valid inputs.
    request.pop("max_completion_tokens", None)
    request["max_tokens"] = 1
    processor = dict(cast(dict, request.get("mm_processor_kwargs") or {}))
    if processor.get("do_sample_frames", False):
        raise ValueError("mm_processor_kwargs.do_sample_frames must be false; use media_io_kwargs.video")
    processor["do_sample_frames"] = False
    request["mm_processor_kwargs"] = processor
    request["return_assistant_tokens_mask"] = False
    payload = await client.render(request)
    if not isinstance(payload, dict) or not isinstance(payload.get("token_ids"), list):
        raise ValueError("Renderer did not return token_ids")
    features = payload.get("features")
    processing = payload.get("media_processing")
    if features is not None and not isinstance(features, dict):
        raise ValueError("Renderer features must be an object or null")
    hashes = (features or {}).get("mm_hashes") or {}
    if not isinstance(hashes, dict):
        raise ValueError("Renderer features.mm_hashes must be an object")
    if not isinstance(processing, dict) or set(processing) != set(hashes):
        raise ValueError("Renderer media_processing modalities do not match features.mm_hashes")
    for modality, values in hashes.items():
        summaries = processing[modality]
        if not isinstance(values, list) or not isinstance(summaries, list) or len(summaries) != len(values):
            raise ValueError(f"Renderer media_processing.{modality} count does not match features.mm_hashes")
        for index, summary in enumerate(summaries):
            digest = summary.get("semantic_sha256") if isinstance(summary, dict) else None
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"Renderer media_processing.{modality}[{index}].semantic_sha256 is missing or invalid")
    records = payload.get("media_artifacts", [])
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("Renderer media_artifacts must be a list of objects")
    artifacts = cast(list[dict[str, Any]], records)
    processed_items = cast(dict[str, list[dict[str, Any]]], processing)
    occurrences = []
    modality_counts: dict[str, int] = {}
    for message_index, message in enumerate(cast(list[dict], request["messages"])):
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for part_index, part in enumerate(content):
            kind = part.get("type")
            if kind not in {"image_url", "video_url"}:
                continue
            value = part[kind]
            url = value["url"] if isinstance(value, dict) else value
            url_digest = hashlib.sha256(url.encode()).hexdigest()
            modality = kind.removesuffix("_url")
            matches = [r for r in artifacts if r["modality"] == modality and r["url_sha256"] == url_digest]
            if not matches:
                raise ValueError(f"Renderer omitted decoded media at messages[{message_index}].content[{part_index}]")
            digests = {(r["original"]["sha256"], r.get("decoded", {}).get("sha256")) for r in matches}
            if len(digests) != 1:
                raise ValueError(
                    f"Media changed while rendering messages[{message_index}].content[{part_index}]; "
                    "use an immutable media reference"
                )
            match = matches[0]
            index = modality_counts.get(modality, 0)
            modality_counts[modality] = index + 1
            if index >= len(processed_items.get(modality, [])):
                raise ValueError(f"Renderer omitted processed media at messages[{message_index}].content[{part_index}]")
            processed = processed_items[modality][index]
            artifact = copy.deepcopy({**match, "processed": processed})
            if modality == "video":
                indices = match["metadata"]["frames_indices"]
                grid = processed["video_grid_thw"]
                temporal = processed["temporal_patch_size"]
                padding = grid[0] * temporal - len(indices)
                if not 0 <= padding < temporal:
                    raise ValueError("Processed video grid contradicts the actual decoded frame count")
                artifact["frame_indices_after_padding"] = [*indices, *([indices[-1]] * padding)]
                artifact["temporal_padding_frames"] = padding
            occurrences.append(
                MediaOccurrence(
                    message_index,
                    part_index,
                    modality,
                    match["original"]["sha256"],
                    processed["semantic_sha256"],
                    artifact,
                )
            )
    if modality_counts != {modality: len(values) for modality, values in hashes.items()}:
        raise ValueError("Renderer processed media counts do not match the requested media occurrences")
    from cosmos_framework.posttrain.roles.rollout.serving.parsing import bound_tool_sampling

    sampling_params = bound_tool_sampling(payload["sampling_params"])
    return RenderedPrompt(tuple(payload["token_ids"]), features, sampling_params, tuple(occurrences))
