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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from cosmos_framework.datasets.generator.multiview.camera_attributes import CAMERA_ATTRIBUTES
from cosmos_framework.datasets.generator.multiview.caption_format import (
    DEFAULT_CAPTION_PREFIXES,
    first_caption_paragraph,
    format_multiview_caption,
    format_separate_view_captions,
    format_view_caption,
)


@dataclass(frozen=True)
class MultiviewCaptionChunk:
    """One caption chunk, optionally kept as the same captions one per camera.

    ``view_prompts`` is used by a checkpoint that tokenizes each view's caption separately.
    It is ``None`` on a chunk read from a single caption file, which describes one camera.
    """

    index: int
    frame_start: int
    frame_end: int
    prompt: str
    view_prompts: list[str] | None = None
    # A structured JSON caption object; merged prompts pack it as an object, as training does.
    caption_payload: dict[str, Any] | None = None
    # Source ranges are end-exclusive, including when first-chunk camera ends differ.
    frame_ranges_by_camera: dict[str, tuple[int, int]] | None = None


# Style-keyed caption files predate the single-caption schema. They are still read, in this fixed
# order, so older MADS bundles keep working when no explicit style is selected.
LEGACY_CAPTION_KEYS: tuple[str, ...] = ("long", "av_long", "medium", "av_medium", "short", "av_short")


def chunks_from_structured_captions(payload: Mapping[str, Any]) -> list[MultiviewCaptionChunk]:
    """Read the ``caption_structured`` chunk map that MADS Tier-1 bundles and Lance rows carry.

    Shape is ``{"chunk_<start>_<end>": {"caption": str, "start_frame": int, "end_frame": int}}``
    with ``end_frame`` exclusive. Chunks are sorted by frame span rather than trusted in key
    order, matching the training-side ``_build_caption_chunk_map``.
    """
    chunk_map = payload.get("caption_structured")
    if isinstance(chunk_map, str):
        # Lance rows carry the map JSON-encoded inside a string column.
        try:
            chunk_map = json.loads(chunk_map)
        except json.JSONDecodeError as error:
            raise ValueError("caption_structured must be valid JSON when stored as a string.") from error
    if not isinstance(chunk_map, Mapping) or not chunk_map:
        raise ValueError("Multiview caption JSON must contain a non-empty caption_structured object.")

    entries: list[tuple[int, int, str, str]] = []
    for chunk_id, entry in chunk_map.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"Caption chunk {chunk_id!r} must be an object, got {type(entry).__name__}.")
        frame_start = entry.get("start_frame")
        frame_end = entry.get("end_frame")
        if (
            not isinstance(frame_start, int)
            or not isinstance(frame_end, int)
            or frame_start < 0
            or frame_end <= frame_start
        ):
            raise ValueError(
                f"Caption chunk {chunk_id!r} must have integer 0 <= start_frame < end_frame, "
                f"got start_frame={frame_start!r}, end_frame={frame_end!r}."
            )
        prompt = entry.get("caption")
        if not isinstance(prompt, str):
            raise ValueError(f"Caption chunk {chunk_id!r} must contain a caption string (which may be empty).")
        entries.append((frame_start, frame_end, str(chunk_id), prompt.strip()))

    entries.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return [
        MultiviewCaptionChunk(index=index, frame_start=frame_start, frame_end=frame_end, prompt=prompt)
        for index, (frame_start, frame_end, _chunk_id, prompt) in enumerate(entries)
    ]


def chunks_from_style_keyed_captions(payload: list[Any]) -> list[MultiviewCaptionChunk]:
    """Read the legacy schema: ``[{"frame_range": [start, end], "captions": {<style>: text}}]``.

    ``frame_range`` is end-inclusive, unlike ``caption_structured``'s exclusive ``end_frame``,
    hence the ``+ 1`` below.
    """
    chunks: list[MultiviewCaptionChunk] = []
    for index, entry in enumerate(payload):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Caption chunk {index} must be an object, got {type(entry).__name__}.")
        frame_range = entry.get("frame_range")
        if (
            not isinstance(frame_range, list)
            or len(frame_range) != 2
            or not all(isinstance(value, int) for value in frame_range)
        ):
            raise ValueError(f"Caption chunk {index} must contain integer frame_range=[start, end].")
        frame_start, frame_end_inclusive = frame_range
        if frame_start < 0 or frame_end_inclusive < frame_start:
            raise ValueError(f"Caption chunk {index} has invalid frame_range={frame_range}.")

        captions = entry.get("captions")
        if not isinstance(captions, Mapping):
            raise ValueError(f"Caption chunk {index} must contain a captions object.")
        prompt = next(
            (
                captions[key].strip()
                for key in LEGACY_CAPTION_KEYS
                if isinstance(captions.get(key), str) and captions[key].strip()
            ),
            None,
        )
        if prompt is None:
            # Explicit empty descriptions preserve camera slots, as per-view training dropout does.
            prompt = next(
                (captions[key].strip() for key in LEGACY_CAPTION_KEYS if isinstance(captions.get(key), str)),
                None,
            )
        if prompt is None:
            available_keys = ", ".join(sorted(str(key) for key in captions)) or "none"
            raise ValueError(
                f"Caption chunk {index} has no caption string under any of "
                f"{', '.join(LEGACY_CAPTION_KEYS)} (available keys: {available_keys})."
            )
        chunks.append(
            MultiviewCaptionChunk(
                index=index,
                frame_start=frame_start,
                frame_end=frame_end_inclusive + 1,
                prompt=prompt,
            )
        )
    return chunks


def parse_old_caption_chunks(payload: Any, *, caption_style: str | None = None) -> list[MultiviewCaptionChunk]:
    """Read the established structured mapping or style-keyed list."""
    if isinstance(payload, Mapping):
        chunk_map = payload.get("caption_structured")
        if isinstance(chunk_map, str):
            try:
                chunk_map = json.loads(chunk_map)
            except json.JSONDecodeError as error:
                raise ValueError("caption_structured must be valid JSON when stored as a string.") from error
        if not isinstance(chunk_map, Mapping) or not chunk_map:
            return chunks_from_structured_captions(payload)
        normalized = {}
        objects = {}
        for key, entry in chunk_map.items():
            if not isinstance(entry, Mapping):
                normalized[key] = entry
                continue
            caption = entry.get("caption_json", entry.get("caption"))
            if isinstance(caption, str):
                try:
                    decoded = json.loads(caption)
                except json.JSONDecodeError:
                    decoded = None
                if isinstance(decoded, dict):
                    caption = decoded
            if isinstance(caption, dict):
                caption_object = caption
                caption = json.dumps(caption)
                objects[caption] = caption_object
            normalized[key] = {**entry, "caption": caption}
        return [
            replace(chunk, caption_payload=objects.get(chunk.prompt))
            for chunk in chunks_from_structured_captions({"caption_structured": normalized})
        ]
    if isinstance(payload, list):
        if caption_style is not None:
            payload = [
                {**entry, "captions": {caption_style: entry["captions"].get(caption_style)}}
                if isinstance(entry, Mapping) and isinstance(entry.get("captions"), Mapping)
                else entry
                for entry in payload
            ]
        return chunks_from_style_keyed_captions(payload)
    raise ValueError("Expected multiview caption JSON to contain a caption_structured object or a list of chunks.")


def parse_new_caption_chunks(
    payload: Mapping[str, Any], *, caption_text_field: str = "caption"
) -> list[MultiviewCaptionChunk]:
    """Read valid AV-export chunks without substituting another caption field.

    Failed chunks are omitted from chunks[] by the exporter. Their intervals
    remain explicit gaps and must never be filled with a later caption.
    """
    entries = payload["chunks"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("AV caption JSON must contain a nonempty chunks list.")
    chunk_map: dict[str, Any] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"AV caption chunks[{index}] must be an object.")
        text = entry.get(caption_text_field)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"AV caption chunks[{index}] has no nonempty {caption_text_field!r} string.")
        start, end = entry.get("start_frame"), entry.get("end_frame")
        key = f"chunk_{start}_{end}"
        if key in chunk_map:
            raise ValueError(f"Duplicate AV caption interval {key}.")
        chunk_map[key] = {"caption": text, "start_frame": start, "end_frame": end}
    return chunks_from_structured_captions({"caption_structured": chunk_map})


def parse_multiview_caption_chunks(
    payload: Any,
    *,
    source: str = "caption payload",
    caption_text_field: str = "caption",
    caption_style: str | None = None,
) -> list[MultiviewCaptionChunk]:
    """Dispatch stored formats into the same ordered, end-exclusive chunks."""
    if caption_text_field not in ("caption", "caption_with_json"):
        raise ValueError(f"Unsupported caption_text_field: {caption_text_field!r}")
    if isinstance(payload, Mapping) and "chunks" in payload:
        chunks = parse_new_caption_chunks(payload, caption_text_field=caption_text_field)
    else:
        if caption_text_field != "caption":
            raise ValueError("caption_with_json requires the AV chunks format.")
        chunks = parse_old_caption_chunks(payload, caption_style=caption_style)
    if not chunks:
        raise ValueError(f"Multiview caption data is empty: {source}")
    return chunks


def load_multiview_caption_chunks(
    caption_path: Path,
    *,
    caption_text_field: str = "caption",
    caption_style: str | None = None,
    require_caption_style: bool = False,
) -> list[MultiviewCaptionChunk]:
    """Read stored captions, optionally requiring explicit style selection."""
    try:
        payload = json.loads(caption_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to read caption file {caption_path}") from error
    if require_caption_style and isinstance(payload, list) and caption_style is None:
        raise ValueError(f"Style-keyed caption file {caption_path} requires caption_style (short, medium, or long).")
    return parse_multiview_caption_chunks(
        payload, source=str(caption_path), caption_text_field=caption_text_field, caption_style=caption_style
    )


def validate_caption_coverage(camera_key: str, frame_range: tuple[int, int], required_range: tuple[int, int]) -> None:
    """Require a camera's caption to cover the requested half-open source interval."""
    start, end = frame_range
    required_start, required_end = required_range
    if start > required_start:
        missing = (required_start, min(start, required_end))
    elif end < required_end:
        missing = (max(end, required_start), required_end)
    else:
        return
    raise ValueError(f"Camera {camera_key!r} has uncovered frame range [{missing[0]}, {missing[1]}).")


def caption_chunk_frame_count(caption_chunks: list[MultiviewCaptionChunk], *, tokenizer: Any) -> int:
    """Frames to generate per chunk, derived from the span the captions describe.

    The generation loop shares one frame count across all chunks (it also splits the model output
    by it), so the chunks have to agree on their span. The span is then snapped through the
    tokenizer's own pixel/latent conversion, because only certain frame counts are representable;
    passing a raw span would either fail to encode or silently pad.

    ``tokenizer`` is duck-typed on ``get_latent_num_frames``/``get_pixel_num_frames`` so this stays
    a leaf module. It is the generation vision tokenizer in both runtimes, whose classes differ.
    """
    spans = sorted({chunk.frame_end - chunk.frame_start for chunk in caption_chunks})
    if len(spans) > 1:
        raise ValueError(
            f"Caption chunks cover differing frame counts {spans}; one count has to serve every "
            "chunk. Set multiview.num_video_frames_per_chunk to choose it explicitly."
        )
    return int(tokenizer.get_pixel_num_frames(tokenizer.get_latent_num_frames(spans[0])))


def label_view_captions(
    view_captions: Sequence[str | dict[str, Any]], *, camera_keys: Sequence[str]
) -> list[str | dict[str, Any]]:
    """Label each caption as the legacy merged-caption training dataloader does.

    The returned camera-ordered entries are merged by ``format_multiview_caption`` for a model
    reading one prompt.
    """
    unlabeled = [key for key in camera_keys if key not in DEFAULT_CAPTION_PREFIXES]
    if unlabeled:
        raise ValueError(
            f"No caption prefix is defined for camera(s) {', '.join(unlabeled)}; captions can only be "
            f"assembled for {', '.join(sorted(DEFAULT_CAPTION_PREFIXES))}."
        )
    return [
        format_view_caption(
            caption=caption,
            camera_name=camera_key,
            view_index=view_index,
            add_view_prefix=True,
            camera_prefixes=DEFAULT_CAPTION_PREFIXES,
        )
        for view_index, (camera_key, caption) in enumerate(zip(camera_keys, view_captions, strict=True))
    ]


def view_caption_texts(labeled_captions: Sequence[str | dict[str, Any]]) -> list[str]:
    """One caption string per camera, matching how the training tokenizer takes a caption payload.

    ``TextTokenizerTransform`` JSON-serializes a dict caption and passes a string through, so doing
    the same here keeps the per-view text identical to training's.
    """
    return [caption if isinstance(caption, str) else json.dumps(caption) for caption in labeled_captions]


def load_multiview_caption_chunks_per_view(
    views: Sequence[Any],
    *,
    first_only: bool = False,
    generated_frame_count: int | None = None,
    caption_text_field: str = "caption",
    caption_style: str | None = None,
    first_caption_paragraph_only: bool = False,
    first_chunk_may_start_late: bool = False,
) -> list[MultiviewCaptionChunk]:
    """Read every camera's caption file and assemble one prompt per chunk.

    Each chunk carries both forms: ``prompt`` is the merged text a model reading one prompt gets,
    and ``view_prompts`` is one caption per camera for a checkpoint trained with
    ``separate_view_text_tokenization``. Which one is packed is decided at generation time from the
    checkpoint's own recorded layout, not here.

    Style-keyed caption files require an explicit ``caption_style`` for inference.

    ``first_chunk_may_start_late`` lets a file's first chunk start after frame 0 (contiguity is then required from that
    chunk on): for a caller that checks the frames it needs against each chunk's range itself, so a caption that starts
    late is refused only for a window reaching before it.

    ``first_caption_paragraph_only`` matches short-window LiDAR training. It trims
    the raw text before adding camera headers; the default preserves full captions.

    Chunkwise rollout generates all cameras together and slices the model output by one shared
    frame count. Full rollouts require contiguous, aligned chunks. First-chunk requests
    retain each camera's opening range and use their shared span to derive a frame count;
    inference validates coverage against the resolved generated frame count.

    ``views`` is duck-typed on ``camera_key`` and ``caption_path`` -- the two attributes this requires
    -- so each runtime passes its own camera-args type unchanged. An optional ``identity_camera``
    attribute names the trained camera whose prefix and rig-header description a view receives;
    without it the view's ``camera_key`` is its identity. Same reason ``tokenizer`` is
    duck-typed in :func:`caption_chunk_frame_count`: naming either concrete type here would tie this
    leaf to one repo's arg schema.
    """
    per_view_chunks: list[list[MultiviewCaptionChunk]] = []
    for view in views:
        if view.caption_path is None:
            raise ValueError(
                f"multiview.load_caption_from_data=True needs a caption for camera {view.camera_key!r}. "
                "Set its caption_path, multiview.caption_path, or multiview.caption_root."
            )
        try:
            loaded = load_multiview_caption_chunks(
                Path(view.caption_path),
                caption_text_field=caption_text_field,
                caption_style=caption_style,
                require_caption_style=True,
            )
        except ValueError as error:
            window = (
                f"uncovered frame range [0, {generated_frame_count})"
                if generated_frame_count is not None
                else "no valid caption coverage"
            )
            raise ValueError(f"Camera {view.camera_key!r} has {window}: {error}") from error
        if not first_only:
            previous_end = loaded[0].frame_start if first_chunk_may_start_late else 0
            for chunk in loaded:
                if chunk.frame_start > previous_end:
                    raise ValueError(
                        f"Camera {view.camera_key!r} has uncovered frame range [{previous_end}, {chunk.frame_start})."
                    )
                if chunk.frame_start < previous_end:
                    raise ValueError(
                        f"Camera {view.camera_key!r} has overlapping caption frame range [{chunk.frame_start}, {previous_end})."
                    )
                previous_end = chunk.frame_end
        per_view_chunks.append(loaded[:1] if first_only else loaded)

    if not per_view_chunks:
        raise ValueError("Caption chunking requires at least one camera.")

    chunk_counts = {view.camera_key: len(chunks) for view, chunks in zip(views, per_view_chunks, strict=True)}
    if len(set(chunk_counts.values())) > 1:
        required_end = max(chunks[-1].frame_end for chunks in per_view_chunks)
        for view, chunks in zip(views, per_view_chunks, strict=True):
            if chunks[-1].frame_end < required_end:
                raise ValueError(
                    f"Camera {view.camera_key!r} has uncovered frame range [{chunks[-1].frame_end}, {required_end}); "
                    f"cameras disagree on their caption chunk count: {chunk_counts}."
                )
        raise ValueError(f"Cameras disagree on their caption chunk count: {chunk_counts}.")

    camera_keys = [view.camera_key for view in views]
    identity_keys = [getattr(view, "identity_camera", None) or view.camera_key for view in views]
    chunks: list[MultiviewCaptionChunk] = []
    for index, view_chunks in enumerate(zip(*per_view_chunks, strict=True)):
        spans = {(chunk.frame_start, chunk.frame_end) for chunk in view_chunks}
        if not first_only and len(spans) > 1:
            raise ValueError(
                f"Caption chunk {index} covers a different frame span per camera: "
                f"{ {key: (chunk.frame_start, chunk.frame_end) for key, chunk in zip(camera_keys, view_chunks, strict=True)} }."
            )
        frame_start, frame_end = (0, min(chunk.frame_end for chunk in view_chunks)) if first_only else spans.pop()
        # Preserve the legacy one-camera prefixes for a rig. Other datasets can use opaque
        # camera identifiers (for example PAIBench's ``dev1``), so retain their captions verbatim
        # rather than requiring a MADS-specific prefix. A model trained with
        # separate_view_text_tokenization receives the same selected-rig and current-camera
        # headers as the training dataloader when the rig is MADS. Which form is packed is decided
        # at generation time from the checkpoint's own training config.
        view_captions = [chunk.prompt for chunk in view_chunks]
        if first_caption_paragraph_only:
            view_captions = [first_caption_paragraph(caption) for caption in view_captions]
        use_camera_rig_prefix = all(identity_key in CAMERA_ATTRIBUTES for identity_key in identity_keys)
        merged_captions = []
        for chunk, text in zip(view_chunks, view_captions, strict=True):
            payload = chunk.caption_payload
            if payload is not None and first_caption_paragraph_only:
                raise ValueError("first_caption_paragraph_only requires a plain-text caption")
            merged_captions.append(text if payload is None else payload)
        labeled = (
            label_view_captions(merged_captions, camera_keys=identity_keys)
            if use_camera_rig_prefix
            else merged_captions
        )
        separate_view_captions = format_separate_view_captions(
            view_captions,
            camera_names=identity_keys,
            add_camera_rig_prefix=use_camera_rig_prefix,
            camera_attributes=CAMERA_ATTRIBUTES if use_camera_rig_prefix else None,
        )
        merged = format_multiview_caption(labeled, use_explicit_view_format=False, use_two_pass_format=False)
        chunks.append(
            MultiviewCaptionChunk(
                index=index,
                frame_start=frame_start,
                frame_end=frame_end,
                prompt=merged if isinstance(merged, str) else json.dumps(merged),
                view_prompts=view_caption_texts(separate_view_captions),
                frame_ranges_by_camera={
                    key: (chunk.frame_start, chunk.frame_end)
                    for key, chunk in zip(camera_keys, view_chunks, strict=True)
                },
            )
        )
    return chunks
