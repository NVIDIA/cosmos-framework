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

"""Prompt metadata formatting of the standalone inference requests."""

import json
from collections.abc import Callable, Sequence
from typing import Any

from cosmos_framework.inference.preprocessing.omni_requests import (
    ModelMode,
    NegativeMetadataMode,
    OmniSampleArgs,
)
from cosmos_framework.runtime.logging import log

#: Opens the duration/resolution metadata as its own paragraph, as every training caption that carries it does
#: (``augmentor_provider``, ``multiview_dataset`` and ``transfer_augmentors``: ``separator="\n\nMeta: "``, ``force_separator``).
CAPTION_META_SEPARATOR = "\n\nMeta: "


_PUBLIC_INFERENCE_CAPTIONS = True


def _append_public_metadata(prompt: str, text: str) -> str:
    return prompt.rstrip(".") + ". " + text


def _append_metadata(prompt: str, text: str) -> str:
    """Append one metadata sentence the way the training augmentors do.

    The first sentence opens a ``"\n\nMeta: "`` paragraph after the unchanged caption; later sentences continue it with
    the punctuation-aware separator (an empty caption gets the bare paragraph).
    """
    if not text:
        # An empty template (e.g. a pre-timestamped caption that disables duration) adds no sentence or paragraph.
        return prompt
    if CAPTION_META_SEPARATOR.rstrip() in prompt or prompt.startswith(CAPTION_META_SEPARATOR.strip()):
        # Continue the paragraph with the augmentors' punctuation-aware separator.
        return prompt + (" " if prompt.rstrip().endswith(".") else ". ") + text
    if not prompt:
        return CAPTION_META_SEPARATOR.lstrip() + text
    return prompt + CAPTION_META_SEPARATOR + text


def _with_audio_description(description: str, audio_description: object) -> str:
    """Append an audio caption the way training's ``AudioCaptionAppender`` does, before the "Meta:" paragraph.

    The sectioned midtrain audio caption (starting with "Speech:") follows a blank line; any other audio caption follows
    the default "Audio description:" label.
    """
    if not isinstance(audio_description, str) or not audio_description.strip():
        return description
    audio_description = audio_description.strip()
    separator = "\n\n" if audio_description.startswith("Speech:") else "\n\nAudio description: "
    return description.rstrip() + separator + audio_description


def _format_prompt_with_template(
    prompt: str,
    *,
    fps: int,
    num_frames: int,
    duration_template: str | None,
    resolution_template: str | None,
    h: int,
    w: int,
    force_duration_template: bool = False,
    truncate_duration: bool = False,
    append_metadata: Callable[[str, str], str] = _append_metadata,
) -> str:
    """Append duration/fps and resolution metadata to a prompt (see ``_append_metadata`` for the layout)."""
    prompt = prompt.strip()
    if duration_template is not None and (num_frames > 1 or force_duration_template):
        duration = num_frames / fps
        if truncate_duration:
            duration = int(duration)
        dur_text = duration_template.format(duration=duration, fps=fps)
        prompt = append_metadata(prompt, dur_text)

    prompt = prompt.strip()
    if resolution_template is not None:
        res_text = resolution_template.format(height=h, width=w)
        prompt = append_metadata(prompt, res_text)

    return prompt


def _parse_json_object_prompt(prompt: str) -> dict | None:
    """Return the parsed dict iff ``prompt`` is a JSON object string; else ``None``.

    JSON arrays / numbers / strings / nulls are NOT considered "JSON-object
    prompts" and return ``None`` so they continue down the plain-text path.
    """
    try:
        obj = json.loads(prompt)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _format_json_prompt_with_template(
    prompt_obj: dict,
    *,
    fps: int,
    num_frames: int,
    aspect_ratio: str | None,
    h: int,
    w: int,
    include_temporal_metadata: bool,
) -> str:
    """JSON-prompt counterpart to ``_format_prompt_with_template``.

    Injects structured metadata fields directly into the parsed prompt object,
    matching the training-time augmentors so the tokenizer sees the exact
    schema the model was trained on:

        - ``ResolutionTextInfo``        -> ``resolution: {"H": int, "W": int}``, ``aspect_ratio: str``
        - ``DurationFPSTextTimeStamps`` -> ``duration: "<int>s"``, ``fps: float`` for video samples only

    Always overwrites existing values for these keys, mirroring the augmentors'
    ``dict.update(...)`` semantics: the actual generation specs are the source
    of truth, regardless of what the input prompt may have specified.
    """
    metadata: dict[str, Any] = {}
    if include_temporal_metadata:
        duration_seconds = int(num_frames / fps) if fps > 0 else 0
        metadata.update(
            {
                "duration": f"{duration_seconds}s",
                "fps": float(fps),
            }
        )
    else:
        prompt_obj.pop("duration", None)
        prompt_obj.pop("fps", None)
    metadata["resolution"] = {"H": int(h), "W": int(w)}
    if aspect_ratio is not None:
        metadata["aspect_ratio"] = aspect_ratio

    prompt_obj.update(metadata)
    log.debug(f"Injected JSON-prompt metadata fields: {sorted(metadata.keys())}")

    return json.dumps(prompt_obj)


def _format_sample_prompt(
    raw_prompt: str,
    sample_args: OmniSampleArgs,
    *,
    h: int,
    w: int,
    duration_template: str | None,
    truncate_duration: bool = False,
    public_caption: bool = False,
) -> str:
    """Decorate one caption with the duration and resolution metadata training appended to it.

    Training captions carry the natural-language description, so a JSON prompt with a ``description`` is reduced to that
    text, followed by its ``audio_description`` in training's audio-caption format; other JSON prompts keep the
    structured metadata fields.
    """
    prompt_obj = _parse_json_object_prompt(raw_prompt)
    description = prompt_obj.get("description") if prompt_obj is not None else None
    if not public_caption and isinstance(description, str) and description.strip():
        raw_prompt = _with_audio_description(description, prompt_obj.get("audio_description"))
        prompt_obj = None
    if not public_caption and prompt_obj is None and not raw_prompt.strip():
        # Training's metadata augmentors leave an empty caption (e.g. a per-view dropout slot) untouched.
        return raw_prompt
    if prompt_obj is not None:
        return _format_json_prompt_with_template(
            prompt_obj,
            fps=sample_args.fps,
            num_frames=sample_args.num_frames,
            aspect_ratio=sample_args.aspect_ratio,
            h=h,
            w=w,
            include_temporal_metadata=sample_args.num_frames > 1,
        )
    if not sample_args.native_prompt_upsampling:
        return _format_prompt_with_template(
            raw_prompt,
            fps=sample_args.fps,
            num_frames=sample_args.num_frames,
            duration_template=duration_template,
            resolution_template=sample_args.resolution_template,
            h=h,
            w=w,
            truncate_duration=truncate_duration,
            append_metadata=_append_public_metadata if public_caption else _append_metadata,
        )
    # If native prompt upsampling is enabled, the duration and resolution
    # metadata are added into the upsampled JSON prompt directly.
    return raw_prompt


def _get_per_view_prompt_sample_data(
    sample_args: OmniSampleArgs,
    model: Any,
    view_prompts: Sequence[str],
    *,
    h: int,
    w: int,
    duration_template: str | None,
) -> dict:
    """The caption entry for a checkpoint that tokenizes one caption per camera.

    Every caption is decorated on its own, the way training's augmentors decorate each entry of
    the per-view caption list, and the sample's captions are nested one level deeper so the model
    reads a list of captions per sample instead of one prompt per sample.

    By default no negative caption is emitted. The model then pairs the conditional captions
    with one empty caption per camera, which training's caption dropout produced. An explicit
    per_view_negative_prompt opts into a shared negative caption, expanded per camera by the model.
    """
    if not view_prompts:
        raise ValueError("Per-view captions were requested for a sample that has no camera captions.")
    per_view_negative_prompt = getattr(sample_args, "per_view_negative_prompt", None)
    if sample_args.negative_prompt and per_view_negative_prompt is None:
        log.warning(
            "Ignoring negative_prompt: this checkpoint tokenizes one caption per camera, and its "
            "unconditional branch uses an empty caption per camera, as training's dropout did."
        )
    captions = [
        _format_sample_prompt(
            view_prompt,
            sample_args,
            h=h,
            w=w,
            duration_template=duration_template,
            # Multiview training uses whole seconds for both text and JSON captions.
            truncate_duration=True,
        )
        for view_prompt in view_prompts
    ]
    out: dict[str, Any] = {model.input_caption_key: [list(captions) for _ in range(sample_args.num_outputs)]}
    if per_view_negative_prompt:
        negative_caption = _format_sample_prompt(
            per_view_negative_prompt,
            sample_args,
            h=h,
            w=w,
            duration_template=duration_template,
            truncate_duration=True,
        )
        # A sample-level negative string is expanded to each camera by _expand_negative_captions.
        out["neg_" + model.input_caption_key] = [negative_caption] * sample_args.num_outputs
        log.info(f"Using an explicit negative caption for each of {len(view_prompts)} camera views.")
    return out


def get_prompt_sample_data(
    sample_args: OmniSampleArgs,
    model: Any,
    *,
    h: int,
    w: int,
    device: Any,
    view_prompts: list[str] | None = None,
) -> dict:
    duration_template = sample_args.duration_template
    inverse_duration_template = sample_args.inverse_duration_template
    if sample_args.autoregressive:
        duration_template = None
        inverse_duration_template = None

    if view_prompts is not None:
        return _get_per_view_prompt_sample_data(
            sample_args,
            model,
            view_prompts,
            h=h,
            w=w,
            duration_template=duration_template,
        )

    public_caption = (
        _PUBLIC_INFERENCE_CAPTIONS
        and getattr(sample_args, "model_mode", None) in (ModelMode.TEXT2IMAGE, ModelMode.TEXT2VIDEO)
        and not sample_args.autoregressive
        and not sample_args.multiview
        and not sample_args.transfer_hints
    )
    prompt = _format_sample_prompt(
        sample_args.prompt, sample_args, h=h, w=w, duration_template=duration_template, public_caption=public_caption
    )

    out = {
        model.input_caption_key: [prompt] * sample_args.num_outputs,
    }

    negative_prompt = sample_args.negative_prompt
    if sample_args.negative_metadata_mode == NegativeMetadataMode.SAME:
        negative_prompt = (
            _format_prompt_with_template(
                negative_prompt if negative_prompt is not None else "",
                fps=sample_args.fps,
                num_frames=sample_args.num_frames,
                duration_template=duration_template,
                append_metadata=_append_public_metadata if public_caption else _append_metadata,
                resolution_template=sample_args.resolution_template,
                h=h,
                w=w,
            )
            .lstrip(".")
            .strip()
        )
    elif sample_args.negative_metadata_mode == NegativeMetadataMode.INVERSE:
        negative_prompt = (
            _format_prompt_with_template(
                negative_prompt if negative_prompt is not None else "",
                fps=sample_args.fps,
                num_frames=sample_args.num_frames,
                duration_template=inverse_duration_template,
                append_metadata=_append_public_metadata if public_caption else _append_metadata,
                resolution_template=sample_args.inverse_resolution_template,
                h=h,
                w=w,
                force_duration_template=True,
            )
            .lstrip(".")
            .strip()
        )

    if negative_prompt:
        neg_key = "neg_" + model.input_caption_key
        out[neg_key] = [negative_prompt] * sample_args.num_outputs

    return out


# Retain the existing AR caller import while exposing the public helper.
_get_prompt_sample_data = get_prompt_sample_data
