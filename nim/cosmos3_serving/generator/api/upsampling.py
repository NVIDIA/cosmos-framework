# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Optional prompt upsampling for text-to-image and video generation.

Rewrites the user prompt into cosmos-framework's structured-JSON format via an
OpenAI-compatible endpoint, using the vendored templates. Callers fall back to
the raw prompt on any failure.
"""

import json
import mimetypes
import re
from base64 import b64encode
from functools import cache
from pathlib import Path
from string import Template
from typing import Any

import requests

from ...configs.generator import PromptUpsamplingConfig
from ..schemas import GeneratorRequest
from ..schemas.shapes import VIDEO_RES_SIZE_INFO, tier_and_aspect

_TEMPLATES_DIR = Path(__file__).with_name("upsampling_templates")
# Plain string; some backends reject content-parts for the system role.
_SYSTEM_MESSAGE: dict[str, Any] = {"role": "system", "content": "You are a helpful assistant."}
_I2V_IMAGE_NOTE = (
    "\nIMPORTANT - IMAGE INPUT: The attached image is the first frame of the "
    "video. Use it as visual ground truth for subject appearance, setting, "
    "lighting, and colors. The natural-language request primarily describes "
    "temporal/action intent. Your JSON must be consistent with what is visible "
    "in the image.\n"
)


@cache
def _load(style: str, name: str) -> str:
    return (_TEMPLATES_DIR / style / name).read_text(encoding="utf-8").rstrip("\n")


@cache
def _resolution_ratio_dict_text() -> str:
    table = {
        tier: {aspect: {"H": h, "W": w} for aspect, (w, h) in sizes.items()}
        for tier, sizes in VIDEO_RES_SIZE_INFO.items()
    }
    return json.dumps(table, indent=2)


def _templates(style: str, image_conditioned: bool, text_to_image: bool) -> tuple[str, str]:
    if text_to_image:
        base = "reasoner_t2i" if style == "reasoner" else "t2i"
        return _load(style, f"{base}_prompt.txt"), _load(style, f"{base}_json_schema.json")
    if style == "reasoner":
        base = "reasoner_i2v" if image_conditioned else "reasoner_t2v"
        return _load(style, f"{base}_prompt.txt"), _load(style, f"{base}_json_schema.json")
    return _load(style, "t2v_i2v_video_prompt.txt"), _load(style, "t2v_i2v_video_json_schema.json")


def _prompt_text(
    prompt: str,
    *,
    style: str,
    image_conditioned: bool,
    text_to_image: bool,
    tier: str,
    aspect: str,
    width: int,
    height: int,
    duration_secs: int,
    fps: int,
) -> str:
    prompt_template, json_schema = _templates(style, image_conditioned, text_to_image)

    if style == "reasoner":
        # Replace {placeholders} individually; str.format would trip on the
        # schema's JSON braces.
        text = Template(prompt_template).substitute(
            json_template=json_schema, nl_description=prompt.strip()
        )
        for placeholder, value in (
            ("{aspect_ratio}", aspect),
            ("{resolution_w}", str(width)),
            ("{resolution_h}", str(height)),
        ):
            text = text.replace(placeholder, value)
        if not text_to_image:
            for placeholder, value in (
                ("{duration}", f"{duration_secs // 60}:{duration_secs % 60:02d}"),
                ("{fps}", str(fps)),
            ):
                text = text.replace(placeholder, value)
        return text

    output_parameters = f"resolution {tier}, aspect_ratio {aspect}"
    if not text_to_image:
        output_parameters += f", duration {duration_secs}s, fps {fps}"
    nl_description = f"{prompt.strip()}\n\nOutput parameters: {output_parameters}."
    intro = (
        "Given the attached starting frame image and the user's natural-language request below"
        if image_conditioned
        else "Given the user's natural-language request below"
    )
    return Template(prompt_template).substitute(
        image_note=_I2V_IMAGE_NOTE if image_conditioned else "",
        intro=intro,
        json_template=json_schema,
        nl_description=nl_description,
        resolution_ratio_dict=_resolution_ratio_dict_text(),
    )


# The API stages conditioning images under a fixed .png filename regardless of
# the uploaded format, so sniff the bytes rather than trusting the extension.
_IMAGE_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF8", "image/gif"),
)


def _image_data_url(path: str) -> str:
    data = Path(path).read_bytes()
    mime = next((m for magic, m in _IMAGE_MAGIC if data.startswith(magic)), None)
    if mime is None and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    if mime is None:
        mime = mimetypes.guess_type(path)[0] or "image/png"
    return f"data:{mime};base64,{b64encode(data).decode('ascii')}"


def _messages(text: str, image_url: str) -> list[dict[str, Any]]:
    user_content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    if image_url:
        user_content.insert(0, {"type": "image_url", "image_url": {"url": image_url}})
    return [_SYSTEM_MESSAGE, {"role": "user", "content": user_content}]


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("upsampler response is not a JSON object")
    return parsed


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        )
    else:
        text = ""
    if not text.strip():
        raise ValueError("empty chat completion content")
    return text


class UpsamplerRequestError(RuntimeError):
    """A transport error category or HTTP status that is safe to log."""


def _chat_completion(cfg: PromptUpsamplingConfig, messages: list[dict[str, Any]]) -> str:
    # Accepts bare hosts, /v1 bases, or full .../chat/completions URLs;
    # always targets {base}/v1/chat/completions.
    base = cfg.endpoint_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"https://{base}"
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    payload: dict[str, Any] = {"model": cfg.model, "messages": messages, "max_tokens": cfg.max_tokens}
    if cfg.temperature is not None:
        payload["temperature"] = cfg.temperature
    if cfg.top_p is not None:
        payload["top_p"] = cfg.top_p
    if cfg.top_k is not None:
        payload["top_k"] = cfg.top_k
    if cfg.extra_body:
        payload.update(cfg.extra_body)
    headers = {"Content-Type": "application/json"}
    if api_key := cfg.api_key.get_secret_value():
        headers["Authorization"] = f"Bearer {api_key}"
    url = f"{base}/chat/completions"
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=cfg.timeout_s)
    except requests.RequestException as exc:
        raise UpsamplerRequestError(type(exc).__name__) from None
    if not response.ok:
        raise UpsamplerRequestError(f"HTTP {response.status_code}")
    return _content_text(response.json()["choices"][0]["message"]["content"])


def upsample_prompt(
    request: GeneratorRequest, *, image_path: str, height: int, width: int, cfg: PromptUpsamplingConfig
) -> str:
    """Return the upsampled structured-JSON prompt string. Raises on any failure."""
    tier, aspect = tier_and_aspect(request.resolution)
    duration_secs = int(request.num_frames / request.fps)
    fps = round(request.fps)
    text_to_image = request.model_mode == "text2image"
    image_conditioned = bool(image_path)

    text = _prompt_text(
        request.prompt or "",
        style=cfg.template_style,
        image_conditioned=image_conditioned,
        text_to_image=text_to_image,
        tier=tier,
        aspect=aspect,
        width=width,
        height=height,
        duration_secs=duration_secs,
        fps=fps,
    )
    messages = _messages(text, _image_data_url(image_path) if image_conditioned else "")
    data = _extract_json_object(_chat_completion(cfg, messages))

    # Reasoner scratchpad field; strip before the prompt goes downstream.
    data.pop("scene_imagination", None)
    # Pin output parameters authoritatively from the request.
    data["resolution"] = {"H": height, "W": width}
    data["aspect_ratio"] = aspect
    if text_to_image:
        # Do not pass through video-only metadata, even if an upsampler
        # disregards the selected T2I schema and returns it.
        data.pop("duration", None)
        data.pop("fps", None)
    else:
        data["duration"] = f"{duration_secs}s"
        data["fps"] = fps
    return json.dumps(data, ensure_ascii=True)
