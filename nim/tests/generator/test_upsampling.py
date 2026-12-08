# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Unit tests for optional prompt upsampling configuration and generation modes."""

import json
from types import SimpleNamespace

import pytest
from cosmos3_serving.configs.generator import GeneratorConfig
from cosmos3_serving.generator.api import upsampling
from pydantic import SecretStr


def _load():
    return GeneratorConfig().resolve().prompt_upsampling


def _cfg(style="external_api", **overrides):
    fields = {
        "enabled": True,
        "endpoint_url": "http://upsampler/v1",
        "model": "test-model",
        "api_key": SecretStr("secret-key"),
        "template_style": style,
        "timeout_s": 120,
        "max_tokens": 8192,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "extra_body": {},
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _request(
    prompt, resolution="720_16_9", num_frames=121, fps=24.0, *, text_to_image=False
):
    return SimpleNamespace(
        prompt=prompt,
        resolution=resolution,
        num_frames=num_frames,
        fps=fps,
        model_mode="text2image" if text_to_image else "text2video",
    )


class _FakeResponse:
    def __init__(self, content, *, ok=True, status_code=200, text=""):
        self._content = content
        self.ok = ok
        self.status_code = status_code
        self.text = text

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _patch_requests(monkeypatch, content, sink, *, response=None):
    def _post(url, *, json, headers, timeout):
        sink.update(url=url, json=json, headers=headers, timeout=timeout)
        return response if response is not None else _FakeResponse(content)

    # Replace the whole module reference; robust to sibling suites stubbing requests.
    monkeypatch.setattr(upsampling, "requests", SimpleNamespace(post=_post))


# --- config validation ------------------------------------------------------


def test_disabled_by_default(monkeypatch):
    cfg = _load()
    assert cfg.enabled is False


def test_enabled_requires_endpoint_model_key(monkeypatch):
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENABLED", "1")
    with pytest.raises(ValueError, match="required config is missing"):
        _load()


def test_enabled_rejects_unknown_style(monkeypatch):
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENDPOINT_URL", "http://x/v1")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__MODEL", "m")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__API_KEY", "k")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__TEMPLATE_STYLE", "bogus")
    with pytest.raises(ValueError, match="TEMPLATE_STYLE"):
        _load()


def test_enabled_with_valid_config(monkeypatch):
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENABLED", "true")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENDPOINT_URL", "http://x/v1")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__MODEL", "claude-opus-4-6")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__API_KEY", "secret")
    cfg = _load()
    assert cfg.enabled and cfg.template_style == "external_api"
    assert cfg.max_tokens == 8192 and cfg.timeout_s == 120
    assert "secret" not in repr(cfg)  # api_key must not leak via repr


@pytest.mark.parametrize("style", ["external_api", "reasoner"])
@pytest.mark.parametrize(
    "image_conditioned,text_to_image", [(False, False), (True, False), (False, True)]
)
def test_every_style_and_mode_has_templates(style, image_conditioned, text_to_image):
    prompt, schema = upsampling._templates(style, image_conditioned, text_to_image)
    assert prompt and isinstance(json.loads(schema), dict)


def test_disabled_defaults_omit_sampling_params(monkeypatch):
    cfg = _load()
    assert cfg.temperature is None and cfg.top_p is None and cfg.top_k is None
    assert cfg.max_tokens is None
    assert cfg.extra_body == {}
    assert cfg.timeout_s is None


def test_sampling_env_overrides(monkeypatch):
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENABLED", "1")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__ENDPOINT_URL", "http://x/v1")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__MODEL", "m")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__API_KEY", "k")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__TEMPERATURE", "0.7")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__TOP_P", "0.8")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__TOP_K", "20")
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__MAX_TOKENS", "4096")
    monkeypatch.setenv(
        "COSMOS3_PROMPT_UPSAMPLING__EXTRA_BODY", '{"reasoning_effort": "low"}'
    )
    cfg = _load()
    assert cfg.temperature == 0.7 and cfg.top_p == 0.8 and cfg.top_k == 20
    assert cfg.max_tokens == 4096
    assert cfg.extra_body == {"reasoning_effort": "low"}


def test_sampling_env_rejects_garbage(monkeypatch):
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__TOP_K", "lots")
    with pytest.raises(ValueError, match="top_k"):
        _load()


def test_extra_body_rejects_non_object(monkeypatch):
    monkeypatch.setenv("COSMOS3_PROMPT_UPSAMPLING__EXTRA_BODY", '["reasoning_effort"]')
    with pytest.raises(ValueError, match="extra_body"):
        _load()


# --- upsample flow ----------------------------------------------------------


def test_t2v_sends_text_only(monkeypatch):
    sink = {}
    content = (
        '```json\n{"temporal_caption": "a cat", "resolution": {"H": 1, "W": 1}}\n```'
    )
    _patch_requests(monkeypatch, content, sink)

    result = json.loads(
        upsampling.upsample_prompt(
            _request("a cat"), image_path="", height=720, width=1280, cfg=_cfg()
        )
    )

    assert sink["json"]["messages"][0] == {
        "role": "system",
        "content": "You are a helpful assistant.",
    }
    user_content = sink["json"]["messages"][-1]["content"]
    assert [part["type"] for part in user_content] == ["text"]
    assert result["resolution"] == {"H": 720, "W": 1280}
    assert result["aspect_ratio"] == "16,9"
    assert result["duration"] == "5s" and result["fps"] == 24
    assert sink["headers"]["Authorization"] == "Bearer secret-key"


def test_i2v_sends_image_first(monkeypatch, tmp_path):
    sink = {}
    _patch_requests(monkeypatch, '{"temporal_caption": "x"}', sink)
    image = tmp_path / "frame.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")

    upsampling.upsample_prompt(
        _request("", resolution="480_16_9"),
        image_path=str(image),
        height=480,
        width=832,
        cfg=_cfg(),
    )

    user_content = sink["json"]["messages"][-1]["content"]
    assert [part["type"] for part in user_content] == ["image_url", "text"]
    assert user_content[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_i2v_image_mime_sniffed_from_bytes(monkeypatch, tmp_path):
    sink = {}
    _patch_requests(monkeypatch, '{"temporal_caption": "x"}', sink)
    image = tmp_path / "input_image.png"  # JPEG bytes behind a .png name
    image.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 8)

    upsampling.upsample_prompt(
        _request("", resolution="480_16_9"),
        image_path=str(image),
        height=480,
        width=832,
        cfg=_cfg(),
    )

    url = sink["json"]["messages"][-1]["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize("style", ["external_api", "reasoner"])
def test_t2i_uses_image_template_and_pins_only_visual_parameters(monkeypatch, style):
    sink = {}
    content = json.dumps(
        {
            "scene_imagination": "scratch",
            "comprehensive_t2i_caption": "a red robot",
            "resolution": {"H": 1, "W": 1},
            "aspect_ratio": "16,9",
            "duration": "5s",
            "fps": 24,
        }
    )
    _patch_requests(monkeypatch, content, sink)

    result = json.loads(
        upsampling.upsample_prompt(
            _request(
                "a red robot",
                resolution="720_1_1",
                num_frames=1,
                text_to_image=True,
            ),
            image_path="",
            height=960,
            width=960,
            cfg=_cfg(style),
        )
    )

    assert result["comprehensive_t2i_caption"] == "a red robot"
    assert result["resolution"] == {"H": 960, "W": 960}
    assert result["aspect_ratio"] == "1,1"
    assert "scene_imagination" not in result
    assert "duration" not in result
    assert "fps" not in result

    user_content = sink["json"]["messages"][-1]["content"]
    assert [part["type"] for part in user_content] == ["text"]
    text = user_content[0]["text"]
    assert "text-to-image" in text or "image to be produced" in text
    assert "960" in text and "1,1" in text
    for video_parameter in (
        "{duration}",
        "{fps}",
        '"duration":',
        '"fps":',
        "- duration:",
        "- fps:",
        "duration 0s",
        "fps 24",
    ):
        assert video_parameter not in text


def test_reasoner_strips_scene_imagination(monkeypatch):
    sink = {}
    content = json.dumps({"scene_imagination": "scratch", "temporal_caption": "a dog"})
    _patch_requests(monkeypatch, content, sink)

    result = json.loads(
        upsampling.upsample_prompt(
            _request("a dog"),
            image_path="",
            height=720,
            width=1280,
            cfg=_cfg("reasoner"),
        )
    )
    assert "scene_imagination" not in result
    assert result["temporal_caption"] == "a dog"


def test_reasoner_prompt_fills_brace_placeholders(monkeypatch):
    sink = {}
    _patch_requests(monkeypatch, '{"temporal_caption": "x"}', sink)

    upsampling.upsample_prompt(
        _request("a dog"), image_path="", height=720, width=1280, cfg=_cfg("reasoner")
    )

    text = sink["json"]["messages"][-1]["content"][0]["text"]
    for leftover in (
        "{duration}",
        "{fps}",
        "{aspect_ratio}",
        "{resolution_w}",
        "{resolution_h}",
    ):
        assert leftover not in text
    assert '- duration: "0:05"' in text
    assert "- fps: 24" in text
    assert '{"W": 1280, "H": 720}' in text
    # Reasoner mandates M:SS-only timing; the external_api prose line must be absent.
    assert "Output parameters:" not in text


def test_external_api_prompt_renders_fully(monkeypatch):
    sink = {}
    _patch_requests(monkeypatch, '{"temporal_caption": "x"}', sink)

    upsampling.upsample_prompt(
        _request("a dog"), image_path="", height=720, width=1280, cfg=_cfg()
    )

    text = sink["json"]["messages"][-1]["content"][0]["text"]
    assert "$" not in text and "{duration}" not in text
    assert (
        "Output parameters: resolution 720, aspect_ratio 16,9, duration 5s, fps 24."
        in text
    )


def test_schemeless_endpoint_gets_https(monkeypatch):
    sink = {}
    _patch_requests(monkeypatch, '{"temporal_caption": "x"}', sink)
    cfg = _cfg(endpoint_url="internal-upsampler:8000")

    upsampling.upsample_prompt(
        _request("a dog"), image_path="", height=720, width=1280, cfg=cfg
    )
    assert sink["url"] == "https://internal-upsampler:8000/v1/chat/completions"


def test_invalid_json_raises(monkeypatch):
    _patch_requests(monkeypatch, "not json at all", {})
    with pytest.raises(ValueError):
        upsampling.upsample_prompt(
            _request("a cat"), image_path="", height=720, width=1280, cfg=_cfg()
        )


def test_payload_omits_unset_sampling_params(monkeypatch):
    sink = {}
    _patch_requests(monkeypatch, '{"temporal_caption": "x"}', sink)
    cfg = _cfg(temperature=None, top_p=None, top_k=None)

    upsampling.upsample_prompt(
        _request("a cat"), image_path="", height=720, width=1280, cfg=cfg
    )

    assert set(sink["json"]) == {"model", "messages", "max_tokens"}


def test_payload_includes_set_sampling_params_and_extra_body(monkeypatch):
    sink = {}
    _patch_requests(monkeypatch, '{"temporal_caption": "x"}', sink)
    cfg = _cfg(extra_body={"reasoning_effort": "low"})

    upsampling.upsample_prompt(
        _request("a cat"), image_path="", height=720, width=1280, cfg=cfg
    )

    payload = sink["json"]
    assert (
        payload["temperature"] == 0.7
        and payload["top_p"] == 0.8
        and payload["top_k"] == 20
    )
    assert payload["reasoning_effort"] == "low"


def test_http_error_reports_only_status(monkeypatch):
    body = '{"error": {"message": "Rejected customer prompt"}}'
    _patch_requests(
        monkeypatch,
        "",
        {},
        response=_FakeResponse("", ok=False, status_code=400, text=body),
    )

    with pytest.raises(upsampling.UpsamplerRequestError, match=r"^HTTP 400$"):
        upsampling.upsample_prompt(
            _request("a cat"), image_path="", height=720, width=1280, cfg=_cfg()
        )


def test_transport_error_reports_only_category(monkeypatch):
    import requests

    def timeout(*args, **kwargs):
        raise requests.Timeout("private endpoint and request details")

    monkeypatch.setattr(upsampling.requests, "post", timeout)
    with pytest.raises(upsampling.UpsamplerRequestError, match=r"^Timeout$"):
        upsampling._chat_completion(_cfg(), [])
