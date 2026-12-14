# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Executable contracts for the minimal Dynamo video-forwarding patch."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from uuid import uuid4

import pytest


SERVING_ROOT = Path(__file__).resolve().parent.parent
DYNAMO_PATCH_ROOT = SERVING_ROOT / "patches" / "dynamo"


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(
        f"cosmos3_patch_{path.stem}_{uuid4().hex}",
        path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


UPSTREAM_DYNAMO_REQUEST_PROCESSOR = '''from __future__ import annotations

from collections.abc import Sequence
from typing import Any

logger = None
VIDEO_URL_KEY = "video_url"
URL_VARIANT_KEY = "Url"


def mark_forwarded_mm_hashes_for_routing(
    mm_hashes: Sequence[str | None],
) -> list[str | None]:
    return [
        value.ljust(64, "0") if isinstance(value, str) and len(value) < 64 else value
        for value in mm_hashes
    ]


def get_mm_processor_kwargs(request):
    return request.get("mm_processor_kwargs")


def _video_media_io_kwargs(request):
    return request.get("media_io_kwargs", {}).get("video", {})


class VllmMultimodalRequestProcessor:
    def __init__(self):
        self.embedding_loader = None

    def _expand_kimi_k3_pads(self, token_ids, multi_modal_data):
        return token_ids

    async def extract_multimodal_data(
        self,
        request,
        request_id,
        context,
        mm_processor_kwargs=None,
    ):
        try:
            vllm_mm_data = {}
            mm_map = request["multi_modal_data"]
            video_items = mm_map.get(VIDEO_URL_KEY, [])
            if video_items:
                video_io_kwargs = _video_media_io_kwargs(request)
                videos = await self.video_loader.load_video_batch(
                    video_items, video_io_kwargs
                )
                if videos:
                    vllm_mm_data["video"] = videos[0] if len(videos) == 1 else videos
            return vllm_mm_data
        finally:
            pass

    def build_tokens_prompt(self, request, multi_modal_data,
                            mm_processor_kwargs=None):
        extra_args = request.get("extra_args") or {}
        mm_uuids = None
        if mm_uuids is None and self.embedding_loader is None:
            mm_uuids = None

        prompt_kwargs: dict[str, Any] = {
            "prompt_token_ids": self._expand_kimi_k3_pads(
                request["token_ids"],
                multi_modal_data,
            ),
            "multi_modal_data": multi_modal_data,
        }
        if mm_uuids is not None:
            prompt_kwargs["multi_modal_uuids"] = mm_uuids
        if mm_processor_kwargs is not None:
            prompt_kwargs["mm_processor_kwargs"] = mm_processor_kwargs
        return prompt_kwargs

    async def prepare_input(self, request):
        mm_processor_kwargs = get_mm_processor_kwargs(request)
        request_for_prompt = dict(request)
        return request_for_prompt, mm_processor_kwargs
'''


UPSTREAM_VLLM_RENDERER = '''from __future__ import annotations

from typing import Any

from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY as mm_registry
from vllm.multimodal.gpu_ipc_memory import maybe_init_mm_gpu_ipc_pool
from vllm.multimodal.parse import (
    MultiModalDataItems,
    parse_mm_uuids,
)
from vllm.tokenizers import TokenizerLike
from vllm.utils.async_utils import make_async


class BaseRenderer:
    def _process_multimodal(
        self,
        prompt: list[int],
        mm_data,
        mm_uuids,
        mm_processor_kwargs,
        media_io_kwargs=None,
        *,
        skip_mm_cache=False,
    ):
        mm_processor = self.get_mm_processor()

        mm_req_id = f"renderer{self.api_process_rank}-mm-{self._mm_req_counter.inc(1)}"

        mm_data_items = mm_processor.info.parse_mm_data(mm_data)
        return mm_data_items
'''


def _install_dynamo_patch(tmp_path):
    patch_module = _load_module(DYNAMO_PATCH_ROOT / "patch_decode_to_vllm.py")
    request_processor = tmp_path / "request_processor.py"
    renderer_base = tmp_path / "base.py"
    request_processor.write_text(
        UPSTREAM_DYNAMO_REQUEST_PROCESSOR,
        encoding="utf-8",
    )
    renderer_base.write_text(UPSTREAM_VLLM_RENDERER, encoding="utf-8")
    patch_module.install_decode_to_vllm(request_processor, renderer_base)
    return patch_module, request_processor, renderer_base


def _patched_namespace(tmp_path):
    patch_module, request_processor, renderer_base = _install_dynamo_patch(tmp_path)
    namespace: dict = {}
    exec(  # noqa: S102 - executing the generated patch fixture is the test
        compile(
            request_processor.read_text(encoding="utf-8"),
            str(request_processor),
            "exec",
        ),
        namespace,
    )
    return patch_module, request_processor, renderer_base, namespace


def test_patch_routes_video_decode_to_vllm_and_is_idempotent(tmp_path):
    patch_module, request_processor, renderer_base = _install_dynamo_patch(tmp_path)
    dynamo_patched = request_processor.read_text(encoding="utf-8")
    vllm_patched = renderer_base.read_text(encoding="utf-8")

    assert dynamo_patched.count(patch_module.DYNAMO_MARKER) == 1
    assert vllm_patched.count(patch_module.VLLM_MARKER) == 1

    patch_module.install_decode_to_vllm(request_processor, renderer_base)
    assert request_processor.read_text(encoding="utf-8") == dynamo_patched
    assert renderer_base.read_text(encoding="utf-8") == vllm_patched


def test_helpers_preserve_temporary_protocol_contract(tmp_path):
    _patch, _request_path, _renderer_path, namespace = _patched_namespace(tmp_path)
    strip = namespace["_cosmos3_strip_private"]
    uuid_of = namespace["_cosmos3_mm_uuid"]
    normalize_uuid = namespace["_cosmos3_normalize_mm_uuid"]
    media_io_kwargs = namespace["_cosmos3_media_io_kwargs"]
    video_sources = namespace["_cosmos3_unresolved_video_sources"]

    request = {
        "mm_processor_kwargs": {
            "do_sample_frames": False,
            "cosmos3_mm_uuid": "video-a",
        }
    }
    assert strip(request["mm_processor_kwargs"]) == {"do_sample_frames": False}
    assert uuid_of(request) == "video-a"
    assert uuid_of(
        {"extra_args": {"mm_processor_kwargs": {"cosmos3_mm_uuid": "video-b"}}}
    ) == "video-b"
    with pytest.raises(ValueError, match="non-empty string"):
        uuid_of({"mm_processor_kwargs": {"cosmos3_mm_uuid": 123}})
    digest = "a" * 64
    assert normalize_uuid(digest) != digest
    assert normalize_uuid("video-a") != normalize_uuid("video-a0")
    assert video_sources([{"Url": "data:video/mp4;base64,AAAA"}]) == [
        "data:video/mp4;base64,AAAA"
    ]
    assert video_sources([{"Decoded": {}}]) is None
    options = {"video": {"num_frames": 2, "frame_selection": "first"}}
    assert media_io_kwargs({"media_io_kwargs": options}) == options
    assert media_io_kwargs({"extra_args": {"media_io_kwargs": options}}) == options
    with pytest.raises(ValueError, match="must be an object"):
        media_io_kwargs({"media_io_kwargs": "invalid"})


def _processor(namespace):
    class Loader:
        def __init__(self):
            self.calls = 0

        async def load_video_batch(self, _items, _media_io_kwargs=None):
            self.calls += 1
            return ["decoded-video"]

    processor = namespace["VllmMultimodalRequestProcessor"]()
    processor.video_loader = Loader()
    return processor


def test_url_video_bypasses_dynamo_loader(tmp_path):
    _patch, _request_path, _renderer_path, namespace = _patched_namespace(tmp_path)
    processor = _processor(namespace)
    source = "data:video/mp4;base64,AAAA"
    request = {"multi_modal_data": {"video_url": [{"Url": source}]}}

    result = asyncio.run(
        processor.extract_multimodal_data(request, "request-id", None)
    )

    assert result == {"video": [source]}
    assert processor.video_loader.calls == 0


def test_non_url_video_keeps_dynamo_loader(tmp_path):
    _patch, _request_path, _renderer_path, namespace = _patched_namespace(tmp_path)
    processor = _processor(namespace)
    request = {"multi_modal_data": {"video_url": [{"Decoded": {}}]}}

    result = asyncio.run(
        processor.extract_multimodal_data(
            request,
            "request-id",
            None,
        )
    )

    assert result == {"video": "decoded-video"}
    assert processor.video_loader.calls == 1


def test_url_video_with_audio_still_routes_video_through_vllm(tmp_path):
    _patch, _request_path, _renderer_path, namespace = _patched_namespace(tmp_path)
    processor = _processor(namespace)
    source = "https://example.test/video.mp4"
    request = {"multi_modal_data": {"video_url": [{"Url": source}]}}

    result = asyncio.run(
        processor.extract_multimodal_data(
            request,
            "request-id",
            None,
            {"use_audio_in_video": True},
        )
    )

    assert result == {"video": [source]}
    assert processor.video_loader.calls == 0


def test_prompt_maps_uuid_strips_private_key_and_forwards_media_options(tmp_path):
    _patch, _request_path, _renderer_path, namespace = _patched_namespace(tmp_path)
    processor = _processor(namespace)
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {"video_url": [{"Url": "data:video/mp4;base64,AAAA"}]},
        "mm_processor_kwargs": {
            "cosmos3_mm_uuid": "video-a",
            "do_sample_frames": False,
        },
        "media_io_kwargs": {
            "video": {"num_frames": 8, "frame_selection": "first"}
        },
    }

    prompt = processor.build_tokens_prompt(
        request,
        {"video": ["data:video/mp4;base64,AAAA"]},
        request["mm_processor_kwargs"],
    )

    assert prompt["multi_modal_uuids"] == {
        "video": [
            "c89454ece24666ec30c647bb1dc9c6fa1d5cc9afa64f9a8a70e5bef0b519654d"
        ]
    }
    assert prompt["mm_processor_kwargs"] == {"do_sample_frames": False}
    assert prompt["media_io_kwargs"] == request["media_io_kwargs"]


def test_prompt_leaves_url_uuid_derivation_to_vllm(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_UUID_AUTO_DERIVE", "1")
    _patch, _request_path, _renderer_path, namespace = _patched_namespace(tmp_path)
    processor = _processor(namespace)
    source = "https://example.test/video.mp4?revision=2"
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {"video_url": [{"Url": source}]},
    }

    prompt = processor.build_tokens_prompt(
        request,
        {"video": ["decoded-video"]},
    )

    assert "multi_modal_uuids" not in prompt


def test_scalar_cosmos3_uuid_rejects_multiple_videos(tmp_path):
    _patch, _request_path, _renderer_path, namespace = _patched_namespace(tmp_path)
    processor = _processor(namespace)
    request = {
        "token_ids": [1],
        "multi_modal_data": {
            "video_url": [{"Url": "video-a"}, {"Url": "video-b"}]
        },
        "mm_processor_kwargs": {"cosmos3_mm_uuid": "ambiguous"},
    }

    with pytest.raises(ValueError, match="exactly one video"):
        processor.build_tokens_prompt(
            request,
            {"video": ["video-a", "video-b"]},
            request["mm_processor_kwargs"],
        )


def test_prepare_input_strips_private_metadata(tmp_path):
    _patch, _request_path, _renderer_path, namespace = _patched_namespace(tmp_path)
    processor = _processor(namespace)

    _request, kwargs = asyncio.run(
        processor.prepare_input(
            {
                "mm_processor_kwargs": {
                    "cosmos3_mm_uuid": "video-a",
                    "do_sample_frames": False,
                }
            }
        )
    )

    assert kwargs == {"do_sample_frames": False}


def test_patch_fails_closed_on_incompatible_upstream(tmp_path):
    patch_module = _load_module(DYNAMO_PATCH_ROOT / "patch_decode_to_vllm.py")
    request_processor = tmp_path / "request_processor.py"
    renderer_base = tmp_path / "base.py"
    request_processor.write_text("class UnknownProcessor: pass\n", encoding="utf-8")
    renderer_base.write_text(UPSTREAM_VLLM_RENDERER, encoding="utf-8")

    with pytest.raises(RuntimeError, match="anchor"):
        patch_module.install_decode_to_vllm(request_processor, renderer_base)
