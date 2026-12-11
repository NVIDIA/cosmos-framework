# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise the manifest-to-caption path with an in-process OpenAI transport."""

import asyncio
import json
from pathlib import Path

import httpx
import openai
import pytest

from cosmos_framework.tools.data.sft import caption_from_video as caption

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("https://example.test/scene.MP4?signature=abc#clip", "scene"),
        ("data:video/mp4;base64,AAAA", "samples_0"),
    ],
)
def test_manifest_remote_video_reaches_client_and_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, name: str
) -> None:
    manifest = tmp_path / "samples.jsonl"
    manifest.write_text(json.dumps({"vision_path": source, "media": {"fps": 24}}))
    args = caption.Args(input_files=[manifest], output_dir=tmp_path / "out", model="test-vlm", max_retries=1)
    received = []

    def respond(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content)["messages"][0]["content"][0]["video_url"]["url"])
        content = '<scene_draft>{"background_setting":"sky"}</scene_draft><final_prompt>A bird flies.</final_prompt>'
        return httpx.Response(
            200,
            json={
                "id": "test",
                "created": 0,
                "model": "test-vlm",
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
            },
        )

    async def run() -> None:
        async with openai.AsyncOpenAI(
            api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
        ) as client:
            monkeypatch.setattr(caption.openai, "AsyncOpenAI", lambda **kw: client)
            await caption.caption_from_video(args)

    asyncio.run(run())
    out = args.output_dir / name
    assert received == [source]
    assert json.loads((out / "sample_args.json").read_text())["vision_path"] == source
    assert json.loads((out / "caption.json").read_text())["fps"] == 24
    assert (out / "caption.txt").read_text() == "A bird flies."


@pytest.mark.parametrize("explicit", [False, True])
def test_duplicate_sample_outputs_fail_before_client_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    manifests = []
    for i in range(2):
        path = tmp_path / f"samples_{i}.json"
        entry = {"vision_path": f"dir{i}/clip.mp4"}
        if explicit:
            entry.update(name="same", vision_path=f"video{i}.mp4")
        path.write_text(json.dumps([entry]))
        manifests.append(path)
    args = caption.Args(input_files=manifests, output_dir=tmp_path / "out")
    monkeypatch.setattr(caption.openai, "AsyncOpenAI", lambda **kw: pytest.fail("client created before validation"))
    with pytest.raises(ValueError, match="Duplicate"):
        asyncio.run(caption.caption_from_video(args))
    assert not args.output_dir.exists()


def test_non_video_manifest_rows_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "mixed.json"
    path.write_text(
        json.dumps(
            [
                {"vision_path": "data:image/jpeg;base64,AAAA"},
                {"vision_path": "https://example.test/readme.txt?name=clip.mp4"},
                {"vision_path": "local/valid.mp4"},
            ]
        )
    )
    assert caption._read_manifest_entries([path]) == [("valid", "local/valid.mp4", None)]
