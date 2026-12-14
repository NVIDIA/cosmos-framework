# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Frame text belongs to the same incremental prompt as its image."""

import asyncio
from types import SimpleNamespace

import pytest
from PIL import Image



@pytest.mark.parametrize("question,text,combined", [
    ("Question", "歩行者は？", "Question\n\n歩行者は？"),
    ("", "Text", "Text"), ("Question", "", "Question"), ("", "", ""),
])
def test_image_precedes_question_and_frame_text(vllm_streaming, question, text, combined):
    build_messages = vllm_streaming.chunking.build_messages
    image = Image.new("RGB", (2, 2))
    for first in [True, False]:
        messages = build_messages(image, "System", question, first, text)
        content = messages[-1]["content"]
        assert content[0] == {"type": "image_pil", "image_pil": image}
        expected = combined if first else text
        assert content[1:] == ([{"type": "text", "text": expected}] if expected else [])
        assert len(messages) == (2 if first else 1)


def test_session_queue_preserves_image_text_pairs(vllm_streaming):
    StreamingSession = vllm_streaming.session.StreamingSession

    async def run():
        class Renderer:
            async def render_chat_async(self, messages, params):
                return None, [{"prompt_token_ids": [1], "messages": messages[0]}]

        class Engine:
            async def generate(self, prompt, sampling_params, request_id):
                async for chunk in prompt:
                    content = chunk.prompt["messages"][-1]["content"]
                    image = content[0]["image_pil"]
                    text = content[1]["text"]
                    yield SimpleNamespace(outputs=[SimpleNamespace(
                        text=f"{image.getpixel((0, 0))}: {text}", token_ids=[1],
                        finish_reason="stop")], finished=False)

            async def abort(self, request_id):
                pass

        sessions = [StreamingSession(str(i), Engine(), None, Renderer(),
                    system_prompt="System", question="Question", fps=1) for i in range(2)]
        for session in sessions:
            session.start()
        try:
            for index, text in enumerate(["First", "次のフレーム"]):
                replies = await asyncio.gather(*[
                    session.push_frame(Image.new("RGB", (2, 2), (i, index, 0)), text=text)
                    for i, session in enumerate(sessions)])
                for i, reply in enumerate(replies):
                    expected = f"Question\n\n{text}" if index == 0 else text
                    assert reply.text == f"{(i, index, 0)}: {expected}"
        finally:
            await asyncio.gather(*(session.close() for session in sessions))
    asyncio.run(run())
