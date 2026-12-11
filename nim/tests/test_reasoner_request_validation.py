# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest


@pytest.mark.parametrize("stream", [False, True])
def test_chat_top_k(stream):
    from pydantic import ValidationError

    protocol = pytest.importorskip("vllm.entrypoints.openai.chat_completion.protocol")
    payload = {"model": "cosmos", "messages": [{"role": "user", "content": "Describe the image."}], "stream": stream}
    assert protocol.ChatCompletionRequest(**payload).top_k is None
    for value in (None, -1, 1, 20):
        assert protocol.ChatCompletionRequest(**payload, top_k=value).top_k == value
    for value in (0, -2):
        with pytest.raises(ValidationError):
            protocol.ChatCompletionRequest(**payload, top_k=value)


def test_one_sample_preserves_pixels_and_temporal_patch():
    torch = pytest.importorskip("torch")
    module = pytest.importorskip("transformers.models.qwen3_vl.video_processing_qwen3_vl")
    processor = module.Qwen3VLVideoProcessor()
    frame = torch.arange(3 * 64 * 64, dtype=torch.int32).reshape(1, 3, 64, 64).remainder(256).to(torch.uint8)
    options = dict(do_sample_frames=False, size={"shortest_edge": 4096, "longest_edge": 32768}, return_tensors="pt")
    single = processor(videos=[frame], **options)
    pair = processor(videos=[frame.repeat(2, 1, 1, 1)], **options)
    assert single.video_grid_thw[0, 0].item() == 1
    torch.testing.assert_close(single.video_grid_thw, pair.video_grid_thw)
    torch.testing.assert_close(single.pixel_values_videos, pair.pixel_values_videos, rtol=0, atol=0)
    with pytest.raises(ValueError):
        module.smart_resize(0, 64, 64)
