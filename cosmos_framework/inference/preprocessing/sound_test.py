# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The route's per-sample sound inputs (``sound_sample_inputs``), the executor option and the ``sample_data`` dump fields.

Legacy oracle: the sound block of ``get_sample_data`` (``packages/cosmos3/cosmos3/inference.py:2320-2381``) and
``inject_sound_into_batch`` (``sound.py:243-309``); the two relocated ``inject_sound_*`` original nodes live on as the
``sound_sample_data`` nodes here. Everything runs on the CPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.preprocessing import sound
from cosmos_framework.inference.preprocessing.images import ConditioningMedia
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SR, HOP, TCF = 8, 2, 4  # sound_latent_fps 4, video stride 4


def _info(has_sound: bool = True) -> sound.AudioTokenizerInfo:
    tokenizer = SimpleNamespace(sample_rate=SR, audio_channels=2, temporal_compression_factor=HOP)
    return sound.AudioTokenizerInfo(
        tokenizer=tokenizer if has_sound else None, sample_rate=SR, max_audio_latent_t=None, audio_latent_fps=4.0
    )


def _sample(
    mode: ModelMode, *, num_frames: int = 9, fps: float = 4.0, indexes: list[int] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        model_mode=mode, num_frames=num_frames, fps=fps, condition_frame_indexes_vision=indexes or []
    )


def test_get_audio_tokenizer_info_reads_the_pipeline() -> None:
    tokenizer = SimpleNamespace(sample_rate=SR)
    pipeline = SimpleNamespace(tokenizer_sound_gen=tokenizer, config=SimpleNamespace(sound_latent_fps=4))
    info = sound.get_audio_tokenizer_info(pipeline)
    assert info.has_sound and info.tokenizer is tokenizer and info.sample_rate == SR and info.audio_latent_fps == 4.0
    none = sound.get_audio_tokenizer_info(SimpleNamespace(tokenizer_sound_gen=None, config=SimpleNamespace()))
    assert not none.has_sound and none.sample_rate == 48000


def test_t2vs_and_i2vs_inputs_are_the_zero_placeholder_of_the_clip_duration() -> None:
    for mode in (ModelMode.TEXT2VIDEO, ModelMode.IMAGE2VIDEO):
        inputs = sound.sound_sample_inputs(
            _sample(mode), _info(), None, None, temporal_compression_factor=TCF, device="cpu"
        )
        assert tuple(inputs.audio.shape) == (2, int(9 / 4.0 * SR)) and not inputs.audio.any()
        assert inputs.condition_frame_indexes_sound == [] and inputs.audio.dtype is torch.float32
        assert inputs.as_request() == {"audio": inputs.audio, "condition_frame_indexes_sound": []}


def test_v2vs_input_is_the_synchronized_prefix_with_a_zero_tail() -> None:
    frames = torch.zeros(3, 5, 1, 1)  # get_pixel_num_frames(2) = (2 - 1) * 4 + 1 = 5
    audio = torch.arange(10, dtype=torch.float32).unsqueeze(0)  # 5 frames @ 4 fps = 1.25 s = 10 samples @ 8 Hz
    media = ConditioningMedia(frames=frames, audio=audio, info={"video_fps": 4.0, "audio_fps": SR})
    inputs = sound.sound_sample_inputs(
        _sample(ModelMode.VIDEO2VIDEO, indexes=[0, 1]),
        _info(),
        media,
        frames,
        temporal_compression_factor=TCF,
        device="cpu",
    )
    # 5 pixel frames @ 4 fps -> floor(5 * 4 / 4) = 5 sound latents of prefix (10 samples), 9 frames -> 18 samples total.
    assert inputs.condition_frame_indexes_sound == [0, 1, 2, 3, 4]
    assert tuple(inputs.audio.shape) == (2, 18)
    assert torch.equal(inputs.audio[0, :10], audio[0]) and torch.equal(inputs.audio[1, :10], audio[0])
    assert not inputs.audio[:, 10:].any()


def test_v2vs_without_a_soundtrack_falls_back_to_the_placeholder() -> None:
    frames = torch.zeros(3, 5, 1, 1)
    media = ConditioningMedia(frames=frames, audio=torch.empty(0), info={"video_fps": 4.0, "audio_fps": None})
    inputs = sound.sound_sample_inputs(
        _sample(ModelMode.VIDEO2VIDEO, indexes=[0, 1]),
        _info(),
        media,
        frames,
        temporal_compression_factor=TCF,
        device="cpu",
    )
    assert (
        inputs.condition_frame_indexes_sound == [] and tuple(inputs.audio.shape) == (2, 18) and not inputs.audio.any()
    )


def test_v2vs_contract_errors_follow_the_original() -> None:
    frames = torch.zeros(3, 5, 1, 1)
    media = ConditioningMedia(frames=frames, audio=torch.ones(2, 10), info={"video_fps": 4.0, "audio_fps": SR})
    with pytest.raises(ValueError, match="at least two contiguous conditioned"):
        sound.sound_sample_inputs(
            _sample(ModelMode.VIDEO2VIDEO, indexes=[0]),
            _info(),
            media,
            frames,
            temporal_compression_factor=TCF,
            device="cpu",
        )
    with pytest.raises(ValueError, match="complete conditioning context: need 5 frames, got 4"):
        sound.sound_sample_inputs(
            _sample(ModelMode.VIDEO2VIDEO, indexes=[0, 1]),
            _info(),
            media,
            frames[:, :4],
            temporal_compression_factor=TCF,
            device="cpu",
        )
    with pytest.raises(ValueError, match="native FPS to match"):
        sound.sound_sample_inputs(
            _sample(ModelMode.VIDEO2VIDEO, indexes=[0, 1], fps=5.0),
            _info(),
            media,
            frames,
            temporal_compression_factor=TCF,
            device="cpu",
        )
    with pytest.raises(ValueError, match="model has no sound tokenizer"):
        sound.sound_sample_inputs(
            _sample(ModelMode.TEXT2VIDEO), _info(False), None, None, temporal_compression_factor=TCF, device="cpu"
        )


def test_with_sound_extra_adds_the_executor_option_only_for_sound_batches() -> None:
    inputs = sound.SoundSampleInputs(audio=torch.zeros(2, 4), condition_frame_indexes_sound=[0])
    extra = {"condition_frame_indexes_vision": [[0, 1]]}
    assert sound.with_sound_extra(extra, [None]) is extra
    with_sound = sound.with_sound_extra(extra, [inputs])
    assert with_sound["condition_frame_indexes_vision"] == [[0, 1]]
    assert with_sound["sound"] == [{"audio": inputs.audio, "condition_frame_indexes_sound": [0]}]
    assert "sound" not in extra


def test_sound_sample_data_adds_the_inject_sound_into_batch_fields() -> None:
    # The relocated ``test_inject_sound_preserves_vision_and_sets_sound_conditioning`` and
    # ``test_inject_sound_default_keeps_t2vs_sound_unconditioned`` as the dump's dict effect.
    audio = torch.zeros(2, 16)
    vision_plan = SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0, 1])
    payload = {"video": [torch.zeros(1, 3, 8, 2, 2)], "sequence_plan": [vision_plan]}
    out = sound.sound_sample_data(
        payload, sound.SoundSampleInputs(audio=audio, condition_frame_indexes_sound=[0, 1, 2])
    )
    (plan,) = out["sequence_plan"]
    assert (
        plan.condition_frame_indexes_vision == [0, 1]
        and plan.has_sound
        and plan.condition_frame_indexes_sound == [0, 1, 2]
    )
    assert out["sound"] == [audio] and list(out) == [
        "video",
        "sequence_plan",
        "sound",
    ]  # sound is the last key, as the original
    unconditioned = sound.sound_sample_data(
        {"video": [torch.zeros(1, 3, 8, 2, 2)]}, sound.SoundSampleInputs(audio=audio, condition_frame_indexes_sound=[])
    )
    (plan,) = unconditioned["sequence_plan"]
    assert plan.condition_frame_indexes_sound == [] and plan.condition_frame_indexes_vision == [] and plan.has_sound
    assert sound.sound_sample_data(payload, None) is payload
