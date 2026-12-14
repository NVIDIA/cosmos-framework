# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The inference construction binds a loaded sound tokenizer with the original ``set_up_tokenizers`` checks (RF-032-7 S1).

Uses the real ``MoTPipeline`` through ``InferencePipelineConstruction`` with the tiny fakes of ``pipeline_scope_test``:
the sound tokenizer is a port-shaped stand-in (``latent_ch``, ``temporal_compression_factor``, ``sample_rate``,
``reset_dtype``). Everything runs on the CPU.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from cosmos_framework.contracts.inference import (
    InferencePipelineConstruction,
    LoadedPipelineComponents,
)
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _config(**sound: Any) -> Any:
    return OmegaConf.create(
        {
            "parallelism": {"enable_inference_mode": True},
            "ema": {"enabled": False},
            "state_ch": 2,
            "precision": "float32",
            "latent_downsample_factor": 8,
            "temporal_compression_factor_vision": 4,
            "video_temporal_causal": False,
            "vlm_config": {"use_system_prompt": False},
            "input_video_key": "video",
            "input_image_key": "images",
            "input_caption_key": "ai_caption",
            "sound_gen": False,
            "sound_dim": None,
            "sound_latent_fps": 25,
            **sound,
        }
    )


def _fakes() -> tuple[torch.nn.Module, Any, Any]:
    codec = torch.nn.Identity()
    codec.latent_ch = 2
    tokenizer = SimpleNamespace(
        special_tokens_map={"additional_special_tokens": ["<|vision_start|>", "<|vision_end|>"]},
        convert_tokens_to_ids=lambda token: {"<|vision_start|>": 1, "<|vision_end|>": 2}[token],
        eos_token_id=3,
    )
    return torch.nn.Linear(2, 2), codec, tokenizer


class _SoundTokenizer:
    def __init__(self, latent_ch: int = 64, hop: int = 1920, sample_rate: int = 48000) -> None:
        self.latent_ch = latent_ch
        self.temporal_compression_factor = hop
        self.sample_rate = sample_rate
        self.resets = 0

    def reset_dtype(self) -> None:
        self.resets += 1


def _construct(config: Any, sound_tokenizer: Any) -> MoTPipeline:
    network, codec, tokenizer = _fakes()

    def load(resolved_config: Any) -> LoadedPipelineComponents:
        return LoadedPipelineComponents(network, codec, tokenizer, object(), sound_tokenizer=sound_tokenizer)

    return MoTPipeline(InferencePipelineConstruction(config, load))


def test_a_loaded_sound_tokenizer_is_bound_after_the_original_checks_and_its_dtype_reset() -> None:
    sound = _SoundTokenizer()
    pipeline = _construct(_config(sound_gen=True, sound_dim=64), sound)
    assert pipeline.tokenizer_sound_gen is sound
    assert sound.resets == 1  # set_up_tokenizers reset the dtype right after the checks


def test_without_a_sound_tokenizer_the_slot_stays_empty() -> None:
    # Other component suppliers may leave the tokenizer out; the published loader always supplies one for sound families.
    assert _construct(_config(sound_gen=True, sound_dim=64), None).tokenizer_sound_gen is None
    assert _construct(_config(), None).tokenizer_sound_gen is None


def test_the_original_set_up_tokenizers_checks_apply() -> None:
    with pytest.raises(ValueError, match="latent channels do not match sound_dim"):
        _construct(_config(sound_gen=True, sound_dim=64), _SoundTokenizer(latent_ch=32))
    with pytest.raises(ValueError, match="sound_latent_fps does not equal"):
        _construct(_config(sound_gen=True, sound_dim=64), _SoundTokenizer(hop=1024))
    with pytest.raises(ValueError, match="configuration without sound"):
        _construct(_config(sound_gen=False), _SoundTokenizer())
