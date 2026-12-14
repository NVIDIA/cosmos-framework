# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU regression of sound (T2VS / V2VS) through ``MoTPipelineExecutor.generate_latents`` (RF-032-7 S3).

Reuses the tiny deterministic composition of ``generate_latents_regression_test.py`` (fake chat tokenizer, fake causal VAE,
recording denoiser) with ``sound_gen`` enabled in the published metadata, a hop-local fake sound tokenizer bound to the
pipeline and a denoiser that also returns ``preds_sound``. One sound sample per request runs a few solver steps with the
executor's ``sound=`` inputs and returns the anchored dict shape with a ``[C_sound, T_sound]`` sound latent.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    _Denoiser,
    _TextTokenizer,
    _VideoTokenizer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SOUND_DIM, HOP, SAMPLE_RATE, CHANNELS = 4, 8, 32, 2  # sound_latent_fps = SAMPLE_RATE / HOP = 4
NUM_FRAMES, FPS = 5, 4.0  # 1.25 s -> 40 samples -> 5 sound latents
NUM_SAMPLES = int(NUM_FRAMES / FPS * SAMPLE_RATE)


class _SoundTokenizer:
    """Hop-local fake AVAE: each latent frame is a deterministic function of its own hop of samples."""

    latent_ch: int = SOUND_DIM
    temporal_compression_factor: int = HOP
    sample_rate: int = SAMPLE_RATE
    audio_channels: int = CHANNELS
    is_causal: bool = False

    def __init__(self) -> None:
        self.encode_calls: list[int] = []

    def reset_dtype(self) -> None:
        return None

    def get_latent_num_samples(self, num_audio_samples: int) -> int:
        return num_audio_samples // HOP

    def encode(self, audio: torch.Tensor) -> torch.Tensor:  # [1,C,N] -> [1,SOUND_DIM,ceil(N/HOP)]
        self.encode_calls.append(int(audio.shape[-1]))
        padded = torch.nn.functional.pad(audio, (0, (-audio.shape[-1]) % HOP))  # [1,C,N_pad]
        frames = padded.reshape(1, CHANNELS, -1, HOP)  # [1,C,T,HOP]
        channel_mean = frames.mean(dim=-1)  # [1,C,T]
        channel_peak = frames.abs().amax(dim=-1)  # [1,C,T]
        return torch.cat([channel_mean, channel_peak], dim=1)  # [1,2C=SOUND_DIM,T]

    def decode(self, latent: torch.Tensor) -> torch.Tensor:  # [1,SOUND_DIM,T] -> [1,C,T*HOP]
        return latent[:, :CHANNELS].repeat_interleave(HOP, dim=-1)


class _SoundDenoiser(_Denoiser):
    """The recording denoiser with a sound head: a deterministic function of the packed sound tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.sound_calls: list[list[tuple[int, ...]]] = []

    def forward(
        self,
        packed_seq: PackedSequence,
        *,
        memory: Any = None,
        video_temporal_causal: bool | None = None,
        correct_cp_gradients: bool = False,
        bounded_cp_output_gather: bool = False,
    ) -> dict[str, Any]:
        out = super().forward(packed_seq, memory=memory, video_temporal_causal=video_temporal_causal)
        if packed_seq.sound is not None:
            self.sound_calls.append([tuple(tokens.shape) for tokens in packed_seq.sound.tokens])
            offset = packed_seq.text_ids.sum().float() * 0.001
            out["preds_sound"] = [tokens.float() * self.scale + offset for tokens in packed_seq.sound.tokens]  # [C,T]
        return out


def _snapshot(path: Path) -> DiffusersSnapshot:
    return DiffusersSnapshot(
        path,
        {},
        {
            "latent_channel": 2,
            "latent_patch_size": 2,
            "video_temporal_causal": False,
            "unified_3d_mrope_reset_spatial_ids": True,
            "unified_3d_mrope_temporal_modality_margin": 15000,
            "enable_fps_modulation": True,
            "base_fps": 24,
            "max_action_dim": 64,
            "sound_gen": True,
            "sound_dim": SOUND_DIM,
            "sound_latent_fps": SAMPLE_RATE // HOP,
        },
        {"z_dim": 2, "scale_factor_spatial": 16, "scale_factor_temporal": 4},
        {},
    )


def _executor(path: Path):
    executor = build_mot_inference_executor(_SoundDenoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(path))
    assert executor.pipeline.config.sound_gen and executor.pipeline.tokenizer_sound_gen is None
    executor.pipeline.tokenizer_sound_gen = _SoundTokenizer()  # the published loader binds this through the components
    return executor


def _placeholder() -> dict[str, Any]:
    return {"audio": torch.zeros(CHANNELS, NUM_SAMPLES), "condition_frame_indexes_sound": []}


def _conditioned(prefix_latents: int, seed: int = 9) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(seed)
    audio = torch.zeros(CHANNELS, NUM_SAMPLES)
    audio[:, : prefix_latents * HOP] = torch.rand(CHANNELS, prefix_latents * HOP, generator=generator) * 0.5
    return {"audio": audio, "condition_frame_indexes_sound": list(range(prefix_latents))}


def _options(sound: dict[str, Any] | None, **overrides: Any) -> dict[str, Any]:
    return {
        "seed": [11],
        "height": 32,
        "width": 32,
        "num_frames": NUM_FRAMES,
        "fps": FPS,
        "num_steps": 3,
        "guidance": 1.5,
        "sound": None if sound is None else [sound],
        **overrides,
    }


def test_t2vs_request_returns_the_anchored_dict_with_a_sound_latent(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    result = executor.generate_latents(["a dog running"], **_options(_placeholder()))

    assert isinstance(result, dict) and set(result) == {"vision", "sound"}
    (vision,) = result["vision"]
    (sound,) = result["sound"]
    assert tuple(vision.shape) == (1, 2, 2, 2, 2) and tuple(sound.shape) == (SOUND_DIM, math.ceil(NUM_SAMPLES / HOP))
    assert sound.dtype is torch.float32 and torch.isfinite(sound).all()
    net = executor.pipeline.net
    # guidance 1.5: two forwards per step, each packing the [C_sound, T_sound] sound block.
    assert len(net.calls) == 6 and net.sound_calls == [[(SOUND_DIM, 5)]] * 6
    # The placeholder is fully generated: no latent frame is pinned to the (zero-audio) clean encode.
    assert (
        sound - executor.pipeline.tokenizer_sound_gen.encode(torch.zeros(1, CHANNELS, NUM_SAMPLES))[0]
    ).abs().min() > 0
    # generate decodes the vision only and passes the sound latents through.
    decoded = executor.generate(["a dog running"], **_options(_placeholder()))
    assert set(decoded) == {"vision", "sound"} and torch.equal(decoded["sound"][0], sound)


def test_v2vs_prefix_latents_stay_clean_and_the_tail_is_generated(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    tokenizer = executor.pipeline.tokenizer_sound_gen
    request = _conditioned(prefix_latents=2)
    result = executor.generate_latents(["a dog running"], **_options(request, conditioning_images=None))
    (sound,) = result["sound"]

    # The proper prefix is re-encoded alone (the original's non-causal guard), then its latents ride the solver with zero
    # velocity: equal to the prefix encode within the solver's float arithmetic.
    prefix = tokenizer.encode(request["audio"][None, :, : 2 * HOP])[0]  # [SOUND_DIM,2]
    torch.testing.assert_close(sound[:, :2], prefix, rtol=0.0, atol=1e-6)
    assert tokenizer.encode_calls[:2] == [NUM_SAMPLES, 2 * HOP]
    full = tokenizer.encode(request["audio"][None])[0]
    assert (sound[:, 2:] - full[:, 2:]).abs().max() > 1e-2


class _TextFreeSoundDenoiser(_SoundDenoiser):
    """Predictions that do not read the packed text ids: the recording denoiser's text offset sums the ids of every
    sample in the pack, so a doubled (conditional + unconditional) pack would differ from two separate packs for a reason
    unrelated to the sound layout. Without it the batched and the sequential CFG paths must agree bit for bit."""

    def forward(
        self,
        packed_seq: PackedSequence,
        *,
        memory: Any = None,
        video_temporal_causal: bool | None = None,
        correct_cp_gradients: bool = False,
        bounded_cp_output_gather: bool = False,
    ) -> dict[str, Any]:
        assert packed_seq.vision is not None
        self.calls.append((int(packed_seq.text_ids.shape[0]), float(packed_seq.vision.timesteps.flatten()[0])))
        out: dict[str, Any] = {"preds_vision": [value.squeeze(0) * self.scale for value in packed_seq.vision.tokens]}
        if packed_seq.sound is not None:
            self.sound_calls.append([tuple(tokens.shape) for tokens in packed_seq.sound.tokens])
            out["preds_sound"] = [tokens.float() * self.scale + 0.25 for tokens in packed_seq.sound.tokens]  # [C,T]
        return out


def test_batched_cfg_matches_sequential_cfg_for_sound(tmp_path: Path) -> None:
    def executor():
        built = build_mot_inference_executor(
            _TextFreeSoundDenoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(tmp_path)
        )
        built.pipeline.tokenizer_sound_gen = _SoundTokenizer()
        return built

    sequential_executor, batched_executor = executor(), executor()
    sequential = sequential_executor.generate_latents(["a dog running"], **_options(_conditioned(prefix_latents=1)))
    batched = batched_executor.generate_latents(
        ["a dog running"], **_options(_conditioned(prefix_latents=1), use_batched_cfg=True)
    )
    assert torch.equal(sequential["vision"][0], batched["vision"][0])
    assert torch.equal(sequential["sound"][0], batched["sound"][0])
    # Sequential: two forwards per step, one sound block each; batched: one doubled forward per step with both blocks.
    assert sequential_executor.pipeline.net.sound_calls == [[(SOUND_DIM, 5)]] * 6
    assert batched_executor.pipeline.net.sound_calls == [[(SOUND_DIM, 5), (SOUND_DIM, 5)]] * 3


def test_sound_is_deterministic_seed_dependent_and_leaves_vision_only_calls_a_list(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    first = executor.generate_latents(["a dog running"], **_options(_placeholder()))
    second = executor.generate_latents(["a dog running"], **_options(_placeholder()))
    other = executor.generate_latents(["a dog running"], **_options(_placeholder(), seed=[12]))
    assert torch.equal(first["sound"][0], second["sound"][0]) and torch.equal(first["vision"][0], second["vision"][0])
    assert not torch.equal(first["sound"][0], other["sound"][0])
    plain = executor.generate_latents(["a dog running"], **_options(None))
    assert isinstance(plain, list) and len(plain) == 1
    # The sound block changes the vision stream's layout only after the vision part: the vision latents are the same.
    assert torch.equal(plain[0], first["vision"][0])


def test_sound_inputs_contract(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    with pytest.raises(ValueError, match="mixed batches are refused"):
        executor.generate_latents(["a", "b"], **{**_options(None), "sound": [_placeholder(), None], "seed": [1, 2]})
    with pytest.raises(ValueError, match="matching lengths"):
        executor.generate_latents(["a"], **{**_options(None), "sound": [_placeholder(), _placeholder()]})
    with pytest.raises(ValueError, match="leading contiguous prefix"):
        executor.generate_latents(
            ["a"], **_options({"audio": torch.zeros(CHANNELS, NUM_SAMPLES), "condition_frame_indexes_sound": [1, 2]})
        )
    with pytest.raises(ValueError, match="exactly the keys"):
        executor.generate_latents(["a"], **_options({"audio": torch.zeros(CHANNELS, NUM_SAMPLES)}))
    with pytest.raises(ValueError, match="floating \\[C, N\\] waveforms"):
        executor.generate_latents(
            ["a"], **_options({"audio": torch.zeros(1, CHANNELS, NUM_SAMPLES), "condition_frame_indexes_sound": []})
        )
