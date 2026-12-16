# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sound inputs of the standalone route (T2VS placeholder, V2VS synchronized prefix).

The helpers ``AudioTokenizerInfo`` .. ``restore_conditioned_audio_prefix`` are the original
``packages/cosmos3/cosmos3/sound.py`` (T ``f29a23915ed``) moved verbatim (manifest rows RF-032-7; ``ConditioningMedia`` now
comes from ``cosmos_framework.inference.preprocessing.images``). ``sound_sample_inputs`` is the original's per-sample sound block
of ``get_sample_data`` (``inference.py:2320-2381``) expressed for the route, which hands the executor one
``{"audio", "condition_frame_indexes_sound"}`` entry per prompt instead of mutating a batch dict
(``inject_sound_into_batch``'s plan rule lives in ``trainer/pipelines/mot/sound_generation.sound_plans``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import floor, gcd, isclose
from typing import Any

import torch

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.preprocessing.images import ConditioningMedia
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleArgs

SOUND_REQUEST_FIELDS = frozenset({"enable_sound"})
SOUND_MODEL_MODES = frozenset(
    {ModelMode.TEXT2VIDEO, ModelMode.IMAGE2VIDEO, ModelMode.AUDIO_IMAGE2VIDEO, ModelMode.VIDEO2VIDEO}
)

# Below this RMS (~-80 dBFS) a prefix is effectively silent and no stable splice gain
# can be estimated from it.
_MIN_PREFIX_RMS = 1e-4
# The decode is only a reconstruction of the prefix, so a hard splice would leave a
# sample-level step at the seam; the last few ms of the raw prefix fade into the decode.
_SEAM_CROSSFADE_SEC = 0.005


@dataclass
class AudioTokenizerInfo:
    """Consolidated info about a model's sound tokenizer (None-safe)."""

    tokenizer: Any | None
    sample_rate: int
    max_audio_latent_t: int | None
    audio_latent_fps: float | None

    @property
    def has_sound(self) -> bool:
        return self.tokenizer is not None


def get_audio_tokenizer_info(model: Any) -> AudioTokenizerInfo:
    """Probe a model for its sound tokenizer and return consolidated info."""
    tokenizer = getattr(model, "tokenizer_sound_gen", None)
    if tokenizer is None:
        return AudioTokenizerInfo(tokenizer=None, sample_rate=48000, max_audio_latent_t=None, audio_latent_fps=None)
    return AudioTokenizerInfo(
        tokenizer=tokenizer,
        sample_rate=getattr(tokenizer, "sample_rate", 48000),
        max_audio_latent_t=getattr(model.config, "max_audio_latent_t", None),
        audio_latent_fps=float(model.config.sound_latent_fps) if hasattr(model.config, "sound_latent_fps") else None,
    )


def create_placeholder_audio(
    num_frames: int,
    conditioning_fps: float,
    audio_info: AudioTokenizerInfo,
) -> torch.Tensor:
    """Build a zero-filled audio placeholder matching the video duration.

    Used in t2vs mode so the model knows the target sound length after encoding.

    Returns:
        Audio tensor of shape (1, C, N).
    """
    sr = audio_info.sample_rate
    video_duration_sec = num_frames / conditioning_fps
    sound_num_samples = int(video_duration_sec * sr)
    sound_channels = getattr(audio_info.tokenizer, "audio_channels", 2)
    return torch.zeros(1, sound_channels, sound_num_samples)  # [1,C_audio,N_samples]


def extract_conditioning_audio(
    media: ConditioningMedia,
    *,
    expected_video_fps: float | None = None,
) -> tuple[torch.Tensor, int] | None:
    """Extract the soundtrack from decoded conditioning media as ``[C, N]`` samples.

    Returns ``(audio, sample_rate)``, or None when the video has no audio stream.
    """
    audio = media.audio
    if audio.numel() == 0:
        return None
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    sample_rate = int(media.info.get("audio_fps") or 0)
    if sample_rate <= 0:
        raise ValueError("Could not determine audio sample rate for the conditioning video")
    video_fps = float(media.info.get("video_fps") or 0)
    if video_fps <= 0:
        raise ValueError("Could not determine video FPS for the conditioning video")
    # Coarse, relative-only gate (an absolute tolerance would loosen it at low fps); the drift it
    # admits is bounded per conditioning context by create_conditioned_audio, which rejects it
    # once it reaches one sound latent.
    if expected_video_fps is not None and not isclose(video_fps, expected_video_fps, rel_tol=2e-3):
        raise ValueError(
            "Audio-conditioned video2video requires the input video's native FPS to match the generation FPS "
            f"because V2V reads native frames without temporal resampling; got {video_fps:g} and "
            f"{expected_video_fps:g} FPS"
        )
    return audio.float(), sample_rate


def _resample_audio(source_audio: torch.Tensor, source_sample_rate: int, target_sample_rate: int) -> torch.Tensor:
    source_audio = source_audio.float()
    if source_sample_rate != target_sample_rate:
        import scipy.signal

        source_device = source_audio.device
        divisor = gcd(source_sample_rate, target_sample_rate)
        source_audio = torch.from_numpy(
            scipy.signal.resample_poly(
                source_audio.detach().cpu().numpy(),
                up=target_sample_rate // divisor,
                down=source_sample_rate // divisor,
                axis=-1,
            )
        ).to(device=source_device, dtype=torch.float32)
    return source_audio


def create_conditioned_audio(
    source_audio: torch.Tensor,
    source_sample_rate: int,
    num_frames: int,
    conditioning_fps: float,
    num_condition_pixel_frames: int,
    audio_info: AudioTokenizerInfo,
) -> tuple[torch.Tensor, list[int]]:
    """Create a sound-continuation input with a real prefix and a zero-filled generation tail.

    ``source_audio`` must be the soundtrack spanning exactly the selected conditioning frames (see
    ``load_conditioning_media``), so the prefix always starts at sample 0 regardless of which
    frames were kept. The prefix duration is derived from the exact pixel-frame context
    selected by video2video. Only complete sound latent frames are marked as conditioning.
    """
    target_sample_rate = audio_info.sample_rate
    source_audio = _resample_audio(source_audio, source_sample_rate, target_sample_rate)

    hop_size = int(audio_info.tokenizer.temporal_compression_factor)

    total_num_samples = int(num_frames / conditioning_fps * target_sample_rate)
    # Same arithmetic as the training augmentor (sound_data_utils.get_sound_condition_frame_indexes);
    # OmniMoTModel.set_up_tokenizers pins config.sound_latent_fps to this ratio.
    sound_latent_fps = target_sample_rate / hop_size
    condition_latent_t = floor(num_condition_pixel_frames * sound_latent_fps / conditioning_fps)
    condition_num_samples = condition_latent_t * hop_size
    # Ceil: the sound tokenizer pads a partial final hop, so it still encodes to a latent.
    total_latent_t = -(-total_num_samples // hop_size)
    if condition_latent_t <= 0:
        raise ValueError("V2V conditioning context is shorter than one sound latent frame")
    if condition_latent_t >= total_latent_t:
        raise ValueError("V2V conditioning context leaves no sound latent frames to generate")
    # The window is decoded at the file's frame timing (zero-filled to its full length by
    # load_conditioning_media) while the prefix is sized at the nominal fps, so any length
    # difference from the nominal context is fps drift, not missing audio. Below one hop it is
    # absorbed: a shortfall is zero-filled like the tokenizer pads a partial final hop, an excess is
    # not conditioned on. From one hop on the prefix latents no longer line up with the pixel
    # context in either direction (pure zero-fill, or truncated audio that ends a latent early), so
    # it is rejected; this bounds the drift the 0.2% gate in extract_conditioning_audio admits per
    # conditioning context (alone it keeps the drift below one hop only for contexts under
    # 1 / (0.002 * sound_latent_fps) = 20 s at 25 Hz). Compared against the un-floored nominal
    # length so the complete-hop remainder does not count as drift.
    nominal_context_num_samples = num_condition_pixel_frames / conditioning_fps * target_sample_rate
    if abs(source_audio.shape[-1] - nominal_context_num_samples) >= hop_size:
        raise ValueError(
            "Input audio length does not match the V2V conditioning context: "
            f"expected {nominal_context_num_samples:.0f} aligned samples, got {source_audio.shape[-1]}. For a "
            "soundtrack aligned to the conditioning frames this means the video's frame timing drifts from "
            "the generation FPS by a full sound latent over the conditioning context"
        )

    target_channels = int(getattr(audio_info.tokenizer, "audio_channels", 2))
    source_channels = source_audio.shape[0]
    if source_channels == 1 and target_channels > 1:
        source_audio = source_audio.repeat(target_channels, 1)
    elif source_channels > target_channels:
        source_audio = source_audio[:target_channels]
    elif source_channels < target_channels:
        repeats = (target_channels + source_channels - 1) // source_channels
        source_audio = source_audio.repeat(repeats, 1)[:target_channels]

    audio = torch.zeros(
        1,
        target_channels,
        total_num_samples,
        dtype=source_audio.dtype,
        device=source_audio.device,
    )
    condition_audio = source_audio[:, :condition_num_samples]  # [C,<=N_cond]
    audio[0, :, : condition_audio.shape[-1]] = condition_audio
    return audio, list(range(condition_latent_t))


def restore_conditioned_audio_prefix(
    decoded_audio: torch.Tensor,
    conditioned_audio: torch.Tensor,
    *,
    condition_frame_indexes_sound: list[int],
    temporal_compression_factor: int,
    sample_rate: int,
) -> torch.Tensor:
    """Restore the supplied waveform prefix after non-causal sound decoding.

    The decoded tail is rescaled by the raw/decoded prefix level ratio (skipped when either
    prefix is too quiet, capped so the tail cannot clip) before the raw prefix is spliced
    back with a short crossfade at the seam. Only called for plans with a non-empty
    contiguous sound prefix that leaves at least one generated latent frame.
    """
    num_condition_samples = len(condition_frame_indexes_sound) * temporal_compression_factor
    if conditioned_audio.shape[-1] < num_condition_samples or decoded_audio.shape[-1] <= num_condition_samples:
        raise ValueError(
            f"Sound prefix of {num_condition_samples} samples needs a conditioned waveform at least that long "
            f"and a decoded waveform strictly longer; got {conditioned_audio.shape[-1]} and {decoded_audio.shape[-1]}"
        )
    conditioned_prefix = conditioned_audio[..., :num_condition_samples].to(
        device=decoded_audio.device, dtype=decoded_audio.dtype
    )
    raw_prefix_rms = conditioned_prefix.square().mean().sqrt()
    decoded_prefix_rms = decoded_audio[..., :num_condition_samples].square().mean().sqrt()
    gain = decoded_audio.new_tensor(1.0)
    if raw_prefix_rms > _MIN_PREFIX_RMS and decoded_prefix_rms > _MIN_PREFIX_RMS:
        # An all-zero tail makes the cap inf, which minimum() ignores — nothing to clip.
        gain = torch.minimum(
            raw_prefix_rms / decoded_prefix_rms,
            1.0 / decoded_audio[..., num_condition_samples:].abs().max(),
        )
    restored = decoded_audio * gain
    crossfade = min(int(_SEAM_CROSSFADE_SEC * sample_rate), num_condition_samples)
    # Open-interval ramp: the sample before the seam is still pure prefix and the first
    # generated sample is pure decode, so the splice is continuous at both ends.
    ramp = torch.linspace(0.0, 1.0, crossfade + 2, device=restored.device, dtype=restored.dtype)[1:-1]
    seam = slice(num_condition_samples - crossfade, num_condition_samples)
    restored[..., seam] = torch.lerp(conditioned_prefix[..., seam], restored[..., seam], ramp)
    restored[..., : num_condition_samples - crossfade] = conditioned_prefix[..., : num_condition_samples - crossfade]
    return restored


# --- the route's per-sample sound inputs ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SoundSampleInputs:
    """One sample's sound input for the executor: the waveform ``[C, N]`` and the clean sound latent indexes."""

    audio: torch.Tensor  # [C,N] float32
    condition_frame_indexes_sound: list[int]

    def as_request(self) -> dict[str, Any]:
        """The executor's ``sound=`` entry (``sound_generation.SOUND_REQUEST_KEYS``)."""
        return {"audio": self.audio, "condition_frame_indexes_sound": list(self.condition_frame_indexes_sound)}


def sound_inputs_from_batch(
    samples: Sequence[OmniSampleArgs], data_batch: Mapping[str, Any]
) -> list[SoundSampleInputs | None]:
    """Recover decode metadata from caller-owned waveforms and their existing sequence plans."""
    audio = data_batch.get("sound")
    if audio is None:
        if any(sample.enable_sound for sample in samples):
            raise ValueError("Sound-enabled prepared samples require supplied sound waveforms and sequence plans.")
        return [None] * len(samples)
    if isinstance(audio, torch.Tensor) and audio.ndim != 3:
        raise ValueError("Prepared sound tensors must have shape [batch, channels, samples].")
    if not isinstance(audio, (list, tuple, torch.Tensor)) or len(audio) != len(samples):
        raise ValueError("Prepared sound waveform count must match the sample count.")
    plans = data_batch.get("sequence_plan")
    if not isinstance(plans, (list, tuple)) or len(plans) != len(samples):
        raise ValueError("Prepared sound requires one existing sequence plan per sample.")
    inputs: list[SoundSampleInputs | None] = []
    for sample, waveform, plan in zip(samples, audio, plans, strict=True):
        if waveform is None and not sample.enable_sound:
            inputs.append(None)
            continue
        if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2:
            raise ValueError("Each prepared sound waveform must have shape [channels, samples].")
        indexes = getattr(plan, "condition_frame_indexes_sound", None)
        if indexes is None:
            raise ValueError("Prepared sound sequence plans must retain their sound conditioning indexes.")
        inputs.append(SoundSampleInputs(audio=waveform, condition_frame_indexes_sound=list(indexes)))
    return inputs


def _audio_clip_inputs(sample: OmniSampleArgs, audio_info: AudioTokenizerInfo) -> SoundSampleInputs:
    """Align the supplied waveform to the requested duration and condition on every encoded hop."""
    import soundfile as sf

    assert sample.sound_path is not None
    waveform, source_rate = sf.read(sample.sound_path, dtype="float32", always_2d=True)
    audio = _resample_audio(torch.from_numpy(waveform).T, source_rate, audio_info.sample_rate)
    channels = int(audio_info.tokenizer.audio_channels)
    if audio.shape[0] == 1 and channels == 2:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] == 2 and channels == 1:
        audio = audio.mean(0, keepdim=True)
    elif audio.shape[0] != channels:
        raise ValueError(f"Cannot convert {audio.shape[0]}-channel audio to {channels} channels.")
    samples = int(sample.num_frames / sample.fps * audio_info.sample_rate)
    audio = torch.nn.functional.pad(audio[:, :samples], (0, max(0, samples - audio.shape[1])))
    hop = int(audio_info.tokenizer.temporal_compression_factor)
    # The inference codec pads the final partial hop before encoding.
    return SoundSampleInputs(audio=audio, condition_frame_indexes_sound=list(range(-(-samples // hop))))


def sound_sample_inputs(
    sample: OmniSampleArgs,
    audio_info: AudioTokenizerInfo,
    media: ConditioningMedia | None,
    conditioning_frames: torch.Tensor | None,
    *,
    temporal_compression_factor: int,
    device: torch.device | str,
) -> SoundSampleInputs:
    """The original's sound block of ``get_sample_data`` (``inference.py:2320-2381``) for one request.

    ``media`` is the conditioning media of a video2video request (frames + soundtrack, ``load_conditioning_media``), else
    ``None``; ``conditioning_frames`` the ``[3, T, H, W]`` frames the request conditions on. A soundtrack over the pixel
    context becomes the synchronized prefix (``create_conditioned_audio``), anything else the zero placeholder
    (``create_placeholder_audio``). ``temporal_compression_factor`` is the video tokenizer's stride: the original's
    ``get_pixel_num_frames(k)`` is ``(k - 1) * stride + 1`` for the Wan codec.
    """
    if not audio_info.has_sound:
        raise ValueError("enable_sound=True but model has no sound tokenizer")
    if sample.model_mode == ModelMode.AUDIO_IMAGE2VIDEO:
        return _audio_clip_inputs(sample, audio_info)
    condition_frame_indexes_sound: list[int] | None = None
    source = None
    if sample.model_mode == ModelMode.VIDEO2VIDEO:
        # Synchronized soundtrack continuation operates on the video conditioning media.
        assert media is not None
        source = extract_conditioning_audio(media, expected_video_fps=sample.fps)
    if source is not None:
        # Soundtrack present: condition on the synchronized audio prefix.
        source_audio, source_sample_rate = source
        condition_frame_indexes_vision = sample.condition_frame_indexes_vision or []
        if len(condition_frame_indexes_vision) < 2 or condition_frame_indexes_vision != list(
            range(len(condition_frame_indexes_vision))
        ):
            raise ValueError(
                "Audio-conditioned video2video requires at least two contiguous conditioned "
                "video latent frames starting at zero"
            )
        assert conditioning_frames is not None
        num_condition_pixel_frames = (len(condition_frame_indexes_vision) - 1) * int(temporal_compression_factor) + 1
        actual_condition_pixel_frames = int(conditioning_frames.shape[1])
        if actual_condition_pixel_frames != num_condition_pixel_frames:
            raise ValueError(
                "Audio-conditioned video2video input must contain the complete conditioning "
                f"context: need {num_condition_pixel_frames} frames, got {actual_condition_pixel_frames}"
            )
        audio_input, condition_frame_indexes_sound = create_conditioned_audio(
            source_audio=source_audio,
            source_sample_rate=source_sample_rate,
            num_frames=sample.num_frames,
            conditioning_fps=sample.fps,
            num_condition_pixel_frames=num_condition_pixel_frames,
            audio_info=audio_info,
        )
        audio_input = audio_input.to(device=device)
    else:
        # No soundtrack (or not video2video): generate the full audio (t2vs-style).
        audio_input = create_placeholder_audio(
            num_frames=sample.num_frames,
            conditioning_fps=sample.fps,
            audio_info=audio_info,
        )
    return SoundSampleInputs(
        audio=audio_input[0],
        condition_frame_indexes_sound=list(condition_frame_indexes_sound or []),
    )


def with_sound_extra(extra: dict[str, Any], inputs: Sequence[SoundSampleInputs | None]) -> dict[str, Any]:
    """The executor's ``sound=`` option beside the other ``extra`` options when any sample of the batch carries sound."""
    if not any(sample_inputs is not None for sample_inputs in inputs):
        return extra
    return {
        **extra,
        "sound": [None if sample_inputs is None else sample_inputs.as_request() for sample_inputs in inputs],
    }


def sound_sample_data(payload: dict[str, Any], inputs: SoundSampleInputs | None) -> dict[str, Any]:
    """The ``--debug`` ``sample_data`` dict with the sound fields ``inject_sound_into_batch`` added (``sound.py:264-309``):
    ``data_batch["sound"] = [audio] * B`` and one shared ``t2vs`` plan per sample that keeps the existing vision
    conditioning and carries the sound prefix indexes. ``payload`` comes back unchanged without sound inputs."""
    if inputs is None:
        return payload
    video_key = "video" if "video" in payload else "images"
    batch_size = len(payload[video_key])
    existing_plans = payload.get("sequence_plan")
    existing_vision_cond = list(existing_plans[0].condition_frame_indexes_vision) if existing_plans else []
    sequence_plan = SequencePlan(
        has_text=True,
        has_vision=True,
        condition_frame_indexes_vision=existing_vision_cond,
        has_sound=True,
        condition_frame_indexes_sound=list(inputs.condition_frame_indexes_sound),
    )
    payload["sound"] = [inputs.audio] * batch_size
    payload["sequence_plan"] = [sequence_plan] * batch_size
    return payload
