# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sound (T2VS / V2VS) on the standalone runner (RF-032-7 S2): request admission, the executor's ``sound=`` inputs, the
decoded waveform's ``--debug`` dump and the AAC track of ``vision.mp4``.

A ``RecordingPipeline`` stand-in exposes a sound tokenizer and returns the anchored dict shape with a sound latent; the
TorchCodec media loader is replaced by a recording fake (the CPU test environments have no torchcodec). Legacy oracle:
``packages/cosmos3/cosmos3/inference.py:2255-2262`` (media), ``:2320-2381`` (sound block), ``:4348-4426`` (decode, restore,
dump, mux); ``args.py:1308-1325`` + ``_validate_video_editing_options`` (admission).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.preprocessing.images import ConditioningMedia
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleOverrides
from cosmos_framework.inference.preprocessing.sound import restore_conditioned_audio_prefix
from cosmos_framework.inference.runner_test import RecordingPipeline, _request

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SAMPLE_RATE, HOP, SOUND_DIM = 48000, 1920, 4  # sound_latent_fps 25
NUM_FRAMES, FPS = 9, 24  # 0.375 s -> 18000 placeholder samples -> 10 sound latents (the tokenizer pads the partial hop)
PLACEHOLDER_SAMPLES = int(NUM_FRAMES / FPS * SAMPLE_RATE)


def _snapshot(root: Path, *, sound_gen: bool = True) -> DiffusersSnapshot:
    # sound_gen=False: the Edge-like published config (no sound tokenizer, no sound_dim / sound_latent_fps).
    sound = (
        {"sound_gen": True, "sound_dim": SOUND_DIM, "sound_latent_fps": SAMPLE_RATE // HOP}
        if sound_gen
        else {"sound_gen": False}
    )
    return DiffusersSnapshot(
        root,
        {
            "model": {
                "config": {
                    "resolution": "256",
                    "input_caption_key": "ai_caption",
                    "parallelism": {"precision": "bfloat16"},
                    "tokenizer": {"temporal_compression_factor": 4},
                    "vlm_config": {"model_name": "nvidia/Cosmos3-Nano-Reasoner", "use_system_prompt": False},
                    "video_temporal_causal": False,
                    **sound,
                }
            }
        },
        {"dtype": "bfloat16"},
        {},
        {},
    )


class SoundRecordingPipeline(RecordingPipeline):
    """``RecordingPipeline`` with a sound tokenizer whose ``generate`` returns the anchored dict shape for sound requests."""

    def __init__(self, snapshot: DiffusersSnapshot) -> None:
        super().__init__(snapshot)
        self.tokenizer_sound_gen = SimpleNamespace(
            sample_rate=SAMPLE_RATE, audio_channels=2, temporal_compression_factor=HOP, latent_ch=SOUND_DIM
        )
        self.config = SimpleNamespace(sound_latent_fps=SAMPLE_RATE / HOP)
        self.decoded: list[torch.Tensor] = []

    def generate(self, captions: list[str], **kwargs: Any) -> list[torch.Tensor] | dict[str, list[torch.Tensor]]:
        vision = super().generate(captions, **kwargs)
        if kwargs.get("sound") is None:
            return vision
        latents = [
            torch.full((SOUND_DIM, -(-entry["audio"].shape[-1] // HOP)), 0.25) + 0.01 * index
            for index, entry in enumerate(kwargs["sound"])
        ]
        return {"vision": vision, "sound": latents}

    def decode_sound(self, latent: torch.Tensor) -> torch.Tensor:  # [C,T] -> [2,T*HOP]
        self.decoded.append(latent)
        return latent[:2].repeat_interleave(HOP, dim=-1)


@pytest.fixture
def pipeline(tmp_path: Path) -> SoundRecordingPipeline:
    return SoundRecordingPipeline(_snapshot(tmp_path))


def _audio_streams(path: Path) -> list[tuple[str, int, int]]:
    av = pytest.importorskip("av")
    with av.open(str(path)) as container:
        return [(stream.codec_context.name, stream.rate, stream.channels) for stream in container.streams.audio]


def _dumps(sample_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, torch.Tensor]]:
    sample_data = load_file(str(sample_dir / "sample_data.safetensors"))
    with (sample_dir / "sample_data.pickle").open("rb") as handle:
        pickled = pickle.load(handle)
    return sample_data, pickled, load_file(str(sample_dir / "output.safetensors"))


def test_t2vs_request_hands_the_placeholder_to_the_executor_and_writes_the_track(
    tmp_path: Path, pipeline: SoundRecordingPipeline
) -> None:
    path = _request(tmp_path, enable_sound=True, num_frames=NUM_FRAMES, seed=4, save_preview=True)
    result = runner.run_inference([path], tmp_path / "out", pipeline=pipeline, debug=True)[0]
    assert result.status == "success", result.model_dump_json()
    (call,) = pipeline.calls
    (entry,) = call["sound"]
    assert set(entry) == {"audio", "condition_frame_indexes_sound"} and entry["condition_frame_indexes_sound"] == []
    assert tuple(entry["audio"].shape) == (2, PLACEHOLDER_SAMPLES) and not entry["audio"].any()
    assert "conditioning_images" in call and call["conditioning_images"] == [None]
    sample_dir = tmp_path / "out" / "sample"
    # The main file carries one AAC stereo track at the tokenizer's rate; the preview stays silent (legacy :4419-4426).
    assert _audio_streams(sample_dir / "vision.mp4") == [("aac", SAMPLE_RATE, 2)]
    assert _audio_streams(sample_dir / "vision_preview.mp4") == []
    # --debug: the decoded waveform under output["sound"] (after the decode, no prefix to restore), the placeholder and the
    # sound plan in sample_data.
    sample_data, pickled, output = _dumps(sample_dir)
    (decoded,) = pipeline.decoded
    assert torch.equal(output["sound"], pipeline.decode_sound(decoded)) and tuple(output["sound"].shape) == (
        2,
        10 * HOP,
    )
    assert torch.equal(sample_data["sound[0]"], entry["audio"])
    (plan,) = pickled["sequence_plan"]
    assert plan.has_sound and plan.condition_frame_indexes_sound == [] and plan.condition_frame_indexes_vision == []
    receipt = json.loads((sample_dir / "sample_outputs.json").read_text())
    assert [Path(file).name for file in receipt["outputs"][0]["files"]] == [
        "output.safetensors",
        "vision.mp4",
        "vision_preview.mp4",
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"num_frames": 1},  # text2image: the original raised KeyError 'video' (RF-032-7 D9: declared refusal)
        {"model_mode": "reasoner"},
        {"model_mode": "forward_dynamics", "num_frames": 5},
    ],
)
def test_enable_sound_is_refused_outside_text2video_image2video_video2video(
    tmp_path: Path, pipeline: SoundRecordingPipeline, fields: dict[str, Any]
) -> None:
    path = _request(tmp_path, enable_sound=True, **fields)
    with pytest.raises(ValueError, match="does not support active options: enable_sound"):
        runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    assert pipeline.calls == []


def test_enable_sound_is_refused_by_a_checkpoint_without_a_sound_tokenizer(tmp_path: Path) -> None:
    # The Edge-like published config (sound_gen: False): the request is admitted on text2video and the original's own
    # validation refuses it (args.py:1321-1324, preprocessing/omni_requests.py ``_build_sound_data``) before any generation.
    snapshot = _snapshot(tmp_path, sound_gen=False)
    pipeline = RecordingPipeline(snapshot)  # no tokenizer_sound_gen
    path = _request(tmp_path, enable_sound=True, num_frames=NUM_FRAMES)
    with pytest.raises(ValueError, match="requires a model with a sound tokenizer"):
        runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    assert pipeline.calls == []
    # The same request without enable_sound runs on that checkpoint: the admission change does not touch the Edge path.
    plain = RecordingPipeline(snapshot)
    result = runner.run_inference([_request(tmp_path, num_frames=NUM_FRAMES)], tmp_path / "out2", pipeline=plain)[0]
    assert result.status == "success", result.model_dump_json()
    assert len(plain.calls) == 1 and plain.calls[0].get("sound") is None


def test_regular_samples_replay_the_original_placeholder_draw_once_each(
    tmp_path: Path, pipeline: SoundRecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """inference.py:2306 (+ vision.py:257 for conditioned samples): the placeholder draws per regular sample (num_outputs,
    model device) before the sound block, none for action / reasoner samples (RF-032-7 S4: the V2VS prefix encode draws the
    same bottleneck noise as the original)."""
    draws: list[tuple[int, Any, bool]] = []
    monkeypatch.setattr(
        inferencer.legacy_rng,
        "replay_sample_data_placeholder_draws",
        lambda num_outputs, device, *, conditioned: draws.append((num_outputs, device, conditioned)),
    )
    sound = _request(tmp_path, enable_sound=True, num_frames=NUM_FRAMES, num_outputs=2)
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"name": "plain", "prompt": "A blue cube.", "num_frames": NUM_FRAMES}))
    results = runner.run_inference([sound, plain], tmp_path / "out", pipeline=pipeline)
    # The route expands num_outputs into one sample per output before this point (two outputs -> two draws of 1);
    # none of these samples carries conditioning frames -> one draw each.
    assert [result.status for result in results] == ["success"] * 3
    assert draws == [(1, pipeline.device, False)] * 3
    draws.clear()
    with pytest.raises(ValueError, match="does not support active options: enable_sound"):
        runner.run_inference(
            [_request(tmp_path, enable_sound=True, model_mode="reasoner")], tmp_path / "out2", pipeline=pipeline
        )
    assert draws == []
    # A v2vs sample carries conditioning frames: the original built its conditioned video batch first (vision.py:257).
    soundtrack = torch.linspace(-0.5, 0.5, 2 * 10000).reshape(2, 10000)  # five pixel frames @ 24 fps, 48 kHz
    monkeypatch.setattr(inferencer, "load_conditioning_media", RecordingMediaLoader(soundtrack))
    result = runner.run_inference([_v2vs_request(tmp_path)], tmp_path / "out3", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    assert draws == [(1, pipeline.device, True)]


def test_debug_dump_draws_no_second_placeholder(
    tmp_path: Path, pipeline: SoundRecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REVIEW-15483 M2: the --debug dump reuses the sample's replayed placeholder, so the default generator enters generation
    (the sound encode) in the same state with debug on or off, and exactly one placeholder-shaped draw happens per sample."""
    states: list[torch.Tensor] = []
    real_generate = pipeline.generate

    def generate_recording_state(captions, **kwargs):
        states.append(torch.get_rng_state())
        return real_generate(captions, **kwargs)

    monkeypatch.setattr(pipeline, "generate", generate_recording_state)
    placeholder_draws: list[tuple[int, ...]] = []
    real_randn = torch.randn

    def counting_randn(*size, **options):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list)) else tuple(size)
        if shape[-2:] == (512, 1024):
            placeholder_draws.append(shape)
        return real_randn(*size, **options)

    monkeypatch.setattr(torch, "randn", counting_randn)
    for debug in (False, True):
        torch.manual_seed(7)
        result = runner.run_inference(
            [_request(tmp_path, enable_sound=True, num_frames=NUM_FRAMES)],
            tmp_path / f"out_{debug}",
            pipeline=pipeline,
            debug=debug,
        )[0]
        assert result.status == "success", result.model_dump_json()
    assert len(states) == 2 and torch.equal(states[0], states[1])
    assert placeholder_draws == [(1, 512, 1024), (1, 512, 1024)]  # one draw per run (the replay), none from the dump
    sample_data, _, _ = _dumps(tmp_path / "out_True" / "sample")
    assert tuple(sample_data["t5_text_embeddings"].shape) == (1, 512, 1024)
    assert sample_data["t5_text_embeddings"].dtype is torch.bfloat16


class RecordingMediaLoader:
    """Stands in for ``inferencer.load_conditioning_media``: frames of the request geometry plus a soundtrack."""

    def __init__(self, audio: torch.Tensor, audio_fps: int | None = SAMPLE_RATE, video_fps: float = float(FPS)) -> None:
        self.audio, self.audio_fps, self.video_fps = audio, audio_fps, video_fps
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, video_path: Path, target_h: int, target_w: int, max_frames: int, *, keep: str = "first"):
        self.calls.append((video_path, target_h, target_w, max_frames, keep))
        frames = torch.linspace(-1.0, 1.0, 3 * max_frames * target_h * target_w).reshape(
            3, max_frames, target_h, target_w
        )
        return ConditioningMedia(
            frames=frames, audio=self.audio, info={"video_fps": self.video_fps, "audio_fps": self.audio_fps}
        )


def _v2vs_request(tmp_path: Path, **fields: Any) -> Path:
    (tmp_path / "clip.mp4").write_bytes(b"not decoded: the media loader is a recording fake")
    return _request(
        tmp_path,
        model_mode="video2video",
        vision_path="clip.mp4",
        num_frames=NUM_FRAMES,
        enable_sound=True,
        seed=7,
        **fields,
    )


def test_v2vs_request_conditions_on_the_soundtrack_prefix_and_restores_it_after_the_decode(
    tmp_path: Path, pipeline: SoundRecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Five pixel frames @ 24 fps carry 10000 samples @ 48 kHz; floor(5 * 25 / 24) = 5 complete sound latents = 9600 samples.
    soundtrack = torch.linspace(-0.5, 0.5, 2 * 10000).reshape(2, 10000)
    loader = RecordingMediaLoader(soundtrack)
    monkeypatch.setattr(inferencer, "load_conditioning_media", loader)
    monkeypatch.setattr(
        inferencer, "load_conditioning_video", lambda *args, **kwargs: pytest.fail("media loader expected")
    )

    result = runner.run_inference([_v2vs_request(tmp_path)], tmp_path / "out", pipeline=pipeline, debug=True)[0]
    assert result.status == "success", result.model_dump_json()
    assert loader.calls == [(tmp_path / "clip.mp4", 192, 320, 5, "first")]
    (call,) = pipeline.calls
    (entry,) = call["sound"]
    assert entry["condition_frame_indexes_sound"] == [0, 1, 2, 3, 4]
    assert tuple(entry["audio"].shape) == (2, PLACEHOLDER_SAMPLES)
    assert (
        torch.equal(entry["audio"][:, : 5 * HOP], soundtrack[:, : 5 * HOP]) and not entry["audio"][:, 5 * HOP :].any()
    )
    assert call["condition_frame_indexes_vision"] == [[0, 1]]
    # The frames of the media are the conditioning tensor, as load_conditioning_video's would have been.
    assert tuple(call["conditioning_images"][0].shape) == (3, 5, 192, 320)
    # Output: the decoded waveform with the raw prefix spliced back (legacy :4367-4377) is what is dumped and muxed.
    sample_dir = tmp_path / "out" / "sample"
    _, pickled, output = _dumps(sample_dir)
    (decoded,) = pipeline.decoded
    expected = restore_conditioned_audio_prefix(
        pipeline.decode_sound(decoded),
        entry["audio"],
        condition_frame_indexes_sound=[0, 1, 2, 3, 4],
        temporal_compression_factor=HOP,
        sample_rate=SAMPLE_RATE,
    )
    assert torch.equal(output["sound"], expected) and not torch.equal(output["sound"], pipeline.decode_sound(decoded))
    (plan,) = pickled["sequence_plan"]
    assert plan.condition_frame_indexes_sound == [0, 1, 2, 3, 4] and plan.condition_frame_indexes_vision == [0, 1]
    assert _audio_streams(sample_dir / "vision.mp4") == [("aac", SAMPLE_RATE, 2)]


def test_v2vs_on_a_silent_clip_falls_back_to_the_placeholder(
    tmp_path: Path, pipeline: SoundRecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inferencer, "load_conditioning_media", RecordingMediaLoader(torch.empty(0), audio_fps=None))
    result = runner.run_inference([_v2vs_request(tmp_path)], tmp_path / "out", pipeline=pipeline)[0]
    assert result.status == "success", result.model_dump_json()
    (entry,) = pipeline.calls[0]["sound"]
    assert entry["condition_frame_indexes_sound"] == [] and not entry["audio"].any()
    assert _audio_streams(tmp_path / "out" / "sample" / "vision.mp4") == [("aac", SAMPLE_RATE, 2)]


def test_v2vs_contract_errors_abort_before_generation(
    tmp_path: Path, pipeline: SoundRecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The clip's native fps must match the generation fps (legacy sound.py:104).
    monkeypatch.setattr(
        inferencer, "load_conditioning_media", RecordingMediaLoader(torch.zeros(2, 10000), video_fps=30.0)
    )
    with pytest.raises(ValueError, match="native FPS to match"):
        runner.run_inference([_v2vs_request(tmp_path)], tmp_path / "out", pipeline=pipeline)
    assert pipeline.calls == []


def test_a_batch_mixing_sound_and_no_sound_requests_is_rejected_before_generation(
    tmp_path: Path, pipeline: SoundRecordingPipeline
) -> None:
    # legacy: _merge_data_batches (inference.py:2387-2440) rejects per-sample dicts with different key sets.
    path = tmp_path / "requests.jsonl"
    path.write_text(
        json.dumps({"name": "plain", "prompt": "A red cube.", "num_frames": NUM_FRAMES})
        + "\n"
        + json.dumps({"name": "sound", "prompt": "A red cube.", "num_frames": NUM_FRAMES, "enable_sound": True})
        + "\n"
    )
    with pytest.raises(ValueError, match="Attribute 'sound' is not the same for all samples"):
        runner.run_inference([path], tmp_path / "out", pipeline=pipeline, max_num_seqs=2)
    assert pipeline.calls == []
    # One request per batch runs both.
    results = runner.run_inference([path], tmp_path / "out2", pipeline=pipeline, max_num_seqs=1)
    assert [result.status for result in results] == ["success", "success"]
    assert [call.get("sound") is not None for call in pipeline.calls] == [False, True]


@pytest.mark.parametrize("conditioned", [False, True])
def test_prepared_batch_preserves_sound_decode_and_conditioned_prefix(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pipeline: SoundRecordingPipeline,
    conditioned: bool,
) -> None:
    setattr(pipeline, "input_caption_key", "ai_caption")
    setattr(pipeline, "input_video_key", "video")
    setattr(pipeline, "input_image_key", "images")
    pipeline.config.video_temporal_causal = False
    pipeline.config.sound_gen = True
    setattr(pipeline, "decode", lambda latent: latent)
    calls: list[Any] = []
    latent = torch.full((SOUND_DIM, 10), 0.25)

    def generate(data: dict[str, Any], **kwargs: Any) -> Any:
        calls.append(data)
        return {"vision": [torch.zeros(1, 3, NUM_FRAMES, 256, 256)], "sound": [latent]}

    setattr(pipeline, "generate_samples_from_batch", generate)
    owner = inferencer.Inferencer.from_executor(cast(Any, pipeline))
    sample = OmniSampleOverrides(
        name="prepared-sound",
        output_dir=tmp_path / "out",
        prompt="cube",
        num_frames=NUM_FRAMES,
        fps=FPS,
        aspect_ratio="1,1",
        enable_sound=True,
        prompt_upsampling=False,
        seed=7,
    ).build_sample(model_config=owner.settings)
    prefix = list(range(5)) if conditioned else []
    if conditioned:
        sample = sample.model_copy(
            update={
                "model_mode": ModelMode.VIDEO2VIDEO,
                "vision_path": tmp_path / "already-decoded.mp4",
                "condition_frame_indexes_vision": [0, 1],
            }
        )
    audio = torch.zeros(2, PLACEHOLDER_SAMPLES)
    if conditioned:
        audio[:, : len(prefix) * HOP] = 0.2
    original_audio = audio.clone()
    plan = SequencePlan(
        has_text=True,
        has_vision=True,
        has_sound=True,
        condition_frame_indexes_vision=list(sample.condition_frame_indexes_vision),
        condition_frame_indexes_sound=prefix.copy(),
    )
    data = {
        "ai_caption": ["cube"],
        "video": torch.zeros(1, 3, NUM_FRAMES, 256, 256),
        "sound": [audio],
        "sequence_plan": [plan],
    }
    decoded: list[torch.Tensor] = []
    decode = inferencer.sound_outputs.decoded_sounds

    def capture(model: Any, generated: Any, inputs: Any, modes: Any) -> Any:
        assert inputs[0] is not None
        assert inputs[0].audio is audio and inputs[0].condition_frame_indexes_sound == prefix
        waveforms = decode(model, generated, inputs, modes)
        for waveform in waveforms:
            assert waveform is not None
            decoded.append(waveform)
        return waveforms

    monkeypatch.setattr(inferencer.sound_outputs, "decoded_sounds", capture)
    assert owner.generate_prepared_batch([sample], data, save_outputs=False) == []
    assert len(calls) == len(decoded) == 1
    expected = latent[:2].repeat_interleave(HOP, dim=-1)
    if conditioned:
        expected = restore_conditioned_audio_prefix(
            expected,
            audio,
            condition_frame_indexes_sound=prefix,
            temporal_compression_factor=HOP,
            sample_rate=SAMPLE_RATE,
        )
    assert torch.equal(decoded[0], expected) and torch.equal(audio, original_audio)
    assert data["sound"][0] is audio and plan.condition_frame_indexes_sound == prefix
    assert not (tmp_path / "out").exists()


def test_registered_modes_ship_modality_defaults() -> None:
    from cosmos_framework.inference.preprocessing.omni_requests import (
        ModelMode,
        _load_modality_defaults,
    )

    for mode in ModelMode:
        assert _load_modality_defaults(mode.value)
    assert _load_modality_defaults("policy")["num_steps"] == 10


def test_audio_image2video_cli_uses_the_supplied_image_and_complete_audio_track(
    tmp_path: Path, pipeline: SoundRecordingPipeline
) -> None:
    import wave

    import tyro
    from PIL import Image

    image = tmp_path / "image.jpg"
    Image.new("RGB", (256, 256), (80, 40, 60)).save(image)
    audio = tmp_path / "tone.wav"
    with wave.open(str(audio), "wb") as clip:
        clip.setparams((1, 2, SAMPLE_RATE // 2, 0, "NONE", ""))
        clip.writeframes(b"\x00\x40" * 2400)
    path = _request(tmp_path, model_mode="audio_image2video", vision_path=str(image), num_frames=NUM_FRAMES)
    args = tyro.cli(
        runner.InferenceArgs, args=["-i", str(path), "-o", str(tmp_path / "out"), "--sound-path", str(audio)]
    )
    (result,) = runner.run_inference(
        args.input, args.output, pipeline=pipeline, sample_overrides=args.sample, debug=True
    )
    assert result.status == "success"
    (call,) = pipeline.calls
    assert call["conditioning_images"][0] is not None
    (sound,) = call["sound"]
    waveform = sound["audio"]
    assert waveform.shape == (2, PLACEHOLDER_SAMPLES)
    assert torch.equal(waveform[0], waveform[1])
    assert torch.allclose(waveform[:, 100:4500], torch.full((2, 4400), 0.5), atol=0.002)
    assert not waveform[:, 4800:].any()
    assert sound["condition_frame_indexes_sound"] == list(range(-(-PLACEHOLDER_SAMPLES // HOP)))
    assert pipeline.decoded == []
    _, data, output = _dumps(tmp_path / "out" / "sample")
    assert data["sequence_plan"][0].condition_frame_indexes_vision == [0]
    assert torch.equal(waveform, output["sound"])


@pytest.mark.parametrize("partial_on_write", [False, True])
def test_audio_image2video_resume_is_stable_across_partial_url_cache_hits(
    tmp_path: Path, pipeline: SoundRecordingPipeline, monkeypatch: pytest.MonkeyPatch, partial_on_write: bool
) -> None:
    import wave

    from PIL import Image

    from cosmos_framework.inference.preprocessing import requests

    image, audio = "https://example.org/frame.jpg", "https://example.org/tone.wav"
    downloads = []

    def download(url: str, path: Path) -> None:
        downloads.append(url)
        if url == image:
            Image.new("RGB", (256, 256), (80, 40, 60)).save(path)
        else:
            assert url == audio
            with wave.open(str(path), "wb") as clip:
                clip.setparams((1, 2, SAMPLE_RATE // 2, 0, "NONE", ""))
                clip.writeframes(b"\x00\x40" * 2400)

    monkeypatch.setattr(requests, "_download_file_url", download)
    path = _request(
        tmp_path, model_mode="audio_image2video", vision_path=image, sound_path=audio, num_frames=NUM_FRAMES, seed=4
    )
    out = tmp_path / "out"
    (result,) = runner.run_inference([path], out, pipeline=pipeline)
    assert result.status == "success" and result.resume_key
    # Only the image must be staged again. Its temporary path sorts before the cached audio.
    (out / "sample/inputs/vision.jpg.meta").unlink()
    if partial_on_write:
        (regenerated,) = runner.run_inference([path], out, pipeline=pipeline)
        assert regenerated.resume_key == result.resume_key
    assert runner.run_inference([path], out, pipeline=pipeline, resume=True) == [result]
    assert downloads.count(audio) == 1 and downloads.count(image) == 2
    assert len(pipeline.calls) == 1 + int(partial_on_write)


def test_audio_image2video_requires_both_inputs(tmp_path: Path, pipeline: SoundRecordingPipeline) -> None:
    from PIL import Image

    image = tmp_path / "image.jpg"
    Image.new("RGB", (256, 256)).save(image)
    path = _request(tmp_path, model_mode="audio_image2video", vision_path=str(image), num_frames=NUM_FRAMES)
    with pytest.raises(ValueError, match="sound_path"):
        runner.run_inference([path], tmp_path / "out", pipeline=pipeline)
    path = _request(tmp_path, model_mode="audio_image2video", sound_path=str(image), num_frames=NUM_FRAMES)
    with pytest.raises(ValueError, match="vision_path"):
        runner.run_inference([path], tmp_path / "out2", pipeline=pipeline)
    assert not pipeline.calls


@pytest.mark.parametrize("kind", ["full", "decoder", "missing", "shape", "partial_encoder"])
def test_published_avae_requires_every_tensor_of_every_present_component(tmp_path: Path, kind: str) -> None:
    from safetensors.torch import save_file

    from cosmos_framework.inference.codecs.avae import load_avae_weights

    # A single decoder block under the native hierarchy. Use the public layout on disk.
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(2, 2)
    model.decoder = torch.nn.Module()
    block = torch.nn.Module()
    block.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    model.decoder.layers = torch.nn.ModuleList([torch.nn.Identity(), block])
    weights = {"decoder.block.0.snake1.weight": torch.ones(2, 2), "decoder.block.0.snake1.bias": torch.ones(2)}
    if kind in ("full", "partial_encoder"):
        weights["encoder.weight"] = torch.ones(2, 2)
    if kind == "full":
        weights["encoder.bias"] = torch.zeros(2)
    if kind == "shape":
        weights["decoder.block.0.snake1.weight"] = torch.ones(2, 3)
    if kind == "missing":
        del weights["decoder.block.0.snake1.weight"]
    path = tmp_path / "audio.safetensors"
    save_file(weights, path)
    if kind in ("missing", "shape", "partial_encoder"):
        with pytest.raises(RuntimeError, match="Missing key|size mismatch"):
            load_avae_weights(model, path)
        return
    load_avae_weights(model, path)
    assert torch.equal(block.layers[0](torch.ones(2)), torch.full((2,), 3.0))
    if kind == "decoder":
        assert not list(model.encoder.parameters())
        model.encoder.remove_weight_norm()
        with pytest.raises(RuntimeError, match="decoder-only"):
            model.encoder(torch.ones(2))
    else:
        assert torch.equal(model.encoder(torch.ones(2)), torch.full((2,), 2.0))
