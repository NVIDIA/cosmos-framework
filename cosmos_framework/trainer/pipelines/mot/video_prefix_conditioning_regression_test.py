# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Video pixel-prefix conditioning of ``MoTPipelineExecutor.generate_latents`` (RF-032-1).

The executor accepts a ``[3,T,H,W]`` pixel prefix next to the ``[3,H,W]`` image
and explicit ``condition_frame_indexes_vision`` per sample. These CPU tests pin:

* the default path (T2I, T2V, I2V with one image) is unchanged, byte for byte,
  whether or not the explicit indexes are passed, and still matches the
  recorded reference latents of the sibling regression test;
* a two-latent-frame video prefix is encoded exactly once from the needed pixel
  prefix and keeps latent frames ``[0, 1]`` clean (exact under the fixed-step
  solver, float32-close under UniPC);
* a short prefix is padded by repeating its last frame, as the original
  ``build_conditioned_video_batch`` did;
* the error surface, including the retained ``[3,H,W]`` and causal-tokenizer messages.
* a prefix the route's own antialiased resize pushes marginally outside ``[-1,1]`` is encoded as is,
  as the original does (no range guard; Edge v2v at 480p).

The fake causal VAE compresses time by 4 (latent frame ``k`` is pixel frame ``4k``)
so the prefix encode geometry is exercised, and records every ``encode`` input shape.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torchvision.transforms.functional as TF

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.inference.config.hf import pipeline_config_from_hf
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot.config import FixedStepSamplerConfig, MoTPipelineConfig
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    REFERENCE_ATOL,
    REFERENCE_T2I_LATENT,
    REFERENCE_T2V_LATENT,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

HEIGHT = WIDTH = 32
SUPER_4STEP_T_LIST = [1.0, 0.9375, 0.8333333333333334, 0.625]
T2I_REQUEST: dict[str, Any] = dict(prompts=["a cat"], seed=[7], num_frames=1)
T2V_REQUEST: dict[str, Any] = dict(prompts=["a dog running"], seed=[11], num_frames=5)
V2V_REQUEST: dict[str, Any] = dict(prompts=["a dog running"], seed=[11], num_frames=17)  # 5 latent frames
COMMON: dict[str, Any] = dict(height=HEIGHT, width=WIDTH, fps=24.0, num_steps=4, guidance=1.5)


class _TextTokenizer:
    """Minimal chat tokenizer: deterministic ids derived from the prompt text."""

    special_tokens_map: dict[str, str] = {"bos_token": "<|vision_start|>", "eos_token": "<|vision_end|>"}
    eos_token_id: int = 2

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|vision_start|>": 3, "<|vision_end|>": 4}[token]

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
        return [5, *[6 + ord(character) % 16 for character in messages[-1]["content"]], 2]


class _VideoTokenizer:
    """Causal fake VAE: stride 16 spatially, stride 4 temporally, two latent channels; records encode shapes and inputs."""

    latent_ch: int = 2
    spatial_compression_factor: int = 16
    temporal_compression_factor: int = 4
    is_causal: bool = True

    def __init__(self) -> None:
        self.encode_shapes: list[tuple[int, ...]] = []
        self.encode_inputs: list[torch.Tensor] = []  # the exact tensors handed to encode, [1,3,T,H,W]

    def get_latent_num_frames(self, count: int) -> int:
        return 1 + (count - 1) // 4

    def get_pixel_num_frames(self, count: int) -> int:
        return (count - 1) * 4 + 1

    def encode(self, image: torch.Tensor) -> torch.Tensor:  # image: [1,3,T,H,W], returns [1,2,1+(T-1)//4,H/16,W/16]
        self.encode_shapes.append(tuple(image.shape))
        self.encode_inputs.append(image.detach().clone())
        return image[:, :2, ::4, ::16, ::16].clone()  # latent frame k is pixel frame 4k: causal

    def decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [1,C,T,h,w], returns [1,C,T,h,w]
        return latent


class _NonCausalVideoTokenizer(_VideoTokenizer):
    is_causal: bool = False


class _OvershootingVideoTokenizer(_VideoTokenizer):
    """Breaks the pixel->latent round trip: encode keeps every pixel frame."""

    def encode(self, image: torch.Tensor) -> torch.Tensor:  # image: [1,3,T,H,W], returns [1,2,T,H/16,W/16]
        self.encode_shapes.append(tuple(image.shape))
        return image[:, :2, :, ::16, ::16].clone()


class _Denoiser(torch.nn.Module):
    """Deterministic per-token denoiser that records every forward call."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.2))
        # (number of packed text ids, timestep of the first vision frame) per forward.
        self.calls: list[tuple[int, float]] = []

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
        offset = packed_seq.text_ids.sum().float() * 0.001  # []
        return {
            "preds_vision": [value.squeeze(0) * self.scale + offset for value in packed_seq.vision.tokens]
        }  # [C,T,h,w]


def _snapshot(path: Path) -> DiffusersSnapshot:
    """Direct (family-less) published metadata matching the fake tokenizer geometry."""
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
        },
        {"z_dim": 2, "scale_factor_spatial": 16, "scale_factor_temporal": 4},
        {},
    )


def _config(snapshot: DiffusersSnapshot, *, fixed_step: bool) -> MoTPipelineConfig:
    """The HF adapter's resolved config, plus the distilled schedule when requested."""
    config = pipeline_config_from_hf(snapshot.config, snapshot.transformer, snapshot.vae, None, precision="float32")
    if fixed_step:
        config.fixed_step_sampler_config = FixedStepSamplerConfig(t_list=list(SUPER_4STEP_T_LIST), sample_type="sde")
    return config


def _build_executor(
    path: Path, *, fixed_step: bool = False, video_tokenizer: _VideoTokenizer | None = None
) -> MoTPipelineExecutor:
    """Compose through the public factory, as the HF loading path does."""
    snapshot = _snapshot(path)
    return build_mot_inference_executor(
        _Denoiser(),
        video_tokenizer if video_tokenizer is not None else _VideoTokenizer(),
        _TextTokenizer(),
        snapshot,
        config=_config(snapshot, fixed_step=fixed_step),
    )


def _sample(executor: MoTPipelineExecutor, request: dict[str, Any], **overrides: Any) -> torch.Tensor:
    """Run one single-prompt request and return its latent [1,C,T,h,w]."""
    options = COMMON | request | overrides
    prompts = options.pop("prompts")
    executor.pipeline.net.calls.clear()
    executor.pipeline.video_tokenizer.encode_shapes.clear()
    executor.pipeline.video_tokenizer.encode_inputs.clear()
    (latent,) = executor.generate_latents(prompts, **options)  # [1,C,T,h,w]
    return latent


def _fixed_step(executor: MoTPipelineExecutor) -> dict[str, Any]:
    """The original inference entry's choice for a distilled model (inference.py:3704-3707): its solver, guidance 1.0
    (RF-030 fixed-step explicit choice: the executor no longer selects the solver from the configuration)."""
    return {"sampler": executor.fixed_step_sampler, "guidance": 1.0}


def _forward_count(executor: MoTPipelineExecutor) -> int:
    return len(executor.pipeline.net.calls)


def _encode_shapes(executor: MoTPipelineExecutor) -> list[tuple[int, ...]]:
    return list(executor.pipeline.video_tokenizer.encode_shapes)


def _prefix(frames: int, seed: int = 0) -> torch.Tensor:
    """Deterministic pixel prefix [3,frames,H,W] in [-1,1] with distinct frames."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(3, frames, HEIGHT, WIDTH, generator=generator) * 2.0 - 1.0  # [3,T,H,W]


def _image() -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, 3 * HEIGHT * WIDTH).reshape(3, HEIGHT, WIDTH)  # [3,H,W]


def _record_plans(monkeypatch: pytest.MonkeyPatch, executor: MoTPipelineExecutor) -> list[list[list[int]]]:
    """Capture the per-sample conditioned latent indexes of every sequence plan the executor packs.

    ``_pack`` runs once for the initial noise and again inside every velocity
    forward, so one request records several identical entries.
    """
    recorded: list[list[list[int]]] = []
    original = executor.pipeline._pack

    def recording_pack(plans: list[Any], *args: Any, **kwargs: Any) -> Any:
        recorded.append([list(plan.condition_frame_indexes_vision) for plan in plans])
        return original(plans, *args, **kwargs)

    monkeypatch.setattr(executor.pipeline, "_pack", recording_pack)
    return recorded


def _distinct_plans(recorded: list[list[list[int]]]) -> list[list[list[int]]]:
    """The distinct recorded plan index lists in first-seen order; cleared afterwards."""
    distinct: list[list[list[int]]] = []
    for plans in recorded:
        if plans not in distinct:
            distinct.append(plans)
    assert recorded, "no sequence plan was packed"
    recorded.clear()
    return distinct


@pytest.mark.parametrize("fixed_step", [False, True], ids=["unipc", "fixed_step"])
def test_default_path_is_unchanged_with_and_without_explicit_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_step: bool
) -> None:
    executor = _build_executor(tmp_path, fixed_step=fixed_step)
    plans = _record_plans(monkeypatch, executor)
    image = _image()

    t2i = _sample(executor, T2I_REQUEST)  # [1,C,1,h,w]
    assert _distinct_plans(plans) == [[[]]]
    assert torch.equal(_sample(executor, T2I_REQUEST, condition_frame_indexes_vision=[[]]), t2i)
    assert _distinct_plans(plans) == [[[]]]
    t2v = _sample(executor, T2V_REQUEST)  # [1,C,2,h,w]
    assert torch.equal(_sample(executor, T2V_REQUEST, condition_frame_indexes_vision=[[]]), t2v)
    assert torch.equal(_sample(executor, T2V_REQUEST, conditioning_images=[None]), t2v)
    assert _distinct_plans(plans) == [[[]]]
    assert _encode_shapes(executor) == []

    i2v = _sample(executor, T2V_REQUEST, conditioning_images=[image])  # [1,C,2,h,w]
    assert _encode_shapes(executor) == [(1, 3, 1, HEIGHT, WIDTH)]
    assert _distinct_plans(plans) == [[[0]]]
    explicit = _sample(executor, T2V_REQUEST, conditioning_images=[image], condition_frame_indexes_vision=[[0]])
    assert _encode_shapes(executor) == [(1, 3, 1, HEIGHT, WIDTH)]
    # Implicit and explicit requests build identical sequence plans and latents.
    assert _distinct_plans(plans) == [[[0]]]
    assert torch.equal(explicit, i2v)
    assert not torch.equal(i2v, t2v)

    if not fixed_step:
        # The unconditioned requests still reproduce the sibling test's recorded UniPC latents.
        for latent, reference in ((t2i, REFERENCE_T2I_LATENT), (t2v, REFERENCE_T2V_LATENT)):
            expected = torch.tensor(reference, dtype=torch.float32).reshape(latent.shape)  # [1,C,T,h,w]
            torch.testing.assert_close(latent, expected, rtol=0.0, atol=REFERENCE_ATOL)


def test_two_frame_video_prefix_conditions_latent_frames_0_and_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _build_executor(tmp_path)
    plans = _record_plans(monkeypatch, executor)
    frames = _prefix(5)  # [3,5,H,W]: exactly the pixel prefix of latent frames [0, 1]
    clean = _VideoTokenizer().encode(frames[None])  # [1,2,2,h,w]
    assert tuple(clean.shape) == (1, 2, 2, 2, 2)

    unconditioned = _sample(executor, V2V_REQUEST)  # [1,C,5,h,w]
    assert tuple(unconditioned.shape) == (1, 2, 5, 2, 2)
    assert _distinct_plans(plans) == [[[]]]
    conditioned = _sample(
        executor, V2V_REQUEST, conditioning_images=[frames], condition_frame_indexes_vision=[[0, 1]]
    )  # [1,C,5,h,w]
    assert _encode_shapes(executor) == [(1, 3, 5, HEIGHT, WIDTH)]
    assert _distinct_plans(plans) == [[[0, 1]]]
    assert _forward_count(executor) == 2 * COMMON["num_steps"]
    assert tuple(conditioned.shape) == (1, 2, 5, 2, 2)
    assert torch.isfinite(conditioned).all()

    # The condition mask zeroes the velocity on frames 0 and 1, so UniPC carries the
    # encoded clean frames through every step up to float32 rounding. The fixture
    # denoiser is strictly per token, so conditioning leaves the generated frames 2:
    # byte-identical to plain sampling: the mask touches exactly frames 0 and 1.
    torch.testing.assert_close(conditioned[:, :, :2], clean, rtol=1e-5, atol=2e-6)  # [1,C,2,h,w]
    assert (unconditioned[:, :, :2] - clean).abs().max() > 1e-2
    assert torch.equal(conditioned[:, :, 2:], unconditioned[:, :, 2:])
    # Conditioning only frame 0 (one pixel frame) of the same clip is a different request.
    first_only = _sample(
        executor, V2V_REQUEST, conditioning_images=[frames[:, :1]], condition_frame_indexes_vision=[[0]]
    )  # [1,C,5,h,w]
    assert _encode_shapes(executor) == [(1, 3, 1, HEIGHT, WIDTH)]
    torch.testing.assert_close(first_only[:, :, 0], clean[:, :, 0], rtol=1e-5, atol=2e-6)  # [1,C,h,w]
    assert (first_only[:, :, 1] - clean[:, :, 1]).abs().max() > 1e-2

    # The fixed-step solver re-imposes the clean entries after every step: exact.
    fixed = _build_executor(tmp_path / "fixed", fixed_step=True)
    # The inference entry's explicit distilled choice (RF-030 fixed-step explicit solver): its solver, guidance 1.0.
    choice = _fixed_step(fixed)
    exact = _sample(fixed, V2V_REQUEST, conditioning_images=[frames], condition_frame_indexes_vision=[[0, 1]], **choice)
    assert _encode_shapes(fixed) == [(1, 3, 5, HEIGHT, WIDTH)]
    assert _forward_count(fixed) == len(SUPER_4STEP_T_LIST)  # no CFG on the distilled path
    assert tuple(exact.shape) == (1, 2, 5, 2, 2)
    assert torch.equal(exact[:, :, :2], clean)
    plain = _sample(fixed, V2V_REQUEST, **choice)  # [1,C,5,h,w]
    assert (plain[:, :, :2] - clean).abs().max() > 1e-2
    assert torch.equal(exact[:, :, 2:], plain[:, :, 2:])


def test_short_prefix_is_padded_with_its_last_frame(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    short = _prefix(3)  # [3,3,H,W]
    padded = torch.cat([short, short[:, -1:].expand(-1, 2, -1, -1)], dim=1)  # [3,5,H,W]
    assert torch.equal(padded[:, 2], padded[:, 4])

    from_short = _sample(executor, V2V_REQUEST, conditioning_images=[short], condition_frame_indexes_vision=[[0, 1]])
    assert _encode_shapes(executor) == [(1, 3, 5, HEIGHT, WIDTH)]
    from_padded = _sample(executor, V2V_REQUEST, conditioning_images=[padded], condition_frame_indexes_vision=[[0, 1]])
    assert torch.equal(from_short, from_padded)
    # Latent frame 1 is the repeated frame 2 of the short prefix.
    torch.testing.assert_close(
        from_short[:, :, 1], _VideoTokenizer().encode(padded[None])[:, :, 1], rtol=1e-5, atol=2e-6
    )  # [1,C,h,w]

    # One image conditioning two latent frames is the original "repeat the image" batch.
    image = short[:, 0]  # [3,H,W]
    from_image = _sample(executor, V2V_REQUEST, conditioning_images=[image], condition_frame_indexes_vision=[[0, 1]])
    assert _encode_shapes(executor) == [(1, 3, 5, HEIGHT, WIDTH)]
    repeated = image[:, None].expand(-1, 5, -1, -1)  # [3,5,H,W]
    from_repeated = _sample(
        executor, V2V_REQUEST, conditioning_images=[repeated], condition_frame_indexes_vision=[[0, 1]]
    )
    assert torch.equal(from_image, from_repeated)
    # Different prefixes condition differently.
    assert not torch.equal(from_image, from_short)


def test_resized_prefix_overshooting_the_unit_range_is_encoded_as_is(tmp_path: Path) -> None:
    """The original feeds conditioning pixels exactly as its loader returns them. An antialiased resize of a
    saturated clip leaves elements one float ulp outside ``[-1,1]`` (the Edge v2v source at 480p); the route
    used to reject them with a range guard the original never had."""
    executor = _build_executor(tmp_path)
    clip = torch.zeros(5, 3, 48, 72)  # [T,3,H,W] uint8-valued, saturated left half
    clip[..., :36] = 255.0
    # The loader's arithmetic (``inference/preprocessing/images.py``: ``_resize_and_center_crop`` then
    # ``/127.5 - 1`` in ``_decode_conditioning_video``), written out here so this file keeps importing
    # without torchcodec: aspect-preserving antialiased resize, center crop, normalisation.
    resized = TF.center_crop(TF.resize(clip, [32, 48]), [HEIGHT, WIDTH])  # [T,3,H,W]
    pixels = (resized / 127.5 - 1.0).permute(1, 0, 2, 3)  # [3,5,H,W]
    assert torch.isfinite(pixels).all()
    assert pixels.max() > 1.0 or pixels.min() < -1.0

    latents = _sample(executor, V2V_REQUEST, conditioning_images=[pixels], condition_frame_indexes_vision=[[0, 1]])

    assert _encode_shapes(executor) == [(1, 3, 5, HEIGHT, WIDTH)]
    # The encoder received the pixels exactly as given (no clamp, no cast): a clamp before encode fails here.
    (encoded_input,) = executor.pipeline.video_tokenizer.encode_inputs
    assert torch.equal(encoded_input, pixels[None])
    assert encoded_input.max() > 1.0 or encoded_input.min() < -1.0
    assert torch.isfinite(latents).all()


def test_prefix_errors(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    frames = _prefix(5)  # [3,5,H,W]
    indexes = [[0, 1]]

    with pytest.raises(ValueError, match="conditioning tensor"):
        _sample(executor, V2V_REQUEST, conditioning_images=[None], condition_frame_indexes_vision=[[0]])
    with pytest.raises(ValueError, match="at most"):
        _sample(executor, V2V_REQUEST, conditioning_images=[_prefix(6)], condition_frame_indexes_vision=indexes)
    with pytest.raises(ValueError, match="at most"):
        # The default rule conditions latent frame 0 only, which admits one pixel frame.
        _sample(executor, V2V_REQUEST, conditioning_images=[frames])
    with pytest.raises(ValueError, match="matching lengths"):
        _sample(executor, V2V_REQUEST, conditioning_images=[frames], condition_frame_indexes_vision=[[0, 1], [0]])
    with pytest.raises(ValueError, match=r"shaped \[3,T,H,W\]"):
        _sample(executor, V2V_REQUEST, conditioning_images=[frames[:, :, :16]], condition_frame_indexes_vision=indexes)
    with pytest.raises(ValueError, match=r"shaped \[3,T,H,W\]"):
        _sample(executor, V2V_REQUEST, conditioning_images=[frames[:2]], condition_frame_indexes_vision=indexes)
    with pytest.raises(ValueError, match=r"shaped \[3,T,H,W\]"):
        _sample(executor, V2V_REQUEST, conditioning_images=[frames[None]], condition_frame_indexes_vision=indexes)
    with pytest.raises(ValueError, match=r"shaped \[3,H,W\]"):
        _sample(executor, V2V_REQUEST, conditioning_images=[frames[0]], condition_frame_indexes_vision=indexes)
    with pytest.raises(ValueError, match=r"shaped \[3,H,W\]"):
        _sample(executor, T2V_REQUEST, conditioning_images=[_image()[:, :16]])
    assert _encode_shapes(executor) == []

    non_causal = _build_executor(tmp_path / "non_causal", video_tokenizer=_NonCausalVideoTokenizer())
    with pytest.raises(ValueError, match="requires a causal video tokenizer"):
        _sample(non_causal, V2V_REQUEST, conditioning_images=[frames], condition_frame_indexes_vision=indexes)
    with pytest.raises(ValueError, match="requires a causal video tokenizer"):
        _sample(non_causal, T2V_REQUEST, conditioning_images=[_image()])
    assert _encode_shapes(non_causal) == []

    overshooting = _build_executor(tmp_path / "overshoot", video_tokenizer=_OvershootingVideoTokenizer())
    with pytest.raises(ValueError, match="exactly the conditioned latent frames"):
        _sample(overshooting, V2V_REQUEST, conditioning_images=[frames], condition_frame_indexes_vision=indexes)
    assert _encode_shapes(overshooting) == [(1, 3, 5, HEIGHT, WIDTH)]
