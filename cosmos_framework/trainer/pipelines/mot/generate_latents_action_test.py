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

"""CPU regression of the action modes through ``MoTPipelineExecutor.generate_latents`` (RF-032-3 slice B).

Reuses the tiny deterministic composition of ``generate_latents_regression_test.py`` (fake chat tokenizer, fake
causal VAE, recording denoiser) with ``action_gen`` enabled in the published metadata and a denoiser that also
returns ``preds_action``; one action sample per mode runs two solver steps with the legacy batch dict under
``action`` and returns the anchored dict shape with a vision latent of the cropped geometry and, for the
generated-action modes, a ``[T, D_raw]`` action.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.datasets.generator.action.utils.action_processing import ActionProcessingRecord
from cosmos_framework.datasets.generator.action.utils.transforms import build_sequence_plan_from_mode
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    _Denoiser,
    _TextTokenizer,
    _VideoTokenizer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

MODES = ("forward_dynamics", "inverse_dynamics", "wam")
CHUNK, RAW_DIM, MAX_ACTION_DIM, DOMAIN_ID = 4, 10, 64, 7
CLIP_H, CLIP_W, PAD_H, PAD_W = 48, 64, 256, 320


class _ActionTokenizer(_VideoTokenizer):
    """The fake causal VAE with its temporal stride applied, so a full-clip encode has the plan's latent frames."""

    def encode(self, image: torch.Tensor) -> torch.Tensor:  # [1,3,T,H,W] -> [1,2,1+(T-1)//4,H/16,W/16]
        return image[:, :2, ::4, ::16, ::16].clone()


class _ActionDenoiser(_Denoiser):
    """The recording denoiser with an action head: a deterministic function of the packed action tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.action_calls: list[list[tuple[int, ...]]] = []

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
        # Inverse dynamics conditions every vision frame: the packed vision timesteps are then empty.
        timesteps = packed_seq.vision.timesteps.flatten()
        self.calls.append(
            (int(packed_seq.text_ids.shape[0]), float(timesteps[0]) if timesteps.numel() else float("nan"))
        )
        offset = packed_seq.text_ids.sum().float() * 0.001  # []
        out: dict[str, Any] = {
            "preds_vision": [value.squeeze(0) * self.scale + offset for value in packed_seq.vision.tokens]
        }  # [C,T,h,w]
        if packed_seq.action is not None:
            self.action_calls.append([tuple(tokens.shape) for tokens in packed_seq.action.tokens])
            out["preds_action"] = [tokens.float() * self.scale + offset for tokens in packed_seq.action.tokens]  # [T,D]
        return out


def _snapshot(path: Path, **config: Any) -> DiffusersSnapshot:
    return DiffusersSnapshot(
        path,
        {},
        {
            **config,
            "latent_channel": 2,
            "latent_patch_size": 2,
            "video_temporal_causal": False,
            "unified_3d_mrope_reset_spatial_ids": True,
            "unified_3d_mrope_temporal_modality_margin": 15000,
            "enable_fps_modulation": True,
            "base_fps": 24,
            "max_action_dim": MAX_ACTION_DIM,
            "action_gen": True,
        },
        {"z_dim": 2, "scale_factor_spatial": 16, "scale_factor_temporal": 4},
        {},
    )


def _sample_data(mode: str, seed: int = 5, video_key: str = "video") -> dict[str, Any]:
    """A ``get_action_sample_data`` dict: padded uint8 clip, clean action, record, plan from the mode."""
    generator = torch.Generator().manual_seed(seed)
    clip = torch.randint(0, 256, (3, CHUNK + 1, PAD_H, PAD_W), generator=generator, dtype=torch.uint8)
    if mode == "forward_dynamics":
        raw = torch.randn(CHUNK, RAW_DIM, generator=generator)
        action = torch.cat([raw, torch.zeros(CHUNK, MAX_ACTION_DIM - RAW_DIM)], dim=1)
    else:
        action = torch.zeros(CHUNK, MAX_ACTION_DIM)
    plan = build_sequence_plan_from_mode(mode=mode, video_length=CHUNK + 1, action_length=CHUNK, has_text=True)
    return {
        video_key: [[clip]],
        "action": [[action]],
        "raw_action_dim": [torch.tensor(RAW_DIM, dtype=torch.long)],
        "action_processing_record": [ActionProcessingRecord(raw_action_dim=RAW_DIM, action_normalizer=None)],
        "mode": [mode],
        "ai_caption": [{"actions": [{"description": "Pick up the cup."}]}],
        "prompt": ["Pick up the cup"],
        "conditioning_fps": [torch.tensor(4, dtype=torch.long)],
        "image_size": torch.tensor([[PAD_H, PAD_W, CLIP_H, CLIP_W]], dtype=torch.float32),
        "domain_id": [torch.tensor(DOMAIN_ID, dtype=torch.long)],
        "sequence_plan": [plan],
    }


def _options(sample: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    return {
        "seed": [3],
        "height": CLIP_H,
        "width": CLIP_W,
        "num_frames": CHUNK + 1,
        "fps": 4.0,
        "num_steps": 2,
        "guidance": 1.0,
        "shift": 10.0,
        "action": [sample],
        **overrides,
    }


@pytest.mark.parametrize("mode", MODES)
def test_action_sample_returns_the_anchored_dict_with_cropped_vision_and_unpadded_actions(
    tmp_path: Path, mode: str
) -> None:
    executor = build_mot_inference_executor(
        _ActionDenoiser(), _ActionTokenizer(), _TextTokenizer(), _snapshot(tmp_path)
    )
    sample = _sample_data(mode)
    result = executor.generate_latents(["Pick up the cup"], **_options(sample))
    assert isinstance(result, dict)
    (vision,) = result["vision"]
    assert tuple(vision.shape) == (1, 2, 2, CLIP_H // 16, CLIP_W // 16) and vision.dtype == torch.float32
    net = executor.pipeline.net
    # guidance 1.0: one conditional forward per step, each packing the [T, D_model] action block.
    assert len(net.calls) == 2 and net.action_calls == [[(CHUNK, MAX_ACTION_DIM)]] * 2
    # The clean crop of the padded clip (normalize, encode, crop) is re-imposed where the plan conditions.
    clean = (torch.stack([sample["video"][0][0]]).float() / 127.5 - 1.0)[:, :2, ::4, ::16, ::16][
        :, :, :, : CLIP_H // 16, : CLIP_W // 16
    ]
    # Conditioned latent frames pass through the solver's float arithmetic with zero velocity (the tolerance
    # of the prefix-conditioning regression); generated frames move away from the clip's (zero-filled) latent.
    if mode == "inverse_dynamics":
        torch.testing.assert_close(vision, clean, rtol=0.0, atol=1e-6)
        assert set(result) == {"vision", "action"}
    else:
        torch.testing.assert_close(vision[:, :, 0], clean[:, :, 0], rtol=0.0, atol=1e-6)  # [1,C,h,w]
        assert (vision[:, :, 1] - clean[:, :, 1]).abs().max() > 1e-2
    if mode == "forward_dynamics":
        assert set(result) == {"vision"}
        return
    (action,) = result["action"]
    assert tuple(action.shape) == (CHUNK, RAW_DIM) and action.dtype == torch.float32 and action.any()
    # generate decodes the vision only (identity fake decoder) and passes the actions through.
    net.calls.clear()
    decoded = executor.generate(["Pick up the cup"], **_options(sample))
    assert set(decoded) == {"vision", "action"} and torch.equal(decoded["vision"][0], vision)
    assert torch.equal(decoded["action"][0], action)


def test_action_sample_is_deterministic_and_seed_dependent(tmp_path: Path) -> None:
    executor = build_mot_inference_executor(
        _ActionDenoiser(), _ActionTokenizer(), _TextTokenizer(), _snapshot(tmp_path)
    )
    sample = _sample_data("wam")
    first = executor.generate_latents(["Pick up the cup"], **_options(sample))
    second = executor.generate_latents(["Pick up the cup"], **_options(sample))
    other = executor.generate_latents(["Pick up the cup"], **_options(sample, seed=[4]))
    assert torch.equal(first["action"][0], second["action"][0]) and torch.equal(first["vision"][0], second["vision"][0])
    assert not torch.equal(first["action"][0], other["action"][0])
    # A vision-only call on the same executor keeps the list return.
    plain = executor.generate_latents(["Pick up the cup"], **_options(sample, action=None))
    assert isinstance(plain, list) and len(plain) == 1


def test_action_geometry_must_be_the_cropped_content_size(tmp_path: Path) -> None:
    executor = build_mot_inference_executor(
        _ActionDenoiser(), _ActionTokenizer(), _TextTokenizer(), _snapshot(tmp_path)
    )
    with pytest.raises(ValueError, match="cropped action latent has shape"):
        executor.generate_latents(["Pick up the cup"], **_options(_sample_data("wam"), height=PAD_H, width=PAD_W))
    with pytest.raises(ValueError, match="holds 1 samples; the call has 2 prompts"):
        executor.generate_latents(["a", "b"], **_options(_sample_data("wam"), seed=[1, 2]))


# ---- REVIEW-15185 M2 (i): the guided, batched-CFG action path -----------------------------------------------


class _TokenRecordingDenoiser(_ActionDenoiser):
    """A per-sample action denoiser: each sample's prediction depends on its own text ids only, so one doubled
    forward (both guidance branches) equals the two single-branch forwards exactly; it also keeps fp32 copies of
    the packed action tokens of every forward."""

    def __init__(self) -> None:
        super().__init__()
        self.action_tokens: list[list[torch.Tensor]] = []

    def forward(
        self,
        packed_seq: PackedSequence,
        *,
        memory: Any = None,
        video_temporal_causal: bool | None = None,
        correct_cp_gradients: bool = False,
        bounded_cp_output_gather: bool = False,
    ) -> dict[str, Any]:
        assert packed_seq.vision is not None and packed_seq.action is not None
        timesteps = packed_seq.vision.timesteps.flatten()
        self.calls.append(
            (int(packed_seq.text_ids.shape[0]), float(timesteps[0]) if timesteps.numel() else float("nan"))
        )
        # Sample of every text token from the packed-sequence index and the per-sample lengths.
        bounds = torch.tensor(list(itertools.accumulate(packed_seq.sample_lens)))
        sample_of_text = torch.bucketize(packed_seq.text_indexes, bounds, right=True)  # [N_text]
        offsets = torch.zeros(len(packed_seq.sample_lens)).index_add_(0, sample_of_text, packed_seq.text_ids.float())
        offsets = offsets * 0.001  # [S]
        assert len(packed_seq.vision.tokens) == len(packed_seq.action.tokens) == len(packed_seq.sample_lens)
        self.action_calls.append([tuple(tokens.shape) for tokens in packed_seq.action.tokens])
        self.action_tokens.append([tokens.detach().float().clone() for tokens in packed_seq.action.tokens])
        return {
            "preds_vision": [
                value.squeeze(0) * self.scale + offset
                for value, offset in zip(packed_seq.vision.tokens, offsets, strict=True)
            ],  # [C,T,h,w]
            "preds_action": [
                tokens.float() * self.scale + offset
                for tokens, offset in zip(packed_seq.action.tokens, offsets, strict=True)
            ],  # [T,D]
        }


def test_guided_batched_cfg_action_batch_matches_sequential_and_keeps_clean_and_padded_values(
    tmp_path: Path,
) -> None:
    # A mixed batch -- forward_dynamics (every action clean) and inverse_dynamics (every action denoised) -- at
    # guidance 2.0, once with both guidance branches in one doubled forward and once sequentially.
    fd, idm = _sample_data("forward_dynamics", seed=5), _sample_data("inverse_dynamics", seed=6)
    prompts = ["Pick up the cup", "Push the box"]

    def run(use_batched_cfg: bool) -> tuple[dict[str, list[torch.Tensor]], _TokenRecordingDenoiser]:
        net = _TokenRecordingDenoiser()
        executor = build_mot_inference_executor(net, _ActionTokenizer(), _TextTokenizer(), _snapshot(tmp_path))
        options = _options(fd, seed=[3, 4], guidance=2.0, use_batched_cfg=use_batched_cfg, action=[fd, idm])
        result = executor.generate_latents(prompts, **options)
        assert isinstance(result, dict) and set(result) == {"vision", "action"}
        return result, net

    batched, net_batched = run(True)
    sequential, net_sequential = run(False)
    # (a) the doubled forward and the two sequential forwards give bit-identical vision and action results
    #     (catches a swapped conditional / unconditional action half of split_doubled).
    for key in ("vision", "action"):
        assert len(batched[key]) == len(sequential[key]) == 2
        for left, right in zip(batched[key], sequential[key], strict=True):
            assert torch.equal(left, right), key
    # Two steps: batched = one doubled forward per step carrying 2 x 2 action blocks; sequential = two forwards
    # per step carrying the two blocks each.
    assert len(net_batched.calls) == 2 and net_batched.action_calls == [[(CHUNK, MAX_ACTION_DIM)] * 4] * 2
    assert len(net_sequential.calls) == 4 and net_sequential.action_calls == [[(CHUNK, MAX_ACTION_DIM)] * 2] * 4
    # (b) the clean actions of the forward_dynamics sample ride the stream with zero velocity (mask 1 - cond):
    #     the returned unpadded action is the raw input up to the solver's float arithmetic (catches an
    #     inverted velocity mask).
    raw_fd = fd["action"][0][0][:, :RAW_DIM]  # [T, D_raw]
    torch.testing.assert_close(batched["action"][0], raw_fd, rtol=0.0, atol=1e-6)
    assert (batched["action"][1] - idm["action"][0][0][:, :RAW_DIM]).abs().max() > 1e-2  # id: denoised, moved
    # (c) the padded channels (>= raw_action_dim) of every packed action block keep their values across the
    #     steps -- their velocity is zeroed -- while the raw channels of the denoised sample move (catches a
    #     dropped channel zeroing). Doubled forwards carry [fd, id] for both guidance halves.
    first = net_batched.action_tokens[0]
    assert len(first) == 4 and torch.equal(first[0], first[2]) and torch.equal(first[1], first[3])
    for call in net_batched.action_tokens[1:]:
        for block, initial in zip(call, first, strict=True):
            torch.testing.assert_close(block[:, RAW_DIM:], initial[:, RAW_DIM:], rtol=0.0, atol=1e-6)
    assert (net_batched.action_tokens[1][1][:, :RAW_DIM] - first[1][:, :RAW_DIM]).abs().max() > 1e-2
    torch.testing.assert_close(net_batched.action_tokens[1][0][:, :RAW_DIM], first[0][:, :RAW_DIM], rtol=0.0, atol=1e-6)


def test_action_sample_under_a_configured_video_key(tmp_path: Path) -> None:
    # Review note 77388440: the pipeline's configured clip key reaches the action batch. The inference construction
    # (the same MoTPipeline(InferencePipelineConstruction) path production uses) used to skip set_up_data_key, so
    # the attribute the hook reads did not exist; it is now set as in the original constructor.
    from cosmos_framework.inference.loading.mot import _pipeline_config_from_snapshot

    snapshot = _snapshot(tmp_path)
    config = _pipeline_config_from_snapshot(snapshot, dtype=torch.float32)
    config.input_video_key = "custom_video"
    executor = build_mot_inference_executor(
        _ActionDenoiser(), _ActionTokenizer(), _TextTokenizer(), snapshot, config=config
    )
    assert executor.pipeline.input_video_key == "custom_video"
    sample = _sample_data("inverse_dynamics", video_key="custom_video")
    result = executor.generate_latents(["Pick up the cup"], **_options(sample))
    assert isinstance(result, dict) and set(result) == {"vision", "action"}
    assert tuple(result["action"][0].shape) == (CHUNK, RAW_DIM)
    # The default-key pipeline keeps "video" from its config.
    plain = build_mot_inference_executor(
        _ActionDenoiser(), _ActionTokenizer(), _TextTokenizer(), _snapshot(tmp_path / "b")
    )
    assert plain.pipeline.input_video_key == "video"


def test_action_sample_with_content_below_the_stride_keeps_one_latent_row(tmp_path: Path) -> None:
    # Review thread 49e5da96: the route asks the executor for the original latent crop's geometry in pixels, so an
    # 8 x 8 source (one latent row / column at stride 16) runs instead of being rejected as a zero geometry.
    executor = build_mot_inference_executor(
        _ActionDenoiser(), _ActionTokenizer(), _TextTokenizer(), _snapshot(tmp_path)
    )
    sample = _sample_data("wam")
    sample["image_size"] = torch.tensor([[PAD_H, PAD_W, 8, 8]], dtype=torch.float32)
    result = executor.generate_latents(["Pick up the cup"], **_options(sample, height=16, width=16))
    assert isinstance(result, dict) and set(result) == {"vision", "action"}
    (vision,) = result["vision"]
    assert tuple(vision.shape) == (1, 2, 2, 1, 1)


def test_inference_construction_sets_the_data_keys_like_the_original_constructor(tmp_path: Path) -> None:
    # MoTPipeline.__init__'s inference branch returned before set_up_data_key (pipeline.py:211 was training-only),
    # so an inference-constructed pipeline had none of the three data-key attributes the original constructor
    # always set (OmniMoTModel.__init__ step 1). The same constructor path serves production (build_mot_executor_from_hf).
    executor = build_mot_inference_executor(
        _ActionDenoiser(), _ActionTokenizer(), _TextTokenizer(), _snapshot(tmp_path)
    )
    pipeline = executor.pipeline
    assert (pipeline.input_video_key, pipeline.input_image_key, pipeline.input_caption_key) == (
        pipeline.config.input_video_key,
        pipeline.config.input_image_key,
        pipeline.config.input_caption_key,
    )
    assert pipeline.input_video_key == "video"
