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

"""Radar's own UniPC sampling shift (``rectified_flow_inference_config.shift_radar``) in the raw-batch sampler.

The raw-batch sampler host binds the executor as its own pipeline, as in action_inference_original_test.py.
"""

from types import MethodType, SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.sampling.component_unipc import component_timestep_grids
from cosmos_framework.inference.sampling.diffusion_policy import UniPCSampler
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline as OmniMoTModel

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_NUM_STEPS = 9
_VISION_SHIFT = 5.0


def _velocity(value: torch.Tensor, timestep: float) -> torch.Tensor:  # [N] -> [N]
    """A deterministic stand-in velocity that depends on its own entries and its own timestep only."""
    return 0.2 * value.sin() + timestep / 5000


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_radar: bool = True,
    radar_shift: float | None = None,
    configured_shift_radar: float | None = None,
    scheduler_type: str = "unipc",
    control_guidance: bool = False,
) -> tuple[dict[str, list[torch.Tensor]], list[tuple[float, float | None]], torch.Tensor]:
    """Sample one [camera | radar] item; returns the outputs, the (timestep, radar_timestep) calls and the noise."""
    vision = torch.zeros(1, 2, 2, 1, 2)  # [1,C,T,H,W]
    radar = torch.zeros(1, 1, 2, 1, 3)  # [1,C,T,H,W]
    n_vision = vision.numel()
    generator = torch.Generator().manual_seed(0)
    n_total = n_vision + (radar.numel() if with_radar else 0)
    noise = torch.randn(n_total, generator=generator, dtype=torch.float64)  # [N]
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[vision],
        x0_tokens_radar=[radar] if with_radar else None,
        num_radar_items_per_sample=[1] if with_radar else None,
    )
    plans = [SequencePlan(has_text=True, has_vision=True, has_radar=with_radar)]
    calls: list[tuple[float, float | None]] = []

    def get_velocity(**kwargs: Any) -> list[torch.Tensor]:  # 1 x [N]
        timestep = float(kwargs["timestep"].reshape(-1)[0])
        radar_timestep = kwargs.get("radar_timestep")
        radar_time = None if radar_timestep is None else float(radar_timestep.reshape(-1)[0])
        calls.append((timestep, radar_time))
        (flat,) = kwargs["noise_x"]  # [N]
        parts = [_velocity(flat[:n_vision], timestep)]  # [N_vision]
        if with_radar:
            parts.append(_velocity(flat[n_vision:], timestep if radar_time is None else radar_time))  # [N_radar]
        return [torch.cat(parts)]  # 1 x [N]

    model = cast(
        Any,
        SimpleNamespace(
            parallel_dims=None,
            tensor_kwargs={"device": "cpu"},
            config=SimpleNamespace(
                rectified_flow_inference_config=SimpleNamespace(
                    scheduler_type=scheduler_type, shift_radar=configured_shift_radar
                ),
                rectified_flow_training_config=SimpleNamespace(shift=_VISION_SHIFT),
                sound_gen=False,
            ),
            net=SimpleNamespace(_mixed_precision_runtime=None),
            _maybe_apply_prompt_upsampling=MagicMock(side_effect=lambda batch, **kwargs: batch),
            _prepare_inference_data=MagicMock(
                return_value=(plans, clean, [[1]], [[0]], [noise.clone()], None, None, False)
            ),
            _can_reuse_inference_pack_templates=MagicMock(return_value=False),
            _can_reuse_inference_text_kv=MagicMock(return_value=False),
            _get_velocity=get_velocity,
            _component_offloader=MagicMock(),
        ),
    )
    model.pipeline = model
    monkeypatch.setattr(
        "cosmos_framework.trainer.pipelines.mot.executor._maybe_apply_prompt_upsampling",
        lambda pipeline, *args, **kwargs: pipeline._maybe_apply_prompt_upsampling(*args, **kwargs),
    )
    for name in ("_run_classifier_free_guidance", "_action_inference_schedule", "_radar_inference_schedule"):
        setattr(model, name, MethodType(getattr(MoTPipelineExecutor, name), model))
    model._radar_inference_component_lengths = MoTPipelineExecutor._radar_inference_component_lengths
    result = MoTPipelineExecutor.generate_samples_from_batch(
        model,
        {},
        sampler=UniPCSampler(tensor_kwargs={"device": torch.device("cpu")}),
        seed=[0],
        num_steps=_NUM_STEPS,
        guidance=1.0,
        shift=_VISION_SHIFT,
        radar_shift=radar_shift,
        # Control guidance installs a velocity postprocess hook; a pass-through one stands in for it here.
        velocity_postprocess_builder=(lambda **_: lambda cond_v, noise_x, timestep, scale: cond_v)
        if control_guidance
        else None,
    )
    return result, calls, noise


def _plain_unipc(noise: torch.Tensor, shift: float) -> torch.Tensor:  # [N] -> [N]
    """The pre-existing sampler on one stream alone."""
    sampler = UniPCSampler(tensor_kwargs={"device": torch.device("cpu")})

    def velocity(values: list[torch.Tensor], timestep: torch.Tensor) -> list[torch.Tensor]:
        return [_velocity(value, float(timestep)) for value in values]

    return sampler(velocity, [noise.clone()], num_steps=_NUM_STEPS, shift=shift, seed=[0])[0]


def test_default_leaves_radar_on_the_shared_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    result, calls, noise = _run(monkeypatch)
    assert len(calls) == _NUM_STEPS
    assert all(radar_time is None for _, radar_time in calls)
    # Bit-identical to the pre-existing sampler: every entry on the vision shift.
    expected = _plain_unipc(noise, _VISION_SHIFT)  # [N]
    flat = torch.cat([result["vision"][0].flatten(), result["radar"][0].flatten()])  # [N]
    torch.testing.assert_close(flat, expected, rtol=0, atol=0)


def test_radar_shift_equal_to_vision_shift_is_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    default, _, _ = _run(monkeypatch)
    same, calls, _ = _run(monkeypatch, radar_shift=_VISION_SHIFT)
    assert all(radar_time == timestep for timestep, radar_time in calls)
    for key in ("vision", "radar"):
        torch.testing.assert_close(same[key][0], default[key][0], rtol=0, atol=0)


@pytest.mark.parametrize("radar_shift", [2.0, 0.5, 0.25])
def test_radar_shift_moves_only_the_radar_grid(monkeypatch: pytest.MonkeyPatch, radar_shift: float) -> None:
    default, default_calls, noise = _run(monkeypatch)
    shifted, calls, _ = _run(monkeypatch, radar_shift=radar_shift)
    # Camera: same timesteps, bit-identical output.
    assert [timestep for timestep, _ in calls] == [timestep for timestep, _ in default_calls]
    torch.testing.assert_close(shifted["vision"][0], default["vision"][0], rtol=0, atol=0)
    # Radar: the network sees radar's own grid (the same base steps warped by radar_shift) at every step.
    sampler_cfg = UniPCSampler(tensor_kwargs={"device": torch.device("cpu")}).cfg
    vision_grid, radar_grid = component_timestep_grids(
        sampler_cfg, (_VISION_SHIFT, radar_shift), _NUM_STEPS, torch.device("cpu")
    )  # [num_steps] each
    assert [timestep for timestep, _ in calls] == vision_grid.tolist()
    assert [radar_time for _, radar_time in calls] == radar_grid.tolist()
    assert bool((radar_grid[1:] < vision_grid[1:]).all())
    # ... and it is exactly the pre-existing sampler run on the radar stream alone at radar_shift.
    n_vision = shifted["vision"][0].numel()
    torch.testing.assert_close(
        shifted["radar"][0].flatten(), _plain_unipc(noise[n_vision:], radar_shift), rtol=0, atol=0
    )
    assert not torch.equal(shifted["radar"][0], default["radar"][0])


def test_configured_shift_radar_matches_the_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    by_argument, argument_calls, _ = _run(monkeypatch, radar_shift=0.5)
    by_config, config_calls, _ = _run(monkeypatch, configured_shift_radar=0.5)
    assert config_calls == argument_calls
    for key in ("vision", "radar"):
        torch.testing.assert_close(by_config[key][0], by_argument[key][0], rtol=0, atol=0)


def test_configured_shift_radar_leaves_batches_without_radar_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    configured, calls, noise = _run(monkeypatch, with_radar=False, configured_shift_radar=0.5)
    assert all(radar_time is None for _, radar_time in calls)
    torch.testing.assert_close(configured["vision"][0].flatten(), _plain_unipc(noise, _VISION_SHIFT), rtol=0, atol=0)


def test_configured_shift_radar_keeps_the_shared_grid_under_control_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    # A camera + radar request with control guidance that only inherits the recipe's shift used to raise
    # "Independent radar inference does not support velocity postprocessing"; it samples on the shared grid again.
    default, default_calls, _ = _run(monkeypatch, control_guidance=True)
    configured, calls, _ = _run(monkeypatch, configured_shift_radar=0.162, control_guidance=True)
    assert all(radar_time is None for _, radar_time in calls)
    assert calls == default_calls
    for key in ("vision", "radar"):
        torch.testing.assert_close(configured[key][0], default[key][0], rtol=0, atol=0)


def test_configured_shift_radar_still_applies_without_control_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    _, calls, _ = _run(monkeypatch, configured_shift_radar=0.162)
    assert all(radar_time is not None for _, radar_time in calls)


def test_explicit_radar_shift_with_control_guidance_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    # An explicit value is never dropped silently, even when the configured default would be.
    with pytest.raises(ValueError, match="does not support velocity postprocessing"):
        _run(monkeypatch, radar_shift=0.5, configured_shift_radar=0.162, control_guidance=True)


def test_radar_shift_rejects_unsupported_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="requires radar"):
        _run(monkeypatch, with_radar=False, radar_shift=0.5)
    with pytest.raises(ValueError, match="positive and finite"):
        _run(monkeypatch, radar_shift=0.0)
    with pytest.raises(ValueError, match="requires UniPC"):
        _run(monkeypatch, radar_shift=0.5, scheduler_type="edm")


@pytest.mark.parametrize("radar_timestep", [None, 400.0])
def test_velocity_time_embeds_radar_on_its_own_timestep(radar_timestep: float | None) -> None:
    """The radar tokens carry the radar grid's timestep into the network; the camera keeps the shared one."""
    vision = torch.zeros(1, 2, 2, 1, 2)  # [1,C,T,H,W]
    radar = torch.zeros(1, 1, 2, 1, 3)  # [1,C,T,H,W]

    def _modality(tokens: torch.Tensor, num_noisy: int) -> SimpleNamespace:
        return SimpleNamespace(
            tokens=[tokens],
            timesteps=torch.full((num_noisy,), -1.0),  # [N_noisy]
            condition_mask=[torch.zeros(tokens.shape[2], 1, 1)],  # [T,1,1]
        )

    template = SimpleNamespace(
        vision=_modality(vision, 4),
        lidar=None,
        radar=_modality(radar, 3),
        action=None,
        sound=None,
        uses_single_timestep=True,
    )
    seen: dict[str, torch.Tensor] = {}

    def denoise(net: Any, data_batch_packed: Any, memory: Any = None) -> dict[str, list[torch.Tensor]]:
        seen["vision"] = data_batch_packed.vision.timesteps.clone()  # [N_noisy_vision]
        seen["radar"] = data_batch_packed.radar.timesteps.clone()  # [N_noisy_radar]
        return {
            "preds_vision": [torch.ones_like(data_batch_packed.vision.tokens[0])],
            "preds_radar": [torch.full_like(data_batch_packed.radar.tokens[0], 2.0)],
        }

    model = cast(
        Any,
        SimpleNamespace(
            config=SimpleNamespace(action_gen=False, sound_gen=False),
            tensor_kwargs={},
            denoise=denoise,
        ),
    )
    for name in ("_update_inference_pack_template", "_copy_timestep_to_template"):
        setattr(model, name, MethodType(getattr(OmniMoTModel, name), model))
    velocity = OmniMoTModel._get_velocity(
        model,
        net=None,
        noise_x=[torch.zeros(vision.numel() + radar.numel())],  # 1 x [N]
        timestep=torch.tensor([[700.0]]),  # [1,1]
        radar_timestep=None if radar_timestep is None else torch.tensor([[radar_timestep]]),  # [1,1]
        text_tokens=[[1]],
        sequence_plans=[SequencePlan(has_text=True, has_vision=True, has_radar=True)],
        gen_data_clean=GenerationDataClean(
            batch_size=1,
            is_image_batch=False,
            x0_tokens_vision=[vision],
            x0_tokens_radar=[radar],
            num_radar_items_per_sample=[1],
        ),
        packed_sequence_template=cast(Any, template),
        has_noisy_actions=False,
    )
    torch.testing.assert_close(seen["vision"], torch.full((4,), 700.0))
    torch.testing.assert_close(seen["radar"], torch.full((3,), 700.0 if radar_timestep is None else radar_timestep))
    # Vision and radar carry different timestep values once radar has its own grid, so the network's
    # single-timestep fast path (one embedded row broadcast to every noisy token) must be off; it stays on
    # otherwise (contract in packers.uses_single_timestep).
    assert template.uses_single_timestep is (radar_timestep is None)
    expected = torch.cat([torch.ones(vision.numel()), torch.full((radar.numel(),), 2.0)])  # [N]
    torch.testing.assert_close(velocity[0], expected)


def _flatten_host(clean: GenerationDataClean, plans: list[SequencePlan], packed: Any) -> SimpleNamespace:
    """A host for the real ``_prepare_inference_data`` flattening, with only the packing step stubbed."""
    pipeline = SimpleNamespace(
        prepare_sampling_batch=MagicMock(
            return_value=(
                plans,
                clean,
                clean.num_vision_items_per_sample,
                [[0]] * len(plans),
                [[0]] * len(plans),
                packed,
            )
        ),
        tensor_kwargs_fp32={"dtype": torch.float32, "device": "cpu"},
        config=SimpleNamespace(action_gen=False, sound_gen=False, radar_independent_inference_noise=False),
    )
    return SimpleNamespace(pipeline=pipeline)


def test_radar_component_lengths_match_the_real_flattening() -> None:
    """``_radar_inference_component_lengths`` against the flat state ``_prepare_inference_data`` really builds.

    Samples differ in how many camera / LiDAR / radar items they carry, so the offsets cannot line up by accident.
    Radar is fully conditioned here, which makes the radar slice of the flat noise equal its clean tokens exactly.
    """
    g = torch.Generator().manual_seed(1)
    vision = [
        torch.randn(2, 2, 2, 3, generator=g),
        torch.randn(2, 1, 2, 2, generator=g),
        torch.randn(2, 3, 1, 2, generator=g),
    ]
    lidar = [torch.randn(1, 2, 2, 2, generator=g)]  # sample 0 only
    radar = [
        torch.randn(1, 2, 3, 2, generator=g),
        torch.randn(1, 1, 2, 5, generator=g),
        torch.randn(1, 2, 2, 2, generator=g),
    ]
    clean = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=vision,
        x0_tokens_lidar=lidar,
        x0_tokens_radar=radar,
        num_vision_items_per_sample=[1, 2],
        num_lidar_items_per_sample=[1, 0],
        num_radar_items_per_sample=[1, 2],
    )
    plans = [
        SequencePlan(has_text=True, has_vision=True, has_lidar=True, has_radar=True),
        SequencePlan(has_text=True, has_vision=True, has_radar=True),
    ]

    def _mask(tokens: list[torch.Tensor], value: float) -> list[torch.Tensor]:
        return [torch.full((token.shape[1], 1, 1), value) for token in tokens]  # [T,1,1] each

    packed = SimpleNamespace(
        vision=SimpleNamespace(condition_mask=_mask(vision, 0.0)),
        lidar=SimpleNamespace(condition_mask=_mask(lidar, 0.0)),
        radar=SimpleNamespace(condition_mask=_mask(radar, 1.0)),
        action=None,
        sound=None,
    )
    host = _flatten_host(clean, plans, packed)
    initial_noise = MoTPipelineExecutor._prepare_inference_data(cast(Any, host), {}, [0, 1])[4]  # 2 x [N_i]
    lengths = MoTPipelineExecutor._radar_inference_component_lengths(clean, plans, initial_noise)
    assert len(lengths) == 2
    expected_radar = [torch.cat([radar[0].flatten()]), torch.cat([radar[1].flatten(), radar[2].flatten()])]
    for noise, (before, radar_len, after), radar_flat in zip(initial_noise, lengths, expected_radar, strict=True):
        assert before + radar_len + after == noise.numel()
        assert after == 0  # no action / sound in this batch
        torch.testing.assert_close(noise[before : before + radar_len], radar_flat)
    assert lengths[0][0] == vision[0].numel() + lidar[0].numel()
    assert lengths[1][0] == vision[1].numel() + vision[2].numel()


def test_velocity_rejects_a_radar_timestep_without_radar() -> None:
    vision = torch.zeros(1, 2, 2, 1, 2)  # [1,C,T,H,W]
    template = SimpleNamespace(
        vision=SimpleNamespace(tokens=[vision], timesteps=torch.zeros(4), condition_mask=[torch.zeros(2, 1, 1)]),
        lidar=None,
        radar=None,
        action=None,
        sound=None,
        uses_single_timestep=True,
    )
    model = cast(Any, SimpleNamespace(config=SimpleNamespace(action_gen=False, sound_gen=False), tensor_kwargs={}))
    for name in ("_update_inference_pack_template", "_copy_timestep_to_template"):
        setattr(model, name, MethodType(getattr(OmniMoTModel, name), model))
    with pytest.raises(ValueError, match="requires noisy radar tokens"):
        OmniMoTModel._get_velocity(
            model,
            net=None,
            noise_x=[torch.zeros(vision.numel())],  # 1 x [N]
            timestep=torch.tensor([[700.0]]),  # [1,1]
            radar_timestep=torch.tensor([[400.0]]),  # [1,1]
            text_tokens=[[1]],
            sequence_plans=[SequencePlan(has_text=True, has_vision=True)],
            gen_data_clean=GenerationDataClean(batch_size=1, is_image_batch=False, x0_tokens_vision=[vision]),
            packed_sequence_template=cast(Any, template),
            has_noisy_actions=False,
        )
