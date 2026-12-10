# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit pins of ``sound_generation``: requests, plans, the stream layout, the velocity split / join and the doubled fields."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.runtime.device import arch_invariant_rand
from cosmos_framework.trainer.pipelines.mot import action_generation, sound_generation

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _requests(*indexes: list[int]) -> list[sound_generation.SoundRequest]:
    return sound_generation.sound_requests(
        [{"audio": torch.zeros(2, 16), "condition_frame_indexes_sound": idx} for idx in indexes], count=len(indexes)
    )


def test_sound_plans_add_the_modality_and_keep_the_vision_conditioning() -> None:
    plans = [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0, 1])]
    (plan,) = sound_generation.sound_plans(_requests([0, 1, 2]), plans)
    assert plan.has_sound and plan.condition_frame_indexes_sound == [0, 1, 2]
    assert plan.condition_frame_indexes_vision == [0, 1] and plan.has_vision and plan.has_text
    assert plans[0].has_sound is False  # the request plans are not mutated
    assert sound_generation.sound_plans(None, plans) is plans


def test_requests_are_float32_prefix_checked_and_none_passes_through() -> None:
    (request,) = sound_generation.sound_requests(
        [{"audio": torch.zeros(2, 16, dtype=torch.float64), "condition_frame_indexes_sound": []}], count=1
    )
    assert request.audio.dtype is torch.float32 and request.condition_frame_indexes_sound == ()
    assert sound_generation.sound_requests(None, count=3) is None


def _data(x0_sound: list[torch.Tensor]) -> GenerationDataClean:
    return GenerationDataClean(
        batch_size=len(x0_sound),
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 2, 1, 1, 1) for _ in x0_sound],
        fps_vision=torch.full((len(x0_sound),), 4.0),
        raw_state_sound=[torch.zeros(2, 16) for _ in x0_sound],
        x0_tokens_sound=x0_sound,
        fps_sound=torch.full((len(x0_sound),), 4.0),
    )


def _packed(masks: list[torch.Tensor]) -> SimpleNamespace:
    return SimpleNamespace(sound=SimpleNamespace(condition_mask=masks, tokens=None))


def test_initial_streams_append_the_seeded_blend_after_every_other_part() -> None:
    clean = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    mask = torch.tensor([[1.0], [1.0], [0.0], [0.0]])  # [T,1]: the first two latents are clean
    vision_stream = torch.ones(6)
    streams, specs = sound_generation.initial_streams([vision_stream], _data([clean]), _packed([mask]), seeds=[21])
    (stream,), (spec,) = streams, specs
    assert spec.shape == (2, 4) and spec.offset == 6 and spec.numel == 8 and stream.numel() == 14
    assert torch.equal(stream[:6], vision_stream)
    block = stream[6:].reshape(2, 4)
    expected_noise = arch_invariant_rand((2, 4), torch.float32, "cpu", 21)
    assert torch.equal(block[:, :2], clean[:, :2]) and torch.equal(block[:, 2:], expected_noise[:, 2:])
    # The sound block comes off first and is reshaped to the latent shape.
    rest, states = sound_generation.split_sound_states(streams, specs)
    assert torch.equal(rest[0], vision_stream) and torch.equal(states[0], block)
    assert sound_generation.initial_streams([vision_stream], _data([clean]), _packed([mask]), seeds=[21])[1] == specs
    # Without sound data the streams come back unchanged with None.
    vision_only = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 2, 1, 1, 1)],
        fps_vision=torch.full((1,), 4.0),
    )
    unchanged, none = sound_generation.initial_streams([vision_stream], vision_only, _packed([mask]), seeds=[21])
    assert none is None and len(unchanged) == 1 and torch.equal(unchanged[0], vision_stream)


def test_velocities_are_masked_and_joined_after_the_vision_parts() -> None:
    mask = torch.tensor([[1.0], [0.0], [0.0]])  # [T,1]
    pred = torch.ones(2, 3)
    packed = _packed([mask])
    (velocity,) = sound_generation.sound_velocities({"preds_sound": [pred]}, packed, [torch.zeros(2, 3)])
    assert torch.equal(velocity, torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]))
    # A fully conditioned sound sample yields zeros, no states yield nothing.
    (zeros,) = sound_generation.sound_velocities({"preds_sound": [pred]}, _packed([torch.ones(3, 1)]), [pred])
    assert torch.equal(zeros, torch.zeros(2, 3)) and sound_generation.sound_velocities({}, packed, None) == []
    # join_velocities: [vision items | sound] per sample from a _velocity result with trailing sound entries.
    vision_items = [torch.full((4,), 2.0), torch.full((4,), 3.0)]
    joined = sound_generation.join_velocities(
        vision_items + [velocity], [slice(0, 2)], None, sound_states=[torch.zeros(2, 3)]
    )
    assert len(joined) == 1 and torch.equal(
        joined[0], torch.cat([vision_items[0], vision_items[1], velocity.reshape(-1)])
    )
    plain = sound_generation.join_velocities(vision_items, [slice(0, 2)], None, None)
    reference = action_generation.join_sample_velocities(vision_items, [slice(0, 2)], None)
    assert len(plain) == len(reference) == 1 and torch.equal(plain[0], reference[0])


def test_split_doubled_velocities_keeps_each_half_in_stream_order() -> None:
    vision = [torch.full((1,), float(index)) for index in range(4)]  # 2 items x 2 branches
    sound = [torch.full((2, 1), 10.0), torch.full((2, 1), 20.0)]  # conditional, unconditional
    conditional, unconditional = sound_generation.split_doubled_velocities(
        vision + sound, 2, [torch.zeros(2, 1)], action_generation.split_doubled_streams
    )
    assert [float(value) for value in conditional[:2]] == [0.0, 1.0] and torch.equal(conditional[2], sound[0])
    assert [float(value) for value in unconditional[:2]] == [2.0, 3.0] and torch.equal(unconditional[2], sound[1])


def test_doubled_sound_data_fields_and_generation_result() -> None:
    data = _data([torch.zeros(2, 4), torch.ones(2, 4)])
    doubled = sound_generation.doubled_sound_data_fields(data)
    assert len(doubled["x0_tokens_sound"]) == 4 and len(doubled["raw_state_sound"]) == 4
    assert torch.equal(doubled["fps_sound"], torch.full((4,), 4.0))
    assert sound_generation.doubled_sound_data_fields(GenerationDataClean(batch_size=1, is_image_batch=False)) == {}
    states = [torch.ones(2, 4)]
    anchored = sound_generation.generation_result([torch.zeros(1)], states)
    assert set(anchored) == {"vision", "sound"} and torch.equal(anchored["sound"][0], states[0])
    assert anchored["sound"][0] is not states[0]  # a copy, not the solver's stream view
    with_action = sound_generation.generation_result({"vision": [torch.zeros(1)], "action": [torch.ones(2)]}, states)
    assert set(with_action) == {"vision", "action", "sound"}
    plain = sound_generation.generation_result([torch.zeros(1)], None)
    assert isinstance(plain, list) and len(plain) == 1


def test_extend_fixed_step_conditions_appends_the_sound_parts() -> None:
    # ``:3301-3313``: the fixed-step solver's per-sample condition_reference / condition_mask end with the clean sound
    # latent (fp32, flattened) and the [1, T] sound mask broadcast over the channels, behind the vision (and action) parts.
    clean = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    mask = torch.tensor([[1.0], [1.0], [0.0], [0.0]])  # [T,1]
    data, packed = _data([clean]), _packed([mask])
    vision_stream = torch.ones(6)
    streams, specs = sound_generation.initial_streams([vision_stream], data, packed, seeds=[21])
    options = {"condition_reference": [torch.randn(6)], "condition_mask": [torch.ones(6)]}
    reference, condition = options["condition_reference"][0].clone(), options["condition_mask"][0].clone()
    sound_generation.extend_fixed_step_conditions(options, data, packed, specs, "cpu")
    expected_reference = clean.to(torch.float32).reshape(-1)
    expected_mask = (mask.T * torch.ones(2, 4)).reshape(-1)  # [[1,1,0,0],[1,1,0,0]] flattened
    assert torch.equal(options["condition_reference"][0], torch.cat([reference, expected_reference]))
    assert options["condition_reference"][0].dtype is torch.float32
    assert torch.equal(options["condition_mask"][0], torch.cat([condition, expected_mask]))
    assert options["condition_reference"][0].numel() == streams[0].numel() == specs[0].offset + specs[0].numel
    assert torch.equal(options["condition_reference"][0][specs[0].offset :].reshape(2, 4), clean.to(torch.float32))
    # No specs, or data without sound: the options are left untouched (vision-only fixed-step calls keep their shape).
    untouched = {"condition_reference": [reference], "condition_mask": [condition]}
    sound_generation.extend_fixed_step_conditions(untouched, data, packed, None, "cpu")
    vision_only = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 2, 1, 1, 1)],
        fps_vision=torch.full((1,), 4.0),
    )
    sound_generation.extend_fixed_step_conditions(untouched, vision_only, packed, specs, "cpu")
    assert untouched["condition_reference"][0] is reference and untouched["condition_mask"][0] is condition
    # The packed sequence must carry one sound mask per sample.
    with pytest.raises(ValueError, match="one condition mask per sound sample"):
        sound_generation.extend_fixed_step_conditions(untouched, data, _packed([mask, mask]), specs, "cpu")
