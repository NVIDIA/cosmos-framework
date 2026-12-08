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

"""CPU tests of the executor-side action stream helpers (RF-032-3 slice B).

Each helper is checked against a literal transcription of the original statements it
reproduces (``projects/cosmos3/cosmos3/models/omni_mot_model.py`` @ 356ece542dd, lines cited
at the transcriptions below) on random inputs, plus the behavioural pins the plan asks for:
plan per mode, ``has_noisy_actions`` false for forward dynamics and true for inverse dynamics
and wam, noise that keeps clean steps / zeroes padded channels / applies the valid mask /
is deterministic per seed and equal to the executor's vision RNG call, exact concat/split
round trips over several samples with differing step counts, the velocity mask, unpadded
action extraction (``None`` for forward dynamics), the ``GenerationDataClean`` action fields
and their batched-CFG doubling.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.action.utils.action_processing import ActionProcessingRecord
from cosmos_framework.runtime.device import arch_invariant_rand
from cosmos_framework.trainer.pipelines.mot import sampling_batches
from cosmos_framework.trainer.pipelines.mot.action_generation import (
    ActionBatch,
    ActionStreamSpec,
    action_batch,
    action_condition_reference,
    action_data_fields,
    action_initial_noise,
    action_plan,
    action_stream_spec,
    action_velocities,
    clean_vision_latents,
    concat_streams,
    decode_generated,
    doubled_action_data_fields,
    extend_fixed_step_conditions,
    generation_result,
    has_noisy_actions,
    initial_streams,
    join_sample_velocities,
    mask_action_velocity,
    set_action_tokens,
    split_action_states,
    split_stream,
    with_action_data,
)
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

MODES = ("forward_dynamics", "inverse_dynamics", "wam")
MAX_ACTION_DIM = 8
TENSOR_KWARGS_FP32 = {"device": torch.device("cpu"), "dtype": torch.float32}


# --------------------------------------------------------------------------------------------
# Literal transcriptions of the original statements (the oracles of the fidelity tests)
# --------------------------------------------------------------------------------------------


def _packer_action_condition_mask(plan: SequencePlan, action_split_len: int) -> torch.Tensor:
    """``SequenceBuilder.pack_action_tokens`` (``data/sequence_packing/common/sequence.py:612-619``)."""
    condition_set = {idx for idx in plan.condition_frame_indexes_action if 0 <= idx < action_split_len}
    action_condition_mask = torch.zeros((action_split_len, 1), dtype=torch.float32)  # [T_action,1]
    for frame_idx in condition_set:
        action_condition_mask[frame_idx, 0] = 1.0
    return action_condition_mask


def _packer_has_noisy_tokens(plan: SequencePlan, action_split_len: int) -> bool:
    """``mse_loss_indexes`` of ``pack_action_tokens`` (``sequence.py:612, 647-650``) fed to ``has_noisy_tokens``."""
    condition_set = {idx for idx in plan.condition_frame_indexes_action if 0 <= idx < action_split_len}
    mse_loss_indexes: list[int] = []
    for frame_idx in range(action_split_len):
        if frame_idx in condition_set:
            continue
        mse_loss_indexes.extend([frame_idx])
    return len(mse_loss_indexes) > 0  # modeling_utils.has_noisy_tokens: mse_loss_indexes.numel() > 0


def _legacy_action_noise(
    x0_action: torch.Tensor,
    cond_mask_action: torch.Tensor,
    seed: int,
    raw_action_dim: torch.Tensor | None,
    action_valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """``_prepare_inference_data:2533-2560`` for one sample."""
    pure_noise_action_i = arch_invariant_rand(
        tuple(x0_action.shape), TENSOR_KWARGS_FP32["dtype"], TENSOR_KWARGS_FP32["device"], seed
    )  # [T,action_dim]
    cond_mask_action_fp32 = cond_mask_action.to(**TENSOR_KWARGS_FP32)  # [T,1]
    noise_action_i = (
        cond_mask_action_fp32 * x0_action.to(**TENSOR_KWARGS_FP32) + (1.0 - cond_mask_action_fp32) * pure_noise_action_i
    )  # [T,action_dim]
    if raw_action_dim is not None:
        noise_action_i[:, raw_action_dim:] = 0
    if action_valid_mask is not None:
        valid_mask = action_valid_mask.to(device=noise_action_i.device)
        noise_action_i[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=noise_action_i.dtype))
    return noise_action_i


def _legacy_layout(
    noise_vision_list: list[torch.Tensor],
    x0_tokens_vision: list[torch.Tensor],
    mask_vision_list: list[torch.Tensor],
    noise_action_list: list[torch.Tensor] | None,
    x0_tokens_action: list[torch.Tensor],
    mask_action_list: list[torch.Tensor],
    raw_action_dim: list[torch.Tensor] | None,
    action_valid_mask: list[torch.Tensor | None] | None,
    plans: list[SequencePlan],
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """``_prepare_inference_data:2596-2682`` with one vision item per sample, no lidar, no sound."""
    initial_noise: list[torch.Tensor] = []
    condition_reference: list[torch.Tensor] = []
    condition_mask: list[torch.Tensor] = []
    idx_vision = 0
    idx_action = 0
    for i in range(len(plans)):
        parts = []
        condition_reference_parts = []
        condition_mask_parts = []
        for _ in range(1):
            parts.append(noise_vision_list[idx_vision].reshape(-1))
            x0_vision = x0_tokens_vision[idx_vision]  # [C,T,H,W]
            mask_vision = mask_vision_list[idx_vision].to(dtype=x0_vision.dtype, device=x0_vision.device)  # [T,1,1]
            condition_reference_parts.append(x0_vision.reshape(-1))  # [N_vision]
            condition_mask_parts.append((mask_vision * torch.ones_like(x0_vision)).reshape(-1))  # [N_vision]
            idx_vision += 1
        if noise_action_list is not None and plans[i].has_action:
            parts.append(noise_action_list[idx_action].reshape(-1))
            x0_action = x0_tokens_action[idx_action].to(  # [T,D]
                dtype=noise_action_list[idx_action].dtype, device=noise_action_list[idx_action].device
            )
            if raw_action_dim is not None and raw_action_dim[idx_action] is not None:
                x0_action = x0_action.clone()  # [T,D]
                x0_action[:, raw_action_dim[idx_action] :] = 0  # [T,D]
            if action_valid_mask is not None and action_valid_mask[idx_action] is not None:
                x0_action = x0_action.clone()  # [T,D]
                valid_mask = action_valid_mask[idx_action].to(device=x0_action.device)
                x0_action[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=x0_action.dtype))
            mask_action = mask_action_list[idx_action].to(dtype=x0_action.dtype, device=x0_action.device)  # [T,1]
            condition_reference_parts.append(x0_action.reshape(-1))  # [N_action]
            condition_mask_parts.append((mask_action * torch.ones_like(x0_action)).reshape(-1))  # [N_action]
            idx_action += 1
        initial_noise.append(torch.cat(parts, dim=0))  # [N_tokens_flat]
        condition_reference.append(torch.cat(condition_reference_parts, dim=0))  # [N_tokens_flat]
        condition_mask.append(torch.cat(condition_mask_parts, dim=0))  # [N_tokens_flat]
    return initial_noise, condition_reference, condition_mask


def _legacy_split(
    noise_x: list[torch.Tensor], x0_tokens_vision: list[torch.Tensor], x0_tokens_action: list[torch.Tensor]
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """``_get_velocity:2876-2912`` with one vision item per sample and ``has_noisy_actions=True``."""
    noise_x_vision: list[torch.Tensor] = []
    noise_x_action: list[torch.Tensor] = []
    vision_offset = 0
    idx_action = 0
    for i in range(len(noise_x)):
        offset = 0
        for j in range(1):
            vision_shape = x0_tokens_vision[vision_offset + j].shape
            vision_dim = int(torch.prod(torch.tensor(vision_shape)))
            noise_x_vision.append(noise_x[i][offset : offset + vision_dim].reshape(vision_shape))
            offset += vision_dim
        vision_offset += 1
        action_shape = x0_tokens_action[idx_action].shape
        action_dim = int(torch.prod(torch.tensor(action_shape)))
        noise_x_action.append(noise_x[i][offset : offset + action_dim].reshape(action_shape))  # [T,action_dim]
        offset += action_dim
        idx_action += 1
    return noise_x_vision, noise_x_action


def _legacy_velocity_action(
    pred: torch.Tensor,
    cond_mask: torch.Tensor,
    raw_action_dim: torch.Tensor | None,
    action_valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """``_get_velocity:3051-3066`` for one sample."""
    noisy_mask = 1.0 - cond_mask
    has_noisy_tokens_i = noisy_mask.sum() > 0
    if has_noisy_tokens_i:
        v = pred * noisy_mask.to(dtype=pred.dtype, device=pred.device)  # [T,action_dim]
    else:
        v = torch.zeros_like(pred)  # [T,action_dim]
    if raw_action_dim is not None:
        v[:, raw_action_dim:] = 0
    if action_valid_mask is not None:
        valid_mask = action_valid_mask.to(device=v.device)
        v[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=v.dtype))
    return v


def _legacy_duplicate_gen_data_clean(gd: GenerationDataClean) -> GenerationDataClean:
    """``_duplicate_gen_data_clean:2788-2819``."""

    def _dup(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return torch.cat([value, value], dim=0)
        if isinstance(value, list):
            return value + value
        return value

    kwargs: dict[str, Any] = {}
    for field in dataclasses.fields(gd):
        val = getattr(gd, field.name)
        if field.name == "batch_size":
            kwargs[field.name] = val * 2
        elif field.name == "is_image_batch":
            kwargs[field.name] = val
        else:
            kwargs[field.name] = _dup(val)
    return GenerationDataClean(**kwargs)


# --------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------


def _sample(
    mode: str, *, action_length: int, raw_action_dim: int, vision_shape: tuple[int, ...], seed: int, domain_id: int = 3
) -> dict[str, Any]:
    """One action sample: plan from the mode, padded clean action, clean vision latent, packer masks."""
    generator = torch.Generator().manual_seed(seed)
    plan = action_plan(mode, video_length=action_length + 1, action_length=action_length)
    raw = torch.randn(action_length, raw_action_dim, generator=generator)
    clean_action = torch.cat([raw, torch.zeros(action_length, MAX_ACTION_DIM - raw_action_dim)], dim=1)  # [T,D_model]
    clean_vision = torch.randn(1, *vision_shape, generator=generator)  # [1,C,T,H,W]
    latent_t = vision_shape[1]
    mask_vision = torch.zeros(latent_t, 1, 1)
    for idx in plan.condition_frame_indexes_vision:
        if idx < latent_t:
            mask_vision[idx] = 1.0
    return {
        "plan": plan,
        "clean_action": clean_action,
        "clean_vision": clean_vision,
        "mask_vision": mask_vision,
        "mask_action": _packer_action_condition_mask(plan, action_length),
        "raw_action_dim": raw_action_dim,
        "domain_id": domain_id,
        "seed": seed,
        "record": ActionProcessingRecord(raw_action_dim=raw_action_dim, action_normalizer=None),
    }


def _spec(sample: dict[str, Any]) -> ActionStreamSpec:
    return action_stream_spec(
        sample["plan"],
        clean_action=sample["clean_action"],
        raw_action_dim=sample["raw_action_dim"],
        domain_id=sample["domain_id"],
        vision_numel=sample["clean_vision"].numel(),
    )


# --------------------------------------------------------------------------------------------
# Plans and the noisy-action predicate
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "vision_indexes", "action_indexes"),
    [
        ("forward_dynamics", [0], list(range(16))),
        ("inverse_dynamics", list(range((17 - 1) // 4 + 1)), []),
        ("wam", [0], []),
    ],
)
def test_action_plan_per_mode(mode: str, vision_indexes: list[int], action_indexes: list[int]) -> None:
    plan = action_plan(mode, video_length=17, action_length=16)
    assert plan.has_text and plan.has_vision and plan.has_action
    assert plan.condition_frame_indexes_vision == vision_indexes
    assert plan.condition_frame_indexes_action == action_indexes
    assert plan.action_start_frame_offset == 1
    assert not plan.has_lidar and not plan.has_sound


def test_action_plan_rejects_unknown_modes() -> None:
    with pytest.raises(ValueError, match="Invalid mode"):
        action_plan("policy_free", video_length=5, action_length=4)


@pytest.mark.parametrize(("mode", "expected"), [("forward_dynamics", False), ("inverse_dynamics", True), ("wam", True)])
def test_has_noisy_actions_per_mode_matches_the_packer_predicate(mode: str, expected: bool) -> None:
    for action_length in (1, 4, 16, 60):
        plan = action_plan(mode, video_length=action_length + 1, action_length=action_length)
        assert has_noisy_actions([plan], [action_length]) is expected
        assert has_noisy_actions([plan, plan], [action_length, action_length]) is expected
        assert _packer_has_noisy_tokens(plan, action_length) is expected
        spec = action_stream_spec(
            plan,
            clean_action=torch.zeros(action_length, MAX_ACTION_DIM),
            raw_action_dim=3,
            domain_id=0,
            vision_numel=10,
        )
        assert spec.has_noisy_actions is expected


def test_has_noisy_actions_follows_the_packer_on_edge_indexes() -> None:
    # Condition indexes outside range(T) are ignored, exactly as pack_action_tokens filters them.
    fully_clean_with_overflow = SequencePlan(
        has_text=True, has_action=True, condition_frame_indexes_action=[0, 1, 2, 7]
    )
    assert has_noisy_actions([fully_clean_with_overflow], [3]) is False
    assert _packer_has_noisy_tokens(fully_clean_with_overflow, 3) is False
    one_noisy = SequencePlan(has_text=True, has_action=True, condition_frame_indexes_action=[0, 2, -1])
    assert has_noisy_actions([one_noisy], [3]) is True
    assert _packer_has_noisy_tokens(one_noisy, 3) is True
    # Plans without actions never contribute; a mixed batch is noisy when any sample is.
    vision_only = SequencePlan(has_text=True, has_vision=True)
    assert has_noisy_actions([vision_only], [4]) is False
    assert has_noisy_actions([vision_only, one_noisy], [4, 3]) is True
    with pytest.raises(ValueError):
        has_noisy_actions([one_noisy], [])


# --------------------------------------------------------------------------------------------
# Stream spec
# --------------------------------------------------------------------------------------------


def test_action_stream_spec_describes_the_block_layout() -> None:
    sample = _sample("wam", action_length=6, raw_action_dim=5, vision_shape=(4, 2, 3, 3), seed=1, domain_id=11)
    spec = _spec(sample)
    assert spec == ActionStreamSpec(
        action_length=6,
        model_action_dim=MAX_ACTION_DIM,
        raw_action_dim=5,
        domain_id=11,
        condition_frame_indexes_action=(),
        action_start_frame_offset=1,
        vision_numel=4 * 2 * 3 * 3,
    )
    assert spec.shape == (6, MAX_ACTION_DIM)
    assert spec.numel == 6 * MAX_ACTION_DIM
    assert spec.offset == sample["clean_vision"].numel()
    assert spec.has_noisy_actions
    fd = _sample("forward_dynamics", action_length=6, raw_action_dim=5, vision_shape=(4, 2, 3, 3), seed=1)
    assert _spec(fd).condition_frame_indexes_action == tuple(range(6))
    assert not _spec(fd).has_noisy_actions
    # Tensor-valued raw_action_dim / domain_id (the original batch carried 0-d long tensors) are accepted.
    tensor_spec = action_stream_spec(
        sample["plan"],
        clean_action=sample["clean_action"],
        raw_action_dim=torch.tensor(5, dtype=torch.long),
        domain_id=torch.tensor(11, dtype=torch.long),
        vision_numel=spec.vision_numel,
    )
    assert tensor_spec == spec


def test_action_stream_spec_validates_its_inputs() -> None:
    plan = action_plan("wam", video_length=5, action_length=4)
    clean = torch.zeros(4, MAX_ACTION_DIM)
    with pytest.raises(ValueError, match="has_action"):
        action_stream_spec(
            SequencePlan(has_text=True, has_vision=True),
            clean_action=clean,
            raw_action_dim=2,
            domain_id=0,
            vision_numel=1,
        )
    with pytest.raises(ValueError, match=r"\[T, D_model\]"):
        action_stream_spec(plan, clean_action=clean.reshape(-1), raw_action_dim=2, domain_id=0, vision_numel=1)
    with pytest.raises(ValueError, match="raw_action_dim"):
        action_stream_spec(plan, clean_action=clean, raw_action_dim=MAX_ACTION_DIM + 1, domain_id=0, vision_numel=1)
    with pytest.raises(ValueError, match="raw_action_dim"):
        action_stream_spec(plan, clean_action=clean, raw_action_dim=0, domain_id=0, vision_numel=1)


# --------------------------------------------------------------------------------------------
# Initial noise and the fixed-step condition parts
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("with_valid_mask", [False, True])
def test_action_initial_noise_matches_the_original_statements(mode: str, with_valid_mask: bool) -> None:
    sample = _sample(mode, action_length=6, raw_action_dim=5, vision_shape=(4, 2, 3, 3), seed=7)
    valid_mask = torch.tensor([1, 0, 1, 1, 0], dtype=torch.bool) if with_valid_mask else None
    raw_dim_tensor = torch.tensor(sample["raw_action_dim"], dtype=torch.long)
    noise = action_initial_noise(
        sample["clean_action"],
        sample["mask_action"],
        seed=sample["seed"],
        device="cpu",
        raw_action_dim=sample["raw_action_dim"],
        action_valid_mask=valid_mask,
    )
    expected = _legacy_action_noise(
        sample["clean_action"], sample["mask_action"], sample["seed"], raw_dim_tensor, valid_mask
    )
    assert noise.dtype == torch.float32 and noise.shape == sample["clean_action"].shape
    assert torch.equal(noise, expected)
    # Clean steps keep the clean action, padded channels are zero, the valid mask zeroes its slots.
    clean_steps = sample["mask_action"][:, 0].bool()
    assert torch.equal(noise[clean_steps], expected[clean_steps])
    assert torch.equal(noise[:, sample["raw_action_dim"] :], torch.zeros(6, MAX_ACTION_DIM - sample["raw_action_dim"]))
    if with_valid_mask:
        assert torch.equal(noise[:, : valid_mask.numel()][:, ~valid_mask], torch.zeros(6, int((~valid_mask).sum())))
    if mode == "forward_dynamics":
        # Every step is conditioning: the state is the (masked) clean action, no noise enters.
        reference = sample["clean_action"].clone()
        if with_valid_mask:
            reference[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=reference.dtype))
        assert torch.equal(noise, reference)
    else:
        # Noisy steps hold exactly the executor's vision RNG draw for this seed on the live channels.
        vision_rng = arch_invariant_rand(tuple(sample["clean_action"].shape), torch.float32, "cpu", sample["seed"])
        live = torch.ones(MAX_ACTION_DIM, dtype=torch.bool)
        live[sample["raw_action_dim"] :] = False
        if with_valid_mask:
            live[: valid_mask.numel()] &= valid_mask
        assert torch.equal(noise[~clean_steps][:, live], vision_rng[~clean_steps][:, live])


def test_action_initial_noise_is_deterministic_per_seed_and_tensor_dims_are_accepted() -> None:
    sample = _sample("wam", action_length=5, raw_action_dim=4, vision_shape=(4, 2, 2, 2), seed=3)
    kwargs = {"device": "cpu", "raw_action_dim": torch.tensor(4, dtype=torch.long)}
    first = action_initial_noise(sample["clean_action"], sample["mask_action"], seed=3, **kwargs)
    again = action_initial_noise(sample["clean_action"], sample["mask_action"], seed=3, **kwargs)
    other = action_initial_noise(sample["clean_action"], sample["mask_action"], seed=4, **kwargs)
    assert torch.equal(first, again)
    assert not torch.equal(first, other)
    # raw_action_dim=None leaves every channel noisy (the original's `is not None` guard).
    unpadded = action_initial_noise(
        sample["clean_action"], sample["mask_action"], seed=3, device="cpu", raw_action_dim=None
    )
    assert torch.equal(unpadded, arch_invariant_rand((5, MAX_ACTION_DIM), torch.float32, "cpu", 3))


@pytest.mark.parametrize("mode", MODES)
def test_action_condition_reference_matches_the_original_layout(mode: str) -> None:
    sample = _sample(mode, action_length=4, raw_action_dim=3, vision_shape=(4, 2, 2, 2), seed=5)
    valid_mask = torch.tensor([1, 1, 0], dtype=torch.bool)
    for mask in (None, valid_mask):
        reference, flat_mask = action_condition_reference(
            sample["clean_action"],
            sample["mask_action"],
            device="cpu",
            raw_action_dim=sample["raw_action_dim"],
            action_valid_mask=mask,
        )
        noise = action_initial_noise(
            sample["clean_action"], sample["mask_action"], seed=5, device="cpu", raw_action_dim=sample["raw_action_dim"]
        )
        _, expected_reference, expected_mask = _legacy_layout(
            [torch.zeros_like(sample["clean_vision"])],
            [sample["clean_vision"]],
            [sample["mask_vision"]],
            [noise],
            [sample["clean_action"]],
            [sample["mask_action"]],
            [torch.tensor(sample["raw_action_dim"], dtype=torch.long)],
            [mask],
            [sample["plan"]],
        )
        offset = sample["clean_vision"].numel()
        assert torch.equal(reference, expected_reference[0][offset:])
        assert torch.equal(flat_mask, expected_mask[0][offset:])
        assert reference.shape == flat_mask.shape == (4 * MAX_ACTION_DIM,)
        # The clean action itself is untouched (the original cloned before zeroing).
        assert torch.equal(sample["clean_action"][:, : sample["raw_action_dim"]], sample["clean_action"][:, :3])


# --------------------------------------------------------------------------------------------
# Flat stream layout: concat / split round trip against the original statements
# --------------------------------------------------------------------------------------------


def _batch(mode: str) -> list[dict[str, Any]]:
    """Three samples with differing step counts and vision sizes."""
    return [
        _sample(mode, action_length=4, raw_action_dim=3, vision_shape=(4, 2, 2, 2), seed=11, domain_id=1),
        _sample(mode, action_length=7, raw_action_dim=6, vision_shape=(4, 3, 2, 3), seed=12, domain_id=2),
        _sample(mode, action_length=2, raw_action_dim=MAX_ACTION_DIM, vision_shape=(4, 1, 1, 2), seed=13, domain_id=3),
    ]


@pytest.mark.parametrize("mode", ("inverse_dynamics", "wam"))
def test_streams_match_the_original_layout_and_round_trip(mode: str) -> None:
    batch = _batch(mode)
    plans = [sample["plan"] for sample in batch]
    assert has_noisy_actions(plans, [sample["clean_action"].shape[0] for sample in batch])
    vision_noise = [
        sample["mask_vision"] * sample["clean_vision"]
        + (1.0 - sample["mask_vision"])
        * arch_invariant_rand(tuple(sample["clean_vision"].shape), torch.float32, "cpu", sample["seed"])
        for sample in batch
    ]
    action_noise = [
        action_initial_noise(
            sample["clean_action"],
            sample["mask_action"],
            seed=sample["seed"],
            device="cpu",
            raw_action_dim=sample["raw_action_dim"],
        )
        for sample in batch
    ]
    streams = [concat_streams(v.reshape(-1), a) for v, a in zip(vision_noise, action_noise, strict=True)]
    expected_streams, _, _ = _legacy_layout(
        vision_noise,
        [sample["clean_vision"] for sample in batch],
        [sample["mask_vision"] for sample in batch],
        action_noise,
        [sample["clean_action"] for sample in batch],
        [sample["mask_action"] for sample in batch],
        [torch.tensor(sample["raw_action_dim"], dtype=torch.long) for sample in batch],
        None,
        plans,
    )
    for stream, expected in zip(streams, expected_streams, strict=True):
        assert torch.equal(stream, expected)
    specs = [_spec(sample) for sample in batch]
    legacy_vision, legacy_action = _legacy_split(
        streams, [sample["clean_vision"] for sample in batch], [sample["clean_action"] for sample in batch]
    )
    for stream, spec, v, a, lv, la in zip(
        streams, specs, vision_noise, action_noise, legacy_vision, legacy_action, strict=True
    ):
        vision_part, action_part = split_stream(stream, spec)
        assert torch.equal(vision_part, v.reshape(-1))
        assert torch.equal(action_part, a)
        assert torch.equal(vision_part.reshape(lv.shape), lv)
        assert torch.equal(action_part, la)
        assert action_part.shape == spec.shape
        # Round trip is exact.
        assert torch.equal(concat_streams(vision_part, action_part), stream)


def test_split_stream_rejects_a_stream_of_the_wrong_length() -> None:
    sample = _sample("wam", action_length=3, raw_action_dim=2, vision_shape=(4, 1, 2, 2), seed=1)
    spec = _spec(sample)
    with pytest.raises(ValueError, match="lays out"):
        split_stream(torch.zeros(spec.offset + spec.numel + 1), spec)
    with pytest.raises(ValueError, match="lays out"):
        split_stream(torch.zeros(spec.offset), spec)


# --------------------------------------------------------------------------------------------
# Velocity mask
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("with_valid_mask", [False, True])
def test_mask_action_velocity_matches_the_original_statements(mode: str, with_valid_mask: bool) -> None:
    sample = _sample(mode, action_length=5, raw_action_dim=4, vision_shape=(4, 1, 2, 2), seed=21)
    pred = torch.randn(5, MAX_ACTION_DIM, generator=torch.Generator().manual_seed(99))
    valid_mask = torch.tensor([1, 0, 1, 1], dtype=torch.bool) if with_valid_mask else None
    raw_dim = torch.tensor(sample["raw_action_dim"], dtype=torch.long)
    velocity = mask_action_velocity(
        pred, sample["mask_action"], raw_action_dim=sample["raw_action_dim"], action_valid_mask=valid_mask
    )
    expected = _legacy_velocity_action(pred, sample["mask_action"], raw_dim, valid_mask)
    assert torch.equal(velocity, expected)
    clean_steps = sample["mask_action"][:, 0].bool()
    assert torch.equal(velocity[clean_steps], torch.zeros(int(clean_steps.sum()), MAX_ACTION_DIM))
    assert torch.equal(velocity[:, 4:], torch.zeros(5, MAX_ACTION_DIM - 4))
    if mode == "forward_dynamics":
        assert torch.equal(velocity, torch.zeros_like(pred))
    else:
        live = torch.ones(MAX_ACTION_DIM, dtype=torch.bool)
        live[4:] = False
        if with_valid_mask:
            live[:4] &= valid_mask
        assert torch.equal(velocity[~clean_steps][:, live], pred[~clean_steps][:, live])
    # The prediction is not modified in place.
    assert torch.equal(pred, torch.randn(5, MAX_ACTION_DIM, generator=torch.Generator().manual_seed(99)))


def test_mask_action_velocity_without_padding_information_keeps_every_channel() -> None:
    plan = action_plan("wam", video_length=4, action_length=3)
    pred = torch.ones(3, MAX_ACTION_DIM)
    velocity = mask_action_velocity(pred, _packer_action_condition_mask(plan, 3), raw_action_dim=None)
    assert torch.equal(velocity, pred)


# --------------------------------------------------------------------------------------------
# Result extraction
# --------------------------------------------------------------------------------------------


def _data(batch: list[dict[str, Any]], *, valid_masks: list[torch.Tensor | None] | None = None) -> GenerationDataClean:
    fps_vision = torch.full((len(batch),), 10.0, dtype=torch.bfloat16)
    fields = action_data_fields(
        [
            sample["clean_action"].to(torch.float64) for sample in batch
        ],  # a non-fp32 input must be cast like the original
        [sample["domain_id"] for sample in batch],
        [sample["raw_action_dim"] for sample in batch],
        fps_vision,
        device="cpu",
        action_valid_masks=valid_masks,
    )
    assert set(fields) == {"x0_tokens_action", "fps_action", "action_domain_id", "raw_action_dim", "action_valid_mask"}
    return GenerationDataClean(
        batch_size=len(batch),
        is_image_batch=False,
        x0_tokens_vision=[sample["clean_vision"] for sample in batch],
        fps_vision=fps_vision,
        **fields,
    )


def test_action_data_fields_build_the_original_dense_lists() -> None:
    batch = _batch("wam")
    data = _data(batch)
    assert data.fps_action is data.fps_vision
    assert [tuple(x.shape) for x in data.x0_tokens_action] == [tuple(s["clean_action"].shape) for s in batch]
    for x, sample in zip(data.x0_tokens_action, batch, strict=True):
        assert x.dtype == torch.float32 and torch.equal(x, sample["clean_action"])
    for domain, sample in zip(data.action_domain_id, batch, strict=True):
        assert domain.dtype == torch.long and domain.ndim == 0 and int(domain) == sample["domain_id"]
    for raw_dim, sample in zip(data.raw_action_dim, batch, strict=True):
        assert raw_dim.dtype == torch.long and raw_dim.ndim == 0 and int(raw_dim) == sample["raw_action_dim"]
    assert data.action_valid_mask is None
    # The raw_action_dim tensors index like the original (noise[:, raw_action_dim:] = 0).
    probe = torch.ones(2, MAX_ACTION_DIM)
    probe[:, data.raw_action_dim[0] :] = 0
    assert int(probe.sum()) == 2 * batch[0]["raw_action_dim"]
    # Tensor-valued domain ids (the original batch's 0-d long tensors) are accepted as well.
    tensor_fields = action_data_fields(
        [s["clean_action"] for s in batch],
        [torch.tensor(s["domain_id"], dtype=torch.long) for s in batch],
        [s["raw_action_dim"] for s in batch],
        data.fps_vision,
        device="cpu",
    )
    assert [int(d) for d in tensor_fields["action_domain_id"]] == [s["domain_id"] for s in batch]
    masks = [torch.tensor([1, 0, 1], dtype=torch.bool), None, torch.ones(MAX_ACTION_DIM, dtype=torch.bool)]
    assert _data(batch, valid_masks=masks).action_valid_mask == masks


def test_action_data_fields_require_one_entry_per_sample() -> None:
    batch = _batch("wam")
    actions = [s["clean_action"] for s in batch]
    fps = torch.full((3,), 10.0)
    with pytest.raises(ValueError, match="domain_ids"):
        action_data_fields(actions, [1, 2], [3, 6, 8], fps, device="cpu")
    with pytest.raises(ValueError, match="raw_action_dims"):
        action_data_fields(actions, [1, 2, 3], [3, 6], fps, device="cpu")
    with pytest.raises(ValueError, match="action_valid_masks"):
        action_data_fields(actions, [1, 2, 3], [3, 6, 8], fps, device="cpu", action_valid_masks=[None])
    with pytest.raises(ValueError, match="clean action"):
        action_data_fields([], [], [], fps, device="cpu")


def test_doubled_action_data_fields_match_the_original_duplication() -> None:
    batch = _batch("inverse_dynamics")
    masks = [torch.tensor([1, 0, 1], dtype=torch.bool), None, None]
    data = _data(batch, valid_masks=masks)
    doubled = doubled_action_data_fields(data)
    expected = _legacy_duplicate_gen_data_clean(data)
    assert set(doubled) == {"x0_tokens_action", "fps_action", "action_domain_id", "raw_action_dim", "action_valid_mask"}
    assert doubled["x0_tokens_action"] == expected.x0_tokens_action  # list identity of the reused tensors
    assert len(doubled["x0_tokens_action"]) == 2 * len(batch)
    assert doubled["x0_tokens_action"][0] is data.x0_tokens_action[0]
    assert doubled["x0_tokens_action"][len(batch)] is data.x0_tokens_action[0]
    assert torch.equal(doubled["fps_action"], expected.fps_action)
    assert doubled["fps_action"].shape == (2 * len(batch),)
    assert doubled["action_domain_id"] == expected.action_domain_id
    assert doubled["raw_action_dim"] == expected.raw_action_dim
    assert doubled["action_valid_mask"] == expected.action_valid_mask
    # The doubled fields compose into the doubled GenerationDataClean the batched-CFG forward packs.
    composed = GenerationDataClean(
        batch_size=2 * data.batch_size,
        is_image_batch=data.is_image_batch,
        x0_tokens_vision=data.x0_tokens_vision + data.x0_tokens_vision,
        fps_vision=torch.cat([data.fps_vision, data.fps_vision]),
        **doubled,
    )
    for name in ("x0_tokens_action", "action_domain_id", "raw_action_dim", "action_valid_mask"):
        assert getattr(composed, name) == getattr(expected, name)
    assert torch.equal(composed.fps_action, expected.fps_action)
    # Absent action fields stay None.
    vision_only = GenerationDataClean(batch_size=1, is_image_batch=True, x0_tokens_vision=[torch.zeros(1, 4, 1, 2, 2)])
    assert doubled_action_data_fields(vision_only) == dict.fromkeys(doubled)


# --------------------------------------------------------------------------------------------
# Hook-side helpers (the calls the executor / pipeline hooks make)
# --------------------------------------------------------------------------------------------

CLIP_H, CLIP_W, PAD_H, PAD_W, SPATIAL = 48, 64, 256, 320, 16


class _CausalTokenizer:
    """Stride-16 / 4x causal fake VAE: two latent channels, one latent frame per four pixel frames."""

    latent_ch = 2
    spatial_compression_factor = SPATIAL
    temporal_compression_factor = 4
    is_causal = True

    def __init__(self) -> None:
        self.encoded_frames: list[int] = []

    def get_latent_num_frames(self, count: int) -> int:
        return 1 + (count - 1) // 4

    def get_pixel_num_frames(self, count: int) -> int:
        return (count - 1) * 4 + 1

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:  # [1,3,T,H,W] -> [1,2,T_latent,H/16,W/16]
        self.encoded_frames.append(int(pixels.shape[2]))
        return pixels[:, :2, ::4, ::SPATIAL, ::SPATIAL].clone()

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return latent * 2.0


def _fake_pipeline(tokenizer: _CausalTokenizer) -> SimpleNamespace:
    """What ``clean_vision_latents`` reads of a ``MoTPipeline``: the tokenizer, the device and the real crop method."""
    owner = SimpleNamespace(tokenizer_vision_gen=tokenizer)
    return SimpleNamespace(
        video_tokenizer=tokenizer,
        device=torch.device("cpu"),
        _remove_padding_from_latent=lambda latents, sizes: MoTPipeline._remove_padding_from_latent(
            owner, latents, sizes
        ),
    )


def _padded_clip(num_frames: int, seed: int) -> torch.Tensor:  # uint8 [3,T,PAD_H,PAD_W]
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (3, num_frames, PAD_H, PAD_W), generator=generator, dtype=torch.uint8)


def _legacy_sample_data(mode: str, *, chunk: int, raw_action_dim: int, domain_id: int, seed: int, batch_size: int = 1):
    """A ``get_action_sample_data`` dict (packages/cosmos3/cosmos3/action.py:171-182) of ``batch_size`` replicas."""
    generator = torch.Generator().manual_seed(seed)
    plan = action_plan(mode, video_length=chunk + 1, action_length=chunk)
    if mode == "forward_dynamics":
        raw = torch.randn(chunk, raw_action_dim, generator=generator)
        action = torch.cat([raw, torch.zeros(chunk, MAX_ACTION_DIM - raw_action_dim)], dim=1)
    else:
        action = torch.zeros(chunk, MAX_ACTION_DIM)
    record = ActionProcessingRecord(raw_action_dim=raw_action_dim, action_normalizer=None)
    return {
        "video": [[_padded_clip(chunk + 1, seed)]] * batch_size,
        "action": [[action]] * batch_size,
        "raw_action_dim": [torch.tensor(raw_action_dim, dtype=torch.long)] * batch_size,
        "action_processing_record": [record] * batch_size,
        "mode": [mode] * batch_size,
        "ai_caption": [{"actions": [{"description": "Pick up the cup."}]}] * batch_size,
        "prompt": ["Pick up the cup"] * batch_size,
        "conditioning_fps": [torch.tensor(4, dtype=torch.long)] * batch_size,
        "image_size": torch.tensor([[PAD_H, PAD_W, CLIP_H, CLIP_W]], dtype=torch.float32),
        "domain_id": [torch.tensor(domain_id, dtype=torch.long)] * batch_size,
        "sequence_plan": [plan] * batch_size,
    }


def _legacy_clean_latent(tokenizer: _CausalTokenizer, clip: torch.Tensor, plan: SequencePlan) -> torch.Tensor:
    """``get_data_and_condition`` for one action sample, transcribed: normalize (:4880-4884), prefix encode
    (:4396-4462, inference passes the plan's indexes :2435-2439), crop (:4624-4626 -> :3122-3170)."""
    state = torch.stack([clip]).to(**TENSOR_KWARGS_FP32) / 127.5 - 1.0  # [1,C,T,H,W]
    num_pixel_frames = int(state.shape[2])
    num_latent_frames = tokenizer.get_latent_num_frames(num_pixel_frames)
    valid_condition = [idx for idx in plan.condition_frame_indexes_vision if 0 <= idx < num_latent_frames]
    needed_latent_frames = max(valid_condition) + 1
    needed_pixel_frames = tokenizer.get_pixel_num_frames(needed_latent_frames)
    if needed_pixel_frames == num_pixel_frames:
        latent = tokenizer.encode(state).contiguous().float()
    else:
        prefix_latent = tokenizer.encode(state.narrow(2, 0, needed_pixel_frames)).contiguous().float()
        full_shape = list(prefix_latent.shape)
        full_shape[2] = num_latent_frames
        latent = prefix_latent.new_zeros(full_shape)
        latent.narrow(2, 0, prefix_latent.shape[2]).copy_(prefix_latent)
    orig_h_latent = max(CLIP_H // SPATIAL, 1)
    orig_w_latent = max(CLIP_W // SPATIAL, 1)
    return latent[:, :, :, :orig_h_latent, :orig_w_latent].contiguous()


def test_per_step_domains_survive_action_batch_and_stream_layout() -> None:
    sample = _legacy_sample_data("forward_dynamics", chunk=4, raw_action_dim=3, domain_id=7, seed=1)
    domains = torch.tensor([7, 7, 2, 2])
    sample["domain_id"] = [domains]
    batch = ActionBatch.from_sample_data([sample], input_video_key="video")
    spec = action_stream_spec(
        batch.plans[0], clean_action=batch.actions[0], raw_action_dim=3, domain_id=batch.domain_ids[0], vision_numel=8
    )
    torch.testing.assert_close(spec.domain_id, domains)


def test_action_batch_from_sample_data_flattens_the_legacy_dicts() -> None:
    dicts = [
        _legacy_sample_data("forward_dynamics", chunk=4, raw_action_dim=3, domain_id=7, seed=1, batch_size=2),
        _legacy_sample_data("wam", chunk=6, raw_action_dim=5, domain_id=2, seed=2),
    ]
    batch = ActionBatch.from_sample_data(dicts, count=3, input_video_key="video")
    assert len(batch) == 3
    assert batch.modes == ("forward_dynamics", "forward_dynamics", "wam")
    assert batch.raw_action_dims == (3, 3, 5) and batch.domain_ids == (7, 7, 2)
    assert batch.action_lengths == [4, 4, 6]
    assert [tuple(video.shape) for video in batch.videos] == [(3, 5, PAD_H, PAD_W)] * 2 + [(3, 7, PAD_H, PAD_W)]
    assert all(size.tolist() == [PAD_H, PAD_W, CLIP_H, CLIP_W] for size in batch.image_sizes)
    assert batch.plans[0] is dicts[0]["sequence_plan"][0] and batch.plans[2] is dicts[1]["sequence_plan"][0]
    assert batch.records[0].raw_action_dim == 3 and batch.records[2].raw_action_dim == 5
    assert torch.equal(batch.actions[2], torch.zeros(6, MAX_ACTION_DIM))
    # The batch-level has_noisy_actions: a mixed batch denoises (the original appended every sample's block then).
    assert batch.noisy
    assert not ActionBatch.from_sample_data(dicts[:1], input_video_key="video").noisy
    assert ActionBatch.from_sample_data(dicts[1:], input_video_key="video").noisy
    # A [4] image_size is accepted (the eval/export shape the crop method documents).
    flat = dict(dicts[1], image_size=dicts[1]["image_size"][0])
    assert ActionBatch.from_sample_data([flat], input_video_key="video").image_sizes[0].tolist() == [
        PAD_H,
        PAD_W,
        CLIP_H,
        CLIP_W,
    ]
    with pytest.raises(ValueError, match="holds 3 samples; the call has 2 prompts"):
        ActionBatch.from_sample_data(dicts, count=2, input_video_key="video")
    with pytest.raises(ValueError, match="at least one sample"):
        ActionBatch.from_sample_data([], input_video_key="video")


@pytest.mark.parametrize("mode", MODES)
def test_clean_vision_latents_match_the_original_normalize_encode_crop_chain(mode: str) -> None:
    chunk = 8  # 9 pixel frames -> 3 latent frames
    batch = ActionBatch.from_sample_data(
        [_legacy_sample_data(mode, chunk=chunk, raw_action_dim=3, domain_id=7, seed=5)], input_video_key="video"
    )
    tokenizer = _CausalTokenizer()
    templates = [torch.zeros(1, 2, 3, CLIP_H // SPATIAL, CLIP_W // SPATIAL)]
    with torch.no_grad():
        latents = clean_vision_latents(_fake_pipeline(tokenizer), batch, templates)
    oracle_tokenizer = _CausalTokenizer()
    expected = _legacy_clean_latent(oracle_tokenizer, batch.videos[0], batch.plans[0])
    assert len(latents) == 1 and torch.equal(latents[0], expected)
    assert tuple(latents[0].shape) == (1, 2, 3, 3, 4) and latents[0].dtype == torch.float32
    # The prefix rule: fd / wam condition latent frame 0 -> one pixel frame is encoded and frames 1.. are zero;
    # inverse dynamics conditions every latent frame -> the whole clip is encoded.
    assert tokenizer.encoded_frames == oracle_tokenizer.encoded_frames
    if mode == "inverse_dynamics":
        assert tokenizer.encoded_frames == [chunk + 1]
    else:
        assert tokenizer.encoded_frames == [1] and not latents[0][:, :, 1:].any()
    # Without an action batch the executor's zero latents come back untouched.
    assert clean_vision_latents(_fake_pipeline(tokenizer), None, templates) == templates


def test_clean_vision_latents_validate_shape_dtype_and_range() -> None:
    sample = _legacy_sample_data("wam", chunk=4, raw_action_dim=3, domain_id=7, seed=6)
    batch = ActionBatch.from_sample_data([sample], input_video_key="video")
    pipeline = _fake_pipeline(_CausalTokenizer())
    with torch.no_grad():
        with pytest.raises(ValueError, match="cropped action latent has shape"):
            clean_vision_latents(pipeline, batch, [torch.zeros(1, 2, 2, 4, 4)])
        with pytest.raises(ValueError, match="holds 1 samples; the call has 2 prompts"):
            clean_vision_latents(pipeline, batch, [torch.zeros(1, 2, 2, 3, 4)] * 2)
        # A float clip is taken as normalized: inside [-1, 1] it encodes as is, outside it is rejected.
        normalized = dict(sample, video=[[sample["video"][0][0].float() / 127.5 - 1.0]])
        (latent,) = clean_vision_latents(
            pipeline, ActionBatch.from_sample_data([normalized], input_video_key="video"), [torch.zeros(1, 2, 2, 3, 4)]
        )
        (reference,) = clean_vision_latents(pipeline, batch, [torch.zeros(1, 2, 2, 3, 4)])
        assert torch.equal(latent, reference)
        unnormalized = dict(sample, video=[[sample["video"][0][0].float()]])
        with pytest.raises(ValueError, match="not in the range"):
            clean_vision_latents(
                pipeline,
                ActionBatch.from_sample_data([unnormalized], input_video_key="video"),
                [torch.zeros(1, 2, 2, 3, 4)],
            )
        with pytest.raises(ValueError, match="uint8"):
            clean_vision_latents(
                pipeline,
                ActionBatch.from_sample_data(
                    [dict(sample, video=[[sample["video"][0][0].int()]])], input_video_key="video"
                ),
                [torch.zeros(1, 2, 2, 3, 4)],
            )


def test_with_action_data_sets_the_five_fields_and_is_identity_without_a_batch() -> None:
    batch = ActionBatch.from_sample_data(
        [_legacy_sample_data("inverse_dynamics", chunk=4, raw_action_dim=3, domain_id=7, seed=7, batch_size=2)],
        input_video_key="video",
    )
    fps = torch.tensor([4.0, 4.0], dtype=torch.bfloat16)
    data = GenerationDataClean(
        batch_size=2, is_image_batch=False, x0_tokens_vision=[torch.zeros(1, 2, 2, 3, 4)] * 2, fps_vision=fps
    )
    assert with_action_data(data, None, device="cpu") is data
    with_action = with_action_data(data, batch, device="cpu")
    assert with_action.x0_tokens_vision is data.x0_tokens_vision
    assert [tuple(action.shape) for action in with_action.x0_tokens_action] == [(4, MAX_ACTION_DIM)] * 2
    assert with_action.fps_action is fps
    assert [int(value) for value in with_action.action_domain_id] == [7, 7]
    assert [int(value) for value in with_action.raw_action_dim] == [3, 3]
    assert with_action.action_valid_mask is None


def _packed_with_action_masks(batch: ActionBatch) -> SimpleNamespace:
    masks = [_packer_action_condition_mask(plan, length) for plan, length in zip(batch.plans, batch.action_lengths)]
    return SimpleNamespace(action=SimpleNamespace(condition_mask=masks, tokens=[], domain_id=[]))


@pytest.mark.parametrize("mode", MODES)
def test_initial_streams_append_the_block_only_when_the_batch_denoises(mode: str) -> None:
    batch = ActionBatch.from_sample_data(
        [
            _legacy_sample_data(mode, chunk=4, raw_action_dim=3, domain_id=7, seed=8),
            _legacy_sample_data(mode, chunk=4, raw_action_dim=5, domain_id=2, seed=9),
        ],
        input_video_key="video",
    )
    vision = [torch.randn(24), torch.randn(24)]
    seeds = [101, 202]
    streams, specs = initial_streams(vision, batch, _packed_with_action_masks(batch), seeds)
    if mode == "forward_dynamics":
        assert specs is None and streams == vision
        return
    assert specs is not None and [spec.raw_action_dim for spec in specs] == [3, 5]
    assert [spec.offset for spec in specs] == [24, 24] and [spec.numel for spec in specs] == [4 * MAX_ACTION_DIM] * 2
    for stream, clean, seed, raw_dim, vision_stream, plan in zip(
        streams, batch.actions, seeds, batch.raw_action_dims, vision, batch.plans, strict=True
    ):
        mask = _packer_action_condition_mask(plan, 4)
        expected = _legacy_action_noise(clean, mask, seed, torch.tensor(raw_dim), None)
        assert torch.equal(stream, torch.cat([vision_stream, expected.reshape(-1)]))
    assert initial_streams(vision, None, SimpleNamespace(action=None), seeds) == (vision, None)
    with pytest.raises(ValueError, match="one condition mask per action sample"):
        initial_streams(vision, batch, SimpleNamespace(action=None), seeds)


def test_split_and_join_round_trip_over_the_velocity_list() -> None:
    batch = ActionBatch.from_sample_data(
        [
            _legacy_sample_data("wam", chunk=3, raw_action_dim=3, domain_id=7, seed=10),
            _legacy_sample_data("wam", chunk=5, raw_action_dim=5, domain_id=2, seed=11),
        ],
        input_video_key="video",
    )
    vision = [torch.randn(12), torch.randn(20)]
    streams, specs = initial_streams(vision, batch, _packed_with_action_masks(batch), [1, 2])
    noise, extra = split_action_states(streams, specs)
    assert len(extra) == 1  # the one extra positional argument of _velocity: the per-sample action states
    assert [tuple(state.shape) for state in extra[0]] == [(3, MAX_ACTION_DIM), (5, MAX_ACTION_DIM)]
    assert all(torch.equal(a, b) for a, b in zip(noise, vision, strict=True))
    # Without specs the streams pass through and the call shape of _velocity stays the five-argument one.
    assert split_action_states(vision, None) == (vision, ())
    # One vision item per sample here: the velocity list is [v_0, v_1, a_0, a_1].
    sample_slices = [slice(0, 1), slice(1, 2)]
    velocities = [torch.randn(12), torch.randn(20), torch.randn(3, MAX_ACTION_DIM), torch.randn(5, MAX_ACTION_DIM)]
    joined = join_sample_velocities(velocities, sample_slices, specs)
    assert [stream.numel() for stream in joined] == [stream.numel() for stream in streams]
    assert torch.equal(joined[1], torch.cat([velocities[1], velocities[3].reshape(-1)]))
    plain = join_sample_velocities(velocities[:2], sample_slices, None)
    assert len(plain) == 2 and all(torch.equal(a, b) for a, b in zip(plain, velocities[:2], strict=True))
    with pytest.raises(ValueError, match="extra entries"):
        join_sample_velocities(velocities, sample_slices, None)
    with pytest.raises(ValueError, match="one action velocity per sample"):
        join_sample_velocities(velocities[:3], sample_slices, specs)


def test_extend_fixed_step_conditions_appends_the_action_parts() -> None:
    batch = ActionBatch.from_sample_data(
        [_legacy_sample_data("inverse_dynamics", chunk=4, raw_action_dim=3, domain_id=7, seed=12)],
        input_video_key="video",
    )
    packed = _packed_with_action_masks(batch)
    vision = [torch.randn(24)]
    streams, specs = initial_streams(vision, batch, packed, [5])
    options = {"condition_reference": [torch.randn(24)], "condition_mask": [torch.ones(24)]}
    reference, mask = options["condition_reference"][0].clone(), options["condition_mask"][0].clone()
    extend_fixed_step_conditions(options, batch, packed, specs, "cpu")
    expected_ref, expected_mask = action_condition_reference(
        batch.actions[0], packed.action.condition_mask[0], device="cpu", raw_action_dim=3
    )
    assert torch.equal(options["condition_reference"][0], torch.cat([reference, expected_ref]))
    assert torch.equal(options["condition_mask"][0], torch.cat([mask, expected_mask]))
    assert options["condition_reference"][0].numel() == streams[0].numel()
    untouched = {"condition_reference": [reference], "condition_mask": [mask]}
    extend_fixed_step_conditions(untouched, batch, packed, None, "cpu")
    assert untouched["condition_reference"][0] is reference


@pytest.mark.parametrize("mode", MODES)
def test_generation_result_has_the_anchored_dict_shape_per_mode(mode: str) -> None:
    batch = ActionBatch.from_sample_data(
        [_legacy_sample_data(mode, chunk=4, raw_action_dim=3, domain_id=7, seed=13)], input_video_key="video"
    )
    vision = [torch.randn(24)]
    streams, specs = initial_streams(vision, batch, _packed_with_action_masks(batch), [3])
    generated = [torch.randn(1, 2, 2, 3, 4)]
    result = generation_result(generated, streams, specs, batch)
    if mode == "forward_dynamics":
        assert result == {"vision": generated}
        return
    assert set(result) == {"vision", "action"} and result["vision"] == generated
    (action,) = result["action"]
    assert tuple(action.shape) == (4, 3)
    assert torch.equal(action, streams[0][24:].reshape(4, MAX_ACTION_DIM)[:, :3])
    without_record = dataclasses.replace(batch, records=(None,))
    with pytest.raises(ValueError, match="action_processing_record"):
        generation_result(generated, streams, specs, without_record)


def test_decode_generated_decodes_vision_only() -> None:
    latents = [torch.ones(1, 2, 1, 1, 1), torch.full((1, 2, 1, 1, 1), 3.0)]
    actions = [torch.randn(4, 3)]
    decoded = decode_generated({"vision": latents, "action": actions}, lambda latent: latent * 2)
    assert set(decoded) == {"vision", "action"} and decoded["action"] is actions  # passed through untouched
    assert torch.equal(decoded["vision"][1], torch.full((1, 2, 1, 1, 1), 6.0))
    plain = decode_generated(latents, lambda latent: latent * 2)
    assert isinstance(plain, list) and torch.equal(plain[0], torch.full((1, 2, 1, 1, 1), 2.0))


def test_set_action_tokens_and_action_velocities_match_the_original_statements() -> None:
    batch = ActionBatch.from_sample_data(
        [
            _legacy_sample_data("wam", chunk=4, raw_action_dim=3, domain_id=7, seed=14),
            _legacy_sample_data("wam", chunk=4, raw_action_dim=5, domain_id=2, seed=15),
        ],
        input_video_key="video",
    )
    packed = _packed_with_action_masks(batch)
    states = [torch.randn(4, MAX_ACTION_DIM, dtype=torch.float64) for _ in range(2)]
    domain_id = [torch.tensor(7), torch.tensor(2)]
    set_action_tokens(packed, states, domain_id, device="cpu", dtype=torch.bfloat16)
    assert [token.dtype for token in packed.action.tokens] == [torch.bfloat16] * 2
    assert torch.equal(packed.action.tokens[1], states[1].to(torch.bfloat16)) and packed.action.domain_id is domain_id
    with pytest.raises(ValueError, match="packed_sequence.action must exist"):
        set_action_tokens(SimpleNamespace(action=None), states, domain_id, device="cpu", dtype=torch.bfloat16)
    data = with_action_data(
        GenerationDataClean(
            batch_size=2, is_image_batch=False, x0_tokens_vision=[torch.zeros(1)] * 2, fps_vision=torch.ones(2)
        ),
        batch,
        device="cpu",
    )
    preds = [torch.randn(4, MAX_ACTION_DIM) for _ in range(2)]
    velocities = action_velocities({"preds_action": preds}, packed, data, states)
    for velocity, pred, mask, raw_dim in zip(velocities, preds, packed.action.condition_mask, (3, 5), strict=True):
        assert torch.equal(velocity, _legacy_velocity_action(pred, mask, torch.tensor(raw_dim), None))
    assert action_velocities({"preds_action": preds}, packed, data, None) == []
    assert action_velocities({"preds_action": preds}, packed, data, []) == []


def test_doubled_context_copies_the_action_fields_and_split_doubled_keeps_the_action_tail() -> None:
    batch = ActionBatch.from_sample_data(
        [_legacy_sample_data("wam", chunk=4, raw_action_dim=3, domain_id=7, seed=16, batch_size=2)],
        input_video_key="video",
    )
    plans = list(batch.plans)
    data = with_action_data(
        GenerationDataClean(
            batch_size=2,
            is_image_batch=False,
            x0_tokens_vision=[torch.zeros(1, 2, 2, 3, 4)] * 2,
            fps_vision=torch.ones(2),
        ),
        batch,
        device="cpu",
    )
    plans_doubled, data_doubled = sampling_batches.doubled_context(plans, data)
    assert plans_doubled == plans + plans and data_doubled.batch_size == 4
    assert data_doubled.x0_tokens_action == data.x0_tokens_action + data.x0_tokens_action
    assert torch.equal(data_doubled.fps_action, torch.cat([data.fps_action, data.fps_action]))
    assert data_doubled.action_domain_id == data.action_domain_id * 2
    assert data_doubled.raw_action_dim == data.raw_action_dim * 2 and data_doubled.action_valid_mask is None
    # A vision-only data keeps every action field None (the default route is unchanged).
    _, vision_only = sampling_batches.doubled_context(
        plans,
        dataclasses.replace(
            data,
            **{
                k: None
                for k in ("x0_tokens_action", "fps_action", "action_domain_id", "raw_action_dim", "action_valid_mask")
            },
        ),
    )
    assert vision_only.x0_tokens_action is None and vision_only.action_domain_id is None
    # One vision item per sample, two samples: the doubled velocity list is [v_c0, v_c1, v_u0, v_u1, a_c0, a_c1, a_u0, a_u1].
    both = [torch.full((1,), float(index)) for index in range(8)]
    conditional, unconditional = sampling_batches.split_doubled(both, 2)
    assert [int(value) for value in conditional] == [0, 1, 4, 5]
    assert [int(value) for value in unconditional] == [2, 3, 6, 7]
    plain_conditional, plain_unconditional = sampling_batches.split_doubled(both[:4], 2)
    assert plain_conditional == both[:2] and plain_unconditional == both[2:4]


def test_action_batch_reads_the_configured_video_key() -> None:
    # Review note 77388440 on tracked change: the request layer keys the clip by OmniMoTModelConfig.input_video_key and the
    # executor hands that key to action_batch; with a custom key the default "video" lookup raised KeyError.
    sample = _legacy_sample_data("inverse_dynamics", chunk=4, raw_action_dim=3, domain_id=7, seed=1)
    custom = {("custom_video" if key == "video" else key): value for key, value in sample.items()}
    batch = action_batch([custom], count=1, input_video_key="custom_video")
    assert batch is not None and len(batch) == 1
    assert torch.equal(batch.videos[0], sample["video"][0][0])
    default = action_batch([sample], count=1, input_video_key="video")
    assert default is not None and torch.equal(default.videos[0], batch.videos[0])
    with pytest.raises(KeyError, match="video"):
        action_batch([custom], count=1, input_video_key="video")
    assert action_batch(None, count=1, input_video_key="custom_video") is None
