# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sound (T2VS / V2VS) on the inference route: the sound block of ``generate_latents`` as the original laid it out.

Pattern of ``action_generation.py``: new behaviour in this module, thin hooks in ``executor.generate_latents``,
``MoTPipeline._velocity`` and ``sampling_batches.doubled_context``. Legacy = ``projects/cosmos3/cosmos3/models/omni_mot_model.py``
at T ``f29a23915ed`` (line references below):

- ``get_data_and_condition`` ``:5814-5869``: the dense ``raw_state_sound`` on the device (``_normalize_sound_databatch_inplace``),
  ``x0_tokens_sound`` through ``_encode_sound_x0_tokens`` (the VS2VS proper prefix re-encoded alone), ``fps_sound`` =
  ``full(n_sound, sound_latent_fps)`` in the model dtype;
- ``_prepare_inference_data`` ``:3064-3073`` (the sound seed of a sample is the sample's seed), ``:3180-3212`` (fp32 noise blended
  with the packed sound condition mask), ``:3214-3316`` (the flat per-sample layout ``[vision | lidar | radar | action | sound]``;
  the sound block is the last part), ``:3299-3313`` (the fixed-step condition reference / mask parts);
- ``_get_velocity`` ``:3695-3697`` (the noisy sound states become the packed sound tokens), ``:3786-3806`` (the masked sound
  velocity, zeros without noisy tokens), ``:3807-3840`` (appended after the action part of every sample stream);
- ``generate_samples_from_batch`` ``:4747-4764`` (``result["sound"]``: the block reshaped to ``x0_tokens_sound[i].shape``).

Pack templates and text-K/V reuse are off for sound plans (``text_kv_reuse.py:85`` / ``:116``), so ``_velocity`` always packs
per call here. A batch mixing sound and no-sound samples fails before generation on both trees: legacy's
``_merge_data_batches`` (``packages/cosmos3/cosmos3/inference.py:2387-2440``) rejects per-sample dicts with different key sets
(only sound samples carry ``"sound"``), the route's ``validate_batch`` rejects it; the check here is the executor's backstop.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.runtime.device import arch_invariant_rand
from cosmos_framework.trainer.pipelines.mot import action_generation

SOUND_REQUEST_KEYS = ("audio", "condition_frame_indexes_sound")


@dataclasses.dataclass(frozen=True)
class SoundRequest:
    """One sample's sound input: the waveform ``[C, N]`` (the placeholder zeros or the conditioned prefix with a zero tail,
    ``packages/cosmos3/cosmos3/sound.py:create_placeholder_audio`` / ``create_conditioned_audio``) and the clean latent indexes."""

    audio: torch.Tensor  # [C,N] float32
    condition_frame_indexes_sound: tuple[int, ...]


def sound_requests(sound: Sequence[Mapping[str, Any] | None] | None, *, count: int) -> list[SoundRequest] | None:
    """The executor's sound inputs for a call carrying ``sound=``; ``None`` keeps the vision-only path untouched."""
    if sound is None:
        return None
    entries = list(sound)
    if len(entries) != count:
        raise ValueError("Prompts and sound inputs must have matching lengths.")
    if any(entry is None for entry in entries):
        raise ValueError("Every sample of a sound batch must carry a sound input (mixed batches are refused).")
    requests: list[SoundRequest] = []
    for entry in entries:
        unexpected = set(entry) - set(SOUND_REQUEST_KEYS)
        if unexpected or any(key not in entry for key in SOUND_REQUEST_KEYS):
            raise ValueError(f"A sound input carries exactly the keys {list(SOUND_REQUEST_KEYS)}; got {sorted(entry)}.")
        audio = entry["audio"]
        if not isinstance(audio, torch.Tensor) or audio.ndim != 2 or not audio.is_floating_point():
            raise ValueError("Sound inputs are floating [C, N] waveforms.")
        indexes = tuple(int(index) for index in entry["condition_frame_indexes_sound"])
        if list(indexes) != list(range(len(indexes))):
            # The original's V2VS contract (inference.py:2341-2348, create_conditioned_audio): a leading contiguous prefix.
            raise ValueError("condition_frame_indexes_sound must be a leading contiguous prefix [0, 1, ...].")
        requests.append(SoundRequest(audio=audio.to(dtype=torch.float32), condition_frame_indexes_sound=indexes))
    return requests


def sound_plans(requests: Sequence[SoundRequest] | None, plans: list[SequencePlan]) -> list[SequencePlan]:
    """Plans with the sound modality: ``inject_sound_into_batch`` (``sound.py:279-297``) built the ``t2vs`` plan
    (``has_sound=True``, all sound generated) and re-imposed the vision conditioning and the sound prefix indexes."""
    if requests is None:
        return plans
    return [
        dataclasses.replace(
            plan, has_sound=True, condition_frame_indexes_sound=list(request.condition_frame_indexes_sound)
        )
        for plan, request in zip(plans, requests, strict=True)
    ]


def with_sound_data(
    pipeline: Any, data: GenerationDataClean, requests: Sequence[SoundRequest] | None, plans: Sequence[SequencePlan]
) -> GenerationDataClean:
    """``data`` with the sound fields of ``get_data_and_condition`` (``:5814-5869``); ``data`` itself without sound.

    ``raw_state_sound`` is the dense waveform list moved to the model device (``_normalize_sound_databatch_inplace``),
    ``x0_tokens_sound`` the pipeline's ``_encode_sound_x0_tokens`` (full encode, the proper prefix re-encoded alone),
    ``fps_sound`` the constant ``sound_latent_fps`` per sound sample in the model dtype; every sample carries sound, so
    ``sound_sample_ids`` stays ``None`` as in the original's dense layout.
    """
    if requests is None:
        return data
    if getattr(pipeline, "tokenizer_sound_gen", None) is None:
        raise ValueError("Sound inputs need a pipeline with a sound tokenizer (sound_gen).")
    raw_state_sound = [request.audio.to(device=pipeline.device) for request in requests]  # list of [C,N]
    x0_tokens_sound = pipeline._encode_sound_x0_tokens(raw_state_sound, list(plans))  # list of [C_sound,T_sound] fp32
    fps_sound = torch.full((len(x0_tokens_sound),), pipeline._get_sound_fps_for_rope(), dtype=torch.float32).to(
        device=pipeline.device, dtype=pipeline.dtype
    )
    return dataclasses.replace(
        data, raw_state_sound=raw_state_sound, x0_tokens_sound=x0_tokens_sound, fps_sound=fps_sound
    )


def doubled_sound_data_fields(data: GenerationDataClean) -> dict[str, Any]:
    """The sound fields of ``doubled_context`` (both guidance branches as one forward): every list / tensor repeated."""
    if data.x0_tokens_sound is None:
        return {}
    assert data.fps_sound is not None
    return {
        "raw_state_sound": None if data.raw_state_sound is None else list(data.raw_state_sound) * 2,
        "x0_tokens_sound": list(data.x0_tokens_sound) * 2,
        "fps_sound": torch.cat([data.fps_sound, data.fps_sound]),
    }


@dataclasses.dataclass(frozen=True)
class SoundStreamSpec:
    """Per-sample layout of the sound block inside the flat solver stream: it follows every other part (``:3301-3313``)."""

    shape: tuple[int, int]  # (C_sound, T_sound) = x0_tokens_sound[i].shape (:4750-4752)
    offset: int  # the stream length before the block (vision items, then the action block when present)

    @property
    def numel(self) -> int:
        return self.shape[0] * self.shape[1]


def _packed_sound_masks(packed: PackedSequence, size: int) -> list[torch.Tensor]:
    """The per-sample ``[T, 1]`` sound condition masks of the packed sequence (``packed_sequence.sound.condition_mask``)."""
    sound = packed.sound
    if sound is None or not isinstance(sound.condition_mask, list) or len(sound.condition_mask) != size:
        raise ValueError("packed_sequence.sound must carry one condition mask per sound sample.")
    return sound.condition_mask


def sound_initial_noise(
    clean_sound: torch.Tensor, condition_mask: torch.Tensor, *, seed: int, device: torch.device | str
) -> torch.Tensor:
    """Initial fp32 sound state ``[C, T]`` of one sample (``:3193-3211``)::

    pure_noise_sound_i = misc.arch_invariant_rand(tuple(x0_sound.shape), fp32, device, seed_dict["sound"][i])
    cond_mask_sound_fp32 = cond_mask_sound.T.to(**self.tensor_kwargs_fp32)  # [1,T_sound]
    noise_sound_i = cond_mask_sound_fp32 * x0_sound.to(fp32) + (1.0 - cond_mask_sound_fp32) * pure_noise_sound_i
    """
    pure_noise_sound = arch_invariant_rand(tuple(clean_sound.shape), torch.float32, device, seed)  # [C,T]
    cond_mask_sound_fp32 = condition_mask.T.to(device=device, dtype=torch.float32)  # [1,T]
    return (
        cond_mask_sound_fp32 * clean_sound.to(device=device, dtype=torch.float32)
        + (1.0 - cond_mask_sound_fp32) * pure_noise_sound
    )


def initial_streams(
    initial_noise: Sequence[torch.Tensor], data: GenerationDataClean, packed: PackedSequence, seeds: Sequence[int]
) -> tuple[list[torch.Tensor], list[SoundStreamSpec] | None]:
    """Append each sample's sound block to its flat solver stream (``:3180-3212``, ``:3301-3313``); the streams come back
    unchanged with ``None`` without sound data. The sound seed of a sample is the sample's seed (``:3068``)."""
    if data.x0_tokens_sound is None:
        return list(initial_noise), None
    device = initial_noise[0].device
    masks = _packed_sound_masks(packed, len(data.x0_tokens_sound))
    specs: list[SoundStreamSpec] = []
    streams: list[torch.Tensor] = []
    for stream, clean, mask, seed in zip(initial_noise, data.x0_tokens_sound, masks, seeds, strict=True):
        specs.append(SoundStreamSpec(shape=(int(clean.shape[0]), int(clean.shape[1])), offset=int(stream.numel())))
        noise = sound_initial_noise(clean, mask, seed=seed, device=device)  # [C,T]
        streams.append(torch.cat([stream.reshape(-1), noise.reshape(-1)], dim=0))
    return streams, specs


def split_sound_states(
    noise: Sequence[torch.Tensor], specs: Sequence[SoundStreamSpec] | None
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """Take the sound block off the end of every sample stream (it is the last part, so it comes off first)."""
    if not specs:
        return list(noise), None
    remaining: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    for flat, spec in zip(noise, specs, strict=True):
        if flat.numel() != spec.offset + spec.numel:
            raise ValueError(
                f"Flat sound stream has {flat.numel()} entries; the spec lays out {spec.offset + spec.numel}."
            )
        remaining.append(flat[: spec.offset])
        states.append(flat[spec.offset : spec.offset + spec.numel].reshape(spec.shape))  # [C,T]
    return remaining, states


def doubled_sound_states(states: list[torch.Tensor] | None) -> list[torch.Tensor] | None:
    """The sound states of one batched-CFG forward: the list repeated for the unconditional half."""
    return None if states is None else states + states


def velocity_kwargs(states: Sequence[torch.Tensor] | None) -> dict[str, list[torch.Tensor]]:
    """The ``sound_states`` keyword of ``MoTPipeline._velocity`` -- only when the call carries sound states, so a
    vision-only call keeps the original call shape exactly (its pre-existing spies take no sound keyword)."""
    return {} if states is None else {"sound_states": list(states)}


def sound_x0_tokens(sound_states: Sequence[torch.Tensor] | None, data: GenerationDataClean) -> Any:
    """``x0_tokens_sound`` of the noisy generation data ``_velocity`` packs: the call's noisy sound states, else the clean ones."""
    return list(sound_states) if sound_states else data.x0_tokens_sound


def set_sound_tokens(
    packed: PackedSequence, sound_states: Sequence[torch.Tensor], *, device: torch.device | str, dtype: torch.dtype
) -> None:
    """``:3695-3697``: ``packed_sequence.sound.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_sound]``."""
    if packed.sound is None:
        raise ValueError("packed_sequence.sound must exist when has_sound is True")
    packed.sound.tokens = [x.to(device=device, dtype=dtype) for x in sound_states]  # list of [C,T]


def sound_velocities(
    outputs: Mapping[str, Any], packed: PackedSequence, sound_states: Sequence[torch.Tensor] | None
) -> list[torch.Tensor]:
    """``:3786-3806``: the masked ``[C, T]`` sound velocity per sample (zeros without noisy tokens); ``[]`` without states."""
    if not sound_states:
        return []
    masks = _packed_sound_masks(packed, len(sound_states))
    velocities: list[torch.Tensor] = []
    for pred, cond_mask in zip(outputs["preds_sound"], masks, strict=True):
        noisy_mask = 1.0 - cond_mask  # [T,1]
        if noisy_mask.sum() > 0:
            velocities.append(pred * noisy_mask.T.to(dtype=pred.dtype, device=pred.device))  # [C,T]
        else:
            velocities.append(torch.zeros_like(pred))
    return velocities


def split_sound_velocities(
    velocities: Sequence[torch.Tensor], count: int | None
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """A ``_velocity`` result as ``(the other entries, the trailing sound velocities)``; ``count`` sound entries end the list."""
    values = list(velocities)
    if not count:
        return values, None
    if len(values) < count:
        raise ValueError(f"Expected {count} trailing sound velocities; the list has {len(values)} entries.")
    return values[:-count], values[-count:]


def join_sample_velocities(
    joined: Sequence[torch.Tensor], sound_velocities: Sequence[torch.Tensor] | None
) -> list[torch.Tensor]:
    """``:3835-3837``: the sound velocity flattened after every other part of its sample stream."""
    if sound_velocities is None:
        return list(joined)
    if len(joined) != len(sound_velocities):
        raise ValueError(f"Expected one sound velocity per sample ({len(joined)}); got {len(sound_velocities)}.")
    return [
        torch.cat([value.reshape(-1), sound.reshape(-1)], dim=0)
        for value, sound in zip(joined, sound_velocities, strict=True)
    ]


def join_velocities(
    velocities: Sequence[torch.Tensor],
    sample_slices: Sequence[slice],
    specs: Sequence[Any] | None,
    sound_states: Sequence[torch.Tensor] | None,
) -> list[torch.Tensor]:
    """The executor's per-sample flat velocity streams ``[vision items | action | sound]`` from one ``_velocity`` result:
    the trailing sound velocities come off first, the vision / action join is ``action_generation``'s, the sound part is appended."""
    rest, sound = split_sound_velocities(velocities, len(sound_states) if sound_states else None)
    return join_sample_velocities(action_generation.join_sample_velocities(rest, sample_slices, specs), sound)


def split_doubled_velocities(
    both: Sequence[torch.Tensor],
    n_items: int,
    sound_states: Sequence[torch.Tensor] | None,
    split_doubled: Any,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """One batched-CFG forward's velocities as ``(conditional, unconditional)``: the ``2k`` trailing sound entries split in
    halves after the vision / action split, each half keeping ``[vision items | action | sound]``."""
    rest, sound = split_sound_velocities(both, 2 * len(sound_states) if sound_states else None)
    conditional, unconditional = split_doubled(rest, n_items)
    if sound is None:
        return list(conditional), list(unconditional)
    half = len(sound) // 2
    return list(conditional) + sound[:half], list(unconditional) + sound[half:]


def extend_fixed_step_conditions(
    options: dict[str, Any],
    data: GenerationDataClean,
    packed: PackedSequence,
    specs: Sequence[SoundStreamSpec] | None,
    device: torch.device | str,
) -> None:
    """``:3301-3313``: the sound parts of the fixed-step solver's per-sample ``condition_reference`` / ``condition_mask``."""
    if not specs or data.x0_tokens_sound is None:
        return
    masks = _packed_sound_masks(packed, len(data.x0_tokens_sound))
    for index, (clean, mask) in enumerate(zip(data.x0_tokens_sound, masks, strict=True)):
        x0_sound = clean.to(dtype=torch.float32, device=device)  # [C,T]
        mask_sound = mask.T.to(dtype=x0_sound.dtype, device=x0_sound.device)  # [1,T]
        reference = x0_sound.reshape(-1)
        condition_mask = (mask_sound * torch.ones_like(x0_sound)).reshape(-1)
        options["condition_reference"][index] = torch.cat([options["condition_reference"][index], reference], dim=0)
        options["condition_mask"][index] = torch.cat([options["condition_mask"][index], condition_mask], dim=0)


def generation_result(
    result: list[torch.Tensor] | dict[str, list[torch.Tensor]], sound_states: Sequence[torch.Tensor] | None
) -> list[torch.Tensor] | dict[str, list[torch.Tensor]]:
    """``:4747-4764``: ``result["sound"]`` = the final sound block of every sample, ``[C, T]`` latents, on a sound batch."""
    if sound_states is None:
        return result
    anchored = dict(result) if isinstance(result, dict) else {"vision": list(result)}
    anchored["sound"] = [state.clone() for state in sound_states]
    return anchored
