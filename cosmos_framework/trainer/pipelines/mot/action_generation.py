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

"""Executor-side action stream of the standalone action modes (RF-032-3 slice B).

``forward_dynamics`` / ``inverse_dynamics`` / ``wam`` denoise a per-sample action block
``[T, D_model]`` jointly with the vision latents: the original ``OmniMoTModel`` laid every
sample's solver state out flat as ``[vision | lidar | action | sound]``
(``_prepare_inference_data``), split it back inside ``_get_velocity`` and externalized the
action block after sampling (``generate_samples_from_batch``). This module holds those
action-stream fragments as pure, stateless functions so that
``MoTPipelineExecutor.generate_latents`` and ``MoTPipeline._velocity`` can call them with a
few lines each (the user's rule for RF-032-3: new behaviour in new modules, thin hooks in the
existing functions). The first part holds the per-statement fragments; the second part
("Hook-side helpers") holds :class:`ActionBatch` and the one call each hook position makes.

Every function's docstring cites the original statements it reproduces, in
``projects/cosmos3/cosmos3/models/omni_mot_model.py``. The bodies follow those statements; the
function form forces the rewrites below, which are the complete list.

Declared rewrites (``self.*`` / ``data_batch`` reads become arguments):

* ``self.tensor_kwargs_fp32`` (``{"device": DEVICE, "dtype": torch.float32}``) -> the
  ``device`` argument plus a literal ``torch.float32``.
* ``misc.arch_invariant_rand`` -> ``cosmos_framework.runtime.device.arch_invariant_rand``, the owner
  the shadow executor already draws its vision noise from (same NumPy ``RandomState``
  stream, so the action block reproduces the original ``seed_dict["action"]`` draw bit for
  bit when the caller passes the sample's seed).
* ``seed_dict["action"][i]`` (``_prepare_inference_data:2479-2483`` appends
  ``seed[sample_idx]`` once per sample) -> the ``seed`` argument; the caller passes the
  sample's (group-rank-0, post-broadcast) seed, the same value its vision items use.
* ``packed_sequence.action.condition_mask[i]`` (``[T,1]``, built by
  ``SequenceBuilder.pack_action_tokens``) -> the ``condition_mask`` argument; the caller
  passes the mask of the packed sequence it already builds before drawing noise.
* ``gen_data_clean.x0_tokens_action[i]`` / ``raw_action_dim[i]`` / ``action_valid_mask[i]``
  -> the ``clean_action`` / ``raw_action_dim`` / ``action_valid_mask`` arguments.
* ``self.config.action_gen`` (conjunct of ``has_action``, ``:2523``) -> the caller's gate:
  the standalone route refuses models without ``action_gen`` before reaching the executor,
  so ``has_noisy_actions`` here reads the plans only.
* ``has_noisy_tokens(packed_sequence.action)`` (``:2530``; ``mse_loss_indexes`` non-empty)
  -> a function of the plan: the packer supervises exactly the action steps outside
  ``condition_frame_indexes_action`` (``data/sequence_packing/common/sequence.py:612-650``),
  so the packed predicate equals "some step in ``range(T)`` is not a condition index".
  ``cosmos_framework.model.common.modeling_utils.has_noisy_tokens`` itself is a model import the
  trainer layer may not take.
* ``get_action_processing_records(data_batch)[i]`` (``:3885``, ``:3936``) -> the ``record``
  argument (the route builds ``ActionProcessingRecord(raw_action_dim, None)`` per sample).
* ``_normalize_action_databatch`` (``:4888-4916``) read ``data_batch["action"]`` /
  ``["domain_id"]`` through ``unwrap_and_densify``; ``action_data_fields`` receives the
  per-sample tensors and ints directly and builds the same dense lists.
* ``fps_action = fps_raw.to(**self.tensor_kwargs)`` (``:4675``) read the same
  ``conditioning_fps`` as ``fps_vision`` (``:4674``); ``action_data_fields`` takes the
  caller's ``fps_vision`` tensor and returns it as ``fps_action`` (equal values, one tensor
  object instead of two; both are read-only downstream).

Declared divergences (not in the original):

* ``split_stream`` / ``_externalize_action`` raise ``ValueError`` when the flat stream is not
  exactly ``vision_numel + T * D_model`` long; the original sliced without a check.
* ``action_stream_spec`` validates ``plan.has_action``, a 2-D clean action and
  ``raw_action_dim <= D_model``; the original asserted nothing at this point.
* Only the two-modality layout ``[vision | action]`` is reproduced: the standalone action
  route carries no LiDAR and no sound (``build_action_batch`` emits neither), so the lidar
  and sound branches of ``:2596-2664`` / ``:2876-2935`` are not ported.
* ``raw_state_action`` (the original set it to the same list as ``x0_tokens_action``,
  ``:4654-4655``; nothing on the sampling path reads it) is not among the fields
  ``action_data_fields`` returns, as the executor's ``GenerationDataClean`` omits
  ``raw_state_vision`` too.
* ``clean_vision_latents`` validates the cropped latent against the executor's zero latent of
  the request geometry (``orig_h // spatial`` x ``orig_w // spatial``) and accepts an already
  normalized float clip only inside [-1, 1]; the original asserted the range for a
  worker-normalized batch and never compared shapes.
* ``initial_streams`` / ``join_sample_velocities`` / ``action_velocities`` raise when the
  packed action data or the velocity list do not line up with the batch; the original's
  ``isinstance(condition_mask, list)`` guards silently produced no action parts.

Index conventions: the original indexed its dense action lists by ``idx_action`` and the
plans by ``i``; on this route every sample carries an action block, so the two indexes
coincide and the functions here are per sample.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import (
    GenerationDataClean,
    unwrap_and_densify,
)
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.runtime.device import arch_invariant_rand

_ACTION_DATA_FIELDS = ("x0_tokens_action", "fps_action", "action_domain_id", "raw_action_dim", "action_valid_mask")


def action_plan(mode: str, *, video_length: int, action_length: int, has_text: bool = True) -> SequencePlan:
    """Return the sequence plan of an action mode, from the mode alone.

    Reproduces ``build_action_batch`` (``cosmos_framework/inference/preprocessing/action.py:178-183``,
    the original ``packages/cosmos3/cosmos3/action.py``): ``build_sequence_plan_from_mode(mode=
    model_mode.value, video_length=target_frames, action_length=action_chunk_size, has_text=True)``.
    Decision D4 of RF-032-3: action modes never read the request's ``condition_frame_indexes_vision``;
    the plan is a function of the mode (forward_dynamics: vision ``[0]`` clean and every action step
    clean; inverse_dynamics: every latent vision frame clean and no clean action step; wam: vision
    ``[0]`` clean and no clean action step), ``action_start_frame_offset = 1`` on this route.
    """
    from cosmos_framework.datasets.generator.action.utils.transforms import (
        build_sequence_plan_from_mode,
    )

    retained = build_sequence_plan_from_mode(
        mode=mode, video_length=video_length, action_length=action_length, has_text=has_text
    )
    # The retained builder returns the legacy SequencePlan class (same fields); the route's pipeline types its plans as
    # cosmos_framework.data.sequence_packing.SequencePlan, so the fields are carried over (identity once the assembly rewrite
    # maps the retained import onto the same class; executor.py:1069 reconstructs plans the same way).
    return SequencePlan(**dataclasses.asdict(retained))


def _noisy_action_steps(plan: SequencePlan, action_length: int) -> list[int]:
    """Action steps the packer marks noisy, as ``SequenceBuilder.pack_action_tokens`` does.

    ``data/sequence_packing/common/sequence.py:612`` ``condition_set = {idx for idx in
    condition_frame_indexes_action if 0 <= idx < action_split_len}`` and ``:621-623``
    ``[idx for idx in range(action_split_len) if idx not in condition_set]``; the same steps
    extend ``mse_loss_indexes`` (``:647-650``).
    """
    condition_set = {idx for idx in plan.condition_frame_indexes_action if 0 <= idx < action_length}
    return [idx for idx in range(action_length) if idx not in condition_set]


def has_noisy_actions(plans: Sequence[SequencePlan], action_lengths: Sequence[int]) -> bool:
    """Whether the batch denoises actions, i.e. whether the flat streams carry an action block.

    Reproduces ``_prepare_inference_data:2523`` ``has_action = <action_gen> and any(plan.has_action
    for plan in sequence_plans)`` and ``:2530`` ``has_noisy_actions = has_action and
    has_noisy_tokens(packed_sequence.action)`` through the plan (see the module docstring).
    False for forward_dynamics (every step conditioning: actions are pure inputs, the network's
    ``_decode_action`` returns dummy zeros, ``:2524-2529``), True for inverse_dynamics and wam.
    ``action_lengths[i]`` is the step count ``T`` of sample ``i``'s action block.
    """
    for plan, action_length in zip(plans, action_lengths, strict=True):
        if plan.has_action and _noisy_action_steps(plan, action_length):
            return True
    return False


@dataclasses.dataclass(frozen=True)
class ActionStreamSpec:
    """Per-sample layout of the action block inside the flat solver stream ``[vision | action]``.

    ``action_length`` is the step count ``T`` (the route's ``action_chunk_size``),
    ``model_action_dim`` the model width ``D_model`` (``config.max_action_dim``; the clean action
    arrives padded to it), ``raw_action_dim`` the embodiment width the block is unpadded to,
    ``domain_id`` the embodiment domain. ``condition_frame_indexes_action`` and
    ``action_start_frame_offset`` are the plan values the packer lays the block out with.
    ``vision_numel`` is the total size of the sample's vision items, i.e. the flat offset at which
    the action block starts (``:2640-2644`` appends it after every vision part of the sample).
    """

    action_length: int
    model_action_dim: int
    raw_action_dim: int
    domain_id: int | torch.Tensor
    condition_frame_indexes_action: tuple[int, ...]
    action_start_frame_offset: int
    vision_numel: int

    @property
    def shape(self) -> tuple[int, int]:
        """``action_shape = gen_data_clean.x0_tokens_action[idx_action].shape`` (``:2910``, ``:3933``)."""
        return (self.action_length, self.model_action_dim)

    @property
    def numel(self) -> int:
        """``action_dim = int(torch.prod(torch.tensor(action_shape)))`` (``:2911``, ``:3934``)."""
        return self.action_length * self.model_action_dim

    @property
    def offset(self) -> int:
        """Flat offset of the action block: the running ``offset`` after the vision parts (``:2890-2896``)."""
        return self.vision_numel

    @property
    def has_noisy_actions(self) -> bool:
        """The ``:2530`` predicate for this sample's plan alone. The result rule is batch-level
        (``has_noisy_actions(plans, lengths)``, ``:2523-2560``): in a mixed batch (forward_dynamics beside
        inverse_dynamics / wam) every sample carries an action block and returns an action, this sample's
        own value notwithstanding."""
        plan = SequencePlan(
            has_text=True, has_action=True, condition_frame_indexes_action=list(self.condition_frame_indexes_action)
        )
        return bool(_noisy_action_steps(plan, self.action_length))


def action_stream_spec(
    plan: SequencePlan,
    *,
    clean_action: torch.Tensor,
    raw_action_dim: int | torch.Tensor,
    domain_id: int | torch.Tensor,
    vision_numel: int,
) -> ActionStreamSpec:
    """Build the sample's :class:`ActionStreamSpec` from its plan and clean action ``[T, D_model]``.

    The shape comes from the clean action exactly as the original read ``x0_tokens_action[idx].shape``
    (``:2910``, ``:3933``). Validation (plan has action, 2-D action, ``raw_action_dim <= D_model``) is
    a declared addition.
    """
    if not plan.has_action:
        raise ValueError("An action stream needs a plan with has_action=True.")
    if clean_action.ndim != 2:
        raise ValueError(f"Clean actions are [T, D_model]; got shape {tuple(clean_action.shape)}.")
    action_length, model_action_dim = (int(size) for size in clean_action.shape)
    raw_dim = int(raw_action_dim)
    if not 0 < raw_dim <= model_action_dim:
        raise ValueError(f"raw_action_dim must be in 1..{model_action_dim}; got {raw_dim}.")
    return ActionStreamSpec(
        action_length=action_length,
        model_action_dim=model_action_dim,
        raw_action_dim=raw_dim,
        domain_id=domain_id,
        condition_frame_indexes_action=tuple(int(idx) for idx in plan.condition_frame_indexes_action),
        action_start_frame_offset=int(plan.action_start_frame_offset),
        vision_numel=int(vision_numel),
    )


def action_initial_noise(
    clean_action: torch.Tensor,
    condition_mask: torch.Tensor,
    *,
    seed: int,
    device: torch.device | str,
    raw_action_dim: int | torch.Tensor | None,
    action_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Initial fp32 action state ``[T, D_model]`` of one sample, clean steps kept, noisy steps drawn.

    Reproduces ``_prepare_inference_data:2533-2560``::

        pure_noise_action_i = misc.arch_invariant_rand(tuple(x0_action.shape), fp32, device, seed_dict["action"][i])
        cond_mask_action_fp32 = cond_mask_action.to(**self.tensor_kwargs_fp32)  # [T,1]
        noise_action_i = cond_mask_action_fp32 * x0_action.to(**self.tensor_kwargs_fp32)
                         + (1.0 - cond_mask_action_fp32) * pure_noise_action_i
        if raw_action_dim[i] is not None: noise_action_i[:, raw_action_dim[i]:] = 0
        if action_valid_mask[i] is not None:
            valid_mask = action_valid_mask[i].to(device=noise_action_i.device)
            noise_action_i[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=noise_action_i.dtype))

    ``seed`` is the sample's seed (the vision items of the sample draw from the same value).
    """
    pure_noise_action = arch_invariant_rand(tuple(clean_action.shape), torch.float32, device, seed)  # [T,D_model]
    cond_mask_action_fp32 = condition_mask.to(device=device, dtype=torch.float32)  # [T,1]
    noise_action = (
        cond_mask_action_fp32 * clean_action.to(device=device, dtype=torch.float32)
        + (1.0 - cond_mask_action_fp32) * pure_noise_action
    )  # [T,D_model]
    if raw_action_dim is not None:
        noise_action[:, raw_action_dim:] = 0
    if action_valid_mask is not None:
        valid_mask = action_valid_mask.to(device=noise_action.device)
        noise_action[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=noise_action.dtype))
    return noise_action


def action_condition_reference(
    clean_action: torch.Tensor,
    condition_mask: torch.Tensor,
    *,
    device: torch.device | str,
    raw_action_dim: int | torch.Tensor | None,
    action_valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat ``(condition_reference, condition_mask)`` of the action block for the fixed-step solver.

    Reproduces ``_prepare_inference_data:2640-2663`` (the action parts the solver re-imposes after
    every step; the fp32 ``noise_action_list[idx]`` dtype/device are the ``device`` argument)::

        x0_action = x0_tokens_action[idx].to(dtype=noise.dtype, device=noise.device)  # [T,D]
        if raw_action_dim[idx] is not None:
            x0_action = x0_action.clone(); x0_action[:, raw_action_dim[idx]:] = 0
        if action_valid_mask[idx] is not None:
            x0_action = x0_action.clone()
            valid_mask = action_valid_mask[idx].to(device=x0_action.device)
            x0_action[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=x0_action.dtype))
        mask_action = condition_mask[idx].to(dtype=x0_action.dtype, device=x0_action.device)  # [T,1]
        condition_reference_parts.append(x0_action.reshape(-1))
        condition_mask_parts.append((mask_action * torch.ones_like(x0_action)).reshape(-1))
    """
    x0_action = clean_action.to(dtype=torch.float32, device=device)  # [T,D_model]
    if raw_action_dim is not None:
        x0_action = x0_action.clone()  # [T,D_model]
        x0_action[:, raw_action_dim:] = 0  # [T,D_model]
    if action_valid_mask is not None:
        x0_action = x0_action.clone()  # [T,D_model]
        valid_mask = action_valid_mask.to(device=x0_action.device)
        x0_action[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=x0_action.dtype))
    mask_action = condition_mask.to(dtype=x0_action.dtype, device=x0_action.device)  # [T,1]
    return x0_action.reshape(-1), (mask_action * torch.ones_like(x0_action)).reshape(-1)  # [N_action], [N_action]


def concat_streams(vision_stream: torch.Tensor, action_stream: torch.Tensor) -> torch.Tensor:
    """Flat per-sample stream ``[vision | action]``.

    Reproduces the two-modality case of ``_prepare_inference_data:2596-2682``: ``parts.append(
    noise_vision_list[idx_vision].reshape(-1))`` per vision item (``:2616-2617``), ``parts.append(
    noise_action_list[idx_action].reshape(-1))`` (``:2644``), ``torch.cat(parts, dim=0)`` (``:2682``);
    ``vision_stream`` is the sample's vision items already concatenated. The same statements
    concatenate the velocities in ``_get_velocity:3092-3118``, so the velocity hook calls this too.
    """
    return torch.cat([vision_stream.reshape(-1), action_stream.reshape(-1)], dim=0)  # [N_tokens_flat]


def split_stream(flat: torch.Tensor, spec: ActionStreamSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a flat sample stream into ``(vision_flat, action [T, D_model])``.

    Reproduces ``_get_velocity:2890-2912`` for one vision item and the action block:
    ``noise_x[i][offset : offset + vision_dim]`` then ``noise_x[i][offset : offset + action_dim]
    .reshape(action_shape)``. The length check is a declared divergence.
    """
    expected = spec.offset + spec.numel
    if flat.numel() != expected:
        raise ValueError(f"Flat action stream has {flat.numel()} entries; the spec lays out {expected}.")
    vision = flat[: spec.offset]  # [N_vision]
    action = flat[spec.offset : spec.offset + spec.numel].reshape(spec.shape)  # [T,D_model]
    return vision, action


def mask_action_velocity(
    pred_action: torch.Tensor,
    condition_mask: torch.Tensor,
    *,
    raw_action_dim: int | torch.Tensor | None,
    action_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Action velocity ``[T, D_model]`` of one sample: zero on conditioning steps and padded channels.

    Reproduces ``_get_velocity:3051-3066``::

        noisy_mask = 1.0 - cond_mask  # [T,1]
        has_noisy_tokens_i = noisy_mask.sum() > 0
        if has_noisy_tokens_i: v = pred * noisy_mask.to(dtype=pred.dtype, device=pred.device)
        else: v = torch.zeros_like(pred)
        if raw_action_dim[i] is not None: v[:, raw_action_dim[i]:] = 0
        if action_valid_mask[i] is not None:
            valid_mask = action_valid_mask[i].to(device=v.device)
            v[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=v.dtype))
    """
    noisy_mask = 1.0 - condition_mask  # [T,1]
    has_noisy_tokens_i = noisy_mask.sum() > 0
    if has_noisy_tokens_i:
        v = pred_action * noisy_mask.to(dtype=pred_action.dtype, device=pred_action.device)  # [T,D_model]
    else:
        v = torch.zeros_like(pred_action)  # [T,D_model]
    if raw_action_dim is not None:
        v[:, raw_action_dim:] = 0
    if action_valid_mask is not None:
        valid_mask = action_valid_mask.to(device=v.device)
        v[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=v.dtype))
    return v


def _externalize_action(flat: torch.Tensor, spec: ActionStreamSpec, record: Any) -> torch.Tensor:
    """``:3933-3942``: the sample's ``[T, D_model]`` block, unpadded to ``[T, D_raw]`` through its record.

    ``record`` is the retained ``datasets/action/utils/action_processing.ActionProcessingRecord`` (or ``None``), typed
    ``Any`` here because the retained class may only be imported function-locally (SPEC I-4d; see ``preprocessing/action.py``).
    """
    from cosmos_framework.datasets.generator.action.utils.action_processing import ActionProcessor

    _, action_model = split_stream(flat, spec)  # [T,D_model]
    if record is None:
        raise ValueError("Generated action output cannot be externalized without action_processing_record")
    return ActionProcessor.postprocess_action(action_model, record)  # [T,D_raw]


def action_data_fields(
    actions: Sequence[torch.Tensor],
    domain_ids: Sequence[int | torch.Tensor],
    raw_action_dims: Sequence[int],
    fps_vision: torch.Tensor,
    *,
    device: torch.device | str,
    action_valid_masks: Sequence[torch.Tensor | None] | None = None,
) -> dict[str, Any]:
    """Action keyword arguments of ``GenerationDataClean(...)`` for a batch of action samples.

    Reproduces the action rows of ``get_data_and_condition`` (``:4654-4657``, ``:4675``) and
    ``_normalize_action_databatch`` (``:4907-4910``) for the batch ``build_action_batch`` emits::

        dense_action = unwrap_and_densify(data_batch.get("action"), self.tensor_kwargs_fp32)
        dense_domain_id = unwrap_and_densify(data_batch.get("domain_id"), {"device": device})
        x0_tokens_action = raw_state_action
        raw_action_dim = data_batch.get("raw_action_dim")      # [torch.tensor(raw_action_dim, dtype=long)] * B
        action_valid_mask = data_batch.get("action_valid_mask")  # absent on this route -> None
        fps_action = fps_raw.to(**self.tensor_kwargs)           # the conditioning_fps fps_vision reads

    ``actions[i]`` is the padded ``[T, D_model]`` clean action, ``domain_ids[i]`` the embodiment domain,
    ``raw_action_dims[i]`` the embodiment width (``make_batched_action_processing_fields`` wraps it in a
    0-d long tensor). Returns ``x0_tokens_action``, ``fps_action``, ``action_domain_id``,
    ``raw_action_dim`` and ``action_valid_mask``.
    """
    x0_tokens_action = unwrap_and_densify(list(actions), {"device": device, "dtype": torch.float32})
    if x0_tokens_action is None or len(x0_tokens_action) != len(actions):
        raise ValueError("Every action sample needs a clean action tensor.")
    action_domain_id = unwrap_and_densify(
        [torch.as_tensor(domain_id, dtype=torch.long) for domain_id in domain_ids], {"device": device}
    )
    raw_action_dim = [torch.tensor(int(raw_dim), dtype=torch.long) for raw_dim in raw_action_dims]  # [] each
    for name, values in (("domain_ids", action_domain_id), ("raw_action_dims", raw_action_dim)):
        if values is None or len(values) != len(actions):
            raise ValueError(f"{name} must hold one entry per action sample.")
    action_valid_mask = list(action_valid_masks) if action_valid_masks is not None else None
    if action_valid_mask is not None and len(action_valid_mask) != len(actions):
        raise ValueError("action_valid_masks must hold one entry per action sample.")
    return {
        "x0_tokens_action": x0_tokens_action,
        "fps_action": fps_vision,
        "action_domain_id": action_domain_id,
        "raw_action_dim": raw_action_dim,
        "action_valid_mask": action_valid_mask,
    }


def doubled_action_data_fields(data: GenerationDataClean) -> dict[str, Any]:
    """The action fields of ``data`` duplicated for the batched-CFG forward of size ``2N`` (D9).

    Reproduces ``_duplicate_gen_data_clean:2801-2808`` for the five action fields: ``None`` stays
    ``None``, a tensor becomes ``torch.cat([value, value], dim=0)``, a list becomes ``value + value``
    (references reused, the forward path is read-only on them). The caller spreads the result into
    the doubled ``GenerationDataClean`` next to its doubled vision fields.
    """

    def _dup(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return torch.cat([value, value], dim=0)
        if isinstance(value, list):
            return value + value
        return value

    return {name: _dup(getattr(data, name)) for name in _ACTION_DATA_FIELDS}


# --------------------------------------------------------------------------------------------- #
# Hook-side helpers (RF-032-3 slice B/C wiring): the batch object the executor receives and the
# one call each hook position in MoTPipelineExecutor.generate_latents / generate and
# MoTPipeline._velocity makes. Every helper is a no-op passthrough without an action batch, so
# the vision-only route runs the exact statements it ran before.
# --------------------------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class ActionBatch:
    """The action samples of one ``generate_latents`` call, taken from the legacy batch dicts.

    Built by :meth:`from_sample_data` from the dict(s) ``get_action_sample_data`` returns
    (``cosmos_framework/inference/preprocessing/action.py``, the original ``packages/cosmos3/cosmos3/action.py:171-182``),
    one entry per sample in batch order. ``videos[i]`` is the reflection-padded uint8 clip ``[C, chunk+1, Hp, Wp]``
    (or an already normalized float clip), ``image_sizes[i]`` the ``[target_h, target_w, orig_h, orig_w]`` tensor
    (``[4]`` or ``[1, 4]``), ``actions[i]`` the clean ``[T, D_model]`` action (the file's rows padded to the model
    width for forward dynamics, zeros for inverse dynamics and wam), ``raw_action_dims[i]`` / ``domain_ids[i]`` the
    embodiment width and domain, ``modes[i]`` the mode value, ``plans[i]`` the plan ``build_action_batch`` built
    from the mode (D4; ``build_sequence_plans_from_data_batch`` read the same list, ``:2400``) and ``records[i]`` the
    ``ActionProcessingRecord`` the result unpad reads (``get_action_processing_records``, ``:3885``).
    """

    videos: tuple[torch.Tensor, ...]
    image_sizes: tuple[torch.Tensor, ...]
    actions: tuple[torch.Tensor, ...]
    raw_action_dims: tuple[int, ...]
    domain_ids: tuple[int | torch.Tensor, ...]
    modes: tuple[str, ...]
    plans: tuple[SequencePlan, ...]
    records: tuple[
        Any, ...
    ]  # the retained ActionProcessingRecord (or None) per sample; function-local import only (SPEC I-4d)

    @classmethod
    def from_sample_data(
        cls, samples: Sequence[Mapping[str, Any]], *, count: int | None = None, input_video_key: str
    ) -> ActionBatch:
        """Flatten the legacy batch dict(s) into one batch of ``count`` samples.

        Each dict carries ``batch_size`` replicas of one request (``[[video]] * B``, ``[[action]] * B``, lists of
        scalar ``raw_action_dim`` and scalar or per-step ``domain_id`` tensors, ``mode``, ``sequence_plan``, ``action_processing_record``
        and one ``image_size`` tensor of ``[1, 4]`` or ``[B, 4]``); the per-sample tensors are unwrapped as
        ``unwrap_and_densify`` did (``[[t]]`` -> ``t``). ``count`` is the prompt count of the call; ``input_video_key``
        names the clip entry (the pipeline's configured key, no default: a missing key fails here, review note 77388440).
        """
        videos: list[torch.Tensor] = []
        image_sizes: list[torch.Tensor] = []
        actions: list[torch.Tensor] = []
        raw_action_dims: list[int] = []
        domain_ids: list[int | torch.Tensor] = []
        modes: list[str] = []
        plans: list[SequencePlan] = []
        records: list[Any] = []
        for batch in samples:
            clips = batch[input_video_key]
            size = len(clips)
            image_size = torch.as_tensor(batch["image_size"])  # [B,4] or [4]
            if image_size.dim() == 1:
                image_size = image_size[None]  # [1,4]
            if image_size.dim() != 2 or image_size.shape[-1] != 4 or image_size.shape[0] not in (1, size):
                raise ValueError(f"image_size must be [4], [1, 4] or [{size}, 4]; got {tuple(image_size.shape)}.")
            for index in range(size):
                clip = clips[index]
                action = batch["action"][index]
                videos.append(clip[0] if isinstance(clip, (list, tuple)) else clip)
                actions.append(action[0] if isinstance(action, (list, tuple)) else action)
                image_sizes.append(image_size[index if image_size.shape[0] == size else 0])
                raw_action_dims.append(int(batch["raw_action_dim"][index]))
                domain_ids.append(batch["domain_id"][index])
                modes.append(str(batch["mode"][index]))
                plans.append(batch["sequence_plan"][index])
                records.append(batch.get("action_processing_record", [None] * size)[index])
        if count is not None and len(actions) != count:
            raise ValueError(f"The action batch holds {len(actions)} samples; the call has {count} prompts.")
        if not actions:
            raise ValueError("An action batch needs at least one sample.")
        return cls(
            videos=tuple(videos),
            image_sizes=tuple(image_sizes),
            actions=tuple(actions),
            raw_action_dims=tuple(raw_action_dims),
            domain_ids=tuple(domain_ids),
            modes=tuple(modes),
            plans=tuple(plans),
            records=tuple(records),
        )

    def __len__(self) -> int:
        return len(self.actions)

    @property
    def action_lengths(self) -> list[int]:
        """The step count ``T`` of every sample's action block."""
        return [int(action.shape[0]) for action in self.actions]

    @property
    def noisy(self) -> bool:
        """The batch-level ``has_noisy_actions`` of ``_prepare_inference_data:2530`` for these plans."""
        return has_noisy_actions(self.plans, self.action_lengths)


def _encode_vision_prefix(tokenizer: Any, pixels: torch.Tensor, condition_indexes: Sequence[int]) -> torch.Tensor:
    """One item of ``_encode_vision_x0_tokens`` (``:4352-4462``) at inference: prefix encode under a causal tokenizer.

    ``pixels`` is the normalized ``[1, C, T, H, W]`` clip. Reproduces ``optimization_applicable`` for a single-item,
    non-multiview sample (``vision_condition_indexes`` are given at inference, ``:2435-2439``), the valid-index /
    round-trip fallbacks to a full encode, the ``needed_pixel_frames == num_pixel_frames`` full encode (inverse
    dynamics), and otherwise the prefix encode zero-filled to the clip's latent frame count; every encode is
    ``self.encode(state).contiguous().float()`` (``_encode_vision_item:4252``).
    """

    def encode(state: torch.Tensor) -> torch.Tensor:
        return tokenizer.encode(state).contiguous().float()  # [1,C_latent,T_latent,H_latent,W_latent]

    if not getattr(tokenizer, "is_causal", False):
        return encode(pixels)
    if torch.is_grad_enabled():
        raise ValueError(
            "prefix-encode optimization is inference-only, but grad is enabled "
            "(expected torch.inference_mode()/torch.no_grad())"
        )
    temporal_dim = pixels.ndim - 3
    num_pixel_frames = int(pixels.shape[temporal_dim])
    num_latent_frames = tokenizer.get_latent_num_frames(num_pixel_frames)
    valid_condition = [idx for idx in condition_indexes if 0 <= idx < num_latent_frames]
    if not valid_condition:
        return encode(pixels)
    needed_latent_frames = max(valid_condition) + 1
    needed_pixel_frames = tokenizer.get_pixel_num_frames(needed_latent_frames)
    if needed_pixel_frames <= 0 or tokenizer.get_latent_num_frames(needed_pixel_frames) != needed_latent_frames:
        return encode(pixels)
    if needed_pixel_frames > num_pixel_frames:
        raise ValueError(
            f"needed_pixel_frames ({needed_pixel_frames}) cannot be greater than num_pixel_frames ({num_pixel_frames})"
        )
    if needed_pixel_frames == num_pixel_frames:
        return encode(pixels)
    prefix_latent = encode(pixels.narrow(temporal_dim, 0, needed_pixel_frames))  # [1,C_latent,T_prefix,H_l,W_l]
    if prefix_latent.shape[temporal_dim] != needed_latent_frames:
        raise ValueError(
            f"causal tokenizer pixel<->latent round trip is not exact: encoding {needed_pixel_frames} pixel frames "
            f"(from get_pixel_num_frames({needed_latent_frames})) produced {prefix_latent.shape[temporal_dim]} "
            f"latent frames, expected {needed_latent_frames}"
        )
    full_shape = list(prefix_latent.shape)
    full_shape[temporal_dim] = num_latent_frames
    full_latent = prefix_latent.new_zeros(full_shape)  # [1,C_latent,T_latent,H_l,W_l]
    full_latent.narrow(temporal_dim, 0, prefix_latent.shape[temporal_dim]).copy_(prefix_latent)
    return full_latent


def clean_vision_latents(
    pipeline: Any, batch: ActionBatch | None, templates: Sequence[torch.Tensor]
) -> list[torch.Tensor]:
    """Clean vision latent per action sample: normalize, (prefix-)encode the padded clip, crop the padding.

    Returns ``templates`` unchanged without an action batch. Per sample it reproduces the original
    ``get_data_and_condition`` chain for the action batch: ``_normalize_video_databatch_inplace`` (``:4880-4884``,
    ``torch.stack([item]).to(**tensor_kwargs_fp32) / 127.5 - 1.0`` for the uint8 ``[C, T, H, W]`` clip; a float clip
    is taken as already normalized and must lie in [-1, 1]), ``_encode_vision_x0_tokens`` with the plan's
    ``condition_frame_indexes_vision`` (:func:`_encode_vision_prefix`), then ``_remove_padding_from_latent``
    (``:4624-4626``, the pipeline's own method: crop to ``orig_h // spatial`` x ``orig_w // spatial``).
    ``templates[i]`` is the executor's zero latent of the request geometry, which the route sets to the cropped
    content size, so the cropped latent must have its shape (declared check).
    """
    if batch is None:
        return list(templates)
    if len(templates) != len(batch):
        raise ValueError(f"The action batch holds {len(batch)} samples; the call has {len(templates)} prompts.")
    tokenizer = pipeline.video_tokenizer
    device = pipeline.device
    latents: list[torch.Tensor] = []
    for clip, image_size, plan, template in zip(batch.videos, batch.image_sizes, batch.plans, templates, strict=True):
        if clip.dim() != 4:
            raise ValueError(f"Action clips are [C, T, H, W]; got shape {tuple(clip.shape)}.")
        if clip.dtype == torch.uint8:
            pixels = torch.stack([clip]).to(device=device, dtype=torch.float32) / 127.5 - 1.0  # [1,C,T,H,W]
        elif torch.is_floating_point(clip):
            if not torch.all((clip >= -1.0001) & (clip <= 1.0001)):
                raise ValueError(f"Video data is not in the range [-1, 1]. get data range [{clip.min()}, {clip.max()}]")
            pixels = torch.stack([clip]).to(device=device, dtype=torch.float32)  # [1,C,T,H,W]
        else:
            raise ValueError("Video data is not in uint8 format.")
        encoded = _encode_vision_prefix(tokenizer, pixels, plan.condition_frame_indexes_vision)  # [1,C_l,T_l,H_l,W_l]
        cropped = pipeline._remove_padding_from_latent([encoded], [image_size])[0]  # [1,C_l,T_l,H_crop,W_crop]
        if tuple(cropped.shape) != tuple(template.shape):
            raise ValueError(
                f"The cropped action latent has shape {tuple(cropped.shape)}; the request geometry expects "
                f"{tuple(template.shape)} (height / width must be the cropped content size)."
            )
        latents.append(cropped)
    return latents


def with_action_data(
    data: GenerationDataClean, batch: ActionBatch | None, *, device: torch.device | str
) -> GenerationDataClean:
    """``data`` with the five action fields of :func:`action_data_fields`; ``data`` itself without an action batch."""
    if batch is None:
        return data
    assert data.fps_vision is not None
    fields = action_data_fields(
        list(batch.actions), list(batch.domain_ids), list(batch.raw_action_dims), data.fps_vision, device=device
    )
    return dataclasses.replace(data, **fields)


def _packed_action_masks(packed: PackedSequence, size: int) -> list[torch.Tensor]:
    """The per-sample ``[T, 1]`` action condition masks of the packed sequence (``packed_sequence.action.condition_mask``)."""
    action = packed.action
    if action is None or not isinstance(action.condition_mask, list) or len(action.condition_mask) != size:
        raise ValueError("packed_sequence.action must carry one condition mask per action sample.")
    return action.condition_mask


def initial_streams(
    initial_noise: Sequence[torch.Tensor], batch: ActionBatch | None, packed: PackedSequence, seeds: Sequence[int]
) -> tuple[list[torch.Tensor], list[ActionStreamSpec] | None]:
    """Append each sample's action block to its flat solver stream when the batch denoises actions.

    Reproduces ``_prepare_inference_data`` ``:2479-2483`` (the action seed of a sample is the sample's seed),
    ``:2522-2560`` (action noise only when ``has_noisy_actions``) and ``:2640-2644`` (the block follows the sample's
    vision parts). Without an action batch, or when nothing is denoised (forward dynamics), the streams come back
    unchanged with ``None``: the original laid out no action block then, the clean actions reach the network through
    the packer (``x0_tokens_action``). The specs returned describe every sample's block for the velocity split. The
    action noise is drawn on the device of the vision streams (the executor's ``self.pipeline.device``, the original
    ``tensor_kwargs_fp32`` device).
    """
    if batch is None or not batch.noisy:
        return list(initial_noise), None
    device = initial_noise[0].device
    masks = _packed_action_masks(packed, len(batch))
    specs: list[ActionStreamSpec] = []
    streams: list[torch.Tensor] = []
    for stream, clean, mask, seed, plan, raw_dim, domain_id in zip(
        initial_noise, batch.actions, masks, seeds, batch.plans, batch.raw_action_dims, batch.domain_ids, strict=True
    ):
        specs.append(
            action_stream_spec(
                plan, clean_action=clean, raw_action_dim=raw_dim, domain_id=domain_id, vision_numel=stream.numel()
            )
        )
        noise = action_initial_noise(clean, mask, seed=seed, device=device, raw_action_dim=raw_dim)  # [T,D_model]
        streams.append(concat_streams(stream, noise))
    return streams, specs


def split_action_states(
    noise: Sequence[torch.Tensor], specs: Sequence[ActionStreamSpec] | None
) -> tuple[list[torch.Tensor], tuple[list[torch.Tensor], ...]]:
    """``_get_velocity:2908-2914``: the action block of every sample stream, taken before the vision item split.

    Returns ``(vision streams, extra)`` where ``extra`` is the extra positional argument tuple of
    ``MoTPipeline._velocity``: ``(action states,)`` with action streams, ``()`` without them -- so a vision-only
    call keeps the original five-argument call shape exactly.
    """
    if not specs:
        return list(noise), ()
    parts = [split_stream(flat, spec) for flat, spec in zip(noise, specs, strict=True)]
    return [vision for vision, _ in parts], ([action for _, action in parts],)


def action_batch(action: Sequence[Mapping[str, Any]] | None, *, count: int, input_video_key: str) -> ActionBatch | None:
    """The executor's action batch for a call carrying ``action=``; ``None`` keeps the vision-only path untouched.

    ``input_video_key`` is the pipeline's configured clip key (``MoTPipeline.input_video_key`` from
    ``set_up_data_key``, as the original model's): the request
    layer keys the clip by it (``get_action_sample_data``) and the original model read it back by the same key
    (review note 77388440).
    """
    return ActionBatch.from_sample_data(action, count=count, input_video_key=input_video_key) if action else None


def action_plans(actions: ActionBatch | None, plans: list[SequencePlan]) -> list[SequencePlan]:
    """Plans of an action call come from the batch (built from the mode, ``get_action_sample_data``; D4), else the
    request-derived ones stay."""
    return list(actions.plans) if actions is not None else plans


def doubled_action_states(extra: tuple[list[torch.Tensor], ...]) -> tuple[list[torch.Tensor], ...]:
    """The ``*extra`` tuple of one batched-CFG forward: every action-state list repeated for the unconditional half,
    matching ``doubled_context`` (``plans + plans``) and ``split_doubled_streams``."""
    return tuple(states + states for states in extra)


def split_doubled_streams(both: Sequence[torch.Tensor], n_items: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split the velocities of one doubled forward into ``(conditional, unconditional)`` item lists.

    The vision entries come first (``2 * n_items``, the pre-RF-032-3 ``both[:n_items], both[n_items:]``); the
    per-sample action velocities of an action batch follow them and are split the same way, so each half keeps the
    ``[vision items | action]`` order of ``MoTPipeline._velocity``.
    """
    both = list(both)
    vision, action = both[: 2 * n_items], both[2 * n_items :]
    half = len(action) // 2
    return vision[:n_items] + action[:half], vision[n_items:] + action[half:]


def action_x0_tokens(
    action_states: Sequence[torch.Tensor] | None, data: GenerationDataClean
) -> list[torch.Tensor] | None:
    """``x0_tokens_action`` of the noisy generation data ``_velocity`` packs: the call's action states (the noisy
    action block of each sample), else the batch's clean actions (``generate_latents`` without action states)."""
    return list(action_states) if action_states else data.x0_tokens_action


def join_sample_velocities(
    velocities: Sequence[torch.Tensor], sample_slices: Sequence[slice], specs: Sequence[ActionStreamSpec] | None
) -> list[torch.Tensor]:
    """Per-sample flat velocity streams ``[vision items | action]`` (``_get_velocity:3092-3118``).

    ``velocities`` is a ``MoTPipeline._velocity`` result: one entry per vision item in packing order followed, when
    the call carried action states, by one action velocity per sample. Without specs this is the executor's
    ``[torch.cat(velocities[sample]) for sample in sample_slices]``.
    """
    n_items = sample_slices[-1].stop if sample_slices else 0
    vision = [torch.cat(velocities[sample]) for sample in sample_slices]
    tail = list(velocities[n_items:])
    if not specs:
        if tail:
            raise ValueError(f"The velocity list carries {len(tail)} extra entries beyond the vision items.")
        return vision
    if len(tail) != len(specs):
        raise ValueError(f"Expected one action velocity per sample ({len(specs)}); got {len(tail)}.")
    return [concat_streams(value, action) for value, action in zip(vision, tail, strict=True)]


def extend_fixed_step_conditions(
    options: dict[str, Any],
    batch: ActionBatch | None,
    packed: PackedSequence,
    specs: Sequence[ActionStreamSpec] | None,
    device: torch.device | str,
) -> None:
    """Append the action parts to the fixed-step solver's per-sample ``condition_reference`` / ``condition_mask``.

    ``_prepare_inference_data:2645-2663`` through :func:`action_condition_reference`; a no-op without action streams.
    """
    if batch is None or not specs:
        return
    masks = _packed_action_masks(packed, len(batch))
    for index, (clean, mask, spec) in enumerate(zip(batch.actions, masks, specs, strict=True)):
        reference, condition_mask = action_condition_reference(
            clean, mask, device=device, raw_action_dim=spec.raw_action_dim
        )
        options["condition_reference"][index] = concat_streams(options["condition_reference"][index], reference)
        options["condition_mask"][index] = concat_streams(options["condition_mask"][index], condition_mask)


def generation_result(
    generated: Sequence[torch.Tensor],
    results: Sequence[torch.Tensor],
    specs: Sequence[ActionStreamSpec] | None,
    batch: ActionBatch,
) -> dict[str, list[torch.Tensor]]:
    """The anchored dict shape of ``generate_samples_from_batch`` (D3) for an action batch.

    ``{"vision": generated}`` always; ``"action"`` (one ``[T, D_raw]`` tensor per sample, ``:3930-3942``) only when
    the batch denoised actions (``:3959-3960``: ``if has_noisy_actions and result_action``), i.e. when the streams
    carried an action block -- so a forward-dynamics batch returns no ``"action"`` key.
    """
    result: dict[str, list[torch.Tensor]] = {"vision": list(generated)}
    if specs:
        result["action"] = [
            _externalize_action(stream, spec, record)
            for stream, spec, record in zip(results, specs, batch.records, strict=True)
        ]
    return result


def decode_generated(
    latents: list[torch.Tensor] | dict[str, list[torch.Tensor]], decode: Callable[[torch.Tensor], torch.Tensor]
) -> list[torch.Tensor] | dict[str, list[torch.Tensor]]:
    """``generate``: decode every vision latent; the action list of the dict shape passes through untouched."""
    if isinstance(latents, dict):
        return {
            key: [decode(latent) for latent in value] if key == "vision" else value for key, value in latents.items()
        }
    return [decode(latent) for latent in latents]


def set_action_tokens(
    packed: PackedSequence,
    action_states: Sequence[torch.Tensor],
    domain_id: list[torch.Tensor] | None,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> None:
    """``_get_velocity:2985-2988``: the noisy action states as the packed action tokens, and the batch's domain ids::

    packed_sequence.action.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_action]  # list[[T,D]]
    packed_sequence.action.domain_id = gen_data_clean.action_domain_id
    """
    if packed.action is None:
        raise ValueError("packed_sequence.action must exist when has_action is True")
    packed.action.tokens = [x.to(device=device, dtype=dtype) for x in action_states]  # list[[T,D_model]]
    packed.action.domain_id = domain_id


def action_velocities(
    outputs: Mapping[str, Any],
    packed: PackedSequence,
    data: GenerationDataClean,
    action_states: Sequence[torch.Tensor] | None,
) -> list[torch.Tensor]:
    """``_get_velocity:3044-3066``: the masked ``[T, D_model]`` action velocity per sample; ``[]`` without action states.

    The per-sample statements are :func:`mask_action_velocity`; the original guarded the block with
    ``has_noisy_actions and packed_sequence.action is not None and isinstance(condition_mask, list)``.
    """
    if not action_states:
        return []
    masks = _packed_action_masks(packed, len(action_states))
    velocities: list[torch.Tensor] = []
    for index, (pred, cond_mask) in enumerate(zip(outputs["preds_action"], masks, strict=True)):
        raw_action_dim = data.raw_action_dim[index] if data.raw_action_dim is not None else None
        valid_mask = data.action_valid_mask[index] if data.action_valid_mask is not None else None
        velocities.append(
            mask_action_velocity(pred, cond_mask, raw_action_dim=raw_action_dim, action_valid_mask=valid_mask)
        )
    return velocities
