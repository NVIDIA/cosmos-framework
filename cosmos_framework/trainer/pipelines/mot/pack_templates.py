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

"""Request-local packed-sequence templates of the shared sampling executor (RF-033-2 C).

The original model packs a request once per guidance branch before the solver runs and refreshes only the noisy
tokens and the timesteps of that packed sequence per velocity call (``projects/cosmos3/cosmos3/models/omni_mot_model.py``
at T ``f29a23915ed``). This module transcribes that for ``MoTPipelineExecutor.generate_latents`` and
``MoTPipeline._velocity``:

* ``request_templates`` = the build (:4218-4252): eligibility ``_can_reuse_inference_pack_templates`` (:3360-3372; the
  ``text_kv_reuse.can_reuse_pack_templates`` transcription MR-B already feeds into the text-K/V predicate); the
  conditional template always, packed at zero timesteps ``[B]`` (:4225) and moved to the device (:4234); the
  unconditional template when the fused (batched-CFG) path is off and ``guidance != 1.0`` (:4235); the batched template
  from the doubled plans / tokens / data the executor already holds when the fused path is on (:4246-4252);
* ``PackTemplates.template_for`` = the per-call selection of ``_single_velocity_fn`` (:4346-4361): by identity of the
  token list the conditional, the unconditional or (the executor's doubled list) the batched template (:4425-4432), else
  none (a branch without a template packs per call as before — a shard peer may force the unconditional branch on a
  rank whose own request is unguided);
* ``refresh_timesteps`` = ``_copy_timestep_to_template`` (:3410-3419) applied as ``_update_inference_pack_template``
  (:3421-3460) applies it to the modalities whose noise the call carries: the device-side copy of the sampler timestep
  into the template's per-token timesteps, no host round trip. The token writes of that refresh (vision tokens
  ``.to(device, dtype)``, action tokens + domain id) are the statements ``_velocity`` already executes on every call.

The templates are installed on the pipeline for the solver run (``PackTemplates.installed``, the request scope
``text_kv_reuse`` uses for its attention dispatch) and ``_velocity`` selects by the identity of the token list it
receives (``installed_template``), so its call shape is unchanged: an ineligible request, a call outside the scope and
a branch without a template pack per call exactly as before. The route has no ``velocity_postprocess`` hook and never
skips the unconditional text tokens (the original's inputs are the constants ``None`` / ``False`` here, as in
``text_kv_reuse``); LiDAR, radar and sound are not noisy streams of this route, so the vision and (with noisy actions)
the action timesteps are the ones refreshed.

One declared ordering difference (``task_records/RF-033-2.md`` C): the original builds the templates before the
text-K/V eligibility reductions (:4218 before :4290); the executor builds them right after
``text_kv_reuse.request_reuse``. The build issues no collective, so the multi-rank call order is unchanged.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from cosmos_framework.trainer.pipelines.mot.text_kv_reuse import can_reuse_pack_templates

if TYPE_CHECKING:
    from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
    from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

_INSTALLED = "_pack_templates"  # the pipeline attribute holding the installed request's templates


@dataclasses.dataclass
class PackTemplates:
    """One request's packed-sequence templates; inert (every selection ``None``) when the request is ineligible."""

    cond_tokens: list[list[int]]
    uncond_tokens: list[list[int]]
    batched_tokens: list[list[int]] | None = None
    cond: PackedSequence | None = None
    uncond: PackedSequence | None = None
    batched: PackedSequence | None = None

    @property
    def eligible(self) -> bool:
        return self.cond is not None

    def template_for(self, tokens: list[list[int]]) -> PackedSequence | None:
        """The template of the forward whose text tokens are ``tokens``, by identity of the list the executor holds for
        the branch (conditional, unconditional, doubled), else ``None`` (the call packs per call, as before)."""
        if tokens is self.cond_tokens:
            return self.cond
        if tokens is self.uncond_tokens:
            return self.uncond
        if self.batched_tokens is not None and tokens is self.batched_tokens:
            return self.batched
        return None

    @contextmanager
    def installed(self, pipeline: MoTPipeline) -> Iterator[None]:
        """Make these templates the pipeline's request-local ones for the solver run; restore in ``finally`` — the
        previous templates of an enclosing scope, or no attribute at all when there was none (nothing stays on the
        pipeline after the request)."""
        had_previous = hasattr(pipeline, _INSTALLED)
        previous = getattr(pipeline, _INSTALLED, None)
        setattr(pipeline, _INSTALLED, self)
        try:
            yield
        finally:
            if had_previous:
                setattr(pipeline, _INSTALLED, previous)
            else:
                delattr(pipeline, _INSTALLED)


def installed_template(pipeline: MoTPipeline, tokens: list[list[int]]) -> PackedSequence | None:
    """The installed request's template for a forward over ``tokens``; ``None`` outside a request scope and for a
    branch without one."""
    templates: PackTemplates | None = getattr(pipeline, _INSTALLED, None)
    return None if templates is None else templates.template_for(tokens)


def build_template(
    pipeline: MoTPipeline,
    plans: Sequence[SequencePlan],
    tokens: list[list[int]],
    data: GenerationDataClean,
) -> PackedSequence:
    """One template: the request packed at zero timesteps (``torch.zeros((B,))``, :4225) from the clean data, then moved
    to the device with its layout metadata prepared (the original's ``to_cuda()``, :4234)."""
    from cosmos_framework.trainer.pipelines.mot.pipeline import (
        _move_packed_sequence,  # the pipeline imports this module
    )

    zero_timesteps = torch.zeros((data.batch_size,), dtype=torch.float32)  # [B]
    template = pipeline.pack_input_sequence(list(plans), tokens, data, zero_timesteps)
    _move_packed_sequence(template, pipeline.device)
    return template


def request_templates(
    pipeline: MoTPipeline,
    plans: Sequence[SequencePlan],
    data: GenerationDataClean,
    *,
    cond_tokens: list[list[int]],
    uncond_tokens: list[list[int]],
    guidance: float,
    batched_cfg: bool,
    doubled: tuple[Sequence[SequencePlan], list[list[int]], GenerationDataClean] | None = None,
) -> PackTemplates:
    """Build one request's templates as the original did (:4218-4252).

    ``doubled`` is the executor's ``(plans_doubled, tokens_doubled, data_doubled)`` triple under ``batched_cfg`` — the
    objects the fused forward receives, so the batched template is packed from them (no second doubling) and selected
    by the identity of that token list.
    """
    templates = PackTemplates(cond_tokens, uncond_tokens)
    if batched_cfg:
        if doubled is None:
            raise ValueError("batched CFG templates need the executor's doubled plans, tokens and data")
        plans_doubled, tokens_doubled, data_doubled = doubled
        templates.batched_tokens = tokens_doubled
    if not can_reuse_pack_templates(pipeline.config, plans, data):
        return templates
    templates.cond = build_template(pipeline, plans, cond_tokens, data)
    if not batched_cfg and guidance != 1.0:
        templates.uncond = build_template(pipeline, plans, uncond_tokens, data)
    if batched_cfg:
        templates.batched = build_template(pipeline, plans_doubled, tokens_doubled, data_doubled)
    return templates


def copy_timestep(timesteps: torch.Tensor | None, timestep: torch.Tensor) -> None:
    """Copy the sampler timestep into a template's per-token timesteps without a device-to-host round trip
    (``_copy_timestep_to_template`` :3410-3419)."""
    if timesteps is None or timesteps.numel() == 0:
        return
    timestep_values = timestep.reshape(-1).to(device=timesteps.device, dtype=timesteps.dtype)  # [B_or_1]
    timestep_value = timestep_values[0]  # []
    timesteps.copy_(timestep_value.expand_as(timesteps))  # [N_noisy_tokens]


def refresh_timesteps(packed: PackedSequence, timestep: torch.Tensor, *, noisy_actions: bool) -> PackedSequence:
    """Refresh the timesteps of a request-local template in place (``_update_inference_pack_template`` :3421-3460 for
    the modalities this route refreshes: vision always, action when the call carries noisy action states)."""
    if packed.vision is not None:
        copy_timestep(packed.vision.timesteps, timestep)
    if noisy_actions:
        assert packed.action is not None, "packed_sequence.action must exist when action noise is present"
        copy_timestep(packed.action.timesteps, timestep)
    return packed
