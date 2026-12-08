# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Joint camera + LiDAR causal (AR) sampling of the route driver (RF-032-4 T4d J1, plan section 12).

Moved from main T: ``OmniMoTCausalModel.generate_joint_samples_from_batch_autoregressive`` (CM:2805-2868, the request-independent
part: the CP seed broadcast and the hand-off) and ``sample_joint_transfer_ar`` (``models/utils/multiview_ar.py:1397-1500``: the
validations, the CP broadcast of both sensors' encoded items and the rolling dispatch). The rolling joint collector
``sample_rolling_joint_transfer_ar`` (:640-678) lives in ``ar_multiview_rolling.py`` next to the loop it wraps. The non-rolling joint
tail (replay or persistent clean K/V) runs on the Interactive executor
(``trainer/pipelines/interactive/joint_ar_generation.py``), reusing the existing joint representation/cache helpers.

Declared adaptations (task record RF-032-4, T4d section):
- J1 host: the legacy ``host`` (``OmniMoTCausalModel``) is the executor host; pipeline state through ``host.pipeline`` (``config``,
  ``parallel_dims``, ``device``, ``_uses_multiview_replay_kv``, ``_get_teacher_forcing_kv_implementation``,
  ``_get_teacher_forcing_replay_policy``).
- J2 inputs: the call site's data preparation (CM:2818-2830: plans from the batch, caption plan, ``get_data_and_condition``, text tokens)
  is the executor prep's joint arm (Area A); the sampler receives :class:`ARGenerationInputs` with ``sequence_plans`` (one plan with
  ``has_vision`` and ``has_lidar``), ``gen_data_clean`` (``x0_tokens_vision`` / ``x0_tokens_lidar`` = ``[control, target]``) and the text
  tokens, plus ``rolling_prompt_schedule`` (CM:2857 ``data_batch.get("rolling_prompt_schedule")``).
- J3 ``_broadcast_seed`` is ``ar_video._broadcast_seed`` (device parameter, A6); the ``_on_ar_inputs_prepared`` hook (CM:2834-2837) is dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import torch

from cosmos_framework.contracts.inference import ARGenerationInputs
from cosmos_framework.inference.pipelines.interactive.ar_multiview_rolling import (
    sample_rolling_joint_transfer_ar,
)
from cosmos_framework.inference.pipelines.interactive.ar_video import (
    _bind_host,
    _broadcast_seed,
    request_loop_kwargs,
    request_prep_kwargs,
)
from cosmos_framework.parallelism.context import context_parallel_broadcast_tensor_list


class ARMultiviewJointHost(Protocol):
    """The executor surface the joint sampler calls (type-only): ``pipeline`` (J1) and, through the rolling loop, ``_run_ar_sampler``."""

    pipeline: Any

    def sample_nonrolling_joint_ar(
        self, inputs: ARGenerationInputs, **kwargs: Any
    ) -> dict[str, list[torch.Tensor]]: ...

    def _run_ar_sampler(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...


def sample_joint_ar(
    host: ARMultiviewJointHost,
    inputs: ARGenerationInputs,
    *,
    guidance: float = 3.0,
    seed: int = 0,
    num_steps: int = 35,
    shift: float = 5.0,
    sampler_mode: Literal["rf", "distilled"] | None = None,
    distilled_num_steps: int | None = None,
    joint_ar_use_persistent_kv: bool = False,
) -> dict[str, list[torch.Tensor]]:  # vision: [1,Cv,V*Tv,Hv,Wv], lidar: [1,Cl,Tl,Hl,Wl]
    """Generate both joint transfer targets with replay or persistent clean K/V.

    This reference path recomputes a complete causal prefix per chunk. It
    can instead use current-chunk-only maskless execution when
    joint_ar_use_persistent_kv is enabled. It preserves the RGB-only sampler and supports the
    serial-CFG, context-parallel inference configuration.
    """
    pipeline = host.pipeline  # J1
    plans = getattr(inputs, "sequence_plans", None)  # J2
    if plans is None:
        raise ValueError(
            "Joint AR requires the prepared sequence plans (ARGenerationInputs.sequence_plans; RF-032-4 T4d, D-T4d-3)."
        )
    if len(plans) != 1 or not plans[0].has_lidar or not plans[0].has_vision:
        raise ValueError("Joint AR requires exactly one RGB+LiDAR sample")
    data = inputs.gen_data_clean
    conditional_text, unconditional_text = inputs.cond_text_tokens, inputs.uncond_text_tokens
    if conditional_text is None:
        raise ValueError("Joint AR requires the prepared conditional text tokens.")
    if pipeline.parallel_dims is not None and pipeline.parallel_dims.cp_enabled:
        seed = _broadcast_seed(
            [seed], pipeline.parallel_dims.cp_mesh.get_group(), pipeline.parallel_dims.cp_rank, device=pipeline.device
        )[0]  # J3
    prompt_schedule = getattr(inputs, "rolling_prompt_schedule", None)

    # --- sample_joint_transfer_ar (:1397-1500) ---
    fixed_sampler = getattr(pipeline.config, "fixed_step_sampler_config", None)
    if sampler_mode is None:
        sampler_mode = "distilled" if fixed_sampler is not None else "rf"
    if sampler_mode not in ("rf", "distilled"):
        raise ValueError("Joint AR sampler_mode must be 'rf' or 'distilled'.")
    if sampler_mode == "rf" and fixed_sampler is not None:
        raise ValueError("A joint student checkpoint requires sampler_mode='distilled'.")
    if sampler_mode == "distilled":
        if fixed_sampler is None:
            raise ValueError("Joint distilled sampling requires a fixed-step student configuration.")
    if len(plans) != 1 or not plans[0].has_lidar or not plans[0].has_vision:
        raise ValueError("Joint AR requires exactly one RGB+LiDAR sequence")
    if plans[0].has_action or plans[0].has_sound:
        raise ValueError("Joint AR supports only RGB and LiDAR targets")
    if not pipeline._uses_multiview_replay_kv() or pipeline.config.compile.enabled:
        raise ValueError("Joint AR requires eager multiview teacher forcing")
    if pipeline.parallel_dims is not None and pipeline.parallel_dims.cfgp_enabled:
        raise ValueError("Joint AR currently uses serial CFG branches; set cfg_parallel_shard_degree=1")
    policy = pipeline._get_teacher_forcing_replay_policy()
    if policy.control_visibility != "causal":
        raise ValueError("Joint AR prefix replay requires causal controls")
    if data.num_vision_items_per_sample != [2] or data.num_lidar_items_per_sample != [2]:
        raise ValueError("Joint AR requires control and target items for each sensor modality")
    if data.x0_tokens_vision is None or data.x0_tokens_lidar is None:
        raise ValueError("Joint AR requires encoded camera and LiDAR streams")
    views = data.num_views_per_vision_item
    if views is None or len(views) != 2 or views[0] < 1 or views[0] != views[1]:
        raise ValueError("Joint AR requires matching per-camera VAE metadata")
    num_views = views[0]
    if len(data.x0_tokens_vision) != 2 or len(data.x0_tokens_lidar) != 2:
        raise ValueError("Joint AR requires exactly two encoded items per modality")
    for items in (data.x0_tokens_vision, data.x0_tokens_lidar):
        if items[0].ndim != 5 or items[0].shape[0] != 1 or items[0].shape != items[1].shape:
            raise ValueError("Joint AR requires aligned [1,C,T,H,W] control and target latents")
    if data.x0_tokens_vision[1].shape[2] % num_views:
        raise ValueError("Joint AR camera-major latent count must be divisible by its view count")
    if guidance != 1.0 and unconditional_text is None:
        raise ValueError("Joint AR guidance requires unconditional captions")
    if seed < 0 or num_steps < 1 or not math.isfinite(guidance) or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Joint AR requires a nonnegative seed and finite valid sampling settings")

    # Rank-local VAE encoding can differ even with identical pixels and seeds.
    # CP shards must read one canonical set of controls and conditioned targets
    # before the initial pack and every subsequent clean/noisy replay.
    # Keep the existing Flex inference input behavior unchanged.
    if pipeline._get_teacher_forcing_kv_implementation() == "multiview_maskless_kv":
        context_parallel_broadcast_tensor_list(data.x0_tokens_vision, pipeline.parallel_dims)  # each [1,Cv,V*Tv,Hv,Wv]
        context_parallel_broadcast_tensor_list(data.x0_tokens_lidar, pipeline.parallel_dims)  # each [1,Cl,Tl,Hl,Wl]

    if getattr(pipeline.config, "rolling_kv_cache_chunks", None) is not None:
        if joint_ar_use_persistent_kv:
            raise ValueError(
                "rolling_kv_cache_chunks uses a separate cache path; disable --joint-ar-use-persistent-kv."
            )
        return sample_rolling_joint_transfer_ar(
            host,
            plans=plans,
            data=data,
            conditional_text=conditional_text,
            unconditional_text=unconditional_text,
            guidance=guidance,
            seed=seed,
            num_steps=num_steps,
            shift=shift,
            sampler_mode=sampler_mode,
            distilled_num_steps=distilled_num_steps,
            prompt_schedule=prompt_schedule,
        )

    if prompt_schedule is not None:
        raise ValueError("Segmented prompts require rolling KV inference.")
    return host.sample_nonrolling_joint_ar(
        inputs,
        guidance=guidance,
        seed=seed,
        num_steps=num_steps,
        shift=shift,
        sampler_mode=sampler_mode,
        distilled_num_steps=distilled_num_steps,
        joint_ar_use_persistent_kv=joint_ar_use_persistent_kv,
    )


@dataclass(frozen=True)
class JointARSample:
    """What the joint entry returns (the original's ``generate_joint_chunk`` result inputs, :643-687): the two target latents, the LiDAR
    control the sampling rewrote in the batch (kept beforehand for the previews), and the prep's receipts for the outputs module."""

    vision_latent: torch.Tensor  # [1,Cv,V*Tv,Hv,Wv]
    lidar_latent: torch.Tensor  # [1,Cl,Tl,Hl,Wl]
    lidar_control: torch.Tensor | None  # [Cl,F_lidar,Hl,Wl], the request's LiDAR control clip
    caption_chunks: list[dict[str, Any]] | None
    rolling_prompt_schedule: Any | None


def sample_joint_ar_video(request: Any, *, executor: Any, pipeline: Any | None = None) -> JointARSample:
    """Run one admitted joint camera + LiDAR ``ARRequest`` (T4d J5; the non-streaming sibling of ``iter_ar_video``): the executor prep's
    joint arm, then :func:`sample_joint_ar` with the legacy call-site keywords (``generate_joint_chunk`` :666-675: guidance, seed,
    num_steps, shift, sampler_mode; ``joint_ar_use_persistent_kv`` is the request's, False on the route's rolling path)."""
    host = _bind_host(executor, pipeline)
    prepare = getattr(host, "prepare_generation_inputs", None)
    if not callable(prepare):
        raise NotImplementedError(
            "sample_joint_ar_video: the executor offers no prepare_generation_inputs(...) -> ARGenerationInputs."
        )
    # the LiDAR inputs ride a SEPARATE prep keyword (Area A, J4 arm): legacy build_joint_cam_lidar_batch takes the LiDAR control apart
    # from the camera batch; ``multiview=`` stays the executor's entry pair the bidirectional branch also consumes.
    inputs = prepare(**request_prep_kwargs(request, None, prompt_port=host.pipeline), lidar=request.multiview.lidar)
    kwargs = request_loop_kwargs(request)
    outputs = sample_joint_ar(
        host,
        inputs,
        guidance=kwargs["guidance"],
        seed=kwargs["seed"],
        num_steps=kwargs["num_steps"],
        shift=kwargs["shift"],
        sampler_mode=kwargs["sampler_mode"],
        distilled_num_steps=kwargs.get("distilled_num_steps"),
        joint_ar_use_persistent_kv=bool(getattr(request, "joint_ar_use_persistent_kv", False)),
    )
    lidar = getattr(request.multiview, "lidar", None)
    return JointARSample(
        vision_latent=outputs["vision"][-1],
        lidar_latent=outputs["lidar"][-1],
        lidar_control=getattr(lidar, "control", None),
        caption_chunks=getattr(inputs, "caption_chunk_metadata", None),
        rolling_prompt_schedule=getattr(inputs, "rolling_prompt_schedule", None),
    )
