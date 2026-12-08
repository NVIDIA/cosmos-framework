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

"""Rolling-KV multiview Transfer AR loop of the route driver (RF-032-4 T4c-A2: the public Sim-Auto student's path).

Moved from main T ``projects/cosmos3/cosmos3/models/utils/rolling_kv/rolling_transfer_ar.py``: ``_validate_rolling_transfer``
(:217-279) and ``iter_rolling_transfer_ar`` (:281-639); the pack/tensor helpers are in ``ar_multiview_rolling_packs.py`` and the
post-saturation shim in ``inference/optimization/interactive/post_saturation_rolling.py``. The joint RGB/LiDAR collector
``sample_rolling_joint_transfer_ar`` (:640-678) follows the loop here (T4d J1); the loop's ``lidar`` branches are verbatim and
``None`` for RGB rows. The generic multiview loop (``ar_multiview_transfer.py``) dispatches here when the
checkpoint has ``rolling_kv_cache_chunks`` (T multiview_ar.py:1977-2004).

Declared adaptations (task record RF-032-4 section 29; no numerics change):
- R1 host: the legacy ``host`` (``OmniMoTCausalModel``) is the executor ``host``; pipeline state is read through ``host.pipeline``
  (``config``, ``net``, ``tokenizer_vision_gen``, ``llm_special_tokens``, ``parallel_dims``, ``tensor_kwargs``, ``denoise``,
  ``_pack_input_sequence``, ``_uses_multiview_replay_kv``, ``_get_teacher_forcing_replay_policy``, ``_update_inference_pack_template``,
  ``ar_use_text_cache``); ``_run_ar_sampler`` is an executor member (``ar_generation.py``).
- R2 the rolling-KV types come from their landed homes (``model/mot/causal/rolling_kv/``, ``model/mot/causal/multiview_ar.py``);
  ``RollingPostSaturation`` from this leaf's optimization package; logging through ``cosmos_framework.runtime.logging.log``.
- R3 the prompt schedule arrives on the prepared inputs (``ARGenerationInputs.rolling_prompt_schedule``, Area A's prep arm) instead of
  ``data_batch["rolling_prompt_schedule"]`` (inference_simulation.py:528); the loop's own single-segment fallback (:384-396) is kept.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any, Literal, Protocol

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.optimization.interactive.post_saturation_rolling import (
    RollingPostSaturation,
)
from cosmos_framework.inference.pipelines.interactive.ar_multiview_rolling_packs import (
    _build_branch_pack,
    _chunk_data,
    _initial_target,
    rolling_buffer_slot,
)
from cosmos_framework.model.mot.causal.multiview_ar import (  # exact imports (refactor_rules: inference_exact_imports)
    JointARChunk,
    joint_ar_chunks,
)
from cosmos_framework.model.mot.causal.rolling_kv.rolling_prompt import (  # exact imports (same row)
    RollingPromptPack,
    RollingPromptSchedule,
    RollingPromptSegment,
    RollingTextSinkLayer,
)
from cosmos_framework.model.mot.causal.rolling_kv.rolling_replay import (
    RollingReplayCache,  # exact import (same row)
)
from cosmos_framework.runtime.logging import log

# Reserve both sides of a caption boundary even when a sample has no boundary.
# The schedule can increase this for neighboring context or shorter segments.
_MIN_STATIC_CAPTION_SLOTS_PER_VIEW: int = 2


class ARMultiviewRollingHost(Protocol):
    """The executor surface the rolling loop calls (type-only): ``pipeline`` (R1) and the executor's AR sampler."""

    pipeline: Any

    def _run_ar_sampler(
        self,
        velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        initial_noise: torch.Tensor,
        *,
        sampler_mode: str,
        num_steps: int,
        shift: float,
        seed: int | list[int],
        sample_idx: int | list[int],
        num_frames: int | None,
        distilled_num_steps: int | None,
        schedule_frame_idx: int | None = None,
    ) -> torch.Tensor: ...


def _validate_rolling_transfer(
    host: ARMultiviewRollingHost,
    plans: list[SequencePlan],
    data: GenerationDataClean,
    sampler_mode: str,
) -> None:
    pipeline = host.pipeline  # R1
    if len(plans) != 1 or not plans[0].has_vision or any((plans[0].has_action, plans[0].has_sound, plans[0].has_radar)):
        raise ValueError("Rolling replay requires one RGB or RGB/LiDAR transfer sample.")
    if not pipeline._uses_multiview_replay_kv() or pipeline.config.compile.enabled:
        raise ValueError("Rolling replay requires eager multiview teacher forcing.")
    if pipeline.parallel_dims is not None and pipeline.parallel_dims.cfgp_enabled:
        raise ValueError("Rolling replay uses serial CFG; set cfg_parallel_shard_degree=1.")
    if pipeline._get_teacher_forcing_replay_policy().control_visibility != "causal":
        raise ValueError("Rolling replay requires causal control visibility.")
    if (
        pipeline.config.kv_cache_dtype is not None
        or pipeline.config.kv_cache_inference_size is not None
        or pipeline.config.attention_sink_size
    ):
        raise ValueError(
            "Use rolling_kv_cache_chunks/rolling_kv_sink_chunks without framewise or quantized KV options."
        )
    groups = plans[0].vision_temporal_position_groups
    shared_grid = plans[0].share_vision_temporal_positions and groups is None
    # The native joint input builder expresses the same shared RGB clock with
    # one temporal group instead of the legacy all-items shared-grid flag.
    shared_group = (
        not plans[0].share_vision_temporal_positions
        and groups is not None
        and len(groups) == 2
        and groups[0] is not None
        and groups[0] == groups[1]
    )
    if data.temporal_positions_vision is not None or not (shared_grid or shared_group):
        raise ValueError("Rolling transfer requires shared latent-index control/target positions.")
    if plans[0].condition_view_indexes_vision or any(
        indexes not in ([], [0])
        for indexes in (plans[0].condition_frame_indexes_vision, plans[0].condition_frame_indexes_lidar)
    ):
        raise ValueError(
            "Rolling replay currently supports zero or one initial target frame per sensor, in every view."
        )
    if sampler_mode not in ("rf", "distilled"):
        raise ValueError("Rolling replay sampler_mode must be rf or distilled.")
    student = pipeline.config.fixed_step_sampler_config is not None
    if student != (sampler_mode == "distilled"):
        raise ValueError("Rolling replay sampler_mode must match the checkpoint's fixed-step sampler configuration.")
    if data.num_vision_items_per_sample != [2] or data.x0_tokens_vision is None or len(data.x0_tokens_vision) != 2:
        raise ValueError("Rolling replay requires RGB control and target items.")
    views = data.num_views_per_vision_item
    if views is None or len(views) != 2 or views[0] < 1 or views[0] != views[1]:
        raise ValueError("Rolling replay requires matching camera-major view counts.")
    if plans[0].has_lidar and (
        data.num_lidar_items_per_sample != [2] or data.x0_tokens_lidar is None or len(data.x0_tokens_lidar) != 2
    ):
        raise ValueError("Rolling joint replay requires LiDAR control and target items.")
    for items in (data.x0_tokens_vision, data.x0_tokens_lidar if plans[0].has_lidar else None):
        if items is not None and (items[0].ndim != 5 or items[0].shape[0] != 1 or items[0].shape != items[1].shape):
            raise ValueError("Rolling replay requires aligned [1,C,T,H,W] control/target latents.")
    if data.x0_tokens_vision[0].shape[2] % views[0]:
        raise ValueError("Rolling replay camera latents must be divisible by the view count.")


def _unbounded_rgb_chunks(chunk_size: int) -> Iterator[JointARChunk]:
    """Yield joint_ar_chunks' RGB-only partition without an end: latent 0 alone, then chunk_size latents per step."""
    yield JointARChunk(0, (0,), (0,), 1, 1)
    for step in itertools.count(1):
        frames = tuple(range(1 + (step - 1) * chunk_size, 1 + step * chunk_size))
        yield JointARChunk(step, frames, (), frames[-1] + 1, 1)


@torch.no_grad()
def iter_rolling_transfer_ar(
    host: ARMultiviewRollingHost,
    *,
    plans: list[SequencePlan],
    data: GenerationDataClean,
    conditional_text: list[list[int]],
    unconditional_text: list[list[int]] | None,
    guidance: float,
    seed: int,
    num_steps: int,
    shift: float,
    sampler_mode: Literal["rf", "distilled"],
    distilled_num_steps: int | None = None,
    output_frames: int | None = None,
    on_cache_update: Callable[[RollingReplayCache], None] | None = None,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None = None,
    prompt_schedule: RollingPromptSchedule | None = None,
    rolling_buffers: bool = False,
    emit_latents: int | None = None,
) -> Iterator[dict[str, Any]]:  # each vision [1,Cv,V*Tvc,Hv,Wv], optional lidar [1,Cl,Tlc,Hl,Wl]
    """Notify the decoder, refresh KV for later chunks, then yield the current chunk.

    Only the current chunk is packed or forwarded. By default the encoded input
    controls and the output backing latents span the input clip, and
    output_frames may only shorten it; this bounds the transformer cache and
    query work, not VAE/media memory or rollout quality. Input canonicalization
    and seed broadcast belong to the public AR entry.

    With rolling_buffers, the RGB-only control and target latents instead hold
    1 + R slots per camera, R being the model's frames per chunk: the opening
    latent sits at slot 0 and latent f >= 1 at slot 1 + (f - 1) % R, so no
    chunk wraps. output_frames then sets the horizon, and None leaves it
    unbounded (distilled sampling, default post-saturation mode and an explicit
    prompt schedule under segmented prompting). Yielded latents may alias the
    ring and stay valid only until the next advance.

    Controls in data.x0_tokens_vision[0] are read when each chunk starts
    and again for its clean KV refresh. Callers may fill an upcoming chunk's
    slots between iterator advances, before requesting that chunk. Keep those
    slots unchanged until the iterator yields it. With rolling_buffers, chunks
    k + 1 and k + 2 share slots 1..R, so fill only the next chunk's slots, and
    only after the iterator has yielded the previous chunk. Never rewrite
    slot 0.

    emit_latents (RGB-only, a divisor of the chunk size) instead yields each
    generated chunk in emit steps of that many latents. Every step re-reads the
    chunk's control slots, which callers may redraw between steps, and denoises
    the whole chunk: unfinished latents start from fresh noise seeded by the
    step's first unfinished latent, and latents kept by earlier steps are
    pinned at every sampler pass to their input at the same pass of the step
    that kept them. The step that finishes a chunk, except the rollout's last,
    yields a "commit" callable with its latents instead of refreshing the KV
    cache. Run it before redrawing any control slot and before the next
    advance; it rereads the chunk's controls and only then notifies the decoder
    through on_clean_vision_chunk, after the chunk's latents were yielded. None
    (or the chunk size) keeps whole chunks.
    """
    pipeline = host.pipeline  # R1
    _validate_rolling_transfer(host, plans, data, sampler_mode)
    chunk_size = int(pipeline.config.teacher_forcing_frames_per_chunk)
    ring = chunk_size if rolling_buffers else None
    if emit_latents == chunk_size:
        emit_latents = None
    if emit_latents is not None and (emit_latents < 1 or chunk_size % emit_latents or plans[0].has_lidar):
        raise ValueError(f"emit_latents must divide the chunk size {chunk_size}, for RGB-only rollouts.")
    if rolling_buffers:
        assert data.x0_tokens_vision is not None and data.num_views_per_vision_item is not None
        if plans[0].has_lidar:
            raise ValueError("Rolling backing buffers support RGB-only rollouts.")
        if data.x0_tokens_vision[0].shape[2] != data.num_views_per_vision_item[0] * (1 + chunk_size):
            raise ValueError(f"Rolling backing buffers need 1 + {chunk_size} latent slots per camera.")
        if output_frames is None and (
            sampler_mode != "distilled"
            or pipeline.config.compile.ar_post_saturation_mode != "default"
            or (getattr(pipeline.config, "rolling_prompt_policy", None) == "segmented" and prompt_schedule is None)
        ):
            raise ValueError(
                "An unbounded horizon requires distilled sampling, the default post-saturation mode "
                "and an explicit prompt schedule under segmented prompting."
            )
        if output_frames is not None and output_frames < 1:
            raise ValueError("output_frames must be positive.")
    policy = getattr(pipeline.config, "rolling_prompt_policy", None)
    if policy not in (None, "segmented") or (policy is None and prompt_schedule is not None):
        raise ValueError("Segmented prompts require rolling_prompt_policy='segmented'.")
    rope_scale = getattr(pipeline.config, "rolling_media_rope_scale", 1.0)
    if not math.isfinite(rope_scale) or rope_scale <= 0 or (policy is None and rope_scale != 1.0):
        raise ValueError("A positive temporal RoPE scale is supported only with segmented prompts.")
    age_cap = getattr(pipeline.config, "rolling_media_sink_age_cap_seconds", None)
    if age_cap is not None and (
        isinstance(age_cap, bool)
        or not math.isfinite(age_cap)
        or age_cap <= 0
        or policy != "segmented"
        or pipeline.config.rolling_kv_sink_chunks != 1
        or not pipeline.config.diffusion_expert_config.enable_fps_modulation
    ):
        raise ValueError(
            "Media sink age capping requires segmented prompts, one initial sink, FPS modulation and a positive age."
        )
    text_position_mode = getattr(pipeline.config, "rolling_text_position_mode", "fixed")
    if text_position_mode not in ("fixed", "segment_start", "chunk_start") or (
        policy is None and text_position_mode != "fixed"
    ):
        raise ValueError("Nonfixed text temporal positioning requires segmented prompts and a supported position mode.")
    if seed < 0 or num_steps < 1 or not math.isfinite(guidance) or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Rolling replay requires finite valid sampling settings.")
    if guidance != 1.0 and unconditional_text is None:
        raise ValueError("Rolling replay CFG requires unconditional captions.")
    assert data.x0_tokens_vision is not None and data.num_views_per_vision_item is not None
    plan, num_views = plans[0], data.num_views_per_vision_item[0]
    if policy == "segmented":
        if plan.text_view_ids is None:
            if len(conditional_text) != 1 or (unconditional_text is not None and len(unconditional_text) != 1):
                raise ValueError("A shared prompt must have one text stream.")
            conditional_text = conditional_text * num_views
            unconditional_text = unconditional_text * num_views if unconditional_text is not None else None
            plan = replace(plan, text_view_ids=list(range(num_views)))
            plans = [plan]
        if plan.text_view_ids != list(range(num_views)) or len(conditional_text) != num_views:
            raise ValueError("Segmented prompting requires camera-ordered text streams.")
    if prompt_schedule is not None and (
        len(prompt_schedule.views) != num_views or plan.text_view_ids != list(range(num_views))
    ):
        raise ValueError("Segmented prompting requires one scheduled caption stream per camera, in native view order.")
    device = torch.device(pipeline.tensor_kwargs["device"])
    vision_condition, lidar_condition = (
        len(plan.condition_frame_indexes_vision),
        len(plan.condition_frame_indexes_lidar),
    )
    vision = _initial_target(data.x0_tokens_vision[1], num_views, vision_condition, device)  # [1,Cv,V*Tv,Hv,Wv]
    lidar = (
        _initial_target(data.x0_tokens_lidar[1], 1, lidar_condition, device)
        if plan.has_lidar and data.x0_tokens_lidar is not None
        else None
    )  # [1,Cl,Tl,Hl,Wl] or None
    slots_per_view = vision.shape[2] // num_views
    frame_count = output_frames
    if ring is None:
        frame_count = slots_per_view if output_frames is None else min(output_frames, slots_per_view)
    # A singleton probe resolves the same sensor periods and patch geometry as
    # production packing, without materializing an all-horizon token pack.
    first = JointARChunk(0, (0,), (0,), 1, 1)
    probe = pipeline._pack_input_sequence(
        plans, conditional_text, _chunk_data(data, vision, lidar, num_views, first), torch.zeros(1)
    )  # timestep: [1]
    assert probe.vision is not None
    vision_period = probe.vision.seconds_per_frame[0]
    lidar_period = probe.lidar.seconds_per_frame[0] if probe.lidar is not None else vision_period
    source_fps = pipeline.tokenizer_vision_gen.temporal_compression_factor / vision_period
    if prompt_schedule is not None and not math.isclose(prompt_schedule.fps, source_fps, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Prompt schedule FPS {prompt_schedule.fps} does not match the source clock {source_fps}.")
    negative_schedule = None
    if policy == "segmented":
        if prompt_schedule is None:
            # Native evaluation callbacks may supply one static caption per
            # camera. Give it the actual generated horizon, without requiring
            # a separate schedule file or changing the input media length.
            fps = source_fps
            assert frame_count is not None  # an unbounded horizon requires an explicit schedule
            num_frames = round((frame_count - 1) * vision_period * fps) + 1
            prompt_schedule = RollingPromptSchedule(
                fps=fps,
                num_frames=num_frames,
                views=tuple((RollingPromptSegment(0, num_frames, tuple(tokens)),) for tokens in conditional_text),
                sink_tokens=pipeline.config.rolling_text_sink_tokens,
                special_tokens=pipeline.llm_special_tokens,
                context_before=pipeline.config.rolling_prompt_context_before,
                context_after=pipeline.config.rolling_prompt_context_after,
                media_text_extent=pipeline.config.rolling_media_text_extent,
            )
        if guidance != 1.0:
            assert unconditional_text is not None
            if len(unconditional_text) != num_views:
                raise ValueError("Segmented prompting requires one unconditional text stream per camera.")
            # RF and distilled samplers share serial CFG. The negative branch owns separate
            # KV and a static negative caption; it never reads positive sinks.
            negative_schedule = RollingPromptSchedule(
                fps=prompt_schedule.fps,
                num_frames=prompt_schedule.num_frames,
                views=tuple(
                    (RollingPromptSegment(0, prompt_schedule.num_frames, tuple(tokens)),)
                    for tokens in unconditional_text
                ),
                sink_tokens=0,
                special_tokens=pipeline.llm_special_tokens,
            )
    chunks: list[JointARChunk] | Iterator[JointARChunk]
    if frame_count is None:
        chunks, last_step, max_vision_frames = _unbounded_rgb_chunks(chunk_size), None, chunk_size
    else:
        chunks = joint_ar_chunks(
            vision_frames=frame_count,
            lidar_frames=lidar.shape[2] if lidar is not None else 1,
            vision_seconds_per_frame=vision_period,
            lidar_seconds_per_frame=lidar_period,
            frames_per_chunk=chunk_size,
        )
        if any(not chunk.vision_frames or (lidar is not None and not chunk.lidar_frames) for chunk in chunks):
            raise ValueError("Rolling joint replay requires an aligned horizon with both sensors in every chunk.")
        if prompt_schedule is not None:
            last_timestamp = max(
                (frame_count - 1) * vision_period,
                chunks[-1].lidar_frames[-1] * lidar_period if lidar is not None else 0.0,
            )
            # Validate the complete finite horizon before forwarding its first chunk.
            # Longer schedules may still serve a requested prefix of the input clip.
            prompt_schedule.for_times((last_timestamp,))
        last_step = chunks[-1].step
        max_vision_frames = max(len(chunk.vision_frames) for chunk in chunks)
    token_capacity = sum(math.prod(shape[1:]) * num_views * max_vision_frames for shape in probe.vision.token_shapes)
    if probe.lidar is not None:
        token_capacity += sum(
            math.prod(shape[1:]) * max(len(chunk.lidar_frames) for chunk in chunks)
            for shape in probe.lidar.token_shapes
        )
    flex_backend = getattr(pipeline.net, "flex_backend", None)
    if flex_backend is not None and not getattr(pipeline.net, "teacher_forcing_maskless", False):
        # Flex appends every reserved history slot to the aligned current stream.
        # Pad storage only; cache writes and metadata retain the real token counts.
        kv_alignment = int(flex_backend.block_size[1])
        token_capacity = ((token_capacity + kv_alignment - 1) // kv_alignment) * kv_alignment
    del probe
    cache_chunks = pipeline.config.rolling_kv_cache_chunks
    assert cache_chunks is not None
    post_saturation = (
        RollingPostSaturation(host) if pipeline.config.compile.ar_post_saturation_mode != "default" else None
    )
    static_caption_slots = _MIN_STATIC_CAPTION_SLOTS_PER_VIEW
    if post_saturation is not None and prompt_schedule is not None:
        # Reserve caption-boundary overlap before the first forward. Neighbor
        # context or unusually short segments may require more than two slots.
        for chunk in chunks:
            times = tuple(frame * vision_period for frame in chunk.vision_frames)
            if lidar is not None:
                times += tuple(frame * lidar_period for frame in chunk.lidar_frames)
            documents = prompt_schedule.for_times(times).documents
            static_caption_slots = max(
                static_caption_slots,
                max(sum(doc.view_id == view and not doc.is_sink for doc in documents) for view in range(num_views)),
            )
    texts = [conditional_text] if guidance == 1.0 else [conditional_text, unconditional_text]
    caches = [
        RollingReplayCache(
            num_layers=int(pipeline.net.num_hidden_layers),
            cache_chunks=cache_chunks,
            sink_chunks=pipeline.config.rolling_kv_sink_chunks,
            tokens_per_chunk=token_capacity,
        )
        for _ in texts
    ]
    if prompt_schedule is not None:
        for cache in caches:
            cache.text_sink_layers = [RollingTextSinkLayer() for _ in cache.cache]
    log.info(
        f"Rolling replay: {cache_chunks} history chunks, {pipeline.config.rolling_kv_sink_chunks} sinks, {caches[0].capacity} KV tokens/layer/branch."
    )

    def _finish_chunk(
        chunk: JointARChunk,
        chunk_plan: SequencePlan,
        texts: list[list[list[int]] | None],
        prompts: list[RollingPromptPack | None],
    ) -> GenerationDataClean:
        # Notify the decoder, then refresh and commit the chunk's clean KV from
        # its current control slots unless it is the rollout's last chunk.
        clean_data = _chunk_data(data, vision, lidar, num_views, chunk, ring)
        assert clean_data.x0_tokens_vision is not None
        if on_clean_vision_chunk is not None:
            on_clean_vision_chunk(clean_data.x0_tokens_vision[1])
        if chunk.step != last_step:
            for text, cache, prompt in zip(texts, caches, prompts, strict=True):
                assert text is not None
                clean_pack, request = _build_branch_pack(
                    host,
                    plan=chunk_plan,
                    data=clean_data,
                    text=text,
                    chunk=chunk,
                    cache=cache,
                    clean=True,
                    prompt=prompt,
                )
                token_count = sum(
                    math.prod(shape)
                    for modality in (clean_pack.vision, clean_pack.lidar)
                    if modality is not None
                    for shape in modality.token_shapes
                )
                # Clean refresh bypasses RollingPostSaturation.denoise and stays eager:
                # Post-saturation static compilation is not implemented for clean refresh yet.
                pipeline.denoise(
                    data_batch_packed=clean_pack,
                    memory=cache.writer(step=chunk.step, token_count=token_count, device=device),
                )
                cache.commit(step=chunk.step, token_count=token_count, request=request)
                del clean_pack, request
            if on_cache_update is not None:
                on_cache_update(caches[0])
        return clean_data

    for chunk in chunks:
        prompts: list[RollingPromptPack | None] = [None] * len(caches)
        if prompt_schedule is not None:
            timestamps = tuple(frame * vision_period for frame in chunk.vision_frames)
            if lidar is not None:
                timestamps += tuple(frame * lidar_period for frame in chunk.lidar_frames)
            prompts = [prompt_schedule.for_times(timestamps)]
            if negative_schedule is not None:
                prompts.append(negative_schedule.for_times(timestamps))
            if post_saturation is not None:
                prompts = [
                    prompt.pad_captions(
                        static_caption_slots,
                        pipeline.llm_special_tokens,
                        max_caption_tokens=pipeline.config.rolling_static_caption_max_tokens,
                    )
                    for prompt in prompts
                    if prompt is not None
                ]
            texts = [prompt.text_tokens for prompt in prompts if prompt is not None]
        chunk_plan = replace(
            plan,
            condition_frame_indexes_vision=[0] if vision_condition and chunk.step == 0 else [],
            condition_frame_indexes_lidar=[0] if lidar_condition and chunk.step == 0 else [],
        )
        chunk_length = len(chunk.vision_frames)
        noisy_frames = [index for index, frame in enumerate(chunk.vision_frames) if frame >= vision_condition]
        lidar_indexes = (
            [index for index, frame in enumerate(chunk.lidar_frames) if frame >= lidar_condition]
            if lidar is not None
            else []
        )
        lidar_shape = (1, lidar.shape[1], len(lidar_indexes), *lidar.shape[-2:]) if lidar is not None else (1, 0)
        lidar_size = math.prod(lidar_shape)
        # Whole chunks take one step; emit steps each keep the next emit_latents unfinished latents.
        step_starts = [0] if emit_latents is None or not noisy_frames else list(range(0, chunk_length, emit_latents))
        trail: dict[int, list[torch.Tensor]] = {}  # chunk-local latent -> its input at each pass, each [1,Cv,V,Hv,Wv]
        for start in step_starts:
            final_step = start == step_starts[-1]
            # Re-slice every step: callers redraw the chunk's control slots between emit steps.
            current = _chunk_data(data, vision, lidar, num_views, chunk, ring)
            assert current.x0_tokens_vision is not None
            unfinished = [index for index in noisy_frames if index >= start]
            kept = unfinished if emit_latents is None else unfinished[:emit_latents]
            prefix = [index for index in noisy_frames if index < start]
            vision_indexes = [view * chunk_length + index for view in range(num_views) for index in unfinished]
            prefix_indexes = [view * chunk_length + index for view in range(num_views) for index in prefix]
            vision_shape = (1, vision.shape[1], len(vision_indexes), *vision.shape[-2:])
            vision_size = math.prod(vision_shape)
            if not vision_size + lidar_size:
                break
            # Match the reference joint seed clock; preserve RGB's frame-start
            # seed convention for its separate pre-existing public entry. Emit
            # steps seed by their first unfinished latent.
            sample_index = chunk.step if lidar is not None else chunk.vision_frames[start]
            generator = torch.Generator(device=device).manual_seed(seed + sample_index)
            noise = torch.randn(
                (1, vision_size + lidar_size), device=device, dtype=torch.float32, generator=generator
            )  # [1,Dv+Dl]
            branches = [
                _build_branch_pack(
                    host, plan=chunk_plan, data=current, text=text, chunk=chunk, cache=cache, clean=False, prompt=prompt
                )[0]
                for text, cache, prompt in zip(texts, caches, prompts, strict=True)
                if text is not None
            ]
            passes = [0]
            record = emit_latents is not None and not final_step

            def velocity(noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:  # [1,Dv+Dl], [1,1] -> [1,Dv+Dl]
                predictions: list[torch.Tensor] = []  # each [1,Dv+Dl]
                pinned = None
                if prefix:
                    # Pin each finished latent to its input at this pass of the step that kept it.
                    if any(len(trail[index]) <= passes[0] for index in prefix):
                        raise RuntimeError("Emit steps of one chunk must run the same number of sampler passes.")
                    pinned = torch.stack([trail[index][passes[0]] for index in prefix], dim=3).flatten(
                        2, 3
                    )  # [1,Cv,V*Tvc_prefix,Hv,Wv]
                if record:
                    states = noise[:, :vision_size].reshape(
                        1, vision.shape[1], num_views, len(unfinished), *vision.shape[-2:]
                    )  # [1,Cv,V,Tvc_unfinished,Hv,Wv]
                    for position, index in enumerate(kept):
                        trail.setdefault(index, []).append(states[:, :, :, position].clone())  # [1,Cv,V,Hv,Wv]
                passes[0] += 1
                for pack, cache in zip(branches, caches, strict=True):
                    assert current.x0_tokens_vision is not None
                    noisy_vision = current.x0_tokens_vision[1].clone()  # [1,Cv,V*Tvc,Hv,Wv]
                    noisy_vision[:, :, vision_indexes] = noise[:, :vision_size].reshape(
                        vision_shape
                    )  # [1,Cv,V*Tvc_unfinished,Hv,Wv]
                    if pinned is not None:
                        noisy_vision[:, :, prefix_indexes] = pinned  # [1,Cv,V*Tvc_prefix,Hv,Wv]
                    lidar_items = None
                    if current.x0_tokens_lidar is not None:
                        noisy_lidar = current.x0_tokens_lidar[1].clone()  # [1,Cl,Tlc,Hl,Wl]
                        noisy_lidar[:, :, lidar_indexes] = noise[:, vision_size:].reshape(
                            lidar_shape
                        )  # [1,Cl,Tlc_noisy,Hl,Wl]
                        lidar_items = [current.x0_tokens_lidar[0], noisy_lidar]
                    pipeline._update_inference_pack_template(
                        packed_sequence=pack,
                        noise_x_vision=[current.x0_tokens_vision[0], noisy_vision],
                        noise_x_lidar=lidar_items,
                        noise_x_radar=None,
                        noise_x_action=None,
                        noise_x_sound=None,
                        timestep=timestep,  # [1,1]
                    )
                    if post_saturation is None:
                        output = pipeline.denoise(data_batch_packed=pack, memory=cache.read())
                    else:
                        output = post_saturation.denoise(
                            pack,
                            cache.read(),
                            # The rolling window is full once cache_chunks preceding chunks are cached.
                            saturated=chunk.step >= cache.cache_chunks,
                        )
                    values = [output["preds_vision"][1][:, :, vision_indexes].reshape(1, -1)]  # each [1,Dv]
                    if lidar is not None:
                        values.append(output["preds_lidar"][1][:, :, lidar_indexes].reshape(1, -1))  # [1,Dl]
                    predictions.append(torch.cat(values, dim=1))  # [1,Dv+Dl]
                if len(predictions) == 1:
                    return predictions[0]  # [1,Dv+Dl]
                return predictions[1] + guidance * (predictions[0] - predictions[1])  # [1,Dv+Dl]

            denoised = host._run_ar_sampler(
                velocity,
                noise,
                sampler_mode=sampler_mode,
                num_steps=num_steps,
                shift=shift,
                seed=seed,
                sample_idx=sample_index,
                # Frame-aware schedules fall back to the global schedule without a
                # frame count. Per-frame schedules depend only on the frame index,
                # so an unbounded run passes the shortest horizon that covers this chunk.
                num_frames=frame_count if frame_count is not None else chunk.vision_frames[-1] + 1,
                distilled_num_steps=distilled_num_steps,
                schedule_frame_idx=chunk.vision_frames[0],
            )  # [1,Dv+Dl]
            if not torch.isfinite(denoised).all():
                raise FloatingPointError(f"Rolling replay produced nonfinite latents in chunk {chunk.step}.")
            final_vision_indexes = [
                view * slots_per_view + rolling_buffer_slot(chunk.vision_frames[index], ring)
                for view in range(num_views)
                for index in kept
            ]
            vision[:, :, final_vision_indexes] = (
                denoised[:, :vision_size]
                .reshape(1, vision.shape[1], num_views, len(unfinished), *vision.shape[-2:])[:, :, :, : len(kept)]
                .flatten(2, 3)
            )  # [1,Cv,V*Tvc_kept,Hv,Wv]
            if lidar is not None:
                final_lidar_indexes = [frame for frame in chunk.lidar_frames if frame >= lidar_condition]
                lidar[:, :, final_lidar_indexes] = denoised[:, vision_size:].reshape(
                    lidar_shape
                )  # [1,Cl,Tlc_noisy,Hl,Wl]
            branches.clear()  # release the step's packs before the next step builds its own
            if final_step or emit_latents is None:
                break
            yield {"vision": vision[:, :, final_vision_indexes]}  # [1,Cv,V*Tvc_kept,Hv,Wv]
        trail.clear()
        if emit_latents is not None and noisy_frames and chunk.step != last_step:
            # Defer the clean refresh and KV commit: the caller runs the yielded
            # commit before redrawing control slots, and before the next advance.
            # "pending", then "running", then "done". A commit that raised stays
            # "running", so neither a retry nor the next advance can skip its chunk.
            state = ["pending"]

            def commit(
                chunk: JointARChunk = chunk,
                chunk_plan: SequencePlan = chunk_plan,
                texts: list[list[list[int]] | None] = texts,
                prompts: list[RollingPromptPack | None] = prompts,
                state: list[str] = state,
            ) -> None:
                if state[0] != "pending":
                    raise RuntimeError(f"The chunk's KV commit is not pending ({state[0]}).")
                state[0] = "running"
                with torch.no_grad():  # the caller's grad mode, not the generator's, applies here
                    _finish_chunk(chunk, chunk_plan, texts, prompts)
                state[0] = "done"

            yield {"vision": vision[:, :, final_vision_indexes], "commit": commit}  # [1,Cv,V*Tvc_kept,Hv,Wv]
            if state[0] != "done":
                raise RuntimeError("Run the yielded commit to completion before advancing the rollout.")
            continue
        clean_data = _finish_chunk(chunk, chunk_plan, texts, prompts)
        assert clean_data.x0_tokens_vision is not None
        if emit_latents is not None and noisy_frames:
            result = {"vision": vision[:, :, final_vision_indexes]}  # [1,Cv,V*Tvc_kept,Hv,Wv]
        else:
            result = {"vision": clean_data.x0_tokens_vision[1]}  # [1,Cv,V*Tvc,Hv,Wv]
        if clean_data.x0_tokens_lidar is not None:
            result["lidar"] = clean_data.x0_tokens_lidar[1]  # [1,Cl,Tlc,Hl,Wl]
        yield result


def sample_rolling_joint_transfer_ar(
    host: ARMultiviewRollingHost,
    *,
    plans: list[SequencePlan],
    data: GenerationDataClean,
    conditional_text: list[list[int]],
    unconditional_text: list[list[int]] | None,
    guidance: float,
    seed: int,
    num_steps: int,
    shift: float,
    sampler_mode: Literal["rf", "distilled"],
    distilled_num_steps: int | None,
    prompt_schedule: RollingPromptSchedule | None = None,
) -> dict[str, list[torch.Tensor]]:  # vision [1,Cv,V*Tv,Hv,Wv], lidar [1,Cl,Tl,Hl,Wl]
    """Collect chunks in the existing joint API's camera-major output layout."""
    assert data.num_views_per_vision_item is not None
    views = data.num_views_per_vision_item[0]
    rgb_parts: list[torch.Tensor] = []  # each [1,Cv,V,Tvc,Hv,Wv]
    lidar_parts: list[torch.Tensor] = []  # each [1,Cl,Tlc,Hl,Wl]
    for part in iter_rolling_transfer_ar(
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
    ):
        rgb = part["vision"]  # [1,Cv,V*Tvc,Hv,Wv]
        rgb_parts.append(rgb.reshape(1, rgb.shape[1], views, -1, *rgb.shape[-2:]))  # [1,Cv,V,Tvc,Hv,Wv]
        lidar_parts.append(part["lidar"])  # [1,Cl,Tlc,Hl,Wl]
    vision = torch.cat(rgb_parts, dim=3).flatten(2, 3)  # [1,Cv,V*Tv,Hv,Wv]
    return {"vision": [vision], "lidar": [torch.cat(lidar_parts, dim=2)]}  # lidar [1,Cl,Tl,Hl,Wl]
