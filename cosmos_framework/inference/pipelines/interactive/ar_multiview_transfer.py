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

"""Multiview Transfer AR loop of the route driver (RF-032-4 T4c-A: the camera-major Sim-Auto causal path).

Moved from main T ``projects/cosmos3/cosmos3/models/utils/multiview_ar.py``: ``iter_samples_multiview_transfer_autoregressive``
(:1887-2165), ``generate_multiview_transfer_ar_chunk`` (:1805-1886), ``_iter_multiview_logical_frames`` (:1711-1741) and
``_submit_multiview_conditioned_prefix`` (:1772-1804). ``multiview_conditioned_prefix_length`` (:1744-1769) already lives on the route
(``model/mot/causal/multiview_ar.py``) and is imported. The two ``OmniMoTCausalModel`` forwarders
(``_iter_samples_multiview_transfer_autoregressive`` :2910-2944, ``_generate_multiview_transfer_ar_chunk`` :2870-2909) disappear: the
executor host has no model class between the driver and the backend. The driver's dispatch (``ar_video.py``, adaptation A3) calls
:func:`iter_multiview_transfer_ar` where the original called the forwarder (:2083-2101).

Declared adaptations (task record RF-032-4 section 29; no numerics change):
- M1 host: the legacy ``host`` (``OmniMoTCausalModel``) is the executor ``host`` (:class:`ARMultiviewTransferHost`); pipeline state is
  read through ``host.pipeline`` (``config``, ``net``, ``tensor_kwargs``, ``device``, ``parallel_dims``, ``denoise``,
  ``_uses_multiview_replay_kv``, ``_get_teacher_forcing_kv_implementation``, ``_get_teacher_forcing_replay_policy``). The backend
  comes from ``host._make_multiview_transfer_ar_backend()`` (G11); the three AR sampler members (``_set_ar_vision_noise``,
  ``_predict_ar_velocity_with_cfg``, ``_run_ar_sampler``) are executor members on the route (``ar_generation.py``) and are called
  bound where the original called ``OmniMoTCausalModel.<name>(host, ...)`` unbound.
- M2 inputs: the data-batch prep of :1899-1964 (``build_sequence_plans_from_data_batch``, ``_per_view_caption_groups``,
  ``_apply_inference_caption_plan``, ``get_data_and_condition``, ``_release_inference_raw_vision``, ``_get_inference_text_tokens``)
  is the executor prep's (D-T4c-4, Area A); the loop receives :class:`ARGenerationInputs` with ``gen_data_clean`` (the
  ``[control, target]`` camera-major items), the per-view ``cond_text_tokens`` / ``uncond_text_tokens`` and ``sequence_plans`` (the plans
  after the caption plan, ``text_view_ids`` set), and keeps every structural validation of :1917-1952 on those objects. The CP broadcast
  of the encoded items under ``multiview_maskless_kv`` (:1937-1940) stays in the loop (inert at CP=1).
- M3 ``_iter_ar_chunk_ranges`` through :func:`ar_video._chunk_ranges` (G12 home ``cosmos_framework.generation.autoregressive.chunk_ranges``; A5).
- M4 ``_broadcast_seed`` is :func:`ar_video._broadcast_seed` (device parameter, A6).
- M5 the rolling-replay branch (:1977-2004, ``config.rolling_kv_cache_chunks``) dispatches to ``ar_multiview_rolling.py`` (T4c-A2) with
  the original's guards; the prompt schedule is read from the prepared inputs (``ARGenerationInputs.rolling_prompt_schedule``, Area A's
  prep arm) instead of ``data_batch.get("rolling_prompt_schedule")``.
- M6 the ``_on_ar_inputs_prepared`` benchmark hook (:1968-1971) rode on the data batch, which no longer reaches the loop; dropped
  (ordinary inference installs none).
- M7 ``MultiviewARMemoryState`` from its landed home (``model/mot/causal/kv_cache.py``, exact-import row); the ``_ARBranch`` literal of
  ``trainer/pipelines/interactive/ar_layout.py:36`` is restated locally (the inference layer imports no trainer module); the lazy
  ``OmniMoTCausalModel`` imports of :1904 / :1827 are gone with the class.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol

import torch
import torch.distributed as dist

from cosmos_framework.contracts.inference import ARGenerationInputs
from cosmos_framework.data.generator.processors.multiview import slice_camera_major_frames
from cosmos_framework.inference.pipelines.interactive.ar_video import _broadcast_seed, _chunk_ranges
from cosmos_framework.model.mot.causal.kv_cache import (
    MultiviewARMemoryState,  # exact import (refactor_rules: inference_exact_imports)
)
from cosmos_framework.model.mot.causal.multiview_ar import (
    multiview_conditioned_prefix_length,  # exact import (same row)
)
from cosmos_framework.parallelism.context import context_parallel_broadcast_tensor_list

if TYPE_CHECKING:
    from cosmos_framework.contracts.representation import PackedSequencePort as PackedSequence

_ARBranch = Literal[
    "conditional", "unconditional"
]  # M7: the ``ar_layout.py:36`` alias, restated (inference imports no trainer module)


class ARMultiviewTransferHost(Protocol):
    """The executor surface the multiview loop calls (``contracts.inference.ARVideoExecutorPort`` members; type-only, plan section 12.2).

    ``pipeline`` carries the pipeline-side state the original read on ``self`` (M1); the backend returned by
    ``_make_multiview_transfer_ar_backend`` is the landed ``MultiviewTransferARBackend`` whose members the loop uses are listed on
    ``contracts.inference.MultiviewARBackendPort``.
    """

    pipeline: Any

    def prepare_multiview_transfer_ar_batch(
        self, data_batch: dict[str, Any]
    ) -> tuple[list[Any], list[list[str]], Any]: ...

    def _make_multiview_transfer_ar_backend(self) -> Any: ...

    def _set_ar_vision_noise(
        self, packed_seq: PackedSequence, vision_latent: torch.Tensor, timestep: torch.Tensor, *, batched: bool = False
    ) -> None: ...

    def _predict_ar_velocity_with_cfg(
        self,
        *,
        noise_x: torch.Tensor,
        timestep: torch.Tensor,
        vision_shape: torch.Size,
        packed_seq: PackedSequence,
        packed_seq_uncond: PackedSequence | None,
        guidance: float,
        normalize_cfg: bool,
        run_branch: Callable[[PackedSequence, torch.Tensor, torch.Tensor, _ARBranch], torch.Tensor],
    ) -> torch.Tensor: ...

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


def _iter_multiview_logical_frames(
    vision_latent: torch.Tensor,
    *,
    num_views: int,
) -> Generator[torch.Tensor, None, None]:  # vision_latent: [B,C,V*T,H,W], yields [B,C,V,H,W]
    """Yield one camera-major latent time step across all views at a time."""
    if num_views < 1:
        raise ValueError(f"num_views must be positive, got {num_views}.")
    if vision_latent.ndim != 5:
        raise ValueError(f"Expected multiview latent rank 5, got shape {tuple(vision_latent.shape)}.")
    flat_frame_count = int(vision_latent.shape[2])
    if flat_frame_count % num_views != 0:
        raise ValueError(f"Camera-major latent length {flat_frame_count} must be divisible by num_views={num_views}.")
    frames_per_view = flat_frame_count // num_views
    vision_by_view = vision_latent.reshape(  # [B,C,V,T,H,W]
        vision_latent.shape[0],
        vision_latent.shape[1],
        num_views,
        frames_per_view,
        vision_latent.shape[3],
        vision_latent.shape[4],
    )
    for frame_idx in range(frames_per_view):
        logical_frame = vision_by_view[:, :, :, frame_idx : frame_idx + 1].reshape(  # [B,C,V,H,W]
            vision_latent.shape[0],
            vision_latent.shape[1],
            num_views,
            vision_latent.shape[3],
            vision_latent.shape[4],
        )
        yield logical_frame


def _submit_multiview_conditioned_prefix(
    target_latent: torch.Tensor,
    *,
    num_views: int,
    frames_per_view: int,
    condition_count: int,
    output_frames: int,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None,
) -> torch.Tensor | None:  # target_latent: [B,C,V*T,H,W], returns [B,C,V*T_prefix,H,W] or None
    """Return the camera-major conditioned prefix and optionally submit it for decode."""
    if condition_count == 0:
        return None
    if num_views < 1 or frames_per_view < 1:
        raise ValueError(f"Expected positive multiview dimensions, got V={num_views}, T={frames_per_view}.")
    if target_latent.ndim != 5 or target_latent.shape[2] != num_views * frames_per_view:
        raise ValueError(
            "Expected camera-major target shape [B,C,V*T,H,W], "
            f"got {tuple(target_latent.shape)} for V={num_views}, T={frames_per_view}."
        )
    if not 0 <= condition_count <= frames_per_view:
        raise ValueError(f"condition_count must be in [0, {frames_per_view}], got {condition_count}.")
    if not 1 <= output_frames <= frames_per_view:
        raise ValueError(f"output_frames must be in [1, {frames_per_view}], got {output_frames}.")

    prefix_frame_count = min(condition_count, output_frames)
    conditioned_prefix = slice_camera_major_frames(
        target_latent, num_views, 0, prefix_frame_count
    )  # [B,C,V*T_prefix,H,W]
    if on_clean_vision_chunk is not None:
        on_clean_vision_chunk(conditioned_prefix)
    return conditioned_prefix


def generate_multiview_transfer_ar_chunk(
    host: ARMultiviewTransferHost,
    *,
    cond_pack: PackedSequence,
    uncond_pack: PackedSequence | None,
    cond_cache: list[tuple[torch.Tensor, torch.Tensor] | None],
    uncond_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None,
    curr_vision_latent: torch.Tensor,  # [1,C,V*chunk_len,H,W]
    guidance: float,
    num_steps: int,
    shift: float,
    seed: int,
    chunk_start: int,
    num_frames: int,
    normalize_cfg: bool,
    sampler_mode: str,
    distilled_num_steps: int | None,
    memory_seq_len: int,
) -> torch.Tensor:  # [1,C,V*chunk_len,H,W]
    """Denoise one synchronized multiview chunk against the cached K/V suffix."""
    pipeline = host.pipeline  # M1
    cond_memory = MultiviewARMemoryState(
        num_layers=pipeline.net.num_hidden_layers,
        memory_seq_len=memory_seq_len,
        cache=cond_cache,
    )
    uncond_memory = (
        MultiviewARMemoryState(
            num_layers=pipeline.net.num_hidden_layers,
            memory_seq_len=memory_seq_len,
            cache=uncond_cache,
        )
        if uncond_cache is not None
        else None
    )

    def run_branch(
        pack: PackedSequence,
        noise_vision: torch.Tensor,  # [1,C,V*chunk_len,H,W]
        timestep: torch.Tensor,  # [1,1]
        branch: _ARBranch,
    ) -> torch.Tensor:  # [1,C,V*chunk_len,H,W]
        host._set_ar_vision_noise(pack, noise_vision, timestep)
        cfgp_enabled = pipeline.parallel_dims is not None and pipeline.parallel_dims.cfgp_enabled
        # Under CFGP each rank has one branch-local cache in ``cond_memory``.
        memory = cond_memory if cfgp_enabled or branch == "conditional" else uncond_memory
        assert memory is not None
        output = pipeline.denoise(data_batch_packed=pack, memory=memory)
        return torch.stack(output["preds_vision"])  # [1,C,V*chunk_len,H,W]

    def velocity_fn(noise_x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return host._predict_ar_velocity_with_cfg(
            noise_x=noise_x,
            timestep=timestep,
            vision_shape=curr_vision_latent.shape,
            packed_seq=cond_pack,
            packed_seq_uncond=uncond_pack,
            guidance=guidance,
            normalize_cfg=normalize_cfg,
            run_branch=run_branch,
        )  # [1,N_tokens_flat]

    initial_noise = curr_vision_latent.flatten(start_dim=1)  # [1,N_tokens_flat]
    denoised_flat = host._run_ar_sampler(
        velocity_fn,
        initial_noise,
        sampler_mode=sampler_mode,
        num_steps=num_steps,
        shift=shift,
        seed=seed,
        sample_idx=chunk_start,
        num_frames=num_frames,
        distilled_num_steps=distilled_num_steps,
    )  # [1,N_tokens_flat]
    return denoised_flat.reshape(curr_vision_latent.shape)  # [1,C,V*chunk_len,H,W]


@torch.no_grad()
def iter_multiview_transfer_ar(
    host: ARMultiviewTransferHost,
    inputs: ARGenerationInputs | None = None,
    *,
    data_batch: dict[str, Any] | None = None,
    caption_groups: list[list[str]] | None = None,
    has_negative_prompt: bool = False,
    guidance: float,
    seed: int,
    num_steps: int,
    shift: float,
    normalize_cfg: bool,
    sampler_mode: str,
    distilled_num_steps: int | None,
    sync_num_frames_across_ranks: bool,
    sync_process_group: Any | None,
    max_num_frames: int | None,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None,
) -> Generator[dict[str, Any], torch.Tensor | None, None]:
    """Generate the target for a two-item camera-major multiview transfer sample."""
    pipeline = host.pipeline  # M1
    if inputs is None or data_batch is None:
        if not pipeline._uses_multiview_replay_kv():
            raise ValueError("Multiview transfer AR requires replayed two-way multiview teacher-forcing configuration.")
        if pipeline.config.action_gen or pipeline.config.sound_gen:
            raise ValueError("Multiview transfer AR supports vision-only models.")
    if inputs is None:
        sequence_plans, caption_groups, gen_data_clean = host.prepare_multiview_transfer_ar_batch(data_batch)
    else:
        sequence_plans = getattr(inputs, "sequence_plans", None)  # M2: the prepared plans (caption plan applied)
        if data_batch is None:
            if sequence_plans is None:
                raise ValueError(
                    "Multiview transfer AR requires the prepared sequence plans (ARGenerationInputs.sequence_plans; RF-032-4 T4c-A, D-T4c-4)."
                )
            if len(sequence_plans) != 1:
                raise ValueError(f"Multiview transfer AR requires batch_size=1, got {len(sequence_plans)} samples.")
        gen_data_clean = inputs.gen_data_clean  # M2
    if gen_data_clean.x0_tokens_vision is None or len(gen_data_clean.x0_tokens_vision) != 2:
        num_items = 0 if gen_data_clean.x0_tokens_vision is None else len(gen_data_clean.x0_tokens_vision)
        raise ValueError(f"Multiview transfer AR requires [control, target], got {num_items} vision items.")
    # Match joint inference: all CP shards must read the owner's encoded
    # controls and conditioned targets, even when local VAE results differ.
    if pipeline._get_teacher_forcing_kv_implementation() == "multiview_maskless_kv":
        context_parallel_broadcast_tensor_list(
            gen_data_clean.x0_tokens_vision, pipeline.parallel_dims
        )  # each [1,C,V*T,H,W]
    if gen_data_clean.num_vision_items_per_sample != [2]:
        raise ValueError(
            "Multiview transfer AR requires one sample with exactly two vision items; "
            f"got {gen_data_clean.num_vision_items_per_sample}."
        )
    if gen_data_clean.num_views_per_vision_item is None or len(gen_data_clean.num_views_per_vision_item) != 2:
        raise ValueError("Multiview transfer AR requires per-camera VAE metadata for both vision items.")
    num_views = gen_data_clean.num_views_per_vision_item[0]
    if gen_data_clean.num_views_per_vision_item != [num_views, num_views]:
        raise ValueError(f"Control and target must use the same views, got {gen_data_clean.num_views_per_vision_item}.")
    control_latent, target_latent = gen_data_clean.x0_tokens_vision
    if control_latent.shape != target_latent.shape:
        raise ValueError(
            f"Control and target latent shapes must match, got {control_latent.shape} and {target_latent.shape}."
        )
    if target_latent.shape[2] % num_views != 0:
        raise ValueError(f"Target latent_t={target_latent.shape[2]} is not divisible by {num_views} views.")
    frames_per_view = target_latent.shape[2] // num_views
    output_frames = frames_per_view if max_num_frames is None else min(frames_per_view, max_num_frames)
    if output_frames < 1:
        raise ValueError(f"max_num_frames must leave at least one frame, got {max_num_frames}.")
    if sync_num_frames_across_ranks and dist.is_available() and dist.is_initialized():
        frame_count = torch.tensor([output_frames], device=target_latent.device, dtype=torch.long)  # [1]
        dist.all_reduce(frame_count, op=dist.ReduceOp.MIN, group=sync_process_group)
        output_frames = int(frame_count.item())

    if data_batch is None:
        cond_text_tokens, uncond_text_tokens = inputs.cond_text_tokens, inputs.uncond_text_tokens  # M2
    else:
        cond_text_tokens, uncond_text_tokens = pipeline._get_inference_text_tokens(
            data_batch, has_negative_prompt, caption_groups
        )
    if data_batch is None and cond_text_tokens is None:
        raise ValueError("Multiview transfer AR requires the prepared conditional text tokens (one caption per view).")
    if data_batch is not None:
        on_inputs_prepared: Callable[[], None] | None = data_batch.pop("_on_ar_inputs_prepared", None)
        if on_inputs_prepared is not None:
            on_inputs_prepared()
    cfgp_enabled = pipeline.parallel_dims is not None and pipeline.parallel_dims.cfgp_enabled
    if cfgp_enabled:
        seed = _broadcast_seed(
            [seed],
            pipeline.parallel_dims.cfgp_mesh.get_group(),
            pipeline.parallel_dims.cfgp_rank,
            device=pipeline.device,
        )[0]  # M4
    cfg_active = guidance != 1.0 or cfgp_enabled
    if getattr(pipeline.config, "rolling_kv_cache_chunks", None) is not None:
        # The rolling-KV branch (:1977-2004): T4c-A2's ``ar_multiview_rolling.py`` (the original's lazy import of
        # ``rolling_kv.rolling_transfer_ar``); prepared requests use their inputs (R3), while raw requests
        # read the batch at the source call site, after the inputs-prepared hook.
        from cosmos_framework.inference.pipelines.interactive.ar_multiview_rolling import (
            iter_rolling_transfer_ar,
        )

        if normalize_cfg and cfg_active:
            raise ValueError("Rolling replay requires normalize_cfg=False when guidance is active.")
        if sampler_mode not in ("rf", "distilled"):
            raise ValueError("Rolling replay sampler_mode must be rf or distilled.")
        for part in iter_rolling_transfer_ar(
            host,
            plans=sequence_plans,
            data=gen_data_clean,
            conditional_text=cond_text_tokens,
            unconditional_text=uncond_text_tokens,
            guidance=guidance,
            seed=seed,
            num_steps=num_steps,
            shift=shift,
            sampler_mode=sampler_mode,
            distilled_num_steps=distilled_num_steps,
            output_frames=output_frames,
            on_clean_vision_chunk=on_clean_vision_chunk,
            prompt_schedule=(
                data_batch.get("rolling_prompt_schedule")
                if data_batch is not None
                else getattr(inputs, "rolling_prompt_schedule", None)
            ),
        ):
            for frame in _iter_multiview_logical_frames(part["vision"], num_views=num_views):
                yield {"vision": frame}
        return
    fps_vision = gen_data_clean.fps_vision.tolist() if gen_data_clean.fps_vision is not None else [24.0]
    backend = host._make_multiview_transfer_ar_backend()

    def build_prefill_pack(
        text_tokens: list[list[int]],
        *,
        materialized_target_frame_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> PackedSequence:
        return backend.build_prefill_pack(
            sequence_plans=sequence_plans,
            gen_data_clean=gen_data_clean,
            text_tokens=text_tokens,
            materialized_target_frame_ranges=materialized_target_frame_ranges,
        )

    cond_prefill = build_prefill_pack(
        cond_text_tokens,
        materialized_target_frame_ranges=[],
    )
    assert cond_prefill.vision is not None
    target_condition_mask = cond_prefill.vision.condition_mask[1]  # [V*T,1,1]
    condition_count = multiview_conditioned_prefix_length(
        target_condition_mask,
        num_views=num_views,
        frames_per_view=frames_per_view,
    )
    generated_target = target_latent.to(**pipeline.tensor_kwargs).clone()  # [1,C,V*T,H,W]
    gen_data_clean.x0_tokens_vision[1] = generated_target
    materialized_condition_count = min(condition_count, output_frames)
    session = backend.create_session(
        prefill_pack=cond_prefill,
        num_views=num_views,
        frames_per_view=frames_per_view,
        condition_count=materialized_condition_count,
        cfg_active=cfg_active,
        cfgp_enabled=cfgp_enabled,
        text_view_ids=sequence_plans[0].text_view_ids,
    )

    controls_read_rgb = pipeline._get_teacher_forcing_replay_policy().controls_read_strict_past_clean_rgb
    if not controls_read_rgb:
        uncond_prefill = None
        if cfg_active:
            assert uncond_text_tokens is not None
            uncond_prefill = build_prefill_pack(
                uncond_text_tokens,
                materialized_target_frame_ranges=[],
            )
        backend.capture_control_cache(
            session=session,
            conditional_pack=cond_prefill,
            unconditional_pack=uncond_prefill,
        )

    conditioned_prefix = _submit_multiview_conditioned_prefix(
        generated_target,
        num_views=num_views,
        frames_per_view=frames_per_view,
        condition_count=condition_count,
        output_frames=output_frames,
        on_clean_vision_chunk=on_clean_vision_chunk,
    )
    if conditioned_prefix is not None:
        for prefix_frame in _iter_multiview_logical_frames(conditioned_prefix, num_views=num_views):
            yield {"vision": prefix_frame}
    for chunk_start, chunk_end in _chunk_ranges(
        condition_count, output_frames, pipeline.config.teacher_forcing_frames_per_chunk
    ):  # M3
        chunk_len = chunk_end - chunk_start
        if controls_read_rgb:
            backend.prime_control_cache(
                session=session,
                sequence_plans=sequence_plans,
                gen_data_clean=gen_data_clean,
                conditional_text_tokens=cond_text_tokens,
                unconditional_text_tokens=uncond_text_tokens,
            )
        memory_layout = backend.build_memory_layout(session)
        noise_generator = torch.Generator(device=target_latent.device).manual_seed(seed + chunk_start)
        chunk_noise = torch.empty(
            (
                1,
                target_latent.shape[1],
                num_views * chunk_len,
                target_latent.shape[3],
                target_latent.shape[4],
            ),
            device=target_latent.device,
            dtype=pipeline.tensor_kwargs["dtype"],
        ).normal_(generator=noise_generator)  # [1,C,V*chunk_len,H,W]
        cond_pack = backend.build_current_pack(
            vision_latent=chunk_noise,
            text_tokens=cond_text_tokens,
            text_view_ids=session.text_view_ids,
            vision_view_ids=session.target_view_ids,
            fps_vision=fps_vision,
            num_views=num_views,
            frames_per_view=frames_per_view,
            chunk_start=chunk_start,
            memory_layout=memory_layout,
            current_role="current_target",
        )
        uncond_pack = (
            backend.build_current_pack(
                vision_latent=chunk_noise,
                text_tokens=uncond_text_tokens,
                text_view_ids=session.text_view_ids,
                vision_view_ids=session.target_view_ids,
                fps_vision=fps_vision,
                num_views=num_views,
                frames_per_view=frames_per_view,
                chunk_start=chunk_start,
                memory_layout=memory_layout,
                current_role="current_target",
            )
            if cfg_active
            else None
        )
        denoised_chunk = generate_multiview_transfer_ar_chunk(
            host,
            cond_pack=cond_pack,
            uncond_pack=uncond_pack,
            cond_cache=session.conditional_cache,
            uncond_cache=session.unconditional_cache,
            curr_vision_latent=chunk_noise,
            guidance=guidance,
            num_steps=num_steps,
            shift=shift,
            seed=seed,
            chunk_start=chunk_start,
            num_frames=output_frames,
            normalize_cfg=normalize_cfg,
            sampler_mode=sampler_mode,
            distilled_num_steps=distilled_num_steps,
            memory_seq_len=session.memory_seq_len,
        )
        backend.scatter_chunk(
            generated_target,
            denoised_chunk,
            num_views=num_views,
            frames_per_view=frames_per_view,
            chunk_start=chunk_start,
            chunk_end=chunk_end,
        )
        if on_clean_vision_chunk is not None:
            on_clean_vision_chunk(denoised_chunk)

        if chunk_end < output_frames:
            backend.commit_clean_chunk(
                session=session,
                denoised_chunk=denoised_chunk.to(**pipeline.tensor_kwargs),  # [1,C,V*chunk_len,H,W]
                chunk_start=chunk_start,
                chunk_end=chunk_end,
                conditional_text_tokens=cond_text_tokens,
                unconditional_text_tokens=uncond_text_tokens,
                fps_vision=fps_vision,
            )

        # Expose progress after the chunk is ready for future AR steps. Each
        # event represents one latent time step across every synchronized view.
        for output_frame in _iter_multiview_logical_frames(denoised_chunk, num_views=num_views):
            yield {"vision": output_frame}


@torch.no_grad()
def iter_multiview_transfer_ar_from_batch(
    self,
    *,
    data_batch: dict,
    guidance: float,
    seed: int,
    num_steps: int,
    shift: float,
    normalize_cfg: bool,
    sampler_mode: str,
    distilled_num_steps: int | None,
    sync_num_frames_across_ranks: bool,
    sync_process_group: Any | None,
    max_num_frames: int | None,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None,
    has_negative_prompt: bool,
) -> Generator[dict[str, Any], torch.Tensor | None, None]:
    """Generate the target for a two-item camera-major multiview transfer sample."""
    yield from iter_multiview_transfer_ar(
        self,
        data_batch=data_batch,
        guidance=guidance,
        seed=seed,
        num_steps=num_steps,
        shift=shift,
        normalize_cfg=normalize_cfg,
        sampler_mode=sampler_mode,
        distilled_num_steps=distilled_num_steps,
        sync_num_frames_across_ranks=sync_num_frames_across_ranks,
        sync_process_group=sync_process_group,
        max_num_frames=max_num_frames,
        on_clean_vision_chunk=on_clean_vision_chunk,
        has_negative_prompt=has_negative_prompt,
    )
