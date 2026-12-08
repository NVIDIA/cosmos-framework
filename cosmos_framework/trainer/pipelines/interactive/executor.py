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

"""Interactive causal training executor: Teacher Forcing replay memory, MoBA and chunkwise TF on the shared MoT executor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from typing_extensions import override

from cosmos_framework.contracts.inference import ARGenerationInputs
from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.data.sequence_packing.interactive.caption_prompts import (
    resolve_text_system_prompt,
)
from cosmos_framework.datasets.generator.augmentors.text_tokenizer import TEXT_SYSTEM_PROMPT_KEY
from cosmos_framework.model.mot.causal.kv_cache import (
    ARMemoryState,
    DualKVCache,
    TeacherForcingMemoryState,
)
from cosmos_framework.trainer.pipelines.interactive.ar_generation import InteractiveARGenerationOps
from cosmos_framework.trainer.pipelines.interactive.ar_inputs import (
    prepare_ar_generation_inputs,
    prepare_multiview_transfer_ar_batch,
    prepare_single_view_ar_batch,
)
from cosmos_framework.trainer.pipelines.interactive.ar_layout import InteractiveARScheduleOps
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor


class GaussianBellTrainTimeWeight:
    """Interactive-local rCM-style RF time weighting."""

    def __init__(self, noise_scheduler: Any):
        self.noise_scheduler = noise_scheduler

    def __call__(self, t: torch.Tensor, tensor_kwargs: dict) -> torch.Tensor:  # t: [B] or [T], returns [B] or [T]
        del tensor_kwargs
        t_rf = t / float(self.noise_scheduler.config.num_train_timesteps)  # [B] or [T]
        floor = torch.exp(torch.tensor(-0.5, device=t.device, dtype=t.dtype))  # []
        return torch.exp(-2 * (t_rf - 0.5) ** 2) - floor  # [B] or [T]


def _get_context_parallel_num_kv_heads(num_kv_heads: int, parallel_dims: Any | None) -> int:
    """Return the KV heads visible to each CP rank after Ulysses all-to-all."""
    if parallel_dims is None or not getattr(parallel_dims, "cp_enabled", False):
        return num_kv_heads

    cp_size = int(parallel_dims.cp_size)
    kv_head_repeats = max(cp_size // num_kv_heads, 1)
    repeated_kv_heads = num_kv_heads * kv_head_repeats
    if repeated_kv_heads % cp_size != 0:
        raise ValueError(
            f"Repeated KV heads ({repeated_kv_heads}) must be divisible by "
            f"context parallel size ({cp_size}); "
            f"got KV heads={num_kv_heads}, repeats={kv_head_repeats}."
        )
    return repeated_kv_heads // cp_size


class _CausalExecutorHookNames(MoTPipelineExecutor):
    """Legacy hook name of the shared training schedules for the moved Interactive override (logic-free delegate).

    RF-024 moved ``OmniMoTModel.set_up_scheduler_and_sampler`` to ``MoTPipelineExecutor._set_up_training_schedules``.
    The Interactive override keeps its source body, including ``super().set_up_scheduler_and_sampler()``; this base
    forwards that call to the shared implementation.
    """

    def set_up_scheduler_and_sampler(self) -> None:
        return MoTPipelineExecutor._set_up_training_schedules(self)


class InteractiveMoTExecutor(_CausalExecutorHookNames, InteractiveARGenerationOps, InteractiveARScheduleOps):
    """Causal (teacher forcing, diffusion forcing, MoBA) training executor of the Interactive pipeline.

    Also the host of the autoregressive generation steps (``ar_generation.InteractiveARGenerationOps``: the samplers, the
    cache seed, the multiview backend factory; ``ar_layout.InteractiveARScheduleOps``: the few-step schedule) and of the
    shared generation prep (``prepare_generation_inputs``) -- the ``contracts.inference.ARVideoExecutorPort`` every causal
    student's executor implements (RF-032-4 T4 block 1 S2, Liang G11 2026-10-29); ``SelfForcingDMDExecutor`` inherits.
    """

    def _set_up_training_schedules(self) -> None:
        # The shared executor constructor calls this hook; the Interactive override keeps its source name.
        return self.set_up_scheduler_and_sampler()

    @override
    def set_up_scheduler_and_sampler(self) -> None:
        """Install interactive-only RF scheduler extensions without touching VFM."""
        train_time_weight = self.config.rectified_flow_training_config.train_time_weight
        if train_time_weight != "gaussian_bell":
            super().set_up_scheduler_and_sampler()
            return

        self.config.rectified_flow_training_config.train_time_weight = "uniform"
        try:
            super().set_up_scheduler_and_sampler()
        finally:
            self.config.rectified_flow_training_config.train_time_weight = train_time_weight

        for rf_name in (
            "rectified_flow_image",
            "rectified_flow_video",
            "rectified_flow_action",
            "rectified_flow_sound",
        ):
            rectified_flow = getattr(self, rf_name, None)
            if rectified_flow is not None:
                rectified_flow.train_time_weight = GaussianBellTrainTimeWeight(rectified_flow.noise_scheduler)

    @override
    def memory_init_training(
        self,
        gen_data_clean: GenerationDataClean,
        data_batch: dict[str, Any],
        input_text_indexes: list[list[int]],
    ) -> tuple[GenerationDataClean, dict]:
        """Prepare per-step memory info for causal training.

        Optionally removes the control item from transfer samples. The legacy
        path drops trailing latent frames to satisfy the chunkwise-TF constraint;
        the multiview replay path keeps partial camera-major tails and represents them
        in mask metadata. Returns the default (non-rolling) memory info. Rolling
        KV-cache (segment-based) training is not supported.
        """
        del input_text_indexes
        gen_data_clean = self._maybe_drop_teacher_forcing_transfer_control(gen_data_clean, data_batch)
        # Chunkwise TF requires every latent vision clip to satisfy (T - 1) % C == 0.
        # The legacy chunkwise path requires divisibility and therefore drops
        # trailing latent frames in lockstep across modalities. The multiview replay
        # path represents camera-major partial tails explicitly in its mask metadata.
        if not self.pipeline._uses_multiview_replay_kv():
            gen_data_clean = self._truncate_for_chunkwise_tf(gen_data_clean)
            self._assert_chunkwise_tf_shape(gen_data_clean)

        # Keep the exact tokenizer task with its CP owner's cached training payload.
        # Later CP window slots ignore the rank-local raw batch entirely.
        text_system_prompt = resolve_text_system_prompt(data_batch)
        if isinstance(text_system_prompt, (list, tuple)):
            text_system_prompt = list(text_system_prompt)
        return gen_data_clean, {
            TEXT_SYSTEM_PROMPT_KEY: text_system_prompt,
            "skip_text": False,
            "initial_temporal_offset": 0,
            "dual_kv_cache": None,
            "use_rolling_kv_cache": False,
            "frame_idx": 0,
            "segment_idx": 0,
        }

    def _maybe_drop_teacher_forcing_transfer_control(
        self,
        gen_data_clean: GenerationDataClean,
        data_batch: dict[str, Any],
    ) -> GenerationDataClean:
        """Remove the control item for a sampled teacher-forcing transfer step.

        Transfer data reaches this hook as one logical sample containing two
        flattened vision items, ``[control, target]``. Dropping the first item
        after VAE encoding preserves the normalized dataloader contract while
        making the packed sequence genuinely control-free. This hook therefore
        requires the transfer dataloader to keep ``max_samples_per_batch=1``;
        packing multiple transfer samples would require per-sample dropout.
        """
        dropout_rate = self.pipeline.config.teacher_forcing_transfer_control_dropout_rate
        if dropout_rate == 0.0 or self.config.causal_training_strategy != "teacher_forcing":
            return gen_data_clean

        dataset_names_raw = data_batch.get("dataset_name")
        if isinstance(dataset_names_raw, str):
            dataset_names = [dataset_names_raw]
        elif isinstance(dataset_names_raw, (list, tuple)):
            dataset_names = [name for name in dataset_names_raw if isinstance(name, str)]
        else:
            dataset_names = []
        is_transfer_batch = bool(dataset_names) and all(
            name == "video_transfer" or name.startswith(("video_transfer_", "driving_transfer_"))
            for name in dataset_names
        )
        if not is_transfer_batch:
            return gen_data_clean

        vision_items = gen_data_clean.x0_tokens_vision
        if gen_data_clean.num_vision_items_per_sample != [2] or vision_items is None or len(vision_items) != 2:
            raise ValueError(
                "Teacher-forcing transfer control dropout requires max_samples_per_batch=1 and one logical "
                "sample with exactly [control, target] vision items."
            )

        parallel_item_lists = {
            "raw_state_vision": gen_data_clean.raw_state_vision,
            "temporal_positions_vision": gen_data_clean.temporal_positions_vision,
            "num_views_per_vision_item": gen_data_clean.num_views_per_vision_item,
        }
        for field_name, values in parallel_item_lists.items():
            if values is not None and len(values) != 2:
                raise ValueError(
                    "Teacher-forcing transfer control dropout requires two entries in every per-item field; "
                    f"{field_name} has {len(values)}."
                )

        if dropout_rate < 1.0:
            dropout_draw = torch.rand(())  # []
            if dropout_draw.item() >= dropout_rate:
                return gen_data_clean

        gen_data_clean.x0_tokens_vision = [vision_items[-1]]  # list[[B,C,T,H,W]]
        if gen_data_clean.raw_state_vision is not None:
            gen_data_clean.raw_state_vision = [gen_data_clean.raw_state_vision[-1]]  # list[[B,C,T_px,H,W]]
        if gen_data_clean.temporal_positions_vision is not None:
            gen_data_clean.temporal_positions_vision = [gen_data_clean.temporal_positions_vision[-1]]  # list[[T]]
        if gen_data_clean.num_views_per_vision_item is not None:
            gen_data_clean.num_views_per_vision_item = [gen_data_clean.num_views_per_vision_item[-1]]
        gen_data_clean.num_vision_items_per_sample = None
        gen_data_clean.control_weights = None
        return gen_data_clean

    def _is_chunkwise_tf(self) -> bool:
        """True when this step runs chunkwise teacher-forcing attention (``C > 1``)."""
        return self.pipeline.config.teacher_forcing_frames_per_chunk > 1 and self.config.causal_training_strategy in (
            "teacher_forcing",
            "teacher_forcing_dcm",
        )

    def _is_moba_bidirectional_step(self, iteration: int) -> bool:
        """True when ``iteration`` falls in the bidirectional part of the MoBA cycle.

        The cycle runs ``moba_bidirectional_steps`` bidirectional steps first, then
        ``moba_causal_steps`` teacher-forcing steps; (1, 0) and (0, 1) reduce to the
        bidirectional-only and causal-only ablations.
        """
        cycle = self.pipeline.config.moba_bidirectional_steps + self.pipeline.config.moba_causal_steps
        return iteration % cycle < self.pipeline.config.moba_bidirectional_steps

    @override
    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Alternate bidirectional and teacher-forcing steps when MoBA is enabled."""
        if not self.pipeline.config.enable_moba:
            return super().training_step(data_batch, iteration)
        bidirectional_step = self._is_moba_bidirectional_step(iteration)
        self.pipeline._bidirectional_step_active = bidirectional_step
        try:
            output_batch, loss = super().training_step(data_batch, iteration)
        finally:
            self.pipeline._bidirectional_step_active = False
        output_batch["bidirectional_step"] = bidirectional_step
        return output_batch, loss

    @torch.no_grad()
    @override
    def generate_samples_from_batch(self, data_batch: dict, *args: Any, **kwargs: Any) -> dict[str, list[torch.Tensor]]:
        """Run dense MoBA inference with its training-time bidirectional attention.

        Causal-only MoBA (``moba_bidirectional_steps == 0``) never trains with
        full attention, so it keeps the standard causal inference path.
        """
        if not self.pipeline.config.enable_moba or self.pipeline.config.moba_bidirectional_steps == 0:
            return super().generate_samples_from_batch(data_batch, *args, **kwargs)
        self.pipeline._bidirectional_step_active = True
        try:
            return super().generate_samples_from_batch(data_batch, *args, **kwargs)
        finally:
            self.pipeline._bidirectional_step_active = False

    def _truncate_for_chunkwise_tf(self, gen_data_clean: GenerationDataClean) -> GenerationDataClean:
        """Drop trailing frames so every clip satisfies the chunkwise-TF constraint.

        Chunkwise teacher forcing groups latent vision frames into the partition
        ``[1, C, C, ...]`` (``C = teacher_forcing_frames_per_chunk``; latent frame
        0 is its own singleton chunk), so the latent frame count ``T`` must satisfy
        ``(T - 1) % C == 0``. Dataloaders only VAE-align clip lengths (``T``
        arbitrary), so we drop up to ``C - 1`` trailing latent frames here.

        Universal across modalities: each modality is truncated independently from
        its own per-frame layout, so there is no cross-modal index bookkeeping.
        Every modality in a sample encodes the same underlying frame count ``T``
        and is rounded with the same chunk-grid rule, so the truncated tensors
        stay mutually consistent:

        * vision latents ``x0_tokens_vision[i]`` ``[B,C,T,H,W]`` -> ``keep_t`` frames
        * vision pixels  ``raw_state_vision[i]`` -> ``get_pixel_num_frames(keep_t)``
        * action latents ``x0_tokens_action[j]`` contain one or more camera-major
          ``[(T-1)*tcf, D]`` view blocks. Each block is independently truncated to
          ``(keep_t-1)*tcf`` rows (``tcf`` action tokens interleaved per vision
          frame; latent frame 0 is the null-action conditioning frame and is not
          stored). ``raw_state_action`` aliases ``x0_tokens_action`` (action is not
          VAE-encoded), so it follows automatically.

        Sound is packed as a separate, non-chunked split on its own latent rate;
        it is not part of the vision-supertoken chunk grid and needs no truncation
        for chunkwise-TF correctness, so it is left untouched.

        No-op for framewise TF (``C == 1`` -> ``keep_t == T``), non-teacher-forcing
        strategies, or single-frame (image) batches.
        """
        if not self._is_chunkwise_tf() or gen_data_clean.is_image_batch or gen_data_clean.x0_tokens_vision is None:
            return gen_data_clean
        C = self.pipeline.config.teacher_forcing_frames_per_chunk

        def chunk_aligned_frames(latent_t: int) -> int:
            # Largest keep_t <= latent_t with (keep_t - 1) % C == 0 (frame 0 kept).
            return 1 + C * ((latent_t - 1) // C)

        # Vision latents and their matching pixel frames.
        for i, x0 in enumerate(gen_data_clean.x0_tokens_vision):
            latent_t = x0.shape[2]
            keep_t = chunk_aligned_frames(latent_t)
            if keep_t >= latent_t:
                continue
            gen_data_clean.x0_tokens_vision[i] = x0[:, :, :keep_t].contiguous()
            rv = gen_data_clean.raw_state_vision[i] if gen_data_clean.raw_state_vision is not None else None
            if rv is not None:
                keep_pixels = self.pipeline.tokenizer_vision_gen.get_pixel_num_frames(keep_t)
                # Temporal dim is -3 for both [B, C, T, H, W] and [C, T, H, W].
                gen_data_clean.raw_state_vision[i] = rv[..., :keep_pixels, :, :].contiguous()

        # Action latents: tcf rows per vision frame for frames 1..T-1 (frame 0 is
        # the null conditioning frame, not stored), i.e. (T-1)*tcf rows. Round the
        # stored real-action frame count down to the chunk grid; this matches each
        # entry's truncated vision because both round the same T with the same rule.
        # Framewise domain IDs describe those stored real actions, so truncate them
        # in lockstep. The temporal-causal packer adds the null-frame domain prefix
        # later, when it also adds the null action tokens.
        if gen_data_clean.x0_tokens_action is not None:
            tcf = self.pipeline.tokenizer_vision_gen.temporal_compression_factor or 1
            action_domain_ids = gen_data_clean.action_domain_id
            action_view_counts = getattr(gen_data_clean, "num_views_per_action_item", None)
            if action_domain_ids is not None and len(action_domain_ids) != len(gen_data_clean.x0_tokens_action):
                raise ValueError(
                    "Action-domain metadata must have one entry per action tensor before chunkwise-TF truncation; "
                    f"got {len(action_domain_ids)} domain entries for {len(gen_data_clean.x0_tokens_action)} actions."
                )
            if action_view_counts is not None and len(action_view_counts) != len(gen_data_clean.x0_tokens_action):
                raise ValueError(
                    "Action-view metadata must have one entry per action tensor before chunkwise-TF truncation; "
                    f"got {len(action_view_counts)} view counts for {len(gen_data_clean.x0_tokens_action)} actions."
                )
            for j, act in enumerate(gen_data_clean.x0_tokens_action):
                if act is None:
                    continue
                num_views = int(action_view_counts[j]) if action_view_counts is not None else 1
                rows = act.shape[-2]  # num_views*(T-1)*tcf, camera-major
                if num_views < 1 or rows % num_views != 0:
                    raise ValueError(
                        f"Action latents entry {j} has {rows} rows that cannot be divided into "
                        f"num_views_per_action_item={num_views} camera-major blocks."
                    )
                rows_per_view = rows // num_views
                if rows_per_view % tcf != 0:
                    raise ValueError(
                        f"Action latents entry {j} has {rows_per_view} rows per view, not a multiple of "
                        f"temporal_compression_factor={tcf}; cannot chunk-align for chunkwise TF."
                    )
                keep_rows_per_view = C * ((rows_per_view // tcf) // C) * tcf  # (keep_t - 1) * tcf
                if action_domain_ids is not None:
                    domain_ids = action_domain_ids[j]
                    flat_domain_ids = domain_ids.reshape(-1)
                    if flat_domain_ids.numel() not in (1, rows):
                        raise ValueError(
                            f"Action-domain entry {j} must be scalar or have one ID per real action row before "
                            f"chunkwise-TF truncation; got {flat_domain_ids.numel()} IDs for {rows} rows."
                        )
                    if flat_domain_ids.numel() == rows and keep_rows_per_view < rows_per_view:
                        action_domain_ids[j] = (
                            flat_domain_ids.reshape(num_views, rows_per_view)[:, :keep_rows_per_view]
                            .reshape(-1)
                            .contiguous()
                        )
                if keep_rows_per_view < rows_per_view:
                    gen_data_clean.x0_tokens_action[j] = (
                        act.reshape(*act.shape[:-2], num_views, rows_per_view, act.shape[-1])[
                            ..., :keep_rows_per_view, :
                        ]
                        .reshape(*act.shape[:-2], num_views * keep_rows_per_view, act.shape[-1])
                        .contiguous()
                    )

        return gen_data_clean

    def _assert_chunkwise_tf_shape(self, gen_data_clean: GenerationDataClean) -> None:
        """Assert each clip is chunkwise-TF-ready (safety net after truncation).

        Runs after ``_truncate_for_chunkwise_tf`` and should always pass; it guards
        against a clip that truncation cannot fix -- one too short to form even a
        single ``C``-frame body chunk. Requires ``(latent_T - 1) % C == 0`` and
        ``latent_T >= 1 + C`` (one singleton frame plus at least one full chunk).

        No-op for framewise TF (``C == 1``), non-teacher-forcing strategies, or
        single-frame (image) batches. The packed-sequence layout is validated
        again in ``_validate_teacher_forcing_pack``; this is the earlier, clearer
        guard on the raw vision latents.
        """
        if not self._is_chunkwise_tf() or gen_data_clean.is_image_batch or gen_data_clean.x0_tokens_vision is None:
            return
        C = self.pipeline.config.teacher_forcing_frames_per_chunk
        for i, x0 in enumerate(gen_data_clean.x0_tokens_vision):
            latent_t = x0.shape[2]
            if (latent_t - 1) % C != 0 or latent_t < 1 + C:
                raise ValueError(
                    f"Chunkwise teacher forcing requires (latent_T - 1) % {C} == 0 and latent_T >= {1 + C} "
                    f"(latent frame 0 is its own singleton chunk plus at least one full chunk); got "
                    f"latent_T={latent_t} for clip {i}. Clips this short cannot be chunked -- filter them in "
                    "the dataloader."
                )

    @override
    def pre_noise_memory_hook(
        self,
        packed_sequence: PackedSequence,
        gen_data_clean: GenerationDataClean,
        memory_info: dict,
    ) -> dict:
        """Run Pass 1 of teacher forcing: clean forward to capture per-layer K/V.

        Uses a deep copy of the packed sequence so the original remains on CPU
        for the subsequent noise-addition step in ``training_step``.

        Called from OmniMotModel.training_step().
        """
        if self.config.causal_training_strategy != "teacher_forcing":
            return memory_info

        # Bidirectional (full-attention) step of the joint bidirectional/TF
        # recipe: no clean pass, no replayed K/V — the single noisy forward runs
        # with full attention (see the ``denoise`` override).
        if self.pipeline._bidirectional_step_active:
            return memory_info

        self.pipeline._validate_teacher_forcing_pack(packed_sequence)

        tf_memory = self.pipeline._build_clean_tf_cache(
            net=self.pipeline.net,
            packed_sequence=packed_sequence,
            gen_data_clean=gen_data_clean,
            memory_info=memory_info,
            detach_clean_kv=self.pipeline.config.teacher_forcing_detach_clean_kv,
        )
        memory_info["_tf_memory_state"] = tf_memory
        return memory_info

    @override
    def build_memory_state(
        self,
        packed_seq: PackedSequence,
        memory_info: dict,
    ) -> MemoryState | None:
        """Construct the appropriate MemoryState for the current forward pass.

        Dispatch logic:
        - Teacher forcing stashed state → return it directly (already pass 2).
        - ``dual_kv_cache`` present and ``use_ar_rolling`` →
          ``ARMemoryState(for_cuda_graphs=True)``.  Static-shape AR
          inference at frame >= 1 (compile + CG).  The und cache must
          already be populated by a frame-0 prefill that took the
          dynamic-shape ``ARMemoryState`` branch.
        - ``dual_kv_cache`` present (else) → ``ARMemoryState`` (dynamic-shape
          AR inference: frame 0 in compile + CG, plus every frame in
          compile-only and no-compile modes).
        - Otherwise → ``None``
        """

        # Returned cached TeacherForcingMemoryState from pass 1 when using TF.
        tf_state: TeacherForcingMemoryState | None = memory_info.get("_tf_memory_state")
        if tf_state is not None:
            return tf_state

        use_ar_rolling: bool = memory_info.get("use_ar_rolling", False)
        preserve_transfer_numerics = memory_info.get("preserve_transfer_numerics", False) is True
        post_saturation_static_compile: bool = memory_info.get("post_saturation_static_compile", False)
        coarse_cuda_graph: bool = memory_info.get("coarse_cuda_graph", False)
        stage_gen_cache_writes: bool = memory_info.get("stage_gen_cache_writes", False)
        transfer_history_sink_tokens: int = memory_info.get("transfer_history_sink_tokens", 0)
        transfer_history_max_tokens: int | None = memory_info.get("transfer_history_max_tokens")
        batched_ar: bool = memory_info.get("batched_ar", False)
        dual_kv_cache: list[DualKVCache] | None = memory_info["dual_kv_cache"]
        frame_idx: int = memory_info["frame_idx"]
        write_gen_cache: bool = memory_info.get("write_gen_cache", True)
        replicated_attention_io_cp = (
            self.pipeline.config.attention_io_layout == "replicated"
            and self.pipeline.parallel_dims is not None
            and self.pipeline.parallel_dims.cp_enabled
        )
        kv_head_shard_rank = self.pipeline.parallel_dims.cp_rank if replicated_attention_io_cp else 0
        kv_head_shard_size = self.pipeline.parallel_dims.cp_size if replicated_attention_io_cp else 1

        # Inference with a KV-cache.
        if dual_kv_cache is not None:
            vision_token_shapes = packed_seq.vision.token_shapes if packed_seq.vision else None
            if use_ar_rolling:
                # Static-shape AR inference at frame >= 1 (compile + CG).
                # ``for_cuda_graphs=True`` makes ``read_for_layer`` return
                # the full preallocated gen buffer + a real-length scalar
                # tensor instead of a sized history slice, so every input
                # to the compiled layer has a constant shape across frames
                # and a single CUDA-graph capture replays.
                assert vision_token_shapes is not None
                assert frame_idx > 0, (
                    "use_ar_rolling requires frame_idx >= 1 (frame 0 must take the dynamic-shape "
                    "ARMemoryState branch — for_cuda_graphs=False — to populate the und cache)"
                )
                return ARMemoryState(
                    dual_kv_cache=dual_kv_cache,
                    frame_idx=frame_idx,
                    vision_token_shapes=vision_token_shapes,
                    num_action_tokens_per_supertoken=packed_seq.num_action_tokens_per_supertoken,
                    null_action_supertokens=packed_seq.null_action_supertokens,
                    for_cuda_graphs=True,
                    preserve_transfer_numerics=preserve_transfer_numerics,
                    num_kv_heads=self.pipeline.net.num_und_kv_heads,
                    head_dim=self.pipeline.net.head_dim,
                    write_gen_cache=write_gen_cache,
                    kv_head_shard_rank=kv_head_shard_rank,
                    kv_head_shard_size=kv_head_shard_size,
                    coarse_cuda_graph=coarse_cuda_graph,
                    stage_gen_cache_writes=stage_gen_cache_writes,
                    transfer_history_sink_tokens=transfer_history_sink_tokens,
                    transfer_history_max_tokens=transfer_history_max_tokens,
                    batched=batched_ar,
                )
            return ARMemoryState(
                dual_kv_cache=dual_kv_cache,
                frame_idx=frame_idx,
                vision_token_shapes=vision_token_shapes,
                num_action_tokens_per_supertoken=packed_seq.num_action_tokens_per_supertoken,
                null_action_supertokens=packed_seq.null_action_supertokens,
                preserve_transfer_numerics=preserve_transfer_numerics,
                num_kv_heads=self.pipeline.net.num_und_kv_heads
                if replicated_attention_io_cp or coarse_cuda_graph
                else None,
                head_dim=self.pipeline.net.head_dim if replicated_attention_io_cp or coarse_cuda_graph else None,
                write_gen_cache=write_gen_cache,
                kv_head_shard_rank=kv_head_shard_rank,
                kv_head_shard_size=kv_head_shard_size,
                post_saturation_static_compile=post_saturation_static_compile,
                static_und_cache_max_len=self.pipeline.config.ar_static_und_cache_max_len,
                coarse_cuda_graph=coarse_cuda_graph,
                stage_gen_cache_writes=stage_gen_cache_writes,
                transfer_history_sink_tokens=transfer_history_sink_tokens,
                transfer_history_max_tokens=transfer_history_max_tokens,
                batched=batched_ar,
            )

        # If not using a KV-cache.
        return None

    @torch.no_grad()
    def prepare_generation_inputs(
        self,
        prompt: str,
        *,
        height: int,
        width: int,
        num_frames: int,
        fps: float,
        negative_prompt: str | None = None,
        system_prompt: str | None = None,
        conditioning_image: torch.Tensor | None = None,
        condition_frame_indexes_vision: Sequence[int] | None = None,
        control: Mapping[str, Any] | None = None,
        action: Sequence[Mapping[str, Any]] | None = None,
        multiview: Mapping[str, Any] | None = None,
        caption_chunk: Mapping[str, Any] | None = None,
        lidar: Any | None = None,
    ) -> ARGenerationInputs:
        """The AR loop's inputs for one admitted request, prepared once (D-T4-14; ``ar_inputs.prepare_ar_generation_inputs``).

        Runs under the executor's sampling scope like ``generate_latents`` (eval mode, no training RNG fork on the inference
        route), so the VAE encode and the caption tokenization see the pipeline exactly as the bidirectional route does.
        """
        with self._sampling_scope():
            return prepare_ar_generation_inputs(
                self.pipeline,
                prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                fps=fps,
                negative_prompt=negative_prompt,
                system_prompt=system_prompt,
                conditioning_image=conditioning_image,
                condition_frame_indexes_vision=condition_frame_indexes_vision,
                control=control,
                action=action,
                multiview=multiview,
                caption_chunk=caption_chunk,
                lidar=lidar,
            )

    def prepare_single_view_ar_batch(
        self, data_batch: dict[str, Any], mode: str, prefix_frame_count: int | None
    ) -> tuple[list[int], GenerationDataClean]:
        return prepare_single_view_ar_batch(self.pipeline, data_batch, mode, prefix_frame_count)

    def prepare_multiview_transfer_ar_batch(
        self, data_batch: dict[str, Any]
    ) -> tuple[list[Any], list[list[str]], GenerationDataClean]:
        return prepare_multiview_transfer_ar_batch(self.pipeline, data_batch)
