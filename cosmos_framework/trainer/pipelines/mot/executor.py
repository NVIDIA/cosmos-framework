# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""MoTPipelineExecutor: shared training and sampling execution for MoTPipeline.

Owns the flow-matching training step (packing, noise levels, noising, denoiser forward, losses), the
context-parallel training payload window, and the update hooks (optimizer/scheduler construction, MoE bias
updates, EMA update). Owns configured training schedules and EMA decay policy, but no parameters.
Parameter, codec and representation operations go through self.pipeline. Method bodies are those of the
training half of OmniMoTModel.
"""

from __future__ import annotations

import dataclasses
import math
import operator
import random
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed.device_mesh import DeviceMesh

from cosmos_framework.configs.base.defaults.high_resolution import ResolutionCapability
from cosmos_framework.configs.base.defaults.spatial_loss import SpatialLossConfig
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.configs.core import instantiate as lazy_instantiate
from cosmos_framework.configs.core.flags import DEVICE
from cosmos_framework.configs.core.ownership import copy_owned_config
from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
from cosmos_framework.data.generator.conditioning.batch_normalization import (
    normalize_vision_batch_inplace,
)
from cosmos_framework.data.generator.conditioning.data_and_condition import (
    SPATIAL_PRESENCE_KEY,
    GenerationDataClean,
    GenerationDataNoised,
    _expand_per_sample_to_per_vision_item,
    build_dense_sound_schedule,
    select_target_image_sizes,
)
from cosmos_framework.data.generator.conditioning.sensor_encoder import get_vae_pixel_shapes
from cosmos_framework.data.generator.conditioning.superresolution_helpers import (
    aligned_optional_batch_values,
    aligned_sr_sample_metadata,
    crop_scaled_condition_items,
    resolve_hr_sr_loss_multiplier,
    validate_sr_training_samples,
)
from cosmos_framework.data.generator.processors.data_utils import get_vision_data_resolution
from cosmos_framework.data.sequence_packing import (
    PackedSequence,
    SequencePlan,
    build_sequence_plans_from_data_batch,
)
from cosmos_framework.data.sequence_packing.generator.packers import (
    is_item_generated,
    uses_single_timestep,
)
from cosmos_framework.data.sequence_packing.generator.training_template import (
    TrainingPackingTemplate,
    prepare_host_metadata,
)
from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
from cosmos_framework.generation.diffusion.terminal_noise import (
    place_terminal_noise_mass,
    terminal_noise_generator,
)
from cosmos_framework.inference.optimization.diffusion_cache import (
    _resolve_generation_num_steps,
    _velocity_pathways,
)
from cosmos_framework.inference.sampling.component_unipc import (
    ComponentSchedule,
    component_timestep_grids,
    sample_component_unipc,
)
from cosmos_framework.inference.sampling.diffusion_policy import (
    EDMSampler,
    UniPCSampler,
    UniPCSamplerConfig,
)
from cosmos_framework.inference.sampling.velocity_postprocess import VelocityPostprocess
from cosmos_framework.inference.services.prompt_upsampling import _maybe_apply_prompt_upsampling
from cosmos_framework.runtime.assembly import (
    InferenceTextKVMemoryState,
    InferenceTextKVPrefill,
    UndKVCache,
    has_noisy_tokens,
    install_inference_memory_attention_dispatch,
    make_inference_text_kv_cache,
    restore_inference_attention_dispatch,
)
from cosmos_framework.runtime.device import arch_invariant_rand
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.pipelines.mot import (
    action_generation,
    control_generation,
    multiview_generation,
    pack_templates,
    sound_generation,
    text_kv_reuse,
)
from cosmos_framework.trainer.pipelines.mot.action_stream_loss import (
    action_stream_token_items,
    add_action_stream_losses,
    check_action_stream_loss_config,
    record_action_token_metrics,
)
from cosmos_framework.trainer.pipelines.mot.batch_transport import (
    PreparedBatch,
    broadcast_prepared_batch,
    prepare_batch_transport,
)
from cosmos_framework.trainer.pipelines.mot.caption_auxiliary import (
    prepare_multiview_caption_auxiliary,
)
from cosmos_framework.trainer.pipelines.mot.config import MoTExecutorConfig
from cosmos_framework.trainer.pipelines.mot.modality_reduction import (
    ModalityLossItems,
    supervised_token_counts,
)
from cosmos_framework.trainer.pipelines.mot.moe_callback_statistics import (
    MOE_CALLBACK_STATISTICS,
    restore_moe_callback_statistics,
    snapshot_moe_callback_statistics,
)
from cosmos_framework.trainer.pipelines.mot.parallel_noise import ParallelNoise
from cosmos_framework.trainer.pipelines.mot.pipeline import _vision_condition_masks
from cosmos_framework.trainer.pipelines.mot.ragged_interpolation import (
    interpolate_and_cast,
    noise_vision_items,
    ragged_frame_sigmas,
)
from cosmos_framework.trainer.pipelines.mot.sampling_batches import (
    ShardGroup,
    aligned_steps_for,
    batch_geometry,
    doubled_context,
    pad_solver_calls,
    split_doubled,
)
from cosmos_framework.trainer.pipelines.mot.spatial_loss import build_spatial_loss_components
from cosmos_framework.trainer.pipelines.mot.text_kv_reuse import (
    all_group_ranks_allow as _all_group_ranks_allow,
)

if TYPE_CHECKING:
    from cosmos_framework.generation.diffusion.process import RectifiedFlow
    from cosmos_framework.inference.config.execution import InferenceExecutionConfig
    from cosmos_framework.trainer.pipelines.mot.losses import ActionSlotLossStats
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline


# Callback-window accumulators updated by Qwen3VLMoeTextSparseMoeBlock.forward
# even in eval mode, which _sampling_scope restores. The set and its snapshot/restore
# live in moe_callback_statistics beside this module. This was the set's framework name
# before the move; it stays importable, although nothing in the repository reads it now.
_SAMPLING_TRAINING_STATISTICS = MOE_CALLBACK_STATISTICS


def vision_data_resolutions(
    config: Any,
    data_batch: Mapping[str, Any],
    gen_data_clean: GenerationDataClean,
    sequence_plans: Sequence[SequencePlan],
) -> list[str] | str | None:
    """Per-sample resolution keys for the resolution-dependent training noise schedule.

    ``config`` is the executor configuration (``resolution``). Returns one
    key per sample, the configured resolution for a vision-less batch, or None when the batch carries no
    ``image_size``.
    """
    # image_size[i] may be (1, 4) from IterativeJointDataLoader or (4,) from custom_collate_fn.
    explicit_tokenizer_resolutions = data_batch.get("vision_tokenizer_resolution")
    target_tokenizer_resolutions: list[str | None] | None = None
    if explicit_tokenizer_resolutions is not None:
        # One route per vision item; the noise schedule follows each sample's generated (last) item.
        item_counts = gen_data_clean.num_vision_items_per_sample or [1] * gen_data_clean.batch_size
        if not isinstance(explicit_tokenizer_resolutions, (list, tuple)) or len(explicit_tokenizer_resolutions) != sum(
            item_counts
        ):
            raise ValueError("vision_tokenizer_resolution must contain one route per vision item.")
        target_tokenizer_resolutions = []
        item_end = 0
        for item_count in item_counts:
            item_end += item_count
            target_tokenizer_resolutions.append(explicit_tokenizer_resolutions[item_end - 1] if item_count else None)
    data_resolutions: list[str] | str | None
    if "image_size" in data_batch:
        data_resolutions = []
        # Multi-item samples (transfer, SR) carry one image_size per vision item; the noise
        # schedule must follow the generated (last) item of each sample.
        vision_counts = gen_data_clean.num_vision_items_per_sample
        target_image_sizes: list[torch.Tensor | None]
        if vision_counts is not None and any(count == 0 for count in vision_counts):
            # Mixed batches can contain samples without vision. Select camera-bearing
            # targets first, then restore the slots that use the configured resolution.
            camera_counts = [count for count in vision_counts if count > 0]
            camera_target_sizes = iter(
                select_target_image_sizes(data_batch["image_size"], camera_counts, len(camera_counts))
            )
            target_image_sizes = [next(camera_target_sizes) if count else None for count in vision_counts]
        else:
            target_image_sizes = select_target_image_sizes(
                data_batch["image_size"], vision_counts, gen_data_clean.batch_size
            )
        for i in range(gen_data_clean.batch_size):
            tokenizer_resolution = target_tokenizer_resolutions[i] if target_tokenizer_resolutions is not None else None
            if tokenizer_resolution is not None:
                data_resolutions.append(tokenizer_resolution)
                continue
            img_size = target_image_sizes[i]
            if img_size is None:
                data_resolutions.append(config.resolution)
                continue
            if img_size.dim() == 2:
                img_size = img_size[0]
            target_h = int(img_size[0].item())
            target_w = int(img_size[1].item())
            data_resolutions.append(get_vision_data_resolution((target_h, target_w)))
    elif explicit_tokenizer_resolutions is not None:
        raise ValueError("Explicit HR tokenizer routes require image_size metadata.")
    elif sequence_plans and not any(plan.has_vision for plan in sequence_plans):
        # A vision-less batch -- the LiDAR-only recipe -- still samples the per-sample vision
        # timestep, because that is the clock LiDAR borrows. There is no camera frame to
        # bucket, so the noise-schedule shift comes from the run's configured resolution.
        data_resolutions = config.resolution
    else:
        data_resolutions = None
    return data_resolutions


# (item key, per-sample count key, per-item row keys) for the raw sensor streams that ``MoTPipeline`` flattens while
# encoding (``_collect_lidar_stream`` / ``_encode_radar_stream``). In CP raw-batch release mode
# :meth:`MoTPipelineExecutor._release_raw_vision_after_tokenization` drops the item clips from the prepared CUDA batch
# after slot-0 tokenization; the counts and rows stay, and
# :meth:`MoTPipelineExecutor.restore_released_callback_inputs` restores the clips from the host batch.
_RELEASED_SENSOR_ITEM_LAYOUT: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("lidar", "num_lidar_items_per_sample", ()),
    ("radar", "num_radar_items_per_sample", ("radar_doppler_ambiguity", "radar_scan_seconds")),
)


def _carries_tensor(value: Any) -> bool:
    """Whether a batch value holds at least one tensor (a clip), directly or in nested lists/tuples."""
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, (list, tuple)):
        return any(_carries_tensor(item) for item in value)
    return False


def _flatten_sensor_items(entries: Any, counts: list[int], *, items: bool) -> list[Any] | None:
    """Flatten per-sample sensor entries the way ``MoTPipeline`` groups them, or ``None`` if they do not fit ``counts``.

    Each entry is a list/tuple of per-item values or a single value, exactly as
    ``MoTPipeline._collect_lidar_stream`` / ``_encode_radar_stream`` group them. For clip
    entries (``items``), ``None`` stands for no item, as ``batch_normalization._items``
    reads it before the pipeline does, and every ``[C,T,H,W]`` clip gains the leading
    batch dimension the pipeline adds (a view, no copy), so the flat list has the device
    batch's layout. (Only the LiDAR stream can carry ``None`` items; the pipeline rejects a
    ``None`` radar item at slot 0, so dropping them changes nothing for radar.) Row entries keep their ``None`` rows (an item without measured scan
    times). The host clips keep their loader dtype and device; the pipeline casts and
    moves them when it encodes them again, as it did at slot 0.
    """
    if items:
        grouped = [
            [item for item in (entry if isinstance(entry, (list, tuple)) else [entry]) if item is not None]
            for entry in entries
        ]
    else:
        grouped = [list(entry) if isinstance(entry, (list, tuple)) else [entry] for entry in entries]
    if [len(group) for group in grouped] != counts:
        return None
    flat = [item for group in grouped for item in group]
    if items:
        flat = [item.unsqueeze(0) if isinstance(item, torch.Tensor) and item.dim() == 4 else item for item in flat]
    return flat


def _resolve_modality_shifts(
    rf_config: Any,
    *,
    shift: float,
    explicit_vision_shift: bool,
    has_vision: bool,
    has_noisy_actions: bool,
    action_shift: float | None,
    uses_unipc: bool,
    has_velocity_postprocess: bool,
    resolve_vision_shift: Callable[[], float],
) -> tuple[float, float | None]:
    """The one resolver of the opt-in RGB/action schedule's shifts, shared by every inference entry.

    ``rf_config`` is the pipeline's ``rectified_flow_training_config``. A module-level function, not a method, so the
    executor stand-ins of the unit tests that bind single inference methods need not bind it as well.

    Returns ``(vision_shift, action_shift)``; ``action_shift`` is ``None`` when one shared schedule applies. An
    explicit ``action_shift`` wins; otherwise a model trained with ``independent_action_schedule`` that denoises
    actions uses the training config's ``shift_action``. Without an explicit vision shift the training-config
    vision shift replaces ``shift`` (``resolve_vision_shift``). The refusals (no ``shift_action``, a non-UniPC
    solver, velocity postprocessing) live here so the entries cannot drift. The caller builds the
    ``ComponentSchedule`` from its own stream layout.
    """
    independent = getattr(rf_config, "independent_action_schedule", False)
    if action_shift is None and has_noisy_actions and independent:
        action_shift = rf_config.shift_action
        if action_shift is None:
            raise ValueError("Independent action inference requires an explicit shift_action")
    if not explicit_vision_shift and has_vision and (action_shift is not None or independent):
        shift = resolve_vision_shift()
    if action_shift is not None:
        if not uses_unipc:
            raise ValueError("Independent action inference requires UniPC")
        if has_velocity_postprocess:
            raise ValueError("Independent action inference does not support velocity postprocessing")
    return shift, action_shift


def _mask_noised_action_channels(
    xt_action: list[torch.Tensor],  # list[[T_i,D]]
    raw_action_dim: Sequence[torch.Tensor | int | None] | None,
    action_valid_mask: Sequence[torch.Tensor | None] | None,
) -> None:
    """Zero each noised action item past its raw dimension, then scale its leading channels by its valid mask.

    For every item ``i`` this is::

        xt_action[i][:, raw_action_dim[i]:] = 0
        xt_action[i][:, : valid_mask_i.numel()].mul_(valid_mask_i.to(xt_action[i].dtype))

    issued as one multi-tensor zero and one multi-tensor multiply, with the valid masks moved
    to the device in one copy, instead of several host ops and a copy per item. Each item is
    zeroed before it is scaled, as before; masks that do not share a 1-D layout and dtype keep
    the per-item form.
    """
    count = len(xt_action)
    if raw_action_dim is not None:
        zeroed = [
            xt_action[i][:, operator.index(raw_action_dim[i]) :] for i in range(count) if raw_action_dim[i] is not None
        ]  # list[[T_i,D-raw_i]]
        if zeroed:
            torch._foreach_zero_(zeroed)
    if action_valid_mask is None:
        return
    items = [i for i in range(count) if action_valid_mask[i] is not None]
    if not items:
        return
    masks = [action_valid_mask[i] for i in items]  # list[[D_i]]
    device, dtype = xt_action[items[0]].device, xt_action[items[0]].dtype
    if not (
        all(mask.ndim == 1 and mask.dtype == masks[0].dtype and mask.device == masks[0].device for mask in masks)
        and all(xt_action[i].device == device and xt_action[i].dtype == dtype for i in items)
    ):
        for i in items:
            valid_mask = action_valid_mask[i].to(device=xt_action[i].device)
            xt_action[i][:, : valid_mask.numel()].mul_(valid_mask.to(dtype=xt_action[i].dtype))
        return
    sizes = [mask.numel() for mask in masks]
    flat = torch.cat(masks)  # [N_mask]
    if flat.device.type == "cpu" and device.type == "cuda":
        flat = flat.pin_memory()
    scales = flat.to(device=device, non_blocking=True).to(dtype=dtype).split(sizes)  # list[[D_i]]
    torch._foreach_mul_(
        [xt_action[i][:, :size] for i, size in zip(items, sizes, strict=True)], list(scales)
    )  # list[[T_i,D_i]]


class MoTPipelineExecutor(Executor):
    pipeline: MoTPipeline
    config: MoTExecutorConfig | InferenceExecutionConfig
    rectified_flow_image: RectifiedFlow
    rectified_flow_video: RectifiedFlow
    rectified_flow_action: RectifiedFlow
    rectified_flow_sound: RectifiedFlow
    ema_exp_coefficient: float

    def __init__(self, pipeline: MoTPipeline, config: MoTExecutorConfig | InferenceExecutionConfig) -> None:
        # `config` is this executor's own configuration, independent of the pipeline's snapshot.
        super().__init__(pipeline, copy_owned_config(config))
        if self.inference_mode and not isinstance(self.config, MoTExecutorConfig):
            # Sampler settings belong to the pipeline; no training schedule,
            # EMA policy, optimizer or CP training payload is constructed.
            return
        if not self.inference_mode:
            if getattr(self.config, "action_stream_loss", None) is not None:
                check_action_stream_loss_config(self.config)
            # This rank's post-tokenizer payload, encoded once at the start of each
            # CP data window and retained until every CP rank has owned one slot.
            self._cp_local_training_payload: dict[str, Any] | None = None
            # Current owner rank in the CP data window; advances modulo CP size after
            # each successful training step and returns to 0 for the next window.
            self._cp_window_slot: int = 0
            self._cp_prepared_training_payload: PreparedBatch | None = None
            # OR of streams with input tokens across the current gradient-accumulation window.
            self._optimizer_window_modality_input_presence: torch.Tensor | None = None  # [6]
            # OR of streams with loss targets across the current gradient-accumulation window.
            self._optimizer_window_modality_target_presence: torch.Tensor | None = None  # [6]

            if self.config.ema.enabled:

                s = self.config.ema.rate
                self.ema_exp_coefficient = np.roots([1, 7, 16 - s**-2, 12 - s**-2]).real.max()
        # A native recipe keeps its configured RF schedules, also used by raw-batch inference.
        self._set_up_training_schedules()
        _ = self.sampler
        _ = self.fixed_step_sampler

    @property
    def inference_mode(self) -> bool:
        """One mode decision for the configured recipe and published inference executor."""
        return bool(
            getattr(
                self.config,
                "enable_inference_mode",
                getattr(
                    getattr(getattr(self.pipeline, "config", None), "parallelism", None),
                    "enable_inference_mode",
                    False,
                ),
            )
        )

    @property
    def snapshot(self) -> Any:
        return self.pipeline.snapshot

    @property
    def device(self) -> torch.device:
        return self.pipeline.device

    @property
    def tensor_kwargs_fp32(self) -> dict[str, Any]:
        """The pipeline's fp32 tensor kwargs; moved bodies read it as ``getattr(self, "tensor_kwargs_fp32", {})``."""
        return self.pipeline.tensor_kwargs_fp32

    @property
    def dtype(self) -> torch.dtype:
        return self.pipeline.dtype

    @property
    def use_system_prompt(self) -> bool:
        return self.pipeline.use_system_prompt

    @use_system_prompt.setter
    def use_system_prompt(self, value: bool) -> None:
        self.pipeline.use_system_prompt = value

    def sampling_scope(self, *, use_ema: bool = False) -> AbstractContextManager[None]:
        """Keep sampling state active across calls and restore it when the scope exits."""
        return self._sampling_scope(use_ema=use_ema)

    @contextmanager
    def _sampling_scope(self, *, use_ema: bool = False) -> Iterator[None]:
        """Sample with existing parameters, then restore train/eval (and, for a training owner, the RNG state).

        Never freeze or rebuild a training instance, replace its parameters, or
        change its parallel mesh. All ranks participating in its network must
        participate in sampling as they do in forward. EMA uses the pipeline's
        existing in-place weight scope, including its exception restoration.
        """
        pipeline = self.pipeline
        inference_route = self.inference_mode
        modes = [(module, module.training) for module in pipeline.modules()]
        # MoE callback counters are nonpersistent buffers and can accumulate
        # even in eval mode. They are absent from state_dict(); preserve their
        # existing objects and values when sampling an active training owner.
        buffers = []
        if not inference_route:
            buffers = snapshot_moe_callback_statistics(module for module, _ in modes)
        # The training owner samples inside a forked generator so a sampling callback leaves the training RNG where it
        # was. The inference route does not fork (RF-032-7 S5): the original inference path never restored the process
        # generators around generation, and the AVAE bottleneck's randn_like on a later sample's sound-prefix encode
        # follows every earlier encode's advance (omni_mot_model.py:5503-5538 via inference.py; no fork_rng at T).
        python_rng, numpy_rng = (None, None) if inference_route else (random.getstate(), np.random.get_state())
        devices = [pipeline.device] if pipeline.device.type == "cuda" else []
        rng_scope = nullcontext() if inference_route else torch.random.fork_rng(devices=devices)
        ema_scope = pipeline.ema_scope("inference") if use_ema else nullcontext()
        try:
            with rng_scope, ema_scope:
                pipeline.eval()
                try:
                    yield
                finally:
                    # Sampling has no backward to release an FSDP root's full
                    # parameters. Restore the registered shards before EMA
                    # restores cached training weights and before the next
                    # optimizer step. Nested sampling scopes make this a no-op
                    # once the inner scope has already resharded the network.
                    for module, _ in modes:
                        if isinstance(module, FSDPModule):
                            module.reshard()
        finally:
            # Restore mixed modes exactly; parent.train() would overwrite
            # intentionally frozen/eval children in a training pipeline.
            restore_moe_callback_statistics(buffers)
            for module, training in modes:
                module.training = training
            if not inference_route:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)

    @torch.no_grad()
    def generate_latents(
        self,
        prompts: Sequence[str],
        *,
        seed: Sequence[int],
        height: int | Sequence[int],
        width: int | Sequence[int],
        num_frames: int | Sequence[int],
        fps: float | Sequence[float],
        negative_prompts: Sequence[str] | None = None,
        conditioning_images: Sequence[torch.Tensor | None] | None = None,
        condition_frame_indexes_vision: Sequence[Sequence[int]] | None = None,
        editing_sources: Sequence[torch.Tensor | None] | None = None,
        share_vision_temporal_positions: bool = False,
        num_steps: int = 35,
        sampler: UniPCSampler | FixedStepSampler | None = None,
        guidance: float = 1.5,
        shift: float = 5.0,
        guidance_interval: tuple[float, float] | None = None,
        normalize_cfg: bool = False,
        use_batched_cfg: bool = False,
        system_prompt: str | None = None,
        use_ema: bool = False,
        action: Sequence[dict[str, Any]] | None = None,
        sound: Sequence[dict[str, Any] | None] | None = None,
        control: Sequence[Mapping[str, Any] | None] | None = None,
        multiview: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> list[torch.Tensor] | dict[str, list[torch.Tensor]]:
        """Return ``[1,C,T_latent,H_latent,W_latent]`` per prompt.

        Prompts are the final strings after request metadata formatting.

        ``sampler`` is the solver (the original ``generate_samples_from_batch``'s
        ``sampler`` argument): ``None`` runs the pipeline's configured default
        (``self.sampler``, UniPC) with the caller's ``guidance`` / ``shift``; a
        ``FixedStepSampler`` (``self.fixed_step_sampler``, the inference entry's choice
        for a distilled model) walks its own schedule with ``shift`` 0.0, ``num_steps``
        and ``shift`` ignored, as the original did. Guidance is never forced here: the
        original entry passed 1.0 for distilled models.
        ``height``, ``width``, ``num_frames`` and ``fps`` are one value for the
        whole batch or one per prompt (a batch is all images or all videos);
        ``num_steps``, ``guidance``, ``guidance_interval``, ``shift``,
        ``normalize_cfg`` and ``system_prompt`` stay batch-level, as in the
        original's batches.
        Conditioning tensors must already be resized and normalized to [-1,1],
        as one pixel frame [3,H,W] or a pixel prefix [3,T,H,W] of the clip.
        ``condition_frame_indexes_vision`` lists the clean latent frames per
        sample; ``None`` keeps the default rule (``[]`` without a tensor, ``[0]``
        with one). A prefix may carry at most the pixel frames of its conditioned
        latent prefix and is padded by repeating its last frame, as the original
        did. ``editing_sources`` carries, per sample, the source media of an
        editing request as a normalized ``[3,T,H,W]`` tensor at the generation
        size (``T=1`` for an image). Such a sample packs two vision items, the
        fully clean source followed by the fully noised target, exactly as the
        original image- and video-editing batches did, and only the generated
        item is returned; ``share_vision_temporal_positions`` makes both items
        share one temporal mRoPE grid (video editing). Editing sources exclude
        prefix conditioning for the same sample. This entry point does not
        perform prompt upsampling, audio/action generation or multiview packing.
        Multi-rank execution follows the original model: every rank of a replica
        calls it with identical arguments, the seeds of CP-group rank 0 and then
        CFG-parallel-group rank 0 drive the replica, and under CFG parallelism
        rank 0 of the pair evaluates the conditional and rank 1 the unconditional
        branch of each guided step and the pair exchanges the velocities of every
        vision item, so every rank returns the same latents. Across the FSDP
        shard group (``dp_shard > 1``) every rank issues the same forwards per
        step, as the original model did: a step runs both guidance branches on
        every shard rank as soon as one rank's step is guided (a rank whose own
        step is unguided still returns its conditional velocity), and a rank
        whose solver walks fewer steps than a shard peer pads the difference
        after its sampler run with discarded calls at its first timestep.
        ``use_batched_cfg`` evaluates both guidance branches of a guided step as
        one forward of twice the items (conditional samples first) instead of
        two forwards; CFG parallelism takes precedence over it.
        ``action`` carries the legacy action batch dicts of the standalone action
        modes (one per prompt; ``action_generation``): the plans come from the
        modes, the clean latents from the padded clips, a denoised action block
        rides each sample stream and the result is the anchored dict shape
        ``{"vision": [...], "action": [...]}`` (``"action"`` only when denoised). A model trained with
        ``independent_action_schedule`` denoises that block on its own UniPC schedule (the training config's
        ``shift_action``) beside the vision schedule (``shift``), as the original did.
        ``sound`` carries one ``{"audio": [C, N] waveform, "condition_frame_indexes_sound": [...]}`` per prompt
        (``sound_generation``): the plans gain the sound modality, the clean sound latents come from the pipeline's
        sound tokenizer (the V2VS prefix re-encoded alone), a sound block ends each sample stream and the result is the
        anchored dict shape with ``"sound"`` (one ``[C_sound, T_sound]`` latent per sample).
        ``control`` (one mapping per prompt or ``None``; keys ``control_generation.CONTROL_REQUEST_KEYS``) adds the
        original Transfer's clean control items ahead of the target (``build_transfer_batch``, transfer.py:842-925):
        items and target are encoded whole by the same encode as editing sources, the target's conditioning comes from
        the request, batched CFG is off (the original's Transfer entry never requested it; its fast path needed no
        postprocess) and ``control_guidance != 1.0`` runs the original's postprocess path every step: conditional
        forward, the no-control forward while the interval is active, the unconditional forward rank-locally
        (transfer.py:1157-1262; omni_mot_model.py:4455-4499).
        ``multiview`` (one mapping per prompt or ``None``; keys ``multiview_generation.MULTIVIEW_REQUEST_KEYS``) makes the
        sample's control items and target camera-major clips of ``num_views`` views (``multiview_generation``, the
        original ``_get_multiview_sample_data`` batch): ``num_frames`` is then the per-view frame count, every item is
        encoded per camera (uint8 pixels normalized view by view), the items carry the rig's view ids, and per-view
        ``captions`` pack one caption per camera (``text_view_ids``) with the negative caption repeated per camera; without a
        ``control`` entry the sample is hint-less and its one vision item is the entry's camera-major ``target`` (G1).
        """
        with self._sampling_scope(use_ema=use_ema):
            count = len(prompts)
            if count == 0 or count != len(seed):
                raise ValueError("Provide one explicit seed for each nonempty prompt batch.")
            geometry = batch_geometry(count, height=height, width=width, num_frames=num_frames, fps=fps)
            heights, widths, frame_counts = geometry.heights, geometry.widths, geometry.frame_counts
            if num_steps <= 0 or any(value <= 0 for value in geometry.fps_values) or shift <= 0:
                raise ValueError("num_steps, fps and shift must be positive.")
            spatial = self.pipeline.video_tokenizer.spatial_compression_factor
            # The canonical VFM pads odd latent grids while patchifying and crops
            # predictions back afterwards. Published 720p presets use 45 latent
            # rows, so only the VAE's pixel stride constrains the requested size.
            latent_frames = []
            for sample_height, sample_width, sample_frames in zip(heights, widths, frame_counts, strict=True):
                if sample_height <= 0 or sample_width <= 0 or sample_height % spatial or sample_width % spatial:
                    raise ValueError("height and width must be positive multiples of the VAE spatial stride.")
                latent_frames.append(self.pipeline.video_tokenizer.get_latent_num_frames(sample_frames))
                if (
                    sample_frames <= 0
                    or self.pipeline.video_tokenizer.get_pixel_num_frames(latent_frames[-1]) != sample_frames
                ):
                    raise ValueError("num_frames must round-trip through the video tokenizer's frame geometry.")
            negatives = [""] * count if negative_prompts is None else list(negative_prompts)
            conditions = [None] * count if conditioning_images is None else list(conditioning_images)
            if len(negatives) != count or len(conditions) != count:
                raise ValueError("Prompts, negative prompts and conditioning images must have matching lengths.")
            if guidance_interval is not None and guidance_interval[0] >= guidance_interval[1]:
                raise ValueError("guidance_interval must be an increasing (lo, hi) interval.")
            # legacy omni_mot_model.py:4502-4506: ``sampler = sampler or self.sampler``; a FixedStepSampler walks its
            # own list (``num_steps = len(t_list) - 1``, ``shift = 0.0``). The entry's guidance 1.0 for distilled models
            # is the caller's (inference.py:3704-3707, :4085-4086), not the executor's.
            sampler = sampler or self.sampler
            if isinstance(sampler, EDMSampler):
                raise ValueError("Shared vision sampling currently requires the UniPC scheduler.")
            fixed_step = isinstance(sampler, FixedStepSampler)
            fixed_step_config = sampler if fixed_step else None  # ``aligned_steps_for`` counts its ``t_list``
            if condition_frame_indexes_vision is None:
                indexes = [[] if image is None else [0] for image in conditions]
            else:
                indexes = [list(frames) for frames in condition_frame_indexes_vision]
            if len(indexes) != count:
                raise ValueError("Prompts and condition_frame_indexes_vision must have matching lengths.")
            sources = [None] * count if editing_sources is None else list(editing_sources)
            if len(sources) != count:
                raise ValueError("Prompts and editing_sources must have matching lengths.")
            for image, frames, source in zip(conditions, indexes, sources, strict=True):
                if source is not None and (image is not None or frames):
                    raise ValueError("Editing sources are exclusive with prefix conditioning.")
            # An editing sample owns two vision items: the packer marks every frame of all
            # but the last item clean (resolve_item_condition_frames), so the plan keeps
            # the target's frames and a shared temporal grid only applies to such samples.
            items_per_sample = [1 if source is None else 2 for source in sources]
            plans = [
                SequencePlan(
                    has_text=True,
                    has_vision=True,
                    condition_frame_indexes_vision=list(frames),
                    share_vision_temporal_positions=bool(share_vision_temporal_positions) and source is not None,
                )
                for frames, source in zip(indexes, sources, strict=True)
            ]
            controls = control_generation.control_requests(control, count=count)
            if controls is not None:
                # The original Transfer batch: [ctrl_1, ..., ctrl_N, target] clean items (transfer.py:895), the target's
                # conditioning and shared grid from the request (:876-879, :911-918); exclusive with every other
                # conditioning (build_transfer_batch takes no image / source; transfer.py:1189-1190 refuses action / sound).
                for image, source in zip(conditions, sources, strict=True):
                    if image is not None or source is not None:
                        raise ValueError("Control requests are exclusive with conditioning images and editing sources.")
                if action is not None or sound is not None:
                    raise ValueError("Control requests are exclusive with action and sound generation.")
                items_per_sample = [len(request.items) + 1 for request in controls]
                plans = control_generation.control_plans(controls, plans)
            views = multiview_generation.multiview_requests(multiview, count=count, controls=controls)
            plans = multiview_generation.multiview_plans(
                views, plans, joint_attn_implementation=self.pipeline.config.joint_attn_implementation
            )
            latent_frames = multiview_generation.latent_frames(views, latent_frames, self.pipeline.video_tokenizer)
            actions = action_generation.action_batch(action, count=count, input_video_key=self.pipeline.input_video_key)
            plans = action_generation.action_plans(actions, plans)
            sounds = sound_generation.sound_requests(sound, count=count)
            plans = sound_generation.sound_plans(sounds, plans)
            clean_latents = []

            def encode_item(
                pixels: torch.Tensor,
                plural: str,
                singular: str,
                sample_height: int,
                sample_width: int,
                shared_latent_frames: int | None = None,
            ) -> torch.Tensor:
                # The original editing batches pack the whole source media as a separate, fully clean vision item ahead
                # of the generated one (build_image_edit_batch, build_video_edit_batch); the original Transfer batches
                # do the same for every control item and encode the whole target (transfer.py:873-874).
                # ``shared_latent_frames``: the latent frame count an item sharing the target's temporal grid must have,
                # checked before the encode.
                if (
                    pixels.dim() != 4
                    or pixels.shape[0] != 3
                    or pixels.shape[2:] != (sample_height, sample_width)
                    or not pixels.is_floating_point()
                ):
                    raise ValueError(
                        f"{plural} must be normalized floating tensors shaped [3,T,H,W] at the generation size."
                    )
                item_latent_frames = self.pipeline.video_tokenizer.get_latent_num_frames(pixels.shape[1])
                if shared_latent_frames is not None and item_latent_frames != shared_latent_frames:
                    raise ValueError(
                        "Shared temporal positions require the source and target to have the same latent frame count."
                    )
                encoded = self.pipeline.video_tokenizer.encode(
                    pixels.to(device=self.pipeline.device, dtype=torch.float32)[None]
                )
                if encoded.shape != (
                    1,
                    self.pipeline.video_tokenizer.latent_ch,
                    item_latent_frames,
                    sample_height // spatial,
                    sample_width // spatial,
                ):
                    raise ValueError(f"The {singular} encode must produce its latent frames at the generation size.")
                return encoded.contiguous().float()

            for index, (image, frames, source, sample_height, sample_width, sample_latent_frames) in enumerate(
                zip(conditions, indexes, sources, heights, widths, latent_frames, strict=True)
            ):
                control_pixels = control_generation.control_items(controls, index)
                if views is not None:
                    # The original per-camera batch encodes every item view by view (omni_mot_model.py:5274-5329); a
                    # hint-less sample's one item is the multiview request's target (G1, inference.py:1960-1962).
                    pixels = control_pixels if control_pixels is not None else [views[index].target]
                    assert all(item is not None for item in pixels)
                    clean_latents.extend(
                        multiview_generation.encode_items(
                            self.pipeline,
                            views[index],
                            pixels,
                            sample_height=sample_height,
                            sample_width=sample_width,
                        )
                    )
                    continue
                if control_pixels is not None:
                    target_frames = self.pipeline.video_tokenizer.get_latent_num_frames(control_pixels[-1].shape[1])
                    if target_frames != sample_latent_frames:
                        raise ValueError("The control target must have the generation's frame count.")
                    for item in control_pixels[:-1]:
                        clean_latents.append(
                            encode_item(item, "Control items", "control item", sample_height, sample_width)
                        )
                    target_latent = encode_item(
                        control_pixels[-1], "Control targets", "control target", sample_height, sample_width
                    )
                    clean_latents.append(target_latent)
                    continue
                latent = torch.zeros(
                    1,
                    self.pipeline.video_tokenizer.latent_ch,
                    sample_latent_frames,
                    sample_height // spatial,
                    sample_width // spatial,
                    device=self.pipeline.device,
                    dtype=torch.float32,
                )
                if source is not None:
                    # The target starts from zeros: its condition mask is zero everywhere, so the noise
                    # blend below ignores its clean value.
                    shared = sample_latent_frames if bool(share_vision_temporal_positions) else None
                    clean_latents.append(
                        encode_item(source, "Editing sources", "editing source", sample_height, sample_width, shared)
                    )
                if frames and image is None:
                    raise ValueError("Conditioned latent frames need a conditioning tensor.")
                if image is not None:
                    if not self.pipeline.video_tokenizer.is_causal:
                        raise ValueError("Image-prefix conditioning requires a causal video tokenizer.")
                    if image.dim() == 3:
                        if image.shape != (3, sample_height, sample_width) or not image.is_floating_point():
                            raise ValueError("Conditioning images must be normalized floating tensors shaped [3,H,W].")
                        pixels = image[:, None]  # [3,1,H,W]
                    elif (
                        image.dim() == 4
                        and image.shape[0] == 3
                        and image.shape[2:] == (sample_height, sample_width)
                        and image.is_floating_point()
                    ):
                        pixels = image  # [3,T,H,W]
                    else:
                        raise ValueError("Conditioning videos must be normalized floating tensors shaped [3,T,H,W].")
                    needed_latent = max(frames) + 1 if frames else 1
                    needed_pixels = self.pipeline.video_tokenizer.get_pixel_num_frames(needed_latent)
                    if pixels.shape[1] > needed_pixels:
                        raise ValueError(
                            "Conditioning videos may carry at most the pixel frames of the conditioned latent prefix."
                        )
                    if pixels.shape[1] < needed_pixels:
                        # The original builds the batch by repeating the last conditioning frame.
                        pad = pixels[:, -1:].expand(-1, needed_pixels - pixels.shape[1], -1, -1)
                        pixels = torch.cat([pixels, pad], dim=1)
                    encoded = self.pipeline.video_tokenizer.encode(
                        pixels.to(device=self.pipeline.device, dtype=torch.float32)[None]
                    )
                    if encoded.shape != (
                        1,
                        self.pipeline.video_tokenizer.latent_ch,
                        needed_latent,
                        sample_height // spatial,
                        sample_width // spatial,
                    ):
                        raise ValueError("The causal prefix encode must produce exactly the conditioned latent frames.")
                    latent[:, :, :needed_latent].copy_(encoded.contiguous().float())
                clean_latents.append(latent)
            clean_latents = action_generation.clean_vision_latents(self.pipeline, actions, clean_latents)
            # fps stays per sample: the packer reads it by sample index for every item, and a
            # single-frame item's mRoPE positions reduce to the running temporal offset
            # whatever the fps, so an image-editing sample packs as the original fps-less
            # batch did.
            data = GenerationDataClean(
                batch_size=count,
                is_image_batch=geometry.is_image_batch,
                x0_tokens_vision=clean_latents,
                fps_vision=geometry.fps_tensor(device=self.pipeline.device, dtype=self.pipeline.dtype),
                num_vision_items_per_sample=items_per_sample if any(items > 1 for items in items_per_sample) else None,
            )
            data = action_generation.with_action_data(data, actions, device=self.pipeline.device)
            data = sound_generation.with_sound_data(self.pipeline, data, sounds, plans)
            data = control_generation.with_control_data(data, controls)
            data = multiview_generation.with_multiview_data(
                data,
                views,
                num_view_embeddings=self.pipeline.config.diffusion_expert_config.num_view_embeddings,
                geometry_mode=self.pipeline.config.multiview_attention.geometry_position_encoding,
                camera_pose=getattr(self.pipeline.config, "camera_pose", None),
            )

            # The legacy inference helper deliberately passes is_video=False for
            # both T2I and T2V chat tokenization; retain that exact prompt behavior.
            def tokenize(texts: Sequence[str]) -> list[list[int]]:
                return [self.pipeline.tokenize_caption(text, system_prompt=system_prompt) for text in texts]

            cond_tokens, uncond_tokens = multiview_generation.text_tokens(views, prompts, negatives, tokenize)
            packed = self.pipeline._pack(plans, cond_tokens, data, torch.zeros(count, dtype=torch.float32))
            assert packed.vision is not None
            # Same-sample multi-rank execution as the original model: the seeds of group
            # rank 0 drive every rank of the CP group and then of the CFG-parallel pair,
            # and that pair splits the two guidance branches (see cfg_branches).
            parallel_dims = self.pipeline.parallel_dims
            distributed = parallel_dims is not None and torch.distributed.is_initialized()
            cfgp_group = parallel_dims.cfgp_mesh.get_group() if distributed and parallel_dims.cfgp_enabled else None
            ep_group = parallel_dims.moe_mesh["ep"].get_group() if distributed and parallel_dims.ep_enabled else None
            if distributed:
                for enabled, mesh in (
                    (parallel_dims.cp_enabled, parallel_dims.cp_mesh),
                    (parallel_dims.cfgp_enabled, parallel_dims.cfgp_mesh),
                ):
                    if enabled:
                        seeds = torch.tensor(list(seed), dtype=torch.int64, device=self.pipeline.device)  # [n]
                        torch.distributed.broadcast(seeds, group=mesh.get_group(), group_src=0)
                        seed = seeds.tolist()
            # Derived after the seed broadcast: every vision item of a sample starts from its
            # sample's (group-rank-0) seed, as the original did.
            item_seeds = [
                sample_seed for sample_seed, items in zip(seed, items_per_sample, strict=True) for _ in range(items)
            ]
            item_noise = []
            for clean, mask, sample_seed in zip(clean_latents, packed.vision.condition_mask, item_seeds, strict=True):
                noise = arch_invariant_rand(tuple(clean.shape), torch.float32, self.pipeline.device, sample_seed)
                item_noise.append((mask * clean + (1.0 - mask) * noise).reshape(-1))
            # The solver runs one flattened stream per SAMPLE holding that sample's items in
            # packing order, seeded once per sample, exactly as the original concatenated them:
            # the fixed-step solver draws its fresh noise and normalize_cfg takes its norm over
            # the whole stream, so a two-item editing sample must share one stream.
            item_sizes = [clean.numel() for clean in clean_latents]
            item_bounds = [0]
            for items in items_per_sample:
                item_bounds.append(item_bounds[-1] + items)
            sample_slices = [slice(lo, hi) for lo, hi in zip(item_bounds[:-1], item_bounds[1:], strict=True)]
            initial_noise = [torch.cat(item_noise[sample]) for sample in sample_slices]
            initial_noise, specs = action_generation.initial_streams(initial_noise, actions, packed, seed)
            initial_noise, sound_specs = sound_generation.initial_streams(initial_noise, data, packed, seed)
            # legacy omni_mot_model.py:4551-4595 (_action_inference_schedule) and :5210-5266: a model trained with
            # ``independent_action_schedule`` denoises its noisy action block on its own UniPC schedule (``shift_action``)
            # next to the vision schedule (the caller's ``shift``), and the network sees each block's own timestep.
            # The original model keeps the FSDP shard group's collective sequence aligned with two
            # reductions on the dp_shard group (ShardGroup); without a shard group both are the
            # local values.
            shard_group = ShardGroup.of(distributed, parallel_dims, self.pipeline.device)
            # Agreed over the shard group before its first collective (the text K/V agreement below): the refusal
            # depends on this replica's requests, so one replica refusing alone would stall the others.
            component_schedule = self._agreed_independent_action_schedule(
                specs, sound_specs, shift=shift, sampler=sampler, shard_group=shard_group
            )
            # Batched CFG evaluates both guidance branches of a guided step as one forward of twice
            # the items (conditional samples first) over doubled plans and data, as the original's
            # fast path did; CFG parallelism takes precedence (the original disabled it at setup).
            # D-T2-1: the original's Transfer entry never requested batched CFG and its fast path needed no
            # postprocess (omni_mot_model.py:4212-4216).
            # Agreed over the shard group like the other per-request choices: ``auto`` decides per batch from its token
            # count, so replicas that share an FSDP shard group can ask for different modes, and one replica running
            # two forwards a step against another's one would misalign the group's collectives.
            batched_cfg = _all_group_ranks_allow(
                bool(use_batched_cfg) and cfgp_group is None and controls is None,
                shard_group.group,
                shard_group.device,
            )
            if batched_cfg:
                plans_doubled, data_doubled = doubled_context(plans, data)
                tokens_doubled = cond_tokens + uncond_tokens
            # Request-local text K/V reuse as the original: eligibility agreed over the shard group, then the
            # CFG-parallel pair, then the EP group; one cache per guidance branch (a shared one under batched CFG), request-scoped.
            text_kv = text_kv_reuse.request_reuse(
                self.pipeline,
                plans,
                data,
                cond_tokens=cond_tokens,
                uncond_tokens=uncond_tokens,
                guidance=guidance,
                batched_cfg=batched_cfg,
                shard_group=shard_group.group,
                cfgp_group=cfgp_group,
                ep_group=ep_group,
            )
            # Request-local packed-sequence templates as the original: built once per guidance branch from the same
            # plans / data (the doubled objects for the fused forward), installed for the solver run, their noisy tokens
            # and timesteps refreshed per call. No collective, so their place after the text K/V agreement is inert.
            templates = pack_templates.request_templates(
                self.pipeline,
                plans,
                data,
                cond_tokens=cond_tokens,
                uncond_tokens=uncond_tokens,
                guidance=guidance,
                batched_cfg=batched_cfg,
                doubled=(plans_doubled, tokens_doubled, data_doubled) if batched_cfg else None,
            )
            # The original's control-CFG postprocess (transfer.py:1157-1262): targets-only plans / data built once, the
            # step rule and mix applied in velocity_fn; None without controls or at control_guidance == 1.0.
            control_cfg = control_generation.control_guidance(controls)
            target_indexes = control_generation.target_item_indexes(items_per_sample) if control_cfg is not None else []
            plans_nc = control_generation.no_control_plans(plans) if control_cfg is not None else plans
            data_nc = (
                control_generation.no_control_data(data, items_per_sample, plans) if control_cfg is not None else data
            )

            def cfg_branches(
                noise: list[torch.Tensor],
                timestep: torch.Tensor,
                extra: tuple[list[torch.Tensor], ...] = (),
                sound_states: list[torch.Tensor] | None = None,
                action_kwargs: Mapping[str, torch.Tensor] | None = None,
            ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
                """Return this step's (conditional, unconditional) velocities on every rank.

                Without CFG parallelism both branches run on this rank. With it, CFG-parallel
                rank 0 runs the conditional and rank 1 the unconditional forward, and the pair
                swaps its velocities (one tensor per vision item) as the original did, so both ranks hold the
                same bytes and the combination in ``velocity_fn`` is rank-independent.
                ``action_kwargs`` carries the action block's own timestep under an independent action schedule.
                """
                action_kwargs = action_kwargs or {}
                if cfgp_group is None:
                    return (
                        self.pipeline._velocity(
                            noise,
                            timestep,
                            cond_tokens,
                            plans,
                            data,
                            *extra,
                            **sound_generation.velocity_kwargs(sound_states),
                            **text_kv.memory_for(cond_tokens),
                            **action_kwargs,
                        ),
                        self.pipeline._velocity(
                            noise,
                            timestep,
                            uncond_tokens,
                            plans,
                            data,
                            *extra,
                            **sound_generation.velocity_kwargs(sound_states),
                            **text_kv.memory_for(uncond_tokens),
                            **action_kwargs,
                        ),
                    )
                first = parallel_dims.cfgp_rank == 0
                tokens = cond_tokens if first else uncond_tokens
                own = self.pipeline._velocity(
                    noise,
                    timestep,
                    tokens,
                    plans,
                    data,
                    *extra,
                    **sound_generation.velocity_kwargs(sound_states),
                    **text_kv.memory_for(tokens),
                    **action_kwargs,
                )
                peer_values = [torch.empty_like(value) for value in own]
                peer = (parallel_dims.cfgp_rank + 1) % parallel_dims.cfgp_size
                ops = []
                for value, received in zip(own, peer_values, strict=True):
                    ops.append(
                        torch.distributed.P2POp(torch.distributed.isend, value, group_peer=peer, group=cfgp_group)
                    )
                    ops.append(
                        torch.distributed.P2POp(torch.distributed.irecv, received, group_peer=peer, group=cfgp_group)
                    )
                for request in torch.distributed.batch_isend_irecv(ops):
                    request.wait()
                return (own, peer_values) if first else (peer_values, own)

            first_timestep: torch.Tensor | None = None
            # RF-033-3: the original's diffusion-time cache (SeaCache, inference/optimization/diffusion_cache.py) is
            # told each registered solver step and the denoise pathways it will run before the step's forwards
            # (omni_mot_model.py:4312, :4395-4409, :4540-4542); unregistered calls -- the padding calls below --
            # bypass caching (:4559). The installer leaves the step hook on the pipeline next to the cache.
            begin_cache_step = getattr(self.pipeline, "_diffusion_cache_begin_step", None)
            cache_step_index: int | None = None

            def _step_callback(step_index: int, step_count: int) -> None:
                nonlocal cache_step_index
                cache_step_index = step_index

            def velocity_fn(
                noise: list[torch.Tensor], timestep: torch.Tensor, action_timestep: torch.Tensor | None = None
            ) -> list[torch.Tensor]:
                nonlocal first_timestep
                torch.compiler.cudagraph_mark_step_begin()
                if first_timestep is None:
                    first_timestep = timestep  # [1,1], the schedule's first value; reused by the padding calls
                # Timesteps are per sample in the packer, not per vision item.
                timestep = timestep.repeat(count, 1)
                # The action block's own timestep [1,1] under an independent action schedule (legacy velocity_fn's
                # ``action_timestep``); without it the packer gives the action tokens the vision timestep.
                action_kwargs: dict[str, torch.Tensor] = (
                    {} if action_timestep is None else {"action_timestep": action_timestep.repeat(count, 1)}
                )
                # The denoiser sees one entry per item: split every sample stream into its
                # items and concatenate the per-item velocities per sample again.
                noise, sound_states = sound_generation.split_sound_states(noise, sound_specs)
                noise, extra = action_generation.split_action_states(noise, specs)
                items = [
                    part
                    for stream, sample in zip(noise, sample_slices, strict=True)
                    for part in torch.split(stream, item_sizes[sample])
                ]
                # A step's forwards are decided from rank-invariant inputs before its first
                # forward: one conditional forward, or the two guidance branches.
                needs_cfg = guidance != 1.0
                if needs_cfg and guidance_interval is not None:
                    needs_cfg = guidance_interval[0] < timestep[0].item() < guidance_interval[1]
                # Every shard rank issues a step's guided forwards as soon as one rank's step is
                # guided, so the FSDP all-gather sequence stays aligned; a rank whose own step is
                # unguided still returns its conditional velocity, as the original did.
                any_needs_cfg = shard_group.any(needs_cfg)
                if begin_cache_step is not None and cache_step_index is not None:
                    begin_cache_step(
                        cache_step_index,
                        any_needs_cfg,
                        batched_cfg=batched_cfg,
                        # omni_mot_model.py:4395-4409: no CFG-parallel pathway while a postprocess is present
                        cfgp_rank=parallel_dims.cfgp_rank if cfgp_group is not None and control_cfg is None else None,
                        cfg_branches=control_cfg.cfg_branches(timestep) if control_cfg is not None else (),
                    )
                if control_cfg is not None:
                    # omni_mot_model.py:4476-4499: conditional forward, the postprocess (transfer.py:1219-1258: the
                    # no-control forward on the target items and the mix while the interval is active), then the
                    # unconditional forward on this rank -- the CFG-parallel split is not used on this path (:4455-4458).
                    def forward(
                        tokens: list[list[int]],
                        noisy: list[torch.Tensor],
                        plans_: list[SequencePlan],
                        data_: GenerationDataClean,
                    ) -> list[torch.Tensor]:
                        return self.pipeline._velocity(
                            noisy,
                            timestep,
                            tokens,
                            plans_,
                            data_,
                            *extra,
                            **sound_generation.velocity_kwargs(sound_states),
                            **text_kv.memory_for(tokens),
                        )

                    conditional = forward(cond_tokens, items, plans, data)
                    if control_cfg.active(timestep):
                        # transfer.py:1222-1231: the text-guidance-0 refusal and the effective scale precede the forward.
                        effective = control_cfg.effective(guidance if needs_cfg else 1.0)
                        # transfer.py:1237-1246: the no-control forward takes no pack template / text-K/V memory; both
                        # are selected by token-list identity, so it gets a fresh list.
                        no_control = forward(list(cond_tokens), [items[i] for i in target_indexes], plans_nc, data_nc)
                        conditional = control_generation.mix_control_velocities(
                            conditional, no_control, target_indexes, effective
                        )
                    conditional = sound_generation.join_velocities(conditional, sample_slices, specs, sound_states)
                    if not any_needs_cfg:
                        return conditional
                    unconditional = sound_generation.join_velocities(
                        forward(uncond_tokens, items, plans, data), sample_slices, specs, sound_states
                    )
                    if not needs_cfg:
                        return conditional
                    predicted = [u + guidance * (c - u) for c, u in zip(conditional, unconditional, strict=True)]
                    if normalize_cfg:
                        predicted = [
                            v * (torch.norm(c) / (torch.norm(v) + 1e-8)).clamp(min=0.0, max=1.0)
                            for v, c in zip(predicted, conditional, strict=True)
                        ]
                    return predicted
                if not any_needs_cfg:
                    conditional = self.pipeline._velocity(
                        items,
                        timestep,
                        cond_tokens,
                        plans,
                        data,
                        *extra,
                        **sound_generation.velocity_kwargs(sound_states),
                        **text_kv.memory_for(cond_tokens),
                        **action_kwargs,
                    )
                    return sound_generation.join_velocities(conditional, sample_slices, specs, sound_states)
                if batched_cfg:
                    both = self.pipeline._velocity(
                        items + items,
                        torch.cat([timestep, timestep]),
                        tokens_doubled,
                        plans_doubled,
                        data_doubled,
                        *action_generation.doubled_action_states(extra),
                        **sound_generation.velocity_kwargs(sound_generation.doubled_sound_states(sound_states)),
                        **text_kv.batched_memory(),
                        **{key: torch.cat([value, value]) for key, value in action_kwargs.items()},
                    )
                    conditional, unconditional = sound_generation.split_doubled_velocities(
                        both, len(items), sound_states, split_doubled
                    )
                else:
                    conditional, unconditional = cfg_branches(items, timestep, extra, sound_states, action_kwargs)
                conditional = sound_generation.join_velocities(conditional, sample_slices, specs, sound_states)
                if not needs_cfg:
                    return conditional
                unconditional = sound_generation.join_velocities(unconditional, sample_slices, specs, sound_states)
                predicted = [u + guidance * (c - u) for c, u in zip(conditional, unconditional, strict=True)]
                if normalize_cfg:
                    predicted = [
                        v * (torch.norm(c) / (torch.norm(v) + 1e-8)).clamp(min=0.0, max=1.0)
                        for v, c in zip(predicted, conditional, strict=True)
                    ]
                return predicted

            # Every shard rank walks the shard group's maximum solver step count; the difference
            # is padded after the sampler run with discarded calls (the original ran a second,
            # discarded solver pass of that length).
            aligned_steps = aligned_steps_for(num_steps, fixed_step_config)
            extra = shard_group.max(aligned_steps) - aligned_steps
            options: dict[str, Any] = {"num_steps": num_steps, "shift": float(shift), "seed": list(seed)}
            if fixed_step:
                # The fixed-step solver walks its configured t_list (num_steps and
                # shift are ignored; the original passed shift=0.0) and re-imposes the
                # clean conditioning entries after every step from the flattened clean
                # latents and their condition masks, concatenated per sample like the streams.
                options["shift"] = 0.0
                item_masks = [
                    (mask.to(dtype=clean.dtype, device=clean.device) * torch.ones_like(clean)).reshape(-1)
                    for clean, mask in zip(clean_latents, packed.vision.condition_mask, strict=True)
                ]
                options["condition_reference"] = [
                    torch.cat([clean.reshape(-1) for clean in clean_latents[sample]]) for sample in sample_slices
                ]
                options["condition_mask"] = [torch.cat(item_masks[sample]) for sample in sample_slices]
                action_generation.extend_fixed_step_conditions(options, actions, packed, specs, self.pipeline.device)
                sound_generation.extend_fixed_step_conditions(options, data, packed, sound_specs, self.pipeline.device)
            with text_kv.installed(), templates.installed(self.pipeline):
                if component_schedule is not None:
                    assert isinstance(sampler, UniPCSampler)
                    # One joint forward per step with the component-ordered timesteps (vision, action), as the
                    # original's _sample_latents did (omni_mot_model.py:5250-5259).
                    results = sample_component_unipc(
                        lambda values, timesteps: velocity_fn(values, timesteps[0], timesteps[1]),
                        initial_noise,
                        cfg=sampler.cfg,
                        schedule=component_schedule,
                        num_steps=num_steps,
                        step_callback=_step_callback,
                    )
                else:
                    results = sampler(velocity_fn, initial_noise, step_callback=_step_callback, **options)
                assert isinstance(results, list)
                cache_step_index = None  # the padding calls are not registered steps: they bypass caching
                # Under an independent action schedule the padding calls give the action block the vision timestep;
                # their velocities are discarded, so only the forward count (the FSDP collective sequence) matters.
                pad_solver_calls(velocity_fn, results, first_timestep, extra)
            # Return only generated items: with two items per sample the last one, the only
            # item with noised frames (the original's is_item_generated with an empty plan).
            generated = []
            results, sound_states = sound_generation.split_sound_states(results, sound_specs)
            vision_results, _ = action_generation.split_action_states(results, specs)
            for stream, sample in zip(vision_results, sample_slices, strict=True):
                clean = clean_latents[sample][-1]
                generated.append(torch.split(stream, item_sizes[sample])[-1].reshape(clean.shape))
            result: list[torch.Tensor] | dict[str, list[torch.Tensor]] = generated
            if actions is not None:
                result = action_generation.generation_result(generated, results, specs, actions)
            return sound_generation.generation_result(result, sound_states)

    def _agreed_independent_action_schedule(
        self,
        specs: Sequence[action_generation.ActionStreamSpec] | None,
        sound_specs: Sequence[Any] | None,
        *,
        shift: float,
        sampler: UniPCSampler | FixedStepSampler,
        shard_group: ShardGroup,
    ) -> ComponentSchedule | None:
        """:meth:`_independent_action_schedule`, with its refusal made collective-safe across the FSDP shard group.

        Whether a request is refused depends on this replica's own batch (e.g. a WAM request on an
        ``independent_action_schedule`` checkpoint without ``shift_action``, while another replica runs forward
        dynamics), so the shard ranks agree on it before any shard collective: if any of them refuses, every one
        raises instead of the others entering the denoiser's collectives alone. The agreement only runs for a model
        trained with ``independent_action_schedule`` (training config, identical on every rank), the only case in
        which this entry can refuse, so other models keep their collective sequence unchanged.
        """
        refusal: ValueError | None = None
        schedule: ComponentSchedule | None = None
        try:
            schedule = self._independent_action_schedule(specs, sound_specs, shift=shift, sampler=sampler)
        except ValueError as error:
            refusal = error
        rf_config = self.pipeline.config.rectified_flow_training_config
        refused_anywhere = (
            shard_group.any(refusal is not None)
            if getattr(rf_config, "independent_action_schedule", False)
            else refusal is not None
        )
        if refusal is not None:
            raise refusal
        if refused_anywhere:
            raise ValueError(
                "Independent action inference was refused on another FSDP shard rank of this request; "
                "refusing here too so the shard group's collectives stay aligned"
            )
        return schedule

    def _independent_action_schedule(
        self,
        specs: Sequence[action_generation.ActionStreamSpec] | None,
        sound_specs: Sequence[Any] | None,
        *,
        shift: float,
        sampler: UniPCSampler | FixedStepSampler,
    ) -> ComponentSchedule | None:
        """The (vision, action) UniPC schedule of ``generate_latents`` for a model trained with an independent action
        schedule, else ``None`` (one shared schedule).

        The CLI/API entry of the schedule ``_action_inference_schedule`` builds for ``generate_samples_from_batch``:
        both call ``_resolve_modality_shifts``, so the opt-in rule, ``shift_action`` and the refusals (no
        ``shift_action``, a non-UniPC solver) cannot drift. Here it applies only when the batch denoises actions
        (``specs``) and the vision shift is the caller's ``shift`` (always explicit on this entry); only the stream
        layout ([vision | action] per sample, no sound) is built from this entry's own specs.
        """
        # generate_latents always receives the caller's vision ``shift`` (so it is explicit) and takes the action shift
        # from the training config: the shared resolver decides. ``has_velocity_postprocess`` is False because the
        # only velocity postprocess on this entry is the control guidance, and control requests are exclusive with
        # action generation (refused where the controls are built), so no batch reaches here with both.
        shift, action_shift = _resolve_modality_shifts(
            self.pipeline.config.rectified_flow_training_config,
            shift=shift,
            explicit_vision_shift=True,
            has_vision=True,
            has_noisy_actions=bool(specs),
            action_shift=None,
            uses_unipc=isinstance(sampler, UniPCSampler),
            has_velocity_postprocess=False,
            resolve_vision_shift=lambda: shift,
        )
        if not specs or action_shift is None:
            return None
        if sound_specs:
            raise ValueError("Independent action inference requires an RGB/action layout for every sample")
        log.info(f"Using modality schedules: vision_shift={shift}, action_shift={action_shift}")
        return ComponentSchedule(
            shifts=(float(shift), float(action_shift)),
            lengths=[(spec.vision_numel, spec.numel) for spec in specs],
        )

    @torch.no_grad()
    def generate(self, prompts: Sequence[str], **kwargs: Any) -> list[torch.Tensor] | dict[str, list[torch.Tensor]]:
        """Decode each generated latent to the tokenizer's [1,3,T,H,W] pixel range; an action list passes through."""
        options = dict(kwargs)
        use_ema = options.pop("use_ema", False)
        with self._sampling_scope(use_ema=use_ema):
            return action_generation.decode_generated(self.generate_latents(prompts, **options), self.pipeline.decode)

    def _set_up_training_schedules(self) -> None:
        # Get shift values - support both int and dict-based resolution lookup.
        from cosmos_framework.generation.diffusion.process import RectifiedFlow

        rf_config = self.config.rectified_flow_training_config

        def resolve_shift(shift_config: Any, dynamic_shift_key: str) -> int:
            if isinstance(shift_config, int):
                return shift_config

            shift_dict = dict(shift_config)
            # Token-count-based dicts hold no per-resolution value; the shift is derived per batch
            # in `_get_train_noise_level_vision`, so initialize the scheduler with the identity
            # shift instead of failing the resolution lookup.
            if dynamic_shift_key in shift_dict:
                return 1
            resolution = self.config.resolution
            if resolution not in shift_dict:
                raise ValueError(
                    f"Resolution '{resolution}' not found in shift dict. Available resolutions: {list(shift_dict.keys())}"
                )
            return shift_dict[resolution]

        shift_video = resolve_shift(rf_config.shift, "dynamic_shift_base_num_tokens_video")
        _shift_image_cfg = getattr(rf_config, "shift_image", None)
        shift_image = resolve_shift(
            _shift_image_cfg if _shift_image_cfg is not None else rf_config.shift,
            "dynamic_shift_base_num_tokens_image",
        )

        # Rectified Flow timestep scheduler and sampler for training (separate for image and video)
        if self.config.vision_gen:
            self.rectified_flow_image = RectifiedFlow(
                velocity_field=self.pipeline.net,
                train_time_distribution=rf_config.train_time_image_distribution,
                use_dynamic_shift=rf_config.use_dynamic_shift,
                shift=shift_image,
                train_time_weight_method=rf_config.train_time_weight,
                device=torch.device(DEVICE),
                dtype=self.pipeline.tensor_kwargs_fp32["dtype"],
            )
            self.rectified_flow_video = RectifiedFlow(
                velocity_field=self.pipeline.net,
                train_time_distribution=rf_config.train_time_video_distribution,
                use_dynamic_shift=rf_config.use_dynamic_shift,
                shift=shift_video,
                train_time_weight_method=rf_config.train_time_weight,
                device=torch.device(DEVICE),
                dtype=self.pipeline.tensor_kwargs_fp32["dtype"],
            )
        if self.config.action_gen:
            self.rectified_flow_action = RectifiedFlow(
                velocity_field=self.pipeline.net,
                train_time_distribution=self.config.rectified_flow_training_config.train_time_action_distribution,
                use_dynamic_shift=self.config.rectified_flow_training_config.use_dynamic_shift,
                shift=shift_video,
                train_time_weight_method=self.config.rectified_flow_training_config.train_time_weight,
                device=torch.device(DEVICE),
                dtype=self.pipeline.tensor_kwargs_fp32["dtype"],
            )
        if self.config.sound_gen:
            self.rectified_flow_sound = RectifiedFlow(
                velocity_field=self.pipeline.net,
                train_time_distribution=self.config.rectified_flow_training_config.train_time_sound_distribution,
                use_dynamic_shift=self.config.rectified_flow_training_config.use_dynamic_shift,
                shift=shift_video,
                train_time_weight_method=self.config.rectified_flow_training_config.train_time_weight,
                device=torch.device(DEVICE),
                dtype=self.pipeline.tensor_kwargs_fp32["dtype"],
            )

    def init_optimizer_scheduler(
        self, optimizer_config: LazyDict, scheduler_config: LazyDict
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        """Creates the optimizer and scheduler for the model.

        Args:
            optimizer_config (LazyDict): The lazy config for the optimizer.
            scheduler_config (LazyDict): The lazy config for the learning rate scheduler.

        Returns:
            optimizer (torch.optim.Optimizer): The model optimizer.
            scheduler (torch.optim.lr_scheduler.LRScheduler): The optimization scheduler.
        """
        if self.inference_mode:
            raise RuntimeError("An inference-only executor cannot initialize or execute training.")

        optimizer = lazy_instantiate(optimizer_config, model=self.pipeline)
        scheduler = lazy_instantiate(scheduler_config, optimizer=optimizer)
        return optimizer, scheduler

    def _record_optimizer_window_modality_activity(
        self, global_input_presence: torch.Tensor, global_target_presence: torch.Tensor
    ) -> None:  # [6] each
        """Accumulate streams with input tokens and loss targets until the optimizer step."""
        input_presence = global_input_presence.detach().to(dtype=torch.bool)  # [6]
        target_presence = global_target_presence.detach().to(dtype=torch.bool)  # [6]
        if self._optimizer_window_modality_input_presence is None:
            self._optimizer_window_modality_input_presence = input_presence.clone()  # [6]
        else:
            self._optimizer_window_modality_input_presence.logical_or_(input_presence)  # [6]
        if self._optimizer_window_modality_target_presence is None:
            self._optimizer_window_modality_target_presence = target_presence.clone()  # [6]
        else:
            self._optimizer_window_modality_target_presence.logical_or_(target_presence)  # [6]

    def _suppress_globally_absent_modality_updates(self, optimizer: torch.optim.Optimizer) -> None:
        """Turn FSDP dummy grads back into optimizer-inactive ``None`` grads."""
        from cosmos_framework.data.sequence_packing.common.modality import MODALITIES
        from cosmos_framework.runtime.manifests.mot_training import ParameterActivityRequirement

        input_presence = self._optimizer_window_modality_input_presence  # [6] or None
        target_presence = self._optimizer_window_modality_target_presence  # [6] or None
        self._optimizer_window_modality_input_presence = None
        self._optimizer_window_modality_target_presence = None
        if input_presence is None or target_presence is None:
            return

        modalities_with_inputs = {
            name: bool(active) for name, active in zip(MODALITIES, input_presence.tolist(), strict=True)
        }
        modalities_with_targets = {
            name: bool(active) for name, active in zip(MODALITIES, target_presence.tolist(), strict=True)
        }
        modalities_with_inputs["vision"] = modalities_with_inputs["image"] or modalities_with_inputs["video"]
        modalities_with_targets["vision"] = modalities_with_targets["image"] or modalities_with_targets["video"]
        inner_optimizers = getattr(optimizer, "optimizers", (optimizer,))
        optimizer_param_ids = {
            id(param)
            for inner_optimizer in inner_optimizers
            for group in inner_optimizer.param_groups
            for param in group["params"]
        }
        activity_by_id = self.pipeline._modality_parameter_activity_by_id
        for param in self.pipeline.net.parameters():
            activity = activity_by_id.get(id(param))
            if activity is None:
                continue
            if activity.requirement is ParameterActivityRequirement.INPUT_PRESENT:
                is_active = any(modalities_with_inputs[modality] for modality in activity.modalities)
            else:
                is_active = any(modalities_with_targets[modality] for modality in activity.modalities)
            if not is_active and id(param) in optimizer_param_ids and param.grad is not None:
                param.grad = None

    def on_before_optimizer_step(
        self, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler, iteration: int
    ) -> None:
        """Suppress dummy updates, then update the gen-tower MoE routing state."""
        from cosmos_framework.runtime.manifests.mot_training import (
            update_expert_biases,
            update_router_biases,
        )

        del scheduler
        self._suppress_globally_absent_modality_updates(optimizer)

        dp_mesh = self.pipeline.parallel_dims.dp_mesh if self.pipeline.parallel_dims else None

        # Aux-loss-free load balancing (only when enabled).
        if self.pipeline._uses_aux_loss_free_load_balancing:
            update_expert_biases(
                net=self.pipeline.net,
                device_mesh=dp_mesh,
            )

        # EMA-tracked token-constant de-sink bias (a checkpointed buffer). Independent of
        # expert-load bias correction; the update reduces the per-step token stats across the DP mesh so
        # the buffer is identical on every rank.
        if self.pipeline._uses_ema_router_bias:
            update_router_biases(net=self.pipeline.net, device_mesh=dp_mesh)
        self.sync_ema_buffers()

    def sync_ema_buffers(self) -> None:
        """Mirror checkpointed MoE buffers omitted by the parameter-only EMA worker.

        Callers own any cross-rank source-buffer update before this seam; it only
        copies the resulting persistent state into the checkpointed EMA network.
        """
        from cosmos_framework.runtime.manifests.mot_training import (
            sync_expert_biases_to_ema,
            sync_router_biases_to_ema,
        )

        if not self.config.ema.enabled:
            return
        if self.pipeline._uses_aux_loss_free_load_balancing:
            sync_expert_biases_to_ema(net=self.pipeline.net, net_ema=self.pipeline.net_ema)
        if self.pipeline._uses_ema_router_bias:
            sync_router_biases_to_ema(net=self.pipeline.net, net_ema=self.pipeline.net_ema)

    def on_before_zero_grad(
        self, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler, iteration: int
    ) -> None:
        """
        update the net_ema
        """
        del scheduler, optimizer

        if self.config.ema.enabled:
            # calculate beta for EMA update
            ema_beta = self.ema_beta(iteration)
            self.pipeline.net_ema_worker.update_average(self.pipeline.net, self.pipeline.net_ema, beta=ema_beta)

    # ------------------------ helpers ------------------------

    def memory_init_training(
        self,
        gen_data_clean: GenerationDataClean,
        data_batch: dict[str, Any],
        input_text_indexes: list[list[int]],
    ) -> tuple[GenerationDataClean, dict]:
        """Prepare the memory for a single training step.

        Called at the start of ``training_step`` to give the causal subclass
        an injection point for memory-based segment handling (frame trimming,
        segment bookkeeping, cache resets, packing overrides).

        The base implementation returns *gen_data_clean* unmodified and a
        default memory_info dict that does not support memory-backed training.

        The ``skip_text`` and ``initial_temporal`` offset fields are required,
        and are used for both sequence packing and memory.

        Returns:
            ``(gen_data_clean, memory_info)`` where *memory_info* is a dict with keys:
            ``skip_text``, ``initial_temporal_offset``
        """
        return gen_data_clean, {
            "skip_text": False,
            "initial_temporal_offset": 0,
        }

    def build_memory_state(
        self,
        packed_seq: PackedSequence,
        memory_info: dict,
    ) -> MemoryState | None:
        """Construct a ``MemoryState`` from a packed sequence and context dict.

        Called after packing in ``training_step()``. The base implementation
        returns ``None`` (no persistent memory). Causal training executors can
        override this to construct the appropriate training memory state.

        Args:
            packed_seq: The packed multi-modal sequence produced by
                ``pack_input_sequence``.
            memory_info: Context dict returned by ``memory_init_training()``
                for the training path. See ``memory_init_training()`` for the base keys.
        """
        return None

    def pre_noise_memory_hook(
        self,
        packed_sequence: PackedSequence,
        gen_data_clean: GenerationDataClean,
        memory_info: dict,
    ) -> dict:
        """Hook called after sequence packing and before noising. Returns (possibly updated) memory_info.

        The packed sequence still contains clean tokens at this point.
        Override in subclasses to run a clean forward pass (e.g. for teacher forcing).
        """
        return memory_info

    def _prepare_high_resolution_training_batch(
        self,
        data_batch: dict[str, Any],
        sequence_plans: list[SequencePlan],
    ) -> None:
        """Resolve and validate paired-SR training samples before the VAE runs.

        Each SR sample carries its vision items as ``[LR, HR]`` with one ``image_size`` per item, and a
        plan that shares one temporal grid and scales the LR's spatial positions into the HR's.
        """
        from cosmos_framework.datasets.generator.utils import (
            SR_SAMPLE_METADATA_KEYS,
            SR_SAMPLE_TYPE_KEY,
        )

        if not any(key in data_batch for key in (SR_SAMPLE_TYPE_KEY, *SR_SAMPLE_METADATA_KEYS)):
            return
        if "sample_is_image" in data_batch:
            # The mixed collator has already normalized every vision item into the flat video column.
            # Validate SR samples in their native image/video layout, then scatter their routes back.
            counts = data_batch["num_vision_items_per_sample"]
            media = data_batch[self.pipeline.input_video_key]
            sizes = data_batch["image_size"]
            if len(media) != sum(counts) or len(sizes) != len(media):
                raise ValueError("Mixed SR pixels, image sizes and per-sample item counts must align.")
            sample_types, _ = aligned_sr_sample_metadata(data_batch, len(sequence_plans))
            metadata = {
                key: aligned_optional_batch_values(data_batch, key, len(sequence_plans))
                for key in (SR_SAMPLE_TYPE_KEY, *SR_SAMPLE_METADATA_KEYS)
            }
            routes: list[str | None] = [None] * len(media)
            offset = 0
            minimum_sr_tokens = 0
            for index, (count, image, sample_type, plan) in enumerate(
                zip(counts, data_batch["sample_is_image"], sample_types, sequence_plans, strict=True)
            ):
                items = slice(offset, offset + count)
                offset += count
                if sample_type is None:
                    if any(values[index] is not None for values in metadata.values()):
                        raise ValueError(f"SR metadata on ordinary sample {index}.")
                    continue
                if count != 2:
                    raise ValueError("Paired SR training requires exactly two vision items per sample, [LR, HR].")
                key = self.pipeline.input_image_key if image else self.pipeline.input_video_key
                pair = {
                    key: [media[items]],
                    "image_size": sizes[items],
                    **{name: [values[index]] for name, values in metadata.items()},
                }
                minimum_sr_tokens += MoTPipelineExecutor._prepare_paired_sr_training_batch(self, pair, [plan])
                routes[items] = pair["vision_tokenizer_resolution"]
            budget = self.pipeline.config.max_num_tokens_after_packing
            if budget >= 0 and minimum_sr_tokens > budget:
                raise ValueError(f"Paired SR samples require at least {minimum_sr_tokens} tokens, exceeding {budget}.")
            data_batch["vision_tokenizer_resolution"] = routes
            return
        MoTPipelineExecutor._prepare_paired_sr_training_batch(self, data_batch, sequence_plans)

    def _prepare_paired_sr_training_batch(self, data_batch: dict[str, Any], sequence_plans: list[SequencePlan]) -> int:
        from cosmos_framework.data.sequence_packing.common.modality import compute_text_split_length
        from cosmos_framework.datasets.generator.utils import (
            IMAGE_RES_SIZE_INFO,
            SR_IMAGE_MODALITIES,
            SR_LR_TOKENIZER_RESOLUTION_KEY,
            SR_PAIRED_SAMPLE_TYPE,
            SR_SAMPLE_TYPE_KEY,
            SR_VIDEO_MODALITIES,
            VIDEO_RES_SIZE_INFO,
        )
        from cosmos_framework.runtime.manifests.wan2pt2 import Wan2pt2VAEInterface

        high_resolution = getattr(self.pipeline.config, "high_resolution", None)
        if high_resolution is None or not high_resolution.enabled:
            raise ValueError("Paired SR training input requires an enabled checkpoint capability.")
        is_image_batch = self.pipeline.is_image_batch(data_batch)
        media_key = self.pipeline.input_image_key if is_image_batch else self.pipeline.input_video_key
        resolution_sizes = IMAGE_RES_SIZE_INFO if is_image_batch else VIDEO_RES_SIZE_INFO
        batch_size = len(sequence_plans)

        media = data_batch.get(media_key)
        if not isinstance(media, (list, tuple)) or len(media) != batch_size:
            raise ValueError(f"Paired SR training requires one vision list per sample in {media_key}.")
        if any(not isinstance(sample, (list, tuple)) or len(sample) != 2 for sample in media):
            raise ValueError("Paired SR training requires exactly two vision items per sample, [LR, HR].")
        lr_media = [self.pipeline._unwrap_vision_item(sample[0]) for sample in media]  # list[[C,(T),H_lr,W_lr]]
        target_media = [self.pipeline._unwrap_vision_item(sample[1]) for sample in media]  # list[[C,(T),H,W]]

        image_sizes = data_batch.get("image_size")
        if not isinstance(image_sizes, (list, tuple)):
            raise ValueError("Paired SR training requires per-item image_size metadata.")
        # The iterative loader flattens per-item sizes; a plain collate keeps one list per sample.
        size_items = [
            size for entry in image_sizes for size in (entry if isinstance(entry, (list, tuple)) else [entry])
        ]  # list[[4] or [1,4]]
        if len(size_items) != 2 * batch_size or any(
            not isinstance(size, torch.Tensor) or size.numel() != 4 for size in size_items
        ):
            raise ValueError("Paired SR training requires one four-value image_size entry per vision item.")
        requested_sizes = [
            (int(size.reshape(-1)[1].item()), int(size.reshape(-1)[0].item())) for size in size_items[1::2]
        ]

        sample_types, sr_modalities = aligned_sr_sample_metadata(data_batch, batch_size)
        lr_routes = aligned_optional_batch_values(data_batch, SR_LR_TOKENIZER_RESOLUTION_KEY, batch_size)
        if any(sample_type != SR_PAIRED_SAMPLE_TYPE for sample_type in sample_types):
            raise ValueError(f"Every sample in a paired SR batch requires {SR_SAMPLE_TYPE_KEY}='paired_sr'.")
        supported_modalities = SR_IMAGE_MODALITIES if is_image_batch else SR_VIDEO_MODALITIES
        resolved_capabilities: list[ResolutionCapability] = []
        sample_num_frames: list[int] = []
        for sample_idx, (plan, media_item, requested_size, modality, lr_route) in enumerate(
            zip(sequence_plans, target_media, requested_sizes, sr_modalities, lr_routes, strict=True)
        ):
            if modality not in supported_modalities:
                raise ValueError(f"Paired SR sample {sample_idx} has incompatible modality {modality!r}.")
            if plan.condition_frame_indexes_vision:
                raise ValueError(f"Paired SR modality {modality!r} requires no original conditioning frames.")
            num_frames = 1 if is_image_batch else int(media_item.shape[-3])
            sample_num_frames.append(num_frames)
            # Capabilities are unique per LR route, so one HR target can have several (e.g. 544 and 720 LR).
            matches = [
                capability
                for capability in high_resolution.capabilities
                if capability.modality == modality
                and capability.lr_resolution == lr_route
                and capability.num_frames == num_frames
                and capability.hr_resolution in resolution_sizes
                and requested_size in resolution_sizes[capability.hr_resolution].values()
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Paired SR training sample {sample_idx} has no unique checkpoint capability for "
                    f"{modality}, LR route {lr_route!r}, {requested_size}, and {num_frames} frame(s)."
                )
            resolved_capabilities.append(matches[0])

        validate_sr_training_samples(
            data_batch,
            lr_media,
            resolved_capabilities,
            requested_sizes,
            resolution_sizes,
            sr_workflow=high_resolution.sr_workflow,
            num_frames=sample_num_frames,
        )

        if self.pipeline.config.parallelism.vae_load_balance_group_size != 1:
            raise ValueError("Paired SR training requires vae_load_balance_group_size=1.")
        if self.pipeline.config.video_temporal_causal:
            raise ValueError("Paired SR training does not support causal autoregressive generation.")
        if data_batch.get("enable_per_camera_vae_encoding") is True or any(
            data_batch.get(key) is not None
            for key in (
                "sample_n_views",
                "num_video_frames_per_view",
                "num_vision_items_per_sample",
            )
        ):
            raise ValueError("Paired SR training does not support multiview or per-camera VAE encoding.")
        if not isinstance(self.pipeline.tokenizer_vision_gen, Wan2pt2VAEInterface):
            raise ValueError("Paired SR training requires the Wan2.2 vision tokenizer.")
        for sample_idx, (plan, lr_item, requested_size) in enumerate(
            zip(sequence_plans, lr_media, requested_sizes, strict=True)
        ):
            if (
                not plan.has_text
                or not plan.has_vision
                or plan.has_action
                or plan.has_sound
                or plan.has_lidar
                or plan.has_radar
            ):
                raise ValueError("Paired SR training requires text and one image or video target.")
            if plan.text_view_ids is not None:
                raise ValueError("Paired SR training does not support per-view captions.")
            # The LR covers the whole padded HR canvas, so its positions scale by HR bucket over LR size.
            expected_scale = (requested_size[1] / int(lr_item.shape[-2]), requested_size[0] / int(lr_item.shape[-1]))
            if not plan.share_vision_temporal_positions or plan.vision_spatial_position_scales != [
                expected_scale,
                None,
            ]:
                raise ValueError(
                    f"Paired SR sample {sample_idx} must share one temporal grid and scale its LR positions by "
                    f"{expected_scale}."
                )

        tokenizer_resolutions = [capability.tokenizer_resolution for capability in resolved_capabilities]
        encode_chunk_frames = self.pipeline.tokenizer_vision_gen.encode_chunk_frames
        if not isinstance(encode_chunk_frames, Mapping):
            raise ValueError("Paired SR training requires resolution-keyed encode_chunk_frames.")
        missing_routes = sorted(set(tokenizer_resolutions).difference(encode_chunk_frames))
        if missing_routes:
            raise ValueError(f"Paired SR tokenizer routes are absent from encode_chunk_frames: {missing_routes}.")
        rf_config = self.config.rectified_flow_training_config
        shift_image = getattr(rf_config, "shift_image", None)
        shift_config = shift_image if is_image_batch and shift_image is not None else rf_config.shift
        if not isinstance(shift_config, int):
            shift_dict = dict(shift_config)
            dynamic_shift_key = (
                "dynamic_shift_base_num_tokens_image" if is_image_batch else "dynamic_shift_base_num_tokens_video"
            )
            if dynamic_shift_key in shift_dict:
                # training_step counts tokens per vision item, [LR, HR], but a dynamic shift takes one per sample.
                raise ValueError(f"Paired SR training does not support {dynamic_shift_key}.")
            missing_shift_routes = sorted(set(tokenizer_resolutions).difference(shift_dict))
            if missing_shift_routes:
                raise ValueError(
                    f"Paired SR training shifts are absent for tokenizer resolutions: {missing_shift_routes}."
                )

        for sample_idx, (media_item, requested_size) in enumerate(zip(target_media, requested_sizes, strict=True)):
            if tuple(media_item.shape[-2:]) != (requested_size[1], requested_size[0]):
                raise ValueError(
                    f"Paired SR training sample {sample_idx} has size "
                    f"{int(media_item.shape[-1])}x{int(media_item.shape[-2])}, "
                    f"expected {requested_size[0]}x{requested_size[1]}."
                )
        minimum_text_tokens = compute_text_split_length(
            0,
            self.pipeline.llm_special_tokens,
            has_generation=True,
        )
        if self.pipeline._derive_include_end_of_generation_token():
            minimum_text_tokens += 1
        spatial_factor = self.pipeline.tokenizer_vision_gen.spatial_compression_factor
        temporal_factor = self.pipeline.tokenizer_vision_gen.temporal_compression_factor
        patch_spatial = self.pipeline.config.diffusion_expert_config.patch_spatial

        def content_latent_hw(size: torch.Tensor, item: torch.Tensor) -> tuple[int, int]:
            # Padding removal slices each item's latent to its content, image_size [target_h, target_w, orig_h, orig_w].
            flat_size = size.reshape(-1)
            return (
                min(max(int(flat_size[2]) // spatial_factor, 1), int(item.shape[-2]) // spatial_factor),
                min(max(int(flat_size[3]) // spatial_factor, 1), int(item.shape[-1]) // spatial_factor),
            )

        minimum_packed_tokens = 0
        for lr_size, hr_size, lr_item, hr_item, requested_size, sample_frames in zip(
            size_items[0::2], size_items[1::2], lr_media, target_media, requested_sizes, sample_num_frames, strict=True
        ):
            hr_height, hr_width = content_latent_hw(hr_size, hr_item)
            lr_height, lr_width = content_latent_hw(lr_size, lr_item)
            # As in crop_scaled_condition_items, the LR keeps only the latent rows and columns covering the HR content.
            scale_height = requested_size[1] / int(lr_item.shape[-2])
            scale_width = requested_size[0] / int(lr_item.shape[-1])
            lr_height = min(lr_height, math.ceil(hr_height / scale_height))
            lr_width = min(lr_width, math.ceil(hr_width / scale_width))
            latent_frames = 1 + (sample_frames - 1) // temporal_factor
            minimum_packed_tokens += (
                latent_frames
                * sum(
                    math.ceil(height / patch_spatial) * math.ceil(width / patch_spatial)
                    for height, width in ((hr_height, hr_width), (lr_height, lr_width))
                )
                + minimum_text_tokens
            )
        max_packed_tokens = self.pipeline.config.max_num_tokens_after_packing
        if max_packed_tokens >= 0 and minimum_packed_tokens > max_packed_tokens:
            raise ValueError(
                f"Paired SR training requires at least {minimum_packed_tokens} packed tokens, "
                f"which exceeds max_num_tokens_after_packing={max_packed_tokens}."
            )

        data_batch[media_key] = [[lr_item, hr_item] for lr_item, hr_item in zip(lr_media, target_media, strict=True)]
        data_batch["image_size"] = size_items
        # One route per vision item, in item order.
        data_batch["vision_tokenizer_resolution"] = [
            route
            for capability in resolved_capabilities
            for route in (capability.lr_resolution, capability.tokenizer_resolution)
        ]

        return minimum_packed_tokens

    def _prepare_training_data(
        self,
        data_batch: dict[str, Any],
        iteration: int,
    ) -> tuple[
        list[list[int]],
        list[SequencePlan],
        GenerationDataClean,
        dict,
        list[str] | None,
        list[tuple[int, int, int]],
    ]:
        """Run local tokenization and return the typed inputs needed by training.

        ``balance_vae_encode=True`` lets :meth:`get_data_and_condition` spread this step's
        VAE-encode COMPUTE across the ``lb`` group (see ``models/mot/vae_load_balance.py``)
        rather than having every rank encode exactly its own pixels. Only the compute moves:
        ``encode(pixels) -> latent`` is a pure function of the pixel tensor, so no sample
        changes owner and every other per-sample field (caption, image_size, sequence-packing
        slot, sound/action/lidar counterparts) stays paired with its sample exactly as it
        always was.

        Training is the only caller that opts in. Inference and the visualization callbacks
        leave it off deliberately: balancing runs collectives over the whole ``lb`` group, and
        those paths are not guaranteed to run on every rank of it.
        """
        normalize_vision_batch_inplace(
            data_batch,
            video_key=self.pipeline.input_video_key,
            tensor_kwargs_fp32=getattr(self, "tensor_kwargs_fp32", {}),
        )
        input_text_indexes = self._load_and_tokenize_text_data(data_batch, iteration)
        sequence_plans = build_sequence_plans_from_data_batch(
            data_batch=data_batch,
            input_video_key=self.pipeline.input_video_key,
            input_image_key=self.pipeline.input_image_key,
        )
        self._prepare_high_resolution_training_batch(data_batch, sequence_plans)
        self.pipeline._apply_per_view_caption_plan(data_batch, sequence_plans)
        # This policy follows local batch labels, not offloaded VAE work. With load balancing enabled,
        # VET images/videos sent to non-VET ranks can still trigger cuDNN searches on those ranks;
        # covering that case requires carrying the policy with the offloaded work.
        disable_cudnn_benchmark = any(
            name in ("vet_images", "vet_video", "vet_lidar") for name in data_batch.get("dataset_name", [])
        )
        previous_benchmark = torch.backends.cudnn.benchmark
        # VET image/video sizes and LiDAR temporal chunks incur expensive per-shape cuDNN searches.
        if disable_cudnn_benchmark:
            torch.backends.cudnn.benchmark = False
        try:
            gen_data_clean = self.pipeline.get_data_and_condition(
                data_batch,
                retain_raw_state_vision=False,
                balance_vae_encode=True,
            )
        finally:
            if disable_cudnn_benchmark:
                torch.backends.cudnn.benchmark = previous_benchmark
        gen_data_clean.x0_tokens_vision = crop_scaled_condition_items(
            gen_data_clean.x0_tokens_vision,
            gen_data_clean.num_vision_items_per_sample,
            sequence_plans,
        )
        # Account for every item encoded by the VAE, even if memory initialization
        # later removes or truncates items before sequence packing.
        vae_pixel_shapes = get_vae_pixel_shapes(gen_data_clean.raw_state_vision)
        gen_data_clean, memory_info = self.memory_init_training(gen_data_clean, data_batch, input_text_indexes)
        auxiliary = self.config.caption_auxiliary
        # Only local-edit dataloaders attach this payload. Ordinary batches do not
        # load structured captions, even when the model enables auxiliary losses.
        if auxiliary.roi_weighting_enabled and "caption_auxiliary" in data_batch:
            metadata = data_batch.get("caption_auxiliary")
            if not isinstance(metadata, list) or not all(isinstance(value, str) for value in metadata):
                raise ValueError("Caption auxiliary losses require one JSON metadata string per sample")
            memory_info["caption_auxiliary"] = metadata
        # The outer row follows the same context-parallel payload as its loss.
        if categories := data_batch.get("_exposure_categories"):
            memory_info["_outer_dataloader_row"] = categories[0]
        memory_info["hr_sr_loss_multiplier"] = resolve_hr_sr_loss_multiplier(
            data_batch,
            batch_size=gen_data_clean.batch_size,
            configured_scale=getattr(self.config.rectified_flow_training_config, "hr_sr_loss_scale", 1.0),
            vision_item_counts=gen_data_clean.num_vision_items_per_sample,
        )

        data_resolutions = vision_data_resolutions(self.config, data_batch, gen_data_clean, sequence_plans)

        spatial_config = getattr(self.config, "spatial_loss", None)
        if spatial_config is not None:
            if not isinstance(spatial_config, SpatialLossConfig):
                spatial_config = SpatialLossConfig(**spatial_config)
            if SPATIAL_PRESENCE_KEY in data_batch or not spatial_config.allow_unweighted_batches:
                gen_data_clean.vision_spatial_components = build_spatial_loss_components(
                    gen_data_clean.x0_tokens_vision,
                    gen_data_clean.num_vision_items_per_sample,
                    gen_data_clean.num_views_per_vision_item,
                    spatial_config,
                    data_batch.get(SPATIAL_PRESENCE_KEY),
                )  # list[[G,T,H,W] or None]

        # Training needs only the encoded latents after memory initialization.
        gen_data_clean.raw_state_vision = None
        return input_text_indexes, sequence_plans, gen_data_clean, memory_info, data_resolutions, vae_pixel_shapes

    @staticmethod
    def _pack_training_payload(
        input_text_indexes: list[list[int]],
        sequence_plans: list[SequencePlan],
        gen_data_clean: GenerationDataClean,
        memory_info: dict,
        data_resolutions: list[str] | str | None,
        vae_pixel_shapes: list[tuple[int, int, int]],
    ) -> dict[str, Any]:
        """Convert typed training inputs into a plain tree for CP broadcast."""
        # Keep shallow tensor references
        gen_data_clean_payload = {
            field.name: getattr(gen_data_clean, field.name) for field in dataclasses.fields(GenerationDataClean)
        }
        # Raw pixels/audio/action/LiDAR/radar are unused after tokenization; omit them from the CP cache.
        for key in ("raw_state_vision", "raw_state_sound", "raw_state_action", "raw_state_lidar", "raw_state_radar"):
            gen_data_clean_payload.pop(key)
        return {
            "input_text_indexes": input_text_indexes,
            "sequence_plans": [dataclasses.asdict(plan) for plan in sequence_plans],
            "gen_data_clean": gen_data_clean_payload,
            "memory_info": memory_info,
            "data_resolutions": data_resolutions,
            "vae_pixel_shapes": vae_pixel_shapes,
        }

    @staticmethod
    def _unpack_training_payload(
        payload: dict[str, Any],
    ) -> tuple[
        list[list[int]],
        list[SequencePlan],
        GenerationDataClean,
        dict,
        list[str] | None,
        list[tuple[int, int, int]],
    ]:
        expected = {
            "input_text_indexes",
            "sequence_plans",
            "gen_data_clean",
            "memory_info",
            "data_resolutions",
            "vae_pixel_shapes",
        }
        if set(payload) != expected:
            raise ValueError(f"Unexpected CP payload keys: {set(payload) ^ expected}")
        input_text_indexes = payload["input_text_indexes"]
        sequence_plans = [SequencePlan(**plan) for plan in payload["sequence_plans"]]
        gen_data_clean = GenerationDataClean(**payload["gen_data_clean"])
        memory_info = payload["memory_info"]
        data_resolutions = payload["data_resolutions"]
        vae_pixel_shapes = payload["vae_pixel_shapes"]
        return input_text_indexes, sequence_plans, gen_data_clean, memory_info, data_resolutions, vae_pixel_shapes

    def _release_raw_vision_after_tokenization(
        self,
        gen_data_clean: GenerationDataClean,
        data_batch: dict[str, torch.Tensor],
    ) -> None:
        """Free raw image, video, LiDAR and radar tensors from GPU after CP slot-0 tokenization.

        The trainer retains the original host batch for callbacks, which
        re-encode from its image, video, LiDAR or radar tensors.

        ``num_vision_items_per_sample`` and ``image_size`` are kept: both
        describe the flattened vision-item layout and must stay mutually
        consistent.  The trainer's ``ContextParallelDataWindow.build_callback_batch`` restores host vision and
        flattens it to match the retained counts so callbacks see a self-consistent
        batch without recomputation.

        The LiDAR range clips and radar BEV clips are released the same way. The
        pipeline wrote them back into ``data_batch`` as flat device lists while
        encoding them (radar in the loader's dtype, or fp32 for a wider one), and the CP payload already
        omits them, so after slot 0 only the sampling callbacks read them. A radar
        window holds several GiB of them per sample. Their per-sample counts
        (``num_lidar_items_per_sample`` / ``num_radar_items_per_sample``) and the
        small per-scan radar rows (Doppler ambiguity, scan times) stay, and
        :meth:`restore_released_callback_inputs` flattens the host clips to match the counts.
        """
        if not self.config.release_cp_raw_batch_after_preprocessing:
            return
        gen_data_clean.raw_state_vision = None
        gen_data_clean.raw_state_lidar = None
        gen_data_clean.raw_state_radar = None
        data_batch.pop(self.pipeline.input_video_key, None)
        data_batch.pop(self.pipeline.input_image_key, None)
        # The pipeline's literal LiDAR / radar batch keys (see MoTPipeline._collect_lidar_stream).
        for key, _, _ in _RELEASED_SENSOR_ITEM_LAYOUT:
            data_batch.pop(key, None)

    def cp_host_batch_needs_private_copy(self, host_batch: dict[str, Any]) -> bool:
        """Whether release mode retains raw LiDAR / radar clips that must leave the worker's ``/dev/shm`` segment.

        The trainer keeps the fetch slot's host batch for all ``cp_size`` steps of a release-mode window, so each rank
        holds one extra batch in ``/dev/shm`` on top of the worker's prefetched one. With 5-radar 397-frame batches
        (~25-40 GiB per rank) that filled the node's ``/dev/shm`` tmpfs (440 GiB) and the async checkpoint staging
        then failed with ENOSPC (job 3126495). A batch without raw sensor clips (camera-only) keeps the retention it
        had before LiDAR / radar release, without the copy.
        """
        if not self.config.release_cp_raw_batch_after_preprocessing:
            return False
        return any(_carries_tensor(host_batch.get(key)) for key, _, _ in _RELEASED_SENSOR_ITEM_LAYOUT)

    def restore_released_callback_inputs(
        self,
        callback_batch: dict[str, Any],
        host_batch: dict[str, Any],
        prepared_batch: dict[str, Any],
    ) -> None:
        """Restore the LiDAR and radar clips released after the slot-0 encode, in the prepared batch's flat layout.

        The pipeline flattened them while encoding and left their per-sample counts in the
        prepared batch, so the host's per-sample lists are flattened to match: the pipeline's
        flat-form check and ``slice_data_batch`` both read the items against those counts.
        The flattened clips are views of the host tensors (no copy); the host batch is not modified.
        """
        for item_key, count_key, row_keys in _RELEASED_SENSOR_ITEM_LAYOUT:
            if item_key not in host_batch or item_key in prepared_batch or count_key not in prepared_batch:
                continue
            if count_key in host_batch:
                # The host batch was already flat; it matches the counts as it is.
                continue
            counts = [int(count) for count in prepared_batch[count_key]]
            flat_items = _flatten_sensor_items(host_batch[item_key], counts, items=True)
            if flat_items is None:
                # Not expected: the pipeline grouped the device copy of this same host value. Leave the
                # host value for the pipeline's own check to report if a callback encodes it, rather than
                # failing every training step here for a callback-only restore.
                log.warning(
                    f"Host {item_key!r} items do not match the prepared batch's {count_key} {counts}; "
                    "callbacks receive the host value per sample and regroup it."
                )
                # Without the counts the pipeline reads the host value in its per-sample form again.
                callback_batch.pop(count_key, None)
                continue
            callback_batch[item_key] = flat_items
            # A small per-item row the pipeline dropped from the prepared batch (an all-``None`` scan-time
            # list) comes back from the host in per-sample form too; flatten it alongside its clips.
            for row_key in row_keys:
                if row_key in host_batch and row_key not in prepared_batch:
                    flat_rows = _flatten_sensor_items(host_batch[row_key], counts, items=False)
                    if flat_rows is not None:
                        callback_batch[row_key] = flat_rows

    def reset_cp_data_window(self) -> None:
        """Restart CP ownership and release both cached payloads, including packed layouts."""
        self._cp_window_slot = 0
        self._cp_local_training_payload = None
        self._cp_prepared_training_payload = None

    @property
    def supports_sample_only(self) -> bool:
        """Whether skipping the training step leaves the sampled model unchanged.

        Only this class's own training step: a subclass that overrides it owns its per-step state. Not with MoE
        expert-load or router de-sink biases either: :meth:`on_before_optimizer_step` updates those buffers from the
        step's routing statistics whatever the learning rate, and the draws read them. Nor without the CP data window
        (``context_parallel_data_window = False``): every slot would then bring a raw batch of its own.
        """
        return (
            not self.inference_mode
            # The skipped step prepares the window's batch at slot 0 and relies on later slots reusing that same batch.
            and getattr(self, "context_parallel_data_window", True)
            and type(self).training_step is MoTPipelineExecutor.training_step
            and not getattr(self.pipeline, "_uses_aux_loss_free_load_balancing", False)
            and not getattr(self.pipeline, "_uses_ema_router_bias", False)
        )

    def skip_training_step(self, data_batch: dict[str, Any], iteration: int) -> None:
        """``trainer.sample_only``: advance the CP data window exactly as :meth:`_get_training_inputs` does.

        The sampling callback draws from the batch of the slot that just finished (``_cp_window_slot - 1``), so the
        slot must move once per iteration, wrapping after ``C - 1``, as it does in training. Nothing is tokenized,
        broadcast or cached; the sample counters of ``_update_train_stats`` (logging only) are not updated.

        The training step also rewrites the vision layout of ``data_batch`` in place (unified ``vision`` items,
        per-sample item counts, flattened multi-item media and ``image_size``), and the sampling callback slices
        that rewritten batch. The same lightweight rewrite is applied here (no tokenization or encoding), so a
        multi-item (e.g. control + target or paired-SR) sample is sliced with its items and sizes together.
        """
        del iteration
        if not self.supports_sample_only:
            raise NotImplementedError(
                f"trainer.sample_only is unsupported by {type(self).__name__}: it overrides training_step, runs with "
                "MoE expert-load / router biases, has no CP data window, or is inference-only (see supports_sample_only)"
            )
        # The training step also rewrites the action and sound columns in ``get_data_and_condition``; the skipped step
        # does not reproduce those, so a batch that carries action or sound is refused rather than sampled from a
        # layout the training step would have changed.
        for stream in ("action", "sound"):
            if _carries_tensor(data_batch.get(stream)):
                raise NotImplementedError(
                    f"trainer.sample_only is not validated for batches that carry {stream!r}: the training step "
                    f"normalizes that stream in place and the skipped step does not."
                )
        parallel_dims = self.pipeline.parallel_dims
        cp_enabled = parallel_dims is not None and parallel_dims.cp_enabled
        # With CP the training step prepares the window's batch once, at slot 0 (normalize, paired-SR preparation and
        # the in-place layout writes of ``get_data_and_condition``), and later slots reuse that batch (the same dict,
        # already rewritten), so only slot 0 does here. Normalizing again at a later slot would rebuild the media,
        # ``image_size`` and the plans from the unified ``vision`` column and overwrite what slot 0 prepared; the
        # paired-SR preparation is also not repeatable (a prepared paired-SR batch is rejected).
        if not cp_enabled or self._cp_window_slot == 0:
            normalize_vision_batch_inplace(
                data_batch,
                video_key=self.pipeline.input_video_key,
                tensor_kwargs_fp32=getattr(self.pipeline, "tensor_kwargs_fp32", {}),
            )
            if self.pipeline._has_vision_stream(data_batch):
                # The training step prepares paired-SR samples (nested per-sample ``image_size``, tokenizer routes) on
                # the plans built from the batch before it flattens the layout; the same order here.
                self._prepare_high_resolution_training_batch(
                    data_batch,
                    build_sequence_plans_from_data_batch(
                        data_batch=data_batch,
                        input_video_key=self.pipeline.input_video_key,
                        input_image_key=self.pipeline.input_image_key,
                    ),
                )
            # Flattened multi-item media and item counts, batched camera pixels, flat LiDAR / radar clips and counts:
            # the same helpers the training step writes them with, without encoding.
            self.pipeline.apply_batch_layout_without_encoding(data_batch)
        if not cp_enabled:
            return
        self._advance_cp_window_slot(parallel_dims.cp_mesh.size())

    def _advance_cp_window_slot(self, cp_size: int) -> None:
        """Move the CP data window to its next slot, resetting the window after slot ``cp_size - 1``.

        Shared by :meth:`_get_training_inputs` and :meth:`skip_training_step` so the two cannot drift apart.
        """
        cp_window_slot = self._cp_window_slot
        if not 0 <= cp_window_slot < cp_size:
            raise ValueError(f"CP data window slot must be in [0, {cp_size}), got {cp_window_slot}.")
        if cp_window_slot == cp_size - 1:
            self.reset_cp_data_window()
        self._cp_window_slot = (cp_window_slot + 1) % cp_size

    def _get_training_inputs(
        self,
        data_batch: dict[str, torch.Tensor],
        iteration: int,
        *,
        prepare_packing_template: bool = False,
    ) -> tuple[
        list[list[int]],
        list[SequencePlan],
        GenerationDataClean,
        dict,
        list[str] | None,
        list[tuple[int, int, int]],
    ]:
        """Prepare inputs using a context-parallel (CP) data-window rotation.

        A CP group of size ``C`` processes a window of ``C`` rank-local batches
        over ``C`` consecutive training steps. Each position in that window is
        a *slot*, and CP rank ``s`` owns slot ``s``.

        At slot 0, every rank independently tokenizes/encodes its own raw batch
        once and stores the post-tokenizer payload in
        ``self._cp_local_training_payload``. At slot ``s``, owner rank ``s``
        broadcasts its cached payload, and all CP ranks execute that training
        step on the same owner batch (the packed sequence is sharded across
        those ranks later).

        ``self._cp_window_slot`` advances modulo ``C`` after each step. After
        slot ``C - 1``, the cache is cleared and the slot resets to 0, beginning
        the next window. Thus each rank fetches and encodes one local batch per
        window; later slots reuse the cache rather than encoding raw data again.

        Callers that bind the cached layout opt in with ``prepare_packing_template``.
        Self-forcing and consistency training pack their own inputs and leave it disabled.
        """
        cp_enabled = self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled
        if not cp_enabled:
            local_training_data = self._prepare_training_data(data_batch, iteration)
            self._update_train_stats(local_training_data[2])
            return local_training_data

        cp_size = self.pipeline.parallel_dims.cp_mesh.size()
        cp_window_slot = self._cp_window_slot
        if not 0 <= cp_window_slot < cp_size:
            raise ValueError(f"CP data window slot must be in [0, {cp_size}), got {cp_window_slot}.")

        # Slot 0: every CP rank encodes its local batch once and caches the payload.
        # Later slots broadcast the current owner's cache; raw data is ignored.
        if cp_window_slot == 0:
            local_training_data = self._prepare_training_data(data_batch, iteration)
            text, plans, clean, memory, _, _ = local_training_data
            prepare_host_metadata(clean)
            # Alternate MoBA iterations can change their layout; retain live packing there.
            if prepare_packing_template and not getattr(self.pipeline.config, "enable_moba", False):
                frames = (
                    max((item.shape[2] for item in clean.x0_tokens_vision), default=1)
                    if self.pipeline.config.causal_training_strategy == "diffusion_forcing"
                    else 1
                )
                template = TrainingPackingTemplate.build(
                    lambda schedule: self.pipeline.pack_input_sequence(
                        plans,
                        text,
                        clean,
                        schedule,
                        skip_text_tokens=memory["skip_text"],
                        initial_mrope_temporal_offset=memory["initial_temporal_offset"],
                    ),
                    clean.batch_size,
                    frames,
                )
                template.packed.to_cuda()
                memory["_packed_training_template"] = template
            self._cp_local_training_payload = self._pack_training_payload(*local_training_data)
            self._cp_prepared_training_payload = prepare_batch_transport(self._cp_local_training_payload)
            self._release_raw_vision_after_tokenization(local_training_data[2], data_batch)

        if self._cp_local_training_payload is None:
            raise RuntimeError("CP training payload cache is empty before its data window is complete.")
        group = self.pipeline.parallel_dims.cp_mesh.get_group()
        payload = broadcast_prepared_batch(
            self._cp_prepared_training_payload,
            group=group,
            group_src=cp_window_slot,
        )

        if not isinstance(payload, dict):
            raise TypeError(f"Expected a dictionary CP training payload, got {type(payload).__name__}.")
        local_training_data = self._unpack_training_payload(payload)

        self._advance_cp_window_slot(cp_size)
        if self.pipeline.parallel_dims.cp_rank == 0:
            self._update_train_stats(local_training_data[2])

        return local_training_data

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """
        Performs a single training step for the rectified-flow (flow-matching) model.

        This method executes one iteration of the model's training. It involves:
        1. Tokenizing generation modalities (vision/action/sound) into latents (tokens).
        2. Sampling a training timestep (t) for each modality and constructing noised latents (xt)
           per the rectified-flow formulation.
        3. Packing text + generation tokens into a single sequence and running the MoT network to predict
           the flow field velocity at the given t.
        4. Computing flow-matching loss (plus optional auxiliary load-balancing losses).

        Args:
            data_batch (dict): raw data batch draw from the training data loader.
            iteration (int): Current iteration number.

        Returns:
            tuple: A tuple containing two elements:
                - dict: additional data that used to debug / logging / callbacks
                - Tensor: The computed loss for the training step as a PyTorch Tensor.

        """
        if self.inference_mode:
            raise RuntimeError("An inference-only executor cannot initialize or execute training.")
        input_text_indexes, sequence_plans, gen_data_clean, memory_info, data_resolutions, vae_pixel_shapes = (
            self._get_training_inputs(data_batch, iteration, prepare_packing_template=True)
        )

        # Calculate number of tokens per sample (before 2x2 merge) for dynamic shift
        # gen_data_clean.x0_tokens_vision: B, C, T, H, W
        assert all(x.shape[0] == 1 for x in gen_data_clean.x0_tokens_vision), (
            "Batch size must be 1 for individual samples"
        )
        num_tokens_per_sample = [x.shape[2] * x.shape[3] * x.shape[4] for x in gen_data_clean.x0_tokens_vision]

        # Sample a random noise level (sigma) and corresponding interpolation coefficient ("timesteps" in RF)
        # Apply shift per sample based on each sample's resolution
        num_vision_latent_frames = [x.shape[2] for x in gen_data_clean.x0_tokens_vision]
        sample_is_image = getattr(gen_data_clean, "sample_is_image", None)
        if sample_is_image is not None:
            # Schedules belong to logical samples; multi-item controls/targets use
            # the same sample schedule, expanded to items later in this method.
            counts = gen_data_clean.num_vision_items_per_sample or [1] * gen_data_clean.batch_size
            offset = 0
            sample_tokens: list[int] = []
            sample_frames: list[int] = []
            for count in counts:
                sample_tokens.append(sum(num_tokens_per_sample[offset : offset + count]))
                sample_frames.append(max(num_vision_latent_frames[offset : offset + count], default=1))
                offset += count
            num_tokens_per_sample, num_vision_latent_frames = sample_tokens, sample_frames
        timesteps_vision, sigmas_vision = self._get_train_noise_level_vision(
            batch_size=gen_data_clean.batch_size,
            is_image_batch=gen_data_clean.is_image_batch,
            resolutions=data_resolutions,
            num_vision_latent_frames=num_vision_latent_frames,
            num_tokens=num_tokens_per_sample,
            iteration=iteration,
            **({"sample_is_image": sample_is_image} if sample_is_image is not None else {}),
            sequence_plans=sequence_plans,
        )  # [B, T_vis] each

        # Optional independent action schedule (sampled from rectified_flow_action with
        # action-specific shift). Only active when the config opts in and the batch contains
        # action data.
        #
        # Mixed-batch indexing: gen_data_clean.x0_tokens_action (and every packed_sequence.action.*
        # field) is *dense* — one entry per sample with has_action=True, in the original batch order
        # but skipping non-action samples. To feed each dense action entry its sample's sigma, we
        # sample σ for the full batch and reindex with action_sample_indices (the batch positions
        # of action-bearing samples). This avoids the mismatch that happens when, e.g., batch
        # sample 1 has action but the dense entry 0 would otherwise read σ from batch position 0.
        rf_cfg = self.config.rectified_flow_training_config
        action_sample_indices = [i for i, plan in enumerate(sequence_plans) if plan.has_action]
        if rf_cfg.independent_action_schedule and action_sample_indices:
            ts_full, sg_full = self._get_train_noise_level_action(
                batch_size=gen_data_clean.batch_size, iteration=iteration
            )  # [B, 1] each
            idx = torch.tensor(action_sample_indices, dtype=torch.long)  # [n_action]
            timesteps_action = ts_full[idx]  # [n_action, 1]
            sigmas_action = sg_full[idx]  # [n_action, 1]
        else:
            timesteps_action, sigmas_action = (None, None)

        if timesteps_action is None and sample_is_image is not None and action_sample_indices:
            # The shared schedule remains indexed by logical sample before the
            # vision-item expansion. Sparse actions need their own dense view.
            timesteps_action = timesteps_vision[action_sample_indices]  # [N_action,T_vis]
            sigmas_action = sigmas_vision[action_sample_indices]  # [N_action,T_vis]

        # Optional independent sound schedule: sample a scalar sound sigma per batch
        # slot, then reindex to the dense audio-bearing subset.
        sound_sample_indices = [i for i, plan in enumerate(sequence_plans) if getattr(plan, "has_sound", False)]
        if getattr(rf_cfg, "independent_sound_schedule", False) and sound_sample_indices:
            ts_sound_full, sg_sound_full = self._get_train_noise_level_sound(
                batch_size=gen_data_clean.batch_size
            )  # [B,1] each
            timesteps_sound, sigmas_sound = build_dense_sound_schedule(
                sequence_plans,
                gen_data_clean.x0_tokens_sound,
                ts_sound_full,
                sg_sound_full,
            )  # [n_sound,1], [n_sound,1]
        else:
            timesteps_sound, sigmas_sound = (None, None)

        # Broadcast timesteps/sigmas across CP group to ensure consistency
        if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled:
            src_rank = 0  # use cp rank 0 to broadcast timesteps/sigmas
            cp_group = self.pipeline.parallel_dims.cp_mesh.get_group()
            global_src_rank = torch.distributed.get_global_rank(cp_group, src_rank)
            timesteps_vision = timesteps_vision.contiguous()
            sigmas_vision = sigmas_vision.contiguous()
            torch.distributed.broadcast(timesteps_vision, src=global_src_rank, group=cp_group)
            torch.distributed.broadcast(sigmas_vision, src=global_src_rank, group=cp_group)
            if sigmas_action is not None:
                timesteps_action = timesteps_action.contiguous()
                sigmas_action = sigmas_action.contiguous()
                torch.distributed.broadcast(timesteps_action, src=global_src_rank, group=cp_group)
                torch.distributed.broadcast(sigmas_action, src=global_src_rank, group=cp_group)
            if sigmas_sound is not None:
                timesteps_sound = timesteps_sound.contiguous()  # [n_sound,1]
                sigmas_sound = sigmas_sound.contiguous()  # [n_sound,1]
                torch.distributed.broadcast(timesteps_sound, src=global_src_rank, group=cp_group)
                torch.distributed.broadcast(sigmas_sound, src=global_src_rank, group=cp_group)

        if timesteps_sound is None:
            # Sound tensors are dense over audio-bearing samples, while the vision timestep/sigma schedule
            # is indexed by original batch position. Reindex here so mixed audio/no-audio batches use each
            # sound sample's own schedule for noising and loss weighting.
            timesteps_sound, sigmas_sound = build_dense_sound_schedule(
                sequence_plans,
                gen_data_clean.x0_tokens_sound,
                timesteps_vision,
                sigmas_vision,
            )  # [n_sound,T_vis] or None, [n_sound,T_vis] or None

        template = memory_info.pop("_packed_training_template", None)
        if template is not None:
            packed_sequence = template.bind(timesteps_vision.cpu())
        else:
            packed_sequence = self.pipeline.pack_input_sequence(
                sequence_plans,
                input_text_indexes,
                gen_data_clean,
                timesteps_vision.cpu(),
                skip_text_tokens=memory_info["skip_text"],
                initial_mrope_temporal_offset=memory_info["initial_temporal_offset"],
            )

        # Under independent_action_schedule, overwrite the vision-based action timestep the
        # packer injected with the action timestep, so the denoiser's action timestep embedding
        # matches the sigma used to noise action tokens.
        if rf_cfg.independent_action_schedule and timesteps_action is not None and packed_sequence.action is not None:
            action_has_noisy_tokens = any(nfi.numel() > 0 for nfi in packed_sequence.action.noisy_frame_indexes)
            if action_has_noisy_tokens:
                sample_ts = timesteps_action.squeeze(1).cpu()  # [n_action]
                noisy_counts = [nfi.numel() for nfi in packed_sequence.action.noisy_frame_indexes]
                # One repeat over host counts rather than a slice and expand per action item.
                packed_sequence.action.timesteps = torch.repeat_interleave(
                    sample_ts[: len(noisy_counts)], torch.tensor(noisy_counts), output_size=sum(noisy_counts)
                ).to(dtype=torch.float32)  # [N_action_noisy]
                # These per-sample action sigmas can differ even when the vision timesteps the
                # packer saw were uniform, so the fast path in _embed_packed_timesteps no longer
                # holds for this sequence.
                packed_sequence.uses_single_timestep &= uses_single_timestep(sample_ts)
            else:
                timesteps_action, sigmas_action = (None, None)

        # Under independent_sound_schedule, overwrite the vision-based sound timestep the packer
        # injected with the sound timestep, so the denoiser's sound timestep embedding matches
        # the sigma used to noise sound tokens.
        if (
            getattr(rf_cfg, "independent_sound_schedule", False)
            and timesteps_sound is not None
            and packed_sequence.sound is not None
        ):
            sound_has_noisy_tokens = any(nfi.numel() > 0 for nfi in packed_sequence.sound.noisy_frame_indexes)
            if sound_has_noisy_tokens:
                sample_ts = timesteps_sound.squeeze(1).cpu()  # [n_sound]
                packed_sequence.sound.timesteps = torch.cat(
                    [
                        sample_ts[i : i + 1].expand(nfi.numel())
                        for i, nfi in enumerate(packed_sequence.sound.noisy_frame_indexes)
                    ]
                ).to(dtype=torch.float32)  # [N_sound_noisy]
                # As above: independent per-sample sound sigmas invalidate the single-timestep
                # fast path even when the packer saw uniform vision timesteps.
                packed_sequence.uses_single_timestep &= uses_single_timestep(sample_ts)
            else:
                timesteps_sound, sigmas_sound = (None, None)

        # For image editing (multi-item vision), expand per-sample timesteps/sigmas to
        # per-vision-item so downstream noise/loss indexing matches the flat x0_tokens_vision
        # list. No-op when num_vision_items_per_sample is None (standard T2I/T2V/WAM cases).
        # Conditioning items get sigma=0 via their condition_mask, so the actual timestep value
        # for them does not matter.
        # LiDAR shares the sample's vision schedule so both sensors denoise on one clock, then
        # expands to per-LiDAR-item rows. Sampled before the vision expansion below, which
        # rebinds timesteps_vision from per-sample to per-vision-item rows.
        if gen_data_clean.num_lidar_items_per_sample is not None:
            assert timesteps_vision.shape[1] == 1, (
                "LiDAR reuses the sample's vision timestep, which requires a single timestep per sample "
                "(diffusion forcing is not supported for joint camera + LiDAR batches)"
            )
            timesteps_lidar = _expand_per_sample_to_per_vision_item(
                timesteps_vision, gen_data_clean.num_lidar_items_per_sample
            )  # [B_lidar_items, 1]
            sigmas_lidar = _expand_per_sample_to_per_vision_item(
                sigmas_vision, gen_data_clean.num_lidar_items_per_sample
            )  # [B_lidar_items, 1]
        else:
            timesteps_lidar, sigmas_lidar = (None, None)

        # Radar borrows the sample's vision clock on the same terms LiDAR does, and is
        # likewise expanded before the vision rebinding below.
        if gen_data_clean.num_radar_items_per_sample is not None:
            assert timesteps_vision.shape[1] == 1, (
                "Radar reuses the sample's vision timestep, which requires a single timestep per sample "
                "(diffusion forcing is not supported for joint camera + radar batches)"
            )
            timesteps_radar = _expand_per_sample_to_per_vision_item(
                timesteps_vision, gen_data_clean.num_radar_items_per_sample
            )  # [B_radar_items, 1]
            sigmas_radar = _expand_per_sample_to_per_vision_item(
                sigmas_vision, gen_data_clean.num_radar_items_per_sample
            )  # [B_radar_items, 1]
        else:
            timesteps_radar, sigmas_radar = (None, None)

        timesteps_vision = _expand_per_sample_to_per_vision_item(
            timesteps_vision, gen_data_clean.num_vision_items_per_sample
        )  # [B_items, T_vis]
        sigmas_vision = _expand_per_sample_to_per_vision_item(
            sigmas_vision, gen_data_clean.num_vision_items_per_sample
        )  # [B_items, T_vis]

        memory_info = self.pre_noise_memory_hook(packed_sequence, gen_data_clean, memory_info)

        caption_auxiliary_stats: dict[str, float] = {}
        roi_only_components = False
        auxiliary = self.config.caption_auxiliary
        if auxiliary.roi_weighting_enabled and "caption_auxiliary" in memory_info:
            # On a batch without native WSM masks, caption ROIs supply a single unnamed component.
            roi_only_components = gen_data_clean.vision_spatial_components is None
            gen_data_clean.vision_spatial_components, caption_auxiliary_stats = prepare_multiview_caption_auxiliary(
                packed=packed_sequence,
                clean=gen_data_clean,
                input_tokens=input_text_indexes,
                metadata=memory_info.get("caption_auxiliary"),
                tokenizer=self.pipeline.vlm_tokenizer,
                temporal_compression=self.pipeline.tokenizer_vision_gen.temporal_compression_factor,
                iteration=iteration,
                config=auxiliary,
            )

        # Flow matching/diffusion forward process: noise the input signal with the sampled noise level
        gen_data_noised = self._add_noise_to_input(
            gen_data_clean,
            packed_sequence,
            sigmas_vision,
            sigmas_action=sigmas_action,
            sigmas_sound=sigmas_sound,
            sigmas_lidar=sigmas_lidar,
            sigmas_radar=sigmas_radar,
            iteration=iteration,
        )
        self._replace_clean_with_noised(packed_sequence, gen_data_noised)

        # Move packed sequence to CUDA
        packed_sequence.to_cuda()

        # Network forward pass
        memory = self.build_memory_state(packed_sequence, memory_info)  # pylint: disable=assignment-from-none
        out_net = self.pipeline.denoise(
            data_batch_packed=packed_sequence,
            memory=memory,
        )

        # Frame-0 initial-state rows (Image2Action): dense over action-bearing samples, in the
        # same order as ``out_net["preds_action"]``. The a0 row sits right after the history
        # block, i.e. at index ``len(condition_frame_indexes_action)``.
        action_initial_state_rows = [
            len(plan.condition_frame_indexes_action) if getattr(plan, "predict_initial_state", False) else None
            for plan in sequence_plans
            if plan.has_action
        ]
        loss, losses_dict = self._compute_losses(
            out_net=out_net,
            data_batch_packed=packed_sequence,
            gen_data_noised=gen_data_noised,
            timesteps=timesteps_vision,
            is_image_batch=gen_data_clean.is_image_batch,
            timesteps_action=timesteps_action,
            timesteps_sound=timesteps_sound,
            timesteps_lidar=timesteps_lidar,
            timesteps_radar=timesteps_radar,
            action_initial_state_rows=action_initial_state_rows,
            hr_sr_loss_multiplier=memory_info.get("hr_sr_loss_multiplier", 1.0),
            collect_row_stats="_outer_dataloader_row" in memory_info,
            roi_only_components=roi_only_components,
            unweighted_vision_metrics=caption_auxiliary_stats.get("caption_roi_loss_target_fraction", 0.0) > 0,
        )
        losses_dict.update(
            {key: loss.new_tensor(value) for key, value in caption_auxiliary_stats.items()}
        )  # dict[scalar]

        _vision_tokens = len(packed_sequence.vision.sequence_indexes) if packed_sequence.vision else 0
        _action_tokens = len(packed_sequence.action.sequence_indexes) if packed_sequence.action else 0
        _sound_tokens = len(packed_sequence.sound.sequence_indexes) if packed_sequence.sound else 0

        output_batch = {
            "x0": gen_data_clean.x0_tokens_vision,
            "xt": gen_data_noised.xt_tokens_vision,
            "sigma": sigmas_vision,  # [B_items, T_vis]
            "model_pred": out_net["preds_vision"],
            "condition_mask_vision": packed_sequence.vision.condition_mask if packed_sequence.vision else None,
            "condition_mask_action": packed_sequence.action.condition_mask if packed_sequence.action else None,
            "und_token_length": packed_sequence.text_indexes.shape[0],
            "gen_token_length": packed_sequence.sequence_length - packed_sequence.text_indexes.shape[0],
            "vision_token_length": _vision_tokens,
            "action_token_length": _action_tokens,
            "sound_token_length": _sound_tokens,
            "is_image_batch": gen_data_clean.is_image_batch,
            # Processed metadata follows the same CP broadcast and dense action-row filtering as the loss tensors.
            "_action_family": getattr(gen_data_clean, "action_family", None),
            "batch_size": gen_data_clean.batch_size,
            # View layout follows the active CP-selected payload and contains only Python metadata.
            "num_vision_items_per_sample": gen_data_clean.num_vision_items_per_sample,
            "num_views_per_vision_item": gen_data_clean.num_views_per_vision_item,
            "split_lens": packed_sequence.split_lens,
            "attn_modes": packed_sequence.attn_modes,
            "vae_pixel_shapes": vae_pixel_shapes,
            # Which streams had loss targets on this rank, as _compute_losses found them. A stream without them
            # reports an exact-zero placeholder loss, so a logger needs this to average a stream's loss over only the
            # steps that trained it.
            "_modality_target_presence": self.__dict__.pop("_loss_target_presence", None),
            **losses_dict,
        }
        if "_outer_dataloader_row" in memory_info:
            output_batch["_outer_dataloader_row"] = memory_info["_outer_dataloader_row"]
        if sigmas_action is not None:
            output_batch["sigma_action"] = sigmas_action  # [n_action, 1] — dense over action-bearing samples
        if sample_is_image is not None:
            # Callback identity follows the CP-rotated payload, not this rank's
            # raw loader batch, and is aligned with per-vision-item losses.
            output_batch["vision_is_image"] = packed_sequence.vision_is_image
        # Batch sizes count logical camera-bearing samples: multiple views or
        # editing controls count once, and vision-less samples count as neither.
        # Report them for homogeneous CP payloads too, so callbacks never fall
        # back to this rank's raw batch while another rank's payload is processed.
        sample_flags = (
            sample_is_image if sample_is_image is not None else [gen_data_clean.is_image_batch] * len(sequence_plans)
        )
        vision_sample_flags = [
            is_image for is_image, plan in zip(sample_flags, sequence_plans, strict=True) if plan.has_vision
        ]
        output_batch["image_batch_size"] = sum(vision_sample_flags)
        output_batch["video_batch_size"] = len(vision_sample_flags) - output_batch["image_batch_size"]
        output_batch["lidar_batch_size"] = sum(plan.has_lidar for plan in sequence_plans)
        if getattr(rf_cfg, "independent_sound_schedule", False) and sigmas_sound is not None:
            output_batch["sigma_sound"] = sigmas_sound  # [n_sound, 1] — dense over sound-bearing samples

        # The active CP payload owns the observations, not this rank's cached raw batch.
        self.pipeline.cape_pose_observations = gen_data_clean.cape_pose_observations
        return output_batch, loss

    def _compute_flow_matching_loss(
        self,
        pred: list[torch.Tensor],
        target: list[torch.Tensor],
        condition_mask: list[torch.Tensor],
        timesteps: torch.Tensor,
        has_valid_tokens: bool,
        rectified_flow: RectifiedFlow,
        raw_action_dim: list[torch.Tensor] | None = None,
        action_valid_mask: list[torch.Tensor] | None = None,
        normalize_by_active: bool = False,
        exclude_fully_conditioned_items: bool = False,
        action_slot_stats: ActionSlotLossStats | None = None,
        time_axis: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute flow matching loss for a modality.

        Args:
            pred: Predicted velocity field (list of tensors, one per sample).
            target: Target velocity field (list of tensors, one per sample).
                Under rectified flow the target is ``v = eps - x0``.
            condition_mask: Mask where 1 = clean/conditioning, 0 = noisy/generation (list of tensors).
            timesteps: Diffusion timesteps for time weighting. Shape [B,1] for
                base/teacher_forcing (all frames share one timestep) or [B,T_max]
                for diffusion_forcing (per-frame independent timesteps). Time weights
                are applied per-frame before averaging, so non-uniform weight functions
                are handled correctly.
            has_valid_tokens: Whether this modality has valid noisy tokens.
            rectified_flow: The rectified flow object for time weighting.
            normalize_by_active: When True, normalize per-instance loss by the count of
                active (noisy) elements rather than all elements. Preserves the
                ``sum / active_count`` semantics needed for distillation critics where
                conditioned frames contribute no signal and should not dilute the
                denominator.
            exclude_fully_conditioned_items: When True, omit items with no noisy
                tokens from the final scalar mean while retaining their per-instance
                zero entries.
            action_slot_stats: Optional collector for detached normalized per-sample
                losses over the canonical unified Action slots.
            time_axis: Temporal axis of the conditioning mask; sound uses axis 1.

        Returns:
            tuple: A tuple containing two elements:
                - Flow matching loss (or dummy loss for gradient consistency).
                - Per-instance loss (or dummy loss for gradient consistency).
        """
        from cosmos_framework.trainer.pipelines.mot.losses import compute_flow_matching_loss

        return compute_flow_matching_loss(
            pred=pred,
            target=target,
            condition_mask=condition_mask,
            timesteps=timesteps,
            has_valid_tokens=has_valid_tokens,
            rectified_flow=rectified_flow,
            tensor_kwargs_fp32=self.pipeline.tensor_kwargs_fp32,
            raw_action_dim=raw_action_dim,
            action_valid_mask=action_valid_mask,
            normalize_by_active=normalize_by_active,
            exclude_fully_conditioned_items=exclude_fully_conditioned_items,
            action_slot_stats=action_slot_stats,
            time_axis=time_axis,
        )

    def _get_load_balancing_loss_meshes(self) -> tuple[DeviceMesh | None, DeviceMesh | None]:
        """Return the data- and context-parallel meshes used by load balancing loss."""
        parallel_dims = self.pipeline.parallel_dims
        if parallel_dims is None:
            return None, None

        context_parallel_mesh = None
        if parallel_dims.cp_enabled and self.config.attention_io_layout == "sequence_sharded":
            context_parallel_mesh = parallel_dims.cp_mesh
        return parallel_dims.dp_mesh, context_parallel_mesh

    def _loss_averaging_group(self) -> tuple[torch.distributed.ProcessGroup | None, int]:
        """Return the (process_group, size) over which gradients are averaged.

        This must match the group FSDP/DDP averages gradients over so that scaling the
        per-rank loss by ``size`` exactly counteracts the framework's mean reduction.
        FSDP shards/replicates over ``parallel_dims.dp_mesh``; plain DDP averages over
        the whole world. Returns ``(None, 1)`` when running without distributed, in
        which case no reduction (and no scaling) is needed.

        Note: ``ParallelDims.dp_mesh`` is always 2-D ``(dp_replicate, dp_shard)`` with
        ``dp_replicate * dp_shard == world_size``, so FSDP/HSDP averages over the whole
        world. ``DeviceMesh.get_group()`` requires ``mesh_dim`` when ``ndim > 1``; use
        the default WORLD process group (``group=None``) instead of calling ``get_group()``.
        """
        if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.dp_enabled:
            dp_mesh = self.pipeline.parallel_dims.dp_mesh
            # WORLD group: dp mesh spans all ranks (see docstring). Avoid get_group() on 2-D mesh.
            return None, dp_mesh.size()
        if torch.distributed.is_initialized():
            # No explicit dp mesh (e.g. bare DDP): gradients average over the whole world.
            return None, torch.distributed.get_world_size()
        return None, 1

    def _compute_losses(
        self,
        out_net: dict,
        data_batch_packed: PackedSequence,
        gen_data_noised: GenerationDataNoised,
        timesteps: torch.Tensor,
        is_image_batch: bool,
        timesteps_action: torch.Tensor | None = None,
        timesteps_sound: torch.Tensor | None = None,
        timesteps_lidar: torch.Tensor | None = None,
        timesteps_radar: torch.Tensor | None = None,
        action_initial_state_rows: list[int | None] | None = None,
        hr_sr_loss_multiplier: float | list[float] = 1.0,
        action_token_loss_items: ModalityLossItems | None = None,
        unweighted_vision_metrics: bool = False,
        roi_only_components: bool = False,
        collect_row_stats: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute flow matching loss and auxiliary load balancing losses.

        ``action_initial_state_rows`` (dense over action samples, matching
        ``out_net["preds_action"]``) gives the row index of the frame-0 initial-state row a0
        for samples that carry one (``None`` otherwise); that row is upweighted by
        ``rectified_flow_training_config.action_initial_state_loss_weight``.

        ``timesteps_action`` is an optional ``[n_action, 1]`` override for the action loss
        time-weighting — dense over action-bearing samples, matching ``data_batch_packed.action.*``.
        When None, action reuses ``timesteps`` (vision timesteps, legacy behavior). Set by
        ``training_step`` under ``independent_action_schedule=True``.

        ``timesteps_sound`` is an optional dense sound timestep tensor, matching
        ``data_batch_packed.sound.*``. When None, sound reuses ``timesteps``.
        """
        from cosmos_framework.runtime.manifests.mot_training import has_noisy_tokens  # noqa: I001
        from cosmos_framework.trainer.pipelines.mot.losses import (
            ACTION_SLOT_SAMPLE_COUNT_KEY,
            ACTION_SLOT_SAMPLE_LOSS_KEY,
            ActionSlotLossStats,
            FlowMatchingLossItems,
            compute_action_row_mse,
            compute_flow_matching_loss,
        )
        from cosmos_framework.runtime.manifests.mot_training import packed_modality_activity
        from cosmos_framework.trainer.pipelines.mot.modality_reduction import (
            build_modality_loss_items,
            reduce_global_modality_activity,
            reduce_global_modality_means_with_activity,
        )
        from cosmos_framework.trainer.pipelines.reasoner.load_balancing import (
            compute_load_balancing_loss,
        )
        from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
            UNIFIED_ACTION_SLOT_GROUPS,
        )

        total_loss = 0.0
        losses_dict = {}
        # ts_action shape: vision fallback [B_items, T_vis] (legacy) or [n_action, 1] (independent).
        ts_action = timesteps if timesteps_action is None else timesteps_action  # [B_items,T_vis] or [n_action,1]
        # ts_sound shape: vision fallback [B_items,T_vis] or dense sound schedule [n_sound,...].
        ts_sound = timesteps if timesteps_sound is None else timesteps_sound  # [B_items,T_vis] or [n_sound,...]

        rf_cfg = self.config.rectified_flow_training_config
        action_stream_loss = getattr(self.config, "action_stream_loss", None)
        if action_stream_loss is not None:
            check_action_stream_loss_config(self.config)
        use_global_token_mean = rf_cfg.loss_reduction_mode == "global_token_mean"
        normalize_by_active = use_global_token_mean or rf_cfg.normalize_loss_by_active
        exclude_fully_conditioned_items = rf_cfg.exclude_fully_conditioned_items
        if exclude_fully_conditioned_items is None:
            exclude_fully_conditioned_items = (
                getattr(self.config, "causal_training_strategy", None) == "teacher_forcing"
            )
        # CP gather gradient correction is independent of loss reduction;
        # disabling it preserves legacy gradient scaling for ablations.
        use_global_sample_mean = rf_cfg.loss_reduction_mode == "global_sample_mean"
        use_global_mean = use_global_sample_mean or use_global_token_mean
        if use_global_sample_mean and not isinstance(hr_sr_loss_multiplier, list) and hr_sr_loss_multiplier != 1.0:
            raise ValueError("hr_sr_loss_scale != 1.0 is unsupported with loss_reduction_mode='global_sample_mean'.")
        vision_flags = getattr(data_batch_packed, "vision_is_image", None)
        local_input_presence, local_target_presence = packed_modality_activity(
            data_batch_packed,
            vision_flags,
            is_image_batch,
        )
        # training_step reports it beside the losses, as "_modality_target_presence".
        self._loss_target_presence = local_target_presence
        if not use_global_mean:
            group, group_size = self._loss_averaging_group()
            global_input_presence, global_target_presence = reduce_global_modality_activity(
                local_input_presence,
                local_target_presence,
                device=timesteps.device,
                group=group,
                gradient_average_size=group_size,
            )  # [6], [6]
            self._record_optimizer_window_modality_activity(global_input_presence, global_target_presence)
        use_vision_item_weights = not use_global_mean and bool(vision_flags)
        enabled_streams = {
            "vision": self.config.vision_gen,
            "action": self.config.action_gen,
            "sound": self.config.sound_gen,
            "lidar": self.config.vision_gen and self.config.lidar_state_ch is not None,
            "radar": self.config.vision_gen and self.config.radar_state_ch is not None,
        }
        item_losses = (
            {name: FlowMatchingLossItems() for name, enabled in enabled_streams.items() if enabled}
            if use_global_mean
            else {}
        )
        vision_objective_scales = None
        if use_vision_item_weights:
            item_losses["vision"] = FlowMatchingLossItems()
        if self.config.vision_gen:
            # Only a batch that generates no camera stream, as the LiDAR-only recipe does, may
            # arrive with vision unpacked; for anything else that would silently sink the vision
            # loss into the dummy loss below.
            assert data_batch_packed.vision is not None or not gen_data_noised.vt_target_vision, (
                "Vision packed data required when the batch carries camera items"
            )
            rectified_flow_vision = self.rectified_flow_image if is_image_batch else self.rectified_flow_video
            if vision_flags:
                rectified_flow_vision = [
                    self.rectified_flow_image if flag else self.rectified_flow_video for flag in vision_flags
                ]

            # With no camera stream there are no noisy vision tokens, so this returns its dummy
            # loss over the network's zero-weighted vision predictions. That is what keeps
            # vae2llm and llm2vae in the backward graph on every rank, which FSDP requires.
            # Transfer teacher forcing flattens clean controls and the generated target into
            # one vision-item list. Keep the per-item vector aligned for logging. By default,
            # zero-loss controls do not dilute TF's scalar objective; an explicit item-mean
            # override can instead retain them to match the bidirectional initializer.
            spatial_components = getattr(gen_data_noised, "vision_spatial_components", None)
            spatial_config = getattr(self.config, "spatial_loss", None)
            spatial_group_names: tuple[str, ...] | None = None
            if spatial_config is not None:
                if not isinstance(spatial_config, SpatialLossConfig):
                    spatial_config = SpatialLossConfig(**spatial_config)
                if spatial_components is None and not spatial_config.allow_unweighted_batches:
                    raise ValueError("Spatial loss enabled but target-aligned spatial components are missing")
                if spatial_components is not None and not roi_only_components:
                    spatial_group_names = tuple(spatial_config.group_names)
            spatial_metrics: dict[str, torch.Tensor] = {}
            fm_loss_vision, fm_loss_vision_per_instance = compute_flow_matching_loss(
                pred=out_net["preds_vision"],
                target=gen_data_noised.vt_target_vision,
                condition_mask=_vision_condition_masks(data_batch_packed),
                timesteps=timesteps,
                has_valid_tokens=has_noisy_tokens(data_batch_packed.vision),
                rectified_flow=rectified_flow_vision,
                tensor_kwargs_fp32=self.pipeline.tensor_kwargs_fp32,
                normalize_by_active=normalize_by_active,
                exclude_fully_conditioned_items=exclude_fully_conditioned_items,
                item_losses=item_losses.get("vision"),
                spatial_components=spatial_components,
                spatial_metrics=spatial_metrics,
                spatial_group_names=spatial_group_names,
                unweighted_per_instance=unweighted_vision_metrics,
            )
            losses_dict.update(spatial_metrics)
            if isinstance(hr_sr_loss_multiplier, list):
                # The global reducer groups these items by logical sample and excludes clean controls.
                # Carry SR scales separately so raw modality diagnostics retain every supervised target.
                weighted = item_losses["vision"].weighted_losses
                assert weighted is not None
                if len(hr_sr_loss_multiplier) != len(weighted):
                    raise ValueError("SR loss scales must align with the packed vision items.")
                vision_objective_scales = weighted.new_tensor(hr_sr_loss_multiplier)
                hr_sr_loss_multiplier = 1.0
            if use_vision_item_weights:
                # Keep legacy rank-level averaging across all local vision items,
                # applying each item's image/video scale before taking the mean.
                # Vision-less samples must not change the weight of neighboring images.
                vision_losses = item_losses["vision"].weighted_losses  # [N_vision] or None
                valid_vision = item_losses["vision"].valid  # [N_vision] or None
                assert vision_losses is not None and valid_vision is not None
                vision_scales = vision_losses.new_tensor(
                    [
                        rf_cfg.image_loss_scale if flag and rf_cfg.image_loss_scale is not None else rf_cfg.loss_scale
                        for flag in vision_flags
                    ]
                )  # [N_vision]
                if vision_objective_scales is not None:
                    vision_scales = vision_scales * vision_objective_scales
                scaled_vision_losses = vision_losses * vision_scales  # [N_vision]
                if vision_objective_scales is not None:
                    # Drop disabled SR items from the local mean, retaining the configured clean-control policy.
                    enabled_vision = vision_objective_scales.ne(0)
                    if exclude_fully_conditioned_items:
                        enabled_vision = enabled_vision & valid_vision
                    vision_loss = torch.where(
                        enabled_vision, scaled_vision_losses, 0.0
                    ).sum() / enabled_vision.sum().clamp(min=1)
                elif exclude_fully_conditioned_items:
                    vision_loss = (scaled_vision_losses * valid_vision).sum() / valid_vision.sum().clamp(min=1)  # []
                else:
                    vision_loss = scaled_vision_losses.mean()  # []
                total_loss += vision_loss * hr_sr_loss_multiplier  # []
            else:
                loss_scale = (
                    rf_cfg.image_loss_scale
                    if is_image_batch and rf_cfg.image_loss_scale is not None
                    else rf_cfg.loss_scale
                )
                total_loss += fm_loss_vision * loss_scale * hr_sr_loss_multiplier  # []
            losses_dict["flow_matching_loss_vision"] = fm_loss_vision  # []
            losses_dict["flow_matching_loss_vision_per_instance"] = fm_loss_vision_per_instance  # [N]
        else:
            losses_dict["flow_matching_loss_vision"] = torch.tensor(0.0, **self.pipeline.tensor_kwargs_fp32)  # []

        # Same condition the network builds its LiDAR projections under, so the two cannot
        # disagree about whether this run has a LiDAR stream to supervise.
        if self.config.vision_gen and self.config.lidar_state_ch is not None:
            if data_batch_packed.lidar is not None:
                assert isinstance(data_batch_packed.lidar.condition_mask, list), (
                    "LiDAR condition mask must be a list of tensors for loss computation"
                )
                assert gen_data_noised.vt_target_lidar is not None, "LiDAR targets required when the batch has LiDAR"
                # Match vision's configured item normalization. Apply the same inclusion
                # rule to clean HD-map controls so the sensor loss mix remains consistent.
                fm_loss_lidar, _ = compute_flow_matching_loss(
                    pred=out_net["preds_lidar"],
                    target=gen_data_noised.vt_target_lidar,
                    condition_mask=data_batch_packed.lidar.condition_mask,
                    timesteps=timesteps_lidar if timesteps_lidar is not None else timesteps,
                    has_valid_tokens=has_noisy_tokens(data_batch_packed.lidar),
                    rectified_flow=self.rectified_flow_video,
                    tensor_kwargs_fp32=self.pipeline.tensor_kwargs_fp32,
                    normalize_by_active=normalize_by_active,
                    exclude_fully_conditioned_items=exclude_fully_conditioned_items,
                    item_losses=item_losses.get("lidar"),
                )
                lidar_loss_scale = rf_cfg.lidar_loss_scale if rf_cfg.lidar_loss_scale is not None else rf_cfg.loss_scale
                total_loss += fm_loss_lidar * lidar_loss_scale  # []
                losses_dict["flow_matching_loss_lidar"] = fm_loss_lidar  # []
            else:
                # No LiDAR data in this batch. Connect the network's dummy preds_lidar to the
                # loss so lidar2llm / llm2lidar stay in the backward graph, or FSDP's gradient
                # reduce hangs against the ranks that did draw LiDAR.
                #
                # _decode_grid_stream returns [probe] for an absent stream -- one tensor that
                # has already been through both projections -- which is what makes the sum
                # below a tensor rather than the int that `sum` returns for an empty list.
                # That int would multiply to a plain float, dropping the projections from the
                # graph and producing exactly the hang above, so assert the guarantee here
                # rather than rely on a reader knowing the other file.
                preds_lidar = out_net["preds_lidar"]
                assert preds_lidar, (
                    "preds_lidar must carry the network's zero-weighted probe so lidar2llm / "
                    "llm2lidar stay in the backward graph on a batch with no LiDAR"
                )
                dummy_loss = 0.0 * sum(p.sum() for p in preds_lidar)  # []
                total_loss += dummy_loss  # []
                losses_dict["flow_matching_loss_lidar"] = dummy_loss  # []

        # Same condition the network builds its radar projections under, so the two cannot
        # disagree about whether this run has a radar stream to supervise.
        if self.config.vision_gen and self.config.radar_state_ch is not None:
            if data_batch_packed.radar is not None:
                assert isinstance(data_batch_packed.radar.condition_mask, list), (
                    "Radar condition mask must be a list of tensors for loss computation"
                )
                assert gen_data_noised.vt_target_radar is not None, "Radar targets required when the batch has radar"
                fm_loss_radar, _ = compute_flow_matching_loss(
                    pred=out_net["preds_radar"],
                    target=gen_data_noised.vt_target_radar,
                    condition_mask=data_batch_packed.radar.condition_mask,
                    timesteps=timesteps_radar if timesteps_radar is not None else timesteps,
                    has_valid_tokens=has_noisy_tokens(data_batch_packed.radar),
                    rectified_flow=self.rectified_flow_video,
                    tensor_kwargs_fp32=self.pipeline.tensor_kwargs_fp32,
                    normalize_by_active=normalize_by_active,
                    item_losses=item_losses.get("radar"),
                )
                radar_loss_scale = rf_cfg.radar_loss_scale if rf_cfg.radar_loss_scale is not None else rf_cfg.loss_scale
                total_loss += fm_loss_radar * radar_loss_scale  # []
                losses_dict["flow_matching_loss_radar"] = fm_loss_radar  # []
            else:
                # No radar data in this batch. Connect the network's dummy preds_radar to the
                # loss so radar2llm / llm2radar stay in the backward graph, for the reason
                # spelled out for LiDAR above.
                preds_radar = out_net["preds_radar"]
                assert preds_radar, (
                    "preds_radar must carry the network's zero-weighted probe so radar2llm / "
                    "llm2radar stay in the backward graph on a batch with no radar"
                )
                dummy_loss = 0.0 * sum(p.sum() for p in preds_radar)  # []
                total_loss += dummy_loss  # []
                losses_dict["flow_matching_loss_radar"] = dummy_loss  # []

        if self.config.action_gen:
            if data_batch_packed.action is not None:
                assert isinstance(data_batch_packed.action.condition_mask, list), (
                    "Action condition mask must be a list of tensors for loss computation"
                )
                assert gen_data_noised.vt_target_action is not None, "Action targets required when action_gen is True"
                action_has_valid_tokens = has_noisy_tokens(data_batch_packed.action)
                num_action_samples = len(out_net["preds_action"])
                slot_stat_zeros = out_net["preds_action"][0].new_zeros(
                    (num_action_samples, len(UNIFIED_ACTION_SLOT_GROUPS)), dtype=torch.float32
                )
                action_slot_stats = ActionSlotLossStats(
                    sample_loss=slot_stat_zeros,
                    sample_count=torch.zeros_like(slot_stat_zeros),
                )
                # Frame-0 initial-state row a0: optional per-row upweighting (Image2Action).
                _a0_weight = float(getattr(rf_cfg, "action_initial_state_loss_weight", 1.0))
                _a0_rows = action_initial_state_rows if action_initial_state_rows is not None else []
                _a0_row_weights: list[torch.Tensor | None] | None = None
                if _a0_weight != 1.0 and any(r is not None for r in _a0_rows):
                    if len(_a0_rows) != num_action_samples:
                        raise ValueError(
                            f"action_initial_state_rows has {len(_a0_rows)} entries for {num_action_samples} action samples"
                        )
                    _a0_row_weights = []
                    for pred_i, a0_row in zip(out_net["preds_action"], _a0_rows):
                        if a0_row is None:
                            _a0_row_weights.append(None)
                            continue
                        rw = torch.ones((pred_i.shape[0], 1), device=pred_i.device, dtype=torch.float32)  # [T,1]
                        rw[a0_row, 0] = _a0_weight
                        _a0_row_weights.append(rw)
                fm_loss_action, _ = compute_flow_matching_loss(
                    pred=out_net["preds_action"],
                    target=gen_data_noised.vt_target_action,
                    condition_mask=data_batch_packed.action.condition_mask,
                    timesteps=ts_action,
                    has_valid_tokens=action_has_valid_tokens,
                    rectified_flow=self.rectified_flow_action,
                    tensor_kwargs_fp32=self.pipeline.tensor_kwargs_fp32,
                    raw_action_dim=data_batch_packed.action.raw_action_dim,
                    action_valid_mask=data_batch_packed.action.action_valid_mask,
                    normalize_by_active=normalize_by_active,
                    action_slot_stats=action_slot_stats,
                    item_losses=item_losses.get("action"),
                    row_weights=_a0_row_weights,
                )
                # Monitoring only: unweighted, detached squared error on the a0 rows, over the same
                # channels the action loss supervises (raw dims, action_valid_mask).
                _a0_monitor = compute_action_row_mse(
                    out_net["preds_action"],
                    gen_data_noised.vt_target_action,
                    _a0_rows,
                    raw_action_dim=data_batch_packed.action.raw_action_dim,
                    action_valid_mask=data_batch_packed.action.action_valid_mask,
                )
                if _a0_monitor is not None:
                    losses_dict["flow_matching_loss_action_initial_state"] = _a0_monitor

                # Yihuai: In case the video loss is too large (1.5) and covers the action loss (0.05), we scale up the action loss to match the video loss to improve action precision.
                total_loss += fm_loss_action * rf_cfg.action_loss_weight
                losses_dict["flow_matching_loss_action"] = fm_loss_action
                losses_dict[ACTION_SLOT_SAMPLE_LOSS_KEY] = action_slot_stats.sample_loss
                losses_dict[ACTION_SLOT_SAMPLE_COUNT_KEY] = action_slot_stats.sample_count
            else:
                # No action data in this batch. Connect the network's dummy preds_action
                # to the loss so action-specific params
                # (llm2action, action2llm, and action_modality_embed when enabled)
                # stay in the backward graph. Without this, FSDP reduce-scatter /
                # DDP all-reduce will hang when other ranks do have action data.
                dummy_loss = 0.0 * sum(p.sum() for p in out_net["preds_action"])
                total_loss += dummy_loss
                losses_dict["flow_matching_loss_action"] = dummy_loss
        else:
            losses_dict["flow_matching_loss_action"] = torch.tensor(0.0, **self.pipeline.tensor_kwargs_fp32)

        if self.config.sound_gen:
            if data_batch_packed.sound is not None:
                assert isinstance(data_batch_packed.sound.condition_mask, list), (
                    "Sound condition mask must be a list of tensors for loss computation"
                )
                assert gen_data_noised.vt_target_sound is not None, "Sound targets required when sound_gen is True"
                # Sound preds/targets are (C, T); condition_mask is (T, 1) — transpose to (1, T) for broadcasting.
                # Legacy item averaging used the first timestep for the whole sound
                # clip. Preserve that weighting while packing along the actual time axis.
                if not use_global_mean and ts_sound.ndim > 1:
                    ts_sound = ts_sound[:, :1]  # [N_sound,1]
                fm_loss_sound, _ = compute_flow_matching_loss(
                    pred=out_net["preds_sound"],
                    target=gen_data_noised.vt_target_sound,
                    condition_mask=[m.T for m in data_batch_packed.sound.condition_mask],
                    timesteps=ts_sound,
                    has_valid_tokens=has_noisy_tokens(data_batch_packed.sound),
                    rectified_flow=self.rectified_flow_sound,
                    tensor_kwargs_fp32=self.pipeline.tensor_kwargs_fp32,
                    normalize_by_active=normalize_by_active,
                    item_losses=item_losses.get("sound"),
                    time_axis=1,
                )
                loss_scale = rf_cfg.sound_loss_scale if rf_cfg.sound_loss_scale is not None else rf_cfg.loss_scale
                total_loss += fm_loss_sound * loss_scale
                losses_dict["flow_matching_loss_sound"] = fm_loss_sound
            else:
                # No sound data in this batch. Connect the network's dummy preds_sound
                # to the loss so enabled sound-specific parameters stay in the backward
                # graph. Without this, FSDP gradient reduce hangs when other ranks do
                # have sound data.
                dummy_loss = 0.0 * sum(p.sum() for p in out_net["preds_sound"])
                total_loss += dummy_loss
                losses_dict["flow_matching_loss_sound"] = dummy_loss
        else:
            losses_dict["flow_matching_loss_sound"] = torch.tensor(0.0, **self.pipeline.tensor_kwargs_fp32)

        # Global (vs rank-level) loss averaging. In sample mode, normalize each supervised
        # modality by its own global sample count so sparse action/audio samples
        # do not inherit the image/video denominator. Apply this after all flow-matching
        # terms, before load balancing, preserving configured modality weights and
        # leaving auxiliary load-balancing losses unscaled.
        if use_global_mean:
            # Sample mode normalizes contributing logical samples per modality
            # over the gradient-averaging group, within this microbatch only. The
            # collector exposes weighted training losses, not unweighted logging
            # values. Clean/invalid items and absent modalities add no sample count.
            # Fixed modality weights are summed without renormalizing; the trainer's
            # accumulation averaging and the auxiliary terms below are unchanged.
            # Token mode instead weights active-token item means by packed token counts
            # and shares one denominator across every modality, retaining the configured scales.
            group, group_size = self._loss_averaging_group()
            modality_items = build_modality_loss_items(
                item_losses,
                out_net,
                data_batch_packed.modality_sample_ids,
                vision_is_image=vision_flags,
                is_image_batch=is_image_batch,
                vision_objective_scales=vision_objective_scales,
                token_counts={name: supervised_token_counts(getattr(data_batch_packed, name)) for name in item_losses}
                if use_global_token_mean
                else None,
            )
            action_stats = None
            if use_global_token_mean and action_stream_loss is not None:
                if has_noisy_tokens(data_batch_packed.action):
                    if gen_data_noised.vt_target_action is None:
                        raise ValueError("Action token loss requires targets for generated actions")
                    action_token_loss_items, action_stats = action_stream_token_items(
                        out_net["preds_action"],
                        gen_data_noised.vt_target_action,
                        data_batch_packed.action.condition_mask,
                        data_batch_packed.action.domain_id,
                        action_stream_loss,
                    )
                else:
                    # Keep the graph-connected zero-token probe and the same reducer weights on every rank.
                    action_token_loss_items = modality_items["action"]
                    action_stats = action_token_loss_items.weighted_losses.new_zeros((2, 2), dtype=torch.float64)
            if use_global_token_mean and action_token_loss_items is not None:
                modality_items["action"] = action_token_loss_items
            weights = {
                "image": rf_cfg.image_loss_scale if rf_cfg.image_loss_scale is not None else rf_cfg.loss_scale,
                "video": rf_cfg.loss_scale,
                "action": rf_cfg.action_loss_weight,
                "sound": rf_cfg.sound_loss_scale if rf_cfg.sound_loss_scale is not None else rf_cfg.loss_scale,
                "lidar": rf_cfg.lidar_loss_scale if rf_cfg.lidar_loss_scale is not None else rf_cfg.loss_scale,
                "radar": rf_cfg.radar_loss_scale if rf_cfg.radar_loss_scale is not None else rf_cfg.loss_scale,
            }
            if use_global_token_mean:
                weights["image"] *= hr_sr_loss_multiplier
                weights["video"] *= hr_sr_loss_multiplier
                if action_token_loss_items is not None:
                    # CAM UVA has already applied its trajectory/gripper scales per row.
                    weights["action"] = 1.0
            total_loss, modality_means, global_input_presence, global_target_presence = (
                reduce_global_modality_means_with_activity(
                    modality_items,
                    weights,
                    local_input_presence=local_input_presence,
                    group=group,
                    gradient_average_size=group_size,
                    token_mean=use_global_token_mean,
                    row_metrics=losses_dict if collect_row_stats else None,
                )
            )
            self._record_optimizer_window_modality_activity(global_input_presence, global_target_presence)
            prefix = "global_token_loss" if use_global_token_mean else "global_sample_loss"
            losses_dict.update({f"{prefix}_{name}": value for name, value in modality_means.items()})
            if action_stats is not None:
                record_action_token_metrics(losses_dict, action_stats, group, group_size)
            elif action_stream_loss is not None:
                total_loss = add_action_stream_losses(
                    total_loss,
                    losses_dict,
                    weights=action_stream_loss,
                    out_net=out_net,
                    action=data_batch_packed.action,
                    vt_target_action=gen_data_noised.vt_target_action,
                    num_views_per_action_item=data_batch_packed.num_views_per_action_item,
                    action_sample_ids=data_batch_packed.modality_sample_ids.get("action", []),
                    group=group,
                    group_size=group_size,
                )

        elif collect_row_stats:
            # Rank-local mode gives each pack one vote in its row. Auxiliary losses are logged separately.
            supervised = torch.as_tensor(total_loss, device=timesteps.device).detach()
            losses_dict["_row_objective_stats"] = torch.stack((supervised, supervised.new_ones(()))).view(2, 1)

        # global_token_mean replaces all supervised terms above with one token mean
        # with the existing modality scales. Auxiliary load-balancing losses stay separate.
        # 2. Load balancing auxiliary losses
        device_mesh, context_parallel_mesh = self._get_load_balancing_loss_meshes()
        for load_balancing_type in ["und", "gen"]:
            lbl_metadata = out_net.get(f"lbl_metadata_{load_balancing_type}", None)
            if lbl_metadata is None:
                continue
            load_balancing_loss = compute_load_balancing_loss(
                lbl_metadata,
                coeff=getattr(self.config.lbl, f"coeff_{load_balancing_type}"),
                method=self.config.lbl.method,
                device_mesh=device_mesh,
                context_parallel_mesh=context_parallel_mesh,
            )
            if load_balancing_loss is not None:
                total_loss += load_balancing_loss
                losses_dict[f"aux_loss_{load_balancing_type}"] = load_balancing_loss

        return total_loss, losses_dict

    def _update_train_stats(self, gen_data_clean: GenerationDataClean) -> None:
        """Update sample counters from a processed ``GenerationDataClean`` payload."""
        from cosmos_framework.callbacks.model_weights_stats import WeightTrainingStat

        if not isinstance(self.pipeline.net, WeightTrainingStat):
            return
        if gen_data_clean.sample_is_image is not None:
            image_count = sum(gen_data_clean.sample_is_image)
            self.pipeline.net.accum_image_sample_counter += image_count
            self.pipeline.net.accum_video_sample_counter += gen_data_clean.batch_size - image_count
        elif gen_data_clean.is_image_batch:
            self.pipeline.net.accum_image_sample_counter += gen_data_clean.batch_size
        else:
            self.pipeline.net.accum_video_sample_counter += gen_data_clean.batch_size

    def _load_and_tokenize_text_data(
        self,
        data_batch: dict[str, Any],
        iteration: int,
    ) -> list[list[int]]:
        """
        Load and tokenize the text data from the data batch.

        Args:
            data_batch (dict[str, torch.Tensor]): The data batch.
            iteration (int): The current iteration number.

        Returns:
            list[torch.Tensor]: The input text tokens.
        """
        if "text_token_lengths" in data_batch:
            self.pipeline._check_per_view_captions_supported()

        input_text_tokens = data_batch["text_token_ids"]
        if isinstance(input_text_tokens, list):
            # Convert text tokens to list of lists of ints. Per-view captions arrive as one
            # ragged inner list per sample (one caption per camera) and flatten the same way a
            # multi-item vision sample does: the packer reads them back per sample using the
            # caption counts on each SequencePlan.
            input_text_tokens = [tokens.tolist() for x in input_text_tokens for tokens in x]
        else:
            input_text_tokens = [tokens.squeeze(0).tolist() for tokens in input_text_tokens]

        return input_text_tokens

    def _get_train_noise_level_vision(
        self,
        batch_size: int,
        is_image_batch: bool,
        num_vision_latent_frames: list[int],
        resolutions: list[str] | str | None = None,
        num_tokens: list[int] | None = None,
        iteration: int | None = None,
        sample_is_image: list[bool] | None = None,
        sequence_plans: list[SequencePlan] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample the rectified flow interpolation coefficient (timesteps) and obtain the corresponding
        normalized timestep.

        Args:
            batch_size: Batch size for sampling timesteps.
            is_image_batch: Whether this is an image batch (vs video).
            num_vision_latent_frames: Per-sample vision latent frame counts [T_0, ..., T_{B-1}].
                         For causal_training_strategy="diffusion_forcing", resamples B*T_max independent
                         times and returns tensors of shape [B,T_max]. For base/TF strategies, ignored —
                         returns shape [B,1] (all frames share the same sigma).
            resolutions: Resolution string(s) (e.g., "256", "512") for dict-based shift lookup.
                         Can be a single string (applied to all samples) or a list of strings (one per sample).
                         If None, defaults to self.config.resolution (can be used for other modalities).
            num_tokens: Number of tokens for each sample (before 2x2 merge). Needed for dynamic shift.
            sample_is_image: Per-sample image identities for mixed image/video schedules.
            sequence_plans: Effective per-sample modality metadata after CP input selection.
                Samples with LiDAR and no RGB use shift_lidar when configured, including in
                mixed batches. RGB and joint RGB/LiDAR samples retain the vision schedule.
                None retains the vision schedule.

        Returns:
            (timesteps, sigmas): Both [B,1] for TF/base, or [B,T_max] for diffusion_forcing.
        """

        if sample_is_image is not None:
            if len(sample_is_image) != batch_size:
                raise ValueError("Image identities must match the logical batch size.")
            if all(sample_is_image) or not any(sample_is_image):
                is_image_batch = all(sample_is_image)
            else:
                # Homogeneous inputs retain the original sampling call and RNG order.
                # A mixed input draws each modality's own schedule and restores sample order.
                schedules: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
                for image_flag in (True, False):
                    indexes = [i for i, flag in enumerate(sample_is_image) if flag == image_flag]
                    times, noise = self._get_train_noise_level_vision(
                        len(indexes),
                        image_flag,
                        [num_vision_latent_frames[i] for i in indexes],
                        resolutions=[resolutions[i] for i in indexes] if isinstance(resolutions, list) else resolutions,
                        num_tokens=[num_tokens[i] for i in indexes] if num_tokens is not None else None,
                        iteration=iteration,
                        sequence_plans=[sequence_plans[i] for i in indexes] if sequence_plans is not None else None,
                    )  # [N,T_modality] each
                    schedules.append((indexes, times, noise))
                width = max(times.shape[1] for _, times, _ in schedules)
                timesteps = schedules[0][1].new_zeros((batch_size, width))  # [B,T_max]
                sigmas = torch.zeros_like(timesteps)  # [B,T_max]
                for indexes, times, noise in schedules:
                    timesteps[indexes, : times.shape[1]] = times  # [N,T_modality]
                    sigmas[indexes, : noise.shape[1]] = noise  # [N,T_modality]
                return timesteps, sigmas


        rectified_flow = self.rectified_flow_image if is_image_batch else self.rectified_flow_video

        assert not self.config.rectified_flow_training_config.use_discrete_rf, (
            "Discrete RF is not supported for Cosmos3"
        )
        # Continuous RF implementation
        max_timestep = rectified_flow.noise_scheduler.config.num_train_timesteps

        # Get shift value(s) - images can override the shared/video shift.
        rf_config = self.config.rectified_flow_training_config
        shift_image = getattr(rf_config, "shift_image", None)
        shift_config = shift_image if is_image_batch and shift_image is not None else rf_config.shift
        shift_lidar = getattr(rf_config, "shift_lidar", None)
        lidar_only_indexes = (
            [i for i, plan in enumerate(sequence_plans) if plan.has_lidar and not plan.has_vision]
            if sequence_plans is not None and shift_lidar is not None
            else []
        )
        if lidar_only_indexes:
            if not isinstance(shift_lidar, int) or shift_lidar <= 0:
                raise ValueError("shift_lidar must be a positive integer")
            if len(lidar_only_indexes) == batch_size:
                # Pure LiDAR batches do not need vision resolution or token-count metadata.
                shift_config = shift_lidar
        if isinstance(shift_config, int):
            # Int-based shift: use directly for all samples
            shifts = torch.full((batch_size,), shift_config, dtype=torch.float32)  # [B]
        else:
            # Convert to plain dict to avoid traceback-based memory leaks when GC is disabled
            # (OmegaConf's `in` operator uses exception control flow internally).
            shift_dict = dict(shift_config)
            if not is_image_batch and "dynamic_shift_base_num_tokens_video" in shift_dict:
                # Dynamic shift based on token count
                if num_tokens is None or len(num_tokens) != batch_size:
                    raise ValueError(
                        "dynamic_shift_base_num_tokens_video requires one vision token count per sample; "
                        f"got {0 if num_tokens is None else len(num_tokens)} counts for batch size {batch_size}. "
                        "A vision-less LiDAR batch cannot use a vision-token-based dynamic shift."
                    )
                base_num_tokens = shift_dict["dynamic_shift_base_num_tokens_video"]
                shifts = torch.sqrt(torch.tensor(num_tokens, dtype=torch.float32) / base_num_tokens)
            elif is_image_batch and "dynamic_shift_base_num_tokens_image" in shift_dict:
                if num_tokens is None or len(num_tokens) != batch_size:
                    raise ValueError(
                        "dynamic_shift_base_num_tokens_image requires one vision token count per sample; "
                        f"got {0 if num_tokens is None else len(num_tokens)} counts for batch size {batch_size}."
                    )
                base_num_tokens = shift_dict["dynamic_shift_base_num_tokens_image"]
                shifts = torch.sqrt(torch.tensor(num_tokens, dtype=torch.float32) / base_num_tokens)
            else:
                # Dict-based shift: lookup per sample
                if resolutions is None:
                    raise ValueError("Resolutions must be provided when shift is a dict")

                # Normalize to list format
                if isinstance(resolutions, str):
                    resolutions = [resolutions] * batch_size

                assert len(resolutions) == batch_size, (
                    f"Number of resolutions ({len(resolutions)}) must match batch_size ({batch_size})"
                )

                # Lookup shift per sample
                shifts_list = []
                for resolution in resolutions:
                    if resolution not in shift_dict:
                        raise ValueError(
                            f"Resolution '{resolution}' not found in shift dict. Available resolutions: {list(shift_dict.keys())}"
                        )
                    shifts_list.append(shift_dict[resolution])
                shifts = torch.tensor(shifts_list, dtype=torch.float32)  # [B]

        if shift_lidar is not None and lidar_only_indexes:
            # Override before frame expansion while preserving the sampling call and RNG order.
            shifts[lidar_only_indexes] = shift_lidar  # [N_lidar_only]

        # Sample noise times: B×T_max for DF (one per video latent frame), B×1 for base/TF
        if self.config.causal_training_strategy == "diffusion_forcing":
            # T_max = max(num_vision_latent_frames) across the batch; trailing entries for shorter
            # sequences are unused (sliced away in _add_noise_to_input).
            T_max = max(num_vision_latent_frames)
            sigmas = (
                rectified_flow.sample_train_time(
                    batch_size * T_max, iteration=iteration, shifts=shifts.repeat_interleave(T_max)
                )
                .to(**self.pipeline.tensor_kwargs_fp32)
                .reshape(batch_size, T_max)
            )  # [B,T_max]
        else:
            sigmas = (
                rectified_flow.sample_train_time(batch_size, iteration=iteration, shifts=shifts)
                .to(**self.pipeline.tensor_kwargs_fp32)
                .unsqueeze(1)
            )  # [B,1]

        timesteps = sigmas * max_timestep  # [B,1] or [B,T_max]
        # A terminal-noise mass on top (generation/diffusion/terminal_noise.py): one coin per sample of this homogeneous
        # call (a mixed image / video batch reaches here once per subset, so each sample sees one coin).
        terminal_probability = float(getattr(rf_config, "video_terminal_noise_prob", 0.0))
        if terminal_probability > 0.0:
            timesteps, sigmas = place_terminal_noise_mass(
                sigmas,
                terminal_probability,
                max_timestep,
                terminal_noise_generator(iteration, "image" if is_image_batch else "video"),
            )  # [B,1] or [B,T_max] each
        return timesteps, sigmas

    def _get_train_noise_level_action(
        self, batch_size: int, iteration: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``(timesteps, sigmas)`` of shape ``[batch_size, 1]`` from ``rectified_flow_action``.

        This helper is locally-scoped: it just draws ``batch_size`` independent σ values and
        applies action-specific shift config. The caller decides what ``batch_size`` means
        semantically — ``training_step`` passes the full batch size and then reindexes to
        the dense action-bearing subset with ``action_sample_indices``.

        ``shift_action`` must be an int (or ``None`` to inherit ``shift``). Dict-keyed
        per-resolution shifts are vision-only — multi-resolution action training would need
        per-sample lookup, which this helper does not implement; if the global ``shift`` is a
        dict and ``shift_action`` is None, this raises so the user sets shift_action explicitly.
        σ is a shared scalar per input slot (no per-frame σ for action).
        """
        rf_cfg = self.config.rectified_flow_training_config
        rf = self.rectified_flow_action
        max_timestep = rf.noise_scheduler.config.num_train_timesteps  # int

        # Resolve shift. shift_action, when provided, must be an int.
        if rf_cfg.shift_action is not None:
            if not isinstance(rf_cfg.shift_action, int):
                raise ValueError(
                    f"shift_action must be an int; got {type(rf_cfg.shift_action).__name__}. "
                    "Dict-keyed per-resolution shifts are vision-only."
                )
            shift_val = rf_cfg.shift_action  # int
        elif isinstance(rf_cfg.shift, int):
            shift_val = rf_cfg.shift  # inherit the global int shift
        else:
            raise ValueError(
                "shift_action=None requires the global `shift` to be an int. When `shift` is a "
                f"dict (multi-resolution vision training), set shift_action explicitly as an int. "
                f"Got shift={rf_cfg.shift!r}."
            )

        shifts = torch.full((batch_size,), shift_val, dtype=torch.float32)
        sigmas = (
            rf.sample_train_time(batch_size, iteration=iteration, shifts=shifts)
            .to(**self.pipeline.tensor_kwargs_fp32)
            .unsqueeze(1)
        )  # [B,1]
        timesteps = sigmas * max_timestep  # [B,1]
        terminal_probability = float(getattr(rf_cfg, "action_terminal_noise_prob", 0.0))
        if terminal_probability > 0.0:
            timesteps, sigmas = place_terminal_noise_mass(
                sigmas, terminal_probability, max_timestep, terminal_noise_generator(iteration, "action")
            )  # [B,1] each
        return timesteps, sigmas

    def _get_train_noise_level_sound(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``(timesteps, sigmas)`` of shape ``[batch_size, 1]`` from ``rectified_flow_sound``.

        Sound uses a shared scalar sigma per audio-bearing sample, then training_step
        reindexes the full-batch samples to the dense sound tensor list.
        """
        rf_cfg = self.config.rectified_flow_training_config
        rf = self.rectified_flow_sound
        max_timestep = rf.noise_scheduler.config.num_train_timesteps  # int

        # Resolve shift. shift_sound, when provided, must be an int.
        if rf_cfg.shift_sound is not None:
            if not isinstance(rf_cfg.shift_sound, int):
                raise ValueError(
                    f"shift_sound must be an int; got {type(rf_cfg.shift_sound).__name__}. "
                    "Dict-keyed per-resolution shifts are vision-only."
                )
            shift_val = rf_cfg.shift_sound  # int
        elif isinstance(rf_cfg.shift, int):
            shift_val = rf_cfg.shift  # inherit the global int shift
        else:
            raise ValueError(
                "shift_sound=None requires the global `shift` to be an int. When `shift` is a "
                f"dict (multi-resolution vision training), set shift_sound explicitly as an int. "
                f"Got shift={rf_cfg.shift!r}."
            )

        shifts = torch.full((batch_size,), shift_val, dtype=torch.float32)
        sigmas = (
            rf.sample_train_time(batch_size, shifts=shifts).to(**self.pipeline.tensor_kwargs_fp32).unsqueeze(1)
        )  # [B,1]
        timesteps = sigmas * max_timestep  # [B,1]
        return timesteps, sigmas

    def _add_noise_to_input(
        self,
        gen_data_clean: GenerationDataClean,
        packed_sequence: PackedSequence,
        sigmas: torch.Tensor,
        sigmas_action: torch.Tensor | None = None,
        sigmas_sound: torch.Tensor | None = None,
        sigmas_lidar: torch.Tensor | None = None,
        sigmas_radar: torch.Tensor | None = None,
        iteration: int | None = None,
    ) -> GenerationDataNoised:
        """
        Diffusion / Flow matching forward process: apply noise of given noise level (sigmas) to input data.

        Args:
            gen_data_clean (GenerationDataClean): The input dataclass containing the clean data *latents* (tokens).
            packed_sequence (PackedSequence): Packed sequence with condition masks attached to modalities.
            sigmas (torch.Tensor): The noise levels. Shape [B,1] for base/teacher_forcing (all video
                latent frames share the same sigma) or [B,T_max] for diffusion_forcing (per-latent-frame
                independent sigma). T_max is the number of video latent frames (temporally compressed
                tokens), not RGB frames. In all modes, sigmas are multiplied by (1 - condition_mask)
                so conditioning latent frames get sigma_eff=0 and only non-conditioned frames contribute
                to the loss.
            sigmas_action: Optional ``[n_action, 1]`` override for action noising — dense over
                action-bearing samples, matching ``packed_sequence.action.*``. When None, action
                reuses ``sigmas`` (vision σ, legacy behavior). Set by ``training_step`` when
                ``independent_action_schedule=True``.
            sigmas_sound: Optional dense sound sigma tensor matching ``packed_sequence.sound.*``.
                When None, sound reuses ``sigmas``.
            sigmas_lidar: ``[n_lidar_items, 1]`` sigma per LiDAR item, required when the batch
                carries LiDAR. Rows are the owning sample's vision sigma so both sensors are
                noised at the same point on the flow.
            sigmas_radar: ``[n_radar_items, 1]`` sigma per radar item, required when the batch
                carries radar. Read exactly as ``sigmas_lidar``.

        Returns:
            GenerationDataNoised: A dataclass containing the noise, noisy data (xt), and velocity field (vt).
        """
        # Action sigma defaults to the shared vision sigma (legacy behavior).
        # Legacy (sigmas_action=None): vision σ of shape [B_items, T_vis].
        # Independent (sigmas_action provided): dense action σ of shape [n_action, 1].
        sigmas_for_action = sigmas if sigmas_action is None else sigmas_action  # [B_items,T_vis] or [n_action,1]
        # Sound uses a dense view of the per-sample vision schedule so mixed audio/no-audio
        # batches do not index full-batch sigmas with dense sound positions.
        sigmas_for_sound = sigmas if sigmas_sound is None else sigmas_sound  # [B_items,T_vis] or [n_sound,...]

        # ParallelNoise keys deterministic noise on (iteration, CP source rank).
        # Offset +32768 keeps this seed distinct from the sigma seed in sample_train_time.
        group = (
            self.pipeline.parallel_dims.cp_mesh.get_group()
            if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled
            else None
        )
        parallel_noise = ParallelNoise(self.pipeline.tensor_kwargs_fp32["device"], group, iteration)

        # Vision
        x0_vision = gen_data_clean.x0_tokens_vision  # list of [C,T,H,W]
        assert x0_vision is not None, "Vision tokens are required for VFM noising."
        epsilon_vision = parallel_noise.randn_like_many(x0_vision)  # list of [C,T,H,W]
        # Under CP, every rank holds the same x0 (the post-tokenizer payload is broadcast
        # round-robin above). Replaying CP0's RNG stream makes ε (and therefore xt) identical
        # without transporting the noise tensors, preserving each rank's original RNG
        # advancement. Without CP, noise is drawn directly from the rank-local generator.

        # Derive noisy mask (1 for noised, 0 for clean) for sigmas computation
        condition_mask_vision = _vision_condition_masks(packed_sequence)

        # Compute sigmas per vision item (supports variable shapes).
        # For image editing, x0_tokens_vision is a flat list with multiple items per sample
        # and sigmas has already been expanded to match (see _expand_per_sample_to_per_vision_item).
        # Conditioning latent frames are zeroed via (1 - condition_mask) in all modes (base/TF/DF).
        # view(-1,1,1)[:T_latent]: for base/TF sigmas[i] is (1,), view gives (1,1,1) and the slice is a no-op;
        # for DF sigmas[i] is (T_max,) — one sigma per video latent frame — view gives (T_max,1,1)
        # and [:T_latent] slices to (T_latent,1,1) matching the per-item latent frame count.
        sigmas_vision, xt_vision, vt_vision = noise_vision_items(
            epsilon_vision, x0_vision, sigmas, condition_mask_vision, self.pipeline.tensor_kwargs["dtype"]
        )  # list[[T,1,1]], list[[*latent_shape]], list[[*latent_shape]]

        # LiDAR: same rectified flow as video, on its own grid latents.
        x0_lidar = gen_data_clean.x0_tokens_lidar  # list of [C,T,H,W]
        if x0_lidar is not None and len(x0_lidar) > 0:
            assert packed_sequence.lidar is not None, "Packed LiDAR data required when LiDAR tokens exist"
            assert isinstance(packed_sequence.lidar.condition_mask, list), (
                "LiDAR condition mask must be a list of tensors for noise scheduling"
            )
            assert sigmas_lidar is not None, "sigmas_lidar required when LiDAR tokens exist"
            epsilon_lidar = parallel_noise.randn_like_many(x0_lidar)  # list of [C,T,H,W]
            # sigmas_lidar[i] is (1,) → view (1,1,1), broadcast against condition_mask [T,1,1].
            sigmas_lidar_list = ragged_frame_sigmas(
                sigmas_lidar, packed_sequence.lidar.condition_mask[: len(x0_lidar)]
            )  # list of [T,1,1]
            xt_lidar, vt_lidar = interpolate_and_cast(
                epsilon_lidar, x0_lidar, sigmas_lidar_list, self.pipeline.tensor_kwargs["dtype"]
            )  # list[[*latent_shape]], list[[*latent_shape]]
        else:
            epsilon_lidar = None
            sigmas_lidar_list = None
            xt_lidar = None
            vt_lidar = None

        # Radar: same rectified flow as video, on its own BEV grid latents.
        x0_radar = gen_data_clean.x0_tokens_radar  # list of [C,T,H,W]
        if x0_radar is not None and len(x0_radar) > 0:
            assert packed_sequence.radar is not None, "Packed radar data required when radar tokens exist"
            assert isinstance(packed_sequence.radar.condition_mask, list), (
                "Radar condition mask must be a list of tensors for noise scheduling"
            )
            assert sigmas_radar is not None, "sigmas_radar required when radar tokens exist"
            epsilon_radar = parallel_noise.randn_like_many(x0_radar)  # list of [C,T,H,W]
            # sigmas_radar[i] is (1,) → view (1,1,1), broadcast against condition_mask [T,1,1].
            sigmas_radar_list = ragged_frame_sigmas(
                sigmas_radar, packed_sequence.radar.condition_mask[: len(x0_radar)]
            )  # list of [T,1,1]
            xt_radar, vt_radar = interpolate_and_cast(
                epsilon_radar, x0_radar, sigmas_radar_list, self.pipeline.tensor_kwargs["dtype"]
            )  # list[[*latent_shape]], list[[*latent_shape]]
        else:
            epsilon_radar = None
            sigmas_radar_list = None
            xt_radar = None
            vt_radar = None

        # Action (x0_tokens_action is already a dense list with no None entries).
        # Gate on action_gen: the dataset may emit action tensors for models that
        # don't consume them (e.g. camera dataset on a vision-only config), in
        # which case packed_sequence.action is None and we must skip this block.
        x0_action = gen_data_clean.x0_tokens_action  # list of [T,action_dim]
        if self.config.action_gen and x0_action is not None and len(x0_action) > 0:
            assert packed_sequence.action is not None, "Packed action data required when action tokens exist"
            assert packed_sequence.action.condition_mask is not None, (
                "Action condition mask required when action tokens exist"
            )
            action_batch_size = len(packed_sequence.action.condition_mask)
            all_actions_are_conditioning = packed_sequence.action.is_fully_conditioned()
            if all_actions_are_conditioning:
                epsilon_action = [
                    torch.zeros(x0_action_i.size(), **self.pipeline.tensor_kwargs_fp32) for x0_action_i in x0_action
                ]  # list of [T,action_dim]
                sigmas_action = [
                    torch.zeros_like(condition_mask, dtype=torch.float32, device=condition_mask.device)
                    for condition_mask in packed_sequence.action.condition_mask
                ]  # list of [T,1]
                xt_action = [
                    x0_action_i.to(**self.pipeline.tensor_kwargs) for x0_action_i in x0_action
                ]  # list of [T,action_dim]
                vt_action = [
                    torch.zeros(x0_action_i.size(), **self.pipeline.tensor_kwargs_fp32) for x0_action_i in x0_action
                ]  # list of [T,action_dim]
            else:
                epsilon_action = parallel_noise.randn_like_many(x0_action)  # list of [T,action_dim]
                # Conditioning action timesteps are zeroed via (1 - condition_mask) in all modes (base/TF/DF).
                # Action timesteps are aligned 1-to-1 with video latent frames, not RGB frames.
                # view(-1,1)[:T_i]: for base/TF sigmas[i] is (1,) → (1,1), slice is a no-op;
                # for DF sigmas[i] is (T_max,) → (T_max,1) → (T_i,1) per-action-timestep sigmas.
                # condition_mask[i] shape [T_i,1]; result broadcasts with x0 shape [T_i,C].
                sigmas_action = ragged_frame_sigmas(
                    sigmas_for_action,
                    packed_sequence.action.condition_mask,
                    [int(x0_action[i].shape[0]) for i in range(action_batch_size)],
                )  # list of [T_i,1]
                assert sigmas_action is not None
                xt_action, vt_action = interpolate_and_cast(
                    epsilon_action, x0_action, sigmas_action, self.pipeline.tensor_kwargs["dtype"]
                )  # list[[*latent_shape]], list[[*latent_shape]]
            _mask_noised_action_channels(xt_action, gen_data_clean.raw_action_dim, gen_data_clean.action_valid_mask)

        else:
            epsilon_action = None
            sigmas_action = None
            xt_action = None
            vt_action = None

        # Sound (x0_tokens_sound is a list of [C, T] tensors, or None)
        x0_sound = gen_data_clean.x0_tokens_sound  # list of [sound_channels,T_sound]
        if x0_sound is not None and len(x0_sound) > 0:
            assert packed_sequence.sound is not None, "Packed sound data required when sound tokens exist"
            assert packed_sequence.sound.condition_mask is not None, (
                "Sound condition mask required when sound tokens exist"
            )
            sound_batch_size = len(packed_sequence.sound.condition_mask)
            epsilon_sound = parallel_noise.randn_like_many(x0_sound)  # list of [C,T_sound]
            # Conditioning frames are zeroed via (1 - condition_mask) in all modes (base/TF/DF).
            # view(-1,1)[:T_sound].T: for base/TF sigmas[i] is (1,) → (1,1) → no-op → (1,1);
            # for DF sigmas[i] is (T_max,) → (T_max,1) → (T_sound,1) → (1,T_sound).
            # condition_mask[i] shape [T_sound,1]; .T gives [1,T_sound]; result broadcasts with x0 [C,T_sound].
            sigmas_sound = [
                sigmas_for_sound[i].view(-1, 1)[: x0_sound[i].shape[1]].T
                * (1.0 - packed_sequence.sound.condition_mask[i].T)
                for i in range(sound_batch_size)
            ]  # list[[1,T_sound]]
            assert sigmas_sound is not None
            xt_sound, vt_sound = interpolate_and_cast(
                epsilon_sound, x0_sound, sigmas_sound, self.pipeline.tensor_kwargs["dtype"]
            )  # list[[*latent_shape]], list[[*latent_shape]]
        else:
            epsilon_sound = None
            sigmas_sound = None
            xt_sound = None
            vt_sound = None

        # create the GenerationDataNoised object
        gen_data_noised = GenerationDataNoised(
            batch_size=gen_data_clean.batch_size,
            # vision
            epsilon_vision=epsilon_vision,
            xt_tokens_vision=xt_vision,
            vt_target_vision=vt_vision,
            sigmas_vision=sigmas_vision,
            vision_spatial_components=gen_data_clean.vision_spatial_components,
            # lidar
            epsilon_lidar=epsilon_lidar,
            xt_tokens_lidar=xt_lidar,
            vt_target_lidar=vt_lidar,
            sigmas_lidar=sigmas_lidar_list,
            # radar
            epsilon_radar=epsilon_radar,
            xt_tokens_radar=xt_radar,
            vt_target_radar=vt_radar,
            sigmas_radar=sigmas_radar_list,
            # action
            epsilon_action=epsilon_action,
            xt_tokens_action=xt_action,
            vt_target_action=vt_action,
            sigmas_action=sigmas_action,
            raw_action_dim=gen_data_clean.raw_action_dim,
            action_valid_mask=gen_data_clean.action_valid_mask,
            # sound
            epsilon_sound=epsilon_sound,
            xt_tokens_sound=xt_sound,
            vt_target_sound=vt_sound,
            sigmas_sound=sigmas_sound,
        )

        return gen_data_noised

    def _replace_clean_with_noised(
        self,
        packed_sequence: PackedSequence,
        gen_data_noised: GenerationDataNoised,
    ) -> None:
        """Replace packed clean tokens with noised tokens."""
        if packed_sequence.vision is not None:
            packed_sequence.vision.tokens = gen_data_noised.xt_tokens_vision
        if packed_sequence.lidar is not None and gen_data_noised.xt_tokens_lidar is not None:
            packed_sequence.lidar.tokens = gen_data_noised.xt_tokens_lidar
        if packed_sequence.radar is not None and gen_data_noised.xt_tokens_radar is not None:
            packed_sequence.radar.tokens = gen_data_noised.xt_tokens_radar
        if packed_sequence.action is not None and gen_data_noised.xt_tokens_action is not None:
            action_all_conditioning = packed_sequence.action.is_fully_conditioned()
            if not action_all_conditioning:
                packed_sequence.action.tokens = gen_data_noised.xt_tokens_action
        if packed_sequence.sound is not None and gen_data_noised.xt_tokens_sound is not None:
            packed_sequence.sound.tokens = gen_data_noised.xt_tokens_sound

    # ------------------------ validation and EMA policy ------------------------

    @torch.no_grad()
    def validation_step(self, data_batch: dict[str, torch.Tensor], iteration: int):
        pass

    def ema_beta(self, iteration: int) -> float:
        """
        Calculate the beta value for EMA update.
        weights = weights * beta + (1 - beta) * new_weights

        Args:
            iteration (int): Current iteration number.

        Returns:
            float: The calculated beta value.
        """
        iteration = iteration + self.config.ema.iteration_shift
        if iteration < 1:
            return 0.0
        return (1 - 1 / (iteration + 1)) ** (self.ema_exp_coefficient + 1)

    _sampler: UniPCSampler | EDMSampler
    _fixed_step_sampler: FixedStepSampler | None

    @property
    def sampler(self) -> UniPCSampler | EDMSampler:
        """Build the common default inference solver on demand, including during training.

        Training construction retains its original initialization and RNG order.
        Each solver call already owns fresh per-seed scheduler state.
        Fixed-step sampling remains an explicit caller choice.
        """
        if not hasattr(self, "_sampler"):
            # Denoising sampler (solver) for inference
            assert self.pipeline.config.rectified_flow_inference_config.scheduler_type in ["unipc", "edm"]
            if self.pipeline.config.rectified_flow_inference_config.scheduler_type == "unipc":
                unipc_sampler_config = UniPCSamplerConfig(
                    num_train_timesteps=self.pipeline.config.rectified_flow_inference_config.num_train_timesteps,
                    shift=self.pipeline.config.rectified_flow_inference_config.shift,
                    use_dynamic_shifting=self.pipeline.config.rectified_flow_inference_config.use_dynamic_shifting,
                    plateau_schedule=getattr(
                        self.pipeline.config.rectified_flow_inference_config, "plateau_schedule", None
                    ),
                )
                self._sampler = UniPCSampler(cfg=unipc_sampler_config, tensor_kwargs=self.pipeline.tensor_kwargs)
            else:
                self._sampler = EDMSampler()
        return self._sampler

    @property
    def fixed_step_sampler(self) -> FixedStepSampler | None:
        """Return the source's separate optional solver for an explicit caller choice."""
        if not hasattr(self, "_fixed_step_sampler"):
            # Fixed-step sampler for distilled models (None for base models)
            if self.pipeline.config.fixed_step_sampler_config is not None:
                cfg = self.pipeline.config.fixed_step_sampler_config
                self._fixed_step_sampler = FixedStepSampler(
                    t_list=list(cfg.t_list),
                    sample_type=cfg.sample_type,
                    num_train_timesteps=float(self.pipeline.config.rectified_flow_inference_config.num_train_timesteps),
                )
            else:
                self._fixed_step_sampler = None
        return self._fixed_step_sampler

    def _prepare_inference_data(
        self,
        data_batch: dict,
        seed: list[int],
        has_negative_prompt: bool = False,
    ) -> tuple[
        list[SequencePlan],
        GenerationDataClean,
        list[list[int]],
        list[list[int]],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        bool,
    ]:
        """
        Prepare all data needed for inference sampling.
        Mirrors training_step's data preparation flow.

        This method:
        1. Builds sequence plans (conditioning information)
        2. Gets data and condition (encodes vision)
        3. Tokenizes text (conditional and unconditional for CFG)
        4. Builds a packed sequence to fetch conditioning masks
        5. Initializes noise with conditioning applied (as lists for variable shapes)
        6. Concatenates action noise with vision noise when the plan has action targets

        Args:
            data_batch: Raw data batch from dataloader.
            seed: Random seed(s) for noise generation.
            has_negative_prompt: If True, use negative prompt for unconditional branch.

        Returns:
            Tuple of:
                - sequence_plans: List of SequencePlan objects
                - gen_data_clean: GenerationDataClean with encoded tokens
                - cond_text_tokens: Conditional text tokens
                - uncond_text_tokens: Unconditional text tokens (for CFG)
                - initial_noise: List of noise tensors (one per sample), each containing
                  flattened vision (and optionally action) noise concatenated
                - condition_reference: List of clean reference tensors flattened
                  in the same order as initial_noise
                - condition_mask: List of masks flattened in the same order as
                  initial_noise, where 1 keeps condition_reference values fixed
                - has_noisy_actions: True when the packed sequence marks action
                  tokens as denoising targets. Determines whether the flattened
                  noise layout is [vision | action | sound] or [vision | sound];
                  callers must thread it to _get_velocity so both sides split the
                  flat state identically.
        """
        (
            sequence_plans,
            gen_data_clean,
            num_items_per_sample,
            cond_text_tokens,
            uncond_text_tokens,
            packed_sequence,
        ) = self.pipeline.prepare_sampling_batch(data_batch, has_negative_prompt)

        # 5. Initialize vision noise with conditioning
        condition_mask_vision = _vision_condition_masks(packed_sequence)
        assert gen_data_clean.x0_tokens_vision is not None, "Vision data required for inference noise"
        n_sample = (
            len(gen_data_clean.x0_tokens_vision)
            if gen_data_clean.num_vision_items_per_sample is None
            else len(gen_data_clean.num_vision_items_per_sample)
        )

        assert len(seed) == n_sample, (
            f"Seed list length {len(seed)} must have the same length as the number of samples {n_sample}"
        )

        # For image2image, num_items_per_sample could be > 1 (multi-vision),
        # so we need to repeat the seed for each vision item.
        seed_dict = {"vision": [], "action": [], "sound": []}
        for sample_idx in range(n_sample):
            num_vision_items = num_items_per_sample[sample_idx] if num_items_per_sample is not None else 1
            seed_dict["vision"].extend([seed[sample_idx]] * num_vision_items)
            seed_dict["action"].append(seed[sample_idx])
            seed_dict["sound"].append(seed[sample_idx])
        if gen_data_clean.action_sample_ids is not None:
            seed_dict["action"] = [seed[index] for index in gen_data_clean.action_sample_ids]
        if gen_data_clean.sound_sample_ids is not None:
            seed_dict["sound"] = [seed[index] for index in gen_data_clean.sound_sample_ids]

        # Generate noise and apply conditioning per vision item (supports variable shapes).
        # Noise and the conditioning blend are kept in fp32 so the sampler accumulates
        # in full precision. x0_token is already fp32 (forced by .float() in
        # get_data_and_condition). The cast to model dtype happens inside velocity_fn.
        noise_vision_list: list[torch.Tensor] = []
        for i, (x0_token, cond_mask) in enumerate(
            zip(gen_data_clean.x0_tokens_vision, condition_mask_vision, strict=True)
        ):
            pure_noise_i = arch_invariant_rand(
                tuple(x0_token.shape),
                self.pipeline.tensor_kwargs_fp32["dtype"],
                self.pipeline.tensor_kwargs_fp32["device"],
                seed_dict["vision"][i],  # Different seed per sample for diversity
            )  # [C,T,H,W]
            noise_i = cond_mask * x0_token + (1.0 - cond_mask) * pure_noise_i  # [C,T,H,W]
            noise_vision_list.append(noise_i)

        # 5b. Initialize LiDAR noise the same way, from its own stream's condition masks.
        noise_lidar_list: list[torch.Tensor] | None = None
        if gen_data_clean.x0_tokens_lidar is not None:
            assert packed_sequence.lidar is not None, "Packed LiDAR data required when the batch carries LiDAR"
            assert isinstance(packed_sequence.lidar.condition_mask, list), "LiDAR condition mask required"
            lidar_counts = gen_data_clean.num_lidar_items_per_sample or [1] * n_sample
            # arch_invariant_rand restarts its RNG on every call. Joint RGB/LiDAR
            # therefore need distinct streams, even when their tensor shapes differ.
            # Derive from sample identity, never batch position or distributed rank;
            # preserve existing RGB noise and standalone LiDAR reproducibility.
            seed_lidar = [
                int(np.random.SeedSequence([seed[sample_idx], _LIDAR_NOISE_DOMAIN_TAG, item_idx]).generate_state(1)[0])
                if sequence_plans[sample_idx].has_vision
                else seed[sample_idx]
                for sample_idx, count in enumerate(lidar_counts)
                for item_idx in range(count)
            ]
            noise_lidar_list = []
            for i, (x0_token, cond_mask) in enumerate(
                zip(gen_data_clean.x0_tokens_lidar, packed_sequence.lidar.condition_mask, strict=True)
            ):
                pure_noise_i = arch_invariant_rand(
                    tuple(x0_token.shape),
                    self.pipeline.tensor_kwargs_fp32["dtype"],
                    self.pipeline.tensor_kwargs_fp32["device"],
                    seed_lidar[i],
                )  # [C,T,H,W]
                noise_lidar_list.append(cond_mask * x0_token + (1.0 - cond_mask) * pure_noise_i)  # [C,T,H,W]

        # 5c. Initialize radar noise the same way, from its own stream's condition masks.
        noise_radar_list: list[torch.Tensor] | None = None
        if gen_data_clean.x0_tokens_radar is not None:
            assert packed_sequence.radar is not None, "Packed radar data required when the batch carries radar"
            assert isinstance(packed_sequence.radar.condition_mask, list), "Radar condition mask required"
            radar_counts = gen_data_clean.num_radar_items_per_sample or [1] * n_sample
            if getattr(self.pipeline.config, "radar_independent_inference_noise", False):
                # Same construction as LiDAR: a stream keyed on sample identity and item, never on batch
                # position or rank; radar-only samples keep their legacy seed.
                seed_radar = [
                    int(
                        np.random.SeedSequence([seed[sample_idx], _RADAR_NOISE_DOMAIN_TAG, item_idx]).generate_state(1)[
                            0
                        ]
                    )
                    if sequence_plans[sample_idx].has_vision
                    else seed[sample_idx]
                    for sample_idx, count in enumerate(radar_counts)
                    for item_idx in range(count)
                ]
            else:
                seed_radar = [seed[sample_idx] for sample_idx, count in enumerate(radar_counts) for _ in range(count)]
            noise_radar_list = []
            for i, (x0_token, cond_mask) in enumerate(
                zip(gen_data_clean.x0_tokens_radar, packed_sequence.radar.condition_mask, strict=True)
            ):
                pure_noise_i = arch_invariant_rand(
                    tuple(x0_token.shape),
                    self.pipeline.tensor_kwargs_fp32["dtype"],
                    self.pipeline.tensor_kwargs_fp32["device"],
                    seed_radar[i],
                )  # [C,T,H,W]
                noise_radar_list.append(cond_mask * x0_token + (1.0 - cond_mask) * pure_noise_i)  # [C,T,H,W]

        # 6. Initialize action noise if action_gen is True
        has_action = self.pipeline.config.action_gen and any(plan.has_action for plan in sequence_plans)
        # Actions are denoising targets only when the packer marked action tokens
        # as noisy/supervised (WAM / inverse dynamics leave predicted steps
        # un-conditioned). Forward-dynamics plans and the temporal-causal packer
        # emit all-conditioning action tokens (actions are pure inputs), so there
        # is nothing to denoise — the network's _decode_action returns dummy zero
        # predictions in that case (same has_noisy_tokens predicate).
        has_noisy_actions = has_action and has_noisy_tokens(packed_sequence.action)
        noise_action_list: list[torch.Tensor] | None = None

        if has_noisy_actions:
            assert gen_data_clean.x0_tokens_action is not None, "Action data required when sequence plan has action"
            # Generate action noise per sample (x0_tokens_action is already dense, no None entries)
            noise_action_list = []
            for i, (x0_action, cond_mask_action) in enumerate(
                zip(gen_data_clean.x0_tokens_action, packed_sequence.action.condition_mask, strict=True)
            ):
                # Mirror the vision branch: keep the action noise and the conditioning blend in fp32
                # so the sampler accumulates in full precision and inference matches the fp32 flow
                # interpolation used in training. The cast to model dtype happens inside velocity_fn
                # (at the action encoder boundary in ``_encode_action``).
                pure_noise_action_i = arch_invariant_rand(
                    tuple(x0_action.shape),
                    self.pipeline.tensor_kwargs_fp32["dtype"],
                    self.pipeline.tensor_kwargs_fp32["device"],
                    seed_dict["action"][i],  # Different seed per sample for diversity
                )  # [T,action_dim]
                cond_mask_action_fp32 = cond_mask_action.to(**self.pipeline.tensor_kwargs_fp32)  # [T,1]
                noise_action_i = (
                    cond_mask_action_fp32 * x0_action.to(**self.pipeline.tensor_kwargs_fp32)
                    + (1.0 - cond_mask_action_fp32) * pure_noise_action_i
                )  # [T,action_dim]
                if gen_data_clean.raw_action_dim is not None and gen_data_clean.raw_action_dim[i] is not None:
                    noise_action_i[:, gen_data_clean.raw_action_dim[i] :] = 0
                if gen_data_clean.action_valid_mask is not None and gen_data_clean.action_valid_mask[i] is not None:
                    valid_mask = gen_data_clean.action_valid_mask[i].to(device=noise_action_i.device)
                    noise_action_i[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=noise_action_i.dtype))
                noise_action_list.append(noise_action_i)

        # 7. Initialize sound noise if sound_gen is True
        has_sound = self.pipeline.config.sound_gen and any(plan.has_sound for plan in sequence_plans)
        noise_sound_list: list[torch.Tensor] | None = None

        if has_sound:
            assert gen_data_clean.x0_tokens_sound is not None, "Sound data required when sequence plan has sound"
            assert packed_sequence.sound is not None, "Packed sound data required when sound_gen is True"
            assert packed_sequence.sound.condition_mask is not None, "Sound condition mask required"
            assert isinstance(packed_sequence.sound.condition_mask, list), (
                "Sound condition mask must be a list of tensors for inference noise"
            )

            noise_sound_list = []
            for i, (x0_sound, cond_mask_sound) in enumerate(
                zip(gen_data_clean.x0_tokens_sound, packed_sequence.sound.condition_mask, strict=True)
            ):
                # Mirror the vision branch: keep the sound noise and the conditioning blend in fp32
                # so the sampler accumulates in full precision and inference matches the fp32 flow
                # interpolation used in training (``_add_noise_to_input`` noises sound in fp32).
                # The cast to model dtype happens inside velocity_fn.
                pure_noise_sound_i = arch_invariant_rand(
                    tuple(x0_sound.shape),
                    self.pipeline.tensor_kwargs_fp32["dtype"],
                    self.pipeline.tensor_kwargs_fp32["device"],
                    seed_dict["sound"][i],  # Different seed per sample for diversity
                )  # [sound_channels,T_sound]
                # cond_mask_sound is (T, 1), x0_sound is (C, T) — transpose mask for broadcasting
                cond_mask_sound_fp32 = cond_mask_sound.T.to(**self.pipeline.tensor_kwargs_fp32)  # [1,T_sound]
                noise_sound_i = (
                    cond_mask_sound_fp32 * x0_sound.to(**self.pipeline.tensor_kwargs_fp32)
                    + (1.0 - cond_mask_sound_fp32) * pure_noise_sound_i
                )  # [sound_channels,T_sound]
                noise_sound_list.append(noise_sound_i)

        # 8. Concatenate vision, LiDAR, radar, action, and sound noise per sample (flattened)
        # Order: [vision | lidar (if present) | radar (if present) | action (if present) |
        # sound (if present)], matching the order the packer lays a sample out in.
        # noise_action_list and noise_sound_list are dense (only modality-having samples),
        # so we use separate indexes.
        initial_noise: list[torch.Tensor] = []
        condition_reference: list[torch.Tensor] = []
        condition_mask: list[torch.Tensor] = []
        idx_vision = 0
        idx_lidar = 0
        idx_radar = 0
        idx_action = 0
        idx_sound = 0

        for i in range(n_sample):
            parts = []
            condition_reference_parts = []
            condition_mask_parts = []

            # Flatten and concatenate all vision items for this sample
            num_vis = num_items_per_sample[i] if num_items_per_sample is not None else 1
            for _ in range(num_vis):
                parts.append(noise_vision_list[idx_vision].reshape(-1))
                x0_vision = gen_data_clean.x0_tokens_vision[idx_vision]  # [C,T,H,W]
                mask_vision = packed_sequence.vision.condition_mask[idx_vision].to(  # [T,1,1]
                    dtype=x0_vision.dtype, device=x0_vision.device
                )
                condition_reference_parts.append(x0_vision.reshape(-1))  # [N_vision]
                condition_mask_parts.append((mask_vision * torch.ones_like(x0_vision)).reshape(-1))  # [N_vision]
                idx_vision += 1

            if noise_lidar_list is not None and sequence_plans[i].has_lidar:
                assert packed_sequence.lidar is not None
                assert gen_data_clean.x0_tokens_lidar is not None
                lidar_counts = gen_data_clean.num_lidar_items_per_sample
                for _ in range(lidar_counts[i] if lidar_counts is not None else 1):
                    parts.append(noise_lidar_list[idx_lidar].reshape(-1))
                    x0_lidar = gen_data_clean.x0_tokens_lidar[idx_lidar]  # [C,T,H,W]
                    mask_lidar = packed_sequence.lidar.condition_mask[idx_lidar].to(  # [T,1,1]
                        dtype=x0_lidar.dtype, device=x0_lidar.device
                    )
                    condition_reference_parts.append(x0_lidar.reshape(-1))  # [N_lidar]
                    condition_mask_parts.append((mask_lidar * torch.ones_like(x0_lidar)).reshape(-1))  # [N_lidar]
                    idx_lidar += 1

            if noise_radar_list is not None and sequence_plans[i].has_radar:
                assert packed_sequence.radar is not None
                assert gen_data_clean.x0_tokens_radar is not None
                radar_counts = gen_data_clean.num_radar_items_per_sample
                for _ in range(radar_counts[i] if radar_counts is not None else 1):
                    parts.append(noise_radar_list[idx_radar].reshape(-1))
                    x0_radar = gen_data_clean.x0_tokens_radar[idx_radar]  # [C,T,H,W]
                    mask_radar = packed_sequence.radar.condition_mask[idx_radar].to(  # [T,1,1]
                        dtype=x0_radar.dtype, device=x0_radar.device
                    )
                    condition_reference_parts.append(x0_radar.reshape(-1))  # [N_radar]
                    condition_mask_parts.append((mask_radar * torch.ones_like(x0_radar)).reshape(-1))  # [N_radar]
                    idx_radar += 1

            if noise_action_list is not None and sequence_plans[i].has_action:
                assert packed_sequence.action is not None
                assert packed_sequence.action.condition_mask is not None
                assert gen_data_clean.x0_tokens_action is not None
                parts.append(noise_action_list[idx_action].reshape(-1))
                x0_action = gen_data_clean.x0_tokens_action[idx_action].to(  # [T,D]
                    dtype=noise_action_list[idx_action].dtype,
                    device=noise_action_list[idx_action].device,
                )
                if gen_data_clean.raw_action_dim is not None and gen_data_clean.raw_action_dim[idx_action] is not None:
                    x0_action = x0_action.clone()  # [T,D]
                    x0_action[:, gen_data_clean.raw_action_dim[idx_action] :] = 0  # [T,D]
                if (
                    gen_data_clean.action_valid_mask is not None
                    and gen_data_clean.action_valid_mask[idx_action] is not None
                ):
                    x0_action = x0_action.clone()  # [T,D]
                    valid_mask = gen_data_clean.action_valid_mask[idx_action].to(device=x0_action.device)
                    x0_action[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=x0_action.dtype))
                mask_action = packed_sequence.action.condition_mask[idx_action].to(  # [T,1]
                    dtype=x0_action.dtype, device=x0_action.device
                )
                condition_reference_parts.append(x0_action.reshape(-1))  # [N_action]
                condition_mask_parts.append((mask_action * torch.ones_like(x0_action)).reshape(-1))  # [N_action]
                idx_action += 1

            if noise_sound_list is not None and sequence_plans[i].has_sound:
                assert packed_sequence.sound is not None
                assert packed_sequence.sound.condition_mask is not None
                assert gen_data_clean.x0_tokens_sound is not None
                parts.append(noise_sound_list[idx_sound].reshape(-1))
                x0_sound = gen_data_clean.x0_tokens_sound[idx_sound].to(  # [C_sound,T_sound]
                    dtype=noise_sound_list[idx_sound].dtype,
                    device=noise_sound_list[idx_sound].device,
                )
                mask_sound = packed_sequence.sound.condition_mask[idx_sound].T.to(  # [1,T_sound]
                    dtype=x0_sound.dtype, device=x0_sound.device
                )
                condition_reference_parts.append(x0_sound.reshape(-1))  # [N_sound]
                condition_mask_parts.append((mask_sound * torch.ones_like(x0_sound)).reshape(-1))  # [N_sound]
                idx_sound += 1

            initial_noise.append(torch.cat(parts, dim=0))  # [N_tokens_flat]
            condition_reference.append(torch.cat(condition_reference_parts, dim=0))  # [N_tokens_flat]
            condition_mask.append(torch.cat(condition_mask_parts, dim=0))  # [N_tokens_flat]

        return (
            sequence_plans,
            gen_data_clean,
            cond_text_tokens,
            uncond_text_tokens,
            initial_noise,
            condition_reference,
            condition_mask,
            has_noisy_actions,
        )

    def _can_reuse_inference_pack_templates(
        self,
        sequence_plans: list[SequencePlan],
        gen_data_clean: GenerationDataClean,
    ) -> bool:
        """Return whether denoising can reuse request-local packed metadata templates."""
        if gen_data_clean.num_vision_items_per_sample is not None:
            return False
        if self.pipeline.config.video_temporal_causal:
            return False
        if self.pipeline.config.sound_gen and any(plan.has_sound for plan in sequence_plans):
            return False
        return True

    def _can_reuse_inference_text_kv(
        self,
        sequence_plans: list[SequencePlan],
        gen_data_clean: GenerationDataClean,
        *,
        reuse_pack_templates: bool,
        has_velocity_postprocess: bool,
    ) -> bool:
        """Return rank-local eligibility for request-local text K/V reuse.

        The caller must MIN-reduce this result over every participating FSDP
        and CFG-parallel group before installing the cache.
        """
        if has_velocity_postprocess or not reuse_pack_templates:
            return False
        # The cache was written for one sample per pack. Larger packs use per-sample text offsets
        # and varlen attention, which are opt-in until they are checked for equal results.
        if (gen_data_clean.batch_size != 1 or len(sequence_plans) != 1) and not (
            self.pipeline.config.inference_text_kv_reuse_multi_sample
        ):
            return False
        # CFG parallelism and FSDP are safe when the caller synchronizes
        # eligibility: caches stay rank-local. CP changes the attention layout
        # and remains excluded pending separate validation.
        if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled:
            return False
        # The ordinary pathway only: "multiview" runs different attention per layer, which this
        # cache has not been validated against, and "three_way" a different pack shape.
        # Cached text attention bypasses the per-token pose transform.
        if getattr(getattr(self.pipeline.config, "camera_pose", None), "method", "none") != "none":
            return False
        if self.pipeline.config.joint_attn_implementation != "two_way":
            return False
        if self.pipeline.config.video_temporal_causal:
            return False
        if self.pipeline.config.sound_gen and any(plan.has_sound for plan in sequence_plans):
            return False
        if gen_data_clean.num_vision_items_per_sample is not None:
            return False
        return True

    def _make_inference_text_kv_cache(self, net: torch.nn.Module | None = None) -> list[UndKVCache]:
        """Create per-layer request-local text K/V caches for one CFG branch."""
        target_net = net or self.pipeline.net
        return make_inference_text_kv_cache(len(target_net.language_model.model.layers))

    @staticmethod
    def _duplicate_gen_data_clean(gd: GenerationDataClean) -> GenerationDataClean:
        """Return a GenerationDataClean with every per-sample field duplicated.

        Used by ``use_batched_cfg`` to feed (cond + uncond) through one forward
        of size 2N instead of two sequential forwards of size N. Field handling
        is generic (driven by the dataclass fields) so it stays correct if
        GenerationDataClean gains/loses fields: ``batch_size`` is doubled,
        scalar flags are copied, per-sample lists are concatenated, and batched
        tensors are duplicated along dim 0. Tensor/list references are reused
        (the forward path is read-only on these fields) so this is O(N) with no
        deep copies.
        """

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
            elif field.name in {"action_sample_ids", "sound_sample_ids"} and val is not None:
                kwargs[field.name] = val + [index + gd.batch_size for index in val]
            else:
                kwargs[field.name] = _dup(val)
        return GenerationDataClean(**kwargs)

    def _run_classifier_free_guidance(
        self,
        cond_tokens: list[list[int]],
        uncond_tokens: list[list[int]],
        skip_text_tokens_for_cfg: bool,
        single_velocity_fn: Callable[[list[list[int]], bool], list[torch.Tensor]],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Run classifier-free guidance, optionally in parallel via CFG parallelism.

        Args:
            cond_tokens: Tokenized text for the conditional branch.
            uncond_tokens: Tokenized text for the unconditional branch.
            skip_text_tokens_for_cfg: If True, skip text tokens in the
                unconditional branch.
            single_velocity_fn: Computes velocity for a given set of tokens.
                Accepts ``(tokens, skip_text_tokens)`` and returns a list of
                velocity tensors (one per sample).

        Returns:
            A tuple ``(cond_v, uncond_v)`` where each element is a list of
            velocity tensors (one per sample).
        """
        if self.pipeline.parallel_dims is None or not self.pipeline.parallel_dims.cfgp_enabled:
            return (
                single_velocity_fn(cond_tokens, False),
                single_velocity_fn(uncond_tokens, skip_text_tokens_for_cfg),
            )

        cfgp_rank = self.pipeline.parallel_dims.cfgp_rank
        cfgp_size = self.pipeline.parallel_dims.cfgp_size
        cfgp_group = self.pipeline.parallel_dims.cfgp_mesh.get_group()
        cfgp_peer = (cfgp_rank + 1) % cfgp_size

        if cfgp_rank == 0:
            v_list = single_velocity_fn(cond_tokens, False)
        else:
            v_list = single_velocity_fn(uncond_tokens, skip_text_tokens_for_cfg)

        other_v_list = [torch.empty_like(v_i) for v_i in v_list]

        ops: list[dist.P2POp] = []
        for v_i, other_v_i in zip(v_list, other_v_list):
            ops.append(dist.P2POp(op=dist.isend, tensor=v_i, group_peer=cfgp_peer, group=cfgp_group))
            ops.append(dist.P2POp(op=dist.irecv, tensor=other_v_i, group_peer=cfgp_peer, group=cfgp_group))

        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()

        if cfgp_rank == 0:
            return v_list, other_v_list
        else:
            return other_v_list, v_list

    def _resolve_action_vision_shift(self, data_batch: dict, gen_data_clean: GenerationDataClean) -> float:
        """Resolve one shared vision shift from the training configuration."""
        rf_config = self.pipeline.config.rectified_flow_training_config
        shift_image = getattr(rf_config, "shift_image", None)
        vision_shift_config = (
            shift_image if gen_data_clean.is_image_batch and shift_image is not None else rf_config.shift
        )
        if isinstance(vision_shift_config, (int, float)):
            return float(vision_shift_config)

        image_sizes = data_batch["image_size"]
        sizes = (
            image_sizes.reshape(-1, 4)
            if isinstance(image_sizes, torch.Tensor)
            else torch.cat([size.reshape(-1, 4) for size in image_sizes])
        )
        resolutions = {get_vision_data_resolution((int(size[0]), int(size[1]))) for size in sizes}
        shifts = {float(vision_shift_config[resolution]) for resolution in resolutions}
        if len(shifts) != 1:
            raise ValueError("Independent inference batches must share a vision shift")
        return shifts.pop()

    def _action_inference_vision_lengths(
        self,
        gen_data_clean: GenerationDataClean,
        sequence_plans: list[SequencePlan],
        initial_noise: list[torch.Tensor],
        has_noisy_actions: bool,
    ) -> list[int]:
        """Validate RGB/action packing and count vision elements for each sample."""
        if (
            not has_noisy_actions
            or gen_data_clean.x0_tokens_lidar is not None
            or gen_data_clean.x0_tokens_radar is not None
            or gen_data_clean.x0_tokens_sound is not None
            or not all(plan.has_action for plan in sequence_plans)
        ):
            raise ValueError("Independent action inference requires an RGB/action layout for every sample")
        if not gen_data_clean.x0_tokens_vision or gen_data_clean.x0_tokens_action is None:
            raise ValueError("Independent action inference requires RGB and action components")
        vision_counts = gen_data_clean.num_vision_items_per_sample or [1] * len(initial_noise)
        if (
            len(vision_counts) != len(initial_noise)
            or len(gen_data_clean.x0_tokens_action) != len(initial_noise)
            or sum(vision_counts) != len(gen_data_clean.x0_tokens_vision)
        ):
            raise ValueError("Independent inference vision layout differs from sample metadata")
        vision_lengths: list[int] = []
        vision_offset = 0
        for sample_index, count in enumerate(vision_counts):
            vision_length = sum(
                item.numel() for item in gen_data_clean.x0_tokens_vision[vision_offset : vision_offset + count]
            )
            vision_offset += count
            if (
                initial_noise[sample_index].numel()
                != vision_length + gen_data_clean.x0_tokens_action[sample_index].numel()
            ):
                raise ValueError("Independent inference requires flat [vision | action] samples")
            vision_lengths.append(vision_length)
        return vision_lengths

    def _action_inference_schedule(
        self,
        *,
        data_batch: dict,
        gen_data_clean: GenerationDataClean,
        sequence_plans: list[SequencePlan],
        initial_noise: list[torch.Tensor],
        has_noisy_actions: bool,
        shift: float,
        explicit_vision_shift: bool,
        action_shift: float | None,
        scheduler_type: str,
        sampler: Any,
        velocity_postprocess: Any,
    ) -> tuple[float, ComponentSchedule | None]:
        """Resolve the opt-in RGB/action schedule without changing legacy callers."""
        shift, action_shift = _resolve_modality_shifts(
            self.pipeline.config.rectified_flow_training_config,
            shift=shift,
            explicit_vision_shift=explicit_vision_shift,
            has_vision=bool(gen_data_clean.x0_tokens_vision),
            has_noisy_actions=has_noisy_actions,
            action_shift=action_shift,
            uses_unipc=scheduler_type == "unipc" and isinstance(sampler, UniPCSampler),
            has_velocity_postprocess=velocity_postprocess is not None,
            resolve_vision_shift=lambda: self._resolve_action_vision_shift(data_batch, gen_data_clean),
        )
        schedule: ComponentSchedule | None = None
        if action_shift is not None:
            vision_lengths = self._action_inference_vision_lengths(
                gen_data_clean, sequence_plans, initial_noise, has_noisy_actions
            )
            schedule = ComponentSchedule(
                shifts=(shift, float(action_shift)),
                lengths=[
                    (length, noise.numel() - length)
                    for length, noise in zip(vision_lengths, initial_noise, strict=True)
                ],
            )
            log.info(f"Using modality schedules: vision_shift={shift}, action_shift={action_shift}")
        return shift, schedule

    @staticmethod
    def _radar_inference_component_lengths(
        gen_data_clean: GenerationDataClean,
        sequence_plans: list[SequencePlan],
        initial_noise: list[torch.Tensor],
    ) -> list[tuple[int, int, int]]:
        """Per-sample ``(before, radar, after)`` element counts of the flat sampler state.

        Mirrors the ``[vision | lidar | radar | action | sound]`` layout ``_prepare_inference_data``
        flattens each sample into; the sizes come from the same clean-token tensors.
        """
        vision_counts = gen_data_clean.num_vision_items_per_sample
        lidar_counts = gen_data_clean.num_lidar_items_per_sample
        radar_counts = gen_data_clean.num_radar_items_per_sample
        idx_vision = idx_lidar = idx_radar = 0
        lengths: list[tuple[int, int, int]] = []
        for i, plan in enumerate(sequence_plans):
            before = 0
            for _ in range(vision_counts[i] if vision_counts is not None else 1):
                before += gen_data_clean.x0_tokens_vision[idx_vision].numel()
                idx_vision += 1
            if gen_data_clean.x0_tokens_lidar is not None and plan.has_lidar:
                for _ in range(lidar_counts[i] if lidar_counts is not None else 1):
                    before += gen_data_clean.x0_tokens_lidar[idx_lidar].numel()
                    idx_lidar += 1
            radar = 0
            if gen_data_clean.x0_tokens_radar is not None and plan.has_radar:
                for _ in range(radar_counts[i] if radar_counts is not None else 1):
                    radar += gen_data_clean.x0_tokens_radar[idx_radar].numel()
                    idx_radar += 1
            total = initial_noise[i].numel()
            if before + radar > total:
                raise ValueError(f"Sample {i}: radar entries end at {before + radar}, past the flat state's {total}")
            lengths.append((before, radar, total - before - radar))
        return lengths

    def _radar_inference_schedule(
        self,
        *,
        gen_data_clean: GenerationDataClean,
        sequence_plans: list[SequencePlan],
        initial_noise: list[torch.Tensor],
        shift: float,
        radar_shift: float,
        num_steps: int,
        scheduler_type: str,
        sampler: Any,
        velocity_postprocess: Any,
    ) -> tuple[ComponentSchedule, tuple[str, ...]]:
        """Put each sample's radar entries on their own UniPC grid (``radar_shift``); the rest keep ``shift``.

        Returns the component schedule and each component's role (``"main"`` or ``"radar"``).
        Components that are empty in every sample are dropped; the layout must agree across samples.
        """
        if not math.isfinite(radar_shift) or radar_shift <= 0:
            raise ValueError(f"Radar sampling shift must be positive and finite, got {radar_shift}")
        if scheduler_type != "unipc" or not isinstance(sampler, UniPCSampler):
            raise ValueError("Independent radar inference requires UniPC")
        if velocity_postprocess is not None:
            raise ValueError("Independent radar inference does not support velocity postprocessing")
        if gen_data_clean.x0_tokens_radar is None or not any(plan.has_radar for plan in sequence_plans):
            raise ValueError("Independent radar inference requires radar in the batch")
        lengths = self._radar_inference_component_lengths(gen_data_clean, sequence_plans, initial_noise)
        keep = [k for k in range(3) if any(sample[k] > 0 for sample in lengths)]  # nonempty in some sample
        if any(sample[k] == 0 for sample in lengths for k in keep) or 1 not in keep:
            raise ValueError("Independent radar inference requires the same camera / radar layout in every sample")
        roles = tuple(("main", "radar", "main")[k] for k in keep)
        schedule = ComponentSchedule(
            shifts=tuple(float(radar_shift) if role == "radar" else float(shift) for role in roles),
            lengths=[tuple(sample[k] for k in keep) for sample in lengths],
        )
        grid_main, grid_radar = component_timestep_grids(
            sampler.cfg, (float(shift), float(radar_shift)), num_steps, torch.device("cpu")
        )  # [num_steps] each
        log.info(
            f"Radar on its own UniPC grid: radar_shift={radar_shift} (vision shift={shift}, {num_steps} steps); "
            f"vision timesteps {[round(float(t), 1) for t in grid_main]}; "
            f"radar timesteps {[round(float(t), 1) for t in grid_radar]}"
        )
        return schedule, roles

    @torch.no_grad()
    def generate_samples_from_batch(
        self,
        data_batch: Dict,
        net: torch.nn.Module | None = None,
        sampler: Any | None = None,
        guidance: float = 1.5,
        guidance_interval: Optional[list[float]] = None,
        velocity_postprocess_builder: Optional[
            Callable[
                ...,
                Optional[Callable[[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float], list[torch.Tensor]]],
            ]
        ] = None,
        seed: list[int] | int = 1,
        n_sample: int | None = None,
        has_negative_prompt: bool = False,
        num_steps: int = 35,
        shift: float | None = None,
        action_shift: float | None = None,
        radar_shift: float | None = None,
        sigma_max: float = 80.0,
        skip_text_tokens_for_cfg: bool = False,
        normalize_cfg: bool = False,
        use_batched_cfg: bool = False,
        upsample_task: str | None = None,
        upsample_max_new_tokens: int = 2048,
        upsample_temperature: float | None = 0.7,
        upsample_top_k: int | None = 20,
        upsample_top_p: float | None = 0.8,
        upsample_repetition_penalty: float = 1.0,
        upsample_presence_penalty: float = 0.0,
        upsample_seed: int | None = None,
        **kwargs,
    ) -> dict[str, list[torch.Tensor]]:
        """
        Generate samples from the batch. Based on given batch, it will automatically
        determine whether to generate image or video samples.

        This method follows the same structure as training_step:
        1. Build sequence plans
        2. Get data and condition (encode vision)
        3. Initialize noise with conditioning (as lists for variable shapes)
        4. Run sampling loop with velocity function
        5. Return latents as lists (supports variable shapes)

        If ``upsample_task`` is not ``None``, the conditional captions are
        upsampled with the corresponding canonical task (``"t2i"``, ``"t2v"``,
        or ``"i2v"``) before sample generation.

        Args:
            data_batch (dict): Raw data batch from the dataloader.
            guidance (float): Classifier-free guidance weight.
            guidance_interval (list[float] | None): Optional timestep interval to apply guidance.
                For the timesteps (ranging between 0-1000) that fall between the interval, we perform CFG, otherwise, we skip the unconditional generation.
            seed (list[int] | int): Random seeds for noise generation. For all new use-cases,
                we use a list of seeds, one for each sample. The length of the list must match
                the number of samples. Legacy use-cases use a single integer seed which is
                incremented by 1 for each sample. But this is not supported anymore, and will
                raise an error if used.
            n_sample (int | None): Number of samples to generate; defaults to batch size.
            has_negative_prompt (bool): If True, use negative prompt for unconditional branch.
            num_steps (int): Number of sampling steps for the diffusion process.
            shift (float | None): Explicit sampler shift. With shift_lidar configured, None uses
                the LiDAR or RGB-resolution training shift; otherwise it retains the legacy value 5.
            radar_shift (float | None): Radar's own UniPC sampling shift. None uses
                ``rectified_flow_inference_config.shift_radar`` (except when a velocity postprocess such as
                control guidance is active, which keeps the shared grid); when both are None (the default)
                radar stays on the shared grid exactly as before. An explicit value together with a velocity
                postprocess raises. Set, the radar entries of every
                sample step on the same base steps warped by this shift, and the radar tokens are
                time-embedded on that grid; everything else keeps ``shift``.
            sigma_max (float): Maximum sigma for the EDM sampler.
            skip_text_tokens_for_cfg (bool): If True, skip text tokens in unconditional branch.
            normalize_cfg (bool): If True, normalize the CFG output.
            use_batched_cfg (bool): If True, run cond + uncond as one batched forward of
                size 2N (mutually exclusive with cfg-parallel). Opt-in; default False
                keeps this API conservative for saturated or memory-constrained workloads.
                ``OmniInference`` explicitly passes the configured
                ``SetupOverrides.use_batched_cfg`` policy.
                Reuses a doubled pack template and a shared text K/V cache when eligible.
            upsample_task (str | None): Canonical V4.2 task resolved by the
                inference caller. ``None`` disables native prompt upsampling.
                Otherwise, the conditional captions in
                ``data_batch[self.input_caption_key]`` are expanded via
                :meth:`upsample_captions` (which drives the reasoner tower's
                autoregressive loop) BEFORE downstream tokenization, so all
                subsequent code paths — cond/uncond build, sequence plans,
                velocity_fn, CFG — operate on the upsampled prompts uniformly.
                When ``upsample_task`` is ``"i2v"``, the
                anchor (first) raw frame of each sample's video — extracted
                from ``data_batch[self.input_video_key]`` via
                :meth:`_extract_upsample_conditioning_images` — is also
                forwarded to the upsampler's Qwen3-VL multimodal chat
                template so the rewritten caption is grounded in the
                actual conditioning frame, not just the original caption
                text.  The unconditional captions are NOT upsampled
                (negative prompts and empty strings pass through as-is).
            upsample_max_new_tokens (int): Maximum tokens generated per
                caption during upsampling.  Defaults to 2048.
            upsample_temperature, upsample_top_k, upsample_top_p: Native
                reasoner prompt upsampling sampling controls.
            upsample_repetition_penalty (float): CTRL/HF-style
                multiplicative logit penalty on tokens already seen
                in each caption's history.  ``>1.0`` discourages
                verbatim repetition, ``<1.0`` encourages it, ``1.0``
                (default) is identity and adds zero overhead.
            upsample_presence_penalty (float): OpenAI-style additive
                logit penalty (binary presence, not frequency) on
                tokens already seen.  ``>0`` discourages reuse,
                ``<0`` encourages it, ``0.0`` (default) is identity.
            upsample_seed (int | None): Optional integer seed for the
                native prompt upsampler's sampling RNG.  Forwarded to
                :meth:`upsample_captions` and through to
                :func:`unified_mot._impl_generate_reasoner_text`, which
                seeds a fresh device-local ``torch.Generator`` once and
                threads it into every ``torch.multinomial`` draw.
                ``None`` (default) uses the device's default RNG and is
                bit-identical to the pre-seed behavior.  Greedy
                upsampling (``upsample_temperature`` 0) never reads the
                generator, so the value has no effect in that case.
                NOTE: distinct from the per-sample ``seed`` argument
                above, which seeds the diffusion noise.

        Returns:
            Dict with keys:
                - "vision": List of vision latent tensors (one per sample, variable shapes)
                - "action": List of external-space action tensors
                  (only present when the packed sequence marks action tokens as
                  denoising targets, i.e. Policy / WAM / inverse dynamics. Plans whose
                  actions are pure conditioning — forward dynamics, temporal-causal
                  action conditioning — generate no actions and return no key)

        Raises:
            ValueError: If the number of samples does not match the number of noise tensors or seeds.
            ValueError: If the seed is a single integer. This is not supported anymore: `seed` must be
                a list of integers, one for each sample.
        """
        diffusion_cache = getattr(self, "_diffusion_cache", None)
        generation_scope = (
            diffusion_cache.generation(
                _resolve_generation_num_steps(self, {"num_steps": num_steps, "sampler": sampler or self.sampler})
            )
            if diffusion_cache is not None
            else nullcontext()
        )
        with generation_scope:
            explicit_vision_shift = shift is not None
            if shift is None:
                shift = 5.0
                rf_config = getattr(self.pipeline.config, "rectified_flow_training_config", None)
                if getattr(rf_config, "shift_lidar", None) is not None:
                    if not self.pipeline._has_vision_stream(data_batch):
                        shift = float(rf_config.shift_lidar)
                    elif isinstance(rf_config.shift, int):
                        shift = float(rf_config.shift)
                    else:
                        size = data_batch["image_size"][-1].reshape(-1, 4)[0]  # [4]
                        resolution = get_vision_data_resolution((int(size[0]), int(size[1])))
                        shift = float(rf_config.shift[resolution])

            if isinstance(seed, int):
                raise ValueError(
                    "Single integer seed is not supported anymore: `seed` must be a list of integers, one for each sample."
                )
            assert isinstance(seed, list)

            if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled:
                seed = _broadcast_seed(
                    seed, self.pipeline.parallel_dims.cp_mesh.get_group(), self.pipeline.parallel_dims.cp_rank
                )

            if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cfgp_enabled:
                seed = _broadcast_seed(
                    seed, self.pipeline.parallel_dims.cfgp_mesh.get_group(), self.pipeline.parallel_dims.cfgp_rank
                )

            # Optional reasoner-tower prompt upsampling.  See
            # :meth:`_maybe_apply_prompt_upsampling` for the full per-task
            # contract (task inference, image conditioning for i2v, V4.2
            # template specs, FSDP-safe caption broadcast).  Returns a
            # fresh ``data_batch`` (caller's dict is never mutated) with
            # ``self.input_caption_key`` overwritten by the upsampled
            # captions; returns the input unchanged when ``upsample_task=None``.
            data_batch = _maybe_apply_prompt_upsampling(
                self.pipeline,
                data_batch,
                upsample_task=upsample_task,
                upsample_max_new_tokens=upsample_max_new_tokens,
                upsample_temperature=upsample_temperature,
                upsample_top_k=upsample_top_k,
                upsample_top_p=upsample_top_p,
                upsample_repetition_penalty=upsample_repetition_penalty,
                upsample_presence_penalty=upsample_presence_penalty,
                upsample_seed=upsample_seed,
            )

            # Prepare all data (initial noise as list of flattened tensors per sample)
            (
                sequence_plans,
                gen_data_clean,
                cond_tokens,
                uncond_tokens,
                initial_noise,
                condition_reference,
                condition_mask,
                has_noisy_actions,
            ) = self._prepare_inference_data(data_batch, seed, has_negative_prompt)

            if n_sample is not None:
                assert n_sample == len(initial_noise), (
                    f"Number of samples {n_sample} must match number of noise tensors {len(initial_noise)}"
                )
            else:
                n_sample = len(initial_noise)

            assert n_sample == len(seed), f"Number of samples {n_sample} must match number of seeds {len(seed)}"

            # Batched CFG: pre-compute the doubled (cond + uncond) context
            # once so velocity_fn can run both guidance branches as a single forward
            # of size 2N instead of two sequential forwards of size N. The forward
            # path is read-only on these fields, so tensor refs are reused (no copy).
            if use_batched_cfg:
                cfgp_on = self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cfgp_enabled
                if cfgp_on:
                    log.warning("CFG parallelism takes precedence over batched CFG; disabling batched CFG.")
                    use_batched_cfg = False
            if use_batched_cfg:
                sequence_plans_doubled = list(sequence_plans) + list(sequence_plans)
                gen_data_clean_doubled = self._duplicate_gen_data_clean(gen_data_clean)
            else:
                sequence_plans_doubled = None
                gen_data_clean_doubled = None

            # Optional per-step velocity postprocess hook. Built once via a builder
            # that receives the prepared inference state. The returned callable (if
            # any) is invoked after the conditional forward on every step and can
            # modify the conditional velocity (e.g. inject control-CFG, attention
            # weighting, etc.). It also receives the text guidance scale active for
            # that step so independently composed guidance is not multiplied twice.
            # The model itself stays agnostic of what the hook does — all
            # transfer/edit-specific logic lives in the caller.
            velocity_postprocess: Optional[
                Callable[[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float], list[torch.Tensor]]
            ] = None
            if velocity_postprocess_builder is not None:
                velocity_postprocess = velocity_postprocess_builder(
                    model=self.pipeline,
                    net=net,
                    cond_tokens=cond_tokens,
                    sequence_plans=sequence_plans,
                    gen_data_clean=gen_data_clean,
                )

            # In throughput-preset inference, each FSDP rank can hold a different
            # sample. Resolve the shard group before selecting the fast path so a
            # rank-local postprocess/packing difference cannot make peers issue a
            # different number of model forwards and deadlock collectives.
            if (
                self.pipeline.parallel_dims is not None
                and self.pipeline.parallel_dims.dp_shard_mesh is not None
                and torch.distributed.is_initialized()
                and self.pipeline.parallel_dims.dp_shard_mesh.size() > 1
            ):
                _dp_shard_group = self.pipeline.parallel_dims.dp_shard_mesh.get_group()
                _align_device = self.pipeline.tensor_kwargs["device"]
            else:
                _dp_shard_group = None
                _align_device = None

            if (
                self.pipeline.parallel_dims is not None
                and self.pipeline.parallel_dims.cfgp_enabled
                and self.pipeline.parallel_dims.cfgp_mesh is not None
                and torch.distributed.is_initialized()
                and self.pipeline.parallel_dims.cfgp_mesh.size() > 1
            ):
                _cfgp_group = self.pipeline.parallel_dims.cfgp_mesh.get_group()
                _align_device = self.pipeline.tensor_kwargs["device"]
            else:
                _cfgp_group = None

            # With EP, every rank's forwards depend on every other's: the MoE mesh
            # (expert FSDP x EP) spans the job, EP groups (its rows) exchange tokens and
            # expert-FSDP groups (its columns) gather expert weights, so rows and columns
            # connect all ranks. Agreeing over each group in turn is not enough where they
            # overlap without nesting (e.g. dp_shard 3, ep 4) or where only expert FSDP
            # links two ranks, so the schedule is agreed over every rank at once.
            if (
                self.pipeline.parallel_dims is not None
                and self.pipeline.parallel_dims.ep_enabled
                and torch.distributed.is_initialized()
            ):
                _moe_group = torch.distributed.group.WORLD
                _align_device = self.pipeline.tensor_kwargs["device"]
            else:
                _moe_group = None

            # Static eligibility for the fused cond+uncond fast path (velocity_fn also
            # requires ``_any_needs_guidance_path`` per step). Keep pack / text-KV alloc in
            # sync with this predicate so we do not build unused 2N resources.
            batched_cfg_fast_path = _all_group_ranks_allow(
                use_batched_cfg and velocity_postprocess is None and not skip_text_tokens_for_cfg,
                _dp_shard_group,
                _align_device,
            )
            batched_cfg_fast_path = _all_group_ranks_allow(batched_cfg_fast_path, _moe_group, _align_device)

            reuse_pack_templates = self._can_reuse_inference_pack_templates(sequence_plans, gen_data_clean)
            cond_packed_sequence_template: PackedSequence | None = None
            uncond_packed_sequence_template: PackedSequence | None = None
            batched_packed_sequence_template: PackedSequence | None = None
            if reuse_pack_templates:
                include_end_of_generation_token = self.pipeline._derive_include_end_of_generation_token()
                zero_timesteps = torch.zeros((gen_data_clean.batch_size,), dtype=torch.float32)  # [B]
                cond_packed_sequence_template = self.pipeline.pack_input_sequence(
                    sequence_plans,
                    cond_tokens,
                    gen_data_clean,
                    zero_timesteps,
                    include_end_of_generation_token=include_end_of_generation_token,
                    skip_text_tokens=False,
                )
                cond_packed_sequence_template.to_cuda()
                if not batched_cfg_fast_path and (guidance != 1.0 or velocity_postprocess is not None):
                    uncond_packed_sequence_template = self.pipeline.pack_input_sequence(
                        sequence_plans,
                        uncond_tokens,
                        gen_data_clean,
                        zero_timesteps,
                        include_end_of_generation_token=include_end_of_generation_token,
                        skip_text_tokens=skip_text_tokens_for_cfg,
                    )
                    uncond_packed_sequence_template.to_cuda()

            if (
                reuse_pack_templates
                and batched_cfg_fast_path
                and sequence_plans_doubled is not None
                and gen_data_clean_doubled is not None
            ):
                zero_timesteps_doubled = torch.zeros((gen_data_clean_doubled.batch_size,), dtype=torch.float32)  # [2B]
                batched_packed_sequence_template = self.pipeline.pack_input_sequence(
                    sequence_plans_doubled,
                    list(cond_tokens) + list(uncond_tokens),
                    gen_data_clean_doubled,
                    zero_timesteps_doubled,
                    include_end_of_generation_token=include_end_of_generation_token,
                    skip_text_tokens=False,
                )
                batched_packed_sequence_template.to_cuda()

            # Create a velocity function for a single sample (for use with self.sampler).
            # FSDP collective-sequence alignment (throughput-preset inference).
            #
            # In throughput-preset inference each rank holds a different sample,
            # and different samples can diverge on (a) whether text CFG or a
            # velocity postprocess hook requires additional forwards, (b) whether
            # the fused batched path is locally eligible, and (c) ``num_steps``.
            # Any divergence makes the FSDP allgather sequence misalign across
            # ranks, deadlocking NCCL at the 30-min watchdog timeout.
            #
            # With EP, every rank needs the same alignment: MoE dispatch and combine
            # run over EP groups, expert weights are gathered over expert-FSDP groups,
            # and together these connect every rank (see ``_moe_group``). Each alignment
            # below reduces over the shard group, then, with EP, over every rank.
            #
            # We align in three places:
            #   1. Before velocity_fn: MIN-reduce fused-path eligibility so every
            #      rank agrees on batched versus sequential CFG.
            #   2. Inside velocity_fn (per call): all_gather text-CFG flags and
            #      postprocess counts to detect any guidance need and reject mismatched counts;
            #      every rank then performs the same forward sequence.
            #      Ranks whose local decision was "no CFG" return
            #      ``cond_v`` directly — bit-identical to the original no-CFG path.
            #   3. Around the sampler call: all_reduce the local num_steps;
            #      ranks with local < max issue a dummy sampler call with the
            #      remaining steps to pad the FSDP allgather stream. The
            #      dummy call's output is discarded; ``latents`` is never
            #      re-bound.
            #
            # Guidance-path alignment is scoped to the FSDP shard group (the only
            # process group whose model-forward sequence is at risk). Text-KV
            # eligibility must additionally agree across CFG-parallel peers before
            # either peer installs the request-local attention dispatch, and across
            # EP peers: a cached rank skips the understanding tower's MoE layers, so
            # their EP dispatch and combine too, and an EP group can span several
            # shard groups (e.g. dp_shard 2, ep 4). With EP this agrees over every
            # rank (``_moe_group``), since agreeing over each group in turn can leave
            # peers that share only some groups disagreeing. Expert FSDP is unaffected:
            # the experts are gathered with their block whether or not that tower runs.
            reuse_text_kv = self._can_reuse_inference_text_kv(
                sequence_plans,
                gen_data_clean,
                reuse_pack_templates=reuse_pack_templates,
                has_velocity_postprocess=velocity_postprocess is not None,
            )
            reuse_text_kv = _all_group_ranks_allow(
                reuse_text_kv,
                _dp_shard_group,
                _align_device,
            )
            reuse_text_kv = _all_group_ranks_allow(
                reuse_text_kv,
                _cfgp_group,
                _align_device,
            )
            reuse_text_kv = _all_group_ranks_allow(
                reuse_text_kv,
                _moe_group,
                _align_device,
            )
            prefill_text_kv = getattr(self.pipeline, "_prefill_text_kv", False)
            if prefill_text_kv:
                if not reuse_text_kv or _dp_shard_group is not None or _cfgp_group is not None:
                    raise ValueError("Text K/V prefill requires single-GPU two-way text-KV eligible inference")
                if self.pipeline.config.compile.use_cuda_graphs:
                    raise ValueError("Text K/V prefill requires CUDA graphs to be disabled")
            cond_text_kv_cache: list[UndKVCache] | None = None
            uncond_text_kv_cache: list[UndKVCache] | None = None
            batched_text_kv_cache: list[UndKVCache] | None = None
            # Request-scoped: install only for this generate call and restore afterward so we
            # never permanently shadow another dispatch_attention_fn on the model.
            previous_attention_dispatch = None
            diffusion_cache = getattr(self, "_diffusion_cache", None)
            cache_step_index: int | None = None
            try:
                if reuse_text_kv:
                    target_net = net or self.pipeline.net
                    if target_net is None:
                        raise RuntimeError(
                            "Cannot install memory-aware attention dispatch: net is None "
                            "(pass net= or ensure self.pipeline.net is built)."
                        )
                    previous_attention_dispatch = install_inference_memory_attention_dispatch(target_net)
                    # Cond cache covers no-CFG steps. When the fused path is eligible,
                    # CFG steps use ``batched_text_kv_cache`` only — skip allocating the
                    # unused uncond stack. Otherwise keep the sequential cond+uncond pair.
                    cond_text_kv_cache = self._make_inference_text_kv_cache(target_net)
                    if batched_cfg_fast_path:
                        # Shared und K/V for the fused cond+uncond (B=2) pack.
                        # Prepared with all CFG branches when prefill is enabled;
                        # otherwise filled by the first batched forward.
                        batched_text_kv_cache = self._make_inference_text_kv_cache(target_net)
                    elif guidance != 1.0 or velocity_postprocess_builder is not None:
                        uncond_text_kv_cache = self._make_inference_text_kv_cache(target_net)

                prepare_text_kv = (
                    InferenceTextKVPrefill(
                        target_net,
                        [
                            (cond_packed_sequence_template, cond_text_kv_cache),
                            (uncond_packed_sequence_template, uncond_text_kv_cache),
                            (batched_packed_sequence_template, batched_text_kv_cache),
                        ],
                        self.pipeline._component_offloader.activate,
                    )
                    if prefill_text_kv
                    else None
                )

                def velocity_fn(
                    noise_x: list[torch.Tensor],
                    timestep: torch.Tensor,
                    action_timestep: torch.Tensor | None = None,
                    radar_timestep: torch.Tensor | None = None,
                ) -> list[torch.Tensor]:
                    # len(noise_x) == B, noise_x[i] is shape (D)
                    # timestep is shape (B, 1)
                    torch.compiler.cudagraph_mark_step_begin()

                    assert timestep.ndim == 2, f"timestep must be 2D, got {timestep.shape}"
                    assert timestep.shape == (1, 1), f"timestep must be (1, 1), got {timestep.shape}"

                    # Expand timestep to (B, 1)
                    timestep = timestep.repeat(len(noise_x), 1)  # [B,1]
                    if action_timestep is not None:
                        action_timestep = action_timestep.repeat(len(noise_x), 1)  # [B,1]
                    if radar_timestep is not None:
                        radar_timestep = radar_timestep.repeat(len(noise_x), 1)  # [B,1]

                    def _single_velocity_fn(tokens: list[list[int]], skip_text_tokens: bool) -> list[torch.Tensor]:
                        nonlocal uncond_text_kv_cache
                        packed_sequence_template = None
                        text_kv_cache: list[UndKVCache] | None = None
                        if reuse_pack_templates:
                            if tokens is cond_tokens and not skip_text_tokens:
                                packed_sequence_template = cond_packed_sequence_template
                                text_kv_cache = cond_text_kv_cache
                            elif tokens is uncond_tokens and skip_text_tokens == skip_text_tokens_for_cfg:
                                packed_sequence_template = uncond_packed_sequence_template
                                if reuse_text_kv and uncond_text_kv_cache is None:
                                    uncond_text_kv_cache = self._make_inference_text_kv_cache(net)
                                text_kv_cache = uncond_text_kv_cache
                        memory: MemoryState | None = (
                            InferenceTextKVMemoryState(text_kv_cache, prepare=prepare_text_kv)
                            if text_kv_cache is not None
                            else None
                        )
                        return self.pipeline._get_velocity(
                            net=net,
                            noise_x=noise_x,
                            timestep=timestep,
                            action_timestep=action_timestep,
                            radar_timestep=radar_timestep,
                            text_tokens=tokens,
                            sequence_plans=sequence_plans,
                            gen_data_clean=gen_data_clean,
                            skip_text_tokens=skip_text_tokens,
                            packed_sequence_template=packed_sequence_template,
                            memory=memory,
                            has_noisy_actions=has_noisy_actions,
                        )

                    needs_text_cfg = guidance != 1.0
                    if needs_text_cfg and guidance_interval is not None:
                        assert len(guidance_interval) == 2, (
                            f"guidance_interval must be [lo, hi], got {guidance_interval}"
                        )
                        t_lo, t_hi = guidance_interval
                        needs_text_cfg = t_lo < timestep[0].item() < t_hi

                    # FSDP alignment: if ANY rank in the shard group needs a second
                    # forward for text CFG, every rank
                    # must issue two sequential forwards (or one globally eligible
                    # batched forward) so the allgather sequence stays aligned.
                    # Postprocessors declare extra branches; the sampler owns cache bookkeeping.
                    cfg_branches: tuple[str, ...] = ()
                    if isinstance(velocity_postprocess, VelocityPostprocess):
                        cfg_branches = velocity_postprocess.cfg_branches(timestep)
                    _any_needs_guidance_path = _any_dp_shard_rank_needs_guidance_path(
                        needs_text_cfg,
                        _dp_shard_group,
                        _align_device,
                        num_postprocess_forwards=len(cfg_branches),
                    )
                    _any_needs_guidance_path = _any_dp_shard_rank_needs_guidance_path(
                        _any_needs_guidance_path,
                        _moe_group,
                        _align_device,
                        num_postprocess_forwards=len(cfg_branches),
                    )
                    if diffusion_cache is not None and cache_step_index is not None:
                        cfgp_rank = (
                            self.pipeline.parallel_dims.cfgp_rank
                            if velocity_postprocess is None
                            and self.pipeline.parallel_dims is not None
                            and self.pipeline.parallel_dims.cfgp_enabled
                            else None
                        )
                        pathways = _velocity_pathways(
                            _any_needs_guidance_path,
                            cfg_branches=cfg_branches,
                            batched_cfg=batched_cfg_fast_path,
                            cfgp_rank=cfgp_rank,
                        )
                        diffusion_cache.begin_step(cache_step_index, pathways)

                    # Fast path: no rank needs CFG or postprocessing — single forward.
                    if not _any_needs_guidance_path and velocity_postprocess is None:
                        return _single_velocity_fn(cond_tokens, skip_text_tokens=False)

                    # Batched-CFG fast path (opt-in): run cond + uncond as one forward of
                    # size 2N instead of two sequential N forwards. Removes the per-step
                    # python orchestration between the two forwards. Only taken when there
                    # is no postprocess hook, text-CFG is needed somewhere in the FSDP
                    # shard group this step, and we are not skipping text tokens for the
                    # uncond branch. cfg-parallel was already ruled out at setup. Falls
                    # through to the standard path otherwise.
                    # Under FSDP, every rank takes this path whenever ``_any_needs_guidance_path``
                    # so the allgather sequence stays aligned (same 1-forward-per-step
                    # count); ranks whose local decision was no-CFG still return cond only.
                    if batched_cfg_fast_path and _any_needs_guidance_path:
                        assert sequence_plans_doubled is not None and gen_data_clean_doubled is not None
                        n = len(noise_x)
                        batched_memory: MemoryState | None = (
                            InferenceTextKVMemoryState(batched_text_kv_cache, prepare=prepare_text_kv)
                            if batched_text_kv_cache is not None
                            else None
                        )
                        velocities = self.pipeline._get_velocity(
                            net=net,
                            noise_x=noise_x + noise_x,
                            timestep=torch.cat([timestep, timestep], dim=0),
                            action_timestep=(
                                torch.cat([action_timestep, action_timestep], dim=0)
                                if action_timestep is not None
                                else None
                            ),
                            radar_timestep=(
                                torch.cat([radar_timestep, radar_timestep], dim=0)
                                if radar_timestep is not None
                                else None
                            ),
                            text_tokens=list(cond_tokens) + list(uncond_tokens),
                            sequence_plans=sequence_plans_doubled,
                            gen_data_clean=gen_data_clean_doubled,
                            skip_text_tokens=False,
                            packed_sequence_template=batched_packed_sequence_template,
                            memory=batched_memory,
                            has_noisy_actions=has_noisy_actions,
                        )
                        cond_v = velocities[:n]
                        uncond_v = velocities[n:]
                        if not needs_text_cfg:
                            return cond_v
                        v_pred = [u_i + guidance * (c_i - u_i) for c_i, u_i in zip(cond_v, uncond_v)]
                        if normalize_cfg:
                            v_pred = [
                                v_i * (torch.norm(c_i) / (torch.norm(v_i) + 1e-8)).clamp(min=0.0, max=1.0)
                                for v_i, c_i in zip(v_pred, cond_v)
                            ]
                        return v_pred

                    # Fast path: only text-CFG and no postprocess — preserve the
                    # cfgp-parallel branch so two-rank CFG parallelism stays available.
                    if velocity_postprocess is None:
                        cond_v, uncond_v = self._run_classifier_free_guidance(
                            cond_tokens=cond_tokens,
                            uncond_tokens=uncond_tokens,
                            skip_text_tokens_for_cfg=skip_text_tokens_for_cfg,
                            single_velocity_fn=_single_velocity_fn,
                        )
                        if not needs_text_cfg:
                            # Peers needed CFG so we ran the uncond forward to keep
                            # FSDP allgather aligned; locally we still return cond.
                            return cond_v
                        v_pred = [u_i + guidance * (c_i - u_i) for c_i, u_i in zip(cond_v, uncond_v)]
                        if normalize_cfg:
                            v_pred = [
                                v_i * (torch.norm(c_i) / (torch.norm(v_i) + 1e-8)).clamp(min=0.0, max=1.0)
                                for v_i, c_i in zip(v_pred, cond_v)
                            ]
                        return v_pred

                    # Conditional forward, then per-step postprocess hook. Hook runs
                    # sequentially; cfgp parallelism not used on this path.
                    cond_v_full = _single_velocity_fn(cond_tokens, skip_text_tokens=False)  # list of [N_i]
                    text_guidance_scale = guidance if needs_text_cfg else 1.0
                    cond_v = velocity_postprocess(cond_v_full, noise_x, timestep, text_guidance_scale)  # list of [N_i]

                    if not _any_needs_guidance_path:
                        return cond_v
                    uncond_v = _single_velocity_fn(
                        uncond_tokens, skip_text_tokens=skip_text_tokens_for_cfg
                    )  # list of [N_i]
                    if not needs_text_cfg:
                        # Same alignment story as above for the postprocess branch.
                        return cond_v

                    v_pred = [u_i + guidance * (c_i - u_i) for c_i, u_i in zip(cond_v, uncond_v)]

                    if normalize_cfg:
                        v_pred = [
                            v_i * (torch.norm(c_i) / (torch.norm(v_i) + 1e-8)).clamp(min=0.0, max=1.0)
                            for v_i, c_i in zip(v_pred, cond_v)
                        ]

                    return v_pred

                # Run sampler for all samples at once.
                sampler = sampler or self.sampler
                scheduler_type = self.pipeline.config.rectified_flow_inference_config.scheduler_type
                if isinstance(sampler, FixedStepSampler):
                    num_steps = len(sampler.t_list) - 1
                    shift = 0.0

                # FSDP collective-sequence alignment (sampler outer loop). See the
                # large block above the velocity_fn definition for the full
                # rationale. all_reduce on the local num_steps so every rank knows
                # the max; below, ranks with local < max issue a dummy sampler call
                # to pad their FSDP allgather sequence (and their EP all-to-alls).
                # The min comes back in the same reduction (as the max of -num_steps).
                _steps_range = [num_steps, -num_steps]
                for _align_group in (_dp_shard_group, _moe_group):
                    if _align_group is not None:
                        _local_steps_t = torch.tensor(_steps_range, device=_align_device, dtype=torch.int32)  # [2]
                        torch.distributed.all_reduce(
                            _local_steps_t, op=torch.distributed.ReduceOp.MAX, group=_align_group
                        )
                        _steps_range = _local_steps_t.tolist()
                _max_num_steps, _min_num_steps = _steps_range[0], -_steps_range[1]
                if isinstance(sampler, FixedStepSampler) and _min_num_steps != _max_num_steps:
                    # Its steps come from ``t_list`` and it ignores ``num_steps``, so a padding call
                    # would rerun the whole schedule. Every aligned rank sees the same range and
                    # raises here, before any of them enters the sampler.
                    raise ValueError(
                        "FixedStepSampler cannot pad its schedule, but ranks that share forward collectives "
                        f"have from {_min_num_steps} to {_max_num_steps} sampling steps. "
                        "Give every rank the same t_list."
                    )
                _extra_num_steps = _max_num_steps - num_steps

                fixed_step_sampler_kwargs = {}
                if isinstance(sampler, FixedStepSampler):
                    fixed_step_sampler_kwargs = {
                        "condition_reference": condition_reference,
                        "condition_mask": condition_mask,
                    }

                shift, component_schedule = self._action_inference_schedule(
                    data_batch=data_batch,
                    gen_data_clean=gen_data_clean,
                    sequence_plans=sequence_plans,
                    initial_noise=initial_noise,
                    has_noisy_actions=has_noisy_actions,
                    shift=shift,
                    explicit_vision_shift=explicit_vision_shift,
                    action_shift=action_shift,
                    scheduler_type=scheduler_type,
                    sampler=sampler,
                    velocity_postprocess=velocity_postprocess,
                )

                # Component roles bind the sampler's per-component timesteps to velocity_fn's arguments.
                component_roles: tuple[str, ...] = ("main", "action")
                if radar_shift is None:
                    configured_radar_shift = getattr(
                        self.pipeline.config.rectified_flow_inference_config, "shift_radar", None
                    )
                    # The configured shift applies to radar-bearing batches only; others sample as before.
                    # It also steps aside for a velocity postprocess (control guidance): that hook acts on the shared
                    # timestep and cannot be combined with radar's own grid, so a request that only inherits the
                    # configured (recipe) shift keeps the shared schedule. An explicit radar_shift argument still
                    # reaches _radar_inference_schedule and fails there with a clear error.
                    if (
                        configured_radar_shift is not None
                        and gen_data_clean.x0_tokens_radar is not None
                        and velocity_postprocess is None
                    ):
                        radar_shift = float(configured_radar_shift)
                if radar_shift is not None:
                    if component_schedule is not None:
                        raise ValueError("Independent radar and action inference schedules cannot be combined")
                    component_schedule, component_roles = self._radar_inference_schedule(
                        gen_data_clean=gen_data_clean,
                        sequence_plans=sequence_plans,
                        initial_noise=initial_noise,
                        shift=shift,
                        radar_shift=float(radar_shift),
                        num_steps=num_steps,
                        scheduler_type=scheduler_type,
                        sampler=sampler,
                        velocity_postprocess=velocity_postprocess,
                    )

                def _component_velocity(
                    values: list[torch.Tensor],  # B x [N_i]
                    timesteps: list[torch.Tensor],  # K x [1,1]
                ) -> list[torch.Tensor]:  # B x [N_i]
                    if len(timesteps) != len(component_roles):
                        raise ValueError("Component sampler timesteps differ from the component roles")

                    def _role_timestep(role: str) -> torch.Tensor | None:  # [1,1]
                        # Components sharing a role share a shift, hence one grid; the first one stands for all.
                        return timesteps[component_roles.index(role)] if role in component_roles else None

                    radar_timestep = _role_timestep("radar")
                    main_timestep = _role_timestep("main")
                    if main_timestep is None:  # radar is the only noisy stream
                        main_timestep = radar_timestep
                    assert main_timestep is not None
                    return velocity_fn(values, main_timestep, _role_timestep("action"), radar_timestep)

                if isinstance(sampler, FixedStepSampler):
                    log.info(f"Using sampler: FixedStep (t_list={sampler.t_list}, sample_type={sampler.sample_type})")
                elif scheduler_type == "unipc":
                    log.info(f"Using sampler: UniPC (shift={shift}, num_steps={num_steps})")
                else:
                    log.info(f"Using sampler: EDM (sigma_max={sigma_max}, num_steps={num_steps})")

                # Explicit sampler steps drive both cache indexing and mixed precision.
                # Select W8A16/W8A8 once per sampler step; reset (trace + staging cleanup)
                # when the request ends, including on error.
                _mixed_precision_runtime = getattr(self.pipeline.net, "_mixed_precision_runtime", None)

                def _step_callback(step_index: int, step_count: int) -> None:
                    nonlocal cache_step_index
                    cache_step_index = step_index
                    if _mixed_precision_runtime is not None:
                        _mixed_precision_runtime.set_step(step_index, step_count)

                def _sample_latents(
                    noise: list[torch.Tensor],  # B x [N_i]
                    steps: int,
                    step_callback: Callable[[int, int], None] | None = None,
                ) -> list[torch.Tensor]:  # B x [N_i]
                    if component_schedule is not None:
                        # Modality order and timestep binding belong to inference;
                        # the coordinator and native UniPC schedulers are generic.
                        return sample_component_unipc(
                            _component_velocity,
                            noise,
                            cfg=sampler.cfg,
                            schedule=component_schedule,
                            num_steps=steps,
                            step_callback=step_callback,
                        )
                    return sampler(
                        velocity_fn,
                        noise,
                        num_steps=steps,
                        shift=shift,
                        seed=seed,
                        step_callback=step_callback,
                        **fixed_step_sampler_kwargs,
                    )

                try:
                    if isinstance(sampler, FixedStepSampler) or scheduler_type == "unipc":
                        latents = _sample_latents(initial_noise, num_steps, _step_callback)  # B x [N_i]
                        if _extra_num_steps > 0:
                            # Unregistered padding calls bypass caching on every shard rank.
                            cache_step_index = None
                            # Dummy sampler call to issue (_extra_num_steps × per-step)
                            # FSDP allgathers; output discarded so `latents` keeps the
                            # real result captured above. Slow ranks have _extra_num_steps==0
                            # here, but they're issuing the SAME number of in-sampler
                            # collectives via their longer real call.
                            log.debug(
                                f"FSDP alignment: dummy sampler run with {_extra_num_steps} "
                                f"extra steps (local={num_steps}, max={_max_num_steps})"
                            )
                            if _mixed_precision_runtime is not None:
                                # Deterministic cheap padding: the FSDP-alignment dummy
                                # call must not inherit the last real step's W8A16.
                                _mixed_precision_runtime.set_base_precision()
                            _ = _sample_latents(latents, _extra_num_steps)  # B x [N_i]
                    else:
                        # EDM Sampler
                        chunk_sizes = [_x.shape[0] for _x in initial_noise]
                        initial_noise = torch.cat(initial_noise, dim=0)

                        def x0_fn(noise_x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
                            assert sigma.ndim == 0, f"sigma must be 0D, got {sigma.shape}"
                            timestep_rf = sigma * float(
                                self.pipeline.config.rectified_flow_inference_config.num_train_timesteps
                            )

                            # Convert noise_x to list of tensors for velocity_fn, and then
                            # concatenate the results back into a single tensor.
                            _noise_x = list(torch.split(noise_x, chunk_sizes, dim=0))
                            _velocity_pred = velocity_fn(_noise_x, timestep_rf.reshape(1, 1))
                            velocity_pred = torch.cat(_velocity_pred, dim=0)

                            x0_pred = noise_x - sigma * velocity_pred
                            return x0_pred

                        latents = sampler(
                            x0_fn,
                            initial_noise,
                            num_steps=num_steps,
                            sigma_max=sigma_max,
                            sigma_min=0.002,
                            solver_option="2ab",
                            step_callback=_step_callback,
                        )
                        if _extra_num_steps > 0:
                            # Unregistered padding calls bypass caching on every shard rank.
                            cache_step_index = None
                            # Pad the FSDP allgather sequence with ``_extra_num_steps``
                            # direct ``x0_fn`` calls instead of a second EDM sampler
                            # run. Avoids two EDM-specific footguns:
                            #   (1) ``EDMSampler._forward_impl`` always runs an extra
                            #       ``sample_clean`` denoiser forward (see
                            #       ``cosmos_framework/model/vfm/diffusion/samplers/edm.py``).
                            #       A nested sampler call would add one too many
                            #       forwards on fast ranks, since the slow rank's
                            #       single call also pays the ``sample_clean`` cost.
                            #   (2) ``get_rev_ts(..., num_steps=0)`` divides by zero,
                            #       producing NaN sigmas. The fix's ``extra==1`` edge
                            #       case would need num_steps=0 to balance the count.
                            # Direct ``x0_fn`` calls bypass both: each call routes
                            # through the same ``velocity_fn`` closure (so the
                            # per-call CFG all_gather still aligns ranks), issues
                            # exactly one model forward, and discards its return.
                            # ``latents`` is the catted single tensor at this point;
                            # the dummy sigma value is irrelevant for collective
                            # alignment because the model's allgather sequence is
                            # determined by tensor shapes, not sigma.
                            log.debug(
                                f"FSDP alignment: padding {_extra_num_steps} dummy x0_fn calls "
                                f"(local={num_steps}, max={_max_num_steps})"
                            )
                            if _mixed_precision_runtime is not None:
                                # Deterministic cheap padding: the FSDP-alignment dummy
                                # call must not inherit the last real step's W8A16.
                                _mixed_precision_runtime.set_base_precision()
                            # ``x0_fn`` expects a sigma in the RF domain (the real EDM
                            # loop converts raw sigmas via ``sigmas_L / (1 + sigmas_L)``
                            # at edm.py:174, landing them in ``(0, 1)``). Mirror that
                            # transform here so the dummy call's timestep stays in the
                            # same numerical domain as a real sampler step. The exact
                            # value doesn't matter for collective alignment, only the
                            # domain.
                            _dummy_sigma = latents.new_tensor(sigma_max / (1.0 + sigma_max))
                            for _ in range(_extra_num_steps):
                                _ = x0_fn(latents, _dummy_sigma)
                        latents = list(torch.split(latents, chunk_sizes, dim=0))
                finally:
                    if _mixed_precision_runtime is not None:
                        _mixed_precision_runtime.reset()

                # Split flattened latents back into vision latents, LiDAR latents, radar latents,
                # external actions, and sound latents. Mirror the per-sample logic from
                # _prepare_inference_data:
                # Order: [vision | lidar (if present) | radar (if present) | action (if present) | sound (if present)]
                # lidar/radar/action/sound lists are dense (only modality-having samples), so use separate indexes.
                result_vision: list[torch.Tensor] = []
                result_lidar: list[torch.Tensor] = []
                result_radar: list[torch.Tensor] = []
                result_action: list[torch.Tensor] = []
                result_sound: list[torch.Tensor] = []
                from cosmos_framework.datasets.generator.action.utils.action_processing import (
                    ActionProcessor,
                    get_action_processing_records,
                )

                action_processing_records = get_action_processing_records(data_batch)
                idx_vision = 0
                idx_lidar = 0
                idx_radar = 0
                idx_action = 0
                idx_sound = 0
                num_vision_items = gen_data_clean.num_vision_items_per_sample
                num_lidar_items = gen_data_clean.num_lidar_items_per_sample
                num_radar_items = gen_data_clean.num_radar_items_per_sample

                for i in range(n_sample):
                    offset = 0

                    # Extract vision
                    n_vis = num_vision_items[i] if num_vision_items is not None else 1
                    for j in range(n_vis):
                        vision_shape = gen_data_clean.x0_tokens_vision[idx_vision + j].shape
                        vision_dim = int(torch.prod(torch.tensor(vision_shape)))
                        # Keep standard single-vision inference dense, including conditioned Action
                        # vision. Multi-item camera/LiDAR inference returns the items the unexpanded per-view
                        # indexes leave noisy; a fully conditioned multiview camera target is still returned, as joint
                        # camera + LiDAR/radar inference reads it (the sampling preview ignores it for such a rig).
                        if n_vis == 1 or is_item_generated(
                            sequence_plans[i].condition_frame_indexes_vision,
                            item_idx=j,
                            num_items=n_vis,
                            latent_t=int(vision_shape[2]),
                        ):
                            result_vision.append(latents[i][offset : offset + vision_dim].reshape(vision_shape))
                        offset += vision_dim
                    idx_vision += n_vis

                    # Extract LiDAR if present, on the same rule: every item the plan generates.
                    if sequence_plans[i].has_lidar:
                        assert gen_data_clean.x0_tokens_lidar is not None
                        n_lidar = num_lidar_items[i] if num_lidar_items is not None else 1
                        for j in range(n_lidar):
                            lidar_shape = gen_data_clean.x0_tokens_lidar[idx_lidar + j].shape
                            lidar_dim = int(torch.prod(torch.tensor(lidar_shape)))
                            if is_item_generated(
                                sequence_plans[i].condition_frame_indexes_lidar,
                                item_idx=j,
                                num_items=n_lidar,
                                latent_t=int(lidar_shape[2]),
                            ):
                                result_lidar.append(latents[i][offset : offset + lidar_dim].reshape(lidar_shape))
                            offset += lidar_dim
                        idx_lidar += n_lidar

                    # Extract radar if present, on the same rule: every item the plan generates.
                    if sequence_plans[i].has_radar:
                        assert gen_data_clean.x0_tokens_radar is not None
                        n_radar = num_radar_items[i] if num_radar_items is not None else 1
                        for j in range(n_radar):
                            radar_shape = gen_data_clean.x0_tokens_radar[idx_radar + j].shape
                            radar_dim = int(torch.prod(torch.tensor(radar_shape)))
                            if is_item_generated(
                                sequence_plans[i].condition_frame_indexes_radar,
                                item_idx=j,
                                num_items=n_radar,
                                latent_t=int(radar_shape[2]),
                                # Surround radar: the control / target rule per sensor group.
                                group_size=getattr(sequence_plans[i], "radar_items_per_sensor", None),
                            ):
                                result_radar.append(latents[i][offset : offset + radar_dim].reshape(radar_shape))
                            offset += radar_dim
                        idx_radar += n_radar

                    # Extract action if present
                    if has_noisy_actions and sequence_plans[i].has_action:
                        assert gen_data_clean.x0_tokens_action is not None
                        action_shape = gen_data_clean.x0_tokens_action[idx_action].shape
                        action_dim = int(torch.prod(torch.tensor(action_shape)))
                        action_model = latents[i][offset : offset + action_dim].reshape(action_shape)  # [T,D_model]
                        action_record = action_processing_records[i] if i < len(action_processing_records) else None
                        if action_record is None:
                            raise ValueError(
                                f"Generated action output for sample {i} cannot be externalized without "
                                "action_processing_record"
                            )
                        action_external = ActionProcessor.postprocess_action(action_model, action_record)  # [T,D_raw]
                        result_action.append(action_external)
                        offset += action_dim
                        idx_action += 1

                    # Extract sound if present
                    if self.pipeline.config.sound_gen and sequence_plans[i].has_sound:
                        assert gen_data_clean.x0_tokens_sound is not None
                        sound_shape = gen_data_clean.x0_tokens_sound[idx_sound].shape
                        sound_dim = int(torch.prod(torch.tensor(sound_shape)))
                        result_sound.append(latents[i][offset : offset + sound_dim].reshape(sound_shape))
                        offset += sound_dim
                        idx_sound += 1

                result: dict[str, list[torch.Tensor]] = {"vision": result_vision}
                if result_lidar:
                    result["lidar"] = result_lidar
                if result_radar:
                    result["radar"] = result_radar
                if has_noisy_actions and result_action:
                    result["action"] = result_action
                if self.pipeline.config.sound_gen and len(result_sound) > 0:
                    result["sound"] = result_sound
                return result
            except Exception:
                self.pipeline._component_offloader.offload()
                raise
            finally:
                if previous_attention_dispatch is not None:
                    restore_inference_attention_dispatch(previous_attention_dispatch)


# "LIDA" in ASCII: fixed domain tag separating joint LiDAR noise from RGB.
# Changing this value changes all joint LiDAR inference noise.
_LIDAR_NOISE_DOMAIN_TAG: int = 0x4C494441
# "RADR" in ASCII: separates joint radar noise from RGB under radar_independent_inference_noise.
# Changing this value changes all joint radar inference noise.
_RADAR_NOISE_DOMAIN_TAG: int = 0x52414452


def _any_dp_shard_rank_needs_guidance_path(
    local_needs_guidance_path: bool,
    dp_shard_group: torch.distributed.ProcessGroup | None,
    device: torch.device | str | None,
    num_postprocess_forwards: int = 0,
) -> bool:
    """Enter guidance together and reject mismatched extra forwards before any branch runs."""
    if dp_shard_group is None:
        return local_needs_guidance_path
    # Gather guidance flags and forward counts so every shard checks the same schedules.
    schedule = torch.tensor(
        [int(local_needs_guidance_path), num_postprocess_forwards],
        device=device,
        dtype=torch.int32,
    )  # [2]
    gathered = [
        torch.empty_like(schedule) for _ in range(torch.distributed.get_world_size(dp_shard_group))
    ]  # list[[2]]
    torch.distributed.all_gather(gathered, schedule, group=dp_shard_group)  # list[[2]]
    schedules = [rank_schedule.tolist() for rank_schedule in gathered]
    forward_counts = [count for _, count in schedules]
    if len(set(forward_counts)) != 1:
        raise ValueError(
            "Ranks of one FSDP shard or EP group have different control-guidance branch schedules: "
            f"postprocess forward counts by rank are {forward_counts}. "
            "Use matching control-guidance activation schedules within each dp_shard and EP group "
            "or place these samples in independent groups."
        )
    return any(needs_guidance for needs_guidance, _ in schedules)


def _broadcast_seed(seed: list[int], group: dist.ProcessGroup, rank: int) -> list[int]:
    if rank == 0:
        seed_tensor = torch.tensor(seed, dtype=torch.int64, device=DEVICE)  # [len(seed)]
    else:
        seed_tensor = torch.zeros(len(seed), dtype=torch.int64, device=DEVICE)  # [len(seed)]

    dist.broadcast(seed_tensor, group=group, group_src=0)
    return seed_tensor.tolist()
