# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""MoTPipeline: the Mixture-of-Transformers pipeline (state owner) for visual / sound / action generation.

Owns the codecs (text, vision, sound, action tokenizers), the denoiser network and its EMA copy, the parallel dims,
model serialization and raw-batch representation preparation (get_data_and_condition). It has no training step and no training hooks; those live on MoTPipelineExecutor.
Network construction and parallelization use the registered MoT runtime manifest;
build_net / set_up_model retain transforms, materialization and EMA lifecycle order.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, Dict, Mapping, Tuple, get_args

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf, read_write
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.nn.modules.module import _IncompatibleKeys

from cosmos_framework.configs.base.defaults.joint_attention import JointAttnImplementation
from cosmos_framework.configs.base.defaults.multiview_attention import (
    upgrade_saved_multiview_attention,
)
from cosmos_framework.configs.base.defaults.parallelism import PRECISION_TO_TORCH_DTYPE
from cosmos_framework.configs.core import instantiate as lazy_instantiate
from cosmos_framework.configs.core.flags import DEVICE, Device
from cosmos_framework.configs.core.ownership import copy_owned_config
from cosmos_framework.contracts.inference import (
    InferencePipelineConstruction,
    LoadedPipelineComponents,
)
from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
from cosmos_framework.contracts.tokenizer import VideoTokenizerPort
from cosmos_framework.data.generator.conditioning.action_stream_views import stream_views_from_batch
from cosmos_framework.data.generator.conditioning.batch_normalization import (
    normalize_vision_batch_inplace,
)
from cosmos_framework.data.generator.conditioning.camera_pose_sets import (
    batch_carries_camera_poses,
    sample_camera_poses_from_batch,
)
from cosmos_framework.data.generator.conditioning.data_and_condition import (
    INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY,
    GenerationDataClean,
    sample_sensor_layout_flags,
    unwrap_and_densify,
)
from cosmos_framework.data.generator.conditioning.pose_availability import (
    CapePoseObservation,
    cape_pose_observations,
)
from cosmos_framework.data.generator.conditioning.replica_partition import ReplicaPartitioner
from cosmos_framework.data.generator.conditioning.rig_view_embedding import (
    CANONICAL_RIG_NUM_EMBEDDINGS,
    vision_view_ids,
)
from cosmos_framework.data.generator.conditioning.rotary_cape import prepare_rotary_cape_poses
from cosmos_framework.data.generator.conditioning.sensor_encoder import (
    SensorEncoder,
    normalize_uint8_item,
)
from cosmos_framework.data.generator.conditioning.sr_latent_noise import (
    apply_sr_latent_condition_noise,
    sr_sample_mask,
)
from cosmos_framework.data.generator.conditioning.superresolution_helpers import (
    crop_scaled_condition_items,
    sequence_lr_conditioning_enabled,
)
from cosmos_framework.data.generator.processors.data_utils import (
    VIDEO_RES_SIZE_INFO,
    get_vision_data_resolution,
    read_positive_int_metadata,
)
from cosmos_framework.data.reasoner.processors.qwen3_vl import tokenize_caption
from cosmos_framework.data.sequence_packing import (
    PackedSequence,
    SequencePlan,
    build_sequence_plans_from_data_batch,
    pack_input_sequence,
)
from cosmos_framework.data.sequence_packing.common.modality import MODALITIES, add_special_tokens
from cosmos_framework.data.sequence_packing.generator.packers import (
    validate_cross_view_fps,
    validate_multiview_action_start_frame_offset,
)
from cosmos_framework.inference.optimization.component_offload import (
    NO_OP_COMPONENT_OFFLOADER,
    NoOpComponentOffloader,
    materialize_inference_net_on_cpu,
    reject_unsupported_offload_network,
)
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.ep_backends import expert_parallel_backend_config
from cosmos_framework.parallelism.strategies.fsdp_opaque_input import (
    FSDPOpaqueInput,
    holds_grad_tensors,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import (
    active_generation_flop_stats,
    is_inference_text_kv_memory,
    record_uncounted_work,
    vae_component_guard,
)
from cosmos_framework.runtime.profiling.timers import timer
from cosmos_framework.runtime.transforms.quantization import swap_modelopt_fp8_linears_on_meta
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.mot import pack_templates, sound_generation
from cosmos_framework.trainer.pipelines.mot.action_generation import (
    action_velocities,
    action_x0_tokens,
    set_action_tokens,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
    from cosmos_framework.trainer.pipelines.mot.config import MoTExecutorConfig, MoTPipelineConfig
    from cosmos_framework.trainer.trainer import Trainer


def _move_packed_sequence(packed: PackedSequence, device: torch.device) -> None:
    """Apply the existing packed-input device transfer to a selected device."""

    def move(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(device=device)
        if isinstance(value, list):
            return [move(item) for item in value]
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                setattr(value, field.name, move(getattr(value, field.name)))
        return value

    move(packed)
    packed.prepare_sequence_pack_metadata()


def _uses_lidar_primary_tokenizer(data_batch: dict[str, Any]) -> bool:
    """Return whether the primary ``video`` stream carries LiDAR clips (V0 or V1)."""
    value = data_batch.get("vision_tokenizer_type")
    while isinstance(value, (list, tuple)):
        if not value:
            return False
        value = value[0]
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value == "lidar"


def _vision_condition_masks(packed_sequence: PackedSequence) -> list[torch.Tensor]:
    """Per-vision-item condition masks, empty when the batch generates no camera stream.

    Packing represents an absent modality as ``None``. The LiDAR-only recipe is the first
    batch to generate without a camera, so the walks over vision items read their masks
    here and simply walk nothing, rather than each testing for the absent stream.
    """
    if packed_sequence.vision is None:
        return []
    assert isinstance(packed_sequence.vision.condition_mask, list), "Vision condition mask must be a list of tensors"
    return packed_sequence.vision.condition_mask


# Raw radar dtypes whose every value fp32 holds exactly: casting one straight to the radar tokenizer's dtype gives the
# same values as casting it through fp32, so the radar stream keeps clips in these dtypes as they are. The raw clips stay
# in the batch for the whole CP data window, and a 397-frame ``[6,265,1024,1024]`` clip is 6.2 GiB in fp32 against
# 3.1 GiB in bf16. The saving assumes a bf16 tokenizer, as the bf16-grid recipes use: an fp32 tokenizer makes its own
# fp32 copy of the clip it is encoding, one clip at a time. A loader dtype wider than fp32 (e.g. fp64) is still
# converted to fp32.
_RADAR_RAW_EXACT_IN_FP32_DTYPES: frozenset[torch.dtype] = frozenset({torch.bfloat16, torch.float16, torch.float32})


def radar_item_roles(
    num_radar_items_per_sample: list[int], items_per_sensor: list[int | None] | None = None
) -> list[str]:
    """Role of each flat radar item: a sample's items are ``[map control..., radar target]``.

    Mirrors the joint packers (``radar = [map_control, radar_target]``); a lone item is a radar target.
    ``items_per_sensor`` (surround radar: each sample's ``SequencePlan.radar_items_per_sensor``) applies the rule
    within each consecutive group of that many items, one group per radar sensor; None keeps one group per sample.
    """
    roles: list[str] = []
    for sample, count in enumerate(num_radar_items_per_sample):
        count = int(count)
        group = None if items_per_sensor is None else items_per_sensor[sample]
        if group is None or count == 0:
            roles.extend(["map"] * max(count - 1, 0) + (["radar"] if count > 0 else []))
            continue
        if group < 1 or count % group:
            raise ValueError(f"{count} radar items do not split into sensor groups of {group}")
        roles.extend((["map"] * (group - 1) + ["radar"]) * (count // group))
    return roles


def plan_radar_items_per_sensor(data_batch: dict[str, Any], batch_size: int) -> list[int | None] | None:
    """Each sample's ``SequencePlan.radar_items_per_sensor`` (surround radar), or None when no plan groups radar."""
    plans = data_batch.get("sequence_plan")
    if not isinstance(plans, (list, tuple)):
        return None
    groups = [getattr(plan, "radar_items_per_sensor", None) for plan in plans]
    if not any(group is not None for group in groups):
        return None
    if len(plans) != batch_size:
        # Falling back to one group per sample would encode every corner's radar with the map statistics.
        raise ValueError(f"{len(plans)} sequence plans group radar per sensor for a batch of {batch_size} samples")
    return groups


# Surround radar: optional per-radar-item rows (datasets/generator/multiview/surround_radar.RADAR_ITEM_SENSOR_ROW_KEYS
# and the ego speed / velocity rows) flattened with the items, so slicing a sample keeps them aligned. They are for the
# per-sensor KPI dump; the corners' measured scan times travel in "radar_scan_seconds", which the radar encode validates
# and the packer reads (GenerationDataClean.temporal_seconds_radar; None = the radar_fps grid, the front).
RADAR_ITEM_PASSTHROUGH_ROW_KEYS = (
    "radar_true_doppler_ambiguity",
    "radar_item_camera_frame_ids",
    "radar_item_ego_speed",
    "radar_item_ego_velocity",
)


def _flatten_radar_item_rows(rows: Any, per_sample: bool, item_counts: list[int] | None = None) -> list[Any] | None:
    """Per-sample lists of per-item rows -> one flat list (a flat list is returned as is).

    With ``item_counts`` (per-sample form), a sample that carries radar items but no rows (``None`` or ``[]``: a
    front-only sample collated beside surround samples) gets one ``None`` row per item, so the rows stay aligned.
    """
    if rows is None:
        return None
    if not per_sample:
        return list(rows)
    flat: list[Any] = []
    for index, entry in enumerate(rows):
        sample_rows = list(entry) if isinstance(entry, (list, tuple)) else ([] if entry is None else [entry])
        count = None if item_counts is None or index >= len(item_counts) else int(item_counts[index])
        if not sample_rows and count:
            sample_rows = [None] * count
        flat.extend(sample_rows)
    return flat


def _has_role_latent_stats(tokenizer: Any) -> bool:
    """Whether the radar tokenizer normalises per role (it loaded per-role latent-statistics metadata)."""
    has_role_stats = getattr(tokenizer, "has_role_latent_stats", None)
    return bool(has_role_stats()) if callable(has_role_stats) else False


def _densify_action_family(
    raw_actions: list | torch.Tensor | None, raw_families: str | list | tuple | None, expected_rows: int
) -> list[str] | None:
    """Align optional dataset names with the dense, action-bearing rows."""
    if raw_actions is None or raw_families is None:
        return None
    actions = raw_actions if isinstance(raw_actions, list) else [raw_actions]
    families = [raw_families] if isinstance(raw_families, str) else raw_families
    if not isinstance(families, (list, tuple)) or len(actions) != len(families):
        return None

    result: list[str] = []
    for action, family in zip(actions, families, strict=True):
        if isinstance(action, list):
            if len(action) != 1:
                return None
            action = action[0]
        if action is None:
            continue
        if not isinstance(family, str) or not family:
            return None
        result.append(family)
    return result if len(result) == expected_rows else None


def _per_view_caption_groups(captions: Any, *, allow_mixed_samples: bool = False) -> list[list[str]] | None:
    """Return one caption list per sample when a batch carries per-view captions.

    Under ``separate_view_text_tokenization`` the multiview dataset keeps its captions as a
    list per sample -- one per camera, in the camera-major order the video layout uses --
    instead of joining them into a single prompt (``multiview_dataset``'s ``ai_caption``),
    and the collate preserves that nesting. ``None`` for the single-caption-per-sample
    batch every other dataset and every hand-written inference prompt emits.
    """
    if not isinstance(captions, (list, tuple)) or not captions:
        return None
    nested = [isinstance(sample_captions, (list, tuple)) for sample_captions in captions]
    if not any(nested):
        return None
    if not all(nested) and not allow_mixed_samples:
        raise ValueError(
            "Captions mix per-view lists with single strings across the batch; the packer "
            "needs one caption layout for the whole pack."
        )
    return [list(value) if isinstance(value, (list, tuple)) else [value] for value in captions]


def _expand_negative_captions(negative_captions: Any, caption_groups: list[list[str]] | None) -> list[str]:
    """Line the negative prompts up one-for-one with the conditional captions.

    Both CFG branches pack against the same plans, so the unconditional side has to supply
    exactly as many captions per sample as the conditional side. A per-view batch normally
    still carries one negative prompt per sample, which stands in for each of that sample's
    views; a caller that wrote one negative prompt per view is taken as it is.
    """
    if caption_groups is None:
        return list(negative_captions)
    if len(negative_captions) != len(caption_groups):
        raise ValueError(
            f"The batch carries {len(negative_captions)} negative prompts but "
            f"{len(caption_groups)} samples of per-view captions."
        )
    negative_groups = [
        list(value) if isinstance(value, (list, tuple)) else [value] * len(group)
        for value, group in zip(negative_captions, caption_groups, strict=True)
    ]
    if [len(group) for group in negative_groups] != [len(group) for group in caption_groups]:
        raise ValueError(
            f"Per-view negative prompts count {[len(g) for g in negative_groups]} per sample but the "
            f"conditional captions count {[len(g) for g in caption_groups]}."
        )
    return [caption for group in negative_groups for caption in group]


def flatten_multi_vision_items_inplace(
    pipeline: Any, data_batch: dict[str, Any]
) -> tuple[bool, str, list[Any], list[int] | None]:
    """Record the per-sample vision item counts in ``data_batch`` and flatten multi-item media in place.

    The training step applies this to its batch before the visualization callbacks read it, so
    ``trainer.sample_only`` (which skips the step) applies it too: the callbacks slice the batch by
    ``num_vision_items_per_sample`` and need the media and ``image_size`` laid out the same way.

    Returns ``(is_image_batch, media_key, sample_vision_list, num_vision_items_per_sample)``, where
    ``sample_vision_list`` is the media as it was before flattening.
    """
    # Detect whether any sample has multiple vision items (e.g. image editing).
    # If so, track the count per sample before all vision items from this batch are flattened into a list.
    is_image_batch = pipeline.is_image_batch(data_batch)
    media_key = pipeline.input_image_key if pipeline.input_image_key in data_batch else pipeline.input_video_key

    sample_vision_list = data_batch[media_key]


    # we should always get this information here during training. If we can read this field
    # from data_batch it means we are in the visualization callback:
    if "num_vision_items_per_sample" not in data_batch:
        # Each element must be a list/tuple of tensors (not a bare tensor) to count
        # as multi-vision.  A bare tensor's len() returns its first dim size (e.g. C=3),
        # which would incorrectly trigger the multi-vision path for regular video batches.
        has_multiple_vision_per_sample = any(isinstance(v, (list, tuple)) and len(v) > 1 for v in sample_vision_list)
        num_vision_items_per_sample: list[int] | None = (
            [len(v) for v in sample_vision_list] if has_multiple_vision_per_sample else None
        )

        # information is only stored in the GenerationDataClean object which will be discarded
        # outside the training loop. Error will be raised when the data batch is passed to the
        # visualization callbacks.
        data_batch["num_vision_items_per_sample"] = num_vision_items_per_sample

        # if has_multiple_vision_per_sample, this means that the input media is a list
        # of lists of tensors, we need to flatten it to a list of tensors
        if has_multiple_vision_per_sample:
            data_batch[media_key] = [item.unsqueeze(0) for sublist in sample_vision_list for item in sublist]
            vision_dtypes = {item.dtype for item in data_batch[media_key]}
            if not is_image_batch and vision_dtypes == {torch.uint8, torch.float32}:
                # Transfer depth is already normalized on CPU while RGB remains
                # uint8. The iterative loader retains the legacy video column.
                data_batch[media_key] = [
                    pipeline._normalize_uint8_vision_item(item) if item.dtype == torch.uint8 else item
                    for item in data_batch[media_key]
                ]
                vision_dtypes = {torch.float32}
            if len(vision_dtypes) > 1:
                raise ValueError(
                    f"Mixed dtypes {vision_dtypes} across vision items in a multi-vision batch; "
                    "is_preprocessed cannot be determined for the batch as a whole."
                )
            if vision_dtypes == {torch.float32} and not is_image_batch:
                # For video batch, is_preprocessed = True means the video data is normalized.
                # For the image batch, is_preprocessed = True means the image data is
                # normalized and augmented with a temporal dimension.
                data_batch["is_preprocessed"] = True
    else:
        num_vision_items_per_sample = data_batch["num_vision_items_per_sample"]
    return is_image_batch, media_key, sample_vision_list, num_vision_items_per_sample


class MoTPipeline(PipelineBase):
    """
    Shared Mixture of Transformers state and computation for training and inference.

    Configuration selects recipe setup or a lazy published-component loader.
    Both modes use this constructor and own an independent config snapshot;
    training retains its existing resource setup and initialization order.
    """

    config: MoTPipelineConfig | DictConfig
    # Inference weight-offload phases (reasoner / generator); resident models keep the no-op.
    _component_offloader: NoOpComponentOffloader = NO_OP_COMPONENT_OFFLOADER
    # Per-item seed function while seeded_vision_item_encode() is active; None otherwise.
    _vision_item_seed: Callable[[int, int], int] | None = None

    cape_pose_observations: list[CapePoseObservation] | None = None

    @property
    def cape_pose_stats_enabled(self) -> bool:
        """Rank-independent participation in CaPE statistics, even on empty CP replicas."""
        return self.config.multiview_attention.geometry_position_encoding == "rotary_cape" or (
            getattr(getattr(self.config, "camera_pose", None), "method", "none") == "rotary_cape"
        )

    @staticmethod
    def training_init_kwargs(config: Any, trainer: Trainer) -> dict[str, Trainer]:
        """Bind only an explicit training request to the trainer's actual restore source."""
        return {"trainer": trainer} if config.model.get("edge_lora_frozen_bf16") is True else {}

    def _bind_training_options(self, *, edge_lora_frozen_bf16: bool, trainer: Trainer | None = None) -> None:
        if edge_lora_frozen_bf16 is False and trainer is None:
            return
        if edge_lora_frozen_bf16 is not True or trainer is None or type(self) is not MoTPipeline:
            raise ValueError("model.edge_lora_frozen_bf16 requires MoT training through scripts.train_experiment")
        from cosmos_framework.runtime.transforms.edge_lora_storage import EdgeLoraStorage

        self.checkpoint_load_guard: EdgeLoraStorage = EdgeLoraStorage(trainer.checkpointer, trainer.config.optimizer)

    def __init__(
        self,
        config: MoTPipelineConfig | InferencePipelineConstruction[MoTPipelineConfig],
        executor_config: MoTExecutorConfig | None = None,
        **training_options: Any,
    ) -> None:
        super().__init__()
        # LazyCall publishes every constructor default. Keep runtime state out of
        # the registered recipe and reject unbound requests or unrelated options.
        if training_options:
            self._bind_training_options(**training_options)
        component_loader = None
        if isinstance(config, InferencePipelineConstruction):
            component_loader = config.component_loader
            config = config.config
        self.config = copy_owned_config(config)
        # A checkpoint's saved config can predate the multiview attention fields. build_net and
        # packing read the mask before the network would bring it up to date.
        upgrade_saved_multiview_attention(getattr(self.config, "multiview_attention", None))
        if self.config.parallelism.enable_inference_mode and (component_loader is not None or executor_config is None):
            if component_loader is None or executor_config is not None:
                raise ValueError(
                    "Inference construction requires component_loader and no training executor config; "
                    "use the HF factory or from_inference_components()."
                )
            if self.config.ema.enabled:
                raise ValueError("Inference pipeline construction requires ema.enabled=False.")
            self.config = OmegaConf.create(self.config, flags={"allow_objects": True})
            # The original constructor's step 1 (set_up_data_key) runs in _set_up_loaded_components below, so the
            # inference construction binds the data keys too (review note 77388440 on tracked change) while reaching the
            # component loader through the loaded-components surface alone.
            self._set_up_loaded_components(component_loader(self.config))
            return
        if executor_config is None or component_loader is not None:
            raise ValueError("Training construction requires executor_config and no inference component loader.")
        if self.config.parallelism.enable_inference_mode and (self.config.ema.enabled or executor_config.ema.enabled):
            raise ValueError("Inference recipe construction requires pipeline and executor ema.enabled=False.")
        # Recipe construction keeps the original tokenizer -> parallelism -> model setup.
        # Training enablement controls resources and outputs as well as executor hooks.
        # Bind these flags before setup; keep the pipeline's config snapshot independent.
        # Router statistics must also satisfy the executor's effective LBL objective.
        with read_write(self.config) if OmegaConf.is_config(self.config) else nullcontext():
            self.config.ema.enabled = executor_config.ema.enabled
            self.config.action_gen = executor_config.action_gen
            self.config.sound_gen = executor_config.sound_gen
            self.config.lbl = copy_owned_config(executor_config.lbl)
        # Layout and LiDAR width describe model capabilities, not independent loss options.
        for name in ("attention_io_layout", "lidar_state_ch"):
            model_value = getattr(self.config, name)
            executor_value = getattr(executor_config, name)
            if model_value != executor_value:
                raise ValueError(
                    f"executor.config.{name}={executor_value!r} must match model.config.{name}={model_value!r}. "
                    f"Configure model.config.{name} and let the executor inherit it."
                )
        if self.config.sound_gen:
            missing = [
                f"model.config.{name}"
                for name in ("sound_tokenizer", "sound_dim")
                if getattr(self.config, name) is None
            ]
            if missing:
                raise ValueError(
                    "executor.config.sound_gen=True requires "
                    + ", ".join(missing)
                    + ". Configure these pipeline sound settings before enabling sound training."
                )
        log.info(f"OmniMoTModel: config {self.config}")

        # 0. Set up precision
        self.set_precision()

        # 1. Set data keys and data information
        self.set_up_data_key()

        # 2. Text, vision, audio, action tokenizers
        self.set_up_tokenizers()

        # 3. FSDP setup. Note: call this before building the model.
        self.set_up_parallelism()

        # 4. Build the denoiser network
        self.set_up_model()

    @classmethod
    def from_inference_components(
        cls,
        network: torch.nn.Module,
        video_tokenizer: VideoTokenizerPort,
        text_tokenizer: PreTrainedTokenizerBase,
        snapshot: DiffusersSnapshot,
        *,
        config: MoTPipelineConfig,
    ) -> MoTPipeline:
        """Adopt loaded components with the same packing and denoising implementation.

        Published metadata has already been translated into the shared config
        by the HF adapter. No recipe, Trainer configuration, EMA worker or
        parameter initialization is needed. Existing parameter objects and any
        distributed wrapping survive.
        """
        return cls(
            InferencePipelineConstruction(
                config, lambda _: LoadedPipelineComponents(network, video_tokenizer, text_tokenizer, snapshot)
            )
        )

    def _accepts_causal_network(self) -> bool:
        """Whether this pipeline binds a causal (``video_temporal_causal``) transformer at inference.

        The published T2V/I2V path does not; the Interactive pipeline (``trainer/pipelines/interactive/pipeline.py``) overrides
        this hook for the causal students (RF-032-4 T4 block 1 S3b, user ruling 2026-10-29).
        """
        return False

    def _set_up_loaded_components(self, components: LoadedPipelineComponents) -> None:
        """Bind loaded resources once, preserving their parameters and distributed wrapping."""
        # The original constructor's step 1: the three data-key attributes (config-only), which executor hooks
        # read (self.input_video_key); the inference construction binds them here before any component use.
        self.set_up_data_key()
        network = components.network
        video_tokenizer = components.video_tokenizer
        text_tokenizer = components.text_tokenizer
        parameter = next(network.parameters())
        if parameter.device.type == "meta":
            raise ValueError("Materialize and load the network before binding inference components.")
        if video_tokenizer.latent_ch != self.config.state_ch:
            raise ValueError("Video tokenizer latent channels do not match the transformer.")
        if self.config.video_temporal_causal and not self._accepts_causal_network():
            raise ValueError("The published T2V/I2V inference path requires a noncausal transformer.")

        compute_dtype = getattr(network, "inference_dtype", parameter.dtype)
        if str(compute_dtype).removeprefix("torch.") != self.config.precision:
            raise ValueError("Loaded network precision does not match pipeline.config.precision.")
        for field, expected in (
            ("spatial_compression_factor", self.config.latent_downsample_factor),
            ("temporal_compression_factor", self.config.temporal_compression_factor_vision),
        ):
            if getattr(video_tokenizer, field, expected) != expected:
                raise ValueError(f"Loaded VAE {field} does not match the pipeline configuration.")
        network_config = getattr(network, "config", None)
        if network_config is not None:
            for field, expected in (
                ("latent_channel_size", self.config.state_ch),
                ("latent_downsample_factor", self.config.latent_downsample_factor),
                ("latent_patch_size", self.config.diffusion_expert_config.patch_spatial),
                ("temporal_compression_factor_vision", self.config.temporal_compression_factor_vision),
                ("temporal_compression_factor_sound", self.config.temporal_compression_factor_sound),
                ("vision_gen", self.config.vision_gen),
                ("action_gen", self.config.action_gen),
                ("sound_gen", self.config.sound_gen),
                ("joint_attn_implementation", self.config.joint_attn_implementation),
            ):
                if getattr(network_config, field) != expected:
                    raise ValueError(f"Loaded network {field} does not match the pipeline configuration.")

        # A loaded sound tokenizer is checked as the original set_up_tokenizers did (:519-540); the published loader supplies
        # one whenever the family enables sound, other component suppliers may leave it out.
        sound_tokenizer = components.sound_tokenizer
        if sound_tokenizer is not None:
            if not self.config.sound_gen:
                raise ValueError("A sound tokenizer was loaded for a configuration without sound.")
            if sound_tokenizer.latent_ch != self.config.sound_dim:
                raise ValueError("Sound tokenizer latent channels do not match sound_dim.")
            if (
                self.config.sound_latent_fps * sound_tokenizer.temporal_compression_factor
                != sound_tokenizer.sample_rate
            ):
                raise ValueError("sound_latent_fps does not equal the sound tokenizer's sample_rate / hop.")
            sound_tokenizer.reset_dtype()
        self.net = network
        self.tokenizer_vision_gen = video_tokenizer
        lidar_tokenizer = components.lidar_tokenizer
        if getattr(self.config, "lidar_state_ch", None) is not None:
            if lidar_tokenizer is None:
                raise ValueError("Published LiDAR model requires its bundled native tokenizer.")
            if lidar_tokenizer.latent_ch != self.config.lidar_state_ch:
                raise ValueError("LiDAR tokenizer channels do not match lidar_state_ch.")
            if self.config.lidar_fps is None or not math.isfinite(self.config.lidar_fps) or self.config.lidar_fps <= 0:
                raise ValueError("Published LiDAR model requires a positive lidar_fps.")
            lidar_tokenizer.reset_dtype()
        elif lidar_tokenizer is not None:
            raise ValueError("LiDAR codec was loaded for a network without LiDAR projection heads.")
        self.tokenizer_lidar_gen = lidar_tokenizer
        radar_tokenizer = getattr(components, "radar_tokenizer", None)
        if getattr(self.config, "radar_state_ch", None) is not None:
            # retirement row 14: a published radar model adopts its bundled codec as the LiDAR model does above
            if radar_tokenizer is None:
                raise ValueError("Published radar model requires its bundled native tokenizer.")
            if radar_tokenizer.latent_ch != self.config.radar_state_ch:
                raise ValueError("Radar tokenizer channels do not match radar_state_ch.")
            if self.config.radar_fps is None or self.config.radar_fps <= 0:
                raise ValueError("Published radar model requires a positive radar_fps.")
        elif radar_tokenizer is not None:
            raise ValueError("Radar codec was loaded for a network without radar projection heads.")
        self.tokenizer_radar_gen = radar_tokenizer
        self.tokenizer_sound_gen = sound_tokenizer
        self.vlm_tokenizer, self.llm_special_tokens = add_special_tokens(text_tokenizer)
        self.llm_special_tokens["eos_token_id"] = text_tokenizer.eos_token_id
        self.vlm_config = self.config.vlm_config
        self.snapshot = components.snapshot
        self.parallel_dims = getattr(network, "parallel_dims", None)
        self.replica_partitioner = (
            ReplicaPartitioner.from_parallel_dims(self.parallel_dims, device=parameter.device)
            if self.parallel_dims is not None
            else None
        )
        self.precision = getattr(network, "inference_dtype", parameter.dtype)
        self.tensor_kwargs = {"device": parameter.device, "dtype": self.precision}
        self.tensor_kwargs_fp32 = {"device": parameter.device, "dtype": torch.float32}
        self._param_count = sum(value.numel() for value in network.parameters())
        self.eval().requires_grad_(False)

    @property
    def network(self) -> torch.nn.Module:
        """The single registered network owner, also used by checkpointing."""
        return self.net

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return getattr(self.net, "inference_dtype", self.precision)

    @property
    def video_tokenizer(self) -> VideoTokenizerPort:
        if self.tokenizer_vision_gen is None:
            raise ValueError("Vision generation requires a loaded video tokenizer.")
        return self.tokenizer_vision_gen

    @property
    def text_tokenizer(self) -> PreTrainedTokenizerBase:
        return self.vlm_tokenizer

    @property
    def special_tokens(self) -> dict[str, int]:
        return self.llm_special_tokens

    @property
    def use_system_prompt(self) -> bool:
        return getattr(self, "_use_system_prompt_override", self.config.vlm_config.use_system_prompt)

    @use_system_prompt.setter
    def use_system_prompt(self, value: bool) -> None:
        self._use_system_prompt_override = value

    @property
    def architecture(self) -> dict[str, Any]:
        """Project effective shared model settings for inference request checks."""
        diffusion = self.config.diffusion_expert_config
        return {
            "latent_channel": self.config.state_ch,
            "latent_patch_size": diffusion.patch_spatial,
            "unified_3d_mrope_reset_spatial_ids": diffusion.unified_3d_mrope_reset_spatial_ids,
            "unified_3d_mrope_temporal_modality_margin": diffusion.unified_3d_mrope_temporal_modality_margin,
            "enable_fps_modulation": diffusion.enable_fps_modulation,
            "base_fps": diffusion.base_fps,
            "max_action_dim": self.config.max_action_dim,
            "video_temporal_causal": self.config.video_temporal_causal,
        }

    def tokenize_caption(self, text: str, *, system_prompt: str | None = None) -> list[int]:
        """Apply the loaded tokenizer's native chat template and prompt policy."""
        from cosmos_framework.data.reasoner.processors.qwen3_vl import tokenize_caption

        # The existing inference helper passes is_video=False for both T2I and
        # T2V. Preserve that prompt behavior, including explicit system prompts.
        return tokenize_caption(text, self.vlm_tokenizer, False, self.use_system_prompt, system_prompt)

    def _pack(
        self,
        plans: list[SequencePlan],
        text: list[list[int]],
        data: GenerationDataClean,
        timesteps: torch.Tensor,
    ) -> PackedSequence:
        """Use the canonical model-configured packing operation for sampling."""
        return self.pack_input_sequence(plans, text, data, timesteps.cpu())

    def _velocity(
        self,
        noise: list[torch.Tensor],
        timestep: torch.Tensor,
        text: list[list[int]],
        plans: list[SequencePlan],
        data: GenerationDataClean,
        action_states: list[torch.Tensor] | None = None,
        memory: MemoryState | None = None,
        sound_states: list[torch.Tensor] | None = None,
        action_timestep: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Predict vision velocity through the same denoiser used in training.
        ``sound_states`` (one ``[C, T]`` noisy sound latent per sample, sound requests) are packed as the sound tokens and
        their masked velocities follow the action ones (``sound_generation``).

        ``action_states`` (one ``[T, D_model]`` noisy action per sample, action modes with denoised
        actions) are packed as the action tokens and their masked velocities follow the vision ones.
        ``memory`` (the request-local text K/V state of ``text_kv_reuse``) is forwarded to ``denoise`` unchanged.
        ``action_timestep`` (``[B, 1]``, an independent action schedule) replaces the vision timestep the packer gives
        the noisy action tokens, as the original ``_get_velocity`` did (omni_mot_model.py ``_copy_timestep_to_template``).
        A request's packed-sequence template installed by the executor (``pack_templates``, selected by the identity
        of ``text``) stands in for the per-call pack: its noisy tokens and timesteps are refreshed in place, as the
        original's ``_update_inference_pack_template`` did.
        """
        assert data.x0_tokens_vision is not None
        vision = [value.reshape(clean.shape) for value, clean in zip(noise, data.x0_tokens_vision, strict=True)]
        packed_template = pack_templates.installed_template(self, text)
        if packed_template is None:
            noisy = dataclasses.replace(
                data,
                x0_tokens_vision=vision,
                x0_tokens_action=action_x0_tokens(action_states, data),
                x0_tokens_sound=sound_generation.sound_x0_tokens(sound_states, data),
            )
            packed = self._pack(plans, text, noisy, timestep)
        else:
            packed = packed_template
        assert packed.vision is not None
        # Preserve the original boundary: the solver's state remains fp32,
        # while the network receives only its selected inference precision.
        packed.vision.tokens = [value.to(device=self.device, dtype=self.dtype) for value in vision]
        if action_states:
            set_action_tokens(packed, action_states, data.action_domain_id, device=self.device, dtype=self.dtype)
        if sound_states:
            sound_generation.set_sound_tokens(packed, sound_states, device=self.device, dtype=self.dtype)

        if packed_template is None:
            _move_packed_sequence(packed, self.device)
        else:
            pack_templates.refresh_timesteps(packed, timestep, noisy_actions=bool(action_states))
        if action_timestep is not None:
            if not action_states or packed.action is None:
                raise ValueError("Independent action timestep requires noisy action tokens")
            pack_templates.copy_timestep(packed.action.timesteps, action_timestep)
        outputs = self.denoise(data_batch_packed=packed, memory=memory)
        velocity = []
        for predicted, condition_mask in zip(outputs["preds_vision"], packed.vision.condition_mask, strict=True):
            noisy_mask = 1.0 - condition_mask
            if noisy_mask.sum() > 0:
                predicted = predicted * noisy_mask.to(dtype=predicted.dtype, device=predicted.device)
            else:
                predicted = torch.zeros_like(predicted)
            velocity.append(predicted.reshape(-1))
        return (
            velocity
            + action_velocities(outputs, packed, data, action_states)
            + sound_generation.sound_velocities(outputs, packed, sound_states)
        )

    def set_precision(self) -> None:
        self.precision = PRECISION_TO_TORCH_DTYPE[self.config.precision]
        self.tensor_kwargs = {"device": DEVICE, "dtype": self.precision}
        self.tensor_kwargs_fp32 = {"device": DEVICE, "dtype": torch.float32}
        log.warning(f"OmniMoTModel: precision {self.precision}")

        # Disable TF32 for CUDA matrix multiplications since this may impact model quality.
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    def set_up_data_key(self) -> None:

        self.input_video_key = self.config.input_video_key  # by default it is video key for Video diffusion model
        self.input_image_key = self.config.input_image_key
        self.input_caption_key = self.config.input_caption_key

    @timer("OmniMoTModel: set_up_tokenizers")
    def set_up_tokenizers(self) -> None:
        """
        Variable names follow the naming convention:
        - tokenizer_<modality_type>_gen if used for generation branch
        - tokenizer_<modality_type>_und if used for understanding branch
        """
        # 1. Text tokenizer
        self.vlm_config = self.config.vlm_config

        # Keep the full processor handy for the I2V branch of
        # ``upsample_captions``: ``apply_chat_template`` on a multimodal
        # processor (e.g. ``Qwen3VLProcessor``) emits ``input_ids`` with
        # the image-placeholder tokens, plus the matched
        # ``pixel_values`` / ``image_grid_thw`` tensors that
        # ``generate_reasoner_text`` consumes for image-conditioned
        # prefill.  ``add_special_tokens`` modifies the tokenizer
        # in-place via ``add_tokens``, so ``_vlm_proc.processor.tokenizer``
        # already reflects the Cosmos3 ``<|vision_start|>`` /
        # ``<|vision_end|>`` additions; nothing else to plumb.  For
        # LLM-only configs (``LLMTokenizerProcessor``) this attribute
        # exists but ``apply_chat_template`` is not implemented, which
        # ``upsample_captions`` checks before driving the multimodal
        # path.

        # Annotated ``Any`` because the live processor is duck-typed
        # across ``Qwen3VLProcessor`` (carries ``apply_chat_template`` for
        # the multimodal path) and ``LLMTokenizerProcessor`` (text-only,
        # no ``apply_chat_template``); the upsampler's runtime branch on
        # ``callable(getattr(self.vlm_processor, "apply_chat_template", None))``
        # is the source of truth.  Without the annotation, basedpyright
        # narrows the ``lazy_instantiate`` overload return to
        # ``list[Unknown]`` and reports ``apply_chat_template`` missing.
        self.vlm_processor: Any = lazy_instantiate(self.vlm_config.tokenizer)

        vlm_tokenizer = self.vlm_processor.tokenizer
        vlm_tokenizer, special_tokens = add_special_tokens(vlm_tokenizer)
        self.vlm_tokenizer = vlm_tokenizer


        self.llm_special_tokens = special_tokens
        self.llm_special_tokens["eos_token_id"] = vlm_tokenizer.eos_token_id

        # 2. Vision tokenizer (images/videos) for generation. Reasoner-only
        # inference does not encode or decode generation latents, so it can
        # leave the VAE unloaded.
        self.tokenizer_vision_gen: VideoTokenizerPort | None = None
        if self.config.load_vision_tokenizer:
            self.tokenizer_vision_gen = lazy_instantiate(self.config.tokenizer)
            assert self.tokenizer_vision_gen.latent_ch == self.config.state_ch, (
                f"vision tokenizer latent_ch {self.tokenizer_vision_gen.latent_ch} != state_shape {self.config.state_ch}"
            )
            if hasattr(self.tokenizer_vision_gen, "reset_dtype"):
                self.tokenizer_vision_gen.reset_dtype()
        else:
            log.info("Vision tokenizer initialization skipped")

        # 2b. LiDAR VAE for the range-view stream, so one sample can carry camera clips
        # alongside LiDAR clips. Its latent_ch deliberately differs from state_ch: the
        # network gives LiDAR its own projections into and out of the sequence, which is
        # why lidar_state_ch has to agree with this VAE, not with state_ch.
        self.tokenizer_lidar_gen: VideoTokenizerPort | None = None
        if self.config.lidar_tokenizer is not None and self.config.load_vision_tokenizer:
            self.tokenizer_lidar_gen = lazy_instantiate(self.config.lidar_tokenizer)
            if self.config.lidar_state_ch is None:
                raise ValueError("lidar_state_ch must be set when lidar_tokenizer is configured.")
            if self.tokenizer_lidar_gen.latent_ch != self.config.lidar_state_ch:
                raise ValueError(
                    f"LiDAR tokenizer latent_ch {self.tokenizer_lidar_gen.latent_ch} != "
                    f"lidar_state_ch {self.config.lidar_state_ch}; the LiDAR projection heads are sized "
                    "from lidar_state_ch, so a mismatch would silently project the wrong width."
                )
            if self.config.lidar_fps is None or self.config.lidar_fps <= 0:
                raise ValueError(
                    f"lidar_fps must be a positive sweep rate when lidar_tokenizer is configured, got "
                    f"{self.config.lidar_fps}. Without it the packer has no way to convert a LiDAR "
                    "latent index into seconds and would silently place sweeps on the camera's rate."
                )
            if hasattr(self.tokenizer_lidar_gen, "reset_dtype"):
                self.tokenizer_lidar_gen.reset_dtype()
            log.info(f"LiDAR tokenizer initialized: {type(self.tokenizer_lidar_gen).__name__}")

        # 2c. Radar VAE for the BEV stream, a third sensor alongside camera and LiDAR and
        # standing to the sequence exactly as LiDAR does. Its latent_ch is as wide as the
        # LiDAR VAE's, but the network sizes the radar projections from radar_state_ch, so
        # that is the field this VAE has to agree with.
        self.tokenizer_radar_gen: VideoTokenizerPort | None = None
        if self.config.radar_tokenizer is not None and self.config.load_vision_tokenizer:
            self.tokenizer_radar_gen = lazy_instantiate(self.config.radar_tokenizer)
            if self.config.radar_state_ch is None:
                raise ValueError("radar_state_ch must be set when radar_tokenizer is configured.")
            if self.tokenizer_radar_gen.latent_ch != self.config.radar_state_ch:
                raise ValueError(
                    f"Radar tokenizer latent_ch {self.tokenizer_radar_gen.latent_ch} != "
                    f"radar_state_ch {self.config.radar_state_ch}; the radar projection heads are sized "
                    "from radar_state_ch, so a mismatch would silently project the wrong width."
                )
            if self.config.radar_fps is None or self.config.radar_fps <= 0:
                raise ValueError(
                    f"radar_fps must be a positive cycle rate when radar_tokenizer is configured, got "
                    f"{self.config.radar_fps}. Without it the packer has no way to convert a radar "
                    "latent index into seconds and would silently place scans on the camera's rate."
                )
            if hasattr(self.tokenizer_radar_gen, "reset_dtype"):
                self.tokenizer_radar_gen.reset_dtype()
            log.info(f"Radar tokenizer initialized: {type(self.tokenizer_radar_gen).__name__}")

        # 3. Sound/audio tokenizer (optional)
        if self.config.sound_gen:
            assert self.config.sound_tokenizer is not None, "sound_tokenizer must be provided when sound_gen is True"
            self.tokenizer_sound_gen = lazy_instantiate(self.config.sound_tokenizer)
            assert self.config.sound_dim is not None, "sound_dim must be provided when sound_gen is True"
            assert self.tokenizer_sound_gen.latent_ch == self.config.sound_dim, (
                f"sound tokenizer latent_ch {self.tokenizer_sound_gen.latent_ch} != sound_dim {self.config.sound_dim}"
            )
            # The augmentor derives the synchronized sound prefix from config.sound_latent_fps (dataloader
            # workers never see the tokenizer); pin it to the tokenizer so training and inference agree.
            assert (
                self.config.sound_latent_fps * self.tokenizer_sound_gen.temporal_compression_factor
                == self.tokenizer_sound_gen.sample_rate
            ), (
                f"sound_latent_fps {self.config.sound_latent_fps} != sample_rate/hop "
                f"{self.tokenizer_sound_gen.sample_rate}/{self.tokenizer_sound_gen.temporal_compression_factor}"
            )
            if hasattr(self.tokenizer_sound_gen, "reset_dtype"):
                self.tokenizer_sound_gen.reset_dtype()
            log.info(f"Sound tokenizer initialized: {type(self.tokenizer_sound_gen).__name__}")
        else:
            self.tokenizer_sound_gen = None



    def build_net(
        self,
        dtype: torch.dtype,
        *,
        mp_policy: MixedPrecisionPolicy | None = None,
        lora_enabled: bool | None = None,
    ) -> torch.nn.Module:
        """Build the VFM network, parallelize it, and materialize it on device.

        Args:
            dtype: dtype the network's parameters and buffers are *stored* in -- what the
                optimizer steps and what the checkpoint holds. With ``mp_policy`` this is
                the FSDP master dtype and is higher precision than the compute dtype.
            mp_policy: FSDP2 mixed-precision policy (see :func:`parallelize_model`).
                ``None`` runs forward/backward in ``dtype`` itself.
            lora_enabled: Override for ``config.lora_enabled``.
        """
        # Build model network and parallelize it.
        lora_enabled = self.config.lora_enabled if lora_enabled is None else lora_enabled
        from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
            configure_moe_grouped_gemm,
        )
        from cosmos_framework.runtime.assembly import build_from_manifest, parallelize_model

        with torch.device("meta"):

            # (i.e., roughly [0, num_train_timesteps]). The MoT network expects to internally
            # rescale timesteps before embedding; avoid hard-coding 1e-3 by computing it from
            # the configured scheduler resolution in the manifest's existing from_config.
            # Sample LBL guards and sound generation parameters remain in that constructor.
            net = build_from_manifest(
                self.config, "cosmos_framework.runtime.manifests.mot.MOT_MANIFEST"
            )
            net.pad_for_cuda_graphs = self.config.compile.use_cuda_graphs

            # Inject LoRA BEFORE FSDP wrap, while still on meta device. The
            # injector must see unsharded Linear shapes; injecting post-FSDP causes
            # lora_B to be created at the per-rank shard size and crashes at
            # forward time. See `OmniMoTModel.add_lora` for details.
            if lora_enabled:
                net = self.add_lora(
                    net,
                    lora_rank=self.config.lora_rank,
                    lora_alpha=self.config.lora_alpha,
                    lora_target_modules=self.config.lora_target_modules,
                    lora_expert_rank=self.config.lora_expert_rank,
                    lora_expert_alpha=self.config.lora_expert_alpha,
                )

        # Swap ModelOpt FP8 linears BEFORE FSDP wrap and materialization, for the
        # same reason LoRA is injected early. `fully_shard` wraps the whole network
        # into one parameter group, so a linear replaced afterwards leaves the group
        # holding a stale parameter; and `to_empty` below is what sets peak memory,
        # which at bf16 shapes exceeds a single 80 GB device for a Super-class model.
        if self.config.quantization.modelopt_fp8_checkpoint_path:
            swap_modelopt_fp8_linears_on_meta(net, self.config.quantization.modelopt_fp8_target_fqns)

        cpu_net = self.config.parallelism.inference_cpu_initialization
        if cpu_net:
            if not self.config.parallelism.enable_inference_mode or (
                self.parallel_dims is not None and self.parallel_dims.dp_enabled
            ):
                raise ValueError("CPU offload requires unsharded inference")
            if self.config.quantization.method or lora_enabled:
                raise ValueError("CPU offload does not support runtime quantization or LoRA")
            if self.config.quantization.mixed_precision_w8a16_cache != "none":
                raise ValueError("CPU offload requires mixed_precision_w8a16_cache='none'")
            if self.config.joint_attn_implementation != "two_way" or self.config.video_temporal_causal:
                raise ValueError("CPU offload requires non-causal two_way attention")
            reject_unsupported_offload_network(net)
            if not getattr(net.language_model.model, "include_gen_pathway", True):
                raise ValueError("CPU offload requires a combined reasoner/generator checkpoint")
            if any(layer.self_attn.k_norm_und_for_gen is not None for layer in net.language_model.model.layers):
                raise ValueError("CPU offload does not support generation-specific text K normalization")
        self.install_attention_dispatch(net)

        # Cast while still on meta (free -- no data to convert) and BEFORE sharding: each
        # FSDP2 unit records its parameters' dtype as it is built, so a cast afterwards
        # would leave ``mp_policy.reduce_dtype`` disagreeing with the sharded params.
        net = net.to(dtype=dtype)
        if (storage := getattr(self, "checkpoint_load_guard", None)) is not None:
            storage.prepare(net, self.config, mp_policy)

        if self.config.parallelism.fsdp_cpu_offload and DEVICE == Device.CUDA:
            # Initialize nonpersistent buffers before FSDP wrapping. Parameters
            # are still meta; apply_fsdp() materializes one decoder block at a
            # time, bounding the construction peak to one complete block. Their
            # storage is intentionally uninitialized until the required complete
            # checkpoint load populates every parameter.
            net.init_weights(buffer_device=DEVICE)

        # The routed experts' grouped GEMM (``config.moe.grouped_gemm``), set on this network's experts only, before
        # compile so the compiled forward sees the choice. Where quack cannot run, it falls back to torch with a
        # warning.
        configure_moe_grouped_gemm(net, self.config.moe.grouped_gemm)

        parallelism = self.config.parallelism
        # The EP backend settings apply only with EP on (a HybridEP recipe run at EP1 keeps them unvalidated);
        # configs saved before they existed read the defaults.
        ep_backend_config = (
            expert_parallel_backend_config(parallelism)
            if self.parallel_dims is not None and self.parallel_dims.ep_enabled
            else None
        )
        net = parallelize_model(
            net,
            parallel_dims=self.parallel_dims,
            compile_config=self.config.compile,
            ac_config=self.config.activation_checkpointing,
            attention_io_layout=getattr(self.config, "attention_io_layout", "sequence_sharded"),
            mp_policy=mp_policy,
            ep_backend_config=ep_backend_config,
        )

        with timer("meta to cuda and broadcast model states"):
            if cpu_net:
                materialize_inference_net_on_cpu(net, buffer_device=torch.device(DEVICE))
            elif self.config.parallelism.fsdp_cpu_offload:
                from cosmos_framework.runtime.manifests.mot import materialize_non_offloaded_state

                materialize_non_offloaded_state(net, device=DEVICE)
            else:
                net.to_empty(device=DEVICE)  # parameters and buffers: [*shape]
            if DEVICE == Device.CUDA and not cpu_net:
                # Weight initialization is not needed for other devices (cpu,
                # meta), since they are only for checkpoint conversion and smoke
                # tests.
                if not self.config.parallelism.fsdp_cpu_offload:
                    net.init_weights(buffer_device=DEVICE)
                if lora_enabled:
                    self._init_lora_weights_post_materialization(net)

        return net

    def load_pretrained_model_if_needed(
        self,
        *,
        has_resumable_checkpoint: bool,
        has_load_path: bool,
    ) -> None:
        """Conditionally seed pretrained understanding/reasoner weights at startup.

        OmniMoT has two weight groups: the understanding/reasoner pathway (the
        ``language_model`` backbone, e.g. Qwen3-VL / Cosmos-Reason) and the
        generation pathway (the diffusion MoE experts). This hook runs after the
        model is built and after DCP has had a chance to restore a checkpoint. It
        decides (a) whether the understanding weights still need to be seeded from
        the pretrained HuggingFace source, and (b) whether those weights must be
        copied into the generation pathway.

        Args:
            has_resumable_checkpoint: A ``latest_checkpoint.txt`` exists in the
                load directory, i.e. DCP has already restored the full model from a
                mid-run checkpoint. The understanding weights are normally present
                in such a checkpoint, so the HF load is skipped -- unless
                ``exclude_reasoner_weights_from_checkpoint`` is set, in which case
                those weights were never checkpointed and must be re-seeded here.
            has_load_path: ``checkpoint.load_path`` is set, i.e. DCP has loaded the
                full model from a warm-start path. The understanding weights are
                still re-seeded from HF (e.g. to swap Qwen3-VL -> Cosmos-Reason),
                but the understanding->generation copy is skipped because the
                generation pathway was already populated from ``load_path``.

        The gates combine into three startup scenarios:
          1. Fresh init (neither gate set): seed understanding weights from HF and
             copy them into the generation pathway.
          2. Warm-start (``has_load_path`` only): re-seed understanding weights,
             skip the understanding->generation copy.
          3. Resume (``has_resumable_checkpoint`` set): skip everything, unless
             ``exclude_reasoner_weights_from_checkpoint`` forces re-seeding the
             understanding weights (the copy is still skipped).
        """
        # A checkpoint of any kind (mid-run resume or warm-start load_path) means
        # the generation pathway is already populated, so the understanding->
        # generation copy further below must be skipped.
        has_checkpoint = has_resumable_checkpoint or has_load_path

        pretrained_weights = self.vlm_config.pretrained_weights

        if self.config.exclude_reasoner_weights_from_checkpoint and not pretrained_weights.enabled:
            raise ValueError(
                "Reasoner weights must be loaded from pretrained checkpoint when "
                "exclude_reasoner_weights_from_checkpoint is True. However, "
                "pretrained_weights.enabled is set to False."
            )

        # Seed understanding weights from HF only when the source is enabled and
        # either there is no resumable checkpoint to restore them from, or they
        # were deliberately excluded from the checkpoint (so it cannot contain
        # them and they must be reloaded from the pretrained source).
        load_pretrained_weights = pretrained_weights.enabled and (
            self.config.exclude_reasoner_weights_from_checkpoint or not has_resumable_checkpoint
        )
        if not load_pretrained_weights:
            return

        # Load the language_model (understanding/reasoner backbone) safetensors
        # into the given net, respecting the active parallelism layout.
        def _load_language_model(net: torch.nn.Module):
            from cosmos_framework.checkpoint.formats.huggingface import (
                load_language_model as load_language_model_safetensors,
            )

            load_language_model_safetensors(
                model=net.language_model,
                checkpoint_path=pretrained_weights.backbone_path,
                credential_path=pretrained_weights.credentials_path,
                parallel_dims=self.parallel_dims,
                checkpoint_format=pretrained_weights.checkpoint_format,
            )

        log.info(f"Loading reasoner pathway weights from {pretrained_weights.backbone_path}")
        _load_language_model(self.net)
        # Keep the EMA copy in sync with the freshly seeded understanding weights.
        if self.config.ema.enabled:
            _load_language_model(self.net_ema)
        log.info("Successfully loaded reasoner pathway weights.")

        # Copy understanding -> generation only on a truly fresh init: the config
        # must request it and no checkpoint (resume or warm-start) may have already
        # populated the generation pathway.
        load_pretrained_diffusion_weights = (
            self.config.diffusion_expert_config.load_weights_from_pretrained and not has_checkpoint
        )
        if not load_pretrained_diffusion_weights:
            log.info("Skipping diffusion pathway weights copying.")
            return

        # init_moe() copies the understanding-pathway weights into the generation
        # (diffusion MoE) experts so generation starts from the pretrained backbone.
        log.info("Copying understanding pathway weights to generation pathway.")
        self.net.language_model.init_moe()
        if self.config.ema.enabled:
            self.net_ema.language_model.init_moe()
        log.info("Successfully copied understanding pathway weights to generation pathway.")

    @timer("OmniMoTModel: set_up_model")
    def set_up_model(self):
        from cosmos_framework.callbacks.param_count import count_params
        from cosmos_framework.runtime.manifests.mot_training import (
            collect_modality_parameter_activity,
            uses_aux_loss_free_load_balancing,
            uses_ema_router_bias,
        )
        from cosmos_framework.trainer.optimization.ema import DTensorFastEmaModelUpdater

        assert hasattr(self, "parallel_dims"), "parallel_dims must be set"
        config = self.config

        with timer("Creating PyTorch model and ema if enabled"):
            master_dtype, mp_policy = _get_master_dtype_and_mp_policy(config, self.precision)
            self.net = self.build_net(dtype=master_dtype, mp_policy=mp_policy)
            self._param_count = count_params(self.net, verbose=False)
            self._modality_parameter_activity_by_id: dict[int, Any] = collect_modality_parameter_activity(self.net)
            registered_modalities = {
                modality
                for activity in self._modality_parameter_activity_by_id.values()
                for modality in activity.modalities
            }
            unknown_modalities = registered_modalities - (set(MODALITIES) | {"vision"})
            if unknown_modalities:
                raise ValueError(
                    f"Modality parameter activity references unknown streams: {sorted(unknown_modalities)}."
                )

            self._uses_aux_loss_free_load_balancing: bool = uses_aux_loss_free_load_balancing(self.net)
            self._uses_ema_router_bias: bool = uses_ema_router_bias(self.net)

            if config.ema.enabled:
                self.net_ema = self.build_net(dtype=torch.float32)
                self.net_ema.requires_grad_(False)

                self.net_ema_worker = DTensorFastEmaModelUpdater()


                s = config.ema.rate
                self.ema_exp_coefficient = np.roots([1, 7, 16 - s**-2, 12 - s**-2]).real.max()

                self.net_ema_worker.copy_to(src_model=self.net, tgt_model=self.net_ema)

        self.set_up_memory()

        torch.cuda.empty_cache()

    def install_attention_dispatch(self, net: torch.nn.Module) -> None:
        """Install a custom attention dispatch function on the network.

        Called during ``build_net()`` after the network is constructed but
        before parallelization.  The base implementation is a no-op;
        ``OmniMoTCausalModel`` overrides this to install
        ``dispatch_attention_with_memory`` on every attention layer.
        """
        pass

    def set_up_memory(self) -> None:
        """Initialize memory state used during training (e.g. KV caches).

        The base implementation is a no-op.  ``OmniMoTCausalModel`` overrides
        this to allocate a KV cache.
        """
        pass

    def set_up_parallelism(self) -> None:
        """Set up the fsdp for the model."""
        self.parallel_dims = ParallelDims(
            ep=self.config.parallelism.expert_parallel_shard_degree,
            # Configs saved before the expert data-parallel degrees existed lack them; use their defaults.
            dp_shard_with_ep=getattr(self.config.parallelism, "expert_data_parallel_shard_degree", -1),
            dp_replicate_with_ep=getattr(self.config.parallelism, "expert_data_parallel_replicate_degree", 1),
            enable_inference_mode=self.config.parallelism.enable_inference_mode,
            fsdp_cpu_offload=self.config.parallelism.fsdp_cpu_offload,
            fsdp_cpu_offload_blocks=getattr(self.config.parallelism, "fsdp_cpu_offload_blocks", None),
            fsdp_separate_reasoner_mlp=self.config.parallelism.fsdp_separate_reasoner_mlp,
            world_size=torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
            dp_shard=self.config.parallelism.data_parallel_shard_degree,
            dp_replicate=self.config.parallelism.data_parallel_replicate_degree,
            cfgp=self.config.parallelism.cfg_parallel_shard_degree,
            cp=self.config.parallelism.context_parallel_shard_degree,
            lb=self.config.parallelism.vae_load_balance_group_size,
        )
        self.parallel_dims.build_meshes(device_type=DEVICE)
        # Shares the per-sample work every rank of an inference replica would otherwise repeat
        # (sensor media loads, VAE encode and decode); None outside a multi-rank replica.
        self.replica_partitioner = ReplicaPartitioner.from_parallel_dims(self.parallel_dims, device=DEVICE)

    # ------------------------ sequence representation ------------------------

    def _validate_multiview_action_rows(self, sequence_plans: list[SequencePlan]) -> None:
        """Refuse action rows that the multiview mask would time elsewhere than mRoPE places them.

        :meth:`pack_input_sequence` calls this for every pack that multiview attention lays out. The network's
        mask items (``model/mot/network.py``'s ``_multiview_sensor_mask_items``) time action row ``r`` at video
        frame ``r + 1`` whatever the plan says, so every plan must start its action rows there
        (:func:`validate_multiview_action_start_frame_offset`). A pipeline whose network times some packs' action
        rows from another frame, with mask items of its own, overrides this to check those packs against that timing.
        A/B (``mask.action_pattern`` ``cross_view`` / ``own_view``) instead consume the physical timestamps retained by
        the packer, including the plan's actual offset.
        """
        if self.config.multiview_attention.mask.action_pattern == "legacy":
            validate_multiview_action_start_frame_offset(sequence_plans)
        elif any(plan.has_action and plan.action_start_frame_offset < 0 for plan in sequence_plans):
            raise ValueError("Action timestamps require a nonnegative start frame offset")

    def pack_input_sequence(
        self,
        sequence_plans: list[SequencePlan],
        input_text_indexes: list[list[int]],
        gen_data_clean: GenerationDataClean,
        input_timesteps: torch.Tensor,
        include_end_of_generation_token: bool = False,
        skip_text_tokens: bool = False,
        initial_mrope_temporal_offset: int | float = 0,
    ) -> PackedSequence:
        """Wrap ``pack_input_sequence`` with all config-derived args pre-filled.

        Centralises the config-derived positional/embedding args so callers only
        supply the four per-call arguments (sequence_plans, text tokens, data, timesteps)
        plus three optional flags.
        """
        assert self.tokenizer_vision_gen is not None
        # Check source clocks before packing's fallback hides missing FPS. The
        # attention path only applies multiview windows to packs with explicit layouts.
        # The same packs must start their action rows where the multiview mask times them
        # (_validate_multiview_action_rows); two-way attention keeps any action offset. So does a
        # sample without sensor layout of its own: multiview attention describes it as one
        # whole-sample item, which times none of its action rows, so only the samples that keep
        # their sensor items are checked.
        if self.config.joint_attn_implementation == "multiview" and (
            gen_data_clean.num_views_per_vision_item is not None
            or gen_data_clean.num_lidar_items_per_sample is not None
            or gen_data_clean.num_radar_items_per_sample is not None
        ):
            validate_cross_view_fps(sequence_plans, gen_data_clean)
            layout_flags = gen_data_clean.sample_has_sensor_layout
            self._validate_multiview_action_rows(
                sequence_plans
                if layout_flags is None
                else [plan for plan, has_layout in zip(sequence_plans, layout_flags, strict=True) if has_layout]
            )
        packed = pack_input_sequence(
            sequence_plans=sequence_plans,
            input_text_indexes=input_text_indexes,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps,
            special_tokens=self.llm_special_tokens,
            latent_patch_size=self.config.diffusion_expert_config.patch_spatial,
            lidar_patch_spatial_hw=self.config.diffusion_expert_config.lidar_patch_spatial_hw,
            radar_patch_spatial_hw=self.config.diffusion_expert_config.radar_patch_spatial_hw,
            skip_text_tokens=skip_text_tokens,
            include_end_of_generation_token=include_end_of_generation_token,
            unified_3d_mrope_reset_spatial_ids=self.config.diffusion_expert_config.unified_3d_mrope_reset_spatial_ids,
            unified_3d_mrope_temporal_modality_margin=self.config.diffusion_expert_config.unified_3d_mrope_temporal_modality_margin,
            enable_fps_modulation=self.config.diffusion_expert_config.enable_fps_modulation,
            base_fps=float(self.config.diffusion_expert_config.base_fps),
            sound_base_temporal_compression_factor=self.config.diffusion_expert_config.sound_base_temporal_compression_factor,
            temporal_compression_factor=self.tokenizer_vision_gen.temporal_compression_factor,
            lidar_temporal_compression_factor=(
                self.tokenizer_lidar_gen.temporal_compression_factor if self.tokenizer_lidar_gen is not None else None
            ),
            radar_temporal_compression_factor=(
                self.tokenizer_radar_gen.temporal_compression_factor if self.tokenizer_radar_gen is not None else None
            ),
            vision_temporal_position_mode=self.config.diffusion_expert_config.vision_temporal_position_mode,
            video_temporal_causal=self.config.video_temporal_causal,
            action_dim=self.config.max_action_dim,
            initial_mrope_temporal_offset=initial_mrope_temporal_offset,
        )
        return packed

    def _get_temporal_positions_vision(
        self,
        raw_state_vision: list[torch.Tensor],
        x0_tokens_vision: list[torch.Tensor],
        num_views_per_vision_item: list[int] | None = None,
    ) -> list[torch.Tensor] | None:
        """Return optional per-latent temporal coordinates for vision tokens.

        Multiview items are currently flattened camera-major. Compute UniAE
        positions for one independently encoded camera clip, retain explicit
        view/time axes, and flatten them in the same order as the latents. A
        future timestamp-major layout only needs to transpose those two axes
        before flattening.
        """
        mode = self.config.diffusion_expert_config.vision_temporal_position_mode
        if mode == "latent_index":
            return None
        if mode != "uniae_source_right_edge":
            raise ValueError(
                "Unsupported vision_temporal_position_mode: "
                f"{mode}. Expected 'latent_index' or 'uniae_source_right_edge'."
            )

        assert self.tokenizer_vision_gen is not None
        # Alignment with the vision items was checked by _validate_and_get_num_views against
        # the same list raw_state_vision is built one-to-one from; the strict zip below is
        # the backstop for any other caller.
        if num_views_per_vision_item is None:
            num_views_per_vision_item = [1] * len(raw_state_vision)

        temporal_positions_vision: list[torch.Tensor] = []
        for raw_state_vision_i, x0_tokens_vision_i, num_views in zip(
            raw_state_vision,
            x0_tokens_vision,
            num_views_per_vision_item,
            strict=True,
        ):
            if raw_state_vision_i.dim() == 5:
                num_pixel_frames = int(raw_state_vision_i.shape[2])
            elif raw_state_vision_i.dim() == 4:
                num_pixel_frames = int(raw_state_vision_i.shape[1])
            else:
                raise ValueError(
                    "raw_state_vision items must have shape [B,C,T,H,W] or [C,T,H,W], "
                    f"got shape {tuple(raw_state_vision_i.shape)}."
                )
            num_latent_frames = int(x0_tokens_vision_i.shape[2])
            frame_h = int(raw_state_vision_i.shape[-2])
            frame_w = int(raw_state_vision_i.shape[-1])
            resolution = get_vision_data_resolution((frame_h, frame_w))

            if num_views > 1:
                # Views are camera-major along T and all equal length, so the per-view pixel
                # count follows from the item itself; get_data_and_condition has already
                # cross-checked that split against the dataloader's num_video_frames_per_view.
                if num_pixel_frames % num_views != 0:
                    raise ValueError(
                        "Multiview vision length must be divisible by num_views when computing temporal "
                        f"positions: got T={num_pixel_frames}, num_views={num_views}."
                    )
                frames_per_view = num_pixel_frames // num_views
                if num_latent_frames % num_views != 0:
                    raise ValueError(
                        "Multiview latent length must be divisible by num_views when computing temporal positions: "
                        f"got T={num_latent_frames}, num_views={num_views}."
                    )
                latent_frames_per_view = num_latent_frames // num_views
                temporal_positions_per_view = self.tokenizer_vision_gen.get_latent_temporal_positions(
                    num_pixel_frames=frames_per_view,
                    resolution=resolution,
                    num_latent_frames=latent_frames_per_view,
                )  # [T_latent_view]
                if temporal_positions_per_view is None:
                    raise ValueError(
                        f"{type(self.tokenizer_vision_gen).__name__} does not support "
                        f"vision_temporal_position_mode={mode}."
                    )
                if temporal_positions_per_view.shape[0] != latent_frames_per_view:
                    raise ValueError(
                        "Vision temporal position count must match latent frames per view: "
                        f"got {temporal_positions_per_view.shape[0]} positions for "
                        f"{latent_frames_per_view} latent frames."
                    )
                temporal_positions_by_view = temporal_positions_per_view.unsqueeze(0).expand(
                    num_views, -1
                )  # [V,T_latent_view]
                temporal_positions = temporal_positions_by_view.reshape(-1)  # [V*T_latent_view]
            else:
                temporal_positions = self.tokenizer_vision_gen.get_latent_temporal_positions(
                    num_pixel_frames=num_pixel_frames,
                    resolution=resolution,
                    num_latent_frames=num_latent_frames,
                )  # [T_latent]

            if temporal_positions is None:
                raise ValueError(
                    f"{type(self.tokenizer_vision_gen).__name__} does not support vision_temporal_position_mode={mode}."
                )
            if temporal_positions.shape[0] != num_latent_frames:
                raise ValueError(
                    "Vision temporal position count must match latent frames: "
                    f"got {temporal_positions.shape[0]} positions for {num_latent_frames} latent frames."
                )
            temporal_positions = temporal_positions.to(
                device=x0_tokens_vision_i.device,
                dtype=torch.float32,
            )  # [T_latent]
            temporal_positions_vision.append(temporal_positions)
        return temporal_positions_vision

    # ------------------------ representation preparation ------------------------

    def _remove_padding_from_latent(
        self, x0_tokens_vision: list[torch.Tensor], frame_size: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        """
        Remove reflection padding from encoded latent vision tokens.

        Each sample in the batch may have different original dimensions, so we process
        each sample individually and return a list of latents with varying spatial sizes.

        The padding coordinates are scaled down by the spatial compression factor since
        we're operating in latent space.

        Args:
            x0_tokens_vision (list[torch.Tensor]): List of encoded latent tensors,
                each of shape (1, C, T, H_latent, W_latent)
                where H_latent, W_latent include scaled padding.
            frame_size (list[torch.Tensor]): List of tensors, each of shape (1,4) or (4,) containing
                [target_h, target_w, orig_h, orig_w] for each sample (in pixel space).

        Returns:
            list[torch.Tensor]: List of cropped latent tokens, each of shape (1, C, T, H_latent_cropped, W_latent_cropped).
                Each element may have different spatial sizes based on original image dimensions.
        """
        batch_size = len(x0_tokens_vision)
        spatial_factor = self.tokenizer_vision_gen.spatial_compression_factor
        cropped_latents = []
        for i in range(batch_size):
            # frame_size: [target_h, target_w, orig_h, orig_w] in pixel space
            # Normalize: frame_size[i] may be (1, 4) from IterativeJointDataLoader
            # or (4,) when loaded from safetensors in the eval/export path.
            fs = frame_size[i]
            if fs.dim() == 2:
                fs = fs[0]
            orig_h = int(fs[2].item())
            orig_w = int(fs[3].item())

            # Scale to latent space
            if orig_h // spatial_factor == 0 or orig_w // spatial_factor == 0:
                log.warning(
                    f"Zero-sized latent found: orig_h: {orig_h}, orig_w: {orig_w}, spatial_factor: {spatial_factor}"
                )

            orig_h_latent = max(orig_h // spatial_factor, 1)
            orig_w_latent = max(orig_w // spatial_factor, 1)

            # Crop to remove padding: x0_tokens_vision[i] shape is (1, C, T, H, W)
            cropped_latent = x0_tokens_vision[i][:, :, :, :orig_h_latent, :orig_w_latent].contiguous()
            cropped_latents.append(cropped_latent)

        return cropped_latents

    @torch.no_grad()
    def forward(self, xt, t):
        pass

    @staticmethod
    def _unwrap_vision_item(item: Any) -> torch.Tensor:
        """Return the tensor backing one flattened vision item.

        Samples owning several vision items are flattened upstream, but a sample owning
        exactly one can still arrive wrapped in a length-1 list: that flattening is decided
        batch-wide, so it does not run unless some sample has more than one item.
        """
        if isinstance(item, (list, tuple)):
            if len(item) != 1:
                raise ValueError(
                    f"Single-item multiview samples must contain exactly one vision tensor, got {len(item)}."
                )
            item = item[0]
        if not isinstance(item, torch.Tensor):
            raise TypeError(f"Multiview vision items must be tensors, got {type(item).__name__}.")
        return item

    @staticmethod
    def _validate_and_get_num_views(
        data_batch: dict[str, Any],
        media_key: str,
        num_vision_items_per_sample: list[int] | None,
        batch_size: int,
    ) -> list[int] | None:
        """Align per-sample camera counts with flattened vision items, or None if not multiview.

        This is where the dataloader's declared ``num_video_frames_per_view`` meets the actual
        pixels. Everything downstream derives a view's length as ``T // num_views``, which this
        check makes exact; without it a stale per-view length would silently misalign latents
        against the mRoPE grid that sequence packing builds from that same field. Validating
        here also fails before any VAE work rather than partway through encoding a batch.
        """
        if "enable_per_camera_vae_encoding" not in data_batch:
            return None

        sample_n_views = read_positive_int_metadata(data_batch, "sample_n_views", expected_count=batch_size)
        sample_frames_per_view = read_positive_int_metadata(
            data_batch,
            "num_video_frames_per_view",
            expected_count=batch_size,
        )
        if sample_n_views is None or sample_frames_per_view is None:
            raise ValueError(
                "sample_n_views and num_video_frames_per_view are required when per-camera VAE encoding is enabled."
            )

        vision_item_counts = (
            num_vision_items_per_sample if num_vision_items_per_sample is not None else [1] * batch_size
        )
        if len(vision_item_counts) != batch_size:
            raise ValueError(
                "num_vision_items_per_sample must align with the packed batch: "
                f"got {len(vision_item_counts)} counts for batch size {batch_size}."
            )

        num_views_per_vision_item: list[int] = []
        frames_per_vision_item: list[int | None] = []
        camera_flags = data_batch["enable_per_camera_vae_encoding"]
        for sample_idx, num_vision_items in enumerate(vision_item_counts):
            if num_vision_items < 0:
                raise ValueError(f"Vision item counts must be nonnegative, got {vision_item_counts}.")
            num_views_per_vision_item.extend([sample_n_views[sample_idx]] * num_vision_items)
            frames = sample_frames_per_view[sample_idx]
            if (
                num_vision_items > 1
                and "sample_is_image" in data_batch
                and sample_n_views[sample_idx] == 1
                and isinstance(camera_flags, (list, tuple))
                and not camera_flags[sample_idx]
            ):
                # The single-view target owns the sample duration. Each reference uses its own T.
                frames_per_vision_item.extend([None] * (num_vision_items - 1))
                frames_per_vision_item.append(frames)
            else:
                frames_per_vision_item.extend([frames] * num_vision_items)

        vision_items = data_batch[media_key]
        if len(num_views_per_vision_item) != len(vision_items):
            raise ValueError(
                "Multiview VAE metadata must align with the flattened vision items: "
                f"got {len(num_views_per_vision_item)} view counts for {len(vision_items)} vision items."
            )
        for item, num_views, frames_per_view in zip(
            vision_items,
            num_views_per_vision_item,
            frames_per_vision_item,
            strict=True,
        ):
            # T is the first of the trailing (T, H, W) dims for both the [C,V*T,H,W] and
            # [B,C,V*T,H,W] layouts an item can still be in at this point.
            state = MoTPipeline._unwrap_vision_item(item)
            actual_frames = int(state.shape[state.ndim - 3])
            if actual_frames < 1 or (frames_per_view is not None and actual_frames != num_views * frames_per_view):
                raise ValueError(
                    "Multiview vision length must equal num_views * frames_per_view: "
                    f"got T={actual_frames}, num_views={num_views}, frames_per_view={frames_per_view}."
                )
        return num_views_per_vision_item

    def _require_lidar_tokenizer(self) -> VideoTokenizerPort:
        """Return the LiDAR VAE, or say which config knob is missing."""
        if self.tokenizer_lidar_gen is None:
            raise ValueError(
                "This batch carries a LiDAR stream, but no LiDAR tokenizer is loaded. "
                "Set lidar_tokenizer and lidar_state_ch on the model config."
            )
        return self.tokenizer_lidar_gen

    def _require_radar_tokenizer(self) -> VideoTokenizerPort:
        """Return the radar VAE, or say which config knob is missing."""
        if self.tokenizer_radar_gen is None:
            raise ValueError(
                "This batch carries a radar stream, but no radar tokenizer is loaded. "
                "Set radar_tokenizer and radar_state_ch on the model config."
            )
        return self.tokenizer_radar_gen

    def _normalize_uint8_vision_item(self, state: torch.Tensor) -> torch.Tensor:
        """Move one uint8 vision item to the model device as fp32 and normalize it to ``[-1,1]``."""
        return normalize_uint8_item(state, self.tensor_kwargs_fp32)

    def _encode_vision_item(
        self,
        state: torch.Tensor,
        *,
        num_views: int,
    ) -> torch.Tensor:  # state: [B,C,T,H,W] or [C,T,H,W], returns [...,C_latent,T_latent,H_latent,W_latent]
        """Encode one vision item, normalizing camera-major views independently.

        ``state`` packs ``num_views`` equal-length clips along T, so each view's pixel
        length is ``T // num_views``; ``get_data_and_condition`` has already cross-checked
        that split against the dataloader's ``num_video_frames_per_view``. uint8 camera
        clips are converted to fp32 and normalized per view so the full multiview tensor is
        never materialized. Floating-point clips are already tokenizer-native and are
        encoded as-is: pre-normalized single-view items, and LiDAR range clips (V0
        range+intensity or V1 metric three-channel).

        Kept on the model rather than moved onto :class:`SensorEncoder` because it is the
        per-item seam: :meth:`seeded_vision_item_encode` wraps each call in its item's seeded
        RNG stream, and tests substitute it on stub owners, so every unbalanced encode has to
        keep flowing through it.

        ``num_views`` is trusted as-is: callers derive it from ``_validate_and_get_num_views``,
        which has already checked it is positive and divides the item's frame count evenly.
        """
        if num_views == 1:
            # Single view: encode the item directly, no split/concat needed.
            encode_input = (  # [...,C,T,H,W]
                state if torch.is_floating_point(state) else self._normalize_uint8_vision_item(state)
            )
            latent = self.encode(encode_input)  # [...,C_latent,T_latent,H_latent,W_latent]
            del encode_input
            return latent.contiguous().float()  # [...,C_latent,T_latent,H_latent,W_latent]

        temporal_dim = state.ndim - 3
        num_frames = int(state.shape[temporal_dim])
        frames_per_view = num_frames // num_views

        encoded_views: list[torch.Tensor] = []
        for view_idx in range(num_views):
            view_state = state.narrow(temporal_dim, view_idx * frames_per_view, frames_per_view)  # [...,C,T_v,H,W]
            # Camera pixels arrive as uint8 levels and need the [-1,1] map. A LiDAR
            # clip arrives float in the units its own tokenizer normalizes from, so
            # it is already tokenizer-native and is encoded as-is.
            encode_input = (
                view_state if torch.is_floating_point(view_state) else self._normalize_uint8_vision_item(view_state)
            )  # [...,C,T_v,H,W]
            encoded_view = self.encode(encode_input)  # [...,C_latent,T_latent_v,H_latent,W_latent]
            # The VAE is frozen/no-grad, so its output does not retain the
            # encode input. Release this reference before the next view.
            del encode_input
            encoded_views.append(encoded_view.contiguous().float())  # [...,C_latent,T_latent_v,H_latent,W_latent]

        # Do camera-major repacking for now (instead of timestamp-major).
        return torch.cat(encoded_views, dim=temporal_dim)  # [...,C_latent,V*T_latent_v,H_latent,W_latent]

    @contextmanager
    def seeded_vision_item_encode(self, item_seed: Callable[[int, int], int]) -> Iterator[None]:
        """Encode every vision item under its own seeded RNG stream while the context is active.

        ``item_seed(sample_index, item_index)`` returns the seed of a sample's ``item_index``-th vision
        item, in the batch's sample-major item order, so a sampling tokenizer encodes an item the same
        way whatever else shares its batch. All seeds are taken before the first encode. Each
        :meth:`_encode_vision_item` call then runs inside ``torch.random.fork_rng``, with the CPU
        generator and the tokenizer device's CUDA generator seeded, so the caller's RNG state is unchanged.

        Only the local per-item encode can be seeded. The causal prefix encode, ``balance_vae_encode``,
        the replica-partitioned encode and a batch without vision items raise instead of ignoring the
        seeds, and every item must hold one logical sample. The context does not nest.
        """
        if getattr(self, "_vision_item_seed", None) is not None:
            raise RuntimeError("seeded vision-item encoding does not nest")
        self._vision_item_seed = item_seed
        try:
            yield
        finally:
            self._vision_item_seed = None

    def _encode_seeded_vision_items(
        self,
        raw_state_vision: list[torch.Tensor],
        num_vision_items_per_sample: list[int] | None,
        vision_condition_indexes: list[list[int]] | None,
        num_views_per_vision_item: list[int] | None,
        vision_tokenizer_resolutions: list[str | None] | None,
        balance_vae_encode: bool,
        item_seed: Callable[[int, int], int],
    ) -> list[torch.Tensor]:  # each [1,C_latent,T_latent,H_latent,W_latent]
        """:meth:`_encode_vision_x0_tokens` under :meth:`seeded_vision_item_encode`: the per-item encode, seeded."""
        if balance_vae_encode or self._vision_prefix_encode_applicable(
            raw_state_vision,
            num_vision_items_per_sample,
            vision_condition_indexes,
            num_views_per_vision_item,
            vision_tokenizer_resolutions,
        ):
            raise ValueError(
                "seeded vision-item encoding supports only the local per-item encode, "
                "not balance_vae_encode or the causal prefix encode"
            )
        if not raw_state_vision:
            raise ValueError("seeded vision-item encoding found no vision item to seed (a LiDAR-only batch)")
        counts = [1] * len(raw_state_vision) if num_vision_items_per_sample is None else num_vision_items_per_sample
        items = [(sample_index, item_index) for sample_index, count in enumerate(counts) for item_index in range(count)]
        if len(items) != len(raw_state_vision):
            raise ValueError(
                f"num_vision_items_per_sample {counts} does not cover the {len(raw_state_vision)} vision items"
            )
        seeds = [item_seed(sample_index, item_index) for sample_index, item_index in items]
        if num_views_per_vision_item is None:
            num_views_per_vision_item = [1] * len(raw_state_vision)
        latents: list[torch.Tensor] = []
        for state, num_views, seed in zip(raw_state_vision, num_views_per_vision_item, seeds, strict=True):
            if state.ndim >= 5 and int(state.shape[0]) != 1:
                raise ValueError(
                    "seeded vision-item encoding requires one logical sample per vision item; "
                    f"got leading batch dimension {int(state.shape[0])} for shape {tuple(state.shape)}"
                )
            device = self._vision_item_seed_device(state)
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
                latents.append(self._encode_vision_item(state, num_views=num_views))
        return latents

    def _vision_item_seed_device(self, state: torch.Tensor) -> torch.device:
        """The device whose CUDA generator the vision tokenizer's encode draws from."""
        tokenizer = getattr(self, "tokenizer_vision_gen", None)
        declared_device = getattr(tokenizer, "device", None)
        if declared_device is not None:
            return torch.device(declared_device)
        tokenizer_model = getattr(tokenizer, "model", None)
        if isinstance(tokenizer_model, torch.nn.Module):
            parameter = next(tokenizer_model.parameters(), None)
            if parameter is not None:
                return parameter.device
            buffer = next(tokenizer_model.buffers(), None)
            if buffer is not None:
                return buffer.device
        tensor_kwargs = getattr(self, "tensor_kwargs_fp32", None)
        if isinstance(tensor_kwargs, dict) and tensor_kwargs.get("device") is not None:
            return torch.device(tensor_kwargs["device"])
        return state.device

    def _sensor_encoder(self) -> SensorEncoder:
        """Build the encoder for the current tokenizers, mesh and encode entry points.

        Built per use rather than cached in ``__init__``: ``tokenizer_vision_gen`` and
        ``parallel_dims`` are both assigned after construction, and ``IterSpeed`` installs a
        ``MethodTimer`` over ``self.encode`` mid-run. Re-reading them here keeps the encoder
        from pinning a stale collaborator, and costs nothing next to a VAE encode.
        """
        return SensorEncoder(
            tokenizer=self.tokenizer_vision_gen,
            parallel_dims=self.parallel_dims,
            encode_fn=lambda state: self.encode(state),
            fp32_kwargs=self.tensor_kwargs_fp32,
            lidar_encode_fn=lambda state: self.encode_lidar(state),
            partitioner=getattr(self, "replica_partitioner", None),
        )

    def _encode_vision_x0_tokens(
        self,
        raw_state_vision: list[torch.Tensor],  # list[[...,C,T,H,W]]
        num_vision_items_per_sample: list[int] | None,
        vision_condition_indexes: list[list[int]] | None,
        num_views_per_vision_item: list[int] | None = None,
        vision_tokenizer_resolutions: list[str | None] | None = None,
        balance_vae_encode: bool = False,
    ) -> list[torch.Tensor]:  # list[[...,C_latent,T_latent,H_latent,W_latent]]
        """Encode vision items into x0 latent tokens, optionally splitting camera views.

        Default behavior (``vision_condition_indexes is None``) encodes every pixel
        frame of every vision item. This is the path used during training and by any
        caller that does not opt in. Multiview items are camera-major along the raw
        temporal axis; each camera is normalized and encoded independently before
        its latent sequence is concatenated back in the same camera-major order.

        Inference optimization: when ``vision_condition_indexes`` is provided (one
        conditioning-frame-index list per sample, from each ``SequencePlan``) and the
        vision tokenizer is temporally causal, encoding is delegated to
        :meth:`_encode_vision_x0_tokens_prefix`, which encodes only the pixel-frame prefix
        the conditioning latents need (e.g. 1 pixel frame instead of the full clip for WAM
        / forward-dynamics modes that condition latent frame 0 only). Inverse-dynamics
        conditions every latent frame, so it keeps the full encode automatically.

        The optimization is declined here for multiview items, non-causal tokenizers and
        multi-vision samples without explicit tokenizer routes; the per-item fallbacks live in
        that method. Explicit-route multi-vision samples (paired SR, ``[LR, HR]``) fully encode
        every item before the last, which is all clean conditioning.

        ``balance_vae_encode`` spreads the full-encode path's work across the ``lb`` group
        (see :meth:`SensorEncoder.encode_balanced`). It is ignored on the prefix-encode path above,
        which is inference-only, and only training opts in.

        Under :meth:`seeded_vision_item_encode`, the items take the seeded per-item path instead.
        """

        item_seed = getattr(self, "_vision_item_seed", None)
        if item_seed is not None:
            return self._encode_seeded_vision_items(
                raw_state_vision,
                num_vision_items_per_sample,
                vision_condition_indexes,
                num_views_per_vision_item,
                vision_tokenizer_resolutions,
                balance_vae_encode,
                item_seed,
            )
        # Alignment with the vision items was checked by _validate_and_get_num_views against
        # the same list raw_state_vision is built one-to-one from; the strict zips below are
        # the backstop for any other caller.
        if self._vision_prefix_encode_applicable(
            raw_state_vision,
            num_vision_items_per_sample,
            vision_condition_indexes,
            num_views_per_vision_item,
            vision_tokenizer_resolutions,
        ):
            assert vision_condition_indexes is not None
            # A sample's conditioning indexes apply to its last item; earlier items are clean.
            item_condition_indexes: list[list[int] | None] = (
                list(vision_condition_indexes)
                if num_vision_items_per_sample is None
                else [
                    item_indexes
                    for sample_indexes, num_items in zip(
                        vision_condition_indexes, num_vision_items_per_sample, strict=True
                    )
                    for item_indexes in [*([None] * (num_items - 1)), sample_indexes]
                ]
            )
            return self._encode_vision_x0_tokens_prefix(
                raw_state_vision,
                item_condition_indexes,
                vision_tokenizer_resolutions,
            )  # list[[...,C_latent,T_latent,H_latent,W_latent]]
        if num_views_per_vision_item is None:
            num_views_per_vision_item = [1] * len(raw_state_vision)

        # Training does not provide vision_condition_indexes, so it fully
        # encodes each item in the flattened control/target list.
        if balance_vae_encode:
            # Built only here: callers that never balance (inference, the visualization
            # callbacks) should not need a tokenizer or an lb mesh to encode.
            encoder = self._sensor_encoder()
            if encoder.balancing_available():
                return encoder.encode_balanced(  # list[[...,C_latent,T_latent,H_latent,W_latent]]
                    raw_state_vision,
                    num_views_per_vision_item,
                )

        return [
            self._encode_vision_item(state, num_views=num_views)
            for state, num_views in zip(raw_state_vision, num_views_per_vision_item, strict=True)
        ]  # list[[...,C_latent,T_latent,H_latent,W_latent]]

    def _vision_prefix_encode_applicable(
        self,
        raw_state_vision: list[torch.Tensor],
        num_vision_items_per_sample: list[int] | None,
        vision_condition_indexes: list[list[int]] | None,
        num_views_per_vision_item: list[int] | None,
        vision_tokenizer_resolutions: list[str | None] | None = None,
    ) -> bool:
        """Whether :meth:`_encode_vision_x0_tokens` takes the causal prefix-encode path.

        Only when a caller supplied per-sample conditioning indexes, the items are single-view
        (no multiview metadata), and the tokenizer is causal (so a pixel prefix reproduces the
        leading latents). Samples must map 1:1 to vision items, unless the batch carries explicit
        tokenizer routes: a paired SR sample then owns ``[LR, HR]``.
        """
        if (
            vision_condition_indexes is None
            or num_views_per_vision_item is not None
            or self.tokenizer_vision_gen is None
            or not self.tokenizer_vision_gen.is_causal
        ):
            return False
        if num_vision_items_per_sample is None:
            return len(vision_condition_indexes) == len(raw_state_vision)
        return (
            vision_tokenizer_resolutions is not None
            and len(vision_condition_indexes) == len(num_vision_items_per_sample)
            and all(num_items >= 1 for num_items in num_vision_items_per_sample)
            and sum(num_vision_items_per_sample) == len(raw_state_vision)
        )

    def _encode_sensor_x0_tokens(
        self,
        raw_state_vision: list[torch.Tensor],
        num_vision_items_per_sample: list[int] | None,
        vision_condition_indexes: list[list[int]] | None,
        num_views_per_vision_item: list[int] | None,
        raw_state_lidar: list[torch.Tensor] | None,
        balance_vae_encode: bool = False,
        vision_tokenizer_resolutions: list[str | None] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
        """Encode the vision items of one batch into x0 latent tokens, and its LiDAR items when shared.

        Inside a multi-rank inference replica, every camera view and LiDAR item is encoded
        once, on one rank, and the latents are broadcast (:meth:`SensorEncoder.encode_replicated`),
        instead of every rank of the replica encoding everything. That needs at least two
        encode calls to share, and it defers to the vision prefix-encode path, which already
        shrinks its encodes to a few frames.

        Otherwise the vision items are encoded locally by :meth:`_encode_vision_x0_tokens` and the
        returned LiDAR latents are ``None``: the caller encodes LiDAR locally
        (:meth:`_encode_lidar_items`) where it always has. That keeps the local path's calls in
        their original order, which matters because the LiDAR VAE draws from the default CUDA
        generator even when it returns the posterior mean, and training draws the SR latent noise
        from that same generator in between.

        Every input to that choice is identical across the replica (config, the shared batch's
        shapes, and grad mode), so either every rank enters the partitioner's collectives or
        none does.
        """
        partitioner: ReplicaPartitioner | None = getattr(self, "replica_partitioner", None)
        if (
            partitioner is not None
            and partitioner.group_size > 1
            and not balance_vae_encode
            and not torch.is_grad_enabled()
            and not self._vision_prefix_encode_applicable(
                raw_state_vision,
                num_vision_items_per_sample,
                vision_condition_indexes,
                num_views_per_vision_item,
                vision_tokenizer_resolutions,
            )
        ):
            views_per_item = num_views_per_vision_item or [1] * len(raw_state_vision)
            if sum(views_per_item) + len(raw_state_lidar or []) >= 2:
                if getattr(self, "_vision_item_seed", None) is not None:
                    raise ValueError("seeded vision-item encoding does not support the replica-partitioned encode")
                return self._sensor_encoder().encode_replicated(raw_state_vision, views_per_item, raw_state_lidar)

        x0_tokens_vision = self._encode_vision_x0_tokens(
            raw_state_vision,
            num_vision_items_per_sample,
            vision_condition_indexes,
            num_views_per_vision_item,
            vision_tokenizer_resolutions=vision_tokenizer_resolutions,
            balance_vae_encode=balance_vae_encode,
        )
        return x0_tokens_vision, None

    def _encode_vision_x0_tokens_prefix(
        self,
        raw_state_vision: list[torch.Tensor],  # list[[...,C,T,H,W]]
        vision_condition_indexes: list[list[int] | None],
        vision_tokenizer_resolutions: list[str | None] | None = None,
    ) -> list[torch.Tensor]:  # list[[...,C_latent,T_latent,H_latent,W_latent]]
        """Encode only the pixel prefix each item's conditioning latents need.

        Inference-only companion to :meth:`_encode_vision_x0_tokens`, reached only through
        that method's ``optimization_applicable`` gate: per-item conditioning indexes,
        single-view items, and a temporally causal vision tokenizer. Under a
        causal VAE the kept latents are identical to the corresponding frames of a full-clip
        encode, so the only difference is how many pixel frames the VAE has to process.
        ``None`` marks a clean conditioning item, which is encoded in full.

        Explicit-route (SR HR target) items with no conditioning frames use a shape-correct
        zero latent; every position is generated from noise, so the condition-mask blend
        discards the reference value. Legacy items still use a full encode. Other items fall back to a
        full encode whenever the prefix would save nothing or cannot be derived exactly:
        tokenizers whose pixel<->latent frame map has no positive inverse for the requested
        latent count, and conditioning that already spans the whole clip.
        """
        from cosmos_framework.runtime.manifests.wan2pt2 import Wan2pt2VAEInterface

        # The prefix-encode optimization zero-fills the generated (pure-noise) latent
        # frames that the condition_mask blend later discards. That is only valid when
        # no gradient is required: torch.is_grad_enabled() is False under both
        # torch.inference_mode() and torch.no_grad(), so this asserts we are on an
        # inference path and never silently corrupts a training forward.
        if torch.is_grad_enabled():
            raise ValueError(
                "prefix-encode optimization is inference-only, but grad is enabled "
                "(expected torch.inference_mode()/torch.no_grad())"
            )

        tokenizer = self.tokenizer_vision_gen
        if vision_tokenizer_resolutions is None:
            vision_tokenizer_resolutions = [None] * len(raw_state_vision)

        x0_tokens_vision: list[torch.Tensor] = []
        for raw_state_vision_i, condition_indexes, resolution in zip(
            raw_state_vision,
            vision_condition_indexes,
            vision_tokenizer_resolutions,
            strict=True,
        ):
            if condition_indexes is None:
                x0_tokens_vision.append(self._encode_vision_item(raw_state_vision_i, num_views=1))
                continue
            # The temporal axis is the first of the trailing (T, H, W) dims for both the
            # [B, C, T, H, W] and [C, T, H, W] layouts the tokenizer accepts, and encode
            # preserves rank so the same index locates T in the latent output.
            temporal_dim = raw_state_vision_i.ndim - 3
            num_pixel_frames = int(raw_state_vision_i.shape[temporal_dim])
            num_latent_frames = tokenizer.get_latent_num_frames(num_pixel_frames)

            if condition_indexes == [] and resolution is not None:
                if not isinstance(tokenizer, Wan2pt2VAEInterface):
                    raise ValueError("Explicit high-resolution routing requires the Wan2.2 vision tokenizer.")
                if (
                    isinstance(tokenizer.encode_chunk_frames, Mapping)
                    and resolution not in tokenizer.encode_chunk_frames
                ):
                    raise ValueError(f"Resolution {resolution!r} is absent from encode_chunk_frames.")
                if getattr(tokenizer, "_keep_encoder_cache", False):
                    x0_tokens_vision.append(self._encode_vision_item(raw_state_vision_i, num_views=1))
                    continue
                # The SR HR target has no clean vision values to preserve.
                # Build only the latent layout needed by packing/noise initialization;
                # the all-zero condition mask replaces every value with sampled noise.
                spatial_factor = int(tokenizer.spatial_compression_factor)
                height, width = (int(value) for value in raw_state_vision_i.shape[-2:])
                if height % spatial_factor != 0 or width % spatial_factor != 0:
                    raise ValueError(
                        f"HR target {width}x{height} must be divisible by the "
                        f"tokenizer spatial compression factor {spatial_factor}."
                    )
                latent_shape = (
                    *raw_state_vision_i.shape[:-4],
                    int(tokenizer.latent_ch),
                    num_latent_frames,
                    height // spatial_factor,
                    width // spatial_factor,
                )
                x0_tokens_vision.append(
                    raw_state_vision_i.new_zeros(
                        latent_shape,
                        dtype=torch.float32,
                    )  # [...,C_latent,T_latent,H_latent,W_latent]
                )
                continue

            valid_condition = [idx for idx in condition_indexes if 0 <= idx < num_latent_frames]
            if not valid_condition:
                # Preserve legacy behavior, including malformed non-empty condition lists.
                x0_tokens_vision.append(self._encode_vision_item(raw_state_vision_i, num_views=1))
                continue

            needed_latent_frames = max(valid_condition) + 1
            needed_pixel_frames = tokenizer.get_pixel_num_frames(needed_latent_frames)
            if needed_pixel_frames <= 0 or tokenizer.get_latent_num_frames(needed_pixel_frames) != needed_latent_frames:
                # Some causal tokenizers prepend enough checkpoint-native
                # context that no positive pixel prefix produces exactly the
                # requested leading latent count. Preserve correctness by
                # encoding the full item; the condition mask still keeps only
                # the declared clean latent indexes. In particular, DCAE maps
                # one observed image to two latent slots, but slot 1 is causal
                # padding that remains generated rather than a second clean
                # observation, so its condition indexes intentionally stay [0].
                x0_tokens_vision.append(self._encode_vision_item(raw_state_vision_i, num_views=1))
                continue
            assert needed_pixel_frames <= num_pixel_frames, (
                f"needed_pixel_frames ({needed_pixel_frames}) cannot be greater than "
                f"num_pixel_frames ({num_pixel_frames})"
            )
            if needed_pixel_frames == num_pixel_frames:
                # The conditioning already spans (nearly) the whole clip; no work saved.
                x0_tokens_vision.append(self._encode_vision_item(raw_state_vision_i, num_views=1))
                continue

            prefix = raw_state_vision_i.narrow(temporal_dim, 0, needed_pixel_frames)  # [...,T_prefix,H,W]
            prefix_latent = self._encode_vision_item(prefix, num_views=1)  # [...,T_latent_prefix,H,W]

            # The scatter below assumes the pixel->latent round trip is exact, i.e. that
            # encoding ``needed_pixel_frames`` yields exactly ``needed_latent_frames``
            # latents. All current causal tokenizers satisfy this, but guard it: an
            # overshoot would make the narrow below request more frames than full_latent
            # holds (confusing runtime error), and an undershoot would silently zero-fill
            # the highest conditioning frame and corrupt the condition_mask blend with no
            # error at all.
            num_prefix_latent_frames = prefix_latent.shape[temporal_dim]
            assert num_prefix_latent_frames == needed_latent_frames, (
                f"causal tokenizer pixel<->latent round trip is not exact: encoding "
                f"{needed_pixel_frames} pixel frames (from get_pixel_num_frames({needed_latent_frames})) "
                f"produced {num_prefix_latent_frames} latent frames, expected {needed_latent_frames}"
            )

            # Scatter the encoded prefix into a full-length latent; the unconditioned
            # tail frames stay zero since the condition_mask blend replaces them with noise.
            full_shape = list(prefix_latent.shape)
            full_shape[temporal_dim] = num_latent_frames
            full_latent = prefix_latent.new_zeros(full_shape)
            full_latent.narrow(temporal_dim, 0, prefix_latent.shape[temporal_dim]).copy_(prefix_latent)
            x0_tokens_vision.append(full_latent)

        return x0_tokens_vision

    def _encode_sound_x0_tokens(
        self,
        raw_state_sound: list[torch.Tensor],
        sequence_plans: list[SequencePlan],
    ) -> list[torch.Tensor]:
        """Encode sound targets, re-encoding VS2VS prefixes from prefix samples only.

        The non-causal tokenizer would leak future context into conditioned prefix latents, so
        a contiguous proper prefix is re-encoded alone; empty and full
        prefixes keep the single encode. ``raw_state_sound`` is the dense list from
        ``_normalize_sound_databatch_inplace``; the strict zip enforces its 1:1 alignment with
        the ``has_sound`` plans that the packer's ``idx_sound`` counter relies on.
        """
        x0_tokens_sound = [
            self.encode_sound(sound).contiguous().float() for sound in raw_state_sound
        ]  # list of [sound_channels,T_sound]
        sound_plans = [plan for plan in sequence_plans if plan.has_sound]
        compression_factor = int(self.tokenizer_sound_gen.temporal_compression_factor)
        for sound, x0_sound, plan in zip(raw_state_sound, x0_tokens_sound, sound_plans, strict=True):
            condition_indexes = plan.condition_frame_indexes_sound
            num_condition_frames = len(condition_indexes)
            is_proper_prefix = 0 < num_condition_frames < int(x0_sound.shape[1]) and condition_indexes == list(
                range(num_condition_frames)
            )
            if not is_proper_prefix:
                continue
            prefix_num_samples = num_condition_frames * compression_factor
            prefix_tokens = (
                self.encode_sound(sound[..., :prefix_num_samples]).contiguous().float()
            )  # [sound_channels,T_prefix]
            x0_sound[:, :num_condition_frames].copy_(
                prefix_tokens[:, :num_condition_frames]
            )  # [sound_channels,num_condition_frames]

        return x0_tokens_sound

    @staticmethod
    def _apply_per_view_caption_plan(
        data_batch: dict[str, Any],
        sequence_plans: list[Any],
    ) -> None:
        """Tell each plan how many captions its sample owns, and which camera each describes.

        A no-op for every batch without ``separate_view_text_tokenization``: the plans keep
        ``text_view_ids=None`` and the packer consumes one caption per sample as it always has.

        The mapping is positional, and that is the dataset's own contract: it keeps the caption
        list in camera order, "matching the camera-major video layout" (``multiview_dataset``'s
        ``ai_caption``), which is the same order the mask numbers a camera item's views in
        (``view_offset + 0, 1, ...``). So caption ``i`` describes view ``i``, and
        ``build_multiview_flex_metadata`` re-checks that the resulting set covers the sample's
        actual camera views rather than taking this on faith.

        Done here rather than in the dataset because this is where the per-sample caption counts
        (``text_token_lengths``) and the plans meet; the dataset builds plans without knowing
        whether the tokenizer ran in separate-view mode.
        """
        caption_lengths_per_sample = data_batch.get("text_token_lengths")
        if caption_lengths_per_sample is None:
            return
        if len(caption_lengths_per_sample) != len(sequence_plans):
            raise ValueError(
                f"text_token_lengths covers {len(caption_lengths_per_sample)} samples but the batch "
                f"has {len(sequence_plans)} sequence plans."
            )
        for sample_idx, (caption_lengths, plan) in enumerate(zip(caption_lengths_per_sample, sequence_plans)):
            if caption_lengths is None:
                continue
            num_captions = len(caption_lengths)
            if num_captions < 1:
                raise ValueError(f"Sample {sample_idx} carries no per-view caption.")
            plan.text_view_ids = list(range(num_captions))

    def _check_per_view_captions_supported(self) -> None:
        """Reject a per-view caption batch the attention path cannot scope by view.

        One caption per camera only means something if a camera reads its own and not its
        neighbours', and the multiview mask is the only thing that expresses that: the plain
        dense GEN pass keys every GEN token against the whole ``[UND | GEN]`` stream of its
        sample and has no notion of a view at all. Training that way would burn the extra
        captions into a model that reads them all indiscriminately, at no error and no
        obviously wrong loss -- so refuse it here instead, where the config that has to change
        can be named.
        """
        if self.config.joint_attn_implementation != "multiview":
            raise ValueError(
                "This batch carries per-view captions (separate_view_text_tokenization), which "
                "attend view-scoped only on the multiview pathway -- it is the one that applies "
                "the view-scoped key sets and the per-caption causal boundaries. Set "
                "model.config.joint_attn_implementation='multiview', or turn off "
                "separate_view_text_tokenization on the dataset. Got "
                f"{self.config.joint_attn_implementation!r}."
            )

    def get_data_and_condition(
        self,
        data_batch: dict[str, Any],
        vision_condition_indexes: list[list[int]] | None = None,
        retain_raw_state_vision: bool = True,
        balance_vae_encode: bool = False,
    ) -> GenerationDataClean:
        """
        - Get raw data of different modalities from databatch
        - Tokenize into corresponding latents
        - Load other conditioning information if any (fps, etc.)

        Args:
            data_batch: Raw data batch from the dataloader.
            vision_condition_indexes: Optional per-sample list of conditioning latent
                frame indexes (one list per sample, taken from each ``SequencePlan``).
                When provided (inference only), it enables the causal-VAE prefix-encode
                optimization in ``_encode_vision_x0_tokens`` that skips encoding pixel
                frames which only feed generated (non-conditioned) latent positions.
                Leaving it ``None`` (the default, used during training) encodes every
                frame — the original behavior.
            retain_raw_state_vision: Preserve the public normalized
                ``[B,C,T,H,W]`` raw-state contract for sampling and inference.
                Training disables this for every vision source to retain only uint8
                inputs. Callback-local normalized pixels are never written into data_batch.
            balance_vae_encode: Spread this step's VAE-encode compute across the ``lb``
                group instead of encoding exactly this rank's own pixels (see
                ``SensorEncoder.encode_balanced``). Produces identical latents either way; only
                where each encode runs changes. Off by default because it runs collectives
                over the whole group: only training, which every rank enters in lockstep,
                may turn it on.
        """
        normalize_vision_batch_inplace(
            data_batch, video_key=self.input_video_key, tensor_kwargs_fp32=getattr(self, "tensor_kwargs_fp32", {})
        )
        if not self._has_vision_stream(data_batch):
            return self._get_lidar_only_data_and_condition(data_batch)

        is_image_batch, media_key, sample_vision_list, num_vision_items_per_sample = flatten_multi_vision_items_inplace(
            self, data_batch
        )

        batch_size = (
            len(sample_vision_list) if num_vision_items_per_sample is None else len(num_vision_items_per_sample)
        )

        num_views_per_vision_item = self._validate_and_get_num_views(
            data_batch,
            media_key,
            num_vision_items_per_sample,
            batch_size,
        )

        # Vision (image/video) raw state and tokenized latent state.
        if num_views_per_vision_item is None:
            # Prepare layouts without widening the batch's pixels. Each VAE call
            # normalizes only its own item, including standard videos and Action RGB.
            self._prepare_video_databatch_inplace(data_batch)
            self._augment_image_dim_inplace(data_batch)  # converts each image tensor to [1,C,1,H,W]
            raw_state_vision = data_batch[media_key]

        else:
            # Per-camera multiview path: preserve camera-major uint8 pixels here;
            # _encode_vision_item normalizes only one camera at a time. Lengths were already
            # checked against the metadata by _validate_and_get_num_views.
            raw_state_vision = []
            for item in data_batch[media_key]:
                item = self._unwrap_vision_item(item)
                if item.dim() == 4:  # Unbatched camera-major pixels: [C,V*T,H,W]
                    item = item.unsqueeze(0)  # [1,C,V*T,H,W]
                elif item.dim() != 5:  # Batched camera-major pixels: [B,C,V*T,H,W]
                    raise ValueError(
                        f"Multiview vision items must have shape [C,V*T,H,W] or [B,C,V*T,H,W], got {tuple(item.shape)}."
                    )
                raw_state_vision.append(item)

        route_metadata = data_batch.get("vision_tokenizer_resolution")
        if route_metadata is None:
            vision_tokenizer_resolutions: list[str | None] | None = None
        elif (
            not isinstance(route_metadata, (list, tuple))
            or len(route_metadata) != len(raw_state_vision)
            or any(
                (not isinstance(route, str) or not route) and not (route is None and "sample_is_image" in data_batch)
                for route in route_metadata
            )
        ):
            raise ValueError("vision_tokenizer_resolution must contain one non-empty route per vision item.")
        else:
            vision_tokenizer_resolutions = list(route_metadata)

        # LiDAR range clips: their own VAE, so they never travel among the vision items. They
        # are collected before any encode so a replica can plan both streams' encodes together.
        raw_state_lidar, num_lidar_items_per_sample = self._collect_lidar_stream(data_batch, batch_size)
        x0_tokens_vision, x0_tokens_lidar = self._encode_sensor_x0_tokens(
            raw_state_vision,
            num_vision_items_per_sample,
            vision_condition_indexes,
            num_views_per_vision_item,
            raw_state_lidar,
            balance_vae_encode=balance_vae_encode,
            vision_tokenizer_resolutions=vision_tokenizer_resolutions,
        )  # list[[...,C_latent,T_latent,H_latent,W_latent]]

        frame_size = data_batch.get("image_size", None)
        if frame_size is not None:
            x0_tokens_vision = self._remove_padding_from_latent(x0_tokens_vision, frame_size)

        sr_noise_cfg = getattr(self.config, "sr_latent_condition_noise", None)
        if sr_noise_cfg is not None and self.training and torch.is_grad_enabled():
            # L1: noise the LR conditioning latent of SR samples only (never the generated item).
            eligible = sr_sample_mask(data_batch.get("dataset_name"), batch_size, sr_noise_cfg.dataset_names)
            x0_tokens_vision, _ = apply_sr_latent_condition_noise(
                x0_tokens_vision, num_vision_items_per_sample, eligible, sr_noise_cfg
            )

        temporal_positions_vision = self._get_temporal_positions_vision(
            raw_state_vision=raw_state_vision,
            x0_tokens_vision=x0_tokens_vision,
            num_views_per_vision_item=num_views_per_vision_item,
        )

        geometry_mode = self.config.multiview_attention.geometry_position_encoding
        camera_pose_config = getattr(self.config, "camera_pose", None)
        pose_cape = getattr(camera_pose_config, "method", "none") == "rotary_cape"
        if pose_cape and geometry_mode == "rotary_cape":
            raise ValueError("camera_pose rotary_cape and the AV geometry_position_encoding rotary_cape are exclusive")
        rotary_cape_poses = None
        cape_availability: list[bool] = []
        if raw_state_lidar is not None and x0_tokens_lidar is None:
            # Not shared across a replica: encode LiDAR here, after the SR latent noise, as always.
            x0_tokens_lidar = self._encode_lidar_items(raw_state_lidar)

        # Radar BEV clips: likewise their own VAE, so likewise outside the vision items.
        raw_state_radar, x0_tokens_radar, num_radar_items_per_sample = self._encode_radar_stream(data_batch, batch_size)

        # Which samples brought sensor layout of their own, decided before any per-sample geometry is prepared.
        sample_has_sensor_layout = sample_sensor_layout_flags(
            data_batch.get("enable_per_camera_vae_encoding"),
            batch_size=batch_size,
            num_views_per_vision_item=num_views_per_vision_item,
            num_lidar_items_per_sample=num_lidar_items_per_sample,
            num_radar_items_per_sample=num_radar_items_per_sample,
        )
        if geometry_mode == "rotary_cape" and (
            num_views_per_vision_item is not None
            or any(num_lidar_items_per_sample or [])
            or any(num_radar_items_per_sample or [])
        ):
            rotary_cape_poses = prepare_rotary_cape_poses(
                data_batch.get("camera_geometry"),
                vision_counts=num_vision_items_per_sample or [1] * batch_size,
                num_views=num_views_per_vision_item,
                lidar_counts=num_lidar_items_per_sample or [0] * batch_size,
                availability=cape_availability,
                radar_counts=num_radar_items_per_sample,
                sample_has_sensor_layout=sample_has_sensor_layout,
            )
        # Resolve one set of first-frame poses per sample for all of its token types.
        camera_pose_sets = None
        if pose_cape:
            pose_sets = sample_camera_poses_from_batch(
                data_batch,
                batch_size,
                single_view_mrope=bool(camera_pose_config.single_view_mrope),
                lidar_counts=num_lidar_items_per_sample,
                radar_counts=num_radar_items_per_sample,
            )
            if batch_carries_camera_poses(data_batch):
                cape_availability = [pose is not None for pose in pose_sets]
            camera_pose_sets = pose_sets if any(pose is not None for pose in pose_sets) else None

        output_raw_state_vision = raw_state_vision
        if retain_raw_state_vision:
            # Camera pixels arrive as uint8 levels and need the [-1,1] map. An item that is
            # already floating point has been normalized by whoever produced it, and running
            # the level map over it a second time would misread its units.
            output_raw_state_vision = [
                state if torch.is_floating_point(state) else self._normalize_uint8_vision_item(state)
                for state in raw_state_vision
            ]  # list[[B,C,V*T,H,W]]

        # Action – extract dense action / domain_id without mutating data_batch,
        # so downstream callbacks can still read the original per-sample domain_ids.
        raw_state_action, action_domain_id, action_family = self._normalize_action_databatch(data_batch)
        x0_tokens_action = raw_state_action
        raw_action_dim = data_batch.get("raw_action_dim", None)
        action_valid_mask = data_batch.get("action_valid_mask", None)
        raw_action_view_counts = data_batch.get("num_views_per_action_item")
        sample_is_image = data_batch.get("sample_is_image")
        action_sample_ids = None
        sound_sample_ids = None
        if sample_is_image is not None:
            action_sample_ids = [i for i, plan in enumerate(data_batch["sequence_plan"]) if plan.has_action]
            raw_action_dim = [raw_action_dim[i] for i in action_sample_ids] if raw_action_dim is not None else None
            action_valid_mask = (
                [action_valid_mask[i] for i in action_sample_ids] if action_valid_mask is not None else None
            )
            if raw_action_view_counts is not None:
                # Keep batch metadata sample-aligned for callbacks. Dense Action rows
                # without explicit multiview metadata use the standard single-view layout.
                raw_action_view_counts = [
                    1 if raw_action_view_counts[i] is None else raw_action_view_counts[i] for i in action_sample_ids
                ]
        num_views_per_action_item = (
            read_positive_int_metadata(
                {"num_views_per_action_item": raw_action_view_counts},
                "num_views_per_action_item",
                expected_count=len(raw_state_action),
            )
            if raw_state_action is not None
            else None
        )

        # Sound/audio - normalize, encode if present and sound_gen is enabled
        raw_state_sound = self._normalize_sound_databatch_inplace(data_batch)
        if raw_state_sound is not None and self.tokenizer_sound_gen is not None:
            # Sound batches always carry plans (``build_sequence_plans_from_data_batch`` asserts it
            # before every training/inference call), so a missing key fails loudly here rather than
            # silently skipping the VS2VS prefix re-encode.
            x0_tokens_sound = self._encode_sound_x0_tokens(raw_state_sound, data_batch["sequence_plan"])
        else:
            x0_tokens_sound = None

        if sample_is_image is not None:
            sound_sample_ids = [i for i, plan in enumerate(data_batch["sequence_plan"]) if plan.has_sound]

        # FPS metadata is used by the sequence packer for mRoPE temporal IDs when
        # FPS modulation is enabled in the training config.
        fps_raw = data_batch.get("conditioning_fps", None)
        if isinstance(fps_raw, list):
            fps_raw = torch.stack(fps_raw).flatten()  # list of scalar tensors -> (B,)
        fps_vision = fps_raw.to(**self.tensor_kwargs) if fps_raw is not None else None
        fps_action = fps_raw.to(**self.tensor_kwargs) if fps_raw is not None else None
        if "conditioning_fps_action" in data_batch:
            fps_action_raw = data_batch["conditioning_fps_action"]
            if isinstance(fps_action_raw, list):
                # serve_policy.py wraps every tensor in a list; align with the conditioning_fps
                # branch above so inference paths don't hit AttributeError on .to().
                fps_action_raw = torch.stack(fps_action_raw).flatten()
            fps_action = fps_action_raw.to(**self.tensor_kwargs)

        if action_sample_ids is not None and fps_action is not None:
            fps_action = fps_action[action_sample_ids]  # [N_action]

        # LiDAR sweep rate for mRoPE, a property of the recording rather than of the clip, so
        # it comes from the config the way the LiDAR VAE's compression does.
        fps_lidar = None
        if x0_tokens_lidar is not None:
            fps_lidar = torch.full((batch_size,), float(self.config.lidar_fps), dtype=torch.float32).to(
                **self.tensor_kwargs
            )

        # Radar cycle rate for mRoPE, read from the config for the reason the LiDAR rate is.
        fps_radar = None
        if x0_tokens_radar is not None:
            fps_radar = torch.full((batch_size,), float(self.config.radar_fps), dtype=torch.float32).to(
                **self.tensor_kwargs
            )
        temporal_seconds_radar = data_batch.get("radar_scan_seconds") if x0_tokens_radar is not None else None

        # Sound FPS for RoPE alignment (constant, from config)
        if x0_tokens_sound is not None:
            sound_batch_size = len(x0_tokens_sound)
            fps_sound = torch.full(
                (sound_batch_size,),
                self._get_sound_fps_for_rope(),
                dtype=torch.float32,
            ).to(**self.tensor_kwargs)
        else:
            fps_sound = None

        physical_view_ids = None
        num_view_embeddings = self.config.diffusion_expert_config.num_view_embeddings
        # mask.radar_visible_cameras reads the same canonical camera ids, so a batch that pairs
        # cameras with radar under it reads them even without rig view embeddings. The mask is
        # consulted only for such a batch: the rule has nothing to act on anywhere else.
        radar_camera_rule = (
            x0_tokens_radar is not None
            and x0_tokens_vision is not None
            and getattr(getattr(self.config.multiview_attention, "mask", None), "radar_visible_cameras", None)
            is not None
        )
        if num_view_embeddings or radar_camera_rule:
            physical_view_ids = vision_view_ids(
                data_batch,
                batch_size=batch_size,
                item_counts=num_vision_items_per_sample,
                views_per_item=num_views_per_vision_item,
                # Without embeddings the ids index the canonical rig, plus the row the helper
                # reserves for LiDAR.
                num_embeddings=num_view_embeddings or CANONICAL_RIG_NUM_EMBEDDINGS,
            )  # list[[V]]
        control_weights: list[list[float]] | None = data_batch.get("control_weights", None)
        data = GenerationDataClean(
            batch_size=batch_size,
            is_image_batch=is_image_batch,
            raw_state_vision=output_raw_state_vision,
            raw_state_action=raw_state_action,
            raw_state_sound=raw_state_sound,
            x0_tokens_vision=x0_tokens_vision,
            x0_tokens_action=x0_tokens_action,
            x0_tokens_sound=x0_tokens_sound,
            fps_vision=fps_vision,
            temporal_positions_vision=temporal_positions_vision,
            fps_action=fps_action,
            fps_sound=fps_sound,
            action_domain_id=action_domain_id,
            action_family=action_family,
            num_vision_items_per_sample=num_vision_items_per_sample,
            num_views_per_vision_item=num_views_per_vision_item,
            rotary_cape_poses_per_sample=rotary_cape_poses,
            action_stream_views=stream_views_from_batch(data_batch, batch_size),
            camera_pose_sets=camera_pose_sets,
            cape_pose_observations=cape_pose_observations(data_batch, cape_availability)
            if rotary_cape_poses is not None or cape_availability
            else None,
            # Embeddings and visibility use the same physical IDs, including for reordered camera subsets.
            vision_view_ids=physical_view_ids,
            raw_state_lidar=raw_state_lidar,
            x0_tokens_lidar=x0_tokens_lidar,
            fps_lidar=fps_lidar,
            num_lidar_items_per_sample=num_lidar_items_per_sample,
            raw_state_radar=raw_state_radar,
            x0_tokens_radar=x0_tokens_radar,
            fps_radar=fps_radar,
            temporal_seconds_radar=temporal_seconds_radar,
            num_radar_items_per_sample=num_radar_items_per_sample,
            raw_action_dim=raw_action_dim,
            action_valid_mask=action_valid_mask,
            num_views_per_action_item=num_views_per_action_item,
            control_weights=control_weights,
            sample_is_image=sample_is_image,
            sample_has_sensor_layout=sample_has_sensor_layout,
            action_sample_ids=action_sample_ids,
            sound_sample_ids=sound_sample_ids if x0_tokens_sound is not None or sample_is_image is None else [],
        )
        return data

    def _has_vision_stream(self, data_batch: dict[str, Any]) -> bool:
        """Whether the batch carries a camera stream to tokenize.

        The LiDAR-only AV recipe decodes no camera at all, so it arrives with neither the
        image nor the video key and its sole generated stream is ``lidar``.
        """
        return self.input_image_key in data_batch or self.input_video_key in data_batch

    def apply_batch_layout_without_encoding(self, data_batch: dict[str, Any]) -> None:
        """Write into ``data_batch`` what :meth:`get_data_and_condition` writes into it, without encoding anything.

        ``trainer.sample_only`` skips the training step, and the sampling callbacks then read the batch the step
        would have left behind: the flattened multi-item media and per-sample item counts, the batched (single-item)
        camera pixels and ``is_preprocessed``, and the flat LiDAR and radar clips with their per-sample counts and
        Doppler-ambiguity / scan-time rows. Each write is the one the training path makes (the same helpers), so the two
        cannot drift apart. No tokenizer, VAE or collective runs.
        """
        if self._has_vision_stream(data_batch):
            _, media_key, sample_vision_list, num_vision_items_per_sample = flatten_multi_vision_items_inplace(
                self, data_batch
            )
            batch_size = (
                len(sample_vision_list) if num_vision_items_per_sample is None else len(num_vision_items_per_sample)
            )
            num_views_per_vision_item = self._validate_and_get_num_views(
                data_batch, media_key, num_vision_items_per_sample, batch_size
            )
            if num_views_per_vision_item is None:
                self._prepare_video_databatch_inplace(data_batch)
                self._augment_image_dim_inplace(data_batch)
        else:
            lidar_entries = data_batch.get("lidar")
            if lidar_entries is None:
                raise ValueError(
                    "A batch with no vision stream must carry a LiDAR stream: found neither "
                    f"{self.input_video_key!r}/{self.input_image_key!r} nor 'lidar'."
                )
            num_lidar_items_per_sample = data_batch.get("num_lidar_items_per_sample", None)
            batch_size = (
                len(num_lidar_items_per_sample) if num_lidar_items_per_sample is not None else len(lidar_entries)
            )
        self._collect_lidar_stream(data_batch, batch_size)
        self._collect_radar_stream(data_batch, batch_size)

    def _get_lidar_only_data_and_condition(self, data_batch: dict[str, Any]) -> GenerationDataClean:
        """Build the clean payload for a batch whose only generated stream is LiDAR.

        ``batch_size`` comes from the LiDAR stream because there are no vision items to count.
        The vision fields are empty rather than absent, and every sample is recorded as owning
        zero vision items, so the packer, the noise schedule and the loss walk the vision
        stream the same way they walk any other batch -- over nothing, in this case.
        """
        lidar_entries = data_batch.get("lidar")
        if lidar_entries is None:
            raise ValueError(
                "A batch with no vision stream must carry a LiDAR stream: found neither "
                f"{self.input_video_key!r}/{self.input_image_key!r} nor 'lidar'."
            )
        num_lidar_items_per_sample = data_batch.get("num_lidar_items_per_sample", None)
        batch_size = len(num_lidar_items_per_sample) if num_lidar_items_per_sample is not None else len(lidar_entries)

        raw_state_lidar, num_lidar_items = self._collect_lidar_stream(data_batch, batch_size)
        _, x0_tokens_lidar = self._encode_sensor_x0_tokens([], None, None, None, raw_state_lidar)
        if raw_state_lidar is not None and x0_tokens_lidar is None:
            x0_tokens_lidar = self._encode_lidar_items(raw_state_lidar)
        # The sweep rate is a property of the recording rather than of the clip, so it comes
        # from the config the way the LiDAR VAE's compression does.
        fps_lidar = torch.full((batch_size,), float(self.config.lidar_fps), dtype=torch.float32).to(
            **self.tensor_kwargs
        )
        # A camera-less AV batch may still carry radar beside its LiDAR, so the third stream is
        # encoded here too rather than silently dropped.
        raw_state_radar, x0_tokens_radar, num_radar_items = self._encode_radar_stream(data_batch, batch_size)
        fps_radar = None
        if x0_tokens_radar is not None:
            fps_radar = torch.full((batch_size,), float(self.config.radar_fps), dtype=torch.float32).to(
                **self.tensor_kwargs
            )
        temporal_seconds_radar = data_batch.get("radar_scan_seconds") if x0_tokens_radar is not None else None
        return GenerationDataClean(
            batch_size=batch_size,
            is_image_batch=False,
            raw_state_vision=[],
            x0_tokens_vision=[],
            num_vision_items_per_sample=[0] * batch_size,
            raw_state_lidar=raw_state_lidar,
            x0_tokens_lidar=x0_tokens_lidar,
            fps_lidar=fps_lidar,
            num_lidar_items_per_sample=num_lidar_items,
            raw_state_radar=raw_state_radar,
            x0_tokens_radar=x0_tokens_radar,
            fps_radar=fps_radar,
            temporal_seconds_radar=temporal_seconds_radar,
            num_radar_items_per_sample=num_radar_items,
            control_weights=data_batch.get("control_weights", None),
        )

    def _collect_lidar_stream(
        self,
        data_batch: dict[str, Any],
        batch_size: int,
    ) -> tuple[list[torch.Tensor] | None, list[int] | None]:
        """Collect the batch's LiDAR range clips as the flat item list the LiDAR VAE encodes.

        ``data_batch["lidar"]`` arrives from the loader as one entry per sample — a list of
        tokenizer-native range clips — and is flattened here the way the vision key is. Both
        tokenizer versions receive the same layout, metric range with unit intensity and a
        validity mask, and normalize it inside encode; only the azimuth canvas differs. The
        tokenizer owns that layout. The per-sample counts
        are written back to the batch, both so a second pass over the same batch sees the
        flat form and so the visualization callbacks can regroup the items once the
        training payload is gone.

        Collection is kept apart from encoding (:meth:`_encode_lidar_items`) so a batch's LiDAR
        encodes can be planned together with its camera encodes (see
        :meth:`_encode_sensor_x0_tokens`).

        Returns:
            The raw range clips and the per-sample item counts; both ``None`` when the batch
            carries no LiDAR.
        """
        raw = data_batch.get("lidar", None)
        if raw is None:
            return None, None

        num_lidar_items_per_sample = data_batch.get("num_lidar_items_per_sample", None)
        if num_lidar_items_per_sample is None:
            # Per-sample form: group the items and record the counts.
            if len(raw) != batch_size:
                raise ValueError(f"The LiDAR stream needs one entry per sample: got {len(raw)} for {batch_size}.")
            grouped = [list(entry) if isinstance(entry, (list, tuple)) else [entry] for entry in raw]
            num_lidar_items_per_sample = [len(items) for items in grouped]
            flat_items = [item for items in grouped for item in items]
        else:
            # Flat form: already grouped on an earlier pass over this batch.
            num_lidar_items_per_sample = [int(count) for count in num_lidar_items_per_sample]
            flat_items = list(raw)
            if len(num_lidar_items_per_sample) != batch_size:
                raise ValueError(
                    "num_lidar_items_per_sample must have one count per sample: "
                    f"got {len(num_lidar_items_per_sample)} counts for batch size {batch_size}."
                )
            if len(flat_items) != sum(num_lidar_items_per_sample):
                raise ValueError(
                    "LiDAR items must match num_lidar_items_per_sample: "
                    f"got {len(flat_items)} items for {sum(num_lidar_items_per_sample)} expected."
                )

        # Cached/packed loaders can retain empty item lists after whole-stream
        # dropout. Preserve the same absent-modality contract as a missing key;
        # an empty latent list would otherwise disagree with has_lidar=False.
        if not flat_items:
            return None, None

        raw_state_lidar: list[torch.Tensor] = []
        for item in flat_items:
            if not isinstance(item, torch.Tensor):
                raise TypeError(f"LiDAR items must be tensors, got {type(item).__name__}.")
            if item.dim() == 4:  # [C,T,H,W]
                item = item.unsqueeze(0)  # [1,C,T,H,W]
            elif item.dim() != 5:
                raise ValueError(f"LiDAR items must have shape [C,T,H,W] or [B,C,T,H,W], got {tuple(item.shape)}.")
            if not torch.is_floating_point(item):
                raise TypeError(f"LiDAR range maps must arrive as floating-point clips, got {item.dtype}.")
            raw_state_lidar.append(item.to(**self.tensor_kwargs_fp32))  # [1,C,T,H,W]

        data_batch["lidar"] = raw_state_lidar
        data_batch["num_lidar_items_per_sample"] = num_lidar_items_per_sample
        return raw_state_lidar, num_lidar_items_per_sample

    def _encode_lidar_items(self, raw_state_lidar: list[torch.Tensor]) -> list[torch.Tensor]:
        """Encode collected LiDAR range clips into x0 latent tokens on this rank."""
        return [self.encode_lidar(state).contiguous().float() for state in raw_state_lidar]

    def _encode_radar_items(
        self,
        raw_state_radar: list[torch.Tensor],
        ambiguity_radar: list[torch.Tensor] | None = None,
        roles: list[str] | None = None,
    ) -> list[torch.Tensor]:
        """Encode each radar clip on its own batch dim.

        Transfer samples carry a map-control clip and a radar-target clip of
        equal ``[1,C,T,H,W]``. Stacking them (B=2) with a T=32 stream window
        made the V1 VAE's circular pad at the 16-head stage allocate ~17 GiB,
        which OOMs an 8-node run once the camera tokens already sit on the GPU.
        One clip at a time plus a 16-frame window fits; the extra VAE pass is
        ~1.4s on a ~24s step.
        """
        if not raw_state_radar:
            return []
        if roles is None:
            roles = [None] * len(raw_state_radar)
        if len(roles) != len(raw_state_radar):
            raise ValueError(f"{len(roles)} radar roles for {len(raw_state_radar)} radar items")
        # The role is passed only when known, so the call is unchanged for callers without roles.
        role_kwargs = [{} if role is None else {"role": role} for role in roles]
        if ambiguity_radar is None:
            return [
                self.encode_radar(state, **kwargs).contiguous().float()
                for state, kwargs in zip(raw_state_radar, role_kwargs, strict=True)
            ]  # list[[1,Cz,Tz,Hz,Wz]]
        return [
            self.encode_radar(state, doppler_ambiguity=ambiguity, **kwargs).contiguous().float()
            for state, ambiguity, kwargs in zip(raw_state_radar, ambiguity_radar, role_kwargs, strict=True)
        ]  # list[[1,Cz,Tz,Hz,Wz]]

    def _encode_radar_stream(
        self,
        data_batch: dict[str, Any],
        batch_size: int,
    ) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None, list[int] | None]:
        """Collect the batch's radar BEV clips (:meth:`_collect_radar_stream`) and encode them into x0 latent tokens.

        Returns:
            The raw BEV clips, their latents, and the per-sample item counts; all
            ``None`` when the batch carries no radar.
        """
        raw_state_radar, ambiguity_radar, num_radar_items_per_sample = self._collect_radar_stream(
            data_batch, batch_size
        )
        if raw_state_radar is None or num_radar_items_per_sample is None:
            return None, None, None
        x0_tokens_radar = self._encode_radar_items(
            raw_state_radar,
            ambiguity_radar,
            roles=radar_item_roles(
                num_radar_items_per_sample, plan_radar_items_per_sensor(data_batch, len(num_radar_items_per_sample))
            ),
        )
        return raw_state_radar, x0_tokens_radar, num_radar_items_per_sample

    def _collect_radar_stream(
        self,
        data_batch: dict[str, Any],
        batch_size: int,
    ) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None, list[int] | None]:
        """Collect the batch's radar BEV clips, in place, as the flat item lists the radar VAE encodes.

        ``data_batch["radar"]`` arrives from the loader in the same per-sample shape the LiDAR
        key does — one entry per sample, each a list of tokenizer-native clips — and is
        flattened here the same way. The clips are on the native polar BEV grid and the
        tokenizer owns their normalization. The per-sample counts are written back to the
        batch for the reasons they are for LiDAR.

        ``data_batch["radar_doppler_ambiguity"]``, when present, holds one ``[T]`` row of
        per-scan Doppler ambiguity per radar item in the same per-sample (or, on a later pass,
        flat) shape. It is flattened alongside the clips, written back flat, and handed to the
        tokenizer, which uses it only when its network needs ``A`` (``phase_plus_a``).
        ``data_batch["radar_scan_seconds"]`` (per-item ``[T]`` scan times, present when the recipe
        places scans by their real time) is flattened and validated the same way; the packer reads it
        back as ``GenerationDataClean.temporal_seconds_radar``. A ``None`` row marks an item without
        measured times (it keeps the untimed placement); a batch whose rows are all ``None`` drops the key.

        The raw clips keep the loader's dtype (e.g. bf16) on the device rather than an fp32 upcast; the latents are
        the same either way. A loader dtype wider than fp32 is converted to fp32.

        Collection is kept apart from encoding (:meth:`_encode_radar_items`) so ``trainer.sample_only`` can write the
        same flat layout into the batch without encoding.

        Returns:
            The raw BEV clips, their Doppler-ambiguity rows (``None`` without any), and the per-sample item counts;
            all ``None`` when the batch carries no radar.
        """
        raw = data_batch.get("radar", None)
        if raw is None:
            return None, None, None
        raw_ambiguity = data_batch.get("radar_doppler_ambiguity", None)
        raw_scan_seconds = data_batch.get("radar_scan_seconds", None)

        def _flatten_rows(raw_rows: Any) -> list[Any] | None:
            """Per-sample lists of per-item rows -> one flat list, in item order."""
            if raw_rows is None:
                return None
            return [row for entry in raw_rows for row in (list(entry) if isinstance(entry, (list, tuple)) else [entry])]

        num_radar_items_per_sample = data_batch.get("num_radar_items_per_sample", None)
        per_sample_rows = num_radar_items_per_sample is None
        if num_radar_items_per_sample is None:
            # Per-sample form: group the items and record the counts.
            if len(raw) != batch_size:
                raise ValueError(f"The radar stream needs one entry per sample: got {len(raw)} for {batch_size}.")
            grouped = [list(entry) if isinstance(entry, (list, tuple)) else [entry] for entry in raw]
            num_radar_items_per_sample = [len(items) for items in grouped]
            flat_items = [item for items in grouped for item in items]
            flat_ambiguity = _flatten_rows(raw_ambiguity)
            # A sample without the row (a front-only sample collated beside surround ones) reads as untimed.
            flat_scan_seconds = _flatten_radar_item_rows(raw_scan_seconds, True, num_radar_items_per_sample)
        else:
            # Flat form: already grouped on an earlier pass over this batch.
            num_radar_items_per_sample = [int(count) for count in num_radar_items_per_sample]
            flat_items = list(raw)
            flat_ambiguity = None if raw_ambiguity is None else list(raw_ambiguity)
            flat_scan_seconds = None if raw_scan_seconds is None else list(raw_scan_seconds)
            if len(num_radar_items_per_sample) != batch_size:
                raise ValueError(
                    "num_radar_items_per_sample must have one count per sample: "
                    f"got {len(num_radar_items_per_sample)} counts for batch size {batch_size}."
                )
            if len(flat_items) != sum(num_radar_items_per_sample):
                raise ValueError(
                    "Radar items must match num_radar_items_per_sample: "
                    f"got {len(flat_items)} items for {sum(num_radar_items_per_sample)} expected."
                )

        # As for LiDAR: a packed loader keeps empty item lists once every sample withheld its
        # radar, which has to read as no radar stream at all, the way a missing key does.
        if not flat_items:
            return None, None, None

        # Raw clips in a dtype that fp32 holds exactly stay in that dtype rather than an fp32 upcast: the tokenizer
        # casts to its own dtype first, so the latents are the same and the clips take less memory.
        raw_state_radar: list[torch.Tensor] = []
        for item in flat_items:
            if not isinstance(item, torch.Tensor):
                raise TypeError(f"Radar items must be tensors, got {type(item).__name__}.")
            if item.dim() == 4:  # [C,T,H,W]
                item = item.unsqueeze(0)  # [1,C,T,H,W]
            elif item.dim() != 5:
                raise ValueError(f"Radar items must have shape [C,T,H,W] or [B,C,T,H,W], got {tuple(item.shape)}.")
            if not torch.is_floating_point(item):
                raise TypeError(f"Radar BEV maps must arrive as floating-point clips, got {item.dtype}.")
            if item.dtype in _RADAR_RAW_EXACT_IN_FP32_DTYPES:
                raw_state_radar.append(item.to(device=self.tensor_kwargs_fp32["device"]))  # [1,C,T,H,W]
            else:
                raw_state_radar.append(item.to(**self.tensor_kwargs_fp32))  # [1,C,T,H,W]

        ambiguity_radar: list[torch.Tensor] | None = None
        if flat_ambiguity is not None:
            if len(flat_ambiguity) != len(raw_state_radar):
                raise ValueError(
                    "radar_doppler_ambiguity must hold one row per radar item: "
                    f"got {len(flat_ambiguity)} rows for {len(raw_state_radar)} items."
                )
            ambiguity_radar = []
            for row, item in zip(flat_ambiguity, raw_state_radar, strict=True):
                row = torch.as_tensor(row)
                if row.ndim != 1 or int(row.shape[0]) != int(item.shape[2]):
                    raise ValueError(
                        f"radar_doppler_ambiguity row {tuple(row.shape)} does not match its item's "
                        f"{int(item.shape[2])} scans."
                    )
                ambiguity_radar.append(row.to(device=item.device, dtype=torch.float32))  # [T]
            data_batch["radar_doppler_ambiguity"] = ambiguity_radar

        if flat_scan_seconds is not None:
            if len(flat_scan_seconds) != len(raw_state_radar):
                raise ValueError(
                    "radar_scan_seconds must hold one row per radar item: "
                    f"got {len(flat_scan_seconds)} rows for {len(raw_state_radar)} items."
                )
            # A ``None`` row is an item without measured times (a sample the loader gave no times, see
            # joint_dataloader.RADAR_ITEM_OPTIONAL_ROW_KEYS); the packer places that item's scans at
            # index / radar_fps exactly as when the batch carries no times at all.
            scan_seconds_radar: list[torch.Tensor | None] = []
            for row, item in zip(flat_scan_seconds, raw_state_radar, strict=True):
                if row is None:
                    scan_seconds_radar.append(None)
                    continue
                row = torch.as_tensor(row)
                if row.ndim != 1 or int(row.shape[0]) != int(item.shape[2]):
                    raise ValueError(
                        f"radar_scan_seconds row {tuple(row.shape)} does not match its item's {int(item.shape[2])} scans."
                    )
                if not bool(torch.isfinite(row).all()):
                    raise ValueError("radar_scan_seconds must be finite.")
                scan_seconds_radar.append(row.to(dtype=torch.float32).cpu())  # [T]
            if all(row is None for row in scan_seconds_radar):
                # No item has measured times: the same batch as one that never carried the key.
                data_batch.pop("radar_scan_seconds", None)
            else:
                data_batch["radar_scan_seconds"] = scan_seconds_radar

        for key in RADAR_ITEM_PASSTHROUGH_ROW_KEYS:
            rows = _flatten_radar_item_rows(
                data_batch.get(key, None), per_sample_rows, num_radar_items_per_sample if per_sample_rows else None
            )
            if rows is None:
                continue
            if len(rows) != len(raw_state_radar):
                raise ValueError(f"{key} must hold one row per radar item: got {len(rows)} for {len(raw_state_radar)}")
            data_batch[key] = rows

        data_batch["radar"] = raw_state_radar
        data_batch["num_radar_items_per_sample"] = num_radar_items_per_sample
        return raw_state_radar, ambiguity_radar, num_radar_items_per_sample

    def _prepare_video_databatch_inplace(self, data_batch: dict[str, Any]) -> None:
        """Add batch dimensions while retaining uint8 pixels until their VAE encode."""
        if self.input_video_key not in data_batch:
            return
        prepared: list[torch.Tensor] = []
        for item in data_batch[self.input_video_key]:
            if not isinstance(item, torch.Tensor):
                item = torch.stack(item)  # [B,C,T,H,W]
            elif item.ndim == 4:
                item = item.unsqueeze(0)  # [1,C,T,H,W]
            if item.dtype != torch.uint8 and not torch.is_floating_point(item):
                raise TypeError(f"Vision pixels must be uint8 or normalized floats, got {item.dtype}.")
            prepared.append(item)
        data_batch[self.input_video_key] = prepared
        data_batch["is_preprocessed"] = all(torch.is_floating_point(item) for item in prepared)

    def _normalize_action_databatch(
        self, data_batch: dict[str, torch.Tensor]
    ) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None, list[str] | None]:
        """Extract aligned action, domain_id, and dataset-family lists from the data batch.

        The joint dataloader produces action and domain_id data as
        ``[[tensor], [None], [tensor], ...]`` (each sample wrapped in a
        single-element list).  This method unwraps inner lists and filters
        out ``None`` entries to produce dense lists suitable for the model,
        **without mutating** ``data_batch``.

        Returns:
            Dense action and domain-ID tensors plus dataset names aligned with
            the non-None action rows. Missing or malformed telemetry metadata
            produces ``None`` for the dataset names without affecting training.
        """
        # Keep normalized actions in FP32 through flow interpolation so adding noise and computing
        # the velocity target do not inherit BF16 quantization. The noisy encoder input is cast to
        # model precision at the action encoder boundary in ``_encode_action``.
        dense_action = unwrap_and_densify(data_batch.get("action", None), self.tensor_kwargs_fp32)
        dense_domain_id = unwrap_and_densify(
            data_batch.get("domain_id", None), {"device": self.tensor_kwargs["device"]}
        )
        dense_action_family = (
            _densify_action_family(data_batch.get("action"), data_batch.get("_action_family"), len(dense_action))
            if dense_action is not None
            else None
        )
        return dense_action, dense_domain_id, dense_action_family

    def _normalize_sound_databatch_inplace(self, data_batch: dict[str, torch.Tensor]) -> list[torch.Tensor] | None:
        """Normalize the plans' sound flags in-place and return the dense sound list.

        The joint dataloader produces sound data as
        ``[[tensor], [None], [tensor], ...]`` (each sample wrapped in a single-element
        list).  This method:

        1. Unwraps inner lists: ``[[t], [None], [t]]`` -> ``[t, None, t]``
        2. Clears ``sequence_plan.has_sound`` for samples whose sound is ``None``
           (kept aligned by ``custom_collate_fn`` preserving ``None`` placeholders).
        3. Filters out None entries: ``[t, None, t]`` -> ``[t, t]``
        4. Moves tensors to the model device.
        5. Returns the dense list, or ``None`` (also stored in ``data_batch["sound"]``)
           if no valid sound data remains.

        Alignment invariant: ``custom_collate_fn`` keeps the ``"sound"`` key
        as a list with ``None`` placeholders for samples that lack audio (e.g.
        audio-extraction failures), so the unwrapped ``raw_state_sound`` is
        1:1 with ``sequence_plan``.  ``SoundSequencePlanBuilder`` already sets
        each plan's ``has_sound`` according to that sample's actual sound
        presence, so clearing flags for ``None`` slots here is just defensive.
        The per-sample slots stay in ``data_batch["sound"]``: the online sampling
        callbacks call ``get_data_and_condition`` again on the trainer's batch (and
        on prefix slices of it), which must see the same alignment.
        """
        raw_state_sound = data_batch.get("sound", None)
        sequence_plans = data_batch.get("sequence_plan", None)
        sound_enabled = self.tokenizer_sound_gen is not None

        def _disable_sound_on_plans() -> None:
            if isinstance(sequence_plans, list):
                for plan in sequence_plans:
                    if hasattr(plan, "has_sound"):
                        plan.has_sound = False
                        plan.condition_frame_indexes_sound = []

        if not isinstance(raw_state_sound, list) or len(raw_state_sound) == 0:
            # No sound entries at all (image-only batches, or every sample
            # came from a non-audio stream).  Defensively clear has_sound on
            # any plan that somehow has it set so packing does not look up
            # missing tensors.
            _disable_sound_on_plans()
            data_batch["sound"] = None
            return

        # Unwrap single-element inner lists produced by IterativeJointDataLoader
        if isinstance(raw_state_sound[0], list):
            raw_state_sound = [item[0] if isinstance(item, list) else item for item in raw_state_sound]

        if not sound_enabled:
            # Model is not configured for sound generation: drop tensors and
            # clear any has_sound flags so packing skips the sound path.
            _disable_sound_on_plans()
            data_batch["sound"] = None
            return

        if isinstance(sequence_plans, list):
            if len(sequence_plans) == len(raw_state_sound):
                # Expected path: 1:1 alignment between plans and per-sample
                # sound slots.  Clear has_sound where the per-sample tensor
                # is None so sequence_packing's idx_sound counter stays in
                # sync with the filtered dense list.
                for plan, sound in zip(sequence_plans, raw_state_sound, strict=True):
                    if hasattr(plan, "has_sound") and sound is None:
                        plan.has_sound = False
                        plan.condition_frame_indexes_sound = []
            else:
                # Length mismatch can only happen if some upstream code path
                # (e.g. a stale collate that drops "sound" when any sample is
                # None) leaves the dense list shorter than the plans.  Without
                # 1:1 alignment we cannot safely associate tensors with plans,
                # so we conservatively disable sound for the whole batch.
                # This trades a small amount of training signal for guaranteed
                # correctness — better than silently feeding sound from one
                # sample into another sample's plan.
                log.warning(
                    f"Sound/plan length mismatch ({len(sequence_plans)} plans vs "
                    f"{len(raw_state_sound)} sound entries). Disabling sound for "
                    "this batch.  Check that custom_collate_fn preserves the "
                    "'sound' key with None placeholders."
                )
                _disable_sound_on_plans()
                data_batch["sound"] = None
                return

        # Filter out None entries (samples without audio) and move to device.
        # After the alignment step above, the remaining dense list has the
        # same cardinality as plans with has_sound=True.
        raw_state_sound = [
            s.to(self.tensor_kwargs["device"]) for s in raw_state_sound if s is not None
        ]  # list of [C,T_audio]

        if len(raw_state_sound) == 0:
            _disable_sound_on_plans()
            data_batch["sound"] = None
            return None
        return raw_state_sound

    def _augment_image_dim_inplace(self, data_batch: dict[str, Any]) -> None:
        """Add image batch/temporal dimensions without normalizing retained pixels."""
        if self.input_image_key not in data_batch:
            return
        prepared: list[torch.Tensor] = []
        for sample in data_batch[self.input_image_key]:
            # Already prepared callback inputs must not gain another dimension.
            if isinstance(sample, torch.Tensor) and sample.ndim in (3, 5):
                sample = [sample]
            for item in sample:
                if item.ndim == 3:
                    item = item.unsqueeze(0).unsqueeze(2)  # [1,C,1,H,W]
                elif item.ndim == 4:
                    item = item.unsqueeze(2)  # [B,C,1,H,W]
                if item.ndim != 5 or item.shape[2] != 1:
                    raise ValueError(f"Expected image layout [B,C,1,H,W], got {tuple(item.shape)}.")
                if item.dtype != torch.uint8 and not torch.is_floating_point(item):
                    raise TypeError(f"Image pixels must be uint8 or normalized floats, got {item.dtype}.")
                prepared.append(item)
        data_batch[self.input_image_key] = prepared
        data_batch["is_preprocessed"] = all(torch.is_floating_point(item) for item in prepared)

    # ------------------ Checkpointing ------------------

    def state_dict(
        self,
        destination: dict[str, Any] | None = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> dict[str, Any]:
        """Return checkpointable model weights using OmniMoT's flat key layout.

        The regular network is saved under ``net.*`` keys.  When EMA is
        enabled, the EMA copy is saved under matching ``net_ema.*`` keys so
        the DCP loader can materialize both trees from one flat state dict.
        The optional ``prefix`` is prepended before those namespaces, matching
        the ``torch.nn.Module.state_dict`` convention.

        The full ``torch.nn.Module.state_dict`` signature (``destination``,
        ``prefix``, ``keep_vars``) is honored so this module behaves correctly
        when a parent module's ``state_dict`` recurses into it: PyTorch ignores
        the child return value and expects the entries to be written into the
        provided ``destination`` mapping.

        If ``exclude_reasoner_weights_from_checkpoint`` is enabled, the
        understanding/reasoner tower keys are omitted from both regular and
        EMA state dicts; generation-pathway weights and VFM heads remain
        checkpointed.
        """
        reg_state_dict = self._net_state_dict(
            self.net,
            prefix=prefix + "net.",
            keep_vars=keep_vars,
        )

        if self.config.ema.enabled:
            ema_state_dict = self._net_state_dict(
                self.net_ema,
                prefix=prefix + "net_ema.",
                keep_vars=keep_vars,
            )
        else:
            ema_state_dict = {}

        if destination is not None:
            destination.update(reg_state_dict)
            destination.update(ema_state_dict)
            return destination

        return {**reg_state_dict, **ema_state_dict}

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> _IncompatibleKeys:
        """
        Loads a state dictionary into the model and optionally its EMA counterpart.

        Parameters:
            state_dict (Mapping[str, Any]): A dictionary containing separate state
                dictionaries for the model and potentially for an EMA version of the model
                under the keys 'net' and 'net_ema', respectively.
            strict (bool, optional): Must be False. Missing and unexpected keys are
                returned to the caller in an `_IncompatibleKeys` object so the DCP
                wrapper can report them after `set_model_state_dict` completes.
                Passing True raises ValueError.
            assign (bool, optional): Must be False. Assign-mode loading is not
                supported by this checkpoint path; passing True raises ValueError.
                Defaults to False.

        Returns:
            _IncompatibleKeys: A tuple containing the missing and unexpected keys.
        """
        # Note that strict must be set to False to avoid facing errors inside the
        # `set_model_state_dict` function in the parent class. The caller must check
        # the returned `_IncompatibleKeys` to get the missing and unexpected keys,
        # and raise errors if needed.
        if strict:
            raise ValueError("Strict mode is not supported for OmniMoTModel load_state_dict")
        if assign:
            raise ValueError("Assign mode is not supported for OmniMoTModel load_state_dict")

        missing_keys: list[str] = []
        unexpected_keys: list[str] = []

        _reg_state_dict = collections.OrderedDict()
        _ema_state_dict = collections.OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("net."):
                _reg_state_dict[k.removeprefix("net.")] = v
            elif k.startswith("net_ema.") and self.config.ema.enabled:
                _ema_state_dict[k.removeprefix("net_ema.")] = v
            else:
                # If the key is prefixed with "net_ema." but EMA is not enabled, it
                # is unexpected. If the key is not prefixed with "net." or "net_ema.",
                # it is unexpected.
                unexpected_keys.append(k)

        reg_results = self._load_net_state_dict(self.net, _reg_state_dict)
        missing_keys.extend(f"net.{k}" for k in reg_results.missing_keys)
        unexpected_keys.extend(f"net.{k}" for k in reg_results.unexpected_keys)

        if self.config.ema.enabled:
            ema_results = self._load_net_state_dict(self.net_ema, _ema_state_dict)
            missing_keys.extend(f"net_ema.{k}" for k in ema_results.missing_keys)
            unexpected_keys.extend(f"net_ema.{k}" for k in ema_results.unexpected_keys)

        return _IncompatibleKeys(missing_keys=missing_keys, unexpected_keys=unexpected_keys)

    def _net_state_dict(
        self,
        net: torch.nn.Module,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> dict[str, Any]:
        if self.config.exclude_reasoner_weights_from_checkpoint:
            return {
                k: v
                for k, v in net.state_dict(prefix=prefix, keep_vars=keep_vars).items()
                if not _is_reasoner_state_dict_key(k.removeprefix(prefix))
            }
        else:
            return net.state_dict(prefix=prefix, keep_vars=keep_vars)

    def _load_net_state_dict(
        self,
        net: torch.nn.Module,
        state_dict: Mapping[str, Any],
    ) -> _IncompatibleKeys:
        if self.config.exclude_reasoner_weights_from_checkpoint:
            # Leave pretrained reasoner weights untouched even if an incoming
            # checkpoint contains them, and tolerate their absence when they
            # were intentionally not checkpointed.
            state_dict = collections.OrderedDict(
                (k, v) for k, v in state_dict.items() if not _is_reasoner_state_dict_key(k)
            )

        ret: _IncompatibleKeys = net.load_state_dict(state_dict, strict=False, assign=False)

        if self.config.exclude_reasoner_weights_from_checkpoint:
            missing_keys = [k for k in ret.missing_keys if not _is_reasoner_state_dict_key(k)]
        else:
            missing_keys = ret.missing_keys

        return _IncompatibleKeys(missing_keys=missing_keys, unexpected_keys=ret.unexpected_keys)

    # ------------------ public methods ------------------

    def model_param_stats(self) -> Dict[str, int]:
        return {"total_learnable_param_num": self._param_count}

    def is_image_batch(self, data_batch: dict[str, torch.Tensor]) -> bool:
        """Check if the data_batch contains images (vs. videos).

        We handle two types of data_batch: one from a joint_dataloader where "dataset_name" can
        differentiate image_batch and video_batch, another from a single dataloader which we
        assume as video_data by default.
        """
        if "sample_is_image" in data_batch:
            flags = data_batch["sample_is_image"]
            return bool(flags) and all(flags)
        is_image = self.input_image_key in data_batch
        is_video = self.input_video_key in data_batch
        if not (is_image or is_video):
            # The LiDAR-only recipe decodes no camera, so it carries neither key and this is not
            # an image batch. Require its dedicated stream here so a corrupted camera batch that
            # lost its media key still fails at the original classification boundary.
            if "lidar" not in data_batch:
                raise ValueError(
                    "A batch must carry exactly one camera stream or the dedicated LiDAR stream; "
                    f"found neither {self.input_image_key!r}, {self.input_video_key!r}, nor 'lidar'."
                )
            return False
        assert is_image != is_video, (
            "Only one of the input_image_key or input_video_key should be present in the data_batch."
        )
        return is_image

    def denoise(
        self,
        net: torch.nn.Module | None = None,
        data_batch_packed: PackedSequence | None = None,
        memory: MemoryState | None = None,
        video_temporal_causal: bool | None = None,
    ) -> dict:
        """
        Runs the MoT network on a packed multi-modal sequence to predict velocity (v) targets.

        Args:
            data_batch_packed: PackedSequence from `pack_input_sequence(...)`.
            memory: Optional pre-built MemoryState for autoregressive generation
                or KV-cache training.
            video_temporal_causal: Per-call attention-mode override forwarded to
                ``Cosmos3VFMNetwork.forward``; ``None`` (default) keeps the
                config-selected mode.

        Returns:
            dict containing:
                - "preds_vision": list[Tensor[C,T,H,W]], one per sample.
                - "preds_lidar": Velocity prediction for the LiDAR stream (if the network carries it).
                - "preds_radar": Velocity prediction for the radar stream (if the network carries it).
                - "preds_action": Velocity prediction for action modality (if action_gen enabled).
                - "preds_sound": Velocity prediction for sound modality (if sound_gen enabled).
                - "lbl_metadata_und": Load balancing metadata for understanding pathway (if present).
                - "lbl_metadata_gen": Load balancing metadata for generation pathway (if present).
        """
        net = net or self.net
        packed_input: PackedSequence | FSDPOpaqueInput | None = data_batch_packed
        if data_batch_packed is not None and torch.is_grad_enabled() and not holds_grad_tensors(data_batch_packed):
            # FSDP2's root pre-forward would walk every per-item entry of the pack looking for
            # tensors that require grad, and find none; the network's hook unwraps the holder.
            packed_input = FSDPOpaqueInput(data_batch_packed)
        # --- Denoiser FLOP accounting (request-scoped, opt-in; no-op without a recorder) ---
        # Counted here: every inference path (``_velocity``, ``_get_velocity``) reaches the network through denoise.
        flop_stats = active_generation_flop_stats()
        if flop_stats is not None:
            if getattr(self, "_diffusion_cache_begin_step", None) is not None:
                # The diffusion cache can skip denoiser work on some steps; those skips are not counted here.
                flop_stats.mark_unsupported("diffusion_cache", "diffusion cache may skip denoiser forwards")
            for sensor in ("lidar", "radar"):
                sensor_data = getattr(data_batch_packed, sensor, None)
                if sensor_data is not None and sensor_data.sequence_indexes is not None:
                    # The estimator has no LiDAR/radar projection, MLP or attention terms yet.
                    flop_stats.mark_unsupported(sensor, f"{sensor} generation tokens are not counted")
            # ``None`` resolves to the network's configured mode, as in ``Cosmos3VFMNetwork.forward``; inference
            # callers leave it ``None`` on a ``video_temporal_causal`` checkpoint.
            effective_video_temporal_causal = (
                bool(getattr(net, "video_temporal_causal", False))
                if video_temporal_causal is None
                else bool(video_temporal_causal)
            )
            if effective_video_temporal_causal or (memory is not None and not is_inference_text_kv_memory(memory)):
                # Autoregressive attention reads a KV history whose length this estimator does not see, and a packed
                # chunk without text carries only generation splits.
                flop_stats.mark_unsupported(
                    "autoregressive", "autoregressive attention over a KV history is not modeled"
                )
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                flop_stats.mark_unsupported(
                    "cuda_graph", "this forward runs inside a CUDA graph capture; replays do not pass through denoise"
                )
            # Read before the forward: the first forward of a branch fills the cache, later ones reuse it.
            reasoner_kv_cached = memory is not None and bool(memory.is_gen_only())
            # Under component offload the first forward prefills the text K/V inside ``net(...)`` (counted by
            # ``record_text_prefill``), so that forward must not charge the text a second time.
            text_prefills_before = flop_stats.text_prefill_calls
            flop_stats.mark_forward_start()

        try:
            out_net = net(
                packed_seq=packed_input,
                memory=memory,
                video_temporal_causal=video_temporal_causal,
            )
        finally:
            if flop_stats is not None:
                flop_stats.mark_forward_end()
        if flop_stats is not None:
            if flop_stats.text_prefill_calls != text_prefills_before:
                reasoner_kv_cached = True
            # The network embeds one timestep and broadcasts it only when packing proved every noisy row shares it
            # (``_embed_packed_timesteps``); otherwise the embedder runs over every noisy row of each modality.
            timestep_embedding_rows: int | None = None
            if not data_batch_packed.uses_single_timestep:
                timestep_embedding_rows = sum(
                    len(modality.mse_loss_indexes)
                    for modality in (data_batch_packed.vision, data_batch_packed.action, data_batch_packed.sound)
                    if modality is not None
                )
            # Counted only after the forward returned: a failed forward executed no complete invocation.
            flop_stats.record_forward(
                reasoner_tokens=int(data_batch_packed.text_indexes.shape[0]),
                vision_tokens=len(data_batch_packed.vision.sequence_indexes) if data_batch_packed.vision else 0,
                action_tokens=len(data_batch_packed.action.sequence_indexes) if data_batch_packed.action else 0,
                sound_tokens=len(data_batch_packed.sound.sequence_indexes) if data_batch_packed.sound else 0,
                # The network projects only noisy rows to predictions; conditioning rows are input-only.
                vision_pred_tokens=len(data_batch_packed.vision.mse_loss_indexes) if data_batch_packed.vision else 0,
                action_pred_tokens=len(data_batch_packed.action.mse_loss_indexes) if data_batch_packed.action else 0,
                sound_pred_tokens=len(data_batch_packed.sound.mse_loss_indexes) if data_batch_packed.sound else 0,
                timestep_embedding_rows=timestep_embedding_rows,
                split_lens=data_batch_packed.split_lens,
                attn_modes=data_batch_packed.attn_modes,
                reasoner_kv_cached=reasoner_kv_cached,
            )
        output_dict = dict()
        output_dict["preds_vision"] = out_net["preds_vision"]
        if "preds_lidar" in out_net:
            output_dict["preds_lidar"] = out_net["preds_lidar"]
        if "preds_radar" in out_net:
            output_dict["preds_radar"] = out_net["preds_radar"]
        if self.config.action_gen and "preds_action" in out_net:
            output_dict["preds_action"] = out_net["preds_action"]
        if self.config.sound_gen and "preds_sound" in out_net:
            output_dict["preds_sound"] = out_net["preds_sound"]
        for key, value in out_net.items():
            if "lbl_metadata_" in key:
                output_dict[key] = value

        return output_dict

    @torch.no_grad()
    def encode(self, state: torch.Tensor) -> torch.Tensor:
        with vae_component_guard("vae_encoder"):
            return self.tokenizer_vision_gen.encode(state)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        with vae_component_guard("vae_decoder"):
            return self.tokenizer_vision_gen.decode(latent)

    @torch.no_grad()
    def encode_lidar(self, state: torch.Tensor) -> torch.Tensor:
        """Encode a LiDAR range clip with the LiDAR VAE."""
        record_uncounted_work("lidar_codec", "the LiDAR tokenizer has no FLOP estimator")
        return self._require_lidar_tokenizer().encode(state)

    @torch.no_grad()
    def decode_lidar(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode LiDAR latents to range pixels with the LiDAR VAE.

        The stream keeps its own VAE's channel count end to end, so a latent arrives here
        at the width its decoder expects. Both tokenizer versions return metric range,
        unit intensity, and a resolved mask, so the visualizers downstream never branch
        on which one is configured.
        """
        record_uncounted_work("lidar_codec", "the LiDAR tokenizer has no FLOP estimator")
        return self._require_lidar_tokenizer().decode(latent)

    def radar_tokenizer_needs_ambiguity(self) -> bool:
        """Whether the radar VAE's network takes the per-scan Doppler ambiguity ``A`` at encode.

        True for ``phase_plus_a`` (A in channel 6) and ``phase_magnitude`` networks and for
        A-conditioned ones; V0 / V1 (native sin/cos) never read it.
        """
        network = getattr(self._require_radar_tokenizer(), "model", None)
        representation = getattr(network, "doppler_representation", "phase")
        return representation in ("phase_plus_a", "phase_magnitude") or bool(getattr(network, "a_conditioning", False))

    @torch.no_grad()
    def encode_radar(
        self, state: torch.Tensor, doppler_ambiguity: torch.Tensor | None = None, role: str | None = None
    ) -> torch.Tensor:
        """Encode a radar BEV clip ``[1,6,T,H,W]`` with the radar VAE.

        ``doppler_ambiguity`` ``[T]`` (or ``[1,T]``, m/s) is the item's per-scan A. It is passed
        on only to a tokenizer that needs it (``radar_tokenizer_needs_ambiguity``), which then
        refuses to run without it; for V0 / V1 the call is exactly ``encode(state)``. ``role``
        ("map" control / "radar" target) reaches only a tokenizer with per-role latent statistics.
        """
        record_uncounted_work("radar_codec", "the radar tokenizer has no FLOP estimator")
        tokenizer = self._require_radar_tokenizer()
        role_kwargs = {"role": role} if role is not None and _has_role_latent_stats(tokenizer) else {}
        if not self.radar_tokenizer_needs_ambiguity():
            return tokenizer.encode(state, **role_kwargs)
        if doppler_ambiguity is None:
            raise ValueError(
                "The radar tokenizer needs the per-scan Doppler ambiguity (radar_doppler_ambiguity) "
                "but the batch carries none."
            )
        ambiguity = torch.as_tensor(doppler_ambiguity).to(device=state.device, dtype=torch.float32)
        return tokenizer.encode(state, doppler_ambiguity=ambiguity.reshape(state.shape[0], -1), **role_kwargs)

    @torch.no_grad()
    def decode_radar(self, latent: torch.Tensor, role: str = "radar") -> torch.Tensor:
        """Decode radar latents to BEV pixels with the radar VAE.

        The stream keeps its own VAE's channel count end to end, so a latent arrives here
        at the width its decoder expects, on the native polar grid the tokenizer was
        trained on. A ``phase_plus_a`` tokenizer also decodes a per-scan Doppler ambiguity
        ``A_hat``; :meth:`decoded_radar_ambiguity` returns it once for the latest decode. ``role``
        defaults to the radar target (what generation and the KPI dumps decode); it matters
        only for a tokenizer with per-role latent statistics.
        """
        record_uncounted_work("radar_codec", "the radar tokenizer has no FLOP estimator")
        tokenizer = self._require_radar_tokenizer()
        if _has_role_latent_stats(tokenizer):
            return tokenizer.decode(latent, role=role)
        return tokenizer.decode(latent)

    @torch.no_grad()
    def decoded_radar_ambiguity(self, decoded: torch.Tensor) -> torch.Tensor | None:
        """Per-scan ``A_hat`` ``[B,T]`` (m/s) of the latest :meth:`decode_radar` call, or None.

        ``decoded`` is that call's output ``[B,6,T,H,W]``. ``A_hat`` is the mean of the decoded A
        channel over the decoded occupied cells (NaN on a scan with none), the same read as the
        tokenizer evaluation's ``decode_ambiguity``. None for a tokenizer without an A channel.

        The read releases the tokenizer's raw 7-channel decode (``last_raw_reconstruction``), so a
        second call for the same decode returns None. Otherwise that output, ~3.6 GiB in bf16 for a
        265-scan clip, would stay on the GPU through the training steps after every sampling draw.
        """
        tokenizer = self._require_radar_tokenizer()
        network = getattr(tokenizer, "model", None)
        if getattr(network, "doppler_representation", "phase") != "phase_plus_a":
            return None
        raw = getattr(tokenizer, "last_raw_reconstruction", None)
        if raw is None:
            return None
        # Release it before reading, so neither a successful read nor a mismatch error leaves it on the device.
        tokenizer.last_raw_reconstruction = None
        from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import decode_ambiguity
        from cosmos_framework.data.tokenizer.radar.grid import MASK

        if decoded.ndim == 4:
            decoded = decoded.unsqueeze(0)
        if tuple(raw.shape[-3:]) != tuple(decoded.shape[-3:]) or raw.shape[0] != decoded.shape[0]:
            raise ValueError(f"decoded clip {tuple(decoded.shape)} is not the latest radar decode {tuple(raw.shape)}")
        cells = decoded[:, MASK : MASK + 1].to(raw.device) >= 0.5
        return decode_ambiguity(raw, cells).float()  # [B,T]

    @torch.no_grad()
    def encode_sound(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode audio waveform into latent tokens.

        Args:
            waveform: Audio tensor of shape (C, N). A batch dim is added/removed
                      internally since AVAE expects (B, C, N).
                      Mono audio is duplicated to stereo if the tokenizer expects 2 channels.
        """
        record_uncounted_work("sound_codec", "the sound tokenizer has no FLOP estimator")
        assert self.tokenizer_sound_gen is not None, "Sound tokenizer not initialized"
        # Ensure correct number of channels (AVAE typically expects stereo)
        expected_channels = self.tokenizer_sound_gen.audio_channels
        if waveform.shape[0] == 1 and expected_channels == 2:
            waveform = waveform.repeat(2, 1)  # mono → stereo
        elif waveform.shape[0] > expected_channels:
            waveform = waveform[:expected_channels]
        # AVAE expects (B, C, N)
        latent = self.tokenizer_sound_gen.encode(waveform.unsqueeze(0))  # [1,sound_channels,T_sound]
        return latent.squeeze(0)  # [sound_channels,T_sound]

    @torch.no_grad()
    def decode_sound(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode sound latent tokens back to waveform.

        Args:
            latent: Sound latent tensor of shape (C, T). A batch dim is added/removed
                    internally since AVAE expects (B, C, T).
        """
        record_uncounted_work("sound_codec", "the sound tokenizer has no FLOP estimator")
        assert self.tokenizer_sound_gen is not None, "Sound tokenizer not initialized"
        # AVAE expects (B, C, T)
        waveform = self.tokenizer_sound_gen.decode(latent.unsqueeze(0))  # [1,audio_channels,N_samples]
        return waveform.squeeze(0)  # [audio_channels,N_samples]

    def _get_sound_fps_for_rope(self) -> float:
        """Compute the sound FPS to pass to RoPE for temporal alignment with video.

        Returns the sound tokenizer's latent rate (e.g., 25 Hz for 48kHz/1920 hop).
        This is passed as input_fps to the sound RoPE's generate_embeddings(), where
        the FPS modulation formula aligns sound indices with video indices.
        """
        return float(self.config.sound_latent_fps)

    def get_video_height_width(self) -> Tuple[int, int]:
        return VIDEO_RES_SIZE_INFO[self.config.resolution]["9,16"]

    def get_video_latent_height_width(self) -> Tuple[int, int]:
        height, width = VIDEO_RES_SIZE_INFO[self.config.resolution]["9,16"]
        return (
            height // self.tokenizer_vision_gen.spatial_compression_factor,
            width // self.tokenizer_vision_gen.spatial_compression_factor,
        )

    def get_num_video_latent_frames(self) -> int:
        return self.config.state_t

    @contextmanager
    def ema_scope(self, context=None, is_cpu=False):
        if self.config.ema.enabled:
            # https://github.com/pytorch/pytorch/issues/144289
            for module in self.net.modules():
                if isinstance(module, FSDPModule):
                    module.reshard()
            self.net_ema_worker.cache(self.net.parameters(), is_cpu=is_cpu)
            self.net_ema_worker.copy_to(src_model=self.net_ema, tgt_model=self.net)
            if context is not None:
                log.info(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.config.ema.enabled:
                for module in self.net.modules():
                    if isinstance(module, FSDPModule):
                        module.reshard()
                self.net_ema_worker.restore(self.net.parameters())
                if context is not None:
                    log.info(f"{context}: Restored training weights")

    def add_lora(
        self,
        network: torch.nn.Module,
        lora_rank: int,
        lora_alpha: int,
        lora_target_modules: str,
        lora_expert_rank: int = 0,
        lora_expert_alpha: float = 0.0,
    ) -> torch.nn.Module:
        """Pre-FSDP LoRA injection — see :func:`inject_lora_pre_fsdp` for details."""
        from cosmos_framework.runtime.transforms.lora import inject_lora_pre_fsdp

        self.lora_alpha = lora_alpha
        return inject_lora_pre_fsdp(
            network,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_target_modules=lora_target_modules,
            lora_expert_rank=lora_expert_rank,
            lora_expert_alpha=lora_expert_alpha,
        )

    def _init_lora_weights_post_materialization(self, network: torch.nn.Module) -> None:
        """Post-materialization LoRA init — see :func:`init_lora_weights_post_materialization`."""
        from cosmos_framework.runtime.transforms.lora import init_lora_weights_post_materialization

        init_lora_weights_post_materialization(network)

    def _copy_timestep_to_template(self, timesteps: torch.Tensor | None, timestep: torch.Tensor) -> None:
        """Copy the sampler timestep into a packed template — see :func:`pack_templates.copy_timestep`."""
        pack_templates.copy_timestep(timesteps, timestep)

    def _update_inference_pack_template(
        self,
        packed_sequence: PackedSequence,
        noise_x_vision: list[torch.Tensor],
        noise_x_lidar: list[torch.Tensor] | None,
        noise_x_radar: list[torch.Tensor] | None,
        noise_x_action: list[torch.Tensor] | None,
        noise_x_sound: list[torch.Tensor] | None,
        timestep: torch.Tensor,
    ) -> PackedSequence:
        """Refresh noisy tokens and timesteps in a request-local packed sequence template."""
        if packed_sequence.vision is not None:
            packed_sequence.vision.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_vision]  # list[[C,T,H,W]]
            self._copy_timestep_to_template(packed_sequence.vision.timesteps, timestep)

        if noise_x_lidar is not None:
            assert packed_sequence.lidar is not None, "packed_sequence.lidar must exist when LiDAR noise is present"
            packed_sequence.lidar.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_lidar]  # list[[C,T,H,W]]
            self._copy_timestep_to_template(packed_sequence.lidar.timesteps, timestep)

        if noise_x_radar is not None:
            assert packed_sequence.radar is not None, "packed_sequence.radar must exist when radar noise is present"
            packed_sequence.radar.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_radar]  # list[[C,T,H,W]]
            self._copy_timestep_to_template(packed_sequence.radar.timesteps, timestep)

        if noise_x_action is not None:
            assert packed_sequence.action is not None, "packed_sequence.action must exist when action noise is present"
            packed_sequence.action.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_action]  # list[[T,D]]
            self._copy_timestep_to_template(packed_sequence.action.timesteps, timestep)

        if noise_x_sound is not None:
            assert packed_sequence.sound is not None, "packed_sequence.sound must exist when sound noise is present"
            packed_sequence.sound.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_sound]  # list[[C_sound,T]]
            self._copy_timestep_to_template(packed_sequence.sound.timesteps, timestep)

        return packed_sequence

    def _derive_include_end_of_generation_token(self) -> bool:
        impl = self.config.joint_attn_implementation
        assert impl in get_args(JointAttnImplementation), (
            f"Invalid joint_attn_implementation: {impl}. Must be one of {get_args(JointAttnImplementation)}."
        )
        return False

    def _apply_inference_caption_plan(
        self,
        sequence_plans: list[SequencePlan],
        caption_groups: list[list[str]] | None,
    ) -> None:
        """Tell each plan how many captions *this* call packs for its sample.

        The inference counterpart of :meth:`_apply_per_view_caption_plan`, and it sets
        ``text_view_ids`` unconditionally -- ``None`` included -- rather than leaving whatever
        is already on the plan. The plans belong to the data batch
        (``build_sequence_plans_from_data_batch`` hands back the batch's own objects), and the
        sampling callbacks sample from the batch the training step just ran, so a per-view
        layout written by that step would otherwise outlive it here and declare more captions
        than the captions tokenized below can fill.
        """
        if caption_groups is None:
            for plan in sequence_plans:
                plan.text_view_ids = None
            return
        self._check_per_view_captions_supported()
        if len(caption_groups) != len(sequence_plans):
            raise ValueError(
                f"The batch carries per-view captions for {len(caption_groups)} samples but has "
                f"{len(sequence_plans)} sequence plans."
            )
        for sample_idx, (sample_captions, plan) in enumerate(zip(caption_groups, sequence_plans)):
            if not sample_captions:
                raise ValueError(f"Sample {sample_idx} carries no per-view caption.")
            plan.text_view_ids = list(range(len(sample_captions)))

    def _get_inference_text_tokens(
        self, data_batch: dict, has_negative_prompt: bool, caption_groups: list[list[str]] | None = None
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Tokenize conditional and unconditional captions for inference.

        Delegates the per-caption chat-template tokenization to
        :meth:`_tokenize_captions` (the same helper backing the public
        :meth:`tokenize_text`) so there is a single source of truth for
        how raw captions become token ids.

        ``caption_groups`` (from :func:`_per_view_caption_groups`) flattens a per-view batch
        sample by sample, camera by camera -- the order the packer reads captions back in,
        consuming each sample's ``text_view_ids`` count.
        """
        use_system_prompt = self.vlm_config.use_system_prompt
        system_prompt: str | None = data_batch.get("system_prompt")

        cond_captions = (
            [caption for sample_captions in caption_groups for caption in sample_captions]
            if caption_groups is not None
            else data_batch[self.input_caption_key]
        )

        cond_tokens = self._tokenize_captions(
            cond_captions,
            use_system_prompt=use_system_prompt,
            system_prompt=system_prompt,
            is_video=False,
        )

        if has_negative_prompt:
            neg_key = "neg_" + self.input_caption_key
            if neg_key not in data_batch:
                raise ValueError(f"Negative prompt ({neg_key}) not found")
            uncond_captions = _expand_negative_captions(data_batch[neg_key], caption_groups)
        else:
            uncond_captions = [""] * len(cond_tokens)

        uncond_tokens = self._tokenize_captions(
            uncond_captions,
            use_system_prompt=use_system_prompt,
            system_prompt=system_prompt,
            is_video=False,
        )
        return cond_tokens, uncond_tokens

    def _release_inference_raw_vision(
        self,
        data_batch: dict[str, Any],
        gen_data_clean: GenerationDataClean,
    ) -> None:
        """Release opted-in raw vision tensors after VAE encoding.

        Inference callers provide the exact CPU items needed for output bookkeeping;
        every other raw item is discarded. Encoded vision latents and their shape
        metadata remain on the inference device for sequence packing and denoising.
        """
        retained_items = data_batch.pop(INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY, None)
        if retained_items is None:
            return
        if not isinstance(retained_items, list) or not all(
            isinstance(item, torch.Tensor) and item.device.type == "cpu" for item in retained_items
        ):
            raise TypeError(f"{INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY} must be a list of CPU vision tensors.")

        media_key = self.input_image_key if self.input_image_key in data_batch else self.input_video_key
        raw_items = data_batch.get(media_key)
        if not isinstance(raw_items, list):
            raise TypeError(f"Expected data_batch[{media_key!r}] to be a list before releasing raw vision tensors.")

        # Prompt upsampling can shallow-copy data_batch before this point. Mutate the
        # shared finalized media list in place so the caller's batch, which is used
        # later for output saving, observes the cleanup.
        raw_items[:] = retained_items
        gen_data_clean.raw_state_vision = None

    def _get_velocity(
        self,
        *,
        net: torch.nn.Module | None = None,
        noise_x: list[torch.Tensor],
        timestep: torch.Tensor,
        text_tokens: list[list[int]],
        sequence_plans: list[SequencePlan],
        gen_data_clean: GenerationDataClean,
        skip_text_tokens: bool = False,
        packed_sequence_template: PackedSequence | None = None,
        memory: MemoryState | None = None,
        has_noisy_actions: bool,
        action_timestep: torch.Tensor | None = None,
        radar_timestep: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """
        Compute velocity prediction for a single sampling step.

        This method handles the full pipeline for one denoising step:
        1. Splits flattened noise_x into vision (and action) parts per sample
        2. Packs the input sequence with current noisy latents
        3. Runs the network via self.denoise()
        4. Applies velocity masks (zeroes out conditioned parts)
        5. Returns flattened velocities (concatenated vision + action per sample)

        Args:
            noise_x: List of noisy latents, each containing concatenated
                     vision (and optionally action) noise.
                     len(noise_x) == B, noise_x[i] is shape (D)
            timestep: Current timestep for each sample
            text_tokens: Tokenized text for each sample
            sequence_plans: Pre-computed sequence plans (from _prepare_inference_data)
            gen_data_clean: Pre-computed clean data (from _prepare_inference_data)
            skip_text_tokens: If True, skip text tokens (for CFG unconditional branch)
            packed_sequence_template: Optional request-local packed metadata template.
            memory: Optional request-local text K/V cache state for this CFG branch.
            has_noisy_actions: Whether actions are denoising targets, i.e. whether
                noise_x was laid out as [vision | action | sound]. Must be the
                packer-derived value from _prepare_inference_data so both sides
                split the flat state identically.
            action_timestep: Optional action timestep when actions step on their own grid.
            radar_timestep: Optional radar timestep when radar steps on its own grid
                (``rectified_flow_inference_config.shift_radar``); None keeps radar on ``timestep``.

        Returns:
            Stacked flattened velocity tensors (one per sample), each containing
            concatenated vision (and optionally action) velocity
        """
        n_samples = len(noise_x)
        is_image_batch = gen_data_clean.is_image_batch
        has_action = self.config.action_gen and any(plan.has_action for plan in sequence_plans)
        if has_noisy_actions and not has_action:
            raise ValueError("has_noisy_actions=True requires an action-bearing sequence")
        num_items = gen_data_clean.num_vision_items_per_sample  # None for standard T2I/T2V
        has_sound = self.config.sound_gen and any(plan.has_sound for plan in sequence_plans)

        has_lidar = gen_data_clean.x0_tokens_lidar is not None
        num_lidar_items = gen_data_clean.num_lidar_items_per_sample

        has_radar = gen_data_clean.x0_tokens_radar is not None
        num_radar_items = gen_data_clean.num_radar_items_per_sample

        # Split flattened noise_x into vision, LiDAR, radar, action, and sound parts per sample
        # Order must match _prepare_inference_data:
        # [vision | lidar (if present) | radar (if present) | action (if present) | sound (if present)]
        noise_x_vision: list[torch.Tensor] = []
        noise_x_lidar: list[torch.Tensor] | None = [] if has_lidar else None
        noise_x_radar: list[torch.Tensor] | None = [] if has_radar else None
        noise_x_action: list[torch.Tensor] | None = [] if has_noisy_actions else None
        noise_x_sound: list[torch.Tensor] | None = [] if has_sound else None

        vision_offset = 0  # tracks position in the flat x0_tokens_vision list
        lidar_offset = 0  # tracks position in the flat x0_tokens_lidar list
        radar_offset = 0  # tracks position in the flat x0_tokens_radar list
        idx_action = 0
        idx_sound = 0
        for i in range(n_samples):
            n_vis = num_items[i] if num_items is not None else 1
            offset = 0
            for j in range(n_vis):
                vision_shape = gen_data_clean.x0_tokens_vision[vision_offset + j].shape
                vision_dim = int(torch.prod(torch.tensor(vision_shape)))
                noise_vision_ij = noise_x[i][offset : offset + vision_dim].reshape(vision_shape)
                noise_x_vision.append(noise_vision_ij)
                offset += vision_dim
            vision_offset += n_vis

            if noise_x_lidar is not None and sequence_plans[i].has_lidar:
                n_lidar = num_lidar_items[i] if num_lidar_items is not None else 1
                for j in range(n_lidar):
                    lidar_shape = gen_data_clean.x0_tokens_lidar[lidar_offset + j].shape
                    lidar_dim = int(torch.prod(torch.tensor(lidar_shape)))
                    noise_x_lidar.append(noise_x[i][offset : offset + lidar_dim].reshape(lidar_shape))
                    offset += lidar_dim
                lidar_offset += n_lidar

            if noise_x_radar is not None and sequence_plans[i].has_radar:
                n_radar = num_radar_items[i] if num_radar_items is not None else 1
                for j in range(n_radar):
                    radar_shape = gen_data_clean.x0_tokens_radar[radar_offset + j].shape
                    radar_dim = int(torch.prod(torch.tensor(radar_shape)))
                    noise_x_radar.append(noise_x[i][offset : offset + radar_dim].reshape(radar_shape))
                    offset += radar_dim
                radar_offset += n_radar

            if has_noisy_actions and noise_x_action is not None and sequence_plans[i].has_action:
                assert gen_data_clean.x0_tokens_action is not None
                action_shape = gen_data_clean.x0_tokens_action[idx_action].shape
                action_dim = int(torch.prod(torch.tensor(action_shape)))
                noise_x_action.append(noise_x[i][offset : offset + action_dim].reshape(action_shape))  # [T,action_dim]
                offset += action_dim
                idx_action += 1

            # Extract sound if present for this sample
            if has_sound and noise_x_sound is not None and sequence_plans[i].has_sound:
                assert gen_data_clean.x0_tokens_sound is not None
                sound_shape = gen_data_clean.x0_tokens_sound[idx_sound].shape
                sound_dim = int(torch.prod(torch.tensor(sound_shape)))
                noise_x_sound.append(
                    noise_x[i][offset : offset + sound_dim].reshape(sound_shape)
                )  # [sound_channels,T_sound]
                offset += sound_dim
                idx_sound += 1

        if has_action:
            if has_noisy_actions:
                x0_action_tokens = noise_x_action
            else:
                x0_action_tokens = gen_data_clean.x0_tokens_action
        else:
            x0_action_tokens = None

        gen_data_for_packing = GenerationDataClean(
            batch_size=n_samples,
            is_image_batch=is_image_batch,
            raw_state_vision=gen_data_clean.raw_state_vision,
            x0_tokens_vision=noise_x_vision,
            fps_vision=gen_data_clean.fps_vision,
            temporal_positions_vision=gen_data_clean.temporal_positions_vision,
            # Action fields
            raw_state_action=gen_data_clean.raw_state_action if has_action else None,
            x0_tokens_action=x0_action_tokens,
            action_domain_id=gen_data_clean.action_domain_id if has_action else None,
            fps_action=gen_data_clean.fps_action if has_action else None,
            raw_action_dim=gen_data_clean.raw_action_dim if has_action else None,
            action_valid_mask=gen_data_clean.action_valid_mask if has_action else None,
            num_views_per_action_item=gen_data_clean.num_views_per_action_item if has_action else None,
            action_stream_views=gen_data_clean.action_stream_views if has_action else None,
            camera_pose_sets=gen_data_clean.camera_pose_sets,
            # Sound fields
            raw_state_sound=gen_data_clean.raw_state_sound if has_sound else None,
            x0_tokens_sound=noise_x_sound if has_sound else None,
            fps_sound=gen_data_clean.fps_sound if has_sound else None,
            num_vision_items_per_sample=num_items,
            num_views_per_vision_item=gen_data_clean.num_views_per_vision_item,
            rotary_cape_poses_per_sample=gen_data_clean.rotary_cape_poses_per_sample,
            vision_view_ids=gen_data_clean.vision_view_ids,
            # LiDAR fields
            raw_state_lidar=gen_data_clean.raw_state_lidar,
            x0_tokens_lidar=noise_x_lidar if has_lidar else None,
            fps_lidar=gen_data_clean.fps_lidar,
            num_lidar_items_per_sample=num_lidar_items,
            # Radar fields
            raw_state_radar=gen_data_clean.raw_state_radar,
            x0_tokens_radar=noise_x_radar if has_radar else None,
            fps_radar=gen_data_clean.fps_radar,
            temporal_seconds_radar=gen_data_clean.temporal_seconds_radar if has_radar else None,
            num_radar_items_per_sample=num_radar_items,
            # Multi-control transfer: carry per-control weights so the packer can
            # populate vision_item_split_lens / control_weights on the packed
            # sequence. Without this, multi_control_two_way_attention never runs
            # and all controls are blended equally (weights ignored).
            control_weights=gen_data_clean.control_weights,
            sample_is_image=gen_data_clean.sample_is_image,
            sample_has_sensor_layout=gen_data_clean.sample_has_sensor_layout,
            action_sample_ids=gen_data_clean.action_sample_ids,
            sound_sample_ids=gen_data_clean.sound_sample_ids,
            action_family=gen_data_clean.action_family,
        )

        if packed_sequence_template is None:
            packed_sequence = self.pack_input_sequence(
                sequence_plans,
                text_tokens,
                gen_data_for_packing,
                timestep.cpu(),
                include_end_of_generation_token=self._derive_include_end_of_generation_token(),
                skip_text_tokens=skip_text_tokens,
            )

            # Set the actual noisy latents (as lists)
            if packed_sequence.vision is not None:
                packed_sequence.vision.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_vision]  # list[[C,T,H,W]]

            if noise_x_lidar is not None:
                assert packed_sequence.lidar is not None, "packed_sequence.lidar must exist when the batch has LiDAR"
                packed_sequence.lidar.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_lidar]  # list[[C,T,H,W]]

            if noise_x_radar is not None:
                assert packed_sequence.radar is not None, "packed_sequence.radar must exist when the batch has radar"
                packed_sequence.radar.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_radar]  # list[[C,T,H,W]]

            if has_noisy_actions and noise_x_action is not None:
                assert packed_sequence.action is not None, "packed_sequence.action must exist when has_action is True"
                packed_sequence.action.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_action]  # list[[T,D]]
                packed_sequence.action.domain_id = gen_data_clean.action_domain_id

            if has_sound and noise_x_sound is not None:
                assert packed_sequence.sound is not None, "packed_sequence.sound must exist when has_sound is True"
                packed_sequence.sound.tokens = [x.to(**self.tensor_kwargs) for x in noise_x_sound]  # list[[C_sound,T]]

            packed_sequence.to_cuda()
        else:
            packed_sequence = self._update_inference_pack_template(
                packed_sequence_template,
                noise_x_vision,
                noise_x_lidar,
                noise_x_radar,
                noise_x_action,
                noise_x_sound,
                timestep,
            )

        if action_timestep is not None:
            if not has_noisy_actions or packed_sequence.action is None:
                raise ValueError("Independent action timestep requires noisy action tokens")
            self._copy_timestep_to_template(packed_sequence.action.timesteps, action_timestep)

        if radar_timestep is not None:
            if not has_radar or packed_sequence.radar is None:
                raise ValueError("Independent radar timestep requires noisy radar tokens")
            # The network embeds each modality's timesteps separately, so the radar tokens now carry
            # their own grid's value while vision keeps ``timestep``.
            self._copy_timestep_to_template(packed_sequence.radar.timesteps, radar_timestep)
            # Radar and vision now carry different timestep values, so the network's single-timestep fast
            # path (embed ``timesteps[:1]`` and broadcast it) would put the vision value on the radar tokens.
            # The flag must be false whenever any two noised tokens differ (see ``uses_single_timestep``).
            packed_sequence.uses_single_timestep = False

        # --- Network forward ---
        out = self.denoise(
            net=net,
            data_batch_packed=packed_sequence,
            memory=memory,
        )

        # --- Apply velocity masks ---
        # Zero out velocity for conditioned parts (they don't change during sampling)
        # Compute noisy_mask per sample (supports variable shapes)
        noisy_mask_vision = [1.0 - cond_mask for cond_mask in _vision_condition_masks(packed_sequence)]

        # Apply velocity mask per element - check if each sample has noisy tokens. A batch with
        # no camera stream has no mask to pair with the network's zero-weighted vision
        # prediction, so the zip stops immediately and leaves the velocity list empty.
        velocity_vision: list[torch.Tensor] = []
        for i, (pred, noisy_mask) in enumerate(zip(out["preds_vision"], noisy_mask_vision)):
            # pred: [C,T,H,W], noisy_mask: [T,1,1]
            has_noisy_tokens_i = noisy_mask.sum() > 0
            if has_noisy_tokens_i:
                # Apply mask to prediction
                velocity_vision.append(pred * noisy_mask.to(dtype=pred.dtype, device=pred.device))  # [C,T,H,W]
            else:
                # All tokens are conditioned - velocity should be zero
                velocity_vision.append(torch.zeros_like(pred))  # [C,T,H,W]

        # Handle LiDAR velocity
        velocity_lidar: list[torch.Tensor] | None = None
        if has_lidar and packed_sequence.lidar is not None and isinstance(packed_sequence.lidar.condition_mask, list):
            velocity_lidar = []
            for pred, cond_mask in zip(out["preds_lidar"], packed_sequence.lidar.condition_mask, strict=True):
                # pred: [C,T,H,W], cond_mask: [T,1,1]
                noisy_mask = 1.0 - cond_mask
                if noisy_mask.sum() > 0:
                    velocity_lidar.append(pred * noisy_mask.to(dtype=pred.dtype, device=pred.device))  # [C,T,H,W]
                else:
                    velocity_lidar.append(torch.zeros_like(pred))  # [C,T,H,W]

        # Handle radar velocity
        velocity_radar: list[torch.Tensor] | None = None
        if has_radar and packed_sequence.radar is not None and isinstance(packed_sequence.radar.condition_mask, list):
            velocity_radar = []
            for pred, cond_mask in zip(out["preds_radar"], packed_sequence.radar.condition_mask, strict=True):
                # pred: [C,T,H,W], cond_mask: [T,1,1]
                noisy_mask = 1.0 - cond_mask
                if noisy_mask.sum() > 0:
                    velocity_radar.append(pred * noisy_mask.to(dtype=pred.dtype, device=pred.device))  # [C,T,H,W]
                else:
                    velocity_radar.append(torch.zeros_like(pred))  # [C,T,H,W]

        # Handle action velocity
        velocity_action: list[torch.Tensor] | None = None
        if (
            has_noisy_actions
            and packed_sequence.action is not None
            and packed_sequence.action.condition_mask is not None
            and isinstance(packed_sequence.action.condition_mask, list)
        ):
            noisy_mask_action = [1.0 - cond_mask for cond_mask in packed_sequence.action.condition_mask]

            velocity_action = []
            for i, (pred, noisy_mask) in enumerate(zip(out["preds_action"], noisy_mask_action)):
                # pred: [T,action_dim], noisy_mask: [T,1]
                has_noisy_tokens_i = noisy_mask.sum() > 0
                if has_noisy_tokens_i:
                    v = pred * noisy_mask.to(dtype=pred.dtype, device=pred.device)  # [T,action_dim]
                else:
                    v = torch.zeros_like(pred)  # [T,action_dim]
                if gen_data_clean.raw_action_dim is not None and gen_data_clean.raw_action_dim[i] is not None:
                    v[:, gen_data_clean.raw_action_dim[i] :] = 0
                if gen_data_clean.action_valid_mask is not None and gen_data_clean.action_valid_mask[i] is not None:
                    valid_mask = gen_data_clean.action_valid_mask[i].to(device=v.device)
                    v[:, : valid_mask.numel()].mul_(valid_mask.to(dtype=v.dtype))
                velocity_action.append(v)

        # Handle sound velocity
        velocity_sound: list[torch.Tensor] | None = None
        if (
            has_sound
            and packed_sequence.sound is not None
            and packed_sequence.sound.condition_mask is not None
            and isinstance(packed_sequence.sound.condition_mask, list)
        ):
            noisy_mask_sound = [1.0 - cond_mask for cond_mask in packed_sequence.sound.condition_mask]

            velocity_sound = []
            for i, (pred, noisy_mask) in enumerate(zip(out["preds_sound"], noisy_mask_sound)):
                # pred: [sound_channels,T_sound], noisy_mask: [T_sound,1]
                has_noisy_tokens_i = noisy_mask.sum() > 0
                if has_noisy_tokens_i:
                    # noisy_mask is (T, 1), pred is (C, T) — transpose mask for broadcasting
                    velocity_sound.append(
                        pred * noisy_mask.T.to(dtype=pred.dtype, device=pred.device)
                    )  # [sound_channels,T_sound]
                else:
                    velocity_sound.append(torch.zeros_like(pred))  # [sound_channels,T_sound]

        # Concatenate vision, LiDAR, radar, action, and sound velocities per sample (flattened)
        # Order must match _prepare_inference_data: [vision | lidar | radar | action | sound]
        velocity_output: list[torch.Tensor] = []
        vis_offset = 0
        lidar_out_offset = 0
        radar_out_offset = 0
        idx_action = 0
        idx_sound = 0
        for i in range(n_samples):
            parts = []
            n_vis = num_items[i] if num_items is not None else 1

            for _ in range(n_vis):
                parts.append(velocity_vision[vis_offset].reshape(-1))
                vis_offset += 1

            if velocity_lidar is not None and sequence_plans[i].has_lidar:
                for _ in range(num_lidar_items[i] if num_lidar_items is not None else 1):
                    parts.append(velocity_lidar[lidar_out_offset].reshape(-1))
                    lidar_out_offset += 1

            if velocity_radar is not None and sequence_plans[i].has_radar:
                for _ in range(num_radar_items[i] if num_radar_items is not None else 1):
                    parts.append(velocity_radar[radar_out_offset].reshape(-1))
                    radar_out_offset += 1

            if velocity_action is not None and sequence_plans[i].has_action:
                parts.append(velocity_action[idx_action].reshape(-1))
                idx_action += 1

            if velocity_sound is not None and sequence_plans[i].has_sound:
                parts.append(velocity_sound[idx_sound].reshape(-1))
                idx_sound += 1

            velocity_output.append(torch.cat(parts, dim=0))  # [N_tokens_flat]

        return velocity_output

    @staticmethod
    def _get_explicit_single_view_metadata(
        data_batch: dict[str, Any],
        num_vision_items_per_sample: list[int] | None,
        batch_size: int,
    ) -> list[int] | None:
        """Read one-view item metadata without opting into uint8 per-camera VAE encoding."""
        num_views = read_positive_int_metadata(
            data_batch,
            "num_views_per_vision_item",
            expected_count=sum(num_vision_items_per_sample or [1] * batch_size),
        )
        if num_views is not None and any(num_view != 1 for num_view in num_views):
            raise ValueError(
                "Explicit num_views_per_vision_item metadata is only supported for preprocessed "
                f"single-view inputs, got {num_views}."
            )
        return num_views

    def _tokenize_captions(
        self,
        captions: list[str],
        *,
        use_system_prompt: bool,
        system_prompt: str | None,
        is_video: bool,
    ) -> list[list[int]]:
        """Per-caption chat-template tokenization (ragged, no padding).

        Single source of truth for the per-caption loop shared by
        :meth:`tokenize_text` (which adds padding + tensor-wrapping) and
        :meth:`_get_inference_text_tokens` (which feeds the diffusion
        sampling pipeline that natively consumes ``list[list[int]]``).

        Args:
            captions: Raw text prompts.
            use_system_prompt: Already-resolved boolean (callers handle any
                ``None`` fallback against ``self.vlm_config``).
            system_prompt: Explicit system prompt that overrides
                ``use_system_prompt`` / ``is_video`` when supplied.
            is_video: Selects the video vs image default system prompt
                when ``use_system_prompt=True`` and no explicit
                ``system_prompt`` is given.
        """
        return [
            tokenize_caption(
                c,
                self.vlm_tokenizer,
                is_video=is_video,
                use_system_prompt=use_system_prompt,
                system_prompt=system_prompt,
            )
            for c in captions
        ]

    def prepare_sampling_batch(
        self, data_batch: dict, has_negative_prompt: bool
    ) -> tuple[
        list[SequencePlan], GenerationDataClean, list[int] | None, list[list[int]], list[list[int]], PackedSequence
    ]:
        normalize_vision_batch_inplace(
            data_batch, video_key=self.input_video_key, tensor_kwargs_fp32=getattr(self, "tensor_kwargs_fp32", {})
        )
        # 1. Build sequence plans (same as training)
        sequence_plans = build_sequence_plans_from_data_batch(
            data_batch=data_batch,
            input_video_key=self.input_video_key,
            input_image_key=self.input_image_key,
        )

        # 2. Get data and condition (same as training)
        # This encodes vision to x0_tokens. Pass each sample's vision conditioning
        # frame indexes so a causal tokenizer can skip encoding pixel frames that only
        # feed generated (non-conditioned) latent positions (e.g. WAM /
        # forward-dynamics condition latent frame 0 only, so only the first pixel frame
        # is encoded instead of the whole clip).
        vision_condition_indexes = [plan.condition_frame_indexes_vision for plan in sequence_plans]
        gen_data_clean = self.get_data_and_condition(
            data_batch,
            vision_condition_indexes=vision_condition_indexes,
            retain_raw_state_vision=False,
        )
        if any(plan.vision_spatial_position_scales for plan in sequence_plans) and not (
            sequence_lr_conditioning_enabled(getattr(self, "config", None))
        ):
            raise ValueError("An LR source requires a checkpoint with sequence LR conditioning.")
        gen_data_clean.x0_tokens_vision = crop_scaled_condition_items(
            gen_data_clean.x0_tokens_vision,
            gen_data_clean.num_vision_items_per_sample,
            sequence_plans,
        )
        if gen_data_clean.num_views_per_vision_item is None:
            gen_data_clean.num_views_per_vision_item = self._get_explicit_single_view_metadata(
                data_batch,
                gen_data_clean.num_vision_items_per_sample,
                gen_data_clean.batch_size,
            )

        self._release_inference_raw_vision(data_batch, gen_data_clean)

        num_items_per_sample = gen_data_clean.num_vision_items_per_sample  # None for standard T2I/T2V

        # 3. Tokenize text (similar to training's _load_and_tokenize_text_data)
        # Read the caption layout off the captions this call actually packs, and record it on
        # the plans before packing, so a per-view batch keeps one caption per camera here the
        # way training does instead of collapsing to a single sample-level prompt.
        captions = data_batch[self.input_caption_key]
        caption_groups = _per_view_caption_groups(
            captions, allow_mixed_samples=self.config.multiview_attention.mask.action_pattern != "legacy"
        )
        self._apply_inference_caption_plan(sequence_plans, caption_groups)
        if caption_groups is not None:
            for caption, plan in zip(captions, sequence_plans, strict=True):
                if isinstance(caption, str):
                    plan.text_view_ids = None
        cond_text_tokens, uncond_text_tokens = self._get_inference_text_tokens(
            data_batch, has_negative_prompt, caption_groups
        )

        # 4. Build packed sequence to fetch conditioning masks
        mask_timesteps = torch.zeros((gen_data_clean.batch_size,), dtype=torch.float32)  # [B]
        packed_sequence = self.pack_input_sequence(
            sequence_plans,
            cond_text_tokens,
            gen_data_clean,
            mask_timesteps,
            include_end_of_generation_token=self._derive_include_end_of_generation_token(),
        )

        return (
            sequence_plans,
            gen_data_clean,
            num_items_per_sample,
            cond_text_tokens,
            uncond_text_tokens,
            packed_sequence,
        )

    @torch.no_grad()
    def tokenize_text(
        self,
        text: str | list[str],
        *,
        use_system_prompt: bool | None = None,
        system_prompt: str | None = None,
        is_video: bool = False,
        pad_token_id: int | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Tokenize one or more text prompts into a ``[B, T]`` long tensor.

        Wraps each prompt in the VLM's chat template via
        :func:`tokenize_caption` (the same helper used by
        :meth:`_get_inference_text_tokens` during conditional sampling), so
        the resulting ids match what the model sees during training /
        inference (e.g. ``<|im_start|>user\\n…<|im_end|>\\n<|im_start|>assistant\\n``
        for Qwen3-style chat models).

        When multiple prompts of different lengths are supplied, the result
        is right-padded with ``pad_token_id``.  Right-padding is the natural
        choice for prefill into :meth:`generate_reasoner_text`, which reads
        the last position's logits to predict the first new token; for that
        to be meaningful, callers should normally pass either a single
        prompt or a list of equal-length prompts.

        Args:
            text: A single string or a list of strings, one per batch item.
            use_system_prompt: Override for ``self.vlm_config.use_system_prompt``.
                When ``None``, falls back to the VLM config flag.
            system_prompt: When supplied, this exact string is used as the
                system prompt and overrides ``use_system_prompt`` /
                ``is_video``.
            is_video: Selects the video vs image default system prompt
                when ``use_system_prompt=True`` and no explicit
                ``system_prompt`` is given.
            pad_token_id: Pad id for right-padding.  Defaults to
                ``self.vlm_tokenizer.pad_token_id`` when set, else
                ``self.llm_special_tokens["eos_token_id"]``, else ``0``.
            device: Optional device for the returned tensor.

        Returns:
            A ``torch.long`` tensor of shape ``[B, T_max]`` ready to be fed
            into :meth:`generate_reasoner_text` or any other token-driven
            entry point.
        """
        prompts: list[str] = [text] if isinstance(text, str) else list(text)
        if len(prompts) == 0:
            raise ValueError("tokenize_text requires at least one prompt.")
        resolved_use_system_prompt: bool = (
            bool(getattr(self.vlm_config, "use_system_prompt", False))
            if use_system_prompt is None
            else use_system_prompt
        )

        token_lists = self._tokenize_captions(
            prompts,
            use_system_prompt=resolved_use_system_prompt,
            system_prompt=system_prompt,
            is_video=is_video,
        )

        if pad_token_id is None:
            candidate = getattr(self.vlm_tokenizer, "pad_token_id", None)
            if candidate is None:
                candidate = self.llm_special_tokens.get("eos_token_id")
            pad_id: int = int(candidate) if candidate is not None else 0
        else:
            pad_id = int(pad_token_id)

        max_len = max(len(ids) for ids in token_lists)
        padded = [ids + [pad_id] * (max_len - len(ids)) for ids in token_lists]
        out = torch.tensor(padded, dtype=torch.long)
        if device is not None:
            out = out.to(device)
        return out

    @torch.no_grad()
    def detokenize_text(
        self,
        token_ids: torch.Tensor | list[int] | list[list[int]],
        *,
        skip_special_tokens: bool = True,
    ) -> str | list[str]:
        """Decode token ids produced by :meth:`generate_reasoner_text` back to text.

        Accepts the natural output shapes:
          - 1D tensor / ``list[int]``  → returns a single ``str``.
          - 2D tensor / ``list[list[int]]`` → returns ``list[str]`` (one
            per row).

        Args:
            token_ids: Ids to decode.
            skip_special_tokens: Forwarded to
                ``self.vlm_tokenizer.decode``; when ``True`` (default),
                strips chat-template / vision boundary specials so the
                returned string contains only model-generated content.
        """
        # Normalize to nested Python lists.  Tensors are converted via
        # ``.tolist()`` (1D -> list[int]; 2D -> list[list[int]]); raw lists
        # pass through.  We use ``Any`` here to keep the body cleanly typed
        # against ``list`` without the type-checker pessimistically widening
        # to the input union after the isinstance narrow.
        raw: Any = token_ids
        if hasattr(raw, "tolist"):
            if hasattr(raw, "dim") and raw.dim() not in (1, 2):
                raise ValueError(f"token_ids tensor must be 1D or 2D, got shape {tuple(raw.shape)}")
            ids_list: list = raw.tolist()
        elif isinstance(raw, list):
            ids_list = raw
        else:
            raise TypeError(f"Unsupported token_ids type: {type(token_ids)}")

        if len(ids_list) == 0:
            return ""

        decode = self.vlm_tokenizer.decode
        if isinstance(ids_list[0], list):
            return [decode(row, skip_special_tokens=skip_special_tokens) for row in ids_list]
        return decode(ids_list, skip_special_tokens=skip_special_tokens)

    def _unwrap_regular_net(self) -> Any:
        net: Any = self.net
        while isinstance(getattr(net, "_orig_mod", None), torch.nn.Module):
            net = net._orig_mod
        return net

    @torch.no_grad()
    def warm_start_post_attention_norm(
        self,
        target_layer: int,
        neighbor_layers: Sequence[int],
    ) -> None:
        """Reinitialize regular ``self.net``'s generator post-attention norm weight for ``target_layer``."""
        self._unwrap_regular_net().warm_start_post_attention_norm(
            target_layer=target_layer,
            neighbor_layers=neighbor_layers,
        )

    def freeze_post_attention_norm(self, target_layer: int) -> bool:
        """Freeze regular ``self.net``'s generator post-attention norm weight for ``target_layer``."""
        return bool(self._unwrap_regular_net().freeze_post_attention_norm(target_layer=target_layer))

    @torch.no_grad()
    def reinit_moe_gen_gate(
        self,
        target_layer: int,
        *,
        std: float = 0.001,
        seed: int = 0,
    ) -> bool:
        """Reinitialize regular ``self.net``'s generator MoE router gate (and zero ``expert_bias``) for ``target_layer``."""
        return bool(
            self._unwrap_regular_net().reinit_moe_gen_gate(
                target_layer=target_layer,
                std=std,
                seed=seed,
            )
        )


def _get_master_dtype_and_mp_policy(
    config: MoTPipelineConfig, precision: torch.dtype
) -> tuple[torch.dtype, MixedPrecisionPolicy | None]:
    """Resolve the parameter storage dtype together with the FSDP2 policy that matches it.

    These are decided in one place because they describe one arrangement from opposite ends:
    the returned dtype is what ``nn.Parameter.data`` holds on each rank -- what the optimizer
    steps and what the checkpoint stores -- while the policy is what FSDP2 casts to around it.
    The parameters are generally kept in a higher-precision "master" dtype (FP32 by default)
    and FSDP2 down-casts to ``precision`` for the forward/backward and the all-gather.

    Three outcomes, in the order they are decided:

    1. ``parallelism.enable_inference_mode`` collapses the master dtype to ``precision``, then
       falls into case 2. With no optimizer to step a master copy and no gradient to reduce
       into it, a higher-precision parameter only costs resident weight memory and an
       all-gather down-cast per forward.
    2. A master dtype equal to ``precision`` yields no policy: nothing is cast, and the
       parameters are stored, computed with, and reduced in the compute dtype. This is the
       pre-mixed-precision behaviour, and setting ``parallelism.fsdp_master_dtype`` to
       ``precision`` is how to opt back out of mixed precision by hand.
    3. Otherwise a policy casts to ``precision`` for compute and all-gather, and reduces
       gradients in ``parallelism.fsdp_reduce_dtype``. Only parameters are cast; forward
       inputs are left alone (see the comment on ``cast_forward_inputs`` below).

    Args:
        config: Read for ``parallelism.enable_inference_mode``, ``parallelism.fsdp_master_dtype``
            and ``parallelism.fsdp_reduce_dtype``.
        precision: The forward/backward compute dtype, i.e. ``MixedPrecisionPolicy.param_dtype``
            -- ``OmniMoTModel.precision``, mapped from ``config.precision``.

    Returns:
        ``(master_dtype, mp_policy)``: the dtype to build and store the network's parameters in
        (pass as ``build_net(dtype=...)``), and the policy to install on each FSDP unit, or
        ``None`` to cast nothing. ``mp_policy`` is ``None`` exactly when ``master_dtype ==
        precision``.
    """
    master_dtype = (
        precision
        if config.parallelism.enable_inference_mode
        else PRECISION_TO_TORCH_DTYPE[config.parallelism.fsdp_master_dtype]
    )
    if master_dtype == precision:
        mp_policy = None
    else:
        if config.parallelism.fsdp_reduce_dtype is None:
            # Follow the master dtype so the reduced gradient lands in the dtype of the
            # shard it writes back into, which is what the optimizer steps in place.
            reduce_dtype = master_dtype
        else:
            reduce_dtype = PRECISION_TO_TORCH_DTYPE[config.parallelism.fsdp_reduce_dtype]
        # ``cast_forward_inputs`` stays off because FSDP2 casts forward inputs with
        # ``_apply_to_tensors``, which recurses into dataclasses and rewrites every
        # floating-point tensor it reaches. That reaches through ``PackedSequence`` into
        # metadata that must keep its own dtype: FP32 rectified-flow timesteps and, under
        # ``enable_fps_modulation``, FP32 mRoPE position ids -- neither survives BF16
        # (positions near the modality margin round to multiples of 64). Activations are
        # already handed to the network in ``precision``, so nothing needs the cast.
        mp_policy = MixedPrecisionPolicy(param_dtype=precision, reduce_dtype=reduce_dtype, cast_forward_inputs=False)
    return master_dtype, mp_policy


def _is_reasoner_state_dict_key(key: str) -> bool:
    """Return True for und/reasoner-tower weights nested under ``language_model``.

    Reasoner weights are the understanding-pathway parameters in the MoT
    language tower: ``embed_tokens``, ``norm``, ``lm_head``, ``visual``, and
    every layer weight *without* the ``_moe_gen`` suffix.  Generation-pathway
    duplicates (``*_moe_gen``) and all non-``language_model`` VFM heads are
    excluded from this predicate.
    """
    key = key.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
    if not key.startswith("language_model."):
        return False
    return "_moe_gen" not in key
