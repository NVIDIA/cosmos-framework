# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# isort: off
import dataclasses
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, List, Tuple

import attrs
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel

from cosmos_framework.configs.core.instantiate import instantiate as lazy_instantiate
from cosmos_framework.configs.core.registry import locate
from cosmos_framework.configs.core.ownership import copy_owned_config
from cosmos_framework.runtime.logging import log
from cosmos_framework.configs.base.defaults.joint_attention import packing_layout
from cosmos_framework.configs.base.defaults.multiview_attention import (
    CROSS_VIEW_ACTION_RULES,
    CrossViewAttentionMaskConfig,
    MultiviewAttentionConfig,
    ResolvedBackend,
    normalize_multiview_temporal_windows,
    upgrade_saved_multiview_attention,
)
from cosmos_framework.model.common.load_balancing_stats import LBLConfig
from cosmos_framework.model.mot.attention.action_stream_binding import bind_stream_items
from cosmos_framework.model.mot.attention.pose_rotary_cape import (
    ROTARY_CAPE_HEAD_DIM,
    camera_pose_per_token,
    pose_cape_payload,
)
from cosmos_framework.model.mot.action_io_projector import (
    ACTION_IO_PROJECTOR_DOMAIN_AWARE,
    ACTION_IO_PROJECTOR_SHARED_SLOT_LINEAR,
    ACTION_IO_PROJECTOR_TYPES,
    build_action_io_projector,
)
from cosmos_framework.model.mot.action_stream_projector import resolve_action_stream_projector_config
from cosmos_framework.contracts.model import (
    ContextParallelOutputPort,
    LocalInputShardPort,
    LocalPredictionShardPort,
    SequenceExecutionPort,
)
from cosmos_framework.contracts.representation import ModalityDataPort as ModalityData
from cosmos_framework.contracts.representation import PackedSequencePort as PackedSequence
from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
from cosmos_framework.model.mot.attention.av_rotary_cape import build_av_cape_payload
from cosmos_framework.model.mot.attention.mot_attention import AttentionMaskType, SplitInfo
from cosmos_framework.model.attention.flex.torch_backend import FlexBackend
from cosmos_framework.model.mot.inference_text_kv_memory import InferenceTextKVMemoryState
from cosmos_framework.model.mot.modality_activity import (
    ParameterActivityRequirement,
    register_modality_module_activity,
    register_modality_parameter_activity,
)
from cosmos_framework.model.attention.flex.cudnn import create_flex_cudnn_plan
from cosmos_framework.model.mot.attention.multiview_mask import (
    CaptionMaskItem,
    SensorMaskItem,
    build_block_mask,
    build_flex_cudnn_mask,
    build_multiview_flex_metadata,
)
from cosmos_framework.model.common.modeling_utils import TimestepEmbedder, has_noisy_tokens
from cosmos_framework.model.mot.attention.multiview_attention import (
    radar_item_groups,
    reject_mixed_caption_layouts,
    reject_samples_reading_no_caption,
    resolve_multiview_backend,
    validate_multiview_pack,
)
from cosmos_framework.model.mot.attention.multiview_maskless_attention import (
    MultiviewMasklessPlan,
    build_multiview_maskless_plan,
)
from cosmos_framework.model.attention.natten_metadata import verify_natten_parameter_list
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    get_caption_seq_offsets,
    get_causal_seq,
    get_full_only_seq,
)
from cosmos_framework.data.generator.conditioning.rig_view_embedding import (
    build_radar_camera_visibility,
)
from cosmos_framework.data.sequence_packing.common.spatial_patch import normalize_spatial_patch_hw
from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor
from cosmos_framework.parallelism.strategies.fsdp_opaque_input import unwrap_fsdp_opaque_inputs
# isort: on


class TextValueScale(nn.Module):
    """One generator-side gain per layer, initialized from paired reasoner V RMS ratios.

    Each layer shares one gain across all text tokens, KV heads and channels.
    Setting s0[l] = RMS(V_old[l]) / RMS(V_new[l]) matches the old reasoner's text V
    RMS on the calibration prompts. We keep s0 fixed and learn only the correction delta.

    Fixed mode uses s0 directly. Both learned modes start at delta = 0, so their
    initial gain and derivative with respect to delta both equal s0. The exponential
    form s0 * exp(delta) stays positive. The linear form s0 * (1 + delta) reaches
    zero at delta = -1 and becomes negative below it.
    """

    s0: torch.Tensor
    delta: nn.Parameter | None

    def __init__(self, num_layers: int, s0: Sequence[float] | float, parameterization: str) -> None:
        super().__init__()
        if parameterization not in ("fixed", "exp", "linear"):
            raise ValueError(f"Unknown text value scale parameterization: {parameterization}")
        self.parameterization = parameterization
        self._initial = (float(s0),) * num_layers if isinstance(s0, (float, int)) else tuple(float(v) for v in s0)
        if len(self._initial) != num_layers or not all(math.isfinite(v) and v > 0 for v in self._initial):
            raise ValueError(f"s0 must contain {num_layers} finite, positive text value scales")
        # A single vector keeps these corrections on the auxiliary AdamW path.
        # Dion2 reserves its orthogonalized updates for matrix and expert weights.
        self.delta = None if parameterization == "fixed" else nn.Parameter(torch.zeros(num_layers))
        # Keep the original calibration with the trained weights for inference.
        self.register_buffer("s0", torch.tensor(self._initial, dtype=torch.float32))
        if self.delta is not None:
            # Encode the formula in a key so DCP can check it before any tensor reads.
            # Fixed scales are already distinguishable by the absence of delta.
            self.register_buffer(f"mode_{parameterization}", torch.zeros(1, dtype=torch.uint8))

    def reset_parameters(self, device: torch.device | None = None) -> None:
        # Rebuild the config-derived buffer after meta construction and to_empty().
        self.s0 = torch.tensor(self._initial, device=device or self.s0.device, dtype=torch.float32)
        if self.delta is not None:
            nn.init.zeros_(self.delta)
            self.get_buffer(f"mode_{self.parameterization}").zero_()

    def effective_scale(self, delta: torch.Tensor | None) -> torch.Tensor:
        """Apply the layer corrections to the calibration using a full, unsharded vector."""
        if delta is None:
            return self.s0
        delta = delta.float()
        return self.s0 * (delta.exp() if self.parameterization == "exp" else 1.0 + delta)

    def forward(self) -> torch.Tensor:
        return self.effective_scale(self.delta)


class Cosmos3VFMNetworkConfig(PretrainedConfig):
    def __init__(
        self,
        vision_gen=True,
        action_gen=False,
        sound_gen=False,
        vlm_config=None,
        latent_patch_size=2,
        latent_downsample_factor=8,
        latent_channel_size=16,
        lidar_latent_channel_size=None,
        radar_latent_channel_size=None,
        max_latent_h=32,
        max_latent_w=32,
        max_latent_t=32,
        enable_fps_modulation=False,
        enable_vision_modality_embeddings: bool = False,
        enable_media_modality_embedding: bool = False,
        num_view_embeddings: int = 0,
        enable_action_modality_embedding: bool = True,
        enable_sound_modality_embedding: bool = True,
        base_fps=24,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        interpolate_pos=False,
        timestep_shift=1.0,
        timestep_scale=0.001,
        timestep_range: float = 1.0,
        predict_text_tokens=False,
        joint_attn_implementation="two_way",
        multiview_attention_config: MultiviewAttentionConfig | None = None,
        action_dim=32,
        num_embodiment_domains=32,
        action_io_projector_type: str = ACTION_IO_PROJECTOR_DOMAIN_AWARE,
        action_stream_projector: Any = None,
        temporal_compression_factor_vision=4,
        temporal_compression_factor_action=1,
        natten_parameter_list=None,
        video_temporal_causal=False,
        # Sound generation parameters
        sound_dim: int | None = None,
        temporal_compression_factor_sound=1,
        sound_latent_fps: int = 25,
        enable_input_bias: bool = True,
        lidar_patch_spatial_hw: int | tuple[int, int] | None = None,
        radar_patch_spatial_hw: int | tuple[int, int] | None = None,
        radar_sensor_embedding_slots: int = 0,
        text_value_scaling: Mapping[str, Any] | None = None,
        **kwargs,
    ):
        self.text_value_scaling = text_value_scaling
        self.vision_gen = vision_gen
        # Surround radar: one zero-initialised learned row per radar sensor slot (0 = front), added to every token of
        # that sensor's radar items. 0 = off: no module, no parameters, no change.
        if radar_sensor_embedding_slots < 0:
            raise ValueError(f"radar_sensor_embedding_slots must be >= 0, got {radar_sensor_embedding_slots}")
        self.radar_sensor_embedding_slots = radar_sensor_embedding_slots
        self.sound_gen = sound_gen
        self.vlm_config = vlm_config
        self.latent_patch_size = latent_patch_size
        self.lidar_patch_spatial_hw: tuple[int, int] = normalize_spatial_patch_hw(
            latent_patch_size if lidar_patch_spatial_hw is None else lidar_patch_spatial_hw
        )
        self.radar_patch_spatial_hw: tuple[int, int] = normalize_spatial_patch_hw(
            latent_patch_size if radar_patch_spatial_hw is None else radar_patch_spatial_hw
        )
        self.latent_downsample_factor = latent_downsample_factor
        self.latent_channel_size = latent_channel_size
        self.lidar_latent_channel_size = lidar_latent_channel_size
        self.radar_latent_channel_size = radar_latent_channel_size
        self.max_latent_h = max_latent_h
        self.max_latent_w = max_latent_w
        self.max_latent_t = max_latent_t
        self.enable_fps_modulation = enable_fps_modulation
        self.enable_vision_modality_embeddings = enable_vision_modality_embeddings
        self.enable_media_modality_embedding = enable_media_modality_embedding
        if num_view_embeddings < 0 or num_view_embeddings == 1:
            raise ValueError("Rig embeddings need camera IDs and a final LiDAR ID")
        self.num_view_embeddings: int = num_view_embeddings
        self.enable_action_modality_embedding = enable_action_modality_embedding
        self.enable_sound_modality_embedding = enable_sound_modality_embedding
        if self.enable_vision_modality_embeddings and self.enable_media_modality_embedding:
            raise ValueError(
                "enable_vision_modality_embeddings and enable_media_modality_embedding are mutually exclusive"
            )
        self.base_fps = base_fps
        self.vit_max_num_patch_per_side = vit_max_num_patch_per_side
        self.connector_act = connector_act
        self.interpolate_pos = interpolate_pos
        self.timestep_shift = timestep_shift
        self.timestep_scale = timestep_scale
        self.timestep_range = timestep_range
        self.predict_text_tokens = predict_text_tokens
        self.joint_attn_implementation = joint_attn_implementation
        # One object rather than five fields flattened out of it: the mask reads its scope and
        # window, the folds read all of it through ``maskless_unavailable_reason``, and a copy of
        # each on this config could disagree with the other.
        self.multiview_attention_config = multiview_attention_config or MultiviewAttentionConfig()
        # Exported checkpoint configs can arrive as plain DictConfig objects, bypassing
        # the attrs converter. Bring a config saved before the current fields or window keys
        # existed up to date -- the geometry settings, all off by default --
        # and normalize durations here, before building attention.
        upgrade_saved_multiview_attention(self.multiview_attention_config)
        normalize_multiview_temporal_windows(self.multiview_attention_config.mask)
        self.temporal_compression_factor_vision = temporal_compression_factor_vision
        self.natten_parameter_list = natten_parameter_list
        self.video_temporal_causal = video_temporal_causal
        self.enable_input_bias = enable_input_bias

        # action related parameters
        self.action_gen = action_gen  # whether to generate action tokens
        self.action_dim = action_dim
        self.num_embodiment_domains = num_embodiment_domains
        if action_io_projector_type not in ACTION_IO_PROJECTOR_TYPES:
            raise ValueError(
                f"Unsupported action_io_projector_type={action_io_projector_type!r}; "
                f"expected one of {ACTION_IO_PROJECTOR_TYPES}."
            )
        self.action_io_projector_type = action_io_projector_type
        # The stream table of action_io_projector_type="shared_slot_linear", held as a plain mapping (the saved
        # config.json stays JSON-serializable; the projector resolves it back to an ActionStreamProjectorConfig).
        self.action_stream_projector = (
            None
            if action_stream_projector is None
            else attrs.asdict(resolve_action_stream_projector_config(action_stream_projector))
        )
        self.temporal_compression_factor_action = temporal_compression_factor_action
        if self.action_gen:
            assert self.vision_gen, (
                "Action generation requires visual generation! We do NOT support action only training!"
            )

        # sound related parameters
        self.sound_dim = sound_dim
        self.temporal_compression_factor_sound = temporal_compression_factor_sound
        self.sound_latent_fps = sound_latent_fps
        if self.sound_gen:
            assert self.vision_gen, (
                "Sound generation requires visual generation! We do NOT support sound only training!"
            )

        super().__init__(**kwargs)


def _plain_config(value: Any) -> Any:
    """The field values of an attrs, OmegaConf or mapping config, as plain comparable Python."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if attrs.has(type(value)):
        return {name: _plain_config(item) for name, item in attrs.asdict(value, recurse=False).items()}
    if isinstance(value, Mapping):
        return {key: _plain_config(value[key]) for key in value}
    if isinstance(value, Sequence):
        return tuple(_plain_config(item) for item in value)
    return value


def _writable(node: Any) -> None:
    """Lift read-only and struct mode from every OmegaConf node of a private copy (a frozen config is read-only)."""
    if isinstance(node, DictConfig):
        OmegaConf.set_readonly(node, False)
        OmegaConf.set_struct(node, False)
        for child in node.values():
            _writable(child)
    elif isinstance(node, ListConfig):
        OmegaConf.set_readonly(node, False)
        for child in node:
            _writable(child)


def _is_default_multiview_attention(value: Any) -> bool:
    """Whether Cosmos3VFMNetworkConfig.__init__ would hold the default multiview attention for ``value``."""
    if value is None:
        return True
    # The constructor upgrades a saved (DictConfig) form and normalizes its windows; compare what it would hold. Both
    # write, so they act on a private, writable copy: the caller's config, read-only or not, is never touched.
    held = _multiview_attention_for_constructor(value)
    upgrade_saved_multiview_attention(held)
    normalize_multiview_temporal_windows(held.mask)
    return _plain_config(held) == _plain_config(MultiviewAttentionConfig())


def _multiview_attention_for_constructor(value: Any) -> Any:
    """Keep the network's owned snapshot, permitting saved-schema upgrades only on that private copy."""
    held = copy_owned_config(value, writable=True)
    _writable(held)
    return held


class Cosmos3VFMNetwork(PreTrainedModel):
    config_class = Cosmos3VFMNetworkConfig
    base_model_prefix = "cosmos3"

    build_packed_sequence: Callable[..., tuple[SequencePack, AttentionMaskType, list | None]]
    sequence_execution: SequenceExecutionPort[SequencePack]

    @classmethod
    def from_config(cls, config: Any) -> "Cosmos3VFMNetwork":
        assert config.vlm_config.model_instance is not None, "Model instance should be specified"

        sample_lbl_enabled = config.lbl.method == "sample" and (
            config.lbl.coeff_und is not None or config.lbl.coeff_gen is not None
        )
        lbl_init_kwargs: dict[str, LBLConfig] = {}
        if sample_lbl_enabled:
            # Sample LBL is MoE-only. Dense wrappers reject this kwarg, so fail here
            # with a clear message instead of a TypeError inside lazy_instantiate.
            model_target = config.vlm_config.model_instance["_target_"]
            model_cls = locate(model_target) if isinstance(model_target, str) else model_target
            assert callable(model_cls), f"Expected a callable model target, got {model_target!r}"
            assert "lbl_config" in inspect.signature(model_cls).parameters, (
                f"lbl.method='sample' requires an MoE model; got {getattr(model_cls, '__qualname__', model_cls)}"
            )
            lbl_init_kwargs = {"lbl_config": config.lbl}
        language_model = lazy_instantiate(config.vlm_config.model_instance, **lbl_init_kwargs)


        # (i.e., roughly [0, num_train_timesteps]). The MoT network expects to internally
        # rescale timesteps before embedding; avoid hard-coding 1e-3 by computing it from
        # the configured scheduler resolution.
        num_train_timesteps = config.rectified_flow_inference_config.num_train_timesteps
        # The pipeline config's text value scaling reaches the network config unless network_config_kwargs sets it.
        network_config_kwargs: dict[str, Any] = dict(getattr(config, "network_config_kwargs", None) or {})
        if "text_value_scaling" not in network_config_kwargs:
            text_value_scaling = getattr(config, "text_value_scaling", None)
            if text_value_scaling is not None:
                network_config_kwargs["text_value_scaling"] = text_value_scaling

        network_config = Cosmos3VFMNetworkConfig(
            vlm_config=language_model.config,
            latent_patch_size=config.diffusion_expert_config.patch_spatial,
            lidar_patch_spatial_hw=config.diffusion_expert_config.lidar_patch_spatial_hw,
            num_view_embeddings=config.diffusion_expert_config.num_view_embeddings,
            latent_downsample_factor=config.latent_downsample_factor,
            latent_channel_size=config.state_ch,
            lidar_latent_channel_size=config.lidar_state_ch,
            radar_latent_channel_size=config.radar_state_ch,
            radar_patch_spatial_hw=config.diffusion_expert_config.radar_patch_spatial_hw,
            radar_sensor_embedding_slots=int(getattr(config, "radar_sensor_embedding_slots", 0) or 0),
            max_latent_h=config.diffusion_expert_config.max_vae_latent_side_after_patchify,
            max_latent_w=config.diffusion_expert_config.max_vae_latent_side_after_patchify,
            max_latent_t=config.state_t,
            enable_fps_modulation=config.diffusion_expert_config.enable_fps_modulation,
            enable_vision_modality_embeddings=(config.diffusion_expert_config.enable_vision_modality_embeddings),
            enable_media_modality_embedding=(config.diffusion_expert_config.enable_media_modality_embedding),
            enable_action_modality_embedding=(config.diffusion_expert_config.enable_action_modality_embedding),
            enable_sound_modality_embedding=(config.diffusion_expert_config.enable_sound_modality_embedding),
            base_fps=config.diffusion_expert_config.base_fps,
            vision_gen=config.vision_gen,
            action_gen=config.action_gen,
            sound_gen=config.sound_gen,
            joint_attn_implementation=config.joint_attn_implementation,
            # The network owns its saved-config upgrades and temporal-window normalization.
            # Detach this nested value so constructing from a frozen recipe never writes to it.
            multiview_attention_config=_multiview_attention_for_constructor(config.multiview_attention),
            timestep_scale=1.0 / float(num_train_timesteps) * config.diffusion_expert_config.timestep_range,
            timestep_range=config.diffusion_expert_config.timestep_range,
            action_dim=config.max_action_dim,
            num_embodiment_domains=config.num_embodiment_domains,
            action_io_projector_type=config.action_io_projector_type,
            action_stream_projector=(
                getattr(config, "action_stream_projector", None)
                if config.action_io_projector_type == ACTION_IO_PROJECTOR_SHARED_SLOT_LINEAR
                else None
            ),
            # The legacy tokenizer-derived assignment was not implemented in from_config.
            # Explicit geometry now comes from the shared configuration, with the
            # historical value of 4 retained for existing training recipes.
            # temporal_compression_factor_vision=(
            #     self.tokenizer_vision_gen.temporal_compression_factor
            #     if self.tokenizer_vision_gen is not None
            #     else self.config.tokenizer.temporal_compression_factor
            # ),
            natten_parameter_list=config.natten_parameter_list,
            video_temporal_causal=config.video_temporal_causal,
            # Sound generation parameters
            sound_dim=config.sound_dim,
            sound_latent_fps=config.sound_latent_fps,
            enable_input_bias=config.enable_input_bias,
            **network_config_kwargs,
            temporal_compression_factor_vision=getattr(config, "temporal_compression_factor_vision", 4),
            temporal_compression_factor_sound=getattr(config, "temporal_compression_factor_sound", 1),
        )
        network_config._attn_implementation_internal = "eager"
        network_class = getattr(config, "network_class", None)  # set by subclass configs only
        net = (locate(network_class) if isinstance(network_class, str) else cls)(
            language_model=language_model,
            config=network_config,
        )
        return net

    def __init__(self, language_model, config: Cosmos3VFMNetworkConfig):
        super().__init__(config)
        self.language_model = language_model
        # Runs after FSDP2's root pre-forward hook, which fully_shard prepends: the packed input
        # reaches forward unwrapped, after FSDP2's walk stopped at the holder (MoTPipeline.denoise).
        self.register_forward_pre_hook(unwrap_fsdp_opaque_inputs, with_kwargs=True)

        text_config = config.vlm_config.text_config if hasattr(config.vlm_config, "text_config") else config.vlm_config
        self.hidden_size = text_config.hidden_size
        self.num_heads = text_config.num_attention_heads
        self.num_und_kv_heads = text_config.num_key_value_heads
        # The joint attention runs with the gen tower's KV head count (und K/V are repeated up to
        # it). The AR KV caches and their replicated-I/O / CUDA-graph slicing are still sized by
        # ``num_und_kv_heads``, so they do not yet support a gen tower wider than the und tower.
        # Read from the attention layers: ``gen_num_key_value_heads`` is forwarded into them from
        # the MoT wrapper config and is not part of the HF config in ``config.vlm_config``.
        gen_kv_heads = {
            int(module.gen_num_key_value_heads)
            for module in language_model.modules()
            if hasattr(module, "gen_num_key_value_heads")
        }
        if len(gen_kv_heads) > 1:
            raise ValueError(f"Expected one gen-tower KV head count, found {sorted(gen_kv_heads)}")
        self.num_gen_kv_heads = gen_kv_heads.pop() if gen_kv_heads else self.num_und_kv_heads
        self.head_dim = text_config.head_dim
        self.num_hidden_layers = text_config.num_hidden_layers
        # The generator optimizer selects delta by matching "moe_gen" in its parameter name.
        self.text_value_scale_moe_gen: TextValueScale | None = (
            TextValueScale(self.num_hidden_layers, **config.text_value_scaling)
            if config.text_value_scaling is not None
            else None
        )
        self.attention_io_layout = "sequence_sharded"
        self.predict_text_tokens = config.predict_text_tokens

        if config.natten_parameter_list is not None and config.joint_attn_implementation != "three_way":
            raise NotImplementedError(
                f"Sparsity is only supported with 'three_way' attention, but got {config.joint_attn_implementation=}, "
                "and 'natten_parameter_list' was not None."
            )
        self.natten_parameter_list = verify_natten_parameter_list(
            config.natten_parameter_list, num_layers=self.num_hidden_layers
        )

        if config.video_temporal_causal and config.joint_attn_implementation != "three_way":
            raise ValueError(
                f"video_temporal_causal=True requires joint_attn_implementation='three_way', "
                f"but got {config.joint_attn_implementation!r}."
            )
        self.video_temporal_causal = config.video_temporal_causal
        self.pad_for_cuda_graphs = False

        # Which multiview attention this run takes, and the mask geometry that forces. Resolved
        # here rather than per forward because the answer depends on the config and the host and
        # not on the batch, so a run's log records it once and what it trains cannot change
        # under it mid-run.
        self.flex_backend: FlexBackend | None = None
        self.multiview_backend: ResolvedBackend | None = None
        multiview = config.multiview_attention_config
        # The visibility policy belongs to the model. Keep the config-derived CPU tensor out of
        # parameters and buffers so meta initialization and to_empty() preserve its values.
        self.radar_camera_visibility: torch.Tensor | None = build_radar_camera_visibility(
            multiview.mask.radar_visible_cameras
        )
        if multiview.geometry_position_encoding == "rotary_cape":
            if self.head_dim != 128:
                raise ValueError("AV rotary_cape uses Xin's 31/55 frequency split and requires head_dim=128")
            # Dispatch applies CaPE to Q/K after mRoPE and the CP all-to-all, before it chooses the
            # maskless folds or a Flex kernel, so every multiview backend consumes the same transform.
            if config.joint_attn_implementation != "multiview" or multiview.mask.attention_scope != "decomposed":
                raise ValueError("rotary_cape requires decomposed multiview attention")
        if config.joint_attn_implementation == "multiview":
            # The device is only read for the GPU architecture the FlashAttention-4 block size
            # follows from, which is the same for every device in this process, so the local one
            # stands in for the one the batch will arrive on.
            device = (
                torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
            )
            # Camera-pose controls and opt-in per-view action blocks both have maskless
            # plans; the forward validates each batch's action and sensor layout.
            self.multiview_backend, self.flex_backend = resolve_multiview_backend(
                device,
                multiview.backend,
                config=multiview,
            )
            if self.multiview_backend == "maskless":
                log.info(
                    "Multiview attention uses maskless decomposition "
                    f"(backend={multiview.backend!r} -> 'maskless') under scope "
                    f"{multiview.mask.attention_scope!r} with "
                    f"cross_view.temporal_window_bounds={multiview.mask.cross_view.temporal_window_bounds}, "
                    "cross_view.attends_first_frame="
                    f"{multiview.mask.cross_view.attends_first_frame}, "
                    f"cross_view.sensor_attends_action={multiview.mask.cross_view.sensor_attends_action}, "
                    f"cross_view.action_attends_action={multiview.mask.cross_view.action_attends_action}, "
                    f"cross_view.action_attends_sensor={multiview.mask.cross_view.action_attends_sensor}. It builds "
                    "no mask, so it imposes no alignment on the GEN stream: its partitions cover "
                    "whatever padding the pack has."
                )
            elif self.multiview_backend == "flex_cudnn":
                log.info(
                    "Multiview attention uses cuDNN FlexAttention with interval masks over GEN queries "
                    "and fused [UND | GEN] keys. Plans are shared across decoder layers; "
                    "no attention block padding is required. Cross-view action rules: "
                    f"cross_view.sensor_attends_action={multiview.mask.cross_view.sensor_attends_action}, "
                    f"cross_view.action_attends_action={multiview.mask.cross_view.action_attends_action}, "
                    f"cross_view.action_attends_sensor={multiview.mask.cross_view.action_attends_sensor}."
                )
            else:
                log.info(
                    f"Multiview attention is the {self.flex_backend.name} mask "
                    f"(backend={multiview.backend!r} -> {self.multiview_backend!r}), with a "
                    f"{self.flex_backend.block_size} block mask over a GEN stream padded to "
                    f"{self.flex_backend.full_seq_alignment} tokens. Noisy tokens attend to the "
                    f"noisy tokens of their sample under scope {multiview.mask.attention_scope!r}; "
                    f"cross_view.sensor_attends_action={multiview.mask.cross_view.sensor_attends_action}, "
                    f"cross_view.action_attends_action={multiview.mask.cross_view.action_attends_action}, "
                    f"cross_view.action_attends_sensor={multiview.mask.cross_view.action_attends_sensor}."
                )

        if config.vision_gen:
            self.latent_patch_size = config.latent_patch_size
            self.lidar_patch_spatial_hw: tuple[int, int] = config.lidar_patch_spatial_hw
            self.radar_patch_spatial_hw: tuple[int, int] = config.radar_patch_spatial_hw
            self.timestep_shift = config.timestep_shift
            self.timestep_scale = config.timestep_scale
            self.latent_downsample = config.latent_downsample_factor * config.latent_patch_size
            self.max_latent_h = config.max_latent_h
            self.max_latent_w = config.max_latent_w
            self.max_latent_t = config.max_latent_t
            self.latent_channel = config.latent_channel_size
            self.patch_latent_dim = self.latent_patch_size**2 * self.latent_channel

            _input_bias = config.enable_input_bias
            self.time_embedder = TimestepEmbedder(self.hidden_size, bias=_input_bias)
            self.vae2llm = nn.Linear(self.patch_latent_dim, self.hidden_size, bias=_input_bias)
            register_modality_module_activity(
                self,
                "vae2llm",
                modality="vision",
                requirement=ParameterActivityRequirement.INPUT_PRESENT,
            )
            self.llm2vae = nn.Linear(self.hidden_size, self.patch_latent_dim)
            register_modality_module_activity(
                self,
                "llm2vae",
                modality="vision",
                requirement=ParameterActivityRequirement.TARGET_PRESENT,
            )
            if config.num_view_embeddings:
                self.rig_view_embed: nn.Embedding = nn.Embedding(config.num_view_embeddings, self.hidden_size)
                # Camera views use the leading rows and LiDAR uses the final row.
                register_modality_module_activity(
                    self,
                    "rig_view_embed",
                    modality=("vision", "lidar"),
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )

            # LiDAR is its own modality: a range clip enters and leaves the sequence through
            # its own pair of projections, the way action and sound do. Its VAE is wider than
            # the camera's (128 vs 48), and these two matrices are what that costs -- a patch
            # count follows T, H and W, not channels. Each stream can choose its patch size
            # while sharing the grid packing, patchify and timestep machinery below.
            self.lidar_latent_channel = config.lidar_latent_channel_size
            if self.lidar_latent_channel is not None:
                self.lidar_patch_latent_dim = (
                    self.lidar_patch_spatial_hw[0] * self.lidar_patch_spatial_hw[1] * self.lidar_latent_channel
                )
                self.lidar2llm = nn.Linear(self.lidar_patch_latent_dim, self.hidden_size, bias=_input_bias)
                register_modality_module_activity(
                    self,
                    "lidar2llm",
                    modality="lidar",
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )
                self.llm2lidar = nn.Linear(self.hidden_size, self.lidar_patch_latent_dim)
                register_modality_module_activity(
                    self,
                    "llm2lidar",
                    modality="lidar",
                    requirement=ParameterActivityRequirement.TARGET_PRESENT,
                )

            # Radar BEV is a third sensor stream, standing to the sequence exactly as LiDAR
            # does: its own VAE (128 channels, as wide as the LiDAR one) and so its own pair
            # of projections. Its clock differs -- radar cycles at ~20 Hz against LiDAR's 10
            # and the camera's 30, and its VAE does not compress time -- but a rate reaches
            # attention through the pack's ``seconds_per_frame``, not through a parameter.
            # Its DiT patch follows the camera's unless a recipe sets ``radar_patch_spatial_hw``.
            self.radar_latent_channel = config.radar_latent_channel_size
            if self.radar_latent_channel is not None:
                self.radar_patch_latent_dim = (
                    self.radar_patch_spatial_hw[0] * self.radar_patch_spatial_hw[1] * self.radar_latent_channel
                )
                self.radar2llm = nn.Linear(self.radar_patch_latent_dim, self.hidden_size, bias=_input_bias)
                register_modality_module_activity(
                    self,
                    "radar2llm",
                    modality="radar",
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )
                self.llm2radar = nn.Linear(self.hidden_size, self.radar_patch_latent_dim)
                register_modality_module_activity(
                    self,
                    "llm2radar",
                    modality="radar",
                    requirement=ParameterActivityRequirement.TARGET_PRESENT,
                )
            if getattr(config, "radar_sensor_embedding_slots", 0):
                if self.radar_latent_channel is None:
                    raise ValueError("radar_sensor_embedding_slots needs the radar stream (radar_latent_channel_size)")
                self.radar_sensor_embed = nn.Embedding(config.radar_sensor_embedding_slots, self.hidden_size)
                register_modality_module_activity(
                    self,
                    "radar_sensor_embed",
                    modality="radar",
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )
            if config.enable_vision_modality_embeddings:
                self.image_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))
                register_modality_parameter_activity(
                    self,
                    "image_modality_embed",
                    modality="image",
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )
                self.video_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))
                register_modality_parameter_activity(
                    self,
                    "video_modality_embed",
                    modality="video",
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )
            if config.enable_media_modality_embedding:
                self.media_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))
                register_modality_parameter_activity(
                    self,
                    "media_modality_embed",
                    modality="vision",
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )

        if config.action_gen:
            self.action_dim = config.action_dim
            self.num_embodiment_domains = config.num_embodiment_domains
            self.action_io_projector_type = config.action_io_projector_type
            stream_config = getattr(config, "action_stream_projector", None)
            if self.action_io_projector_type == ACTION_IO_PROJECTOR_SHARED_SLOT_LINEAR:
                widest = max(resolve_action_stream_projector_config(stream_config).stream_input_widths.values())
                if self.action_dim != widest:
                    raise ValueError(
                        f"max_action_dim must equal the widest action stream ({widest}), got {self.action_dim}"
                    )
            self.action2llm = build_action_io_projector(
                self.action_io_projector_type,
                self.action_dim,
                self.hidden_size,
                self.num_embodiment_domains,
                stream_config=stream_config,
                to_hidden=True,
            )
            register_modality_module_activity(
                self,
                "action2llm",
                modality="action",
                requirement=ParameterActivityRequirement.INPUT_PRESENT,
            )
            self.llm2action = build_action_io_projector(
                self.action_io_projector_type,
                self.hidden_size,
                self.action_dim,
                self.num_embodiment_domains,
                stream_config=stream_config,
                to_hidden=False,
            )
            register_modality_module_activity(
                self,
                "llm2action",
                modality="action",
                requirement=ParameterActivityRequirement.TARGET_PRESENT,
            )

            if config.enable_action_modality_embedding:
                self.action_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))  # [hidden_size]
                register_modality_parameter_activity(
                    self,
                    "action_modality_embed",
                    modality="action",
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )

        if config.sound_gen:
            self.sound_dim = config.sound_dim
            self.sound2llm = nn.Linear(config.sound_dim, self.hidden_size, bias=config.enable_input_bias)
            register_modality_module_activity(
                self,
                "sound2llm",
                modality="sound",
                requirement=ParameterActivityRequirement.INPUT_PRESENT,
            )
            self.llm2sound = nn.Linear(self.hidden_size, config.sound_dim)
            register_modality_module_activity(
                self,
                "llm2sound",
                modality="sound",
                requirement=ParameterActivityRequirement.TARGET_PRESENT,
            )
            if config.enable_sound_modality_embedding:
                self.sound_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))  # [hidden_size]
                register_modality_parameter_activity(
                    self,
                    "sound_modality_embed",
                    modality="sound",
                    requirement=ParameterActivityRequirement.INPUT_PRESENT,
                )

        self.config = config
        self.parallel_dims = None

    def init_weights(self, buffer_device: torch.device | None):
        if self.text_value_scale_moe_gen is not None:
            self.text_value_scale_moe_gen.reset_parameters(device=buffer_device)

        if self.config.vision_gen or self.config.action_gen or self.config.sound_gen:
            self.time_embedder._init_weights(buffer_device=buffer_device)

        if self.config.vision_gen:
            if self.config.num_view_embeddings:
                torch.nn.init.zeros_(self.rig_view_embed.weight)  # [V,D]
            std = 1.0 / math.sqrt(self.patch_latent_dim)
            torch.nn.init.trunc_normal_(self.vae2llm.weight, std=std, a=-3 * std, b=3 * std)
            if self.config.enable_input_bias:
                torch.nn.init.zeros_(self.vae2llm.bias)

            std = 1.0 / math.sqrt(self.hidden_size)
            torch.nn.init.trunc_normal_(self.llm2vae.weight, std=std, a=-3 * std, b=3 * std)
            torch.nn.init.zeros_(self.llm2vae.bias)

            if self.lidar_latent_channel is not None:
                # Fan-in scaling as for every other head; named separately because the
                # modality embeddings below read the llm2vae ``std``.
                lidar_in_std = 1.0 / math.sqrt(self.lidar_patch_latent_dim)
                torch.nn.init.trunc_normal_(
                    self.lidar2llm.weight, std=lidar_in_std, a=-3 * lidar_in_std, b=3 * lidar_in_std
                )
                if self.config.enable_input_bias:
                    torch.nn.init.zeros_(self.lidar2llm.bias)
                torch.nn.init.trunc_normal_(self.llm2lidar.weight, std=std, a=-3 * std, b=3 * std)
                torch.nn.init.zeros_(self.llm2lidar.bias)

            if self.radar_latent_channel is not None:
                # As for LiDAR above, and named separately for the same reason: ``std`` below
                # is still the llm2vae one the modality embeddings read.
                radar_in_std = 1.0 / math.sqrt(self.radar_patch_latent_dim)
                torch.nn.init.trunc_normal_(
                    self.radar2llm.weight, std=radar_in_std, a=-3 * radar_in_std, b=3 * radar_in_std
                )
                if self.config.enable_input_bias:
                    torch.nn.init.zeros_(self.radar2llm.bias)
                torch.nn.init.trunc_normal_(self.llm2radar.weight, std=std, a=-3 * std, b=3 * std)
                torch.nn.init.zeros_(self.llm2radar.bias)
            if hasattr(self, "radar_sensor_embed"):
                torch.nn.init.zeros_(self.radar_sensor_embed.weight)  # [S,D]: step 0 adds nothing

            if self.config.enable_vision_modality_embeddings:
                torch.nn.init.trunc_normal_(self.image_modality_embed, std=std, a=-3 * std, b=3 * std)
                torch.nn.init.trunc_normal_(self.video_modality_embed, std=std, a=-3 * std, b=3 * std)
            if self.config.enable_media_modality_embedding:
                torch.nn.init.trunc_normal_(self.media_modality_embed, std=std, a=-3 * std, b=3 * std)

        if self.config.action_gen:
            # action2llm: input_size=action_dim, output_size=hidden_size
            std = 1.0 / math.sqrt(self.action_dim)
            self.action2llm.initialize_action_parameters(std)

            # llm2action: input_size=hidden_size, output_size=action_dim
            std = 1.0 / math.sqrt(self.hidden_size)
            self.llm2action.initialize_action_parameters(std)

            if self.config.enable_action_modality_embedding:
                std = 1.0 / math.sqrt(self.hidden_size)
                torch.nn.init.trunc_normal_(self.action_modality_embed, std=std, a=-3 * std, b=3 * std)  # [hidden_size]

        if self.config.sound_gen:
            # sound2llm: input_size=sound_dim, output_size=hidden_size
            std = 1.0 / math.sqrt(self.sound_dim)
            torch.nn.init.trunc_normal_(self.sound2llm.weight, std=std, a=-3 * std, b=3 * std)
            if self.config.enable_input_bias:
                torch.nn.init.zeros_(self.sound2llm.bias)

            # llm2sound: input_size=hidden_size, output_size=sound_dim
            std = 1.0 / math.sqrt(self.hidden_size)
            torch.nn.init.trunc_normal_(self.llm2sound.weight, std=std, a=-3 * std, b=3 * std)
            torch.nn.init.zeros_(self.llm2sound.bias)

            if self.config.enable_sound_modality_embedding:
                std = 1.0 / math.sqrt(self.hidden_size)
                torch.nn.init.trunc_normal_(self.sound_modality_embed, std=std, a=-3 * std, b=3 * std)

        self.language_model.init_weights(buffer_device=buffer_device)

    @property
    def lidar_gen(self) -> bool:
        """Whether this network carries the LiDAR stream's own projections."""
        return self.config.vision_gen and self.lidar_latent_channel is not None

    @property
    def radar_gen(self) -> bool:
        """Whether this network carries the radar stream's own projections."""
        return self.config.vision_gen and self.radar_latent_channel is not None

    def patchify_and_pack_latents(
        self,
        tokens_vision: torch.Tensor,
        token_shapes_vision: Sequence[tuple[int, ...]],
        latent_channel: int | None = None,
        patch_size: int | tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, List[Tuple[int, int, int]]]:
        patch = self.latent_patch_size if patch_size is None else patch_size
        ph, pw = normalize_spatial_patch_hw(patch)
        # One channel count per call: the caller passes its stream's width, since patches of
        # different widths cannot pack into one tensor.
        latent_channel = self.latent_channel if latent_channel is None else latent_channel
        # Patchify and pack the latents
        packed_latent = []
        original_latent_shapes = []  # Store original shapes for unpadding later

        # C, T, H, W
        for latent, (t, h, w) in zip(tokens_vision, token_shapes_vision):
            latent = latent.squeeze(0)  # [C,T,H,W]

            # Get original latent dimensions
            _, t_actual, h_actual, w_actual = latent.shape
            original_latent_shapes.append((t_actual, h_actual, w_actual))

            # Compute padded dimensions (must be divisible by each patch side)
            h_padded = ((h_actual + ph - 1) // ph) * ph
            w_padded = ((w_actual + pw - 1) // pw) * pw

            # Zero-pad if dimensions are not divisible by their patch sides
            if h_padded != h_actual or w_padded != w_actual:
                padded = torch.zeros(
                    (latent_channel, t_actual, h_padded, w_padded),
                    device=latent.device,
                    dtype=latent.dtype,
                )  # [C,T,H_padded,W_padded]
                padded[:, :, :h_actual, :w_actual] = latent
                latent = padded  # [C,T,H_padded,W_padded]

            # Compute number of patches after padding
            h_patches = h_padded // ph
            w_patches = w_padded // pw

            # Patchify
            latent = latent.reshape(
                latent_channel, t_actual, h_patches, ph, w_patches, pw
            )  # [C,T,h_patches,ph,w_patches,pw]
            latent = torch.einsum("cthpwq->thwpqc", latent).reshape(
                -1, ph * pw * latent_channel
            )  # [T*h_patches*w_patches,patch_latent_dim]
            packed_latent.append(latent)

        # We assumed latents we get to the network is already noised
        packed_latent = torch.cat(packed_latent, dim=0)  # [total_vision_patches,patch_latent_dim]
        return packed_latent, original_latent_shapes

    def unpatchify_and_unpack_latents(
        self,
        packed_mse_preds: torch.Tensor,
        token_shapes_vision: List[Tuple[int, int, int]],
        noisy_frame_indexes_vision: list[torch.Tensor],
        original_latent_shapes: List[Tuple[int, int, int]] | None = None,
        latent_channel: int | None = None,
        patch_size: int | tuple[int, int] | None = None,
    ) -> list[torch.Tensor]:
        patch = self.latent_patch_size if patch_size is None else patch_size
        ph, pw = normalize_spatial_patch_hw(patch)
        # One channel count per call, as in ``patchify_and_pack_latents``.
        latent_channel = self.latent_channel if latent_channel is None else latent_channel
        unpatchified_latents = []
        if not token_shapes_vision:
            return unpatchified_latents

        # Per item: (T, H_orig, W_orig, h_patches, w_patches, T_noisy), all host-known shapes.
        layouts: list[tuple[int, int, int, int, int, int]] = []
        for i, (t_c, h_c, w_c) in enumerate(token_shapes_vision):
            # Get original shape for unpadding (if provided)
            if original_latent_shapes is not None:
                t_orig, h_orig, w_orig = original_latent_shapes[i]
                # Compute padded dimensions used during patchify
                h_padded = ((h_orig + ph - 1) // ph) * ph
                w_padded = ((w_orig + pw - 1) // pw) * pw
                h_patches = h_padded // ph
                w_patches = w_padded // pw
            else:
                # Fallback: use token shapes directly (assumes no padding was needed)
                t_orig, h_orig, w_orig = t_c, h_c * ph, w_c * pw
                h_patches, w_patches = h_c, w_c

            # noisy_frame_indexes_vision is a list of tensors, each with shape (T,),
            # where the values are the noisy frame indices.
            layouts.append((t_c, h_orig, w_orig, h_patches, w_patches, len(noisy_frame_indexes_vision[i])))

        # Split packed_mse_preds back into individual latents based on token_shapes_vision.
        # One split instead of a slice per item: its backward concatenates the item gradients
        # once, where per-item slices each materialize a gradient the size of the whole pack.
        num_patches = [t_n * h_patches * w_patches for _, _, _, h_patches, w_patches, t_n in layouts]
        item_patches = torch.split(packed_mse_preds.narrow(0, 0, sum(num_patches)), num_patches)

        for i, (t_c, h_orig, w_orig, h_patches, w_patches, t_n) in enumerate(layouts):
            if num_patches[i] == 0:
                # Fully conditioned (or empty) item: zeros for its clean frames.
                output_tensor = packed_mse_preds.new_zeros((latent_channel, t_c, h_orig, w_orig))  # [C,T,H,W]
                unpatchified_latents.append(output_tensor.unsqueeze(0))  # [1,C,T,H,W]
                continue
            # Reshape back to [t_n, h_patches, w_patches, ph, pw, channels]
            latent_patches = item_patches[i].reshape(
                t_n, h_patches, w_patches, ph, pw, latent_channel
            )  # [T_n,h_patches,w_patches,ph,pw,C]
            # Invert the einsum operation: "thwpqc->cthpwq"
            latent = torch.einsum("thwpqc->cthpwq", latent_patches)  # [C,T_n,h_patches,ph,w_patches,pw]
            # Reshape back to [channels, t_n, h_padded, w_padded]
            latent = latent.reshape(latent_channel, t_n, h_patches * ph, w_patches * pw)  # [C,T_n,H_padded,W_padded]

            if t_n == t_c and h_patches * ph == h_orig and w_patches * pw == w_orig:
                # Every frame is noisy and nothing is padded. Packers build noisy frame indexes in
                # ascending order from range(T), so the latent is already in frame order: no
                # zero buffer or scatter is needed.
                output_tensor = latent.contiguous()  # [C,T,H,W]
            else:
                # Crop to original dimensions (unpad the zeros)
                latent = latent[:, :, :h_orig, :w_orig]  # [C,T_n,H_orig,W_orig]
                # Initialize with the original shape (after unpadding), zeros for clean frames
                output_tensor = packed_mse_preds.new_zeros((latent_channel, t_c, h_orig, w_orig))  # [C,T,H,W]
                # Fill only the noisy frame positions using the actual mask indices
                output_tensor[:, noisy_frame_indexes_vision[i]] = latent

            unpatchified_latents.append(output_tensor.unsqueeze(0))  # [1,C,T,H,W]

        # Return list of unpatchified latents (supports variable shapes)
        return unpatchified_latents

    def pack_action(
        self,
        tokens_action: list[torch.Tensor],
        token_shapes_action: list[tuple[int, ...]],
        domain_id_action: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack variable-length action tokens into a 1D sequence for transformer input.

        Args:
            tokens_action: List of action tensors, each [T_i, action_dim] (T_i may vary).
            token_shapes_action: List of (T_i,) tuples per sample.
            domain_id_action: List of scalar domain IDs or framewise tensors
                with shape [T_i].

        Returns:
            Tuple of (packed_tokens, per_token_domain_id):
                packed_tokens: [total_action_tokens, action_dim]
                per_token_domain_id: [total_action_tokens]
        """
        packed: list[torch.Tensor] = []
        domain_ids: list[torch.Tensor] = []
        for tokens, shape, d_id in zip(tokens_action, token_shapes_action, domain_id_action):
            T = shape[0]
            packed.append(tokens[:T])
            domain_ids.append(self._select_action_domain_ids(d_id, token_count=T))
        return torch.cat(packed, dim=0), torch.cat(domain_ids, dim=0)

    @staticmethod
    def _select_action_domain_ids(
        domain_id: torch.Tensor,
        *,
        token_count: int,
        token_indexes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Expand a scalar domain or select aligned IDs from framewise metadata."""
        flat_domain_id = domain_id.reshape(-1)
        if flat_domain_id.numel() not in (1, token_count):
            raise ValueError(
                "Action-domain metadata must be scalar or have one ID per action token; "
                f"got {flat_domain_id.numel()} IDs for {token_count} tokens."
            )
        if token_indexes is None:
            return flat_domain_id.expand(token_count)
        if flat_domain_id.numel() == 1:
            return flat_domain_id.expand(token_indexes.numel())
        return flat_domain_id.index_select(0, token_indexes.to(device=flat_domain_id.device))

    def unpack_action(
        self,
        packed_action_preds: torch.Tensor,
        token_shapes_action: list[tuple[int, ...]],
        noisy_frame_indexes_action: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Unpack action predictions back into per-sample action tensors.

        Args:
            packed_action_preds: Packed action predictions of shape (total_noisy_tokens, action_dim)
            token_shapes_action: Per-sample token shapes, each (T_i,) tuple.
            noisy_frame_indexes_action: List of tensors, each with shape (Tn_i,), where the values
                are the noisy frame indices for sample i.

        Returns:
            List of per-sample tensors, each of shape (T_i, action_dim), with predictions
            placed at noisy positions. Clean positions are left as zeros.
        """
        unpacked: list[torch.Tensor] = []
        start_idx = 0
        for shape, noisy_frame_indexes in zip(token_shapes_action, noisy_frame_indexes_action):
            T = shape[0]
            output = torch.zeros(
                (T, self.action_dim),
                device=packed_action_preds.device,
                dtype=packed_action_preds.dtype,
            )
            t_n = len(noisy_frame_indexes)
            if t_n > 0:
                end_idx = start_idx + t_n
                output[noisy_frame_indexes] = packed_action_preds[start_idx:end_idx]
                start_idx = end_idx
            unpacked.append(output)
        return unpacked

    def pack_sound_latents(
        self,
        tokens_sound: list[torch.Tensor],
        token_shapes_sound: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        """Pack sound latents into a 1D sequence for transformer input.

        Args:
            tokens_sound: List of sound latent tensors, each [C, T]
            token_shapes_sound: List of (T, 1, 1) tuples per sample

        Returns:
            Packed tensor of shape [total_sound_tokens, C]
        """
        packed = []
        for sound, shape in zip(tokens_sound, token_shapes_sound):
            T = shape[0]
            # sound: [C, T] → take first T frames → [C, T]
            # Then permute to [T, C] for packing
            sound_tokens = sound[:, :T].permute(1, 0)  # [T,C]
            packed.append(sound_tokens)
        return torch.cat(packed, dim=0)  # [total_sound_tokens,C]

    def unpack_sound_latents(
        self,
        packed_sound_preds: torch.Tensor,
        token_shapes_sound: list[tuple[int, int, int]],
        noisy_frame_indexes_sound: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Unpack sound predictions back into per-sample sound latents.

        Args:
            packed_sound_preds: Packed sound predictions of shape (total_noisy_tokens, sound_dim)
            token_shapes_sound: List of (T, 1, 1) tuples per sample
            noisy_frame_indexes_action: List of tensors, each with shape (T_i,), where the values
                are the noisy frame indices. T_i <= max_T.

        Returns:
            List of per-sample tensors, each [C, T], with predictions placed at noisy positions.
            Clean positions are left as zeros.
        """
        unpacked = []
        start_idx = 0
        for shape, noisy_frame_indexes in zip(token_shapes_sound, noisy_frame_indexes_sound):
            T = shape[0]
            # Initialize output with zeros for clean positions
            output = torch.zeros(
                (self.sound_dim, T),
                device=packed_sound_preds.device,
                dtype=packed_sound_preds.dtype,
            )

            t_n = len(noisy_frame_indexes)

            if t_n > 0:
                end_idx = start_idx + t_n
                # packed_sound_preds: [total_noisy_tokens, C] → transpose and fill at noisy positions
                output[:, noisy_frame_indexes] = packed_sound_preds[
                    start_idx:end_idx
                ].T  # packed_sound_preds[...]: [T_n,C] → .T: [C,T_n]
                start_idx = end_idx

            unpacked.append(output)
        return unpacked

    def _encode_text(
        self,
        packed_seq: PackedSequence,
        shard: LocalInputShardPort,
        local_length: int,
    ) -> tuple[torch.Tensor, torch.dtype]:  # returns [L,hidden_size], dtype
        """Embed owned text rows and initialize the local padded UND/GEN buffer."""
        text_ids = packed_seq.text_ids.index_select(0, shard.source_rows)  # [N_text_local]
        packed_text_embedding = self.language_model.model.embed_tokens(text_ids)  # [N_text_local,hidden_size]
        packed_sequence = packed_text_embedding.new_zeros((local_length, self.hidden_size))  # [L,hidden_size]
        shard.write(packed_sequence, packed_text_embedding)  # [L,hidden_size]
        return packed_sequence, packed_text_embedding.dtype

    def _embed_packed_timesteps(
        self,
        timesteps: torch.Tensor,
        packed_seq: PackedSequence,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Embed noised-token timesteps in ``target_dtype``, reusing work when packing proves they
        share one scalar.

        The dtype is taken here rather than left to the caller because of where the cast falls. The
        single-timestep branch embeds one row and then materialises a copy of it per noisy token, so
        a caller casting the result afterwards holds that full-length stream twice over: once in the
        embedder's float32 and once in the model dtype. Casting the single row first leaves the
        materialised buffer as the only full-length one. At multiview sizes the float32 copy alone
        can run to several gigabytes on unsharded packs.
        """
        if packed_seq.uses_single_timestep and timesteps.numel() > 1:
            timestep = timesteps[:1]  # [1]
            with torch.autocast("cuda", enabled=True, dtype=torch.float32):
                timestep_embed = self.time_embedder(timestep).to(dtype=target_dtype)  # [1,hidden_size]
            # Materialize: expand() aliases storage, and with the cast now behind us there is no
            # longer even the chance of a dtype conversion downstream to copy it, so an in-place
            # write by any caller would land on all rows at once.
            return timestep_embed.expand(timesteps.shape[0], -1).contiguous()  # [N_noisy_frames,hidden_size]

        # Timesteps are computed in FP32 for numerical stability, on owned noisy rows only.
        with torch.autocast("cuda", enabled=True, dtype=torch.float32):
            return self.time_embedder(timesteps).to(dtype=target_dtype)  # [N_noisy_local,hidden_size]

    def _encode_timesteps(
        self,
        packed_seq: PackedSequence,
        modality: ModalityData,
        packed_sequence: torch.Tensor,  # [L,hidden_size]
        target_dtype: torch.dtype,
        shard: LocalInputShardPort,
    ) -> None:
        """Add timestep embeddings directly to owned noisy rows recorded by the packer."""
        if modality.mse_loss_indexes.numel() == 0:
            return
        timesteps = modality.timesteps.index_select(0, shard.source_rows).float()  # [N_noisy_local]
        timesteps = timesteps * self.timestep_scale  # [N_noisy_local]
        embeddings = self._embed_packed_timesteps(timesteps, packed_seq, target_dtype)  # [N_noisy_local,H]
        # Even an empty local selection runs the embedder and participates in autograd.
        # This keeps checkpoint/FSDP parameter participation consistent across CP ranks.
        shard.write(packed_sequence, embeddings)  # [L,H]

    def _encode_vision(
        self,
        packed_seq: PackedSequence,
        packed_sequence: torch.Tensor,  # [L,hidden_size]
        target_dtype: torch.dtype,
        shard: LocalInputShardPort,
        timestep_shard: LocalInputShardPort,
    ) -> List[Tuple[int, int, int]] | None:
        """Project vision tokens and fill into packed_sequence.

        Args:
            packed_seq: PackedSequence containing vision tokens and metadata.
            packed_sequence: The packed sequence tensor to fill vision embeddings into (modified in-place).
            target_dtype: Target dtype for embeddings (typically from text embedding).

        Returns:
            Original latent shapes before padding (for unpadding during decode), or None if no vision tokens.
        """
        if self.config.enable_vision_modality_embeddings:
            modality_embed = self.image_modality_embed if packed_seq.is_image_batch else self.video_modality_embed
            if packed_seq.vision_is_image is not None and packed_seq.vision is not None:
                shapes = packed_seq.vision.token_shapes
                if len(packed_seq.vision_is_image) != len(shapes):
                    raise ValueError("Image identities must match the packed vision items.")
                flags = torch.tensor(packed_seq.vision_is_image, device=packed_sequence.device, dtype=torch.long)  # [I]
                lengths = torch.tensor([t * h * w for t, h, w in shapes], device=flags.device)  # [I]
                embeddings = torch.stack((self.video_modality_embed, self.image_modality_embed))  # [2,H]
                flags = flags.repeat_interleave(lengths, output_size=sum(t * h * w for t, h, w in shapes)).index_select(
                    0, shard.source_rows
                )  # [N_vision_local]
                modality_embed = embeddings[flags]  # [N_vision_local,H]
        elif self.config.enable_media_modality_embedding:
            modality_embed = self.media_modality_embed
        else:
            modality_embed = None
        return self._encode_grid_stream(
            packed_seq,
            packed_seq.vision,
            packed_sequence,
            vae2llm=self.vae2llm,
            latent_channel=self.latent_channel,
            modality_embed=modality_embed,
            target_dtype=target_dtype,
            shard=shard,
            timestep_shard=timestep_shard,
            view_ids=packed_seq.vision_view_ids,
        )

    def _encode_lidar(
        self,
        packed_seq: PackedSequence,
        packed_sequence: torch.Tensor,  # [L,hidden_size]
        target_dtype: torch.dtype,
        shard: LocalInputShardPort,
        timestep_shard: LocalInputShardPort,
    ) -> List[Tuple[int, int, int]] | None:
        """Project LiDAR range-view tokens and fill into packed_sequence.

        Same treatment as the vision stream, through the LiDAR VAE's own width and its own
        pair of projections. No separate modality embedding: the two streams already differ
        by their projections and by where mRoPE puts them. An optional rig embedding uses
        the final physical sensor ID for both LiDAR controls and targets.
        """
        return self._encode_grid_stream(
            packed_seq,
            packed_seq.lidar,
            packed_sequence,
            vae2llm=self.lidar2llm,
            latent_channel=self.lidar_latent_channel,
            patch_size=self.lidar_patch_spatial_hw,
            modality_embed=self.rig_view_embed.weight[-1] if self.config.num_view_embeddings else None,  # [D]
            target_dtype=target_dtype,
            shard=shard,
            timestep_shard=timestep_shard,
        )

    def _encode_radar(
        self,
        packed_seq: PackedSequence,
        packed_sequence: torch.Tensor,  # [L,hidden_size]
        target_dtype: torch.dtype,
        shard: LocalInputShardPort,
        timestep_shard: LocalInputShardPort,
    ) -> List[Tuple[int, int, int]] | None:
        """Project radar BEV tokens and fill into packed_sequence.

        A BEV clip is a grid latent like a range clip, so it takes the same treatment as the
        LiDAR stream, through the radar VAE's own width and its own pair of projections. No
        modality embedding, for the reason LiDAR has none: the streams already differ by their
        projections and by where mRoPE puts them. When configured, surround radar adds a per-sensor
        embedding (``radar_sensor_embed``, zero-initialised) to every token of each sensor's items.
        """
        sensor_embed = None
        if (
            not hasattr(self, "radar_sensor_embed")
            and packed_seq.radar is not None
            and any(slot > 0 for slot in packed_seq.radar_item_sensor_slots or [])
            and self.config.multiview_attention_config.geometry_position_encoding != "rotary_cape"
        ):
            # Rotary CaPE can distinguish sensors by mounting pose. Other recipes still require the table.
            raise ValueError(
                "The pack carries surround radar sensors (radar_item_sensor_slots above 0) but the network has no "
                "radar_sensor_embed table or rotary CaPE; configure radar_sensor_embedding_slots or rotary_cape."
            )
        if hasattr(self, "radar_sensor_embed") and packed_seq.radar is not None:
            # Proof of effect (verify-change-applied): the per-sensor rows start at zero and must move off it.
            self._radar_sensor_embed_calls = getattr(self, "_radar_sensor_embed_calls", 0) + 1
            if self._radar_sensor_embed_calls == 1 or self._radar_sensor_embed_calls % 10 == 0:
                with torch.no_grad():
                    rows = self.radar_sensor_embed(
                        torch.arange(self.radar_sensor_embed.num_embeddings, device=packed_sequence.device)
                    )  # [S,hidden_size]
                    norms = [round(float(value), 6) for value in rows.float().norm(dim=-1).tolist()]
                log.info(f"radar_sensor_embed row norms (call {self._radar_sensor_embed_calls}): {norms}")
            sensor_embed = radar_sensor_token_embeddings(
                packed_seq.radar.token_shapes,
                packed_seq.radar_item_sensor_slots,
                self.radar_sensor_embed,
                token_rows=None if shard.is_identity else shard.source_rows,
            ).to(target_dtype)  # [N_local,hidden_size]
        return self._encode_grid_stream(
            packed_seq,
            packed_seq.radar,
            packed_sequence,
            vae2llm=self.radar2llm,
            latent_channel=self.radar_latent_channel,
            modality_embed=sensor_embed,
            target_dtype=target_dtype,
            shard=shard,
            timestep_shard=timestep_shard,
            patch_size=self.radar_patch_spatial_hw,
        )

    def _encode_grid_stream(
        self,
        packed_seq: PackedSequence,
        modality: ModalityData | None,
        packed_sequence: torch.Tensor,  # [L,hidden_size]
        *,
        vae2llm: nn.Linear,
        latent_channel: int,
        modality_embed: torch.Tensor | None,
        target_dtype: torch.dtype,
        shard: LocalInputShardPort,
        timestep_shard: LocalInputShardPort,
        patch_size: int | tuple[int, int] | None = None,
        view_ids: list[torch.Tensor] | None = None,  # one [V] tensor per RGB item
    ) -> List[Tuple[int, int, int]] | None:
        """Patchify, project and scatter one stream of VAE latent grids.

        Shared by the vision, LiDAR and radar streams so a second or third grid modality
        cannot drift from the first on patchification, timestep embedding or where its
        tokens land.

        Returns:
            Original latent shapes before padding, for unpadding during decode, or ``None``
            when the stream holds no tokens.
        """
        if modality is None or modality.tokens is None:
            return None

        assert modality.token_shapes is not None
        assert isinstance(modality.sequence_indexes, torch.Tensor)
        assert isinstance(modality.timesteps, torch.Tensor)
        torch._assert(
            modality.timesteps.dtype in (torch.long, torch.float32),
            f"Timestep must be long/float32, got {modality.timesteps.dtype}",
        )
        assert isinstance(modality.mse_loss_indexes, torch.Tensor)

        packed_patches, original_latent_shapes = self.patchify_and_pack_latents(
            modality.tokens, modality.token_shapes, latent_channel=latent_channel, patch_size=patch_size
        )  # [total_patches,patch_latent_dim]
        packed_patches = packed_patches.index_select(0, shard.source_rows).to(target_dtype)  # [N_local,patch_dim]
        packed_tokens = vae2llm(packed_patches)  # [N_local,hidden_size]
        if self.config.num_view_embeddings and modality is packed_seq.vision:
            if view_ids is None:
                raise ValueError("RGB tokens require physical view IDs when rig embeddings are enabled")
            # Fresh projection output: no consumer needs the pre-offset values.
            packed_tokens = add_view_embeddings(
                packed_tokens,
                modality.token_shapes,
                view_ids,
                self.rig_view_embed,
                token_rows=None if shard.is_identity else shard.source_rows,
            )  # [N_local,hidden_size]
        if modality_embed is not None:
            if modality_embed.ndim == 2:
                # The linear output is not saved for backward. Reuse its buffer
                # so per-token identities do not add another full hidden-state allocation.
                packed_tokens.add_(modality_embed)  # [N_local,hidden_size]
            else:
                packed_tokens = packed_tokens + modality_embed  # [N_local,hidden_size]

        shard.write(packed_sequence, packed_tokens)  # [L,hidden_size]
        self._encode_timesteps(packed_seq, modality, packed_sequence, target_dtype, timestep_shard)
        return original_latent_shapes

    def _decode_vision(
        self,
        packed_seq: PackedSequence,
        last_hidden_state: torch.Tensor,
        output_dict: dict,
        original_latent_shapes: List[Tuple[int, int, int]] | None = None,
        *,
        cp_shard: LocalPredictionShardPort | None = None,
    ) -> None:
        """Decode vision tokens from hidden states and update output_dict.

        Args:
            packed_seq: PackedSequence containing mse_loss_indexes_vision and token_shapes_vision.
            last_hidden_state: Hidden states from the transformer.
            output_dict: Output dictionary to update with mse_preds (modified in-place).
            original_latent_shapes: Original latent shapes before padding (for unpadding).
            cp_shard: CP-local hidden states and prediction routing, when projection precedes gathering.
        """
        output_dict.update(
            preds_vision=self._decode_grid_stream(
                packed_seq.vision,
                last_hidden_state,
                vae2llm=self.vae2llm,
                llm2vae=self.llm2vae,
                latent_channel=self.latent_channel,
                patch_latent_dim=self.patch_latent_dim,
                original_latent_shapes=original_latent_shapes,
                cp_shard=cp_shard,
            )
        )

        if getattr(packed_seq, "vision_is_image", None) is not None and self.config.enable_vision_modality_embeddings:
            # A vision-less rank must still reach both enabled image/video
            # embeddings when another rank has camera supervision.
            embedding_probe = 0.0 * (self.image_modality_embed.sum() + self.video_modality_embed.sum())  # []
            output_dict["preds_vision"][0] = output_dict["preds_vision"][0] + embedding_probe  # [1,C,T,H,W]

    def _decode_lidar(
        self,
        packed_seq: PackedSequence,
        last_hidden_state: torch.Tensor,
        output_dict: dict,
        original_latent_shapes: List[Tuple[int, int, int]] | None = None,
        *,
        cp_shard: LocalPredictionShardPort | None = None,
    ) -> None:
        """Decode LiDAR tokens from hidden states and update output_dict."""
        output_dict.update(
            preds_lidar=self._decode_grid_stream(
                packed_seq.lidar,
                last_hidden_state,
                vae2llm=self.lidar2llm,
                llm2vae=self.llm2lidar,
                latent_channel=self.lidar_latent_channel,
                patch_latent_dim=self.lidar_patch_latent_dim,
                patch_size=self.lidar_patch_spatial_hw,
                original_latent_shapes=original_latent_shapes,
                cp_shard=cp_shard,
            )
        )

    def _decode_radar(
        self,
        packed_seq: PackedSequence,
        last_hidden_state: torch.Tensor,
        output_dict: dict,
        original_latent_shapes: List[Tuple[int, int, int]] | None = None,
        *,
        cp_shard: LocalPredictionShardPort | None = None,
    ) -> None:
        """Decode radar tokens from hidden states and update output_dict."""
        output_dict.update(
            preds_radar=self._decode_grid_stream(
                packed_seq.radar,
                last_hidden_state,
                vae2llm=self.radar2llm,
                llm2vae=self.llm2radar,
                latent_channel=self.radar_latent_channel,
                patch_latent_dim=self.radar_patch_latent_dim,
                original_latent_shapes=original_latent_shapes,
                patch_size=self.radar_patch_spatial_hw,
                cp_shard=cp_shard,
            )
        )
        if hasattr(self, "radar_sensor_embed"):
            # Surround radar: a rank whose pack holds no radar never looks up the per-sensor embedding, so FSDP's
            # reduce-scatter would see its gradient on the radar ranks only. Touch it at zero weight on every rank,
            # as the vision modality embeddings are above.
            embedding_probe = 0.0 * self.radar_sensor_embed.weight.sum()  # []
            output_dict["preds_radar"][0] = output_dict["preds_radar"][0] + embedding_probe  # [1,C,T,H,W]

    def _decode_grid_stream(
        self,
        modality: ModalityData | None,
        last_hidden_state: torch.Tensor,
        *,
        vae2llm: nn.Linear,
        llm2vae: nn.Linear,
        latent_channel: int,
        patch_latent_dim: int,
        original_latent_shapes: List[Tuple[int, int, int]] | None,
        patch_size: int | tuple[int, int] | None = None,
        cp_shard: LocalPredictionShardPort | None = None,
    ) -> list[torch.Tensor]:
        """Read one stream's noisy patches back out of the hidden states.

        Returns:
            One ``[1,C,T,H,W]`` prediction per item of the stream. A stream with nothing
            noised -- absent from the batch, or present as conditioning only -- still runs a
            zero-weighted pass through its own two projections, so every rank reaches the
            same parameters in a step, which is what FSDP requires.
        """
        has_noisy = (
            modality is not None
            and modality.tokens is not None
            and isinstance(modality.mse_loss_indexes, torch.Tensor)
            and modality.mse_loss_indexes.numel() > 0
        )
        if not has_noisy:
            probe = torch.zeros(
                [1, patch_latent_dim], device=last_hidden_state.device, dtype=last_hidden_state.dtype
            )  # [1,patch_latent_dim]
            probe = llm2vae(vae2llm(probe))  # [1,patch_latent_dim]
            # Per-item zeros of the right shape, so callers iterating the predictions
            # (_get_velocity, compute_flow_matching_loss) see the shapes they expect; the
            # probe is folded into the first so the projections stay in the autograd graph.
            if modality is not None and modality.tokens is not None:
                preds = [torch.zeros_like(tok) for tok in modality.tokens]
                preds[0] = preds[0] + 0.0 * probe.sum()
                return preds
            # The stream is absent, so nothing iterates this; it exists for the graph alone.
            return [probe]

        assert modality is not None  # Type narrowing
        assert isinstance(modality.mse_loss_indexes, torch.Tensor)
        assert modality.noisy_frame_indexes is not None
        if cp_shard is None:
            noisy_patches = last_hidden_state[modality.mse_loss_indexes]  # [total_noisy_patches,hidden_size]
            preds = llm2vae(noisy_patches)  # [total_noisy_patches,patch_latent_dim]
        else:
            local_preds = llm2vae(cp_shard.hidden_states)  # [local_noisy_patches,patch_latent_dim]
            preds = cp_shard.gather(local_preds)  # [total_noisy_patches,patch_latent_dim]
        return self.unpatchify_and_unpack_latents(
            preds,
            token_shapes_vision=modality.token_shapes,
            noisy_frame_indexes_vision=modality.noisy_frame_indexes,
            original_latent_shapes=original_latent_shapes,
            latent_channel=latent_channel,
            patch_size=patch_size,
        )

    def _encode_action(
        self,
        packed_seq: PackedSequence,
        packed_sequence: torch.Tensor,  # [L,hidden_size]
        target_dtype: torch.dtype,
        shard: LocalInputShardPort,
        timestep_shard: LocalInputShardPort,
    ) -> None:
        """Encode action tokens and fill into packed_sequence."""
        if packed_seq.action is None or packed_seq.action.tokens is None:
            # No action tokens in this batch
            return

        action: ModalityData = packed_seq.action
        assert action.token_shapes is not None
        assert isinstance(action.sequence_indexes, torch.Tensor)
        assert isinstance(action.timesteps, torch.Tensor)
        assert isinstance(action.mse_loss_indexes, torch.Tensor)

        # Pack variable-length action tokens into a 1D sequence (same pattern as pack_sound_latents)
        packed_tokens_action, per_token_domain_id = self.pack_action(
            action.tokens, action.token_shapes, action.domain_id
        )
        # Flow interpolation keeps actions in FP32; cast here to match the action encoder's model dtype.
        packed_tokens_action = packed_tokens_action.index_select(0, shard.source_rows).to(target_dtype)  # [N_local,A]
        per_token_domain_id = per_token_domain_id.index_select(0, shard.source_rows)  # [N_local]
        packed_tokens_action = self.action2llm(packed_tokens_action, per_token_domain_id)  # [N_local,hidden_size]

        if self.config.enable_action_modality_embedding:
            packed_tokens_action = packed_tokens_action + self.action_modality_embed.view(
                1, -1
            )  # [N_local,hidden_size]

        shard.write(packed_sequence, packed_tokens_action)  # [L,hidden_size]
        self._encode_timesteps(packed_seq, action, packed_sequence, target_dtype, timestep_shard)

    def _decode_action(
        self,
        packed_seq: PackedSequence,
        last_hidden_state: torch.Tensor,
        output_dict: dict,
        *,
        cp_shard: LocalPredictionShardPort | None = None,
    ) -> None:
        """Decode action tokens from hidden states and update output_dict."""
        action = packed_seq.action
        # Shared predicate with OmniMoTModel's has_noisy_actions gating: actions
        # are decodable targets only when the packer marked action tokens noisy.
        has_noisy_action = has_noisy_tokens(action)
        if not has_noisy_action:
            # dummy forward to maintain computation graph consistency across ranks
            preds_action = torch.zeros(
                [1, self.action_dim], device=last_hidden_state.device, dtype=last_hidden_state.dtype
            )  # [1,action_dim]
            dummy_domain_id = torch.zeros([1], device=last_hidden_state.device, dtype=torch.long)  # [1]
            preds_action = self.action2llm(preds_action, dummy_domain_id)  # [1,hidden_size]
            if self.config.enable_action_modality_embedding:
                preds_action = preds_action + self.action_modality_embed.view(1, -1)  # [1,hidden_size]
            preds_action = self.llm2action(preds_action, dummy_domain_id)  # [1,action_dim]
            # Return a list of per-sample zero tensors with correct shapes (e.g. (T, action_dim)),
            # so downstream code (_get_velocity, compute_flow_matching_loss) that iterates over preds_action
            # gets properly-shaped tensors. Without this, the dummy tensor (1, action_dim)
            # would cause a size mismatch when concatenating vision+action velocities.
            if action is not None and action.tokens is not None:
                preds_action_list = [torch.zeros_like(tok) for tok in action.tokens]
                # Inject dummy forward's computation graph so DomainAwareLinear params
                # stay in the autograd graph (zeros_like creates detached tensors).
                preds_action_list[0] = preds_action_list[0] + 0.0 * preds_action.sum()
            # When action is None (no action in batch), fall back to [preds_action] purely for
            # gradient graph consistency — it won't be iterated over.
            else:
                preds_action_list = [preds_action]
            output_dict.update(preds_action=preds_action_list)
        else:
            assert action is not None  # Type narrowing
            assert isinstance(action.mse_loss_indexes, torch.Tensor)
            assert action.condition_mask is not None
            assert len(action.domain_id) > 0

            # Build per-token domain IDs for the noisy tokens. Scalar metadata
            # expands across the sample; framewise metadata follows the same
            # noisy-token indexes used to gather the hidden states.
            domain_ids: list[torch.Tensor] = []
            for nfi, d_id, token_shape in zip(
                action.noisy_frame_indexes,
                action.domain_id,
                action.token_shapes,
            ):
                domain_ids.append(
                    self._select_action_domain_ids(
                        d_id,
                        token_count=token_shape[0],
                        token_indexes=nfi,
                    )
                )
            per_token_domain_id = torch.cat(domain_ids, dim=0)  # [total_noisy_action_tokens]

            if cp_shard is None:
                action_hidden_states = last_hidden_state[
                    action.mse_loss_indexes
                ]  # [total_noisy_action_tokens,hidden_size]
                preds_action = self.llm2action(
                    action_hidden_states, per_token_domain_id
                )  # [total_noisy_action_tokens,action_dim]
            else:
                local_domain_id = per_token_domain_id.index_select(
                    0, cp_shard.prediction_indices
                )  # [local_noisy_action_tokens]
                local_preds = self.llm2action(
                    cp_shard.hidden_states, local_domain_id
                )  # [local_noisy_action_tokens,action_dim]
                preds_action = cp_shard.gather(local_preds)  # [total_noisy_action_tokens,action_dim]
            preds_action = self.unpack_action(preds_action, action.token_shapes, action.noisy_frame_indexes)
            output_dict.update(preds_action=preds_action)

    def _encode_sound(
        self,
        packed_seq: PackedSequence,
        packed_sequence: torch.Tensor,  # [L,hidden_size]
        target_dtype: torch.dtype,
        shard: LocalInputShardPort,
        timestep_shard: LocalInputShardPort,
    ) -> None:
        """Encode sound tokens and fill into packed_sequence.

        Args:
            packed_seq: PackedSequence containing sound tokens and metadata.
            packed_sequence: The packed sequence tensor to fill sound embeddings into (modified in-place).
            target_dtype: Target dtype for embeddings (typically from text embedding).
        """
        if packed_seq.sound is None or packed_seq.sound.tokens is None:
            # No sound tokens in this batch
            return

        sound = packed_seq.sound
        assert sound.token_shapes is not None
        assert isinstance(sound.sequence_indexes, torch.Tensor)
        assert isinstance(sound.timesteps, torch.Tensor)
        assert isinstance(sound.mse_loss_indexes, torch.Tensor)

        # Pack sound latents: list of [C, T] tensors → [total_tokens, C]
        packed_tokens_sound = self.pack_sound_latents(
            sound.tokens, sound.token_shapes
        )  # [total_sound_tokens,sound_dim]
        packed_tokens_sound = packed_tokens_sound.index_select(0, shard.source_rows).to(target_dtype)  # [N_local,C]

        # Project sound tokens and optionally add a modality embedding. Position info
        # comes from mRoPE position IDs in the attention layers.
        packed_tokens_sound = self.sound2llm(packed_tokens_sound)  # [N_local,hidden_size]
        if self.config.enable_sound_modality_embedding:
            packed_tokens_sound = packed_tokens_sound + self.sound_modality_embed  # [N_local,hidden_size]

        shard.write(packed_sequence, packed_tokens_sound)  # [L,hidden_size]
        self._encode_timesteps(packed_seq, sound, packed_sequence, target_dtype, timestep_shard)

    def _decode_sound(
        self,
        packed_seq: PackedSequence,
        last_hidden_state: torch.Tensor,
        output_dict: dict,
        *,
        cp_shard: LocalPredictionShardPort | None = None,
    ) -> None:
        """Decode sound tokens from hidden states and update output_dict.

        Args:
            packed_seq: PackedSequence containing sound modality data.
            last_hidden_state: Hidden states from the transformer.
            output_dict: Output dictionary to update with preds_sound (modified in-place).
            cp_shard: CP-local hidden states and prediction routing, when projection precedes gathering.
        """
        sound = packed_seq.sound
        # Check if no sound or no noisy sound tokens
        has_noisy_sound = (
            sound is not None
            and sound.tokens is not None
            and isinstance(sound.mse_loss_indexes, torch.Tensor)
            and sound.mse_loss_indexes.numel() > 0
        )
        if not has_noisy_sound:
            # dummy forward to maintain computation graph consistency across ranks
            preds_sound = torch.zeros(
                [1, self.sound_dim], device=last_hidden_state.device, dtype=last_hidden_state.dtype
            )  # [1,sound_dim]
            preds_sound = self.sound2llm(preds_sound)  # [1,hidden_size]
            if self.config.enable_sound_modality_embedding:
                preds_sound = preds_sound + self.sound_modality_embed  # [1,hidden_size]
            preds_sound = self.llm2sound(preds_sound)  # [1,sound_dim]
            if sound is not None and sound.tokens is not None:
                preds_sound_list = [torch.zeros_like(tok) for tok in sound.tokens]
                preds_sound_list[0] = preds_sound_list[0] + 0.0 * preds_sound.sum()
            else:
                preds_sound_list = [preds_sound]
            output_dict.update(preds_sound=preds_sound_list)
        else:
            assert sound is not None  # Type narrowing
            assert isinstance(sound.mse_loss_indexes, torch.Tensor)
            assert sound.condition_mask is not None
            if cp_shard is None:
                preds_sound = self.llm2sound(
                    last_hidden_state[sound.mse_loss_indexes]
                )  # [total_noisy_sound_tokens,sound_dim]
            else:
                local_preds = self.llm2sound(cp_shard.hidden_states)  # [local_noisy_sound_tokens,sound_dim]
                preds_sound = cp_shard.gather(local_preds)  # [total_noisy_sound_tokens,sound_dim]
            preds_sound = self.unpack_sound_latents(
                preds_sound, sound.token_shapes, sound.noisy_frame_indexes
            )  # list of [C,T] per sample
            output_dict.update(preds_sound=preds_sound)

    def _multiview_sensor_mask_items(self, packed_seq: PackedSequence, **kwargs: Any) -> list[list[SensorMaskItem]]:
        """Describe each sample of ``packed_seq`` to the multiview mask (``_multiview_sensor_mask_items``).

        This is the override point, not another mask implementation. Robotics stream adapters
        bind multiple action blocks (trajectory and gripper) to their mount camera instead of
        treating block index as camera index. They call this default, then replace its items;
        calling the module function directly below would bypass that binding. Ordinary networks
        keep the module function's result. Both multiview backends consume the returned items.
        The interactive replay masks (the causal network's ``build_interactive_multiview_mask_items``)
        still build theirs from the module function. A pack whose action items are typed streams
        (``PackedSequence.action_stream_views``, e.g. CAM UVA's) has each stream bound to its mount
        camera here (``attention/action_stream_binding.py``).
        """
        sample_items = _multiview_sensor_mask_items(packed_seq, **kwargs)
        stream_views = getattr(packed_seq, "action_stream_views", None)
        if stream_views is None:
            return sample_items
        return bind_stream_items(
            packed_seq, sample_items, stream_views, action_pattern=kwargs.get("action_pattern", "legacy")
        )

    def _multiview_mask_is_replaced(self, packed_seq: PackedSequence) -> bool:
        """Whether a subclass builds this pack's multiview attention plan itself before any decoder layer runs.

        The batch checks below still run; only the base plan or mask is skipped.
        """
        del packed_seq
        return False

    def _prepare_pose_cape(
        self,
        packed_seq: PackedSequence,
        input_pack: SequencePack,
        attention_meta: SplitInfo,
    ) -> None:
        """Pose CaPE: a pack carrying per-sample camera start poses (``PackedSequence.camera_pose_sets``, set when
        ``camera_pose.method="rotary_cape"``) gets one pose per packed token as the attention's rotary CaPE payload, on
        every attention pathway (``dispatch_attention`` applies the payload before routing). Built once per forward
        on the global layout, like the AV payload; a pack without pose sets is left untouched (plain mRoPE)."""
        pose_sets = getattr(packed_seq, "camera_pose_sets", None)
        if pose_sets is None:
            return
        if attention_meta.rotary_cape_payload is not None:
            raise ValueError("A pack carries both AV rig geometry and per-sample camera poses: one CaPE source only")
        if self.head_dim != ROTARY_CAPE_HEAD_DIM:
            raise ValueError(
                f"pose rotary_cape uses the 31/55 frequency split and requires head_dim=128, got {self.head_dim}"
            )
        attention_meta.rotary_cape_payload = pose_cape_payload(
            camera_pose_per_token(packed_seq, pose_sets), input_pack
        )  # [UND,57], [GEN,57]

    def _defer_multiview_mask(self, packed_seq: PackedSequence) -> bool:
        """Whether a decoder pre-hook supplies the mask after layout and CaPE setup."""
        return False

    def _prepare_multiview_attention(
        self,
        packed_seq: PackedSequence,
        input_pack: SequencePack,
        attention_meta: SplitInfo,
    ) -> None:
        """Build global multiview metadata from the zero-width layout pack."""
        # Non-None exactly when multiview attention is enabled. The resolved backend rather than the
        # geometry, because what this gates is whether the stream is multiview-aware at all -- both
        # folds and mask are inside.
        if self.multiview_backend is None:
            return

        # No pathway check here: ``multiview_backend`` is non-None exactly when
        # ``joint_attn_implementation == "multiview"``, so the two cannot disagree.
        # natten_metadata_list is always None here (only the three-way packer builds it).
        if self.natten_parameter_list:
            raise ValueError("Multiview attention and NATTEN cannot be enabled together.")

        # Every pack of a multiview run takes multiview attention. Sensor-layout metadata says a
        # pack's samples are described item by item, including one-camera packs whose control
        # rules still need a plan; LiDAR and radar carry their own item counts even when
        # camera-view metadata is absent. Ordinary image/video/action/sound packs leave all
        # layout fields unset.
        has_sensor_layout = not (
            packed_seq.num_views_per_vision_item is None
            and packed_seq.num_lidar_items_per_sample is None
            and packed_seq.num_radar_items_per_sample is None
        )
        # Except a pack with no text at all, such as the caption-free unconditional pass of
        # ``skip_text_tokens_for_cfg``: its UND stream numbers no samples for the mask to key the GEN
        # rows against, and two-way attention is exactly what its single-view items would give.
        if not has_sensor_layout and "causal" not in packed_seq.attn_modes:
            return
        # A sample that brought no sensor layout of its own -- every sample of a pack without layout fields, or
        # the ones a layout pack's per-sample flags name, since the layout fields are pack-wide -- is described as
        # one single-view item spanning its GEN split, which attends as two-way attention does. The pack's other
        # samples keep their items, and every pack then takes the one layout path below.
        sample_has_sensor_layout = (
            packed_seq.sample_has_sensor_layout if has_sensor_layout else [False] * len(packed_seq.sample_lens)
        )
        if sample_has_sensor_layout is not None:
            packed_seq = _samples_without_layout_as_whole_items(packed_seq, sample_has_sensor_layout)

        # Sound comes from samples without layout, whose whole-sample items cover their sound tokens. The mask
        # cannot describe a sound stream beside a sample's sensor items: those carry a ``(frame, view)`` grid that
        # a sound latent has no place in.
        if packed_seq.sound is not None:
            raise ValueError(
                "Multiview attention does not support sound in samples with camera/LiDAR/radar layout metadata."
            )
        if packed_seq.action is not None and packed_seq.vision is None:
            raise ValueError("Multiview FlexAttention requires a vision generation stream for action controls.")
        if (
            self.config.multiview_attention_config.mask.action_pattern == "legacy"
            and packed_seq.action is not None
            and (packed_seq.lidar is not None or packed_seq.radar is not None)
        ):
            raise ValueError("Multiview FlexAttention does not support joint LiDAR/radar and action-control batches.")
        if packed_seq.vision is None and packed_seq.lidar is None and packed_seq.radar is None:
            raise ValueError("Multiview FlexAttention needs a vision or LiDAR or radar generation stream.")

        # Legacy masks require a single caption layout across the pack. Own-view and cross-view
        # masks also accept sample-level captions alongside other samples' per-view captions.
        reject_mixed_caption_layouts(
            packed_seq.text_caption_view_ids,
            allow_mixed_samples=self.config.multiview_attention_config.mask.action_pattern != "legacy",
        )

        geometry_mode = self.config.multiview_attention_config.geometry_position_encoding
        if geometry_mode == "rotary_cape" and packed_seq.action is not None:
            raise ValueError("AV rotary_cape supports RGB, LiDAR and radar; action geometry is not defined")
        mask_config = self.config.multiview_attention_config.mask
        radar_camera_rule = (
            mask_config.radar_visible_cameras is not None
            and packed_seq.radar is not None
            and packed_seq.vision is not None
        )
        sensor_mask_items = self._multiview_sensor_mask_items(
            packed_seq,
            lidar_attends_captions=mask_config.lidar_attends_captions,
            radar_attends_captions=mask_config.radar_attends_captions,
            cross_view_action=any(getattr(mask_config.cross_view, rule) for rule in CROSS_VIEW_ACTION_RULES),
            radar_camera_rule=radar_camera_rule,
            action_pattern=mask_config.action_pattern,
        )
        caption_mask_items = _multiview_caption_mask_items(packed_seq)
        # A pack without sensor layout has no sensor-to-rig poses: its single-view samples keep the
        # identity, which is the attention without the transform.
        if geometry_mode == "rotary_cape" and has_sensor_layout:
            if packed_seq.rotary_cape_poses_per_sample is None:
                raise ValueError("rotary_cape requires sensor-to-rig poses in the packed AV batch")
            attention_meta.rotary_cape_payload = build_av_cape_payload(
                packed_seq.rotary_cape_poses_per_sample,
                sensor_mask_items,
                packed_seq.text_caption_lens,
                packed_seq.text_caption_view_ids,
                und_len=int(input_pack["causal_seq"].shape[0]),
                gen_len=int(input_pack["full_only_seq"].shape[0]),
                device=input_pack["full_only_seq"].device,
            )
        if caption_mask_items is not None and not _pack_has_caption_layout(input_pack):
            # The mask narrows which captions a GEN token reads; the pack's caption offsets
            # are what keep the captions from attending each other. A pack carrying the
            # first without the second would train per-view captions that all see one
            # another, with nothing else to show for it -- so refuse rather than mask half
            # the layout. Reached only if the pack's metadata was built without its caption
            # layout (PackedSequence.prepare_sequence_pack_metadata passes it). Without that
            # layout the caption offsets are the per-sample causal offsets, one range per
            # sample, so they have exactly as many boundaries as those (pad segment included).
            raise ValueError(
                "This pack carries per-view captions but its sequence-pack metadata has no "
                "caption boundaries, so the captions would attend one another. Rebuild the "
                "metadata via PackedSequence.prepare_sequence_pack_metadata."
            )
        reject_samples_reading_no_caption(sensor_mask_items)
        if self._multiview_mask_is_replaced(packed_seq):
            # Interactive replay builds its own plan in the language-model pre-hook; a
            # bidirectional plan here would only cost time and device memory.
            return

        if self.multiview_backend == "maskless":
            # The maskless folds' plan, asked for only when this run resolved to them.
            # Decided here rather than in the attention path because the eligibility is a
            # property of the batch -- its samples, its items, its captions -- which the
            # packed tensors downstream no longer distinguish. A pack the folds cannot serve
            # raises rather than taking the mask.
            attention_meta.multiview_maskless = _multiview_maskless_geometry(
                packed_seq,
                sensor_mask_items=sensor_mask_items,
                caption_mask_items=caption_mask_items,
                gen_seq_len=int(input_pack["full_only_seq"].shape[0]),
                attention_scope=self.config.multiview_attention_config.mask.attention_scope,
                device=input_pack["full_only_seq"].device,
                cross_view=self.config.multiview_attention_config.mask.cross_view,
            )
            return

        if self._defer_multiview_mask(packed_seq):
            return
        # Every backend but "maskless" is a mask, and only a mask has a geometry, so the two
        # are non-None together -- see resolve_multiview_backend.
        assert self.flex_backend is not None
        full_only_seq, full_q_offsets = get_full_only_seq(input_pack)  # [N_gen,D], [B+1]
        causal_seq, causal_offsets = get_causal_seq(input_pack)  # [N_und,D], [B+1]
        # The mask is built here, outside the compiled and activation-checkpointed
        # decoder layers, because the build syncs with the host on a data-dependent
        # group count, which Dynamo cannot trace inside the checkpoint HOP. All
        # layers then share the one mask, which is all the attention path needs.
        #
        # GEN tokens are the queries and [UND | GEN] the keys, so the UND stream's
        # padded length and per-sample offsets come along: they are what labels a UND
        # key with its sample, which is the whole of the gen->und rule.
        metadata = build_multiview_flex_metadata(
            gen_seq_len=full_only_seq.shape[0],
            full_q_offsets=full_q_offsets,
            und_seq_len=causal_seq.shape[0],
            causal_offsets=causal_offsets,
            attention_scope=self.config.multiview_attention_config.mask.attention_scope,
            decomposed_temporal_window_seconds=(
                self.config.multiview_attention_config.mask.cross_view.temporal_window_bounds
            ),
            includes_first_frame=self.config.multiview_attention_config.mask.cross_view.attends_first_frame,
            sensor_mask_items=sensor_mask_items,
            caption_mask_items=caption_mask_items,
            radar_camera_visibility=self.radar_camera_visibility if radar_camera_rule else None,
            device=full_only_seq.device,
            sensor_attends_cross_view_action=mask_config.cross_view.sensor_attends_action,
            action_attends_cross_view_action=mask_config.cross_view.action_attends_action,
            action_attends_cross_view_sensor=mask_config.cross_view.action_attends_sensor,
            action_pattern=mask_config.action_pattern,
        )
        if self.multiview_backend == "flex_cudnn":
            endpoints = build_flex_cudnn_mask(metadata)  # [1,F,N_gen]
            # Ulysses restores the global sequence and shards heads, repeating KV
            # heads first when CP exceeds their count. UND KV has already been
            # expanded to the GEN tower's head count before entering this attention.
            # Shared parallelism validation restricts Flex backends to sequence-sharded Ulysses.
            cp_size = self.parallel_dims.cp_size if self.parallel_dims and self.parallel_dims.cp_enabled else 1
            local_kv_heads = self.num_gen_kv_heads * max(cp_size // self.num_gen_kv_heads, 1) // cp_size
            # The layout tensor already has the FSDP compute dtype.
            attention_meta.flex_cudnn_plan = create_flex_cudnn_plan(
                endpoints,
                kv_seq_len=metadata.seq_len,
                num_q_heads=self.num_heads // cp_size,
                num_kv_heads=local_kv_heads,
                head_dim=self.head_dim,
                dtype=full_only_seq.dtype,
            )
        else:
            attention_meta.flex_block_mask = build_block_mask(
                metadata, full_only_seq.device, self.flex_backend.block_size
            )
        # Carried with the mask because its kernels are only valid for the block size the
        # mask was built at; two_way_attention hands both to flex_attention, which
        # checks that agreement before running them.
        attention_meta.flex_backend = self.flex_backend

    def forward(
        self,
        packed_seq: PackedSequence,
        memory: MemoryState | None = None,
        video_temporal_causal: bool | None = None,
    ) -> dict:
        """
        Forward pass for Cosmos3VFMNetwork.

        Sequence-sharded CP projects generation outputs locally before gathering
        predictions, including during inference. Text prediction retains full hidden states.

        Args:
            packed_seq: PackedSequence containing all packed tensors and metadata.
                See PackedSequence dataclass for field details.
            memory: Optional MemoryState for persistent KV-cache memory
                (AR inference or rolling-KV-cache training).  Built by
                ``OmniMoTModel.build_memory_state()``.
            video_temporal_causal: Per-call attention-mode override; ``None``
                (default) uses the config-selected ``self.video_temporal_causal``.

        Returns:
            dict with keys:
                - "preds_vision": list[Tensor[C,T,H,W]], one per sample.
                - "preds_lidar": Velocity predictions for LiDAR tokens (if the LiDAR stream is configured).
                - "preds_radar": Velocity predictions for radar tokens (if the radar stream is configured).
                - "preds_action": Velocity predictions for action tokens (if action_gen).
                - "preds_sound": Velocity predictions for sound tokens (if sound_gen).
                - "last_hidden_state": Full transformer output, omitted when projecting CP-local tokens.
                - "lbl_metadata_*": Load balancing metadata.
                - "ce_preds": Cross-entropy predictions (if predict_text_tokens is True).
        """
        # Note: During inference with @torch.no_grad(), model may be in training mode
        # This is intentional for proper batch norm / dropout behavior
        # assert self.training, "Cosmos3VFMNetwork only supports training mode"

        assert packed_seq.attn_modes is not None
        assert packed_seq.split_lens is not None
        use_video_temporal_causal = (
            self.video_temporal_causal if video_temporal_causal is None else video_temporal_causal
        )

        # Get all generation sequence indexes for MoE routing
        # IMPORTANT: Include ALL latent tokens (video + action + sound), not just generation targets.
        # Condition tokens still need to be routed to diffusion experts; they are excluded from
        # LOSS computation, not from routing.
        all_gen_indexes = []
        if packed_seq.vision is not None:
            assert packed_seq.vision.token_shapes is not None
            assert isinstance(packed_seq.vision.sequence_indexes, torch.Tensor)
            all_gen_indexes.append(packed_seq.vision.sequence_indexes)
        if packed_seq.lidar is not None and isinstance(packed_seq.lidar.sequence_indexes, torch.Tensor):
            all_gen_indexes.append(packed_seq.lidar.sequence_indexes)
        if packed_seq.radar is not None and isinstance(packed_seq.radar.sequence_indexes, torch.Tensor):
            all_gen_indexes.append(packed_seq.radar.sequence_indexes)
        if packed_seq.action is not None and isinstance(packed_seq.action.sequence_indexes, torch.Tensor):
            all_gen_indexes.append(packed_seq.action.sequence_indexes)
        if packed_seq.sound is not None and isinstance(packed_seq.sound.sequence_indexes, torch.Tensor):
            all_gen_indexes.append(packed_seq.sound.sequence_indexes)
        vision_sequence_indexes = torch.cat(all_gen_indexes, dim=0) if all_gen_indexes else None  # [N_gen_tokens]

        # When temporal causal is enabled the buffer is [action_t0, vision_t0, action_t1, vision_t1, ...].
        # After torch.cat([vision_indexes, action_indexes]) the interleaved order is lost; sorting restores it.
        if self.video_temporal_causal:
            assert packed_seq.sound is None, "Sound generation is not supported with video_temporal_causal=True."
            if vision_sequence_indexes is not None:
                vision_sequence_indexes = vision_sequence_indexes.sort().values  # [N_gen_tokens]

        # ModalityData.token_shapes is arity-agnostic to cover action and sound as well, but the
        # temporal-causal metadata downstream reads these as (T, H, W); unpacking pins that here.
        vision_token_shapes: list[tuple[int, int, int]] | None = (
            [(t, h, w) for t, h, w in packed_seq.vision.token_shapes] if packed_seq.vision else None
        )

        # The packer is the single source of truth for the supertoken layout.
        # ``num_action_tokens_per_supertoken`` is stamped onto ``packed_seq`` by
        # ``pack_supertokens_temporal_causal`` (= tcf when actions are packed
        # inline, 0 otherwise) and read unchanged by the attention builder, the
        # NATTEN metadata generator, and the rolling KV-cache state — keeping
        # all downstream supertoken geometry automatically in sync with the pack.
        num_action_tokens_per_supertoken = packed_seq.num_action_tokens_per_supertoken

        replicated_attention_io_cp = (
            self.attention_io_layout == "replicated"
            and self.parallel_dims is not None
            and self.parallel_dims.cp_enabled
        )
        # ``sequence_sharded`` attention I/O shards the token sequence, so
        # packing must pad sequence lengths to the CP size and the input/output
        # sequence helpers need the CP mesh.  ``replicated`` attention I/O keeps
        # current-frame sequences replicated and uses the CP mesh later inside
        # attention to slice local heads, so the effective sequence-sharding
        # world size is 1 here.
        sequence_shard_parallel_dims = None if replicated_attention_io_cp else self.parallel_dims
        # Project sequence-sharded CP outputs locally in both training and inference.
        # Loss and unpatchify receive complete predictions with summed CP gradients.
        # Text prediction still consumes the full hidden sequence for its language head.
        project_locally = (
            sequence_shard_parallel_dims is not None
            and sequence_shard_parallel_dims.cp_enabled
            and not self.predict_text_tokens
        )
        sequence_shard_world_size = self.sequence_execution.sequence_shard_size
        prepared_sequence_pack_metadata = packed_seq.get_sequence_pack_metadata()

        # Only lengths, device and dtype are needed for global layout/attention planning.
        # Zero feature width reuses the packer's padding rules without allocating any
        # full-sequence hidden states. The FSDP root has already unsharded/cast these weights.
        layout_tokens = self.language_model.model.embed_tokens.weight.new_empty(
            (packed_seq.sequence_length, 0), requires_grad=torch.is_grad_enabled()
        )  # [N_total,0]
        input_pack, attention_meta, natten_metadata_list = self.build_packed_sequence(
            # The pack shape, not the pathway: "multiview" lays a pack down exactly as "two_way"
            # does, and the packer knows only the two shapes.
            packing_layout(self.config.joint_attn_implementation),
            packed_sequence=layout_tokens,
            attn_modes=packed_seq.attn_modes,
            split_lens=packed_seq.split_lens,
            sample_lens=packed_seq.sample_lens,
            packed_und_token_indexes=packed_seq.text_indexes,
            packed_gen_token_indexes=vision_sequence_indexes,
            num_heads=self.num_heads,
            is_image_batch=packed_seq.is_image_batch,
            head_dim=self.head_dim,
            num_layers=self.num_hidden_layers,
            token_shapes=packed_seq.vision.token_shapes if packed_seq.vision is not None else None,
            natten_parameter_list=self.natten_parameter_list,
            cp_world_size=sequence_shard_world_size,
            video_temporal_causal=use_video_temporal_causal,
            skip_natten_metadata=memory is not None and not memory.requires_natten_metadata(),
            vision_token_shapes=vision_token_shapes,
            action_token_shapes=packed_seq.action.token_shapes if packed_seq.action else None,
            num_action_tokens_per_supertoken=num_action_tokens_per_supertoken,
            null_action_supertokens=packed_seq.null_action_supertokens,
            pad_for_cuda_graphs=self.pad_for_cuda_graphs,
            full_seq_alignment=self.flex_backend.full_seq_alignment if self.flex_backend else 1,
            causal_seq_alignment=self.flex_backend.causal_seq_alignment if self.flex_backend else 1,
            prepared_metadata=prepared_sequence_pack_metadata,
            text_caption_lens=packed_seq.text_caption_lens,
        )
        # Global attention plans use the zero-width streams and their global metadata.
        self._prepare_multiview_attention(packed_seq, input_pack, attention_meta)
        self._prepare_pose_cape(packed_seq, input_pack, attention_meta)

        # ── Multi-control transfer: annotate SplitInfo with per-item ranges ──────
        # This block is entered for any pack carrying control_weights, single-control
        # included; ``_annotate_multi_control_ranges`` is what narrows it to packs with
        # more than one weight, and leaves the ranges unset otherwise.
        #
        # That distinction decides the routing, so it is not cosmetic. dispatch_attention
        # sends a pack to multi_control_two_way_attention iff control_stream_token_ranges
        # is set, and that path is maskless by construction. A single-control multiview
        # pack must therefore leave the ranges unset and fall through to
        # two_way_attention, which is the only path that applies the multiview flex mask.
        # Annotating it here would silently drop that mask.
        #
        # multi_control_two_way_attention runs N independent maskless SDPA passes,
        # one per control.  For each pass i, KV = [text | ctrl_i | noisy].
        # The final noisy output is the weighted sum of the N pass outputs:
        #   noisy_out = w_1 * noisy_out_1 + ... + w_N * noisy_out_N
        # All SDPA calls are maskless → Flash Attention always active.
        # In the plain dense case, N=1, w=1.0 matches two_way_attention; in a
        # multiview FlexAttention batch, single-control packs must stay unannotated
        # so two_way_attention applies the flex mask.
        #
        # CP compatibility: control_stream_token_ranges are gen-relative global
        # offsets computed here, before CP sharding.  Ulysses CP restores the full
        # sequence on every rank (via all-to-all) before calling dispatch_attention,
        # so the global ranges are valid indices inside multi_control_two_way_attention.
        if (
            isinstance(attention_meta, SplitInfo)
            and packed_seq.control_weights is not None
            and packed_seq.vision_item_split_lens
        ):
            n_gen = int(vision_sequence_indexes.shape[0]) if vision_sequence_indexes is not None else 0
            _annotate_multi_control_ranges(attention_meta, packed_seq, n_gen=n_gen)

        ownership = self.sequence_execution.prepare(input_pack, packed_seq.position_ids)
        # Ownership selection can have data-dependent lengths during training. Keep it
        # outside fullgraph-compiled encoders; inference uses fixed local rows for capture.
        text_shard = ownership.select(packed_seq.text_indexes)
        input_shards: dict[str, tuple[LocalInputShardPort, LocalInputShardPort]] = {}
        for name in ("vision", "lidar", "radar", "action", "sound"):
            modality = getattr(packed_seq, name)
            if modality is not None and modality.tokens is not None:
                input_shards[name] = (
                    ownership.select(modality.sequence_indexes),
                    ownership.select(modality.mse_loss_indexes),
                )
        packed_sequence, target_dtype = self._encode_text(
            packed_seq, text_shard, ownership.local_length
        )  # [L,hidden_size], dtype

        # Encode owned low-width inputs, including conditioning tokens, directly into
        # the local padded buffer. Raw latents and integer layout metadata stay global.
        original_latent_shapes: List[Tuple[int, int, int]] | None = None
        original_latent_shapes_lidar: List[Tuple[int, int, int]] | None = None
        original_latent_shapes_radar: List[Tuple[int, int, int]] | None = None
        if self.config.vision_gen and "vision" in input_shards:
            original_latent_shapes = self._encode_vision(
                packed_seq, packed_sequence, target_dtype, *input_shards["vision"]
            )
        if self.lidar_gen and "lidar" in input_shards:
            original_latent_shapes_lidar = self._encode_lidar(
                packed_seq, packed_sequence, target_dtype, *input_shards["lidar"]
            )
        if self.radar_gen and "radar" in input_shards:
            original_latent_shapes_radar = self._encode_radar(
                packed_seq, packed_sequence, target_dtype, *input_shards["radar"]
            )
        if self.config.action_gen and "action" in input_shards:
            self._encode_action(packed_seq, packed_sequence, target_dtype, *input_shards["action"])
        if self.config.sound_gen and "sound" in input_shards:
            self._encode_sound(packed_seq, packed_sequence, target_dtype, *input_shards["sound"])
        input_pack = ownership.pack(packed_sequence)
        if self.text_value_scale_moe_gen is not None:
            if memory is not None and not isinstance(memory, InferenceTextKVMemoryState):
                raise ValueError("Text value scaling supports joint attention and inference text K/V reuse only")
            input_pack["gen_text_value_scales"] = self.text_value_scale_moe_gen()
        # The independent local streams now own their storage; release the assembly buffer.
        del packed_sequence
        packed_position_ids = ownership.position_ids  # [L] or [3,L] for CP; [N] or [3,N] otherwise

        packed_outputs, lbl_metadata = self.language_model(
            input_pack,
            attention_mask=attention_meta,
            position_ids=packed_position_ids,
            natten_metadata_list=natten_metadata_list,
            memory=memory,
        )
        cp_output: ContextParallelOutputPort | None = None
        prediction_shards: dict[str, LocalPredictionShardPort] = {}
        if project_locally:
            assert sequence_shard_parallel_dims is not None
            cp_output = self.sequence_execution.localize(packed_outputs)
            last_hidden_state = cp_output.hidden_states  # [N_local,hidden_size]
            # Training compacts token ownership outside the fullgraph-compiled decoders:
            # nonzero has a data-dependent length. Inference uses fixed local shards
            # so whole-forward CUDA graphs can capture the projections and gathering.
            # The decoders keep the input pack's local layout, so the ownership already
            # computed for the loss indexes before the decoders is reused here rather
            # than recomputed with a nonzero that would wait for the whole forward.
            if cp_output.hidden_states.shape[0] != ownership.local_length:
                raise RuntimeError(
                    f"CP output has {cp_output.hidden_states.shape[0]} local rows, "
                    f"but its input pack had {ownership.local_length}."
                )
            for name in ("vision", "lidar", "radar", "action", "sound"):
                modality = getattr(packed_seq, name)
                if has_noisy_tokens(modality):
                    loss_index_shard = input_shards[name][1] if name in input_shards else None
                    prediction_shards[name] = cp_output.select(modality.mse_loss_indexes, input_shard=loss_index_shard)
        else:
            last_hidden_state = self.sequence_execution.restore(packed_outputs=packed_outputs)  # [N_total,hidden_size]
        output_dict = dict()

        # decode vision tokens
        if self.config.vision_gen:
            self._decode_vision(
                packed_seq,
                last_hidden_state,
                output_dict,
                original_latent_shapes,
                cp_shard=prediction_shards.get("vision"),
            )

        # decode lidar tokens
        if self.lidar_gen:
            self._decode_lidar(
                packed_seq,
                last_hidden_state,
                output_dict,
                original_latent_shapes_lidar,
                cp_shard=prediction_shards.get("lidar"),
            )

        # decode radar tokens
        if self.radar_gen:
            self._decode_radar(
                packed_seq,
                last_hidden_state,
                output_dict,
                original_latent_shapes_radar,
                cp_shard=prediction_shards.get("radar"),
            )

        # decode action tokens
        if self.config.action_gen:
            self._decode_action(packed_seq, last_hidden_state, output_dict, cp_shard=prediction_shards.get("action"))

        # decode sound tokens
        if self.config.sound_gen:
            self._decode_sound(packed_seq, last_hidden_state, output_dict, cp_shard=prediction_shards.get("sound"))

        # Flow-matching training and inference consume only predictions. Keep the full
        # hidden-state return contract for callers using the ordinary gather path.
        if cp_output is None:
            output_dict.update(last_hidden_state=last_hidden_state)
        for lbl_metadata_key, lbl_metadata_value in lbl_metadata.items():
            output_dict.update({f"lbl_metadata_{lbl_metadata_key}": lbl_metadata_value})
        if self.predict_text_tokens:
            packed_ce_preds = self.language_model.lm_head(
                last_hidden_state[packed_seq.ce_loss_indexes]
            )  # [N_ce_tokens,vocab_size]
            output_dict["ce_preds"] = packed_ce_preds

        return output_dict

    @torch.no_grad()
    def warm_start_post_attention_norm(
        self,
        target_layer: int,
        neighbor_layers: Sequence[int],
    ) -> None:
        """Reinitialize ``target_layer``'s gen post-attention RMSNorm weight from fp32-averaged ``neighbor_layers``."""
        resolved_target = int(target_layer)
        resolved_neighbors = tuple(int(layer) for layer in neighbor_layers)
        if not resolved_neighbors:
            raise ValueError("neighbor_layers must not be empty")
        if resolved_target in resolved_neighbors:
            raise ValueError(
                f"target_layer {resolved_target} must not appear in neighbor_layers {list(resolved_neighbors)}"
            )
        layers = self.language_model.model.layers
        target_weight = _post_attention_norm_weight(layers[resolved_target])  # [C]
        target_local: torch.Tensor = get_local_tensor_if_DTensor(target_weight)  # [C_local]
        neighbor_locals: list[torch.Tensor] = []
        for idx in resolved_neighbors:
            weight = _post_attention_norm_weight(layers[idx])  # [C]
            if isinstance(target_weight, DTensor):
                if not isinstance(weight, DTensor) or (
                    weight.device_mesh != target_weight.device_mesh or weight.placements != target_weight.placements
                ):
                    raise ValueError(f"Layer {idx} norm sharding does not match layer {resolved_target}")
            elif isinstance(weight, DTensor) or weight.shape != target_weight.shape:
                raise ValueError(f"Layer {idx} norm shape/type does not match layer {resolved_target}")
            neighbor_local: torch.Tensor = get_local_tensor_if_DTensor(weight)  # [C_local]
            neighbor_locals.append(neighbor_local.detach().float())  # [C_local]
        averaged_local = (
            torch.stack(neighbor_locals, dim=0)  # [K,C_local]
            .mean(dim=0)  # [C_local]
            .to(device=target_local.device, dtype=target_local.dtype)  # [C_local]
        )
        target_local.copy_(averaged_local)

    def freeze_post_attention_norm(self, target_layer: int) -> bool:
        """Freeze ``target_layer``'s gen post-attention RMSNorm weight and return whether it was trainable."""
        target_weight = _post_attention_norm_weight(self.language_model.model.layers[int(target_layer)])  # [C]
        was_trainable = target_weight.requires_grad
        target_weight.requires_grad_(False)
        target_weight.grad = None
        return was_trainable

    @torch.no_grad()
    def reinit_moe_gen_gate(
        self,
        target_layer: int,
        *,
        std: float = 0.001,
        seed: int = 0,
    ) -> bool:
        """Reinitialize ``target_layer``'s gen MoE router gate (and zero ``expert_bias`` if present)."""
        gate_init_std = float(std)
        if gate_init_std <= 0.0:
            raise ValueError(f"std must be positive, got {std}")
        gate_weight, expert_bias = _moe_gate_weight_and_bias(
            self.language_model.model.layers[int(target_layer)]
        )  # ([E,C], [E] | None)
        gate_local: torch.Tensor = get_local_tensor_if_DTensor(gate_weight)  # [E_local,C_local]
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        full_gate = (
            torch.randn(tuple(gate_weight.shape), generator=generator, dtype=torch.float32) * gate_init_std
        )  # [E,C]
        if isinstance(gate_weight, DTensor):
            mesh_device = torch.device(gate_weight.device_mesh.device_type)
            if mesh_device.type == "cuda":
                mesh_device = torch.device("cuda", torch.cuda.current_device())
            sharded_gate = distribute_tensor(
                full_gate.to(device=mesh_device, dtype=gate_local.dtype),  # [E,C]
                device_mesh=gate_weight.device_mesh,
                placements=gate_weight.placements,
            ).to_local()  # [E_local,C_local]
            gate_local.copy_(sharded_gate.to(device=gate_local.device, dtype=gate_local.dtype))  # [E_local,C_local]
        else:
            gate_local.copy_(full_gate.to(device=gate_local.device, dtype=gate_local.dtype))  # [E,C]
        if expert_bias is not None:
            bias_local: torch.Tensor = get_local_tensor_if_DTensor(expert_bias)  # [E_local]
            bias_local.zero_()
            return True
        return False


def _unwrap_layer(layer: torch.nn.Module) -> torch.nn.Module:
    while True:
        orig = getattr(layer, "_orig_mod", None)
        if isinstance(orig, torch.nn.Module):
            layer = orig
            continue
        wrapped = getattr(layer, "_checkpoint_wrapped_module", None)
        if isinstance(wrapped, torch.nn.Module):
            layer = wrapped
            continue
        return layer


def _post_attention_norm_weight(layer: torch.nn.Module) -> torch.nn.Parameter:  # returns [C]
    norm = getattr(_unwrap_layer(layer), "post_attention_layernorm_moe_gen")
    weight = getattr(norm, "weight")
    if not isinstance(weight, torch.nn.Parameter):
        raise TypeError(f"Expected Parameter at post_attention_layernorm_moe_gen.weight, got {type(weight)}")
    return weight  # [C]


def _moe_gate_weight_and_bias(
    layer: torch.nn.Module,
) -> tuple[torch.nn.Parameter, torch.Tensor | None]:  # returns ([E,C], [E] | None)
    mlp = _unwrap_layer(getattr(_unwrap_layer(layer), "mlp_moe_gen"))
    gate = _unwrap_layer(getattr(mlp, "gate"))
    weight = getattr(gate, "weight")
    if not isinstance(weight, torch.nn.Parameter):
        raise TypeError(f"Expected Parameter at mlp_moe_gen.gate.weight, got {type(weight)}")
    expert_bias = getattr(mlp, "expert_bias", None)
    if expert_bias is not None and not isinstance(expert_bias, torch.Tensor):
        raise TypeError(f"Expected Tensor or None at mlp_moe_gen.expert_bias, got {type(expert_bias)}")
    return weight, expert_bias  # ([E,C], [E] | None)


def _annotate_multi_control_ranges(attention_meta: SplitInfo, packed_seq: PackedSequence, *, n_gen: int) -> None:
    """Populate multi-control attention ranges only for true multi-control packs."""
    if packed_seq.control_weights is None or not packed_seq.vision_item_split_lens:
        return
    has_multiple_controls = any(len(weights) > 1 for weights in packed_seq.control_weights)
    if not has_multiple_controls:
        return

    # Same hazard as the flex mask above, for the caption boundaries. Setting the ranges routes
    # the pack to multi_control_two_way_attention, which reads the per-sample causal offsets
    # (``get_causal_seq``) and never the per-caption ones, so every caption would attend every
    # other -- exactly what per-view captions exist to prevent, and it would raise nothing and
    # show no wrong-looking loss. Refuse here, where the routing is decided, rather than plumb
    # caption boundaries through a path no per-view experiment uses yet.
    if _multiview_caption_mask_items(packed_seq) is not None:
        raise ValueError(
            "This pack carries per-view captions and multiple control streams. Multi-control "
            "attention keys each caption against the whole causal split, so the captions would "
            "attend one another. Use a single control stream per sample, or turn off "
            "separate_view_text_tokenization."
        )

    # For multi-control, each sample must have N controls + 1 noisy item
    # (items 0..N-2 are controls, item N-1 is the noisy target).
    # Only batch_size=1 is supported; assert to catch misuse early.
    assert len(packed_seq.vision_item_split_lens) == 1, (
        f"Multi-control transfer requires batch_size=1, got {len(packed_seq.vision_item_split_lens)} samples."
    )
    item_lens = packed_seq.vision_item_split_lens[0]  # [L_ctrl0,L_ctrl1,...,L_noisy]
    weights = packed_seq.control_weights[0]  # [w_ctrl0,w_ctrl1,...]
    assert len(item_lens) > 1, (
        f"Multi-control requires at least 1 control + 1 noisy item; got vision_item_split_lens={item_lens}."
    )
    assert len(weights) == len(item_lens) - 1, (
        f"control_weights length ({len(weights)}) must equal number of control items ({len(item_lens) - 1})."
    )
    ctrl_ranges: list[tuple[int, int]] = []
    cursor = 0
    for lens in item_lens[:-1]:  # all but last = control streams
        ctrl_ranges.append((cursor, cursor + lens))
        cursor += lens
    noisy_range = (cursor, cursor + item_lens[-1])
    assert noisy_range[1] == n_gen, (
        f"vision_item_split_lens sums to {noisy_range[1]} gen tokens but packed tensor has "
        f"{n_gen}; packing inconsistency detected."
    )
    attention_meta.control_stream_token_ranges = ctrl_ranges
    attention_meta.noisy_token_range = noisy_range
    attention_meta.control_weights = weights


_MASKLESS_REFUSAL = "backend resolved to 'maskless', but this batch cannot be served by the decomposition: "
_MASKLESS_REFUSAL_TAIL = (
    " Backend selection is fixed for the run, so this batch cannot silently switch to a mask."
    " Pin a flex_* backend to use a mask, or keep this layout out of the batch."
)


def _multiview_maskless_geometry(
    packed_seq: PackedSequence,
    *,
    sensor_mask_items: Sequence[Sequence[SensorMaskItem]],
    caption_mask_items: Sequence[Sequence[CaptionMaskItem]] | None,
    gen_seq_len: int,
    attention_scope: str,
    device: torch.device,
    cross_view: CrossViewAttentionMaskConfig | None = None,
) -> MultiviewMasklessPlan:
    """The plan :func:`~...multiview_maskless_attention.multiview_maskless_gen_attention` folds this batch by.

    Called only after the run selects maskless attention. A batch the decomposition cannot
    serve raises rather than quietly switching backends per pack. Same-view and cross-view
    partitions are disjoint, so each allowed key contributes once. Training and inference are treated alike --
    the decomposition's backward is correct (see ``multiview_maskless_attention``), so grad
    mode is not one of the conditions below, and neither is the sample count: samples may differ
    in views, frames and resolution, and the plan carries the ragged case's index tensors.

    The shared item builder validates the stream layout before this function runs. The
    additional conditions below are properties of the *batch*: what the
    config rules out -- unsupported scopes or invalid window bounds -- is settled by config
    construction and ``maskless_unavailable_reason`` before a batch arrives, so none of it is re-checked
    here.

    * at most one sensor item per stream per sample, beside its control item, plus at most one
      camera-pose action control, and no sound. A camera item, a range item, a radar item, or
      one of each: a joint sample is served by quantising every stream's capture times onto the
      camera's frame grid, or comparing capture times directly when a temporal window is
      enabled. They need not share a frame index. A control item ahead of any of them is served
      too -- it joins its target's view groups, each of which stays one varlen segment, since a
      control query reaches its view's sensor tokens. A *third* item on one stream is an image-editing
      layout, which the shared ordinary-multiview validator rejects. An action control joins
      its camera's view groups the same way, so it needs exactly one camera item to target
      and no range or BEV stream beside it, which is what the mask requires of it too.
    * per-view captions are served, but only alongside the pack's per-caption boundaries: the
      gen->und pass then keys each *view's* GEN tokens against the caption written for that
      view -- and a range clip against every caption of its sample, since a sweep fuses the rig
      rather than covering one of its cameras. A pack carrying the captions without the
      boundaries is refused, since its captions would attend one another.
    Context parallelism needs no condition here. CP in this path is Ulysses, not ring:
    ``context_parallel_attention`` all-to-alls the sharded pack back to the whole sequence over a
    slice of the heads before calling into attention, and rebuilds its packs with
    ``is_sharded=False``. Every fold therefore addresses the same global token grid it does at
    CP=1, off the same global offsets, which is also why the mask is built on global lengths.

    Args:
        packed_seq: the batch, which is what carries the item and caption structure.
        sensor_mask_items: the same items the mask is described with, in the same order -- the
            packer's, its vision items then its LiDAR ones then its radar ones per sample, and
            its action control last. The shared item builder must validate the pack first.
            Taken rather than rebuilt, for the reason ``caption_mask_items`` is: what each item
            is to its sample's captions (:data:`CaptionAccess`) is one fact about the batch, and
            the two backends working it out separately is how the folds came to ignore
            ``lidar_attends_captions`` while the mask honoured it.
        caption_mask_items: the batch's caption layout, or ``None`` where every sample packs a
            single caption. Taken rather than recomputed: the caller derives it for the mask
            already, and the two paths describing the same layout differently is a way for them
            to disagree.
        gen_seq_len: the GEN stream's padded length, which the plan's partitions have to cover.
            The length rather than the pack it comes from: it is all this reads of the packed
            tensors, and the batch's structure -- its items, its captions -- comes from
            ``packed_seq``.
        attention_scope: the attention scope to use for the plan.
        device: where the plan's index tensors belong, i.e. where the batch will attend.
        cross_view: the mask's cross-view rules. Its ``temporal_window_bounds`` are relative to the
            query's capture time; (-N, 0) gives a past-only window. Own-view sensor keys are excluded
            from this pass. Same-view/caption attention stays intact. ``attends_first_frame`` also
            admits each sample's first frame on the other views for every query time, beside the
            window. Its action rules mark the camera-pose action control's per-view rows, timed on
            the action clock from video frame 1 where the packer lays the first action: as cross-view
            keys under ``sensor_attends_action``, and as queries under ``action_attends_action`` or
            ``action_attends_sensor``. ``None`` is the default config.

    Returns:
        The batch's plan. Asked only of a run that resolved to the folds, so there is no "did
        not ask" answer to give: a batch they cannot serve raises.

    Raises:
        ValueError: when this batch cannot be served by the folds.
    """
    cross_view = CrossViewAttentionMaskConfig() if cross_view is None else cross_view
    action_rules = any(getattr(cross_view, rule) for rule in CROSS_VIEW_ACTION_RULES)
    num_samples = len(packed_seq.sample_lens)
    vision, lidar, radar, action = packed_seq.vision, packed_seq.lidar, packed_seq.radar, packed_seq.action
    # Items per sample, per stream, in the order the packer lays a sample down: its vision items,
    # then its LiDAR ones, then its radar ones. ``None`` means one item of that stream per sample,
    # which is what the counts record for every batch that is not image-editing or transfer.
    # The shared item builder has already validated these counts before backend dispatch.
    vision_counts = (packed_seq.num_vision_items_per_sample or [1] * num_samples) if vision else [0] * num_samples
    # The shared validator already checked action targets and per-stream item counts.
    action_counts = (packed_seq.num_action_items_per_sample or [1] * num_samples) if action else [0] * num_samples

    views_per_vision_item = list(packed_seq.num_views_per_vision_item or [])
    if vision is not None and not views_per_vision_item:
        # One view per item, as _multiview_sensor_mask_items reads the same pack: only a
        # multiview dataset writes the counts, so a pack without them is single-camera by
        # construction -- a single-view stream mixed into a multiview recipe.
        views_per_vision_item = [1] * len(vision.token_shapes)
    # Retain the established camera/LiDAR/radar axes even when a stream is absent.
    # The shared mask items use global view offsets instead of sensor-axis IDs.
    axes_by_offset = {0: 0}
    lidar_offset = max(views_per_vision_item, default=0)
    if lidar is not None:
        axes_by_offset[lidar_offset] = 1
    if radar is not None:
        # Surround radar: each sensor slot is its own axis after the front's (2, 3, ...), as each is its own view.
        radar_offset = lidar_offset + (lidar is not None)
        num_radar_slots = 1 + max(packed_seq.radar_item_sensor_slots or [0])
        for slot in range(num_radar_slots):
            axes_by_offset[radar_offset + slot] = 2 + slot

    # The items follow the packed token order. Shared view offsets join controls/actions
    # to their camera and keep LiDAR/radar distinct. Map offsets onto the folds' opaque
    # view axes while retaining the existing camera/LiDAR/radar axis IDs.
    items = [item for sample_items in sensor_mask_items for item in sample_items]
    num_views = [item.num_views for item in items]
    token_shapes = [_mask_item_token_shape(item.token_shape) for item in items]
    rates = [item.seconds_per_frame for item in items]
    frame_timestamps = [item.frame_timestamps for item in items]
    items_per_sample = [len(sample_items) for sample_items in sensor_mask_items]
    is_control = [item.is_control for item in items]
    view_axis = [axes_by_offset[item.view_offset] for item in items]
    frame_offsets = [item.frame_offset for item in items]
    cross_view_key_only = [False] * len(items)
    cross_view_control_queries = [False] * len(items)
    if action_rules:
        # A camera-pose action control is last in its sample, as the packer lays it.
        item_start = action_cursor = 0
        for sample_items, action_count in zip(sensor_mask_items, action_counts):
            for index in range(item_start + len(sample_items) - action_count, item_start + len(sample_items)):
                assert packed_seq.action is not None
                if not (
                    packed_seq.action.seconds_per_frame_known
                    and packed_seq.action.seconds_per_frame_known[action_cursor]
                ):
                    raise ValueError(
                        f"{_MASKLESS_REFUSAL}the mask.cross_view action rules time action tokens by "
                        f"capture time, but action item {action_cursor} carries no action fps." + _MASKLESS_REFUSAL_TAIL
                    )
                cross_view_key_only[index] = cross_view.sensor_attends_action
                cross_view_control_queries[index] = cross_view.action_attends_action or cross_view.action_attends_sensor
                # Row r of a camera-pose action is the step into video frame r + 1: the multiview
                # dataset packs it with action_start_frame_offset=1. The offset only times its
                # cross-view tokens, so it stays 0 otherwise.
                frame_offsets[index] = 1
                action_cursor += 1
            item_start += len(sample_items)

    # Divisibility and condition-mask lengths were checked when the shared items
    # were constructed. Their caption access is also identical for both backends.
    # None keeps gen->und on its per-sample form for a single shared caption.
    caption_accesses = [item.caption_access for item in items]
    captions = (
        [
            list(zip(view_ids, lens))
            for view_ids, lens in zip(packed_seq.text_caption_view_ids, packed_seq.text_caption_lens)
        ]
        if caption_mask_items is not None
        else None
    )
    plan = build_multiview_maskless_plan(
        num_views,
        token_shapes,
        device=device,
        seconds_per_frame=rates,
        frame_offsets=frame_offsets,
        frame_timestamps=frame_timestamps,
        items_per_sample=items_per_sample,
        is_control=is_control,
        view_axis=view_axis,
        cross_view_key_only=cross_view_key_only,
        cross_view_control_queries=cross_view_control_queries,
        captions=captions,
        attention_scope=attention_scope,
        cross_view=cross_view,
        # The items' own account of themselves, which the mask is built from too. A
        # "no_captions" item's group takes an empty run of captions under the per-view layout
        # and leaves the gen->und pass under the sample-level one.
        caption_access=caption_accesses,
        # The stream's padded length, which only the built pack knows: the plan's partitions
        # cover the padding rather than stopping at the batch's real tokens, so that the folds
        # and the pack share one set of coordinates.
        padded_gen_tokens=gen_seq_len,
    )
    return plan


def _mask_item_token_shape(token_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return the token shape FlexAttention can describe for a packed modality item."""
    if len(token_shape) == 1:
        return (token_shape[0], 1, 1)
    if len(token_shape) == 3:
        return token_shape
    raise ValueError(f"Multiview FlexAttention cannot describe token_shape={token_shape}.")


def _pack_has_caption_layout(input_pack: SequencePack) -> bool:
    """Whether the pack's caption offsets subdivide its causal stream per caption.

    Built without a caption layout, the caption offsets are the per-sample causal offsets: one range
    per sample, so exactly as many boundaries as those (pad segment included). A per-view layout always
    has more, since every causal split it describes holds at least one caption.
    """
    caption_offsets = get_caption_seq_offsets(input_pack)
    if caption_offsets is None:
        return False
    return caption_offsets[0].shape[0] != input_pack["_causal_seq_offsets"].shape[0]


def _multiview_caption_mask_items(packed_seq: PackedSequence) -> list[list[CaptionMaskItem]] | None:
    """Describe each sample's captions to the multiview mask, or ``None`` for the usual layout.

    ``None`` whenever every sample packs a single caption, which is what a batch without
    ``separate_view_text_tokenization`` packs: the mask then labels every UND token as a
    sample-level caption and the gen->und pass stays unrestricted, exactly as before per-view
    captions existed.

    The two lists the packer records run in step by construction -- ``pack_text_tokens_per_view``
    appends to both -- so this pairs them positionally and lets the mask builder check the
    captions against the sample's actual camera views.

    Each sample uses one layout. In a mixed pack, a sample-level caption with view ID -1
    is shared by all cameras in that sample.
    """
    caption_lens = packed_seq.text_caption_lens
    caption_view_ids = packed_seq.text_caption_view_ids
    if not caption_lens or all(len(sample_lens) <= 1 for sample_lens in caption_lens):
        return None
    if len(caption_lens) != len(caption_view_ids):
        raise ValueError(
            f"The pack records {len(caption_lens)} samples of caption lengths but "
            f"{len(caption_view_ids)} of caption view ids."
        )
    return [
        [
            CaptionMaskItem(view_id=view_id, num_tokens=num_tokens)
            for view_id, num_tokens in zip(sample_views, sample_lens)
        ]
        for sample_views, sample_lens in zip(caption_view_ids, caption_lens)
    ]


def _item_attends_captions(modality: ModalityData, item_index: int, *, default: bool) -> bool:
    """Whether ``modality``'s item ``item_index`` reads its sample's captions: its own override, else ``default``.

    Data built by hand carries no overrides (an empty list) and reads as ``default``; a packed list must hold one entry
    per item, so a misaligned one is refused rather than silently read as the default.
    """
    overrides = getattr(modality, "attends_captions", None) or []
    if not overrides:
        return default
    if len(overrides) != len(modality.token_shapes):
        raise ValueError(
            f"attends_captions holds {len(overrides)} entries for {len(modality.token_shapes)} items; "
            "the packer writes one per item."
        )
    override = overrides[item_index]
    return default if override is None else override


def _action_frame_timestamps(action: Any, item: int, action_pattern: str) -> torch.Tensor | None:
    """The packed physical timestamps of action item ``item`` under A / B (``None`` under ``legacy``, which times action
    rows by frame index); A / B refuses an item packed without them."""
    if action_pattern == "legacy":
        return None
    timestamps = getattr(action, "frame_timestamps", None)
    if not timestamps or item >= len(timestamps) or timestamps[item] is None:
        raise ValueError(
            f"mask.action_pattern={action_pattern!r} times action tokens by their packed physical timestamps, but action "
            f"item {item} carries none"
        )
    return timestamps[item]  # [T_action_per_view]


def _multiview_sensor_mask_items(
    packed_seq: PackedSequence,
    *,
    lidar_attends_captions: bool = True,
    radar_attends_captions: bool = True,
    cross_view_action: bool = False,
    action_pattern: str = "legacy",
    radar_camera_rule: bool = False,
) -> list[list[SensorMaskItem]]:
    """Describe each sample to the multiview mask in packed generation order.

    A pack that records no per-camera view counts is read as one camera per item. Multiview
    datasets write those counts via ``enable_per_camera_vae_encoding``; ordinary Super
    streams leave them unset.

    The packer lays a sample out as vision items, LiDAR items, radar items, then action
    items, so walking the streams sample by sample reproduces the packed order the mask
    assumes.

    LiDAR items take a view offset past the cameras. A range clip is not one of the rig's
    views, and the offset is what keeps the rules that match on view from pairing a camera
    latent with the sweep that happens to share its frame index -- two different instants,
    since the streams run at different latent rates. A batch with no LiDAR, or a LiDAR-only
    batch, leaves every item on view 0, so its mask is bit-identical to the single-stream
    one. That same "not one of the cameras" reading is why LiDAR items are the ones marked
    ``caption_access="all_captions"``: no caption is written for their view, so they read every
    camera's instead. ``lidar_attends_captions=False`` makes that ``"no_captions"``, cutting them
    off from the text entirely: the gen->und pass drops for their tokens, leaving a sweep
    conditioned on the cameras and its own control stream alone. The camera items keep the
    default ``"camera"`` either way, which is also what says the per-view captions have to cover
    their views and not the sweep's.

    Radar items take a view offset past the LiDAR one, for the same reason LiDAR takes one past
    the cameras and one step further: a BEV clip is neither one of the rig's views nor the
    sweep, and the three sensors run at 30 fps, 10 Hz and 20 Hz, so two of them sharing a view
    id would have the view rules pair latents captured at different instants. They read the
    captions as a sweep does -- ``"all_captions"``, or ``"no_captions"`` under
    ``radar_attends_captions=False``.

    Vision, LiDAR and radar control items are marked per stream, not per sample: within each
    of those three streams, every item but the last is a control item conditioning the one
    that follows it, which is the same convention the packer uses when it forces those items
    fully clean
    (``packers.py``). Doing it per stream is what keeps a camera item's position from
    deciding whether a LiDAR item is control, and vice versa. A stream contributing a
    single item per sample -- every T2V/I2V/V2V batch, and either stream of a one-item-each
    joint pack -- marks nothing, so ``flex_mask``'s control rules stay unreachable.

    Action items are the exception: the dense action item is always a same-view control stream
    for the corresponding vision item, so it is marked ``is_control=True`` even when there is
    one action item per sample. Like every control item, it reaches its view at every frame,
    so no frame alignment between action steps and vision latents is needed here.

    A sample may own no action item while another in the same pack does, which is what a
    multiview stream looks like when only some of its rows ship camera-pose sidecars. The
    samples without one are described by their vision items alone, so their tokens are
    masked exactly as they are in an action-free pack; the packer's per-sample action
    counts are what says which sample each packed action item belongs to.

    Each item's ``seconds_per_frame`` comes from ``ModalityData.seconds_per_frame``, the real
    time between two of that item's latent frames (``sequence.py``'s ``_pack_grid_tokens``).
    Camera and LiDAR items disagree here even on a shared frame index, since the two sensors
    run at different rates -- what ``cross_view.temporal_window_bounds`` needs to compare the
    two streams by actual capture time rather than by frame index.

    ``cross_view_action`` -- set when any of the ``mask.cross_view`` action rules is -- marks each
    camera-pose action item
    ``SensorMaskItem.cross_view_action`` and starts it at frame 1: row ``r`` is the step into video
    frame ``r + 1``, as the multiview dataset packs it (``action_start_frame_offset=1``). Only the
    cross-view action rules read that offset, which is why it stays 0 otherwise. Those rules time
    the rows by capture time, so each marked item needs a known action fps.

    Under ``radar_camera_rule``, camera items in samples with radar carry their physical IDs in
    the selected view order. Radar items carry their physical slot regardless of packed order.
    """
    num_samples = len(packed_seq.sample_lens)
    vision = packed_seq.vision
    lidar = packed_seq.lidar
    radar = packed_seq.radar
    action = packed_seq.action
    # Before any of the pack is read: every stream combination this cannot describe is
    # rejected here, and the action stream's optional per-item lists come back resolved.
    action_metadata = validate_multiview_pack(packed_seq, semantic_actions=action_pattern != "legacy")
    action_counts = action_metadata.counts_per_sample
    views_per_action_item = action_metadata.views_per_item

    # None means every sample owns exactly one vision item (standard T2V/I2V);
    # multi-item samples (image editing, transfer) carry explicit counts. A
    # LiDAR-only pack has no vision items.
    if vision is None:
        vision_counts = [0] * num_samples
        views_per_vision_item: list[int] = []
    else:
        vision_counts = packed_seq.num_vision_items_per_sample or [1] * num_samples
        views_per_vision_item = list(packed_seq.num_views_per_vision_item or [])
        if not views_per_vision_item:
            # One view per item, for two populations that reach here for the same reason.
            # A pack carrying a second sensor cannot hold the counts: they are written by the
            # camera-major uint8 encode path, which neither a range clip nor a BEV clip takes.
            # A single-view stream does not hold them either, only a multiview dataset
            # writing them at all. Both are single-camera by construction, and one view per
            # item is the grid the mask needs -- the only thing it wants the counts for.
            views_per_vision_item = [1] * sum(vision_counts)

    lidar_counts = [0] * num_samples
    if lidar is not None:
        lidar_counts = packed_seq.num_lidar_items_per_sample or [1] * num_samples
    # Step past the widest camera item so no LiDAR item can land on a camera's view.
    lidar_view_offset = max(views_per_vision_item, default=0)

    radar_counts = [0] * num_samples
    if radar is not None:
        radar_counts = packed_seq.num_radar_items_per_sample or [1] * num_samples
    radar_controls, radar_slots = radar_item_groups(packed_seq, list(radar_counts)) if radar is not None else ([], [])
    # Every LiDAR item of a sample shares the one view above, so one more step clears the
    # stream entirely and leaves the three sensors pairwise disjoint on the view axis. A pack
    # without LiDAR takes no step for it, so a camera + radar pack numbers its radar exactly as
    # a camera + LiDAR pack numbers its sweeps, and a radar-only pack stays on view 0.
    radar_view_offset = lidar_view_offset + (1 if lidar is not None else 0)

    camera_ids = None
    if radar_camera_rule and radar is not None and vision is not None:
        if packed_seq.vision_view_ids is None:
            raise ValueError("mask.radar_visible_cameras requires physical vision_view_ids")
        camera_ids = packed_seq.vision_view_ids

    sensor_mask_items: list[list[SensorMaskItem]] = []
    vision_cursor = 0
    lidar_cursor = 0
    radar_cursor = 0
    action_cursor = 0
    for sample_idx in range(num_samples):
        sample_items: list[SensorMaskItem] = []
        num_vision = vision_counts[sample_idx]
        num_lidar = lidar_counts[sample_idx]
        num_radar = radar_counts[sample_idx]
        num_action = action_counts[sample_idx]
        if vision is not None:
            for item_in_stream in range(num_vision):
                sample_items.append(
                    SensorMaskItem(
                        token_shape=_mask_item_token_shape(vision.token_shapes[vision_cursor]),
                        condition_mask=vision.condition_mask[vision_cursor],
                        num_views=views_per_vision_item[vision_cursor],
                        view_offset=0,
                        is_control=item_in_stream < num_vision - 1,
                        seconds_per_frame=vision.seconds_per_frame[vision_cursor],
                        # One of the rig's cameras, which is what the captions are written for.
                        caption_access="camera",
                        camera_ids=camera_ids[vision_cursor] if camera_ids is not None and num_radar else None,
                    )
                )
                vision_cursor += 1
        if lidar is not None:
            for item_in_stream in range(num_lidar):
                sample_items.append(
                    SensorMaskItem(
                        token_shape=_mask_item_token_shape(lidar.token_shapes[lidar_cursor]),
                        condition_mask=lidar.condition_mask[lidar_cursor],
                        num_views=1,
                        view_offset=lidar_view_offset,
                        is_control=item_in_stream < num_lidar - 1,
                        seconds_per_frame=lidar.seconds_per_frame[lidar_cursor],
                        # A sweep is not one of the rig's cameras: it fuses the whole rig, so
                        # every camera's caption describes part of what it sees and it reads all
                        # of them -- or, cut off from the text, none.
                        caption_access="all_captions" if lidar_attends_captions else "no_captions",
                    )
                )
                lidar_cursor += 1
        if radar is not None:
            for _item_in_stream in range(num_radar):
                sample_items.append(
                    SensorMaskItem(
                        token_shape=_mask_item_token_shape(radar.token_shapes[radar_cursor]),
                        condition_mask=radar.condition_mask[radar_cursor],
                        num_views=1,
                        # Surround radar: one view per radar sensor (slot 0 = front, as before); its [map, radar] pair
                        # is one same-view group, and sensors meet only in the cross-view (time-window) pass.
                        view_offset=radar_view_offset + radar_slots[radar_cursor],
                        is_control=radar_controls[radar_cursor],
                        seconds_per_frame=radar.seconds_per_frame[radar_cursor],
                        # Scans placed at their measured times carry them; None is the regular grid.
                        frame_timestamps=(
                            radar.frame_timestamps[radar_cursor] if radar_cursor < len(radar.frame_timestamps) else None
                        ),
                        # A BEV clip is not one of the rig's cameras either: it covers the
                        # scene around the whole rig, so it reads every camera's caption --
                        # or, cut off from the text, none. A sample may override the model's
                        # rule for its own radar items (``SequencePlan.radar_attends_captions``).
                        caption_access=(
                            "all_captions"
                            if _item_attends_captions(radar, radar_cursor, default=radar_attends_captions)
                            else "no_captions"
                        ),
                        is_radar=True,
                        radar_sensor_slot=radar_slots[radar_cursor],
                    )
                )
                radar_cursor += 1
        if action is not None:
            for _item_in_stream in range(num_action):
                if (cross_view_action or action_pattern != "legacy") and not (
                    action.seconds_per_frame_known and action.seconds_per_frame_known[action_cursor]
                ):
                    raise ValueError(
                        "The mask.cross_view action rules time action tokens by capture time, "
                        f"but action item {action_cursor} carries no action fps."
                    )
                sample_items.append(
                    SensorMaskItem(
                        token_shape=_mask_item_token_shape(action.token_shapes[action_cursor]),
                        condition_mask=action.condition_mask[action_cursor],
                        num_views=views_per_action_item[action_cursor],
                        view_offset=0,
                        is_control=True,
                        seconds_per_frame=(
                            action.seconds_per_frame[action_cursor] if action.seconds_per_frame else 1.0
                        ),
                        # An action control conditions one camera, so it reads that camera's
                        # caption rather than the rig's -- the same access its target takes.
                        caption_access="camera",
                        frame_offset=1 if cross_view_action else 0,
                        cross_view_action=cross_view_action,
                        token_role="action" if action_pattern != "legacy" else "sensor",
                        frame_timestamps=_action_frame_timestamps(action, action_cursor, action_pattern),
                    )
                )
                action_cursor += 1
        sensor_mask_items.append(sample_items)
    return sensor_mask_items


def _generation_tokens_per_sample(packed_seq: PackedSequence) -> list[int]:
    """Each sample's GEN token count: the length of the one ``"full"`` split the packer closes it with.

    Read from the host-side layout lists the pack's GEN offsets are built from, so an item sized
    by it covers exactly the tokens the mask assigns to its sample -- end-of-generation tokens and
    any modality included. Splits past the last sample (a trailing pad segment) are not read.
    """
    split_lens, attn_modes = packed_seq.split_lens, packed_seq.attn_modes
    if len(split_lens) != len(attn_modes):
        raise ValueError(f"The pack records {len(split_lens)} split lengths but {len(attn_modes)} attention modes.")
    lengths: list[int] = []
    split = 0
    for sample_idx, sample_len in enumerate(packed_seq.sample_lens):
        consumed = 0
        full_splits: list[int] = []
        while consumed < sample_len and split < len(split_lens):
            if attn_modes[split] == "full":
                full_splits.append(int(split_lens[split]))
            consumed += int(split_lens[split])
            split += 1
        # A text-only sample closes with a zero-length "full" split, which the loop stops before
        # because its causal splits already fill it. Multiview attention describes every sample by
        # the tokens it generates -- layout packs already require a sensor item per sample -- so
        # such a sample is refused by name rather than misread as a malformed split layout.
        if not full_splits and split < len(split_lens) and attn_modes[split] == "full" and split_lens[split] == 0:
            raise ValueError(
                f"Sample {sample_idx} is text-only: it generates nothing, and multiview attention needs "
                "every sample of a pack to generate at least one token."
            )
        if consumed != sample_len or len(full_splits) != 1:
            raise ValueError(
                f"Sample {sample_idx} packs {len(full_splits)} GEN split(s) over {consumed} of its {sample_len} "
                "tokens; multiview attention describes a sample that has exactly one."
            )
        lengths.append(full_splits[0])
    return lengths


# The per-item lists of a ``ModalityData`` stream, one entry per item in packed order. Its other fields index the
# packed tokens rather than describing items.
_PER_ITEM_STREAM_FIELDS: tuple[str, ...] = (
    "token_shapes",
    "tokens",
    "condition_mask",
    "noisy_frame_indexes",
    "seconds_per_frame",
    "seconds_per_frame_known",
    "frame_timestamps",
    "attends_captions",
    "domain_id",
    "raw_action_dim",
    "action_valid_mask",
)


def _per_item_lists(stream: ModalityData) -> dict[str, list[Any]]:
    """The per-item lists ``stream`` populates; an empty or unset one is left out."""
    num_items = len(stream.token_shapes)
    lists: dict[str, list[Any]] = {}
    for name in _PER_ITEM_STREAM_FIELDS:
        values = getattr(stream, name, None)
        if not values:
            continue
        if len(values) != num_items:
            raise ValueError(f"The stream's {name} holds {len(values)} entries for its {num_items} items.")
        lists[name] = list(values)
    return lists


def _stream_with_items(template: ModalityData, lists: dict[str, list[Any]]) -> ModalityData:
    """A stream of ``template``'s class holding exactly the per-item ``lists``.

    Its token-index fields are left at their empty defaults: the rewritten pack describes items to the mask and the
    folds, and indexes no packed tokens.
    """
    defaults = {
        field.name: field.default_factory() if field.default_factory is not dataclasses.MISSING else field.default
        for field in dataclasses.fields(template)
        if field.init and (field.default_factory is not dataclasses.MISSING or field.default is not dataclasses.MISSING)
    }
    return dataclasses.replace(template, **(defaults | lists))


def _samples_without_layout_as_whole_items(
    packed_seq: PackedSequence, sample_has_sensor_layout: Sequence[bool]
) -> PackedSequence:
    """Rewrite a pack so each sample without sensor layout is one single-view vision item.

    Every sample of a pack without layout fields is such a sample. A layout pack's fields are pack-wide lists, so a
    sample that brought no layout of its own -- an ordinary image, video, reference-to-video, action or sound sample
    packed beside camera, LiDAR or radar samples -- would otherwise be described item by item as if it were a rig:
    its reference images read as transfer controls, more than two of them refused, its action read as a camera-pose
    control. Instead each such sample becomes one vision item of one
    view spanning its whole GEN split, its action and sound items dropped since that item covers their tokens. A
    single-view item attends as two-way attention does, whatever its neighbors carry. Samples with layout keep every
    item, in order, so the pack's validator, mask items and maskless plan read them exactly as before.

    The rewritten pack only describes the pack's items: its streams index no packed tokens.
    """
    num_samples = len(packed_seq.sample_lens)
    if len(sample_has_sensor_layout) != num_samples:
        raise ValueError(
            f"The pack marks sensor layout for {len(sample_has_sensor_layout)} samples but packs {num_samples}."
        )
    if all(sample_has_sensor_layout):
        return packed_seq

    def per_sample_counts(stream: ModalityData | None, counts: list[int] | None) -> list[int]:
        if stream is None:
            return [0] * num_samples
        return list(counts) if counts is not None else [1] * num_samples

    vision_counts = per_sample_counts(packed_seq.vision, packed_seq.num_vision_items_per_sample)
    lidar_counts = per_sample_counts(packed_seq.lidar, packed_seq.num_lidar_items_per_sample)
    radar_counts = per_sample_counts(packed_seq.radar, packed_seq.num_radar_items_per_sample)
    action_counts = per_sample_counts(packed_seq.action, packed_seq.num_action_items_per_sample)
    for sample_idx, has_layout in enumerate(sample_has_sensor_layout):
        if not has_layout and (lidar_counts[sample_idx] or radar_counts[sample_idx]):
            raise ValueError(
                f"Sample {sample_idx} is marked as carrying no sensor layout but owns LiDAR or radar items."
            )
    generation_tokens = _generation_tokens_per_sample(packed_seq)

    # Vision: a sample with layout keeps its items; one without becomes a single item spanning its GEN split.
    template = next(
        stream
        for stream in (packed_seq.vision, packed_seq.lidar, packed_seq.radar, packed_seq.action, packed_seq.sound)
        if stream is not None
    )
    old_vision = _per_item_lists(packed_seq.vision) if packed_seq.vision is not None else {}
    vision: dict[str, list[Any]] = {
        name: [] for name in (old_vision or ("token_shapes", "condition_mask", "seconds_per_frame"))
    }
    side_lists: dict[str, list[Any] | None] = {
        "num_views_per_vision_item": packed_seq.num_views_per_vision_item,
        "vision_view_ids": packed_seq.vision_view_ids,
        "vision_is_image": packed_seq.vision_is_image,
    }
    new_side_lists: dict[str, list[Any] | None] = {
        name: ([] if values is not None else None) for name, values in side_lists.items()
    }
    num_vision_items: list[int] = []
    item_start = 0
    for sample_idx, has_layout in enumerate(sample_has_sensor_layout):
        items = range(item_start, item_start + vision_counts[sample_idx])
        item_start = items.stop
        if has_layout:
            num_vision_items.append(len(items))
            for name, values in vision.items():
                values.extend(old_vision[name][index] for index in items)
            for name, values in new_side_lists.items():
                source = side_lists[name]
                if values is not None and source is not None:
                    values.extend(source[index] for index in items)
            continue
        num_vision_items.append(1)
        # One clock for the item: its sample's target, the last vision item, when it has one.
        last = items.stop - 1 if items else None
        synthetic: dict[str, Any] = {
            "token_shapes": (1, generation_tokens[sample_idx], 1),
            "tokens": torch.zeros(0),  # [0]
            "condition_mask": torch.zeros(1),  # [1]
            "noisy_frame_indexes": torch.zeros(1, dtype=torch.long),  # [1]
            "seconds_per_frame": old_vision["seconds_per_frame"][last]
            if last is not None and "seconds_per_frame" in old_vision
            else 1.0,
            "seconds_per_frame_known": old_vision["seconds_per_frame_known"][last]
            if last is not None and "seconds_per_frame_known" in old_vision
            else True,
            "frame_timestamps": None,
            "attends_captions": None,
        }
        for name, values in vision.items():
            if name not in synthetic:
                raise ValueError(f"A vision stream carrying {name} cannot describe a sample without sensor layout.")
            values.append(synthetic[name])
        image_flags = side_lists["vision_is_image"]
        side_synthetic: dict[str, Any] = {
            "num_views_per_vision_item": 1,
            "vision_view_ids": torch.tensor([-1]),  # [1]: not a rig camera
            "vision_is_image": bool(items) and image_flags is not None and all(image_flags[index] for index in items),
        }
        for name, values in new_side_lists.items():
            if values is not None:
                values.append(side_synthetic[name])

    # Action and sound: only samples with layout keep theirs; the other samples' tokens are in their vision item.
    action_owners = [sample for sample, count in enumerate(action_counts) for _ in range(count)]
    kept_actions = [index for index, sample in enumerate(action_owners) if sample_has_sensor_layout[sample]]
    action = None
    if packed_seq.action is not None and kept_actions:
        old_action = _per_item_lists(packed_seq.action)
        action = _stream_with_items(
            packed_seq.action, {name: [values[index] for index in kept_actions] for name, values in old_action.items()}
        )
    sound = None
    sound_owners = packed_seq.modality_sample_ids.get("sound")
    if packed_seq.sound is not None:
        if sound_owners is None or len(sound_owners) != len(packed_seq.sound.token_shapes):
            raise ValueError("A sound stream beside samples without sensor layout needs each sound item's sample id.")
        kept_sounds = [index for index, sample in enumerate(sound_owners) if sample_has_sensor_layout[sample]]
        if kept_sounds:
            old_sound = _per_item_lists(packed_seq.sound)
            sound = _stream_with_items(
                packed_seq.sound,
                {name: [values[index] for index in kept_sounds] for name, values in old_sound.items()},
            )
            sound_owners = [sound_owners[index] for index in kept_sounds]
        else:
            sound_owners = []

    modality_sample_ids = dict(packed_seq.modality_sample_ids)
    modality_sample_ids["vision"] = [sample for sample, count in enumerate(num_vision_items) for _ in range(count)]
    if "action" in modality_sample_ids:
        modality_sample_ids["action"] = [action_owners[index] for index in kept_actions]
    if sound_owners is not None:
        modality_sample_ids["sound"] = sound_owners
    return dataclasses.replace(
        packed_seq,
        vision=_stream_with_items(template, vision),
        num_vision_items_per_sample=num_vision_items,
        **new_side_lists,
        action_stream_views=(
            [
                views if keep else ()
                for views, keep in zip(packed_seq.action_stream_views, sample_has_sensor_layout, strict=True)
            ]
            if packed_seq.action_stream_views is not None
            else None
        ),
        action=action,
        num_action_items_per_sample=(
            [count if has_layout else 0 for count, has_layout in zip(action_counts, sample_has_sensor_layout)]
            if action is not None
            else None
        ),
        num_views_per_action_item=(
            [packed_seq.num_views_per_action_item[index] for index in kept_actions]
            if action is not None and packed_seq.num_views_per_action_item is not None
            else None
        ),
        sound=sound,
        modality_sample_ids=modality_sample_ids,
        sample_has_sensor_layout=None,
    )


def radar_sensor_token_embeddings(
    token_shapes: list[tuple[int, ...]] | None,
    sensor_slots: list[int] | None,
    embedding: nn.Embedding,
    token_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Surround radar: each radar token's sensor-slot row, ``[N,hidden_size]`` (all tokens, or ``token_rows`` of them).

    ``sensor_slots`` is ``PackedSequence.radar_item_sensor_slots`` (one slot per radar item, packing order). A pack
    whose samples do not group radar per sensor (None) is the front alone: slot 0 on every item.
    """
    shapes = list(token_shapes or [])
    slots = [0] * len(shapes) if sensor_slots is None else list(sensor_slots)
    if len(slots) != len(shapes):
        raise ValueError(f"{len(slots)} radar sensor slots for {len(shapes)} radar items")
    if slots and (min(slots) < 0 or max(slots) >= embedding.num_embeddings):
        raise ValueError(
            f"radar sensor slots {sorted(set(slots))} outside the embedding's {embedding.num_embeddings} rows"
        )
    device = embedding.weight.device
    per_item = torch.tensor([math.prod(shape) for shape in shapes], device=device, dtype=torch.long)  # [N_items]
    token_slots = torch.repeat_interleave(torch.tensor(slots, device=device, dtype=torch.long), per_item)  # [N]
    if token_rows is not None:
        token_slots = token_slots.index_select(0, token_rows.to(device=device))  # [N_local]
    return embedding(token_slots)  # [N_local,hidden_size]


def add_view_embeddings(
    tokens: torch.Tensor,  # [N,D]
    token_shapes: list[tuple[int, int, int]],
    view_ids: list[torch.Tensor],  # one [V] tensor per item
    embedding: torch.nn.Embedding,
    *,
    token_rows: torch.Tensor | None = None,  # [N_local], indexes into the full camera-major stream
) -> torch.Tensor:  # [N,D]
    """Add camera-major offsets in place to an exclusively owned, freshly projected token buffer.

    Return the same buffer. During training it must be a non-leaf tensor, as produced
    by the caller's projection, and no consumer may need its pre-offset values.
    """
    token_count = sum(math.prod(shape) for shape in token_shapes)
    selected_count = token_count if token_rows is None else token_rows.numel()
    if selected_count != tokens.shape[0]:
        raise ValueError("Camera-major token selection must match the projected token count")
    token_start = 0
    packed_ids: list[torch.Tensor] = []
    for shape, ids in zip(token_shapes, view_ids, strict=True):
        count = math.prod(shape)
        if shape[0] % ids.numel() != 0:
            raise ValueError("Camera-major temporal extent must be divisible by the number of view IDs")
        if token_rows is not None:
            packed_ids.append(ids.repeat_interleave(count // ids.numel()))  # [N_item]
        else:
            # Non-rig videos contribute no offset or embedding gradient. Clamp only
            # for the lookup; never interpret the sentinel as the LiDAR/last row.
            per_view = embedding(ids.clamp_min(0)) * (ids >= 0).unsqueeze(-1)  # [V,D]
            # CP1/replicated callers own the entire camera-major stream. Broadcast
            # the small table without materializing a full [N,D] offset buffer.
            per_view = per_view.to(tokens.dtype)  # [V,D]
            item_tokens = tokens.narrow(0, token_start, count)  # [N_item,D]
            item_tokens.view(ids.numel(), count // ids.numel(), tokens.shape[1]).add_(
                per_view.unsqueeze(1)
            )  # [V,N_per_view,D]
        token_start += count
    if token_rows is not None:
        ids = torch.cat(packed_ids).index_select(0, token_rows)  # [N_local]
        offsets = embedding(ids.clamp_min(0)).to(tokens.dtype)  # [N_local,D]
        offsets = offsets * (ids >= 0).unsqueeze(-1)  # [N_local,D]
        # The projection buffer is exclusively owned, so adding local offsets in
        # place preserves its lifetime and avoids another hidden-state copy.
        tokens.add_(offsets)  # [N_local,D]
    return tokens  # [N,D] or [N_local,D]
