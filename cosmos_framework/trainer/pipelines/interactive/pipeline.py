# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Interactive causal MoT pipeline: the causal network, attention dispatch and packing on the shared MoT pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from cosmos_framework.data.sequence_packing.generator.packers import mark_modality_as_clean_condition
from cosmos_framework.data.sequence_packing.interactive.packers import (
    pack_input_sequence_autoregressive,
)
from cosmos_framework.runtime.manifests.interactive.mot import (
    MultiviewARMemoryState,
    MultiviewTransferARCurrentRole,
    MultiviewTransferARKVCache,
    MultiviewTransferARMemoryLayout,
    MultiviewTransferARReplayContext,
    MultiviewTransferARSession,
    build_multiview_transfer_ar_memory_layout,
)
from cosmos_framework.trainer.pipelines.interactive.ar_layout import _ARBranch

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.interactive.self_forcing_ar_backend import (
        MultiviewTransferARBackend,
    )
import contextlib
import copy
from typing import Any

import attrs
import torch
from loguru import logger as log
from omegaconf import OmegaConf
from typing_extensions import override

import cosmos_framework.runtime.manifests.interactive.mot as interactive_mot_manifest
from cosmos_framework.checkpoint.formats.model_construction import (
    is_architecture_only_model_construction,
)
from cosmos_framework.configs.base.defaults.interactive_replay_attention import (
    TEACHER_FORCING_KV_IMPLEMENTATIONS,
    TeacherForcingKVImplementation,
    TeacherForcingReplayPolicyConfig,
    canonical_teacher_forcing_kv_implementation,
    upgrade_saved_replay_policy,
)
from cosmos_framework.contracts.inference import InferencePipelineConstruction
from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
from cosmos_framework.data.generator.causal.batch_ops import ARActionBatchOps
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.data.sequence_packing.generator.packers import make_teacher_forcing_clean_pack
from cosmos_framework.data.sequence_packing.interactive.packers import (
    pack_input_sequence_autoregressive_batch,
)
from cosmos_framework.model.mot.causal.cudnn_replay import (
    require_replay_cross_view_supported,
    resolve_replay_backend,
)
from cosmos_framework.model.mot.causal.flex_attention import (
    build_teacher_forcing_clean_target_token_indexes,
)
from cosmos_framework.model.mot.causal.kv_cache import TeacherForcingMemoryState
from cosmos_framework.model.mot.causal.multiview_ar import JointARCache
from cosmos_framework.model.mot.causal.network import build_interactive_multiview_mask_items
from cosmos_framework.runtime.manifests.interactive.mot import DualKVCache
from cosmos_framework.runtime.transforms.nvfp4 import resolve_legacy_nvfp4_mode
from cosmos_framework.trainer.pipelines.interactive.config import OmniMoTCausalModelConfig
from cosmos_framework.trainer.pipelines.interactive.executor import _get_context_parallel_num_kv_heads
from cosmos_framework.trainer.pipelines.mot.config import MoTExecutorConfig
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

_TEACHER_FORCING_REPLAY_STRATEGIES: tuple[str, ...] = ("teacher_forcing", "teacher_forcing_dcm")


def _resolve_teacher_forcing_replay_policy(
    value: Any, *, implementation: str = "multiview_flex_kv"
) -> TeacherForcingReplayPolicyConfig:
    """Canonicalize LazyConfig policy values and revalidate all policy invariants."""
    if OmegaConf.is_config(value):
        # ``to_object`` preserves an unstructured exported mapping as another
        # DictConfig.  Convert to plain containers so public checkpoints take
        # the same typed-construction path as in-process LazyConfig values.
        value = OmegaConf.to_container(value, resolve=True)
    if isinstance(value, dict):
        # Drop lazy-config serializer metadata before construction. A config that has been
        # round-tripped through an exported checkpoint carries a "_type" marker alongside
        # the real fields, and attrs rejects it as an unexpected keyword. In-process
        # construction never sees the marker, so this only failed when loading from an
        # export -- which is every public run of a causal model.
        # Removed keys (deduplicate_cross_view) are dropped the same way.
        value = TeacherForcingReplayPolicyConfig(**upgrade_saved_replay_policy(value, implementation=implementation))
    if not isinstance(value, TeacherForcingReplayPolicyConfig):
        raise TypeError(
            "teacher_forcing_replay_policy must resolve to a TeacherForcingReplayPolicyConfig, "
            f"got {type(value).__name__}."
        )
    attrs.validate(value)
    value.validate()
    return value


def _resolve_teacher_forcing_kv_implementation(value: Any) -> TeacherForcingKVImplementation:
    """Validate the public replay selector after LazyConfig resolution; a former name maps to its replacement."""
    value = canonical_teacher_forcing_kv_implementation(value)
    supported_implementations = TEACHER_FORCING_KV_IMPLEMENTATIONS
    if value not in supported_implementations:
        raise ValueError(
            f"teacher_forcing_kv_implementation must be one of {supported_implementations}, got {value!r}."
        )
    return value


def _validate_teacher_forcing_kv_strategy(
    implementation: TeacherForcingKVImplementation,
    causal_training_strategy: str,
) -> None:
    """Reject selectors that cannot be honored by the configured training strategy."""
    if (
        implementation != "singleview_threeway_kv"
        and causal_training_strategy not in _TEACHER_FORCING_REPLAY_STRATEGIES
    ):
        raise ValueError(
            f"teacher_forcing_kv_implementation={implementation!r} requires causal_training_strategy "
            f"to be one of {_TEACHER_FORCING_REPLAY_STRATEGIES}, got {causal_training_strategy!r}."
        )


class _CausalPipelineHookNames(MoTPipeline):
    """Legacy hook name of the shared packer for the moved Interactive override (logic-free delegate).

    RF-024 renamed ``OmniMoTModel._pack_input_sequence`` to the public ``MoTPipeline.pack_input_sequence``. The
    Interactive override keeps its source body, including ``super()._pack_input_sequence``; this base forwards that
    call to the shared implementation.
    """

    def _pack_input_sequence(self, *args: Any, **kwargs: Any) -> PackedSequence:
        return MoTPipeline.pack_input_sequence(self, *args, **kwargs)


class InteractiveMoTPipeline(_CausalPipelineHookNames):
    """Mixture of Transformers model with causal (AR) generation capabilities.

    Extends ``OmniMoTModel`` with autoregressive video generation and
    teacher-forcing training backends. Non-causal (base) training and
    inference are inherited unchanged from the parent.
    """

    config: OmniMoTCausalModelConfig
    ar_use_text_cache: bool = False
    # Set while a bidirectional MoBA step or dense MoBA inference runs. Read by
    # pre_noise_memory_hook and denoise.
    _bidirectional_step_active: bool = False
    _teacher_forcing_kv_implementation_runtime: TeacherForcingKVImplementation
    _teacher_forcing_replay_policy_runtime: TeacherForcingReplayPolicyConfig

    def __init__(
        self,
        config: OmniMoTCausalModelConfig | InferencePipelineConstruction[OmniMoTCausalModelConfig],
        executor_config: MoTExecutorConfig | None = None,
    ):
        # RF-032-4 T4 block 1 S3: the inference construction wraps the owned config (contracts.inference
        # .InferencePipelineConstruction); the Interactive validations below read the wrapped config and the wrapper
        # itself goes to the shared constructor, as for MoTPipeline.
        values = config.config if isinstance(config, InferencePipelineConstruction) else config
        # LazyCall deliberately keeps nested config values as DictConfig. Hold
        # the validated attrs object separately: assigning it back into the
        # structured DictConfig would immediately coerce it back to DictConfig.
        implementation = _resolve_teacher_forcing_kv_implementation(values.teacher_forcing_kv_implementation)
        _validate_teacher_forcing_kv_strategy(implementation, values.causal_training_strategy)
        if values.teacher_forcing_target_only_no_text_pass2 and (
            values.causal_training_strategy not in {"teacher_forcing", "teacher_forcing_dcm"}
            or implementation != "singleview_threeway_kv"
        ):
            raise ValueError(
                "teacher_forcing_target_only_no_text_pass2 requires causal_training_strategy='teacher_forcing' "
                "or 'teacher_forcing_dcm', and teacher_forcing_kv_implementation='singleview_threeway_kv'."
            )
        if (
            values.teacher_forcing_target_only_no_text_pass2
            and values.compile.enabled
            and not values.parallelism.enable_inference_mode
        ):
            raise ValueError("teacher_forcing_target_only_no_text_pass2 currently requires compile.enabled=False.")
        if values.teacher_forcing_target_only_no_text_pass2 and values.teacher_forcing_detach_clean_kv:
            raise ValueError(
                "teacher_forcing_target_only_no_text_pass2 requires teacher_forcing_detach_clean_kv=False."
            )
        self._teacher_forcing_kv_implementation_runtime = implementation
        self._teacher_forcing_replay_policy_runtime = _resolve_teacher_forcing_replay_policy(
            values.teacher_forcing_replay_policy, implementation=values.teacher_forcing_kv_implementation
        )
        super().__init__(config, executor_config)
        if self.config.enable_moba:
            self._validate_moba_config()

    def _get_teacher_forcing_replay_policy(self) -> TeacherForcingReplayPolicyConfig:
        """Return the validated runtime policy, including lightweight test models."""
        policy = getattr(self, "_teacher_forcing_replay_policy_runtime", None)
        if not isinstance(policy, TeacherForcingReplayPolicyConfig):
            policy = self.config.teacher_forcing_replay_policy
        policy = _resolve_teacher_forcing_replay_policy(
            policy, implementation=getattr(self.config, "teacher_forcing_kv_implementation", "singleview_threeway_kv")
        )
        self._teacher_forcing_replay_policy_runtime = policy
        return policy

    def _get_teacher_forcing_kv_implementation(self) -> TeacherForcingKVImplementation:
        """Return the validated runtime selector, including lightweight test models."""
        implementation = getattr(self, "_teacher_forcing_kv_implementation_runtime", None)
        if implementation is not None:
            return implementation
        implementation = _resolve_teacher_forcing_kv_implementation(self.config.teacher_forcing_kv_implementation)
        self._teacher_forcing_kv_implementation_runtime = implementation
        return implementation

    @override
    def install_attention_dispatch(self, net: torch.nn.Module) -> None:
        """Install ``dispatch_attention_with_memory`` on every attention layer."""
        interactive_mot_manifest.install_interactive_attention_dispatch(net)

    @override
    def _accepts_causal_network(self) -> bool:
        """The Interactive pipeline binds the causal students' transformers at inference (RF-032-4 T4 block 1 S3b)."""
        return True

    @override
    def build_net(
        self,
        dtype: torch.dtype,
        *,
        mp_policy: Any | None = None,
        lora_enabled: bool | None = None,
    ) -> torch.nn.Module:
        """Resolve the selected teacher-forcing KV implementation and build it."""
        uses_multiview_replay_kv = self._uses_multiview_replay_kv()
        if self.config.causal_training_strategy not in _TEACHER_FORCING_REPLAY_STRATEGIES:
            return super().build_net(dtype, mp_policy=mp_policy, lora_enabled=lora_enabled)

        replay_policy = self._get_teacher_forcing_replay_policy()
        # The selector is the public source of truth. Resolve it to the base
        # network's implementation knobs only while the network is constructed,
        # then restore the caller's config so those internal knobs do not become
        # a second teacher-forcing API.
        video_temporal_causal = self.config.video_temporal_causal
        joint_attn_implementation = self.config.joint_attn_implementation
        attention_scope = self.config.multiview_attention.mask.attention_scope
        cross_view_temporal_bounds = self.config.multiview_attention.mask.cross_view.temporal_window_bounds
        multiview_backend = self.config.multiview_attention.backend
        if uses_multiview_replay_kv:
            # Fail at setup rather than run with a cross-view rule the replay predicate ignores.
            require_replay_cross_view_supported(self.config.multiview_attention.mask.cross_view)
            # Resolve (and check) the replay backend on the execution device before network construction
            # enters the meta device context. Checkpoint conversion only inspects architecture and never
            # executes replay kernels, so it takes the device-independent Triton geometry.
            replay_backend = resolve_replay_backend(
                multiview_backend,
                None if is_architecture_only_model_construction() else torch.device(self.tensor_kwargs["device"]),
            )
        self.config.joint_attn_implementation = "multiview" if uses_multiview_replay_kv else "three_way"
        if uses_multiview_replay_kv:
            # Core validates temporal causality as a three-way-only layout.
            # Interactive supplies AV replay below.
            self.config.video_temporal_causal = False
            self.config.multiview_attention.mask.attention_scope = replay_policy.multiview_attention_scope
            # Replay's duration is past-only; preserve it as signed bounds in the base config.
            window_seconds = replay_policy.decomposed_temporal_window_seconds
            self.config.multiview_attention.mask.cross_view.temporal_window_bounds = (
                None if window_seconds is None else (-window_seconds, 0.0)
            )
            # Replay replaces the bidirectional plan with its own replay plan (cuDNN
            # intervals or a PyTorch FlexAttention block mask) before decoder execution.
            self.config.multiview_attention.backend = replay_backend
        try:
            if uses_multiview_replay_kv:
                with interactive_mot_manifest.interactive_network_construction():
                    net = super().build_net(dtype, mp_policy=mp_policy, lora_enabled=lora_enabled)
            else:
                net = super().build_net(dtype, mp_policy=mp_policy, lora_enabled=lora_enabled)
            if uses_multiview_replay_kv:
                # Each network owns the resolved backend geometry, independently
                # of the student/teacher selectors restored on the model below.
                net.config.multiview_attention_config = copy.deepcopy(self.config.multiview_attention)
        finally:
            self.config.video_temporal_causal = video_temporal_causal
            self.config.joint_attn_implementation = joint_attn_implementation
            self.config.multiview_attention.mask.attention_scope = attention_scope
            self.config.multiview_attention.mask.cross_view.temporal_window_bounds = cross_view_temporal_bounds
            self.config.multiview_attention.backend = multiview_backend

        if uses_multiview_replay_kv:
            net.config.video_temporal_causal = video_temporal_causal
            net.video_temporal_causal = video_temporal_causal
            setattr(net, "teacher_forcing_replay_policy", replay_policy)
            setattr(net, "teacher_forcing_frames_per_chunk", self.config.teacher_forcing_frames_per_chunk)
        return net

    def maybe_convert_linears_to_nvfp4(self) -> None:
        """Convert the decoder linears to NVFP4 in place, driven by ``config.nvfp4_linears``.

        Call once after the checkpoint has loaded (DCP needs plain ``nn.Linear`` at load time;
        see the config field). No-op when unset. The ``COSMOS3_NVFP4=1`` env var is honored as a
        fallback so existing env-based runs keep working, but ``config.nvfp4_linears`` takes
        precedence and is the intended interface. FSDP CPU offload is rejected before conversion
        because its decoder weights are CPU-resident DTensors rather than CUDA tensors.
        """
        mode = resolve_legacy_nvfp4_mode(self.config.nvfp4_linears)
        if mode is None:
            return
        if self.config.parallelism.fsdp_cpu_offload:
            raise ValueError("NVFP4 linear conversion is not supported with FSDP CPU offload")
        from cosmos_framework.runtime.transforms.nvfp4 import convert_decoder_linears_to_nvfp4

        log.info(
            f"[nvfp4] converting decoder linears -> NVFP4 {mode} (config.nvfp4_linears={self.config.nvfp4_linears!r})"
        )
        convert_decoder_linears_to_nvfp4(self, mode)

    def _uses_multiview_replay_kv(self) -> bool:
        """Whether this run selected the shared two-way multiview replay layout."""
        implementation = self._get_teacher_forcing_kv_implementation()
        _validate_teacher_forcing_kv_strategy(implementation, self.config.causal_training_strategy)
        return (
            self.config.causal_training_strategy in _TEACHER_FORCING_REPLAY_STRATEGIES
            and implementation == "multiview_flex_kv"
        )

    def pack_input_sequence(self, *args: Any, **kwargs: Any) -> PackedSequence:
        # The shared executor calls the public packer; the Interactive override keeps its source name.
        return self._pack_input_sequence(*args, **kwargs)

    @override
    def _pack_input_sequence(
        self,
        sequence_plans: list[SequencePlan],
        input_text_indexes: list[list[int]],
        gen_data_clean: GenerationDataClean,
        input_timesteps: torch.Tensor,
        include_end_of_generation_token: bool = False,
        skip_text_tokens: bool = False,
        initial_mrope_temporal_offset: int | float = 0,
    ) -> PackedSequence:
        """Keep the standard multiview layout when replay supplies causality."""
        args = (sequence_plans, input_text_indexes, gen_data_clean, input_timesteps)
        kwargs = dict(
            include_end_of_generation_token=include_end_of_generation_token,
            skip_text_tokens=skip_text_tokens,
            initial_mrope_temporal_offset=initial_mrope_temporal_offset,
        )
        if not self._uses_multiview_replay_kv():
            return super()._pack_input_sequence(*args, **kwargs)
        video_temporal_causal = self.config.video_temporal_causal
        self.config.video_temporal_causal = False
        try:
            return super()._pack_input_sequence(*args, **kwargs)
        finally:
            self.config.video_temporal_causal = video_temporal_causal

    def _validate_moba_config(self) -> None:
        """Validate assumptions required by MoBA training. Called once at __init__."""
        if self.config.causal_training_strategy != "teacher_forcing":
            raise ValueError("MoBA requires causal_training_strategy='teacher_forcing'")
        if any(parameter is not None for parameter in self.config.natten_parameter_list or []):
            raise ValueError("MoBA does not support sparse NATTEN parameters")
        if self.config.moba_bidirectional_steps < 0 or self.config.moba_causal_steps < 0:
            raise ValueError(
                "moba_bidirectional_steps and moba_causal_steps must be >= 0, got "
                f"{self.config.moba_bidirectional_steps} and {self.config.moba_causal_steps}"
            )
        if self.config.moba_bidirectional_steps + self.config.moba_causal_steps == 0:
            raise ValueError("moba_bidirectional_steps + moba_causal_steps must be >= 1")

    @override
    def denoise(
        self,
        net: torch.nn.Module | None = None,
        data_batch_packed: PackedSequence | None = None,
        memory: MemoryState | None = None,
        video_temporal_causal: bool | None = None,
    ) -> dict:
        """Denoise, forcing full (bidirectional) attention on bidirectional steps."""
        if video_temporal_causal is None and self._bidirectional_step_active:
            video_temporal_causal = False
        return super().denoise(
            net=net,
            data_batch_packed=data_batch_packed,
            memory=memory,
            video_temporal_causal=video_temporal_causal,
        )

    def _cast_generated_tokens_to_precision(self, packed_sequence: PackedSequence) -> None:
        """Cast generated-modality tokens to the model precision before denoising."""
        if packed_sequence.vision is not None:
            packed_sequence.vision.tokens = [token.to(dtype=self.precision) for token in packed_sequence.vision.tokens]
        if packed_sequence.lidar is not None:
            packed_sequence.lidar.tokens = [
                token.to(dtype=self.precision) for token in packed_sequence.lidar.tokens
            ]  # list of [1,C,T,H,W]
        if packed_sequence.radar is not None:
            packed_sequence.radar.tokens = [
                token.to(dtype=self.precision) for token in packed_sequence.radar.tokens
            ]  # list of [1,C,T,H,W]
        if packed_sequence.action is not None and packed_sequence.action.tokens:
            packed_sequence.action.tokens = [token.to(dtype=self.precision) for token in packed_sequence.action.tokens]
        if packed_sequence.sound is not None and packed_sequence.sound.tokens:
            packed_sequence.sound.tokens = [token.to(dtype=self.precision) for token in packed_sequence.sound.tokens]

    def _build_clean_tf_cache(
        self,
        net: torch.nn.Module,
        packed_sequence: PackedSequence,
        gen_data_clean: GenerationDataClean,
        memory_info: dict,
        detach_clean_kv: bool,
        *,
        persistent_cache: JointARCache | None = None,
    ) -> TeacherForcingMemoryState:
        """Build clean replay memory, optionally reusing a detached joint rollout."""
        clean_target_indexes: torch.Tensor | None = None
        if self._uses_multiview_replay_kv():
            if packed_sequence.vision is None or packed_sequence.num_views_per_vision_item is None:
                raise ValueError("Two-way replay teacher forcing requires multiview vision metadata.")
            # Match the packer's per-sample order: RGB items, then LiDAR and radar items.
            # Each clean sensor target must keep its original role in the replay mask.
            original_condition_masks = [
                item.condition_mask.clone()
                for sample_items in build_interactive_multiview_mask_items(packed_sequence)
                for item in sample_items
            ]  # list of [sensor_latent_t]
            clean_target_indexes = build_teacher_forcing_clean_target_token_indexes(
                sensor_mask_items=build_interactive_multiview_mask_items(
                    packed_sequence,
                    condition_masks=original_condition_masks,
                ),
                device=packed_sequence.text_ids.device,
            )  # [S_clean_real]
            flex_backend = getattr(net, "flex_backend", None)
            if flex_backend is None:
                raise ValueError("Two-way Flex teacher forcing requires the network FlexAttention backend.")
            # cuDNN replay's geometry has a (1, 1) block: its intervals need no K/V padding.
            # A persistent cache stores exactly the selected rows. The replay plan pads
            # the concatenated stream for block kernels after the cache read.
            kv_alignment = 1 if persistent_cache is not None else flex_backend.block_size[1]
            selected_clean_target_padded_capacity = (
                (clean_target_indexes.numel() + kv_alignment - 1) // kv_alignment
            ) * kv_alignment
            packed_sequence.teacher_forcing_pass = "noisy"
            packed_sequence.teacher_forcing_original_condition_masks_sensors = original_condition_masks
            packed_sequence.teacher_forcing_selected_clean_target_padded_capacity = (
                selected_clean_target_padded_capacity
            )

        tf_memory = self._build_tf_memory_state(
            packed_sequence=packed_sequence,
            memory_info=memory_info,
            net=net,
            detach_clean_kv=detach_clean_kv,
            selected_clean_gen_token_indexes=clean_target_indexes,
        )
        if persistent_cache is not None:
            if not detach_clean_kv or not self._uses_multiview_replay_kv():
                raise ValueError("Persistent clean replay requires detached multiview replay teacher forcing.")
            # Match the joint rollout's policy contract at this lower-level entry point.
            # Global controls can change an earlier target's clean K/V as the prefix grows.
            if tf_memory.teacher_forcing_replay_policy.control_visibility != "causal":
                raise ValueError("Persistent clean replay requires causal control visibility.")
            # Replicated attention keeps all KV heads; sequence-sharded attention
            # stores the post-Ulysses CP-local heads. This matters before the first commit.
            empty_num_kv_heads = (
                net.num_und_kv_heads if self.config.attention_io_layout == "replicated" else tf_memory.num_kv_heads
            )
            persistent_cache.populate_replay_memory(packed_sequence, tf_memory, empty_num_kv_heads=empty_num_kv_heads)
            return tf_memory
        clean_pack = make_teacher_forcing_clean_pack(packed_sequence)
        if self._uses_multiview_replay_kv():
            clean_pack.teacher_forcing_pass = "clean"
        ctx = torch.no_grad() if detach_clean_kv else contextlib.nullcontext()
        with ctx:
            clean_pack.to_cuda()
            self._cast_generated_tokens_to_precision(clean_pack)
            self.denoise(
                net=net,
                data_batch_packed=clean_pack,
                memory=tf_memory,
            )
        tf_memory.pass_number = 2
        return tf_memory

    def _validate_teacher_forcing_pack(self, packed_seq: PackedSequence) -> None:
        """Fail early for TF layouts unsupported by the replayed K/V path."""
        if not self.config.video_temporal_causal:
            raise ValueError("Teacher-forcing replay requires video_temporal_causal=True.")
        if self.config.teacher_forcing_target_only_no_text_pass2:
            if (
                packed_seq.action is not None
                or packed_seq.sound is not None
                or packed_seq.lidar is not None
                or packed_seq.radar is not None
            ):
                raise ValueError("teacher_forcing_target_only_no_text_pass2 supports vision-only generation batches.")
            expected_items = [2] if packed_seq.vision is not None and len(packed_seq.vision.token_shapes) == 2 else [1]
            # Single-target packs, including control dropout, use implicit item grouping.
            implicit_single_target = (
                packed_seq.num_vision_items_per_sample is None
                and packed_seq.vision is not None
                and len(packed_seq.vision.token_shapes) == 1
            )
            if len(packed_seq.sample_lens) != 1 or (
                not implicit_single_target and packed_seq.num_vision_items_per_sample != expected_items
            ):
                raise ValueError(
                    "teacher_forcing_target_only_no_text_pass2 supports one logical sample with one target "
                    f"or aligned [control, target] items; got {packed_seq.num_vision_items_per_sample} "
                    f"with {len(packed_seq.sample_lens)} logical samples."
                )
        if self._uses_multiview_replay_kv():
            if packed_seq.vision is None or packed_seq.action is not None or packed_seq.sound is not None:
                raise ValueError("Two-way replay teacher forcing supports RGB with optional LiDAR and radar.")
            if packed_seq.num_views_per_vision_item is None:
                raise ValueError(
                    "Two-way replay teacher forcing requires per-camera VAE metadata; enable "
                    "enable_per_camera_vae_encoding on the dataset."
                )
            return
        if packed_seq.radar is not None:
            raise ValueError("Radar teacher forcing requires multiview replay.")
        if packed_seq.vision is None or len(packed_seq.vision.token_shapes) not in (1, 2):
            num_layouts = 0 if packed_seq.vision is None else len(packed_seq.vision.token_shapes)
            raise ValueError(
                "Teacher-forcing replay supports one temporal-causal video layout, or exactly two aligned "
                f"transfer layouts (control + target); got {num_layouts}."
            )
        if len(packed_seq.vision.token_shapes) == 2:
            control_shape, target_shape = packed_seq.vision.token_shapes
            if control_shape != target_shape:
                raise ValueError(
                    "Teacher-forcing transfer requires aligned control and target token shapes; "
                    f"got {control_shape} and {target_shape}."
                )
            if packed_seq.action is not None:
                raise ValueError("Teacher-forcing transfer does not support action tokens.")
            if packed_seq.num_vision_items_per_sample != [2]:
                raise ValueError(
                    "Teacher-forcing transfer currently supports one logical sample with [control, target]; "
                    f"got num_vision_items_per_sample={packed_seq.num_vision_items_per_sample}."
                )
            if len(packed_seq.vision.condition_mask) != 2:
                raise ValueError(
                    "Teacher-forcing transfer requires one condition mask per vision item; "
                    f"got {len(packed_seq.vision.condition_mask)} masks."
                )
            if not torch.all(packed_seq.vision.condition_mask[0] == 1):  # []
                raise ValueError("Teacher-forcing transfer requires the control vision item to be fully conditioned.")
            if len(packed_seq.vision_item_split_lens) != 1 or len(packed_seq.vision_item_split_lens[0]) != 2:
                raise ValueError(
                    "Teacher-forcing transfer requires explicit [control, target] token ranges; "
                    f"got vision_item_split_lens={packed_seq.vision_item_split_lens}."
                )

    def _build_tf_memory_state(
        self,
        packed_sequence: PackedSequence,
        memory_info: dict,
        net: torch.nn.Module | None = None,
        detach_clean_kv: bool | None = None,
        selected_clean_gen_token_indexes: torch.Tensor | None = None,
    ) -> TeacherForcingMemoryState:
        """Construct a ``TeacherForcingMemoryState`` for the two-pass training path."""
        net = self.net if net is None else net
        detach_clean_kv = self.config.teacher_forcing_detach_clean_kv if detach_clean_kv is None else detach_clean_kv
        predict_text_tokens = bool(getattr(net, "predict_text_tokens", False)) or bool(
            getattr(getattr(net, "config", None), "predict_text_tokens", False)
        )
        if self.config.teacher_forcing_target_only_no_text_pass2 and predict_text_tokens:
            raise ValueError(
                "teacher_forcing_target_only_no_text_pass2 requires predict_text_tokens=False because Pass 2 "
                "does not evolve or decode text rows."
            )
        vision_token_shapes = packed_sequence.vision.token_shapes if packed_sequence.vision else None
        assert vision_token_shapes is not None

        # Create a dummy (empty) KV-cache, so three_way_attention_with_memory is happy.
        num_layers: int = net.num_hidden_layers  # type: ignore[attr-defined]
        dual_kv_cache = [DualKVCache(gen_cache_size=2) for _ in range(num_layers)]
        num_kv_heads = _get_context_parallel_num_kv_heads(net.num_und_kv_heads, self.parallel_dims)
        context_parallel_size = (
            self.parallel_dims.cp_size if self.parallel_dims and self.parallel_dims.cp_enabled else 1
        )
        selected_clean_gen_padded_capacity = (
            int(getattr(packed_sequence, "teacher_forcing_selected_clean_target_padded_capacity", 0))
            if selected_clean_gen_token_indexes is not None
            else 0
        )

        return TeacherForcingMemoryState(
            vision_token_shapes=vision_token_shapes,
            num_action_tokens_per_supertoken=packed_sequence.num_action_tokens_per_supertoken,
            null_action_supertokens=packed_sequence.null_action_supertokens,
            segment_idx=0,
            dual_kv_cache=dual_kv_cache,
            num_kv_heads=num_kv_heads,
            head_dim=net.head_dim,
            detach_clean_kv=detach_clean_kv,
            clamp_empty_varlen_kv=self.config.clamp_empty_varlen_kv,
            frames_per_chunk=self.config.teacher_forcing_frames_per_chunk,
            teacher_forcing_replay_policy=self._get_teacher_forcing_replay_policy(),
            context_parallel_size=context_parallel_size,
            selected_clean_gen_token_indexes=selected_clean_gen_token_indexes,
            selected_clean_gen_padded_capacity=selected_clean_gen_padded_capacity,
            target_only_no_text_pass2=self.config.teacher_forcing_target_only_no_text_pass2,
            allow_detached_target_only_clean_kv=(
                self.config.causal_training_strategy == "teacher_forcing_dcm"
                and detach_clean_kv
                and net is getattr(self, "net_teacher", None)
            ),
        )

    @override
    def clip_grad_norm_(
        self,
        max_norm: float,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None = None,
    ):
        if not self.config.grad_clip:
            max_norm = 1e12
        return super().clip_grad_norm_(
            max_norm=max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
        )

    def _cast_ar_action_tokens_to_projection_dtype(self, packed_seq: PackedSequence) -> None:
        """Cast AR action tokens to the dtype expected by the action projection."""
        if packed_seq.action is None or not packed_seq.action.tokens:
            return
        action2llm = getattr(self.net, "action2llm", None)
        fc = getattr(action2llm, "fc", None)
        weight = getattr(fc, "weight", None)
        action_dtype = getattr(weight, "dtype", torch.float32)
        if not isinstance(action_dtype, torch.dtype):
            action_dtype = torch.float32
        packed_seq.action.tokens = [
            token.to(device=self.tensor_kwargs["device"], dtype=action_dtype) for token in packed_seq.action.tokens
        ]  # list of [T_action,D]

    def pack_seed_history(
        self,
        batched_ar: bool,
        curr_action_latent: torch.Tensor | None,
        frame_in: torch.Tensor,
        timestep_val: float,
        fps_vision_list: list[float],
        patch_size: int,
        condition_vision: list[int],
        position_frame_idx: int | list[int],
        tcf: int,
        video_tc: bool,
        enable_fps_mod: bool,
        base_fps: float,
        modality_margin: int,
        gen_data_clean: GenerationDataClean,
        fps_action_list: list[float],
        action_dim: int,
        action_domain_id: torch.Tensor | None,
        cond_text_tokens: list[int] | list[list[int]] | None,
        cond_cached_text_offset: int | list[int],
        uncond_text_tokens: list[int] | list[list[int]] | None,
        uncond_cached_text_offset: int | list[int],
        cfg_active: bool,
        vision_view_ids: torch.Tensor | None,
    ) -> tuple[PackedSequence, PackedSequence | None]:
        def _build_pack(
            text_tokens: list[int] | list[list[int]] | None,
            cached_text_offset: int | list[int],
        ) -> PackedSequence:
            if batched_ar:
                if curr_action_latent is not None:
                    raise ValueError("Batched Transfer cache seeding does not support action tokens")
                batch_text_tokens = text_tokens if text_tokens is None else cast(list[list[int]], text_tokens)
                batch_cached_offsets = None if text_tokens is not None else cast(list[int], cached_text_offset)
                return pack_input_sequence_autoregressive_batch(
                    vision_latent=frame_in,
                    text_tokens=batch_text_tokens,
                    timestep=timestep_val,
                    fps_vision=fps_vision_list,
                    special_tokens=self.llm_special_tokens,
                    latent_patch_size=patch_size,
                    condition_frame_indexes_vision=condition_vision,
                    frame_idx=position_frame_idx,
                    temporal_compression_factor=tcf,
                    video_temporal_causal=video_tc,
                    enable_fps_modulation=enable_fps_mod,
                    base_fps=base_fps,
                    cached_text_offsets=batch_cached_offsets,
                    unified_3d_mrope_temporal_modality_margin=modality_margin,
                )
            raw_action_dim = ARActionBatchOps._first_raw_action_dim(gen_data_clean)
            return pack_input_sequence_autoregressive(
                vision_latent=frame_in,
                vision_view_ids=vision_view_ids,
                action_latent=curr_action_latent,
                text_tokens=text_tokens,
                timestep=timestep_val,
                fps_vision=fps_vision_list,
                fps_action=fps_action_list if curr_action_latent is not None else None,
                special_tokens=self.llm_special_tokens,
                latent_patch_size=patch_size,
                condition_frame_indexes_vision=condition_vision,
                condition_frame_indexes_action=[],
                frame_idx=position_frame_idx,
                temporal_compression_factor=tcf,
                video_temporal_causal=video_tc,
                action_dim=action_dim,
                enable_fps_modulation=enable_fps_mod,
                base_fps=base_fps,
                cached_text_offset=None if text_tokens is not None else cached_text_offset,
                unified_3d_mrope_temporal_modality_margin=modality_margin,
                force_action_tokens=video_tc and self.config.action_gen,
                action_domain_id=action_domain_id,
                raw_action_dim=raw_action_dim,
            )

        cond_pack = _build_pack(cond_text_tokens, cond_cached_text_offset)
        uncond_pack = _build_pack(uncond_text_tokens, uncond_cached_text_offset) if cfg_active else None
        self._cast_ar_action_tokens_to_projection_dtype(cond_pack)
        if uncond_pack is not None:
            self._cast_ar_action_tokens_to_projection_dtype(uncond_pack)
        return cond_pack, uncond_pack

    def _mv_ar_build_prefill_pack(
        self,
        backend: MultiviewTransferARBackend,
        *,
        sequence_plans: list[SequencePlan],
        gen_data_clean: GenerationDataClean,
        text_tokens: list[list[int]],
        materialized_target_frame_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> PackedSequence:
        """Build one full-geometry clean prefill pack for cache capture."""
        pack = self.pack_input_sequence(
            sequence_plans,
            text_tokens,
            gen_data_clean,
            torch.zeros(1, dtype=torch.float32),  # [1]
        )
        if pack.vision is None:
            raise ValueError("Multiview transfer AR prefill requires packed vision data.")
        original_masks = [mask.clone() for mask in pack.vision.condition_mask]  # list[[V*T,1,1]]
        # Clean prefill must not add a diffusion embedding to materialized RGB history.
        # Keep the original conditioning mask for prefix validation and cache geometry.
        mark_modality_as_clean_condition(pack.vision)
        pack.vision.condition_mask = original_masks
        pack.teacher_forcing_pass = "clean"
        pack.teacher_forcing_original_condition_masks_vision = original_masks
        if materialized_target_frame_ranges is not None:
            # Preserve the full two-item geometry while preventing real queries
            # from reading ungenerated target suffix values.
            pack.teacher_forcing_materialized_target_frame_ranges = tuple(materialized_target_frame_ranges)
        pack.to_cuda()
        self._cast_generated_tokens_to_precision(pack)
        return pack

    def _mv_ar_build_current_pack(
        self,
        backend: MultiviewTransferARBackend,
        *,
        vision_latent: torch.Tensor,  # [1,C,V*chunk_len,H,W]
        text_tokens: list[list[int]],
        text_view_ids: tuple[int, ...] | None,
        fps_vision: list[float],
        num_views: int,
        frames_per_view: int,
        chunk_start: int,
        memory_layout: MultiviewTransferARMemoryLayout,
        current_role: MultiviewTransferARCurrentRole,
        vision_view_ids: torch.Tensor | None = None,  # [V] physical rig IDs, distinct from caption-local text_view_ids
    ) -> PackedSequence:
        """Pack one synchronized chunk at its shared camera-local mRoPE positions."""
        if vision_latent.shape[2] % num_views != 0:
            raise ValueError(
                f"Multiview transfer chunk latent_t={vision_latent.shape[2]} must be divisible by num_views={num_views}."
            )
        chunk_len = vision_latent.shape[2] // num_views
        temporal_positions = torch.arange(
            chunk_start,
            chunk_start + chunk_len,
            dtype=torch.float32,
        ).repeat(num_views)  # [V*chunk_len]
        ar_text_tokens = backend._current_pack_text_tokens(text_tokens, text_view_ids)
        pack = pack_input_sequence_autoregressive(
            vision_latent=vision_latent,
            action_latent=None,
            text_tokens=ar_text_tokens,
            timestep=0.0,
            fps_vision=fps_vision,
            fps_action=None,
            special_tokens=self.llm_special_tokens,
            latent_patch_size=self.config.diffusion_expert_config.patch_spatial,
            condition_frame_indexes_vision=[],
            frame_idx=0,
            temporal_compression_factor=self.tokenizer_vision_gen.temporal_compression_factor or 4,
            video_temporal_causal=False,
            action_dim=self.config.max_action_dim,
            enable_fps_modulation=self.config.diffusion_expert_config.enable_fps_modulation,
            base_fps=float(self.config.diffusion_expert_config.base_fps),
            unified_3d_mrope_temporal_modality_margin=(
                self.config.diffusion_expert_config.unified_3d_mrope_temporal_modality_margin
            ),
            vision_temporal_positions=temporal_positions,
            num_views=num_views,
            text_view_ids=list(text_view_ids) if text_view_ids is not None else None,
        )
        pack.vision_view_ids = [vision_view_ids] if vision_view_ids is not None else None  # list[[V]] or None
        pack.to_cuda()
        pack.multiview_transfer_ar_metadata = {
            "current_frame_start": chunk_start,
            "frames_per_view": frames_per_view,
            "frames_per_chunk": self.config.teacher_forcing_frames_per_chunk,
            "current_role": current_role,
            "memory_layout": memory_layout,
        }
        if current_role == "clean_target":
            if pack.vision is None:
                raise ValueError("Multiview transfer clean-history packing requires vision tokens.")
            mark_modality_as_clean_condition(pack.vision)
        self._cast_generated_tokens_to_precision(pack)
        return pack

    def _mv_ar_capture_memory(
        self,
        backend: MultiviewTransferARBackend,
        *,
        pack: PackedSequence,
        cache: MultiviewTransferARKVCache,
        memory_seq_len: int,
        write_indexes: torch.Tensor,  # [S_write]
        write_offset: int,
        cache_write_indexes: torch.Tensor | None = None,  # [S_write] or None
    ) -> None:
        """Run a clean pass and commit selected generated-token K/V."""
        memory = MultiviewARMemoryState(
            num_layers=int(self.net.num_hidden_layers),  # type: ignore[attr-defined]
            memory_seq_len=memory_seq_len,
            cache=cache,
            write_indexes=write_indexes,
            write_offset=write_offset,
            cache_write_indexes=cache_write_indexes,
        )
        self.denoise(data_batch_packed=pack, memory=memory)

    def _mv_ar_capture_prefill(
        self,
        backend: MultiviewTransferARBackend,
        *,
        session: MultiviewTransferARSession,
        pack: PackedSequence,
        destination: MultiviewTransferARKVCache,
        memory_layout: MultiviewTransferARMemoryLayout,
    ) -> None:
        """Capture prefill without allowing it to read partially built AR memory."""
        scratch_cache: MultiviewTransferARKVCache = [None] * len(destination)
        backend.capture_memory(
            pack=pack,
            cache=scratch_cache,
            memory_seq_len=session.memory_seq_len,
            write_indexes=memory_layout.prefill_source_token_indexes,
            write_offset=0,
            cache_write_indexes=memory_layout.prefill_cache_token_indexes,
        )
        backend.merge_memory(
            destination=destination,
            source=scratch_cache,
            cache_indexes=memory_layout.prefill_cache_token_indexes,
        )

    def _mv_ar_make_memory(
        self,
        backend: MultiviewTransferARBackend,
        session: MultiviewTransferARSession,
        *,
        branch: _ARBranch = "conditional",
    ) -> MultiviewARMemoryState:
        """Create the read-only multiview memory view for a denoising branch."""
        if session.cfgp_enabled:
            if self.parallel_dims is None:
                raise ValueError("CFGP multiview transfer AR requires initialized parallel dimensions.")
            cfgp_rank = int(self.parallel_dims.cfgp_rank)
            if cfgp_rank not in (0, 1):
                raise ValueError(f"CFGP multiview transfer AR requires rank 0 or 1, got {cfgp_rank}.")
            local_branch: _ARBranch = "conditional" if cfgp_rank == 0 else "unconditional"
            if branch != local_branch:
                raise ValueError(f"CFGP rank {cfgp_rank} owns the {local_branch} branch, not {branch}.")
            # CFGP stores the rank-local branch in the only allocated cache.
            cache = session.conditional_cache
        else:
            cache = session.conditional_cache if branch == "conditional" else session.unconditional_cache
        if cache is None:
            raise ValueError(f"Multiview transfer AR has no {branch} cache.")
        return MultiviewARMemoryState(
            num_layers=int(self.net.num_hidden_layers),  # type: ignore[attr-defined]
            memory_seq_len=session.memory_seq_len,
            cache=cache,
        )

    def _mv_ar_build_replay_pack_and_memory(
        self,
        backend: MultiviewTransferARBackend,
        *,
        context: MultiviewTransferARReplayContext,
        vision_latent: torch.Tensor,  # [1,C,V*chunk_len,H,W]
        chunk_start: int,
        timestep: float,
    ) -> tuple[PackedSequence, MultiviewARMemoryState]:
        """Rebuild one differentiable current-chunk input from a backend replay context."""
        target_condition_ranges = [(0, context.condition_count)] if context.condition_count else []
        memory_layout = build_multiview_transfer_ar_memory_layout(
            token_shapes=list(context.token_shapes),
            target_condition_mask=context.target_condition_mask,
            num_views=context.num_views,
            frames_per_chunk=context.frames_per_chunk,
            control_frame_ranges=[(0, context.frames_per_view)],
            target_condition_frame_ranges=target_condition_ranges,
            history_frame_ranges=list(context.history_frame_ranges),
            memory_seq_len=context.memory_seq_len,
            device=context.target_condition_mask.device,
        )
        pack = backend.build_current_pack(
            vision_latent=vision_latent,
            text_tokens=[list(tokens) for tokens in context.text_tokens],
            text_view_ids=context.text_view_ids,
            vision_view_ids=context.target_view_ids,
            fps_vision=list(context.fps_vision),
            num_views=context.num_views,
            frames_per_view=context.frames_per_view,
            chunk_start=chunk_start,
            memory_layout=memory_layout,
            current_role="current_target",
        )
        if pack.vision is None:
            raise ValueError("Multiview transfer replay requires packed vision tokens.")
        num_vision_patches = len(pack.vision.mse_loss_indexes)
        pack.vision.timesteps = torch.full(
            (num_vision_patches,),
            timestep,
            device=self.tensor_kwargs["device"],
            dtype=torch.float32,
        )  # [N_noisy_vision]
        memory = MultiviewARMemoryState(
            num_layers=int(self.net.num_hidden_layers),  # type: ignore[attr-defined]
            memory_seq_len=context.memory_seq_len,
            cache=context.cache,
        )
        return pack, memory
