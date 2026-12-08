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

"""Self-forcing DMD model for Cosmos3 interactive VFM."""

from __future__ import annotations

from typing import Any, Literal

import attrs

from cosmos_framework.runtime.manifests.interactive.self_forcing_dmd import (
    CompileConfig,
    PretrainedWeightsConfig,
    VLMConfig,
)
from cosmos_framework.trainer.pipelines.interactive.config import OmniMoTCausalModelConfig
from cosmos_framework.trainer.pipelines.mot.config import FixedStepSamplerConfig, MoTExecutorConfig


@attrs.define(slots=False)
class SelfForcingDMDPipelineConfig(OmniMoTCausalModelConfig):
    """Config for self-forcing DMD with native AR/KV student rollout."""

    vlm_config: VLMConfig = VLMConfig(pretrained_weights=PretrainedWeightsConfig(enabled=False))
    vlm_config_teacher: VLMConfig = VLMConfig(pretrained_weights=PretrainedWeightsConfig(enabled=False))
    vlm_config_fake_score: VLMConfig = VLMConfig(pretrained_weights=PretrainedWeightsConfig(enabled=False))
    # Override compilation for the trainable scorer while preserving the student policy.
    # None inherits the existing model-wide policy.
    fake_score_compile: CompileConfig | None = None
    fixed_step_sampler_config: FixedStepSamplerConfig = FixedStepSamplerConfig()
    loss_scale_fake_score: float = 1.0
    loss_scale_sid: float = 1.0
    student_update_freq: int = 5
    teacher_guidance: float = 1.0
    # Caption for the teacher CFG negative branch; retain each sample's system
    # prompt. The empty default preserves existing non-transfer recipes.
    teacher_negative_prompt: str = ""
    # Match transfer teacher inference's "same" metadata mode for single-view videos.
    teacher_negative_prompt_keep_metadata: bool = False
    # Joint multiview recipes opt into camera-local metadata and exact regular
    # initialization. Defaults retain the existing generic SF-DMD behavior.
    teacher_negative_prompt_per_view_metadata: bool = False
    strict_regular_checkpoint_loading: bool = False
    joint_sensor_modalities: tuple[str, ...] = ("vision", "lidar")
    action_conditioned_teacher_guidance: float | None = None
    warmup_student_steps: int = 0
    warmup_critic_steps: int = 0
    simulation_mode: Literal["self_forcing"] = "self_forcing"
    sf_rollout_backend: Literal["causal_ar", "multiview_wsm"] = "causal_ar"
    sf_replayed_training: bool = False
    sf_replay_block_size: int = 1
    sf_replay_include_conditioned_frames: bool = False
    # Joint no-grad rollouts reuse detached clean K/V when the sample layout supports it.
    # Unsupported layouts retain replay; student backward keeps the full-prefix noisy gradient pass.
    sf_critic_use_persistent_kv: bool = True
    sf_student_use_persistent_kv: bool = True
    # Reuse rollout clean target K/V during backward instead of rebuilding its clean prefix.
    # Requires the student rollout to use persistent K/V; otherwise falls back to clean replay.
    sf_student_backward_use_persistent_kv: bool = True
    # Optional logical rollout horizon for compact, first-frame-only input.
    sf_rollout_num_pixel_frames: int | None = None
    backward_grad_steps: int = 1
    sf_simulation_steps_per_frame: list[int] = []
    sf_backward_timestep_schedules: list[list[float]] = []
    sf_rollout_step_mode: Literal["cycle", "max"] = "cycle"
    teacher_load_from: Any = None
    student_load_from: Any = None
    load_teacher_weights: bool = True
    vis_debug: bool = False
    sf_streaming_long_tuning: bool = False
    sf_streaming_conditioning_mode: Literal["prompt_only", "camera_action"] = "prompt_only"
    sf_streaming_sequence_pixel_frames: int = 1281
    sf_streaming_step_latent_frames: int = 32
    sf_streaming_attention_window_latent_frames: int = 33
    sf_streaming_attention_sink_latent_frames: int = 1
    sf_streaming_allow_partial_final_step: bool = False
    sf_streaming_debug_rollout_dir: str = ""
    sf_keep_student_fsdp_unsharded_during_rollout: bool = False
    # Reuse the gathered frozen teacher weights across both CFG branches.
    sf_defer_teacher_fsdp_reshard: bool = False
    # Aligned recipes opt in to rejecting inconsistent horizons before replay;
    # truncation can leave their tokenized metadata and conditioning misaligned.
    # Preserve minimum-length synchronization for existing variable-length recipes.
    sf_require_equal_rollout_lengths: bool = False

    def __attrs_post_init__(self) -> None:
        if self.warmup_student_steps > 0 and self.warmup_critic_steps > 0:
            raise ValueError(
                "Only one of warmup_student_steps and warmup_critic_steps can be nonzero, "
                f"got warmup_student_steps={self.warmup_student_steps}, "
                f"warmup_critic_steps={self.warmup_critic_steps}"
            )
        if self.sf_replay_block_size < 1:
            raise ValueError(f"sf_replay_block_size must be >= 1, got {self.sf_replay_block_size}")
        if self.sf_rollout_num_pixel_frames is not None and self.sf_rollout_num_pixel_frames < 1:
            raise ValueError("sf_rollout_num_pixel_frames must be positive when set")
        if self.sf_rollout_step_mode not in ("cycle", "max"):
            raise ValueError(f"sf_rollout_step_mode must be 'cycle' or 'max', got {self.sf_rollout_step_mode!r}")
        if self.sf_rollout_backend not in ("causal_ar", "multiview_wsm"):
            raise ValueError(
                f"sf_rollout_backend must be 'causal_ar' or 'multiview_wsm', got {self.sf_rollout_backend!r}"
            )
        if self.sf_streaming_conditioning_mode not in ("prompt_only", "camera_action"):
            raise ValueError(
                "sf_streaming_conditioning_mode must be 'prompt_only' or 'camera_action', "
                f"got {self.sf_streaming_conditioning_mode!r}"
            )
        if self.sf_streaming_long_tuning and self.sf_replayed_training:
            raise ValueError(
                "sf_streaming_long_tuning keeps only a bounded rolling KV cache and is incompatible with "
                "sf_replayed_training, which replays against the complete rollout cache."
            )
        if self.sf_streaming_sequence_pixel_frames < 1:
            raise ValueError("sf_streaming_sequence_pixel_frames must be positive")
        if self.sf_streaming_step_latent_frames < 1:
            raise ValueError("sf_streaming_step_latent_frames must be positive")


@attrs.define(slots=False)
class SelfForcingDMDExecutorConfig(MoTExecutorConfig):
    """Config for self-forcing DMD with native AR/KV student rollout."""

    teacher_forcing_frames_per_chunk: int = 1
    ar_static_und_cache_max_len: int = attrs.field(default=512, validator=attrs.validators.ge(1))

    fixed_step_sampler_config: FixedStepSamplerConfig = FixedStepSamplerConfig()
    loss_scale_fake_score: float = 1.0
    loss_scale_sid: float = 1.0
    student_update_freq: int = 5
    teacher_guidance: float = 1.0
    # Caption for the teacher CFG negative branch; retain each sample's system
    # prompt. The empty default preserves existing non-transfer recipes.
    teacher_negative_prompt: str = ""
    # Match transfer teacher inference's "same" metadata mode for single-view videos.
    teacher_negative_prompt_keep_metadata: bool = False
    # Joint multiview recipes opt into camera-local metadata and exact regular
    # initialization. Defaults retain the existing generic SF-DMD behavior.
    teacher_negative_prompt_per_view_metadata: bool = False
    action_conditioned_teacher_guidance: float | None = None
    warmup_student_steps: int = 0
    warmup_critic_steps: int = 0
    simulation_mode: Literal["self_forcing"] = "self_forcing"
    sf_rollout_backend: Literal["causal_ar", "multiview_wsm"] = "causal_ar"
    sf_replayed_training: bool = False
    sf_replay_block_size: int = 1
    sf_replay_include_conditioned_frames: bool = False
    # Joint no-grad rollouts reuse detached clean K/V when the sample layout supports it.
    # Unsupported layouts retain replay; student backward keeps the full-prefix noisy gradient pass.
    sf_critic_use_persistent_kv: bool = True
    sf_student_use_persistent_kv: bool = True
    # Reuse rollout clean target K/V during backward instead of rebuilding its clean prefix.
    # Requires the student rollout to use persistent K/V; otherwise falls back to clean replay.
    sf_student_backward_use_persistent_kv: bool = True
    # Optional logical rollout horizon for compact, first-frame-only input.
    sf_rollout_num_pixel_frames: int | None = None
    backward_grad_steps: int = 1
    sf_simulation_steps_per_frame: list[int] = []
    sf_backward_timestep_schedules: list[list[float]] = []
    sf_rollout_step_mode: Literal["cycle", "max"] = "cycle"
    vis_debug: bool = False
    sf_streaming_long_tuning: bool = False
    sf_streaming_conditioning_mode: Literal["prompt_only", "camera_action"] = "prompt_only"
    sf_streaming_sequence_pixel_frames: int = 1281
    sf_streaming_step_latent_frames: int = 32
    sf_streaming_attention_window_latent_frames: int = 33
    sf_streaming_attention_sink_latent_frames: int = 1
    sf_streaming_allow_partial_final_step: bool = False
    sf_streaming_debug_rollout_dir: str = ""
    sf_keep_student_fsdp_unsharded_during_rollout: bool = False
    # Reuse the gathered frozen teacher weights across both CFG branches.
    sf_defer_teacher_fsdp_reshard: bool = False
    # Aligned recipes opt in to rejecting inconsistent horizons before replay;
    # truncation can leave their tokenized metadata and conditioning misaligned.
    # Preserve minimum-length synchronization for existing variable-length recipes.
    sf_require_equal_rollout_lengths: bool = False

    def __attrs_post_init__(self) -> None:
        if self.warmup_student_steps > 0 and self.warmup_critic_steps > 0:
            raise ValueError(
                "Only one of warmup_student_steps and warmup_critic_steps can be nonzero, "
                f"got warmup_student_steps={self.warmup_student_steps}, "
                f"warmup_critic_steps={self.warmup_critic_steps}"
            )
        if self.sf_replay_block_size < 1:
            raise ValueError(f"sf_replay_block_size must be >= 1, got {self.sf_replay_block_size}")
        if self.sf_rollout_num_pixel_frames is not None and self.sf_rollout_num_pixel_frames < 1:
            raise ValueError("sf_rollout_num_pixel_frames must be positive when set")
        if self.sf_rollout_step_mode not in ("cycle", "max"):
            raise ValueError(f"sf_rollout_step_mode must be 'cycle' or 'max', got {self.sf_rollout_step_mode!r}")
        if self.sf_rollout_backend not in ("causal_ar", "multiview_wsm"):
            raise ValueError(
                f"sf_rollout_backend must be 'causal_ar' or 'multiview_wsm', got {self.sf_rollout_backend!r}"
            )
        if self.sf_streaming_conditioning_mode not in ("prompt_only", "camera_action"):
            raise ValueError(
                "sf_streaming_conditioning_mode must be 'prompt_only' or 'camera_action', "
                f"got {self.sf_streaming_conditioning_mode!r}"
            )
        if self.sf_streaming_long_tuning and self.sf_replayed_training:
            raise ValueError(
                "sf_streaming_long_tuning keeps only a bounded rolling KV cache and is incompatible with "
                "sf_replayed_training, which replays against the complete rollout cache."
            )
        if self.sf_streaming_sequence_pixel_frames < 1:
            raise ValueError("sf_streaming_sequence_pixel_frames must be positive")
        if self.sf_streaming_step_latent_frames < 1:
            raise ValueError("sf_streaming_step_latent_frames must be positive")
