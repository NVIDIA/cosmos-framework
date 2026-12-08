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

import collections
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch
from torch.nn.modules.module import _IncompatibleKeys

from cosmos_framework.data.generator.conditioning.data_and_condition import (
    GenerationDataClean,
    GenerationDataNoised,
)
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.data.sequence_packing.interactive.packers import (
    pack_input_sequence_autoregressive,
)
from cosmos_framework.runtime.manifests.interactive import self_forcing_dmd as sf_runtime
from cosmos_framework.runtime.manifests.interactive.mot import install_interactive_attention_dispatch
from cosmos_framework.trainer.pipelines.interactive.dmd_common import DMDPipelineBase
from cosmos_framework.trainer.pipelines.interactive.pipeline import InteractiveMoTPipeline
from cosmos_framework.trainer.pipelines.interactive.self_forcing_dmd_config import (
    SelfForcingDMDExecutorConfig,
    SelfForcingDMDPipelineConfig,
)


class SelfForcingDMDPipeline(DMDPipelineBase, InteractiveMoTPipeline):
    """Student/EMA and original non-persistent teacher and score holders."""

    config: SelfForcingDMDPipelineConfig
    denoiser_nets: dict[str, torch.nn.Module]

    def __init__(
        self, config: SelfForcingDMDPipelineConfig, executor_config: SelfForcingDMDExecutorConfig | None = None
    ) -> None:
        self._install_causal_attention_dispatch: bool = True
        # Hold the frozen teacher and the fake-score critic OUTSIDE the nn.Module
        # registry (mirroring TF-dCM's non-persistent teacher), so the routine
        # ``get_model_state_dict`` that VFM inference loading reads sees a
        # student-only ("net.") state dict. Training checkpoints still persist
        # the fake-score net explicitly via the distillation checkpointer.
        self._net_teacher_holder: list[torch.nn.Module] = []
        self._net_fake_score_holder: list[torch.nn.Module] = []
        super().__init__(config, executor_config=executor_config)

    def build_net(
        self,
        dtype: torch.dtype,
        *,
        mp_policy: Any | None = None,
        lora_enabled: bool | None = None,
    ) -> torch.nn.Module:
        with sf_runtime.active_role_config(self):
            return super().build_net(dtype, mp_policy=mp_policy, lora_enabled=lora_enabled)

    def set_up_model(self) -> None:
        """Build a causal student and the selected teacher/fake-score denoisers."""
        is_inference_mode = self._inference_mode_enabled()
        if not is_inference_mode:
            self.config.vlm_config.pretrained_weights.enabled = False
        super().set_up_model()
        sf_runtime.initialize_self_forcing_roles(self, is_inference_mode)

    @property
    def net_teacher(self) -> torch.nn.Module:
        """Frozen teacher kept out of the module registry / routine state dict."""
        if not self._net_teacher_holder:
            raise AttributeError("SF-DMD teacher has not been initialized.")
        return self._net_teacher_holder[0]

    @property
    def net_fake_score(self) -> torch.nn.Module:
        """Fake-score critic kept out of the module registry; persisted explicitly."""
        if not self._net_fake_score_holder:
            raise AttributeError("SF-DMD fake-score network has not been initialized.")
        return self._net_fake_score_holder[0]

    def _inference_mode_enabled(self) -> bool:
        """Return whether the optional parallelism config enables inference-only setup."""
        parallelism = getattr(self.config, "parallelism", None)
        return bool(getattr(parallelism, "enable_inference_mode", False))

    def _scorer_video_temporal_causal(self) -> bool:
        """Retain bidirectional scoring unless a replay-aware subclass opts in."""
        return False

    def install_attention_dispatch(self, net: torch.nn.Module) -> None:
        """Install the memory-aware causal attention dispatcher on every tower layer."""
        if not getattr(self, "_install_causal_attention_dispatch", True):
            return
        net.language_model.model.pad_for_cuda_graphs = getattr(net, "pad_for_cuda_graphs", False)
        install_interactive_attention_dispatch(net)

    @staticmethod
    def _get_load_from_value(load_from: Any, key: str) -> Any:
        if load_from is None:
            return None
        if isinstance(load_from, dict):
            return load_from.get(key)
        return getattr(load_from, key, None)


    # net_fake_score is held outside the module registry, and ``get_model_state_dict``
    # (used by VFM inference loading) calls ``state_dict()``; re-adding net_fake_score
    # here would reintroduce non-"net." keys and break ``load_ema_to_reg``. The
    # fake-score net is persisted/restored explicitly by the distillation
    # checkpointer (see dcp_distill_cosmos3.ModelWrapper).

    def model_dict(self) -> dict[str, torch.nn.Module]:
        return {"net": self.net, "fake_score": self.net_fake_score}

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):
        # net_fake_score is held outside the module registry, so route its keys to
        # the fake-score net explicitly and keep them out of the registry load.
        # OmniMoTModel.load_state_dict only supports non-strict loading; strictness
        # is enforced by the distillation checkpointer (ModelWrapper.strict_resume)
        # via the returned missing/unexpected keys.
        del strict
        main_state_dict = collections.OrderedDict(
            (key, value) for key, value in state_dict.items() if not key.startswith("net_fake_score.")
        )
        base_results: _IncompatibleKeys = super().load_state_dict(main_state_dict, strict=False, assign=assign)
        fake_score_state_dict = collections.OrderedDict()
        for key, value in state_dict.items():
            if key.startswith("net_fake_score."):
                fake_score_state_dict[key.replace("net_fake_score.", "")] = value

        missing_keys = list(base_results.missing_keys)
        unexpected_keys = list(base_results.unexpected_keys)
        # Only load net_fake_score here when its keys are present (e.g. a full
        # state dict). The distillation checkpointer loads it separately.
        if fake_score_state_dict:
            fake_score_results: _IncompatibleKeys = self.net_fake_score.load_state_dict(
                fake_score_state_dict, strict=False, assign=assign
            )
            missing_keys += [f"net_fake_score.{key}" for key in fake_score_results.missing_keys]
            unexpected_keys += [f"net_fake_score.{key}" for key in fake_score_results.unexpected_keys]
        return _IncompatibleKeys(missing_keys=missing_keys, unexpected_keys=unexpected_keys)

    def _load_checkpoint_to_net(
        self, net: torch.nn.Module, ckpt_path: str, prefix: str = "net_ema", credential_path: str | None = None
    ) -> None:
        sf_runtime.load_checkpoint_to_net(self, net, ckpt_path, prefix=prefix, credential_path=credential_path)

    def _pack_and_denoise(
        self,
        gen_data_clean: GenerationDataClean,
        gen_data_noised: GenerationDataNoised,
        timesteps: torch.Tensor,
        input_text_indexes: list[list[int]],
        sequence_plans: list[SequencePlan],
        net_type: str,
        timesteps_action: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | object]:
        # As in TF-dCM, build the layout first, then install the live noisy
        # payload below. Vision packing only inspects shape/dtype/device, so
        # scalar-backed CPU views avoid downloading complete GPU latent clips
        # while keeping mask and position construction on the CPU.
        vision_layout_cpu = [
            torch.empty((), dtype=vt.dtype, device="cpu").expand(vt.shape) for vt in gen_data_noised.xt_tokens_vision
        ]  # list[[1,C,T,H,W]], each backed by a single CPU scalar
        noised_sound_cpu = (
            [st.cpu() for st in gen_data_noised.xt_tokens_sound]
            if gen_data_noised.xt_tokens_sound is not None
            else None
        )  # list[[C,T,H,W]] or None
        noised_action_cpu = (
            [at.cpu() for at in gen_data_noised.xt_tokens_action]
            if gen_data_noised.xt_tokens_action is not None
            else None
        )  # list[[T_action,D]] or None
        gen_data_for_packing = replace(
            gen_data_clean,
            x0_tokens_vision=vision_layout_cpu,
            x0_tokens_sound=noised_sound_cpu,
            x0_tokens_action=noised_action_cpu,
        )

        # The DMD teacher/fake-score nets are constructed with ``video_temporal_causal=False``.
        # Pack their scoring inputs the same way; the causal student rollout uses AR packs elsewhere.
        saved_video_temporal_causal = self.config.video_temporal_causal
        if net_type in {"teacher", "fake_score"}:
            self.config.video_temporal_causal = False
        try:
            packed_sequence = self.pack_input_sequence(
                sequence_plans, input_text_indexes, gen_data_for_packing, timesteps.cpu()
            )
        finally:
            self.config.video_temporal_causal = saved_video_temporal_causal
        self._overwrite_action_timesteps(packed_sequence, timesteps_action)

        assert packed_sequence.vision is not None, "Packed vision data is required"
        packed_sequence.vision.tokens = gen_data_noised.xt_tokens_vision
        if packed_sequence.action is not None and gen_data_noised.xt_tokens_action is not None:
            action_all_conditioning = all(
                torch.all(condition_mask == 1).item() for condition_mask in packed_sequence.action.condition_mask
            )
            if not action_all_conditioning:
                packed_sequence.action.tokens = gen_data_noised.xt_tokens_action
        if packed_sequence.sound is not None and gen_data_noised.xt_tokens_sound is not None:
            packed_sequence.sound.tokens = gen_data_noised.xt_tokens_sound

        packed_sequence.to_cuda()
        return self.denoise(
            net=self.denoiser_nets[net_type],
            data_batch_packed=packed_sequence,
        )

    def _make_ar_pack(
        self,
        *,
        vision_latent: torch.Tensor,
        action_latent: torch.Tensor | None,
        text_tokens: list[int] | None,
        timestep: float,
        frame_idx: int,
        cached_text_offset: int,
        fps_vision_list: list[float],
        fps_action_list: list[float] | None,
        force_action_tokens: bool,
        action_domain_id: torch.Tensor | None,
        raw_action_dim: torch.Tensor | None,
        condition_frame_indexes_vision: list[int] | None = None,
    ) -> PackedSequence:
        """Pack one self-forcing AR frame using the interactive inference layout."""
        diffusion_cfg = self.config.diffusion_expert_config
        return pack_input_sequence_autoregressive(
            vision_latent=vision_latent,
            action_latent=action_latent,
            text_tokens=text_tokens,
            timestep=timestep,
            fps_vision=fps_vision_list,
            fps_action=fps_action_list if force_action_tokens else None,
            special_tokens=self.llm_special_tokens,
            latent_patch_size=diffusion_cfg.patch_spatial,
            condition_frame_indexes_vision=condition_frame_indexes_vision or [],
            condition_frame_indexes_action=[],
            frame_idx=frame_idx,
            temporal_compression_factor=self.tokenizer_vision_gen.temporal_compression_factor or 4,
            video_temporal_causal=self.config.video_temporal_causal,
            action_dim=self.config.max_action_dim,
            enable_fps_modulation=diffusion_cfg.enable_fps_modulation,
            base_fps=float(diffusion_cfg.base_fps),
            cached_text_offset=None if text_tokens is not None else cached_text_offset,
            unified_3d_mrope_temporal_modality_margin=diffusion_cfg.unified_3d_mrope_temporal_modality_margin,
            force_action_tokens=force_action_tokens,
            action_domain_id=action_domain_id,
            raw_action_dim=raw_action_dim,
        )

    @staticmethod
    def _overwrite_action_timesteps(
        packed_sequence: PackedSequence,
        timesteps_action: torch.Tensor | None,
    ) -> None:
        if timesteps_action is None or packed_sequence.action is None:
            return
        if not SelfForcingDMDPipeline._packed_action_has_noisy_tokens(packed_sequence):
            return

        sample_ts = timesteps_action.detach().cpu()  # [n_action,T_action]
        packed_sequence.action.timesteps = torch.cat(
            [
                (
                    sample_ts[i].flatten()[: nfi.numel()]
                    if sample_ts[i].numel() > 1
                    else sample_ts[i].flatten()[0:1].expand(nfi.numel())
                )
                for i, nfi in enumerate(packed_sequence.action.noisy_frame_indexes)
            ]
        ).to(dtype=torch.float32)  # [N_action_noisy]

    @staticmethod
    def _packed_action_has_noisy_tokens(packed_sequence: PackedSequence) -> bool:
        return packed_sequence.action is not None and any(
            nfi.numel() > 0 for nfi in packed_sequence.action.noisy_frame_indexes
        )
