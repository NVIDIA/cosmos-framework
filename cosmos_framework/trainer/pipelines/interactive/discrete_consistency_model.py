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

"""Discrete consistency model stage for initializing standard DMD2 distillation."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch.nn.utils.clip_grad import clip_grad_norm_
from typing_extensions import override

from cosmos_framework.configs.base.defaults.interactive_dmd2 import DMD2OptimizerConfig
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.configs.core import instantiate as lazy_instantiate
from cosmos_framework.data.generator.conditioning.data_and_condition import (
    GenerationDataClean,
    GenerationDataNoised,
    _expand_per_sample_to_per_vision_item,
)
from cosmos_framework.data.reasoner.processors.qwen3_vl import tokenize_caption
from cosmos_framework.data.sequence_packing import (
    PackedSequence,
    SequencePlan,
    build_sequence_plans_from_data_batch,
)
from cosmos_framework.trainer.optimization.interactive.phase_optimizer import (
    OptimizerModelView,
    PhaseOptimizer,
)
from cosmos_framework.trainer.optimization.interactive.phase_scheduler import PhaseScheduler
from cosmos_framework.trainer.pipelines.interactive.config import DiscreteConsistencyConfig
from cosmos_framework.trainer.pipelines.interactive.dcm import (
    assert_matching_vision_condition_masks,
    compute_endpoint_consistency_loss,
    ode_step_with_sigma_masks,
    sample_dcm_ladder,
    vision_sigma_masks,
)
from cosmos_framework.trainer.pipelines.interactive.dmd2_rf import DMD2RFExecutor, DMD2RFPipeline
from cosmos_framework.trainer.pipelines.reasoner.load_balancing import compute_load_balancing_loss


class DiscreteConsistencyPipeline(DMD2RFPipeline):
    """Discrete consistency model using the standard diffusion teacher."""

    config: DiscreteConsistencyConfig

    @override
    def _needs_fake_score(self) -> bool:
        """dCM trains only the student against a frozen teacher ODE target."""
        return False

    @override
    def model_dict(self) -> dict[str, torch.nn.Module]:
        """Persist only the student; teacher is reloaded from ``teacher_load_from``."""
        return {"net": self.net}

    @override
    def clip_grad_norm_(
        self,
        max_norm: float,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None = None,
    ) -> torch.Tensor:
        """Clip only the student parameters."""
        if not self.config.grad_clip:
            max_norm = 1e12
        return clip_grad_norm_(
            self.net.parameters(),
            max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
        )

    def _pack_and_denoise_with_pack(
        self,
        gen_data_clean: GenerationDataClean,
        gen_data_noised: GenerationDataNoised,
        timesteps: torch.Tensor,  # [B,1]
        input_text_indexes: list[list[int]],
        sequence_plans: list[SequencePlan],
        net_type: str,
    ) -> tuple[PackedSequence, dict[str, Any]]:
        """Pack a noised dCM endpoint and return both the pack and denoiser output."""
        gen_data_for_packing = GenerationDataClean(
            batch_size=gen_data_clean.batch_size,
            is_image_batch=gen_data_clean.is_image_batch,
            raw_state_vision=gen_data_clean.raw_state_vision,
            x0_tokens_vision=[vt.cpu() for vt in gen_data_noised.xt_tokens_vision],  # list of [C,T,H,W]
            fps_vision=gen_data_clean.fps_vision,
            num_vision_items_per_sample=gen_data_clean.num_vision_items_per_sample,
            raw_state_sound=gen_data_clean.raw_state_sound,
            x0_tokens_sound=(
                [st.cpu() for st in gen_data_noised.xt_tokens_sound]  # list of sound tensors
                if gen_data_noised.xt_tokens_sound is not None
                else None
            ),
            fps_sound=gen_data_clean.fps_sound,
            raw_state_action=gen_data_clean.raw_state_action,
            x0_tokens_action=(
                [at.cpu() for at in gen_data_noised.xt_tokens_action]  # list of action tensors
                if gen_data_noised.xt_tokens_action is not None
                else None
            ),
            fps_action=gen_data_clean.fps_action,
            action_domain_id=gen_data_clean.action_domain_id,
        )
        packed_sequence = self.pack_input_sequence(
            sequence_plans,
            input_text_indexes,
            gen_data_for_packing,
            timesteps.cpu(),
        )
        assert packed_sequence.vision is not None, "Packed vision data is required"
        packed_sequence.vision.tokens = gen_data_noised.xt_tokens_vision
        if packed_sequence.action is not None and gen_data_noised.xt_tokens_action is not None:
            packed_sequence.action.tokens = gen_data_noised.xt_tokens_action
        if packed_sequence.sound is not None and gen_data_noised.xt_tokens_sound is not None:
            packed_sequence.sound.tokens = gen_data_noised.xt_tokens_sound
        packed_sequence.to_cuda()
        out = self.denoise(
            net=self.denoiser_nets[net_type],
            data_batch_packed=packed_sequence,
        )
        return packed_sequence, out


class DiscreteConsistencyExecutor(DMD2RFExecutor):
    """Discrete consistency (dCM) warm-start training executor: the student follows the frozen teacher ODE."""

    @override
    def init_optimizer_scheduler(
        self, optimizer_config: DMD2OptimizerConfig, scheduler_config: LazyDict
    ) -> tuple[PhaseOptimizer, PhaseScheduler]:
        """Create a single student optimizer while preserving DistillationTrainer routing."""
        opt_net = lazy_instantiate(optimizer_config.net, model=OptimizerModelView(self.pipeline.net))
        sched_net = lazy_instantiate(scheduler_config, optimizer=opt_net)
        return PhaseOptimizer({"net": opt_net}), PhaseScheduler({"net": sched_net})

    @override
    def get_phase(self, iteration: int) -> str:
        """dCM performs a student update every iteration."""
        del iteration
        return "student"

    @override
    def get_optimizer_key(self, iteration: int) -> str:
        """Route every optimizer step to the single student optimizer."""
        del iteration
        return "net"

    @override
    def get_student_iteration(self, iteration: int) -> int:
        """EMA schedule index for dCM: every global iteration is a student step."""
        return iteration

    def _resolve_dcm_shift(
        self,
        batch_size: int,
        is_image_batch: bool,
        resolutions: list[str] | None,
        num_tokens: list[int],
    ) -> torch.Tensor:
        """Resolve the per-sample RF shift used for bidirectional dCM ladder sampling."""
        shift_config = self.pipeline.config.dcm_timestep_shift
        if shift_config is None:
            shift_config = self.config.rectified_flow_training_config.shift

        if isinstance(shift_config, (int, float)):
            return torch.full((batch_size,), float(shift_config), **self.tensor_kwargs_fp32)  # [B]

        shift_dict = dict(shift_config)
        if not is_image_batch and "dynamic_shift_base_num_tokens_video" in shift_dict:
            base_num_tokens = shift_dict["dynamic_shift_base_num_tokens_video"]
            return torch.sqrt(torch.tensor(num_tokens, **self.tensor_kwargs_fp32) / base_num_tokens)  # [B]
        if is_image_batch and "dynamic_shift_base_num_tokens_image" in shift_dict:
            base_num_tokens = shift_dict["dynamic_shift_base_num_tokens_image"]
            return torch.sqrt(torch.tensor(num_tokens, **self.tensor_kwargs_fp32) / base_num_tokens)  # [B]
        if resolutions is None:
            raise ValueError("Resolutions must be provided when dCM shift is a dict")

        shifts = []
        for resolution in resolutions:
            if resolution not in shift_dict:
                raise ValueError(
                    f"Resolution '{resolution}' not found in dCM shift dict. "
                    f"Available resolutions: {list(shift_dict.keys())}"
                )
            shifts.append(float(shift_dict[resolution]))
        return torch.tensor(shifts, **self.tensor_kwargs_fp32)  # [B]

    def _broadcast_ladder_for_context_parallel(
        self,
        timesteps_ladder: torch.Tensor,  # [B,N+1]
        sigmas_ladder: torch.Tensor,  # [B,N+1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Broadcast sampled dCM ladder across context-parallel ranks."""
        if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cp_enabled:
            src_rank = 0
            cp_group = self.pipeline.parallel_dims.cp_mesh.get_group()
            global_src_rank = torch.distributed.get_global_rank(cp_group, src_rank)
            timesteps_ladder = timesteps_ladder.contiguous()  # [B,N+1]
            sigmas_ladder = sigmas_ladder.contiguous()  # [B,N+1]
            torch.distributed.broadcast(timesteps_ladder, src=global_src_rank, group=cp_group)
            torch.distributed.broadcast(sigmas_ladder, src=global_src_rank, group=cp_group)
        return timesteps_ladder, sigmas_ladder

    def _make_generation_data_noised_like(
        self,
        base: GenerationDataNoised,
        xt_tokens_vision: list[torch.Tensor],  # list of [C,T,H,W]
        sigmas_vision: list[torch.Tensor],  # list of [T,1,1]
    ) -> GenerationDataNoised:
        """Reuse non-vision noised fields while replacing the current vision state."""
        return GenerationDataNoised(
            batch_size=base.batch_size,
            epsilon_vision=base.epsilon_vision,
            xt_tokens_vision=[xt.to(**self.pipeline.tensor_kwargs) for xt in xt_tokens_vision],  # list of [C,T,H,W]
            vt_target_vision=base.vt_target_vision,
            sigmas_vision=sigmas_vision,
            epsilon_action=base.epsilon_action,
            xt_tokens_action=base.xt_tokens_action,
            vt_target_action=base.vt_target_action,
            sigmas_action=base.sigmas_action,
            epsilon_sound=base.epsilon_sound,
            xt_tokens_sound=base.xt_tokens_sound,
            vt_target_sound=base.vt_target_sound,
            sigmas_sound=base.sigmas_sound,
            raw_action_dim=base.raw_action_dim,
        )

    def _make_unconditional_text_indexes(
        self,
        batch_size: int,
        is_image_batch: bool,
    ) -> list[list[int]]:
        """Tokenize empty prompts with the same modality formatting as the batch."""
        return [
            tokenize_caption(
                "",
                self.pipeline.vlm_tokenizer,
                is_video=not is_image_batch,
                use_system_prompt=self.pipeline.vlm_config.use_system_prompt,
            )
            for _ in range(batch_size)
        ]

    @staticmethod
    def _blend_cfg_vision(
        cond: list[torch.Tensor],  # list of [C,T,H,W]
        uncond: list[torch.Tensor],  # list of [C,T,H,W]
        guidance: float,
    ) -> list[torch.Tensor]:
        """Classifier-free guidance for teacher velocity predictions."""
        return [
            uncond_i + guidance * (cond_i - uncond_i) for cond_i, uncond_i in zip(cond, uncond)
        ]  # list of [C,T,H,W]

    def _compute_dcm_aux_losses(self, out_net: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute optional auxiliary LBL losses for the dCM student pass."""
        total_loss = torch.tensor(0.0, **self.tensor_kwargs_fp32)  # []
        losses_dict = {}
        if not self.pipeline.config.dcm_enable_load_balancing_loss:
            return total_loss, losses_dict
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
            )  # [] or None
            if load_balancing_loss is not None:
                total_loss = total_loss + load_balancing_loss  # []
                losses_dict[f"aux_loss_{load_balancing_type}"] = load_balancing_loss
        return total_loss, losses_dict

    @staticmethod
    def _dummy_modality_loss(out_net: dict[str, Any], key: str) -> torch.Tensor | None:
        """Keep unused modality heads in the graph when they are emitted."""
        preds = out_net.get(key)
        if preds is None:
            return None
        return 0.0 * sum(pred.sum() for pred in preds)  # []

    @override
    def training_step(self, data_batch: dict[str, Any], iteration: int) -> tuple[dict[str, Any], torch.Tensor]:
        """Run one bidirectional dCM student update."""
        self.pipeline.net.train().requires_grad_(True)
        self.pipeline.net_teacher.eval().requires_grad_(False)

        if self.pipeline.parallel_dims is None or self.pipeline.parallel_dims.cp_rank == 0:
            self._update_train_stats(data_batch)

        input_text_indexes = self._load_and_tokenize_text_data(data_batch, iteration)
        sequence_plans = build_sequence_plans_from_data_batch(
            data_batch=data_batch,
            input_video_key=self.pipeline.input_video_key,
            input_image_key=self.pipeline.input_image_key,
        )
        gen_data_clean = self.pipeline.get_data_and_condition(data_batch)
        if gen_data_clean.x0_tokens_action is not None or gen_data_clean.x0_tokens_sound is not None:
            raise NotImplementedError("dCM initialization currently supports vision-only batches.")

        data_resolutions, num_vision_tokens_per_sample = self._get_vision_noise_sampling_metadata(
            data_batch, gen_data_clean
        )
        dcm_shift = self._resolve_dcm_shift(
            batch_size=gen_data_clean.batch_size,
            is_image_batch=gen_data_clean.is_image_batch,
            resolutions=data_resolutions,
            num_tokens=num_vision_tokens_per_sample,
        )  # [B]
        max_timestep = int(self.pipeline.config.rectified_flow_inference_config.num_train_timesteps)
        timesteps_ladder, sigmas_ladder = sample_dcm_ladder(
            batch_size=gen_data_clean.batch_size,
            total_steps=self.pipeline.config.dcm_total_steps,
            skipping_interval_steps=self.pipeline.config.dcm_skipping_interval_steps,
            shift=dcm_shift,
            max_timestep=max_timestep,
            tensor_kwargs=self.tensor_kwargs_fp32,
        )  # [B,N+1], [B,N+1]
        timesteps_ladder, sigmas_ladder = self._broadcast_ladder_for_context_parallel(
            timesteps_ladder,
            sigmas_ladder,
        )  # [B,N+1], [B,N+1]

        timesteps_t0 = timesteps_ladder[:, 0:1]  # [B,1]
        sigmas_t0 = _expand_per_sample_to_per_vision_item(
            sigmas_ladder[:, 0:1], gen_data_clean.num_vision_items_per_sample
        )  # [B_items,1]
        packed_t0 = self.pipeline.pack_input_sequence(
            sequence_plans,
            input_text_indexes,
            gen_data_clean,
            timesteps_t0.cpu(),
        )
        gen_data_noised_t0 = self._add_noise_to_input(gen_data_clean, packed_t0, sigmas_t0)
        self._replace_clean_with_noised(packed_t0, gen_data_noised_t0)
        packed_t0.to_cuda()

        out_student_t0 = self.pipeline.denoise(
            net=self.pipeline.denoiser_nets["student"],
            data_batch_packed=packed_t0,
        )
        assert packed_t0.vision is not None
        condition_mask_t0 = packed_t0.vision.condition_mask
        assert isinstance(condition_mask_t0, list)
        sigma_vision_t0 = vision_sigma_masks(sigmas_t0, condition_mask_t0)  # list of [T,1,1]
        xt_vision_t0 = [
            xt.to(**self.pipeline.tensor_kwargs) for xt in gen_data_noised_t0.xt_tokens_vision
        ]  # list of [C,T,H,W]
        x0_pred_t0 = self._velocity_to_x0(
            xt_vision_t0,
            cast(list[torch.Tensor], out_student_t0["preds_vision"]),
            sigma_vision_t0,
        )  # list of [C,T,H,W]

        teacher_guidance = self.pipeline.config.dcm_teacher_guidance
        if teacher_guidance < 1.0:
            raise ValueError(f"dcm_teacher_guidance must be >= 1.0; got {teacher_guidance}.")
        uncond_text_indexes = (
            self._make_unconditional_text_indexes(gen_data_clean.batch_size, gen_data_clean.is_image_batch)
            if teacher_guidance > 1.0
            else None
        )

        xt_current = xt_vision_t0  # list of [C,T,H,W]
        with torch.no_grad():
            for step_idx in range(self.pipeline.config.dcm_skipping_interval_steps):
                timesteps_cur = timesteps_ladder[:, step_idx : step_idx + 1]  # [B,1]
                sigmas_cur = _expand_per_sample_to_per_vision_item(
                    sigmas_ladder[:, step_idx : step_idx + 1], gen_data_clean.num_vision_items_per_sample
                )  # [B_items,1]
                sigmas_next = _expand_per_sample_to_per_vision_item(
                    sigmas_ladder[:, step_idx + 1 : step_idx + 2], gen_data_clean.num_vision_items_per_sample
                )  # [B_items,1]
                sigma_vision_cur = vision_sigma_masks(sigmas_cur, condition_mask_t0)  # list of [T,1,1]
                sigma_vision_next = vision_sigma_masks(sigmas_next, condition_mask_t0)  # list of [T,1,1]
                gen_data_noised_cur = self._make_generation_data_noised_like(
                    gen_data_noised_t0,
                    xt_tokens_vision=xt_current,
                    sigmas_vision=sigma_vision_cur,
                )
                out_teacher = self.pipeline._pack_and_denoise(
                    gen_data_clean,
                    gen_data_noised_cur,
                    timesteps_cur,
                    input_text_indexes,
                    sequence_plans,
                    net_type="teacher",
                )
                teacher_v = cast(list[torch.Tensor], out_teacher["preds_vision"])  # list of [C,T,H,W]
                if uncond_text_indexes is not None:
                    out_teacher_uncond = self.pipeline._pack_and_denoise(
                        gen_data_clean,
                        gen_data_noised_cur,
                        timesteps_cur,
                        uncond_text_indexes,
                        sequence_plans,
                        net_type="teacher",
                    )
                    teacher_v_uncond = cast(list[torch.Tensor], out_teacher_uncond["preds_vision"])  # list of [C,T,H,W]
                    teacher_v = self._blend_cfg_vision(
                        teacher_v,
                        teacher_v_uncond,
                        guidance=teacher_guidance,
                    )  # list of [C,T,H,W]
                xt_current = ode_step_with_sigma_masks(
                    xt_current,
                    teacher_v,
                    sigma_vision_cur,
                    sigma_vision_next,
                )  # list of [C,T,H,W]

        timesteps_tn = timesteps_ladder[:, -1:]  # [B,1]
        sigmas_tn = _expand_per_sample_to_per_vision_item(
            sigmas_ladder[:, -1:], gen_data_clean.num_vision_items_per_sample
        )  # [B_items,1]
        sigma_vision_tn_for_pack = vision_sigma_masks(sigmas_tn, condition_mask_t0)  # list of [T,1,1]
        gen_data_noised_tn = self._make_generation_data_noised_like(
            gen_data_noised_t0,
            xt_tokens_vision=xt_current,
            sigmas_vision=sigma_vision_tn_for_pack,
        )
        with torch.no_grad():
            packed_tn, out_student_tn = self.pipeline._pack_and_denoise_with_pack(
                gen_data_clean,
                gen_data_noised_tn,
                timesteps_tn,
                input_text_indexes,
                sequence_plans,
                net_type="student",
            )
        assert packed_tn.vision is not None
        condition_mask_tn = packed_tn.vision.condition_mask
        assert isinstance(condition_mask_tn, list)
        assert_matching_vision_condition_masks(condition_mask_t0, condition_mask_tn)
        sigma_vision_tn = vision_sigma_masks(sigmas_tn, condition_mask_tn)  # list of [T,1,1]
        with torch.no_grad():
            x0_pred_tn = self._velocity_to_x0(
                xt_current,
                cast(list[torch.Tensor], out_student_tn["preds_vision"]),
                sigma_vision_tn,
            )  # list of [C,T,H,W]

        dcm_loss_vision, dcm_loss_vision_per_instance = compute_endpoint_consistency_loss(
            endpoint=x0_pred_t0,
            target=x0_pred_tn,
            condition_mask=condition_mask_t0,
            detach_target=self.pipeline.config.dcm_detach_target_endpoint,
        )  # [], [B_items]
        total_loss = dcm_loss_vision * self.pipeline.config.dcm_loss_scale  # []

        losses_dict: dict[str, torch.Tensor] = {
            "dcm_loss_vision": dcm_loss_vision,
            "dcm_loss_vision_per_instance": dcm_loss_vision_per_instance,
            "flow_matching_loss_vision": dcm_loss_vision,
            "flow_matching_loss_vision_per_instance": dcm_loss_vision_per_instance,
            "flow_matching_loss_action": torch.tensor(0.0, **self.tensor_kwargs_fp32),  # []
            "flow_matching_loss_sound": torch.tensor(0.0, **self.tensor_kwargs_fp32),  # []
        }
        for key in ("preds_action", "preds_sound"):
            dummy_loss = self._dummy_modality_loss(out_student_t0, key)
            if dummy_loss is not None:
                total_loss = total_loss + dummy_loss  # []
                losses_dict[f"flow_matching_loss_{key.removeprefix('preds_')}"] = dummy_loss

        aux_loss, aux_losses_dict = self._compute_dcm_aux_losses(out_student_t0)  # [], dict[str,[]]
        total_loss = total_loss + aux_loss  # []
        losses_dict.update(aux_losses_dict)

        output_batch: dict[str, Any] = {
            "x0": gen_data_clean.x0_tokens_vision,
            "xt": gen_data_noised_tn.xt_tokens_vision,
            "sigma": sigmas_tn,
            "model_pred": out_student_tn["preds_vision"],
            "condition_mask_vision": condition_mask_t0,
            "und_token_length": packed_t0.text_indexes.shape[0],
            "gen_token_length": packed_t0.sequence_length - packed_t0.text_indexes.shape[0],
            "vision_token_length": len(packed_t0.vision.sequence_indexes),
            "action_token_length": 0,
            "sound_token_length": 0,
            "is_image_batch": gen_data_clean.is_image_batch,
            "batch_size": gen_data_clean.batch_size,
            "split_lens": packed_t0.split_lens,
            "attn_modes": packed_t0.attn_modes,
            "dcm_timesteps": timesteps_ladder,
            "dcm_sigmas": sigmas_ladder,
            "dcm_teacher_guidance": torch.tensor(teacher_guidance, **self.tensor_kwargs_fp32),  # []
            **losses_dict,
        }
        return output_batch, total_loss
