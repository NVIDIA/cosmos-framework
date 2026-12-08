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

"""Autoregressive generation steps hosted by the Interactive executor (RF-032-4 T4 block 1 S2; D-A, Liang G11 2026-10-29).

The original ``OmniMoTCausalModel`` kept the AR sampling helpers, the whole-forward CUDA-graph scope and the K/V buffer pool
on the model (``projects/cosmos3/cosmos3/models/omni_mot_causal_model.py`` at T f29a23915ed: CM:1893-1914 and CM:3233-3682).
D-A puts a shared AR step helper on the live object whose state it reads: the executor. The canonical
``InteractiveMoTExecutor`` inherits this mixin (every causal student keeps that executor; ``SelfForcingDMDExecutor`` inherits
it in turn), so the inference AR driver (``inference/pipelines/interactive/ar_video.py``) and the Self-Forcing rollouts call
one body. The bodies are verbatim; the declared rewrites are the host spellings of pipeline-owned state (``self.config`` /
``self.tensor_kwargs`` / ``self.parallel_dims`` / ``self.denoise`` / ``self._cast_ar_action_tokens_to_projection_dtype`` ->
``self.pipeline.*``; the executor's own ``InferenceExecutionConfig`` carries no model field on the route) and the
class-qualified self-calls (``OmniMoTCausalModel.`` -> ``InteractiveARGenerationOps.``). ``self.sampler``,
``self.build_memory_state``, ``self._get_ar_distilled_timestep_schedule`` (``ar_layout.InteractiveARScheduleOps``) and the two
CUDA-graph runtimes stay executor-owned, as at T. The cache seed (``_seed_frame_into_kv_cache``, the AUTO-SA-C3 extract of
CM with ``pack_seed_history`` on the pipeline) and the multiview backend factory move here from ``SelfForcingDMDExecutor``
unchanged (G11 = hoist).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from loguru import logger as log

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import to_device_nonblocking
from cosmos_framework.runtime.manifests.interactive.mot import DualKVCache, KVBufferPool
from cosmos_framework.runtime.manifests.interactive.self_forcing_dmd import (
    get_ar_forward_cuda_graph_runtime,
    is_ar_post_saturation_cuda_graph_frame,
    is_ar_post_saturation_static_compile_frame,
    run_ar_forward_cuda_graph,
    run_ar_post_saturation_cuda_graph,
    uses_ar_forward_cuda_graph,
)
from cosmos_framework.trainer.pipelines.interactive.ar_layout import _ARBranch
from cosmos_framework.trainer.pipelines.interactive.self_forcing_ar_backend import (
    MultiviewTransferARBackend,
)

# CM:104 verbatim (the branch runner the CFG combination calls).
_ARBranchRunner = Callable[[PackedSequence, torch.Tensor, torch.Tensor, _ARBranch], torch.Tensor]


class InteractiveARGenerationOps:
    """The AR step surface of the Interactive executor (``contracts.inference.ARVideoExecutorPort``).

    Host attributes: ``pipeline`` (the canonical Interactive pipeline: ``config``, ``tensor_kwargs``, ``parallel_dims``,
    ``denoise``, ``pack_seed_history``, ``_cast_ar_action_tokens_to_projection_dtype``), ``sampler``, ``build_memory_state``,
    ``rectified_flow_video`` and ``_get_ar_distilled_timestep_schedule`` -- all on ``InteractiveMoTExecutor``.
    """

    pipeline: Any

    def sample_nonrolling_joint_ar(self, inputs: Any, **kwargs: Any) -> dict[str, list[torch.Tensor]]:
        """Run the joint solver with the executor's sampling policy and the pipeline's live representations."""
        from cosmos_framework.trainer.pipelines.interactive.joint_ar_generation import (
            sample_nonrolling_joint_ar,
        )

        return sample_nonrolling_joint_ar(self, inputs, **kwargs)

    # ---- CM:1893-1914: the whole-forward CUDA-graph scope and the K/V buffer pool -------------------------------------

    def _reset_ar_forward_cuda_graph_runtime_for_generation(self) -> None:
        """Validate the whole-forward CUDA-graph scope and drop last generation's captures."""
        if self.pipeline.config.compile.cuda_graph_scope == "forward" and self.pipeline.config.compile.enabled:
            if (
                not self.pipeline.config.compile.use_cuda_graphs
                or self.pipeline.config.compile.ar_post_saturation_mode != "default"
            ):
                raise ValueError(
                    "compile.cuda_graph_scope='forward' requires compile.use_cuda_graphs=True and "
                    "ar_post_saturation_mode='default' (it captures the static-shape AR forward itself)."
                )
            if self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cfgp_enabled:
                # CFG parallelism bypasses the whole-forward graphs, and the static-shape blocks
                # (compiled with dynamic=False for capture) would recompile per frame.
                raise ValueError("compile.cuda_graph_scope='forward' requires cfgp_size=1.")
            # Graphs are bound to this generation's KV caches (und cache addresses); recapture per generation.
            get_ar_forward_cuda_graph_runtime(self).reset_for_new_generation()

    def _ar_kv_buffer_pool_for_generation(self) -> KVBufferPool:
        """Model-owned pool for the per-layer K/V workspaces (stable addresses across generations)."""
        kv_buffer_pool = getattr(self, "_ar_kv_buffer_pool", None)
        if not isinstance(kv_buffer_pool, KVBufferPool):
            kv_buffer_pool = KVBufferPool()
            self._ar_kv_buffer_pool = kv_buffer_pool
        return kv_buffer_pool

    # ---- AUTO-SA-C3 / G11: the shared backend factory and the cache seed, from SelfForcingDMDExecutor -------------

    def _make_multiview_transfer_ar_backend(self) -> MultiviewTransferARBackend:
        """Return the shared backend used by inference and distillation rollouts."""
        return MultiviewTransferARBackend(self.pipeline)

    @torch.no_grad()
    def _seed_frame_into_kv_cache(
        self,
        frame_latent: torch.Tensor,  # [B,C,T,H,W]
        frame_idx: int,
        dual_kv_cache: list[DualKVCache],
        dual_kv_cache_uncond: list[DualKVCache] | None,
        cond_text_tokens: list[int] | list[list[int]] | None,
        uncond_text_tokens: list[int] | list[list[int]] | None,
        cond_cached_text_offset: int | list[int],
        uncond_cached_text_offset: int | list[int],
        curr_action_latent: torch.Tensor | None,
        action_domain_id: torch.Tensor | None,
        gen_data_clean: GenerationDataClean,
        fps_vision_list: list[float],
        fps_action_list: list[float],
        seed: int | list[int],
        cfg_active: bool,
        cfgp_enabled: bool,
        tcf: int,
        patch_size: int,
        action_dim: int,
        video_tc: bool,
        enable_fps_mod: bool,
        base_fps: float,
        modality_margin: int,
        use_ar_rolling_path: bool = False,
        preserve_transfer_numerics: bool = False,
        position_frame_idx: int | list[int] | None = None,
        condition_frame_indexes_vision: list[int] | None = None,
        transfer_history_sink_tokens: int = 0,
        transfer_history_max_tokens: int | None = None,
        batched_ar: bool = False,
        vision_view_ids: torch.Tensor | None = None,  # [V] identity of the clean RGB item being cached
    ) -> None:
        """Run one forward pass that writes ``frame_latent``'s K/V into
        ``dual_kv_cache[layer].gen_cache[frame_idx]``, under the strategy-appropriate
        input distribution.

        ``use_ar_rolling_path`` mirrors the velocity_fn flag and selects the
        static-shape ``ARMemoryState(for_cuda_graphs=True)`` at ``frame_idx >= 1``
        so the seed (post-denoise gen_cache refresh) shares a single compiled
        ``forward`` and a single CUDA-graph capture with the AR-loop velocity_fn.
        Without this, the seed traces with ``for_cuda_graphs=False`` while the
        AR loop traces with ``for_cuda_graphs=True``: two distinct shape
        signatures, two separate inductor graphs, and a separate cudagraph
        tree captured every frame.  Frame 0 always stays eager
        (``use_ar_rolling=False``) — the und cache is empty there and the
        static-shape branch asserts it populated.

        Args:
            frame_latent: Clean frame/chunk latent ``(1, C, T, H, W)`` — user-provided
                conditioning vision at prefill or denoised ``x̂₀`` at refresh.
            frame_idx: Logical K/V-cache index.
            cond_text_tokens / uncond_text_tokens: Text tokens to include in the pack,
                or ``None`` to reuse cached ``und_cache`` (for ``frame_idx > 0``).
            cond_cached_text_offset / uncond_cached_text_offset: cached-text mRoPE offset
                used when text tokens are omitted (threaded from ``iter_samples_...``);
                modality margin is added internally by ``pack_input_sequence_autoregressive``.
            curr_action_latent: Action for this frame (forward_dynamics only) or None.
            seed: Base seed; only consulted under ``diffusion_forcing`` for ε sampling.
            position_frame_idx: Global latent-frame position used for mRoPE. Defaults
                to ``frame_idx``; transfer inference uses interleaved cache indexes.
            condition_frame_indexes_vision: Clean packed-frame indexes. Defaults to
                ``[0]`` for teacher-forcing refreshes.
            transfer_history_sink_tokens: Leading pinned Transfer-history tokens.
            transfer_history_max_tokens: Maximum recent Transfer-history suffix,
                or maximum total suffix when no sink tokens are configured.
        """
        if position_frame_idx is None:
            position_frame_idx = frame_idx
        strategy = self.pipeline.config.causal_training_strategy

        if strategy == "diffusion_forcing":
            if batched_ar:
                raise ValueError("Batched Transfer cache seeding does not support diffusion_forcing")
            assert isinstance(seed, int)
            sigma = self.pipeline.config.sigma_diffusion_forcing
            # Deterministic ε shared across cond/uncond packs.
            if isinstance(position_frame_idx, list):
                raise ValueError("diffusion_forcing seeding does not support per-row frame indices")
            g = torch.Generator(device=frame_latent.device).manual_seed(seed + position_frame_idx)
            eps = torch.empty_like(frame_latent).normal_(generator=g)  # [1,C,T,H,W]
            frame_in = sigma * eps + (1.0 - sigma) * frame_latent  # [1,C,T,H,W]
            # Post-transform σ: pass directly as timestep, no shift-transform applied.
            max_timestep = self.rectified_flow_video.noise_scheduler.config.num_train_timesteps
            timestep_val: float = float(sigma) * float(max_timestep)
            condition_vision: list[int] = (
                list(condition_frame_indexes_vision) if condition_frame_indexes_vision is not None else []
            )
        elif strategy in ("none", "teacher_forcing", "teacher_forcing_dcm"):
            frame_in = frame_latent  # [1,C,T,H,W]
            timestep_val = 0.0
            condition_vision = (
                list(condition_frame_indexes_vision) if condition_frame_indexes_vision is not None else [0]
            )
        else:
            raise ValueError(f"Unknown causal_training_strategy: {strategy!r}")

        cond_pack, uncond_pack = self.pipeline.pack_seed_history(
            batched_ar,
            curr_action_latent,
            frame_in,
            timestep_val,
            fps_vision_list,
            patch_size,
            condition_vision,
            position_frame_idx,
            tcf,
            video_tc,
            enable_fps_mod,
            base_fps,
            modality_margin,
            gen_data_clean,
            fps_action_list,
            action_dim,
            action_domain_id,
            cond_text_tokens,
            cond_cached_text_offset,
            uncond_text_tokens,
            uncond_cached_text_offset,
            cfg_active,
            vision_view_ids,
        )

        # Static-shape AR seed at frame_idx >= 1 when CG is active.  Frame 0
        # always runs on the dynamic-shape branch: the und cache is not yet populated and the
        # static-shape branch asserts it.  At frame_idx >= 1 the und cache
        # was populated by the frame-0 prefill, so the seed can share
        # the AR-loop's compiled ``forward`` and CUDA-graph capture.
        use_ar_rolling = use_ar_rolling_path and frame_idx > 0
        post_saturation_static_compile = is_ar_post_saturation_static_compile_frame(self, frame_idx)
        post_saturation_cuda_graph = is_ar_post_saturation_cuda_graph_frame(self, frame_idx)
        # Whole-forward graph per (kind, branch); the Transfer history limit joins the key
        # because control seeds and RGB refreshes see different history lengths.
        forward_cuda_graph = use_ar_rolling and not cfgp_enabled and uses_ar_forward_cuda_graph(self)
        forward_graph_kind = f"refresh:{transfer_history_max_tokens}"
        memory_info = {
            "dual_kv_cache": dual_kv_cache,
            "use_rolling_kv_cache": False,
            "use_ar_rolling": use_ar_rolling,
            "preserve_transfer_numerics": preserve_transfer_numerics,
            "post_saturation_static_compile": post_saturation_static_compile,
            "frame_idx": frame_idx,
            "write_gen_cache": True,
            "transfer_history_sink_tokens": transfer_history_sink_tokens,
            "transfer_history_max_tokens": transfer_history_max_tokens,
            "batched_ar": batched_ar,
        }

        if cfgp_enabled:
            pack = cond_pack if self.pipeline.parallel_dims.cfgp_rank == 0 else uncond_pack
            assert pack is not None
            pack.to_cuda()
            torch.compiler.cudagraph_mark_step_begin()
            memory = self.build_memory_state(pack, memory_info)
            self.pipeline.denoise(
                data_batch_packed=pack,
                memory=memory,
            )
            return

        cond_pack.to_cuda()
        if post_saturation_cuda_graph:
            run_ar_post_saturation_cuda_graph(
                self,
                kind="refresh",
                branch="conditional",
                packed_seq=cond_pack,
                memory_info=memory_info,
            )
        elif forward_cuda_graph:
            run_ar_forward_cuda_graph(
                self,
                kind=forward_graph_kind,
                branch="conditional",
                packed_seq=cond_pack,
                memory_info=memory_info,
            )
        else:
            torch.compiler.cudagraph_mark_step_begin()
            memory = self.build_memory_state(cond_pack, memory_info)
            self.pipeline.denoise(
                data_batch_packed=cond_pack,
                memory=memory,
            )
        if dual_kv_cache_uncond is not None:
            assert uncond_pack is not None
            uncond_pack.to_cuda()
            memory_info_uncond = {
                "dual_kv_cache": dual_kv_cache_uncond,
                "use_rolling_kv_cache": False,
                "use_ar_rolling": use_ar_rolling,
                "preserve_transfer_numerics": preserve_transfer_numerics,
                "post_saturation_static_compile": post_saturation_static_compile,
                "frame_idx": frame_idx,
                "write_gen_cache": True,
                "transfer_history_sink_tokens": transfer_history_sink_tokens,
                "transfer_history_max_tokens": transfer_history_max_tokens,
                "batched_ar": batched_ar,
            }
            if post_saturation_cuda_graph:
                run_ar_post_saturation_cuda_graph(
                    self,
                    kind="refresh",
                    branch="unconditional",
                    packed_seq=uncond_pack,
                    memory_info=memory_info_uncond,
                )
            elif forward_cuda_graph:
                run_ar_forward_cuda_graph(
                    self,
                    kind=forward_graph_kind,
                    branch="unconditional",
                    packed_seq=uncond_pack,
                    memory_info=memory_info_uncond,
                )
            else:
                torch.compiler.cudagraph_mark_step_begin()
                memory_uncond = self.build_memory_state(uncond_pack, memory_info_uncond)
                self.pipeline.denoise(
                    data_batch_packed=uncond_pack,
                    memory=memory_uncond,
                )

    # ---- CM:3233-3682: the AR samplers, the CFG combination and the per-frame denoise --------------------------------

    def _run_distilled_ar_sampler(
        self,
        velocity_fn: Any,
        initial_noise: torch.Tensor,  # [B,N_tokens_flat]
        *,
        seed: int | list[int],
        frame_idx: int | list[int],
        num_frames: int | None = None,
        distilled_num_steps: int | None = None,
        schedule_frame_idx: int | None = None,
    ) -> torch.Tensor:  # [B,N_tokens_flat]
        """Sample one AR unit, optionally separating its schedule and noise indices."""
        full_t_list = self._get_ar_distilled_timestep_schedule(
            distilled_num_steps,
            frame_idx=frame_idx if schedule_frame_idx is None else schedule_frame_idx,
            num_frames=num_frames,
        )  # [N_steps+1]
        sample_type = getattr(self.pipeline.config, "ar_distilled_sample_type", None)
        if sample_type is None:
            sample_type = self.pipeline.config.fixed_step_sampler_config.sample_type
        if sample_type not in {"sde", "ode"}:
            raise ValueError(f"Unsupported distilled sample_type: {sample_type!r}")
        max_timestep = float(self.pipeline.config.rectified_flow_inference_config.num_train_timesteps)
        x = initial_noise.float()  # [B,N_tokens_flat]
        # One asynchronous copy of the schedule instead of a synchronising host->device scalar per
        # step (same float32 rounding of the same Python values; the deltas are formed in double
        # precision exactly as the previous per-step ``torch.as_tensor(sigma_next - sigma_cur)``).
        sigmas = to_device_nonblocking(torch.tensor(full_t_list, dtype=torch.float32), x.device)  # [N_steps+1]
        sigma_deltas = to_device_nonblocking(
            torch.tensor([nxt - cur for cur, nxt in zip(full_t_list[:-1], full_t_list[1:])], dtype=torch.float32),
            x.device,
        )  # [N_steps]
        for step_idx, (sigma_cur, sigma_next) in enumerate(zip(full_t_list[:-1], full_t_list[1:])):
            timestep = torch.full(
                (x.shape[0], 1),
                sigma_cur * max_timestep,
                dtype=torch.float32,
                device=x.device,
            )  # [B,1]
            velocity = velocity_fn(x, timestep).float()  # [B,N_tokens_flat]
            sigma_cur_tensor = sigmas[step_idx]  # []
            x0_pred = x - sigma_cur_tensor * velocity  # [B,N_tokens_flat]
            if sigma_next == 0.0:
                x = x0_pred  # [B,N_tokens_flat]
                continue
            sigma_next_tensor = sigmas[step_idx + 1]  # []
            if sample_type == "ode":
                delta_sigma = sigma_deltas[step_idx]  # []
                x = x + delta_sigma * velocity  # [B,N_tokens_flat]
            elif sample_type == "sde":
                # Use a mixed seed so different frame/step pairs cannot collide
                # (e.g. frame 0 step 1 vs frame 1 step 0).
                # Start reinjection steps at one to avoid reusing the initial
                # frame-0 noise, which is also generated from ``seed``.
                if isinstance(seed, list):
                    if len(seed) != x.shape[0]:
                        raise ValueError(f"Expected {x.shape[0]} seeds, got {len(seed)}")
                    noise_rows = []
                    for sample_idx, sample_seed in enumerate(seed):
                        row_frame = frame_idx[sample_idx] if isinstance(frame_idx, (list, tuple)) else frame_idx
                        step_seed = int(sample_seed) + int(row_frame) * 1_000_003 + (int(step_idx) + 1) * 9_176
                        generator = torch.Generator(device=x.device).manual_seed(step_seed)
                        noise_row = torch.empty_like(x[sample_idx]).normal_(generator=generator)  # [N_tokens_flat]
                        noise_rows.append(noise_row)
                    noise = torch.stack(noise_rows, dim=0)  # [B,N_tokens_flat]
                else:
                    if isinstance(frame_idx, (list, tuple)):
                        raise ValueError("Per-row frame indices require a per-row seed list")
                    step_seed = int(seed) + int(frame_idx) * 1_000_003 + (int(step_idx) + 1) * 9_176
                    generator = torch.Generator(device=x.device).manual_seed(step_seed)
                    noise = torch.empty_like(x).normal_(generator=generator)  # [B,N_tokens_flat]
                x = (1.0 - sigma_next_tensor) * x0_pred + sigma_next_tensor * noise  # [B,N_tokens_flat]
            else:
                raise ValueError(f"Unsupported distilled sample_type: {sample_type!r}")
        return x  # [B,N_tokens_flat]

    def _set_ar_vision_noise(
        self,
        packed_seq: PackedSequence,
        vision_latent: torch.Tensor,  # [B,C,T,H,W]
        timestep: torch.Tensor,  # [B,1]
        *,
        batched: bool = False,
    ) -> None:
        """Set noisy vision items and their shared diffusion timestep."""
        assert packed_seq.vision is not None
        expected_items = vision_latent.shape[0] if batched else 1
        assert len(packed_seq.vision.tokens) == expected_items, (
            f"AR packing: expected {expected_items} vision items, got {len(packed_seq.vision.tokens)}"
        )
        if batched:
            packed_seq.vision.tokens = [
                vision_latent[sample_idx : sample_idx + 1].to(**self.pipeline.tensor_kwargs)
                for sample_idx in range(vision_latent.shape[0])
            ]  # list of [1,C,T,H,W]
        else:
            packed_seq.vision.tokens = [vision_latent.to(**self.pipeline.tensor_kwargs)]  # list[[B,C,T,H,W]]
        n_vision_patches = len(packed_seq.vision.mse_loss_indexes)
        packed_seq.vision.timesteps = (
            timestep.flatten()[0]
            .repeat(n_vision_patches)
            .to(device=self.pipeline.tensor_kwargs["device"], dtype=torch.float32)
        )  # [N_noisy_vision]

    def _predict_ar_velocity_with_cfg(
        self,
        *,
        noise_x: torch.Tensor,  # [B,N_tokens_flat]
        timestep: torch.Tensor,  # [B,1]
        vision_shape: torch.Size,
        packed_seq: PackedSequence,
        packed_seq_uncond: PackedSequence | None,
        guidance: float,
        normalize_cfg: bool,
        run_branch: _ARBranchRunner,
    ) -> torch.Tensor:  # [B,N_tokens_flat]
        """Run conditional branches and combine them with CFG."""
        expected_timestep_shape = (vision_shape[0], 1)
        assert timestep.shape == expected_timestep_shape, (
            f"Expected timestep shape {expected_timestep_shape}, got {tuple(timestep.shape)}."
        )
        noise_vision = noise_x.reshape(vision_shape)  # [B,C,T,H,W]
        cfgp_enabled = self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cfgp_enabled
        if cfgp_enabled:
            cfgp_rank = self.pipeline.parallel_dims.cfgp_rank
            cfgp_size = self.pipeline.parallel_dims.cfgp_size
            cfgp_group = self.pipeline.parallel_dims.cfgp_mesh.get_group()
            local_pack = packed_seq if cfgp_rank == 0 else packed_seq_uncond
            assert local_pack is not None
            branch: _ARBranch = "conditional" if cfgp_rank == 0 else "unconditional"
            local_velocity = run_branch(local_pack, noise_vision, timestep, branch).contiguous()  # [B,C,T,H,W]
            peer_velocity = torch.empty_like(local_velocity)  # [B,C,T,H,W]
            cfgp_peer = (cfgp_rank + 1) % cfgp_size
            requests = dist.batch_isend_irecv(
                [
                    dist.P2POp(op=dist.isend, tensor=local_velocity, group_peer=cfgp_peer, group=cfgp_group),
                    dist.P2POp(op=dist.irecv, tensor=peer_velocity, group_peer=cfgp_peer, group=cfgp_group),
                ]
            )
            for request in requests:
                request.wait()
            velocity_cond = local_velocity if cfgp_rank == 0 else peer_velocity  # [B,C,T,H,W]
            velocity_uncond = peer_velocity if cfgp_rank == 0 else local_velocity  # [B,C,T,H,W]
        else:
            velocity_cond = run_branch(packed_seq, noise_vision, timestep, "conditional")  # [B,C,T,H,W]
            if guidance == 1.0:
                return velocity_cond.flatten(start_dim=1)  # [B,N_tokens_flat]
            assert packed_seq_uncond is not None
            velocity_uncond = run_branch(packed_seq_uncond, noise_vision, timestep, "unconditional")  # [B,C,T,H,W]

        velocity = velocity_uncond + guidance * (velocity_cond - velocity_uncond)  # [B,C,T,H,W]
        if normalize_cfg:
            # Limit each sample to its conditional L2 norm without amplifying smaller predictions.
            norm_dims = (1, 2, 3, 4)
            cond_norm = torch.linalg.vector_norm(velocity_cond, dim=norm_dims, keepdim=True)  # [B,1,1,1,1]
            cfg_norm = torch.linalg.vector_norm(velocity, dim=norm_dims, keepdim=True)  # [B,1,1,1,1]
            scale = (cond_norm / (cfg_norm + 1e-8)).clamp(min=0.0, max=1.0)  # [B,1,1,1,1]
            velocity = velocity * scale  # [B,C,T,H,W]
        return velocity.flatten(start_dim=1)  # [B,N_tokens_flat]

    def _run_ar_sampler(
        self,
        velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        initial_noise: torch.Tensor,  # [B,N_tokens_flat]
        *,
        sampler_mode: str,
        num_steps: int,
        shift: float,
        seed: int | list[int],
        sample_idx: int | list[int],
        num_frames: int | None,
        distilled_num_steps: int | None,
        schedule_frame_idx: int | None = None,
    ) -> torch.Tensor:  # [B,N_tokens_flat]
        """Run the configured AR sampler for one frame or synchronized chunk."""
        if sampler_mode == "distilled":
            return self._run_distilled_ar_sampler(
                velocity_fn,
                initial_noise,
                seed=seed,
                frame_idx=sample_idx,
                num_frames=num_frames,
                distilled_num_steps=distilled_num_steps,
                schedule_frame_idx=schedule_frame_idx,
            )  # [B,N_tokens_flat]
        if isinstance(seed, list):
            raise ValueError("Batched AR currently supports only the distilled sampler")
        if sampler_mode == "rf" and self.pipeline.config.rectified_flow_inference_config.scheduler_type == "unipc":
            return self.sampler(
                velocity_fn,
                initial_noise,
                num_steps=num_steps,
                shift=shift,
                seed=seed + sample_idx,
            )  # [B,N_tokens_flat]
        if sampler_mode == "rf":

            def x0_fn(noise_x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
                timestep_rf = sigma * float(
                    self.pipeline.config.rectified_flow_inference_config.num_train_timesteps
                )  # [B]
                timestep_rf = timestep_rf.unsqueeze(0)  # [1,B]
                velocity = velocity_fn(noise_x, timestep_rf)  # [B,N_tokens_flat]
                return noise_x - sigma * velocity  # [B,N_tokens_flat]

            return self.sampler(
                x0_fn,
                initial_noise,
                num_steps=num_steps,
                sigma_max=80.0,
                sigma_min=0.002,
                solver_option="2ab",
            )  # [B,N_tokens_flat]
        raise ValueError(f"Unsupported sampler_mode: {sampler_mode!r}")

    @torch.no_grad()
    def generate_next_frame(
        self,
        packed_seq: PackedSequence,
        packed_seq_uncond: PackedSequence | None,
        curr_vision_latent: torch.Tensor,  # [B,C,T,H,W]
        curr_action_latent: torch.Tensor | None,  # [TCF,D] or None
        cond_text_tokens: list[int] | list[list[int]],
        uncond_text_tokens: list[int] | list[list[int]],
        gen_data_clean: GenerationDataClean,
        dual_kv_cache: list[DualKVCache],
        dual_kv_cache_uncond: list[DualKVCache] | None,
        guidance: float,
        num_steps: int,
        shift: float,
        seed: int | list[int],
        fps_vision_list: list[float],
        fps_action_list: list[float],
        frame_idx: int | list[int] | None = None,
        cache_frame_idx: int | None = None,
        num_frames: int | None = None,
        normalize_cfg: bool = False,
        sampler_mode: str = "rf",
        distilled_num_steps: int | None = None,
        use_ar_rolling_path: bool = False,
        preserve_transfer_numerics: bool = False,
        transfer_history_sink_tokens: int = 0,
        transfer_history_max_tokens: int | None = None,
        batched_ar: bool = False,
    ) -> torch.Tensor:
        """
        Denoise a single frame using AR generation with cumulative pack.

        This function is called iteratively by iter_samples_from_batch_autoregressive()
        to denoise each frame one at a time. The packed_seq parameter contains all
        previous frames plus the current frame, providing full temporal context.

        Args:
            packed_seq: PackedSequence containing [text][v0]...[v{frame_idx}] with current frame noisy
            curr_vision_latent: Current frame or chunk to denoise. Shape: (B, C, T, H, W).
            curr_action_latent: Action for current frame. Shape: (tcf, D) or None
            cond_text_tokens: Conditional text tokens for CFG
            uncond_text_tokens: Unconditional text tokens for CFG
            gen_data_clean: Generation data with FPS and metadata
            dual_kv_cache: Dual KV cache for conditional path
            dual_kv_cache_uncond: Dual KV cache for unconditional path. Required
                when ``guidance != 1.0`` without CFGP; unused under CFGP.
            guidance: CFG guidance weight. When ``guidance == 1.0`` (and CFGP is
                off), the unconditional forward is skipped.
            num_steps: Number of denoising steps
            shift: Time shift parameter
            seed: Random seed
            fps_vision_list: FPS list for vision tokens
            fps_action_list: FPS list for action tokens
            frame_idx: Current temporal frame/chunk index (default: 0).
            cache_frame_idx: Logical K/V-cache index. Defaults to ``frame_idx``;
                transfer uses an interleaved control/target index.
            num_frames: Total latent frame count for frame-aware distilled schedules.
            normalize_cfg: Normalize CFG output
            sampler_mode: ``"rf"`` for multi-step RF sampling, ``"distilled"`` for
                direct causal-distillation few-step sampling.
            distilled_num_steps: Optional debug truncation for distilled schedules.
            transfer_history_sink_tokens: Leading pinned Transfer-history tokens.
            transfer_history_max_tokens: Maximum recent Transfer-history suffix,
                or maximum total suffix when no sink tokens are configured.

        Returns:
            Denoised frame or chunk latent. Shape: (B, C, T, H, W).
        """
        # Handle None frame_idx as 0
        if frame_idx is None:
            frame_idx = 0
        if cache_frame_idx is None:
            if isinstance(frame_idx, list):
                raise ValueError("Per-row frame indices require an explicit cache_frame_idx")
            cache_frame_idx = frame_idx

        # packed_seq now passed as parameter, containing all frames up to current
        # No need to create pack here - it's maintained by the caller

        def cast_pack_action_tokens(pack: PackedSequence) -> None:
            """Keep action conditioning in the dtype expected by action2llm."""
            if pack.action is not None and pack.action.tokens:
                self.pipeline._cast_ar_action_tokens_to_projection_dtype(pack)

        # Helper to set noisy latents in pack. The pack holds one vision *item*
        # (a single clip) whose temporal extent is 1 frame (framewise) or
        # ``chunk_len`` frames (chunkwise); the whole chunk shares one timestep.
        def set_pack_noise(
            pack: PackedSequence,
            noise_x_vision: torch.Tensor,  # [B,C,T,H,W]
            timestep: torch.Tensor,  # [B,1]
        ) -> None:
            """Set noisy latents for the current frame/chunk in the pack (one vision item)."""
            if pack.vision is not None:
                InteractiveARGenerationOps._set_ar_vision_noise(
                    self,
                    pack,
                    noise_x_vision,
                    timestep,
                    batched=batched_ar,
                )

            if curr_action_latent is not None and pack.action is not None:
                # For action, we keep it clean (condition) - no noise added
                assert len(pack.action.tokens) == 1, (
                    f"AR packing: expected 1 action item, got {len(pack.action.tokens)}"
                )
                pack.action.tokens = [
                    curr_action_latent.to(device=self.pipeline.tensor_kwargs["device"], dtype=torch.float32)
                ]  # [TCF,D]
                # 1 entry per noisy action step (frame_token_stride=1 for action)
                n_action_steps = len(pack.action.mse_loss_indexes)
                pack.action.timesteps = torch.zeros(
                    n_action_steps,
                    device=self.pipeline.tensor_kwargs["device"],
                    dtype=torch.float32,
                )  # [N_noisy_action]

            cast_pack_action_tokens(pack)
            pack.to_cuda()

        # A final partial chunk cannot replay the full chunk's fixed-shape graph.
        # Keep its denoising eager, including the decoder layers, rather than
        # compiling/capturing a second shape used only for the tail.
        eager_post_saturation_tail = (
            is_ar_post_saturation_cuda_graph_frame(self, cache_frame_idx)
            and curr_vision_latent.shape[2] < self.config.teacher_forcing_frames_per_chunk
        )
        if eager_post_saturation_tail:
            log.info(
                f"[AR inference] eager post-saturation tail at frame {frame_idx}: "
                f"{curr_vision_latent.shape[2]} / {self.config.teacher_forcing_frames_per_chunk} latent frames"
            )

        # Define velocity function for denoising
        # KV cache enabled: retrieve previous frames' K/V, don't store until final step
        def velocity_fn(
            noise_x: torch.Tensor,  # [B,N_tokens_flat]
            timestep: torch.Tensor,  # [B,1]
        ) -> torch.Tensor:  # [B,N_tokens_flat]
            """
            Velocity function for sampler.

            Computes velocity prediction for the current noisy latent at given timestep.
            Handles both conditional (with text) and unconditional (without text) forward passes
            for Classifier-Free Guidance (CFG).
            """
            cfgp_enabled = self.pipeline.parallel_dims is not None and self.pipeline.parallel_dims.cfgp_enabled
            # AR path selection (single ``attention_AR_gen_only`` kernel
            # for all inference modes):
            #
            # - frame_idx == 0: dynamic-shape ``ARMemoryState`` seeds
            #   the und cache.  At i2v/forward_dynamics the prefill
            #   above already handled frame 0, so this branch is unused
            #   there.
            # - frame_idx > 0 with compile + CG: static-shape
            #   ``ARMemoryState(for_cuda_graphs=True)`` (signalled via
            #   ``use_ar_rolling=True``).  Constant shapes across frames
            #   so a single CUDA-graph capture replays.  The attention
            #   itself is the same ``attention_AR_gen_only`` function;
            #   it picks the static-shape branch when the memory_value
            #   carries a preallocated gen buffer.
            # - frame_idx > 0 without CG (eager or compile-only):
            #   dynamic-shape ``ARMemoryState`` (``use_ar_rolling=False``).
            #
            use_ar_rolling = use_ar_rolling_path and cache_frame_idx > 0
            post_saturation_static_compile = (
                is_ar_post_saturation_static_compile_frame(self, cache_frame_idx) and not eager_post_saturation_tail
            )
            post_saturation_cuda_graph = (
                is_ar_post_saturation_cuda_graph_frame(self, cache_frame_idx) and not eager_post_saturation_tail
            )
            forward_cuda_graph = use_ar_rolling and not cfgp_enabled and uses_ar_forward_cuda_graph(self)

            def run_branch(
                pack: PackedSequence,
                noise_vision: torch.Tensor,  # [B,C,T,H,W]
                branch_timestep: torch.Tensor,  # [B,1]
                branch: _ARBranch,
            ) -> torch.Tensor:  # [B,C,T,H,W]
                set_pack_noise(pack, noise_vision, branch_timestep)
                if cfgp_enabled or branch == "conditional":
                    branch_cache = dual_kv_cache
                else:
                    assert dual_kv_cache_uncond is not None, (
                        "dual_kv_cache_uncond required when guidance != 1.0 without CFGP"
                    )
                    branch_cache = dual_kv_cache_uncond
                memory_info = {
                    "dual_kv_cache": branch_cache,
                    "use_rolling_kv_cache": False,
                    "use_ar_rolling": use_ar_rolling,
                    "preserve_transfer_numerics": preserve_transfer_numerics,
                    "post_saturation_static_compile": post_saturation_static_compile,
                    "frame_idx": cache_frame_idx,
                    # Do not persist noisy current-frame K/V from intermediate
                    # denoising steps into the rolling AR cache. The clean frame
                    # is written exactly once after sampling finishes.
                    "write_gen_cache": False,
                    "transfer_history_sink_tokens": transfer_history_sink_tokens,
                    "transfer_history_max_tokens": transfer_history_max_tokens,
                    "batched_ar": batched_ar,
                }
                if not cfgp_enabled and post_saturation_cuda_graph:
                    output = run_ar_post_saturation_cuda_graph(
                        self,
                        kind="denoise",
                        branch=branch,
                        packed_seq=pack,
                        memory_info=memory_info,
                    )
                elif forward_cuda_graph:
                    output = run_ar_forward_cuda_graph(
                        self,
                        kind=f"denoise:{transfer_history_max_tokens}",
                        branch=branch,
                        packed_seq=pack,
                        memory_info=memory_info,
                    )
                else:
                    torch.compiler.cudagraph_mark_step_begin()
                    memory = self.build_memory_state(pack, memory_info)
                    output = self.pipeline.denoise(data_batch_packed=pack, memory=memory)
                return torch.stack(output["preds_vision"])  # [B,C,T,H,W]

            return InteractiveARGenerationOps._predict_ar_velocity_with_cfg(
                self,
                noise_x=noise_x,
                timestep=timestep,
                vision_shape=curr_vision_latent.shape,
                packed_seq=packed_seq,
                packed_seq_uncond=packed_seq_uncond,
                guidance=guidance,
                normalize_cfg=normalize_cfg,
                run_branch=run_branch,
            )  # [B,N_tokens_flat]

        # Initialize noise
        initial_noise = curr_vision_latent.flatten(start_dim=1)  # [B,N_tokens_flat]

        denoised_flat = InteractiveARGenerationOps._run_ar_sampler(
            self,
            velocity_fn,
            initial_noise,
            sampler_mode=sampler_mode,
            num_steps=num_steps,
            shift=shift,
            seed=seed,
            sample_idx=frame_idx,
            num_frames=num_frames,
            distilled_num_steps=distilled_num_steps,
        )  # [B,N_tokens_flat]

        # Reshape to frame shape
        denoised_frame = denoised_flat.reshape(curr_vision_latent.shape)  # [B,C,T,H,W]

        return denoised_frame
