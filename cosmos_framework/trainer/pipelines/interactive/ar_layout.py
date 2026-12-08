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

"""Shared RGB and joint RGB/LiDAR multiview Transfer autoregressive backends and replay context."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.runtime.manifests.interactive.mot import (
    MemoryState,
    MultiviewTransferARMemoryLayout,
    build_multiview_transfer_ar_memory_layout,
)
from cosmos_framework.runtime.manifests.interactive.mot import (
    multiview_conditioned_prefix_length as multiview_conditioned_prefix_length,
)

if TYPE_CHECKING:
    pass

_ARBranch = Literal["conditional", "unconditional"]


class MultiviewTransferARHost(Protocol):
    """Model surface required by the shared multiview Transfer AR backend."""

    config: Any
    llm_special_tokens: dict[str, int]
    net: torch.nn.Module
    parallel_dims: Any
    tensor_kwargs: dict[str, Any]
    tokenizer_vision_gen: Any

    def pack_input_sequence(
        self,
        sequence_plans: list[SequencePlan],
        input_text_indexes: list[list[int]],
        gen_data_clean: GenerationDataClean,
        input_timesteps: torch.Tensor,
        include_end_of_generation_token: bool = False,
        skip_text_tokens: bool = False,
        initial_mrope_temporal_offset: int | float = 0,
    ) -> PackedSequence: ...

    def _cast_generated_tokens_to_precision(self, packed_sequence: PackedSequence) -> None: ...

    def denoise(
        self,
        net: torch.nn.Module | None = None,
        data_batch_packed: PackedSequence | None = None,
        memory: MemoryState | None = None,
        video_temporal_causal: bool | None = None,
    ) -> dict[str, Any]: ...


from cosmos_framework.runtime.manifests.interactive.mot import (
    MultiviewTransferARKVCache,
    MultiviewTransferARReplayContext,
    MultiviewTransferARSession,
)


class MultiviewTransferARGeometry:
    """Source AR layout/cache geometry over the borrowed original host surface."""

    host: MultiviewTransferARHost

    def create_session(
        self,
        *,
        prefill_pack: PackedSequence,
        num_views: int,
        frames_per_view: int,
        condition_count: int,
        cfg_active: bool,
        cfgp_enabled: bool,
        text_view_ids: list[int] | None = None,
    ) -> MultiviewTransferARSession:
        """Allocate backend state from a validated prefill pack."""
        if prefill_pack.vision is None or len(prefill_pack.vision.token_shapes) != 2:
            raise ValueError("Multiview transfer AR requires packed [control, target] vision metadata.")
        flex_backend = getattr(self.host.net, "flex_backend", None)
        maskless_replay = getattr(self.host.net, "teacher_forcing_maskless", False)
        if flex_backend is None and not maskless_replay:
            raise ValueError("Multiview transfer AR requires an initialized FlexAttention backend.")
        if text_view_ids is not None and text_view_ids != list(range(num_views)):
            raise ValueError(
                f"Multiview transfer AR text must cover camera-major views {list(range(num_views))}, "
                f"got {text_view_ids}."
            )
        control_shape, target_shape = prefill_pack.vision.token_shapes
        total_memory_tokens = control_shape[0] * control_shape[1] * control_shape[2]
        total_memory_tokens += target_shape[0] * target_shape[1] * target_shape[2]
        kv_alignment = 1 if maskless_replay else int(flex_backend.block_size[1])
        memory_seq_len = ((total_memory_tokens + kv_alignment - 1) // kv_alignment) * kv_alignment
        target_condition_ranges = [(0, condition_count)] if condition_count else []
        num_layers = int(self.host.net.num_hidden_layers)  # type: ignore[attr-defined]
        return MultiviewTransferARSession(
            token_shapes=tuple(prefill_pack.vision.token_shapes),
            target_condition_mask=prefill_pack.vision.condition_mask[1],  # [V*T,1,1]
            num_views=num_views,
            frames_per_view=frames_per_view,
            frames_per_chunk=int(self.host.config.teacher_forcing_frames_per_chunk),
            condition_count=condition_count,
            memory_seq_len=memory_seq_len,
            control_frame_ranges=[],
            target_condition_frame_ranges=target_condition_ranges,
            history_frame_ranges=[],
            conditional_cache=[None] * num_layers,
            unconditional_cache=[None] * num_layers if cfg_active and not cfgp_enabled else None,
            cfg_active=cfg_active,
            cfgp_enabled=cfgp_enabled,
            text_view_ids=tuple(text_view_ids) if text_view_ids is not None else None,
            target_view_ids=prefill_pack.vision_view_ids[1]
            if prefill_pack.vision_view_ids is not None
            else None,  # [V]
        )

    @staticmethod
    def _current_pack_text_tokens(
        text_tokens: list[list[int]],
        text_view_ids: tuple[int, ...] | None,
    ) -> list[int] | list[list[int]]:
        """Restore the sample-level or per-view AR text payload shape."""
        if text_view_ids is None:
            if len(text_tokens) != 1:
                raise ValueError(f"Sample-level multiview AR text requires one caption, got {len(text_tokens)}.")
            return text_tokens[0]
        if len(text_tokens) != len(text_view_ids):
            raise ValueError(
                f"Per-view multiview AR text carries {len(text_tokens)} captions but {len(text_view_ids)} view IDs."
            )
        return text_tokens

    @staticmethod
    def build_memory_layout(session: MultiviewTransferARSession) -> MultiviewTransferARMemoryLayout:
        """Resolve the current fixed-slot replay memory layout."""
        return build_multiview_transfer_ar_memory_layout(
            token_shapes=list(session.token_shapes),
            target_condition_mask=session.target_condition_mask,
            num_views=session.num_views,
            frames_per_chunk=session.frames_per_chunk,
            control_frame_ranges=session.control_frame_ranges,
            target_condition_frame_ranges=session.target_condition_frame_ranges,
            history_frame_ranges=session.history_frame_ranges,
            memory_seq_len=session.memory_seq_len,
            device=session.target_condition_mask.device,
        )

    @staticmethod
    def merge_memory(
        *,
        destination: MultiviewTransferARKVCache,
        source: MultiviewTransferARKVCache,
        cache_indexes: torch.Tensor,  # [S_write]
    ) -> None:
        """Copy selected fixed-slot K/V from a scratch no-memory clean pass."""
        if len(destination) != len(source):
            raise ValueError(f"Expected matching cache layers, got {len(destination)} and {len(source)}.")
        for layer_idx, source_kv in enumerate(source):
            if source_kv is None:
                raise ValueError(f"Clean replay did not capture K/V for layer {layer_idx}.")
            source_k, source_v = source_kv
            destination_kv = destination[layer_idx]
            if destination_kv is None:
                destination_k = torch.zeros_like(source_k)  # [1,S_memory,H_kv,D]
                destination_v = torch.zeros_like(source_v)  # [1,S_memory,H_kv,D]
                destination[layer_idx] = (destination_k, destination_v)
            else:
                destination_k, destination_v = destination_kv
            layer_cache_indexes = cache_indexes.to(device=source_k.device, dtype=torch.long)  # [S_write]
            selected_k = torch.index_select(source_k, 1, layer_cache_indexes)  # [1,S_write,H_kv,D]
            selected_v = torch.index_select(source_v, 1, layer_cache_indexes)  # [1,S_write,H_kv,D]
            destination_k.index_copy_(1, layer_cache_indexes, selected_k)  # [1,S_memory,H_kv,D]
            destination_v.index_copy_(1, layer_cache_indexes, selected_v)  # [1,S_memory,H_kv,D]

    @staticmethod
    def slice_chunk(
        vision_tokens: torch.Tensor,  # [1,C,V*T,H,W]
        *,
        num_views: int,
        frames_per_view: int,
        chunk_start: int,
        chunk_end: int,
    ) -> torch.Tensor:  # [1,C,V*chunk_len,H,W]
        """Slice one synchronized camera-major chunk from every view."""
        if vision_tokens.ndim != 5 or vision_tokens.shape[0] != 1:
            raise ValueError(f"Expected [1,C,V*T,H,W] latents, got shape {tuple(vision_tokens.shape)}.")
        if num_views < 1 or vision_tokens.shape[2] != num_views * frames_per_view:
            raise ValueError(
                f"Expected camera-major latent_t={num_views * frames_per_view}, got {vision_tokens.shape[2]}."
            )
        if not 0 <= chunk_start < chunk_end <= frames_per_view:
            raise ValueError(f"Invalid synchronized chunk [{chunk_start},{chunk_end}) for T={frames_per_view}.")
        return torch.cat(
            [
                vision_tokens[
                    :,
                    :,
                    view_idx * frames_per_view + chunk_start : view_idx * frames_per_view + chunk_end,
                ]
                for view_idx in range(num_views)
            ],
            dim=2,
        )  # [1,C,V*chunk_len,H,W]

    @staticmethod
    def scatter_chunk(
        destination: torch.Tensor,  # [1,C,V*T,H,W]
        chunk: torch.Tensor,  # [1,C,V*chunk_len,H,W]
        *,
        num_views: int,
        frames_per_view: int,
        chunk_start: int,
        chunk_end: int,
    ) -> None:
        """Write one synchronized camera-major chunk into its per-view ranges."""
        chunk_len = chunk_end - chunk_start
        if destination.ndim != 5 or destination.shape[2] != num_views * frames_per_view:
            raise ValueError(f"Invalid multiview destination shape {tuple(destination.shape)}.")
        if chunk.ndim != 5 or chunk.shape[2] != num_views * chunk_len:
            raise ValueError(f"Invalid multiview chunk shape {tuple(chunk.shape)}.")
        for view_idx in range(num_views):
            source_start = view_idx * chunk_len
            target_start = view_idx * frames_per_view + chunk_start
            destination[:, :, target_start : target_start + chunk_len].copy_(
                chunk[:, :, source_start : source_start + chunk_len]
            )  # [1,C,chunk_len,H,W]

    @staticmethod
    def snapshot_replay_context(
        session: MultiviewTransferARSession,
        *,
        text_tokens: list[list[int]],
        fps_vision: list[float],
    ) -> MultiviewTransferARReplayContext:
        """Snapshot layout metadata while sharing the detached cache storage."""
        return MultiviewTransferARReplayContext(
            cache=session.conditional_cache,
            token_shapes=session.token_shapes,
            target_condition_mask=session.target_condition_mask,
            num_views=session.num_views,
            frames_per_view=session.frames_per_view,
            frames_per_chunk=session.frames_per_chunk,
            condition_count=session.condition_count,
            history_frame_ranges=tuple(session.history_frame_ranges),
            memory_seq_len=session.memory_seq_len,
            text_tokens=tuple(tuple(tokens) for tokens in text_tokens),
            fps_vision=tuple(fps_vision),
            text_view_ids=session.text_view_ids,
            target_view_ids=session.target_view_ids,
        )


class InteractiveARScheduleOps:
    """One source few-step schedule body over the caller's existing config (read from the host's ``pipeline``)."""

    pipeline: Any

    def _get_ar_distilled_timestep_schedule(
        self,
        distilled_num_steps: int | None = None,
        frame_idx: int | None = None,
        num_frames: int | None = None,
    ) -> list[float]:
        """Return the causal-distillation few-step sigma schedule used by AR inference."""
        del frame_idx, num_frames
        sampler_cfg = self.pipeline.config.fixed_step_sampler_config
        full_t_list = list(sampler_cfg.t_list)
        if not full_t_list:
            raise ValueError("fixed_step_sampler_config.t_list must not be empty")
        if full_t_list[-1] != 0.0:
            full_t_list = full_t_list + [0.0]
        if distilled_num_steps is not None:
            if distilled_num_steps < 1:
                raise ValueError(f"distilled_num_steps must be >= 1, got {distilled_num_steps}")
            if distilled_num_steps < len(full_t_list) - 1:
                full_t_list = full_t_list[:distilled_num_steps] + [0.0]
        if len(full_t_list) < 2:
            raise ValueError("fixed_step_sampler_config.t_list must contain a nonzero sigma")
        return [float(t) for t in full_t_list]
