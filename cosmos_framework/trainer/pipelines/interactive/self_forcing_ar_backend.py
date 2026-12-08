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

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.runtime.manifests.interactive.mot import (
    MultiviewARMemoryState,
    MultiviewTransferARCurrentRole,
    MultiviewTransferARMemoryLayout,
)

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.interactive.pipeline import InteractiveMoTPipeline

_ARBranch = Literal["conditional", "unconditional"]


from cosmos_framework.runtime.manifests.interactive.mot import (
    MultiviewTransferARKVCache,
    MultiviewTransferARReplayContext,
    MultiviewTransferARSession,
)
from cosmos_framework.trainer.pipelines.interactive.ar_layout import MultiviewTransferARGeometry


class MultiviewTransferARBackend(MultiviewTransferARGeometry):
    """Original training AR session driver; the live Pipeline owns packing and forward operations."""

    host: InteractiveMoTPipeline

    def __init__(self, host: InteractiveMoTPipeline) -> None:
        self.host = host

    def build_prefill_pack(
        self,
        *,
        sequence_plans: list[SequencePlan],
        gen_data_clean: GenerationDataClean,
        text_tokens: list[list[int]],
        materialized_target_frame_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> PackedSequence:
        return self.host._mv_ar_build_prefill_pack(
            self,
            sequence_plans=sequence_plans,
            gen_data_clean=gen_data_clean,
            text_tokens=text_tokens,
            materialized_target_frame_ranges=materialized_target_frame_ranges,
        )

    def build_current_pack(
        self,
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
        return self.host._mv_ar_build_current_pack(
            self,
            vision_latent=vision_latent,
            text_tokens=text_tokens,
            text_view_ids=text_view_ids,
            fps_vision=fps_vision,
            num_views=num_views,
            frames_per_view=frames_per_view,
            chunk_start=chunk_start,
            memory_layout=memory_layout,
            current_role=current_role,
            vision_view_ids=vision_view_ids,
        )

    def capture_memory(
        self,
        *,
        pack: PackedSequence,
        cache: MultiviewTransferARKVCache,
        memory_seq_len: int,
        write_indexes: torch.Tensor,  # [S_write]
        write_offset: int,
        cache_write_indexes: torch.Tensor | None = None,  # [S_write] or None
    ) -> None:
        return self.host._mv_ar_capture_memory(
            self,
            pack=pack,
            cache=cache,
            memory_seq_len=memory_seq_len,
            write_indexes=write_indexes,
            write_offset=write_offset,
            cache_write_indexes=cache_write_indexes,
        )

    def capture_prefill(
        self,
        *,
        session: MultiviewTransferARSession,
        pack: PackedSequence,
        destination: MultiviewTransferARKVCache,
        memory_layout: MultiviewTransferARMemoryLayout,
    ) -> None:
        return self.host._mv_ar_capture_prefill(
            self, session=session, pack=pack, destination=destination, memory_layout=memory_layout
        )

    def prime_control_cache(
        self,
        *,
        session: MultiviewTransferARSession,
        sequence_plans: list[SequencePlan],
        gen_data_clean: GenerationDataClean,
        conditional_text_tokens: list[list[int]],
        unconditional_text_tokens: list[list[int]] | None,
    ) -> None:
        """Capture control/condition K/V against the currently materialized target history."""
        session.control_frame_ranges[:] = [(0, session.frames_per_view)]
        conditional_pack = self.build_prefill_pack(
            sequence_plans=sequence_plans,
            gen_data_clean=gen_data_clean,
            text_tokens=conditional_text_tokens,
            materialized_target_frame_ranges=session.history_frame_ranges,
        )
        unconditional_pack = None
        if session.cfg_active:
            if unconditional_text_tokens is None:
                raise ValueError("CFG multiview transfer AR requires unconditional text tokens.")
            unconditional_pack = self.build_prefill_pack(
                sequence_plans=sequence_plans,
                gen_data_clean=gen_data_clean,
                text_tokens=unconditional_text_tokens,
                materialized_target_frame_ranges=session.history_frame_ranges,
            )
        self.capture_control_cache(
            session=session,
            conditional_pack=conditional_pack,
            unconditional_pack=unconditional_pack,
        )

    def capture_control_cache(
        self,
        *,
        session: MultiviewTransferARSession,
        conditional_pack: PackedSequence,
        unconditional_pack: PackedSequence | None,
    ) -> None:
        """Capture already-built control prefills into every active branch cache."""
        session.control_frame_ranges[:] = [(0, session.frames_per_view)]
        memory_layout = self.build_memory_layout(session)
        if session.cfgp_enabled:
            local_pack = conditional_pack if int(self.host.parallel_dims.cfgp_rank) == 0 else unconditional_pack
            if local_pack is None:
                raise RuntimeError("CFGP multiview transfer AR is missing its rank-local prefill pack.")
            self.capture_prefill(
                session=session,
                pack=local_pack,
                destination=session.conditional_cache,
                memory_layout=memory_layout,
            )
            return
        self.capture_prefill(
            session=session,
            pack=conditional_pack,
            destination=session.conditional_cache,
            memory_layout=memory_layout,
        )
        if session.unconditional_cache is not None:
            if unconditional_pack is None:
                raise RuntimeError("CFG multiview transfer AR is missing its unconditional prefill pack.")
            self.capture_prefill(
                session=session,
                pack=unconditional_pack,
                destination=session.unconditional_cache,
                memory_layout=memory_layout,
            )

    def make_memory(
        self,
        session: MultiviewTransferARSession,
        *,
        branch: _ARBranch = "conditional",
    ) -> MultiviewARMemoryState:
        return self.host._mv_ar_make_memory(self, session=session, branch=branch)

    def commit_clean_chunk(
        self,
        *,
        session: MultiviewTransferARSession,
        denoised_chunk: torch.Tensor,  # [1,C,V*chunk_len,H,W]
        chunk_start: int,
        chunk_end: int,
        conditional_text_tokens: list[list[int]],
        unconditional_text_tokens: list[list[int]] | None,
        fps_vision: list[float],
    ) -> None:
        """Write one finalized target chunk into branch caches and advance history."""
        memory_layout = self.build_memory_layout(session)
        conditional_pack = self.build_current_pack(
            vision_latent=denoised_chunk,
            text_tokens=conditional_text_tokens,
            text_view_ids=session.text_view_ids,
            vision_view_ids=session.target_view_ids,
            fps_vision=fps_vision,
            num_views=session.num_views,
            frames_per_view=session.frames_per_view,
            chunk_start=chunk_start,
            memory_layout=memory_layout,
            current_role="clean_target",
        )
        unconditional_pack = None
        if session.cfg_active:
            if unconditional_text_tokens is None:
                raise ValueError("CFG multiview transfer AR requires unconditional text tokens.")
            unconditional_pack = self.build_current_pack(
                vision_latent=denoised_chunk,
                text_tokens=unconditional_text_tokens,
                text_view_ids=session.text_view_ids,
                vision_view_ids=session.target_view_ids,
                fps_vision=fps_vision,
                num_views=session.num_views,
                frames_per_view=session.frames_per_view,
                chunk_start=chunk_start,
                memory_layout=memory_layout,
                current_role="clean_target",
            )
        target_shape = session.token_shapes[1]
        chunk_len = chunk_end - chunk_start
        spatial_tokens = target_shape[1] * target_shape[2]
        chunk_token_count = session.num_views * chunk_len * spatial_tokens
        write_indexes = torch.arange(
            chunk_token_count,
            device=session.target_condition_mask.device,
            dtype=torch.long,
        )  # [chunk_tokens]
        cache_write_indexes = memory_layout.target_cache_token_indexes((chunk_start, chunk_end))  # [chunk_tokens]
        if session.cfgp_enabled:
            local_pack = conditional_pack if int(self.host.parallel_dims.cfgp_rank) == 0 else unconditional_pack
            if local_pack is None:
                raise RuntimeError("CFGP multiview transfer AR is missing its rank-local clean chunk pack.")
            self.capture_memory(
                pack=local_pack,
                cache=session.conditional_cache,
                memory_seq_len=session.memory_seq_len,
                write_indexes=write_indexes,
                write_offset=0,
                cache_write_indexes=cache_write_indexes,
            )
        else:
            self.capture_memory(
                pack=conditional_pack,
                cache=session.conditional_cache,
                memory_seq_len=session.memory_seq_len,
                write_indexes=write_indexes,
                write_offset=0,
                cache_write_indexes=cache_write_indexes,
            )
            if session.unconditional_cache is not None:
                if unconditional_pack is None:
                    raise RuntimeError("CFG multiview transfer AR is missing its unconditional clean chunk pack.")
                self.capture_memory(
                    pack=unconditional_pack,
                    cache=session.unconditional_cache,
                    memory_seq_len=session.memory_seq_len,
                    write_indexes=write_indexes,
                    write_offset=0,
                    cache_write_indexes=cache_write_indexes,
                )
        session.history_frame_ranges.append((chunk_start, chunk_end))

    def build_replay_pack_and_memory(
        self,
        *,
        context: MultiviewTransferARReplayContext,
        vision_latent: torch.Tensor,  # [1,C,V*chunk_len,H,W]
        chunk_start: int,
        timestep: float,
    ) -> tuple[PackedSequence, MultiviewARMemoryState]:
        return self.host._mv_ar_build_replay_pack_and_memory(
            self, context=context, vision_latent=vision_latent, chunk_start=chunk_start, timestep=timestep
        )
