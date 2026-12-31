# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""One-vision-call ``Qwen3VLModel`` / ``Qwen3VLMoeModel`` forward for FSDP training.

Under FSDP, every rank must call ``self.visual(...)`` the same number of times each forward step so
that the vision tower's all-gathers stay in sync. The forward built here encodes image and video
inputs together in one visual call, and pushes a lightweight dummy image (16x16 zeros) through the
full ViT -> merger -> deepstack pipeline for a text-only batch, slicing its outputs to ``[0:0]`` so
they carry ``grad_fn`` but contribute no features.

The forward is installed on one backbone instance, never as the class default: a decode step with a
KV cache would otherwise pay a dummy vision call every step. It serves the framework-native dense and
MoE backbones (any installed Transformers) and the Transformers 4.57 ``Qwen3VLModel`` /
``Qwen3VLMoeModel``. The module imports no attention backend or model family, so it stays cheap to
import on either path.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import torch
import transformers
from transformers.cache_utils import Cache
from transformers.utils.import_utils import is_torchdynamo_compiling

from cosmos_framework.model.reasoner.qwen3_vl.utils import insert_placeholder_rows
from cosmos_framework.parallelism.vlm_context_parallel import (
    local_token_span,
    shard_decoder_inputs,
)

# (module, class) identities of the framework-native backbones. Matched by name so that installing on
# the dense backbone does not import the MoE module (and the reverse).
_NATIVE_BACKBONES: frozenset[tuple[str, str]] = frozenset(
    {
        ("cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl", "Qwen3VLModel"),
        ("cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe", "Qwen3VLMoeModel"),
    }
)
# The Transformers backbones' forward is the 4.57 one this builder replaces.
_TRANSFORMERS_VERSION_PREFIX = "4.57."


DUMMY_GRID = (16, 16)
# Batch key suffix of a CP data-window pack's per-rank pixel row counts, one per pixel key (``[cp_size]`` int64):
# the loader lays a pack's pixel rows out rank by rank, and its owner sends each CP rank its block at its slot.
CP_WINDOW_ROWS_SUFFIX = "_cp_window_rows"


def _dummy_visual_inputs(visual: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """A 16x16 all-zero image for a vision call that must run but contributes no features."""
    dummy_h, dummy_w = DUMMY_GRID
    dummy_pixels = torch.zeros(
        dummy_h * dummy_w,
        visual.config.temporal_patch_size * visual.config.patch_size**2 * 3,
        device=device,
        dtype=visual.dtype,
    )  # [N_dummy_patch,D]
    dummy_thw = torch.tensor([[1, dummy_h, dummy_w]], device=device)  # [1,3]
    return dummy_pixels, dummy_thw


def frame_layout(
    grid_thw: torch.Tensor, merge_size: int, num_frames: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Patches and merged visual tokens per frame ``([N_frame], [N_frame])``, in the vision tower's frame order.

    Computed once per row and passed to :func:`plan_cp_vision_frames` and :func:`select_frame_mask`. ``num_frames``
    (the sum of the grids' frame counts), when the caller has it on the host, saves reading it from the device.
    """
    frame_patches = torch.repeat_interleave(
        grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0], output_size=num_frames
    )  # [N_frame]
    return frame_patches, frame_patches // merge_size**2


def select_frame_mask(
    grid_thw: torch.Tensor,  # [N_media,3]
    frame_selected: torch.Tensor,  # [N_frame] bool
    frame_patches: torch.Tensor,  # [N_frame]
    frame_tokens: torch.Tensor,  # [N_frame]
    num_tokens: int,
    num_patches: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Patch mask, visual-token mask and sub-grid of a frame selection (one rank's row of :func:`plan_cp_vision_frames`).

    A frame (one temporal step of one media item) is the unit the vision tower treats independently:
    attention runs within a frame and position embeddings depend only on the frame's height and width.
    Encoding a subset of frames therefore reproduces those frames' features of the full encode.

    Returns ``(patch_selected, token_selected, selected_grid_thw)``: boolean masks over the patch rows
    ``[N_patch]`` and the visual tokens ``[N_visual]`` of the selected frames, and the grid of the selection
    ``[N_selected_media,3]`` (each media item keeps its height and width and counts its selected frames).

    ``frame_patches`` and ``frame_tokens`` come from :func:`frame_layout`. ``num_tokens`` and ``num_patches``
    are the visual-token count ``N_visual`` and patch-row count ``N_patch`` that ``grid_thw`` describes;
    passing them sizes the masks without a host sync.
    """
    frames = grid_thw[:, 0]  # [N_media]
    num_frames = frame_selected.shape[0]
    media_of_frame = torch.repeat_interleave(
        torch.arange(grid_thw.shape[0], device=grid_thw.device), frames, output_size=num_frames
    )
    selected_frames = torch.zeros_like(frames).index_add_(0, media_of_frame, frame_selected.to(frames.dtype))
    kept = selected_frames > 0  # [N_media]
    selected_grid_thw = torch.cat([selected_frames[kept, None], grid_thw[kept, 1:]], dim=1)  # [N_selected_media,3]
    # Each merged token covers a complete spatial merge block, including when the
    # loader has already cropped the input pixels to the local span.
    patch_selected = torch.repeat_interleave(frame_selected, frame_patches, output_size=num_patches)  # [N_patch]
    token_selected = torch.repeat_interleave(frame_selected, frame_tokens, output_size=num_tokens)  # [N_visual]
    return patch_selected, token_selected, selected_grid_thw


def plan_balanced_frames(
    frame_patches: list[int],
    frame_owner_tokens: list[list[int]],
    cp_size: int,
    attention_patches: float,
    slack: float = 0.02,
) -> list[int]:
    """Assign frames to the ranks of a CP group so that vision cost is balanced (deterministic).

    Every rank of the group calls this with identical inputs and gets the identical plan, so no
    communication is needed to agree on it.

    Args:
        frame_patches: Patches per frame, in the vision tower's frame order.
        frame_owner_tokens: Per frame, how many of its visual tokens fall in each rank's span.
        cp_size: CP group size.
        attention_patches: Frame size (patches) at which attention cost equals the linear layers' cost;
            a frame of ``p`` patches costs ``p * (1 + p / attention_patches)``.
        slack: A frame stays on its owner (the rank holding most of its tokens) while that keeps the
            owner within ``(1 + slack)`` of the even share; otherwise it goes to the least-loaded rank.

    Returns:
        The rank that encodes each frame.
    """
    costs = [p * (1.0 + p / attention_patches) for p in frame_patches]
    owners = [max(range(cp_size), key=lambda r: (counts[r], -r)) for counts in frame_owner_tokens]
    limit = sum(costs) / cp_size * (1.0 + slack)
    load = [0.0] * cp_size
    assign = [0] * len(costs)
    for frame in sorted(range(len(costs)), key=lambda f: (-costs[f], f)):
        rank = owners[frame]
        if load[rank] + costs[frame] > limit:
            rank = min(range(cp_size), key=lambda r: (load[r], r))
        assign[frame] = rank
        load[rank] += costs[frame]
    return assign


def _gather_selected_patches(
    pixel_values_list: list[torch.Tensor], patch_selected: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:  # [N_selected_patch,D]
    """Select patch rows per input tensor, without concatenating the whole row's pixels first."""
    parts = []
    start = 0
    for pixels in pixel_values_list:
        count = pixels.shape[0]
        parts.append(pixels[patch_selected[start : start + count]])
        start += count
    return torch.cat(parts, dim=0).type(dtype)


def attention_patches(vision_config: Any) -> float:
    """Frame size (patches) at which a ViT block's attention FLOPs equal its linear-layer FLOPs."""
    config = vision_config
    hidden = int(config.hidden_size)
    intermediate = int(getattr(config, "intermediate_size", 4 * hidden))
    linear = 2 * (4 * hidden * hidden + 2 * hidden * intermediate)  # qkv+proj, MLP up+down, per patch
    return linear / (4.0 * hidden)  # attention: QK^T and AV, 4*n*hidden per patch


def plan_cp_vision_frames(
    grid_thw: torch.Tensor,  # [N_media,3]
    positions: torch.Tensor,  # [N_visual] row position of each visual token, vision output order
    span_length: int,
    cp_size: int,
    frame_patches: torch.Tensor,  # [N_frame]
    frame_tokens: torch.Tensor,  # [N_frame]
    balanced_attention_patches: float | None,
) -> torch.Tensor:  # [cp_size,N_frame] bool
    """Which frames each rank of a context-parallel group encodes: the one place CP vision frames are chosen.

    The offline-pack loader computes this plan once per pack, keeps only the pixel rows of its rank's
    frames and sends the plan with the batch (``cp_vision_frame_plan``). The vision forward computes it
    itself only for complete pixels that arrive without a plan. The plan depends only on the row, so every
    rank of the group, and every loader worker serving it, gets the same plan.

    Args:
        grid_thw: Temporal, height and width patch counts per media item, in the order of the patch rows.
        positions: Row position of each visual token, in the vision tower's output order.
        span_length: Tokens per rank span; rank ``r`` holds positions ``[r * span_length, (r + 1) * span_length)``.
        cp_size: CP group size.
        frame_patches: Patches per frame (:func:`frame_layout`).
        frame_tokens: Merged visual tokens per frame (:func:`frame_layout`).
        balanced_attention_patches: ``None`` for span-local encoding: a rank encodes every frame with a visual
            token in its span, so a frame crossing a span boundary is encoded by both ranks. Otherwise the
            balanced plan (:func:`plan_balanced_frames` with this :func:`attention_patches`): every frame is
            encoded by exactly one rank and an all-to-all returns its tokens to the spans that hold them.

    Returns:
        ``plan[r, f]``: rank ``r`` encodes frame ``f`` (frames in the vision tower's order).
    """
    if int(frame_tokens.sum().item()) != positions.shape[0]:
        raise ValueError(f"grid_thw describes {int(frame_tokens.sum())} visual tokens, row has {positions.shape[0]}")
    num_frames = frame_patches.shape[0]
    frame_of_token = torch.repeat_interleave(
        torch.arange(num_frames, device=positions.device), frame_tokens, output_size=positions.shape[0]
    )  # [N_visual]
    owner = torch.div(positions, span_length, rounding_mode="floor")  # [N_visual] rank whose span holds the token
    in_span = owner < cp_size  # [N_visual] tokens past the last span belong to no rank
    owner, frame_of_token = owner[in_span], frame_of_token[in_span]
    plan = torch.zeros(cp_size, num_frames, dtype=torch.bool, device=positions.device)  # [cp_size,N_frame]
    if balanced_attention_patches is None:
        plan[owner, frame_of_token] = True
        return plan
    counts = torch.bincount(frame_of_token * cp_size + owner, minlength=num_frames * cp_size)  # [N_frame*cp_size]
    assign = plan_balanced_frames(
        frame_patches.tolist(), counts.view(num_frames, cp_size).tolist(), cp_size, balanced_attention_patches
    )
    plan[torch.tensor(assign, device=positions.device), torch.arange(num_frames, device=positions.device)] = True
    return plan


def _patches_of_frames(
    pixel_values_list: list[torch.Tensor], patch_selected: torch.Tensor, pixels_selected: bool, dtype: torch.dtype
) -> torch.Tensor:  # [N_selected_patch,D]
    """The patch rows of this rank's frames: selected from complete pixels, or as received when the loader
    already kept only them (``pixels_selected``, signalled by a ``cp_vision_frame_plan`` in the batch)."""
    num_received_patches = sum(pixels.shape[0] for pixels in pixel_values_list)
    expected = int(patch_selected.sum()) if pixels_selected else patch_selected.shape[0]
    if num_received_patches != expected:
        source = "this rank's frames of cp_vision_frame_plan" if pixels_selected else "the complete grids"
        raise ValueError(f"Got {num_received_patches} patch rows; {source} describe {expected}")
    if pixels_selected:
        return torch.cat(pixel_values_list, dim=0).type(dtype)
    return _gather_selected_patches(pixel_values_list, patch_selected, dtype)


def exchange_visual_tokens(
    send: torch.Tensor,  # [N_enc,C] encoded tokens, grouped by destination rank
    receive_counts: list[int],
    send_counts: list[int],
    group: Any,
) -> torch.Tensor:  # [N_mine,C]
    """Balanced CP vision's all-to-all: each encoded visual token goes to the rank whose span holds it.

    A traceable functional collective with autograd, so gradients return to the encoding rank. A module-level
    function of its own so ``IterSpeed`` can time it (forward and backward) like any other method.

    A functional collective returns before the transfer completes, and the wait would otherwise happen at the
    result's first use, after this function returns. Both directions wait here instead: the forward on the received
    tokens, the backward on the gradient returned to the sender. The next operation needs that data either way, so
    no overlap is lost, and a timer around this function sees the transfer and any wait for a slower peer.
    """
    from torch.distributed._functional_collectives import all_to_all_single_autograd, wait_tensor

    received = all_to_all_single_autograd(_WaitOnGrad.apply(send), receive_counts, send_counts, group)  # [N_mine,C]
    return wait_tensor(received)


class _WaitOnGrad(torch.autograd.Function):
    """Identity whose backward waits for the incoming gradient (the reverse all-to-all) before passing it on."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        from torch.distributed._functional_collectives import wait_tensor

        return wait_tensor(grad)


def encode_balanced_visual(
    visual: Any,
    group: Any,
    positions: torch.Tensor,  # [N_visual] row position of each visual token, vision output order
    visual_pixel_values_list: list[torch.Tensor],
    visual_grid_thw: torch.Tensor,  # [N_media,3]
    span_start: int,
    span_length: int,
    frame_plan: torch.Tensor,  # [cp_size,N_frame] bool
    pixels_selected: bool,
    frame_patches: torch.Tensor,  # [N_frame]
    frame_tokens: torch.Tensor,  # [N_frame]
) -> torch.Tensor:  # [N_visual,C]
    """Encode this rank's balanced share of the row's frames; return the visual rows of its own span.

    ``frame_plan`` (:func:`plan_cp_vision_frames`) gives every frame to exactly one rank of ``group``; one
    all-to-all then sends each encoded visual token to the rank whose span holds it. Rows outside this
    rank's span are zero, as in span-local encoding, and are dropped by the context-parallel slice.
    ``pixels_selected`` says the pixels hold only this rank's frames of the plan (the offline-pack loader
    already selected them); otherwise they are the complete pixels. ``frame_patches`` and ``frame_tokens``
    come from :func:`frame_layout`.
    """
    import torch.distributed as dist

    if getattr(visual, "deepstack_visual_indexes", None):
        raise NotImplementedError("Balanced CP vision does not support DeepStack features")
    merge = visual.spatial_merge_size
    cp_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if span_start != rank * span_length:
        raise ValueError("Balanced CP vision requires the even contiguous spans of local_token_span")
    if frame_plan.shape[0] != cp_size:
        raise ValueError("Balanced CP vision needs a frame plan with one row per rank of the CP group")
    # Checked on the device: reading the plan back would wait for the GPU once per row.
    torch._assert_async(
        (frame_plan.sum(0) == 1).all(),
        "Balanced CP vision needs a frame plan that gives every frame to exactly one rank",
    )
    owner = torch.div(positions, span_length, rounding_mode="floor")  # [N_visual] rank whose span holds the token
    frame_of_token = torch.repeat_interleave(
        torch.arange(frame_plan.shape[1], device=positions.device), frame_tokens, output_size=positions.shape[0]
    )  # [N_visual]
    assign_frame = frame_plan.long().argmax(0)  # [N_frame] the rank that encodes each frame
    assign_token = assign_frame[frame_of_token]  # [N_visual]
    patch_selected, token_selected, selected_grid = select_frame_mask(
        visual_grid_thw,
        frame_plan[rank],
        frame_patches,
        frame_tokens,
        positions.shape[0],
        positions.shape[0] * merge**2,
    )

    # Exchange layout, from the plan alone. Its host syncs (and the pixel selection's) come before the
    # vision tower is launched, so the host queues the exchange without waiting for the tower.
    encoded = token_selected.nonzero(as_tuple=True)[0]  # [N_enc] increasing global visual index
    destination = owner[encoded]  # [N_enc]
    send_order = torch.argsort(destination, stable=True)  # [N_enc] grouped by destination
    send_counts = torch.bincount(destination, minlength=cp_size).tolist()
    wanted = (owner == rank).nonzero(as_tuple=True)[0]  # [N_mine] increasing global visual index
    source = assign_token[wanted]  # [N_mine]
    received_index = wanted[torch.argsort(source, stable=True)]  # [N_mine] arrival order (by source, then index)
    receive_counts = torch.bincount(source, minlength=cp_size).tolist()

    if sum(send_counts):  # every frame has at least one visual token, so no tokens means no frames
        pixels = _patches_of_frames(visual_pixel_values_list, patch_selected, pixels_selected, visual.dtype)
        selected_embeds, _ = visual(pixels, grid_thw=selected_grid)  # [N_selected_visual,C]
        del pixels
    else:
        # Nothing to encode here; the tower still runs once per step (FSDP collectives stay in step).
        dummy_pixels, dummy_thw = _dummy_visual_inputs(visual, positions.device)
        selected_embeds, _ = visual(dummy_pixels, grid_thw=dummy_thw)
        selected_embeds = selected_embeds[0:0]  # [0,C]

    # Send every encoded token to the rank whose span holds it.
    send = selected_embeds[send_order]  # [N_enc,C]
    received = exchange_visual_tokens(send.contiguous(), receive_counts, send_counts, group)  # [N_mine,C]
    return received.new_zeros(positions.shape[0], received.shape[-1]).index_copy(
        0, received_index, received
    )  # [N_visual,C]


def make_single_vision_forward(output_cls: type) -> Callable[..., object]:
    """Build the one-vision-call backbone forward that returns ``output_cls``.

    Args:
        output_cls: The backbone's ``<ModelClass>OutputWithPast`` dataclass. Dense and MoE both expose
            the only fields this forward populates: ``(last_hidden_state, past_key_values, rope_deltas)``.

    Returns:
        An unbound function to bind on one backbone instance (see :func:`install_single_vision_forward`).
        When ``_cosmos_multimodal_cp_group`` is set on that instance (only ``parallelize.apply_cp`` sets it),
        a multimodal batch is sharded across the context-parallel group after vision encoding, media
        insertion and mRoPE. When ``_cosmos_cp_local_vision_group`` is set (also only by ``apply_cp``), a
        multimodal batch encodes only the frames whose visual tokens fall in this rank's token span; the
        other visual rows are zero and are dropped by the context-parallel slice. When
        ``_cosmos_cp_balanced_vision`` is also set, the ranks instead encode even shares of the row's
        frames and an all-to-all returns each visual row to the rank whose span holds it
        (:func:`encode_balanced_visual`); assembly and slicing are unchanged. Either way the frames come
        from :func:`plan_cp_vision_frames`, sent by the offline-pack loader as ``cp_vision_frame_plan`` with
        pixels already reduced to this rank's frames, or computed here from complete pixels.
    """

    # Replaces Qwen3VLModel/Qwen3VLMoeModel.forward from:
    #   transformers.models.qwen3_vl.modeling_qwen3_vl          (transformers v4.57.1)
    #   transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe  (transformers v4.57.1)
    def patched_forward(
        self: Any,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        cp_vision_frame_plan: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        cp_vision_frame_plan (`torch.BoolTensor` of shape `(cp_size, num_frames)`, *optional*):
            The context-parallel frame plan (:func:`plan_cp_vision_frames`) the offline-pack loader used to keep
            only this rank's pixel rows. Without it, the pixels are complete and the plan is computed here.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None
        deepstack_image_embeds = None
        deepstack_video_embeds = None

        visual_pixel_values_list: list[torch.Tensor] = []
        visual_grid_thw_list: list[torch.Tensor] = []
        image_embed_len = 0
        video_embed_len = 0
        has_image = pixel_values is not None
        has_video = pixel_values_videos is not None

        if has_image:
            if image_grid_thw is None:
                raise ValueError("image_grid_thw must be provided when pixel_values is provided")
            visual_pixel_values_list.append(pixel_values)
            visual_grid_thw_list.append(image_grid_thw)
            image_embed_len = int((image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).sum().item())

        if has_video:
            if video_grid_thw is None:
                raise ValueError("video_grid_thw must be provided when pixel_values_videos is provided")
            visual_pixel_values_list.append(pixel_values_videos)
            visual_grid_thw_list.append(video_grid_thw)
            video_embed_len = int((video_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).sum().item())

        local_vision_group = getattr(self, "_cosmos_cp_local_vision_group", None)
        if cp_vision_frame_plan is not None and (has_image or has_video) and local_vision_group is None:
            raise ValueError("cp_vision_frame_plan (loader-selected pixels) requires span-local CP vision encoding")
        if (has_image or has_video) and local_vision_group is not None:
            # Context parallelism keeps this rank's contiguous token span of the row, so this rank needs
            # only the visual rows of that span. Rows of the other spans stay zero: the context-parallel
            # slice drops them before the decoder.
            if inputs_embeds.shape[0] != 1:
                raise ValueError("Span-local vision encoding requires one complete row shaped [1,T,H]")
            span_start, span_length = local_token_span(inputs_embeds.shape[1], local_vision_group)
            image_placeholders, video_placeholders = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
            positions_list: list[torch.Tensor] = []
            for present, placeholders in ((has_image, image_placeholders), (has_video, video_placeholders)):
                if present:
                    positions_list.append(placeholders[0, :, 0].nonzero(as_tuple=True)[0])  # [N_type_visual]
            positions = torch.cat(positions_list)  # [N_visual] row position of each visual token
            visual_grid_thw = torch.cat(visual_grid_thw_list, dim=0)  # [N_media,3]
            balanced = getattr(self, "_cosmos_cp_balanced_vision", False)
            rank, cp_size = span_start // span_length, inputs_embeds.shape[1] // span_length
            pixels_selected = cp_vision_frame_plan is not None
            merge = self.visual.spatial_merge_size
            # The grids on the host, read once per row for frame_layout.
            grid_host = visual_grid_thw.tolist()
            frame_patches, frame_tokens = frame_layout(
                visual_grid_thw, merge, num_frames=sum(t for t, _, _ in grid_host)
            )  # [N_frame], [N_frame]
            if cp_vision_frame_plan is None:
                # Complete pixels: choose the frames here, with the rule the offline-pack loader applies.
                cp_vision_frame_plan = plan_cp_vision_frames(
                    visual_grid_thw,
                    positions,
                    span_length,
                    cp_size,
                    frame_patches,
                    frame_tokens,
                    attention_patches(self.visual.config) if balanced else None,
                )  # [cp_size,N_frame]
            if balanced:
                # Balanced: every rank encodes an even share of the row's frames and an all-to-all returns
                # each visual token to the rank whose span holds it. No DeepStack features (apply_cp sets
                # this only for towers without them).
                visual_embeds = encode_balanced_visual(
                    self.visual,
                    local_vision_group,
                    positions,
                    visual_pixel_values_list,
                    visual_grid_thw,
                    span_start,
                    span_length,
                    cp_vision_frame_plan,
                    pixels_selected,
                    frame_patches,
                    frame_tokens,
                )  # [N_visual,C]
                deepstack_visual_feature_lists = []
            else:
                # Span-local: this rank encodes the plan's frames, which must hold every visual token of its span.
                needed = (positions >= span_start) & (positions < span_start + span_length)  # [N_visual]
                patch_selected, token_selected, selected_grid_thw = select_frame_mask(
                    visual_grid_thw,
                    cp_vision_frame_plan[rank],
                    frame_patches,
                    frame_tokens,
                    positions.shape[0],
                    positions.shape[0] * merge**2,
                )
                if not bool(token_selected[needed].all()):
                    raise ValueError("cp_vision_frame_plan misses frames holding visual tokens of this rank's span")
                if selected_grid_thw.shape[0]:
                    selected_pixel_values = _patches_of_frames(
                        visual_pixel_values_list, patch_selected, pixels_selected, self.visual.dtype
                    )  # [N_selected_patch,D]
                    selected_embeds, selected_deepstack = self.visual(selected_pixel_values, grid_thw=selected_grid_thw)
                else:
                    # No visual token in this span. Every rank must still call the vision tower once per
                    # step (FSDP all-gathers stay in sync) and keep its parameters in the graph, as the
                    # text-only branch below does.
                    dummy_pixels, dummy_thw = _dummy_visual_inputs(self.visual, inputs_embeds.device)
                    selected_embeds, selected_deepstack = self.visual(dummy_pixels, grid_thw=dummy_thw)
                    selected_embeds = selected_embeds[0:0]  # [0,C]
                    selected_deepstack = [e[0:0] for e in selected_deepstack]  # each: [0,C]
                selected_rows = token_selected.nonzero(as_tuple=True)[0]  # [N_selected_visual]

                def place_rows(selected: torch.Tensor) -> torch.Tensor:  # [N_selected_visual,C] -> [N_visual,C]
                    return selected.new_zeros(token_selected.shape[0], selected.shape[-1]).index_copy(
                        0, selected_rows, selected
                    )

                visual_embeds = place_rows(selected_embeds)  # [N_visual,C]
                deepstack_visual_feature_lists = [place_rows(e) for e in selected_deepstack]  # each: [N_visual,C]
        elif has_image or has_video:
            visual_pixel_values = torch.cat(visual_pixel_values_list, dim=0).type(self.visual.dtype)  # [N_patch,D]
            visual_grid_thw = torch.cat(visual_grid_thw_list, dim=0)  # [N_media,3]
            visual_embeds, deepstack_visual_feature_lists = self.visual(
                visual_pixel_values, grid_thw=visual_grid_thw
            )  # visual_embeds: [N_visual,C]

        if has_image or has_video:
            image_embeds = visual_embeds[:image_embed_len]  # [N_image_visual,C]
            video_embeds = visual_embeds[image_embed_len : image_embed_len + video_embed_len]  # [N_video_visual,C]
            deepstack_image_embeds = [
                deepstack_visual_embeds[:image_embed_len] for deepstack_visual_embeds in deepstack_visual_feature_lists
            ]  # each: [N_image_visual,C]
            deepstack_video_embeds = [
                deepstack_visual_embeds[image_embed_len : image_embed_len + video_embed_len]
                for deepstack_visual_embeds in deepstack_visual_feature_lists
            ]  # each: [N_video_visual,C]

            if has_image:
                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)  # [N_image_visual,C]
                image_mask, _ = self.get_placeholder_mask(
                    input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
                )
                inputs_embeds = insert_placeholder_rows(
                    inputs_embeds, image_mask[..., 0], image_embeds
                )  # [B,N_token,C]

            if has_video:
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)  # [N_video_visual,C]
                _, video_mask = self.get_placeholder_mask(
                    input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
                )
                inputs_embeds = insert_placeholder_rows(
                    inputs_embeds, video_mask[..., 0], video_embeds
                )  # [B,N_token,C]

        # Dummy visual forward for text-only data
        else:
            dummy_pixels, dummy_thw = _dummy_visual_inputs(self.visual, inputs_embeds.device)
            image_embeds, deepstack_image_embeds = self.visual(dummy_pixels, grid_thw=dummy_thw)
            image_embeds = image_embeds[0:0]  # [0,C]
            deepstack_image_embeds = [e[0:0] for e in deepstack_image_embeds]  # each: [0,C]

            # no-op to mask scatter empty embeddings into inputs to preserve computation graph
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)  # [0,C]
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = insert_placeholder_rows(inputs_embeds, image_mask[..., 0], image_embeds)  # [B,N_token,C]

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            # aggregate visual_pos_masks and deepstack_visual_embeds
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        if position_ids is None:
            attention_mask_tensor = (
                attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
                # Only apply conversion for floating point tensors (inverted masks)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            # Calculate RoPE index once per generation in the pre-fill stage only.
            # When compiling, we can't check tensor values thus we check only input length
            # It is safe to assume that `length!=1` means we're in pre-fill because compiled
            # models currently cannot do asssisted decoding
            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask=attention_mask_tensor,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device) if cache_position is not None else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        cp_group = getattr(self, "_cosmos_multimodal_cp_group", None)
        if cp_group is not None and (has_image or has_video):
            if not all(
                isinstance(value, torch.Tensor)
                for value in (inputs_embeds, position_ids, attention_mask, visual_pos_masks)
            ):
                raise ValueError("Multimodal CP requires complete tensor embeddings, positions and masks")
            assert isinstance(inputs_embeds, torch.Tensor) and isinstance(position_ids, torch.Tensor)
            assert isinstance(attention_mask, torch.Tensor) and isinstance(visual_pos_masks, torch.Tensor)
            if deepstack_visual_embeds is None:
                raise ValueError("Multimodal CP requires the complete DeepStack features")
            # Vision encoding, media insertion and native mRoPE all use the complete sequence.
            local = shard_decoder_inputs(
                {
                    "inputs_embeds": inputs_embeds,
                    "position_ids": position_ids,
                    "attention_mask": attention_mask,
                    "visual_pos_masks": visual_pos_masks,
                    "deepstack_visual_embeds": deepstack_visual_embeds,
                },
                cp_group,
                position_axes=3,
                clone_embeddings=True,
            )
            inputs_embeds = local["inputs_embeds"]
            position_ids = local["position_ids"]
            attention_mask = local["attention_mask"]
            visual_pos_masks = local["visual_pos_masks"]
            deepstack_visual_embeds = local["deepstack_visual_embeds"]

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )

        return output_cls(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            rope_deltas=self.rope_deltas,
        )

    return patched_forward


def install_single_vision_forward(model: torch.nn.Module, *, allow_native: bool = True) -> None:
    """Bind the one-vision-call forward on one ``Qwen3VLModel`` / ``Qwen3VLMoeModel`` instance.

    Install before activation checkpointing or FSDP wrapping captures the forward. Only this instance's
    ``forward`` changes; parameters, buffers and state-dict names do not.

    Args:
        model: The backbone (``model.model`` below a conditional-generation module).
        allow_native: Accept the framework-native dense/MoE backbones, which carry their own vendored
            modeling and therefore need no Transformers version check. ``False`` accepts only the
            Transformers 4.57 classes.

    Raises:
        ValueError: The installed Transformers is not 4.57.x for a Transformers backbone, or ``model`` is
            none of the supported backbones.
    """
    if not (allow_native and (type(model).__module__, type(model).__name__) in _NATIVE_BACKBONES):
        if not transformers.__version__.startswith(_TRANSFORMERS_VERSION_PREFIX):
            raise ValueError(f"monkey patching transformers version {transformers.__version__} is not supported")

        # Imported here so the native path never loads the Transformers Qwen3-VL modeling modules.
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
        from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeModel

        if not isinstance(model, (Qwen3VLModel, Qwen3VLMoeModel)):
            raise ValueError(
                f"Trying to monkey patch a model that is not a Qwen3VLModel/Qwen3VLMoeModel instance: {type(model)}"
            )

    # Resolve the output dataclass from the actual runtime module. Both dense and
    # MoE name it "<ModelClass>OutputWithPast" (Qwen3VLModel -> Qwen3VLModelOutputWithPast,
    # Qwen3VLMoeModel -> Qwen3VLMoeModelOutputWithPast).
    model_module = importlib.import_module(type(model).__module__)
    output_cls = getattr(model_module, f"{type(model).__name__}OutputWithPast")

    patched_forward = make_single_vision_forward(output_cls)

    # Replace the forward method
    model.forward = patched_forward.__get__(model, type(model))
