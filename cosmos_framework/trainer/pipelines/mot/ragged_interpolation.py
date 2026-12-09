# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""One interpolation/cast launch for variable-sized FP32 latent tensors."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _interpolate(
    descriptors: tl.tensor,
    item_ids: tl.tensor,
    block_ids: tl.tensor,
    OUTPUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    item = tl.load(item_ids + tl.program_id(0))  # []
    block = tl.load(block_ids + tl.program_id(0))  # []
    row = descriptors + item * 8  # []
    noise_ptr = tl.load(row).to(tl.pointer_type(tl.float32))  # []
    clean_ptr = tl.load(row + 1).to(tl.pointer_type(tl.float32))  # []
    sigma_ptr = tl.load(row + 2).to(tl.pointer_type(tl.float32))  # []
    xt_ptr = tl.load(row + 3).to(tl.pointer_type(OUTPUT_DTYPE))  # []
    vt_ptr = tl.load(row + 4).to(tl.pointer_type(tl.float32))  # []
    count = tl.load(row + 5)  # []
    sigma_length = tl.load(row + 6)  # []
    sigma_stride = tl.load(row + 7)  # []
    offsets = block * BLOCK + tl.arange(0, BLOCK)  # [BLOCK]
    noise = tl.load(noise_ptr + offsets, offsets < count, 0)  # [BLOCK]
    clean = tl.load(clean_ptr + offsets, offsets < count, 0)  # [BLOCK]
    sigma = tl.load(sigma_ptr + (offsets // sigma_stride) % sigma_length, offsets < count, 0)  # [BLOCK]
    xt = noise * sigma + clean * (1.0 - sigma)  # [BLOCK]
    vt = noise - clean  # [BLOCK]
    xt = xt.to(OUTPUT_DTYPE, fp_downcast_rounding="rtne")  # [BLOCK]
    tl.store(xt_ptr + offsets, xt, offsets < count)  # [BLOCK]
    tl.store(vt_ptr + offsets, vt, offsets < count)  # [BLOCK]


def interpolate_and_cast(
    noise: list[torch.Tensor],  # list[[*shape]]
    clean: list[torch.Tensor],  # list[[*shape]]
    sigmas: list[torch.Tensor],  # list[[*broadcast_shape]]
    dtype: torch.dtype,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute RF interpolation with eager FP32 rounding, then cast only model inputs.

    The fast path requires contiguous FP32 inputs and a sigma varying on at most one
    axis (vision, sound, action, LiDAR and radar all satisfy this). Other layouts and
    differentiable callers retain the ordinary tensor equation. No torch.compile graphs
    or caches keyed by batch shapes are introduced.
    """
    eligible = bool(noise) and dtype in (torch.float32, torch.bfloat16, torch.float16)
    for n, c, t in zip(noise, clean, sigmas, strict=True):
        eligible &= (
            n.is_cuda
            and n.device == c.device == t.device
            and n.dtype == c.dtype == t.dtype == torch.float32
            and n.is_contiguous()
            and c.is_contiguous()
            and t.is_contiguous()
            and n.shape == c.shape
            and len(t.shape) <= len(n.shape)
            and sum(length != 1 for length in t.shape) <= 1
            and not (n.requires_grad or c.requires_grad or t.requires_grad)
        )
    if not eligible:
        return (
            [(n * t + c * (1 - t)).to(dtype) for n, c, t in zip(noise, clean, sigmas, strict=True)],  # list[[*shape]]
            [n - c for n, c in zip(noise, clean, strict=True)],  # list[[*shape]]
        )
    xt = [torch.empty_like(value, dtype=dtype) for value in noise]  # list[[*shape]]
    vt = [torch.empty_like(value) for value in noise]  # list[[*shape]]
    rows: list[list[int]] = []
    blocks: list[int] = []
    block_size = 1024
    for n, c, t, x, v in zip(noise, clean, sigmas, xt, vt, strict=True):
        padded_shape = (1,) * (n.ndim - t.ndim) + tuple(t.shape)
        stride = 1
        for axis, length in enumerate(padded_shape):
            if length != 1:
                if length != n.shape[axis]:
                    raise ValueError("Sigma does not broadcast to the latent shape.")
                stride = n.stride(axis)
        rows.append(
            [n.data_ptr(), c.data_ptr(), t.data_ptr(), x.data_ptr(), v.data_ptr(), n.numel(), t.numel(), stride]
        )
        blocks.append(triton.cdiv(n.numel(), block_size))
    total_blocks = sum(blocks)
    if total_blocks == 0:
        return xt, vt
    # Compact per-item pointers plus one item/local-block pair per tile; no full latent temporary.
    counts = np.asarray(blocks, dtype=np.int64)  # [N_items]
    item_ids = np.repeat(np.arange(len(blocks)), counts)  # [N_blocks]
    block_ids = np.arange(total_blocks) - np.repeat(np.cumsum(counts) - counts, counts)  # [N_blocks]
    host = torch.from_numpy(
        np.concatenate((np.asarray(rows, dtype=np.int64).ravel(), item_ids, block_ids))
    )  # [N_metadata]
    metadata = host.pin_memory().to(noise[0].device, non_blocking=True)  # [N_metadata]
    descriptor_size = len(rows) * 8
    output_dtype = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}[dtype]
    _interpolate[(total_blocks,)](
        metadata,
        metadata[descriptor_size:],
        metadata[descriptor_size + total_blocks :],
        OUTPUT_DTYPE=output_dtype,
        BLOCK=block_size,
        enable_fp_fusion=False,
    )
    return xt, vt


def ragged_frame_sigmas(
    sigmas: torch.Tensor,  # [N,K]
    condition_masks: list[torch.Tensor],  # list[[T_i,1,...]]
    latent_frames: list[int] | None = None,
) -> list[torch.Tensor]:  # list[[T_i,1,...]]
    """``sigmas[i].view(-1, 1, ...)[: latent_frames[i]] * (1 - condition_masks[i])`` for every item at once.

    Row ``i`` of ``sigmas`` is one item's noise level: a single column shared by all of its
    frames, or one column per latent frame (diffusion forcing), of which the first
    ``latent_frames[i]`` are read. Each product is formed from the same two values as the
    per-item expression, so results are identical; the items are views of one tensor. A pack
    of a few hundred items otherwise spends several host ops per item. Layouts the batched
    form does not describe, including those the per-item expression rejects, take that
    expression unchanged.
    """
    count = len(condition_masks)
    if count == 0:
        return []
    trailing = (1,) * (condition_masks[0].ndim - 1)
    lengths = [int(mask.shape[0]) for mask in condition_masks]
    columns = int(sigmas.shape[1]) if sigmas.ndim == 2 else 0
    rows = [
        min(columns, latent_frames[i]) if latent_frames is not None else columns for i in range(count)
    ]  # sigma rows each item reads
    batched = (
        sigmas.ndim == 2
        and sigmas.shape[0] >= count
        and all(
            mask.dtype == condition_masks[0].dtype
            and mask.device == sigmas.device
            and mask.ndim == condition_masks[0].ndim
            and tuple(mask.shape[1:]) == trailing
            for mask in condition_masks
        )
        and all(read == 1 or read == length for read, length in zip(rows, lengths, strict=True))
    )
    if not batched:
        return [
            sigmas[i].view(-1, *trailing)[: latent_frames[i] if latent_frames is not None else None]
            * (1.0 - condition_masks[i])
            for i in range(count)
        ]  # list[[T_i,1,...]]
    counts = np.asarray(lengths, dtype=np.int64)  # [N_items]
    item_of_frame = np.repeat(np.arange(count), counts)  # [N_frames]
    frame_in_item = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)  # [N_frames]
    per_frame = np.repeat(np.asarray(rows, dtype=np.int64) > 1, counts)  # [N_frames]
    host = torch.from_numpy(np.stack((item_of_frame, np.where(per_frame, frame_in_item, 0))))  # [2,N_frames]
    if sigmas.device.type == "cuda":
        host = host.pin_memory()
    index = host.to(sigmas.device, non_blocking=True)  # [2,N_frames]
    frame_sigmas = sigmas[index[0], index[1]].view(-1, *trailing)  # [N_frames,1,...]
    products = frame_sigmas * (1.0 - torch.cat(condition_masks))  # [N_frames,1,...]
    return list(products.split(lengths))  # list[[T_i,1,...]]


def noise_vision_items(
    epsilon: list[torch.Tensor],  # list[[B,C,T,H,W]]
    x0: list[torch.Tensor],  # list[[B,C,T,H,W]]
    sigmas: torch.Tensor,  # [N_items,1] or [N_items,T_max]
    condition_masks: list[torch.Tensor] | None,  # list[[T,1,1]], 1 on conditioning latent frames
    dtype: torch.dtype,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Rectified-flow forward process of the vision items for given noise and noise levels.

    The vision slice of ``MoTPipelineExecutor._add_noise_to_input``, which draws ``epsilon`` and passes the
    packed condition masks; a caller that owns its noise draw passes its own. Each item's sigma is
    ``sigmas[i].view(-1,1,1)[:T]`` (one sigma, or one per latent frame for diffusion forcing), zeroed on
    conditioning frames. The masks are iterated as given, so an empty list (a LiDAR-only batch) noises
    nothing; ``None`` means no frame is conditioning. Masks must already be on the sigma device.

    Returns per-item effective sigmas ``[T,1,1]`` (``[1,1,1]`` for one unmasked sigma per item), ``x_t``
    cast to ``dtype``, and the FP32 velocity targets ``epsilon - x0``.
    """
    if condition_masks is None:
        sigmas_vision = [sigmas[i].view(-1, 1, 1)[: x0[i].shape[2]] for i in range(len(x0))]  # list[[1,1,1]]
    else:
        # ragged_frame_sigmas forms sigmas[i].view(-1,1,1)[:T_latent] * (1 - condition_mask[i]) for
        # every vision item at once.
        num_vision_items = len(condition_masks)
        sigmas_vision = ragged_frame_sigmas(
            sigmas, condition_masks, [int(x0[i].shape[2]) for i in range(num_vision_items)]
        )  # list[[T,1,1]]
    # Image/video interpolation has the same linear equation; modality-specific
    # distributions and weights are selected in scheduling and loss computation.
    xt_vision, vt_vision = interpolate_and_cast(
        epsilon, x0, sigmas_vision, dtype
    )  # list[[*latent_shape]], list[[*latent_shape]]
    return sigmas_vision, xt_vision, vt_vision
