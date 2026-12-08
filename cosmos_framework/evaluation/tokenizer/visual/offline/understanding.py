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

from __future__ import annotations

import hashlib
import json

from cosmos_framework.evaluation.tokenizer.visual.offline.common import (
    _DTYPE_MAP,
    Any,
    F,
    dist,
    logging,
    torch,
    tqdm,
)
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256,
)
from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import batch_sample_keys
from cosmos_framework.evaluation.tokenizer.visual.semantic_identity import (
    compute_semantic_module_state_sha256,
    load_semantic_siglip2_text_encoder,
)


def prepare_offline_semantic_text_encoder(
    model: Any,
    device: torch.device,
    *,
    rank: int = 0,
) -> tuple[torch.nn.Module, str]:
    """Attach and attest the standalone canonical encoder used by semantic probes."""
    text_encoder = getattr(model, "_offline_semantic_text_encoder", None)
    if text_encoder is None:
        if rank == 0:
            logging.info("Loading and attesting the standalone pinned SigLIP2 semantic text encoder...")
        text_encoder, state_sha256 = load_semantic_siglip2_text_encoder(device)
        # Bypass nn.Module registration: this dependency is not checkpoint state,
        # and it is attested independently on every evaluation rank below.
        object.__setattr__(model, "_offline_semantic_text_encoder", text_encoder)
        model.zeroshot_weights = None
    else:
        state_sha256 = compute_semantic_module_state_sha256(text_encoder)
    if state_sha256 != SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256:
        raise ValueError(
            "Offline semantic evaluation text-encoder state does not match the canonical SigLIP2 state: "
            f"observed={state_sha256}, expected={SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256}."
        )
    return text_encoder, state_sha256


def _require_finite_tensor(tensor: torch.Tensor, *, name: str) -> None:  # tensor: [...]
    """Reject non-finite semantic features before ranking can hide them."""
    all_finite = torch.isfinite(tensor).all()  # []
    if not bool(all_finite.item()):
        raise ValueError(f"Offline semantic evaluation produced non-finite values in {name}.")


def _merge_coco_retrieval_payloads(
    payloads: list[tuple[torch.Tensor | None, torch.Tensor | None, list[int], list[tuple[str, int]]] | None],
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[tuple[str, int]]]:
    """Merge rank-ordered COCO embeddings while permitting empty ranks.

    Each populated image/text tensor has shape ``[N,D]``. Keeping each rank's
    tensors and caption counts in one payload preserves their shared ordering.
    """
    image_parts: list[torch.Tensor] = []
    text_parts: list[torch.Tensor] = []
    merged_caption_counts: list[int] = []
    merged_keyed_caption_counts: list[tuple[str, int]] = []
    embedding_dim: int | None = None

    for rank, payload in enumerate(payloads):
        if payload is None:
            raise RuntimeError(f"COCO retrieval gather did not return a payload for rank {rank}.")
        image_part, text_part, rank_caption_counts, rank_keyed_caption_counts = payload
        if (image_part is None) != (text_part is None):
            raise ValueError(f"COCO retrieval rank {rank} returned only one embedding modality.")
        if image_part is None or text_part is None:
            if rank_caption_counts or rank_keyed_caption_counts:
                raise ValueError(f"COCO retrieval rank {rank} returned coverage records without embeddings.")
            continue
        if image_part.ndim != 2 or text_part.ndim != 2:
            raise ValueError(
                f"COCO retrieval rank {rank} embeddings must be rank-2, got "
                f"image={tuple(image_part.shape)} and text={tuple(text_part.shape)}."
            )
        if image_part.shape[0] == 0 and text_part.shape[0] == 0 and not rank_caption_counts:
            continue
        if image_part.shape[0] != len(rank_caption_counts):
            raise ValueError(
                f"COCO retrieval rank {rank} has {image_part.shape[0]} images but "
                f"{len(rank_caption_counts)} caption counts."
            )
        if len(rank_keyed_caption_counts) != len(rank_caption_counts):
            raise ValueError(
                f"COCO retrieval rank {rank} has {len(rank_caption_counts)} caption counts but "
                f"{len(rank_keyed_caption_counts)} keyed caption-count records."
            )
        if [count for _, count in rank_keyed_caption_counts] != rank_caption_counts:
            raise ValueError(f"COCO retrieval rank {rank} keyed caption counts do not match embedding order.")
        if any(count < 1 for count in rank_caption_counts):
            raise ValueError(f"COCO retrieval rank {rank} caption counts must all be positive.")
        expected_text_rows = sum(rank_caption_counts)
        if text_part.shape[0] != expected_text_rows:
            raise ValueError(
                f"COCO retrieval rank {rank} has {text_part.shape[0]} text embeddings but "
                f"caption counts sum to {expected_text_rows}."
            )
        if image_part.shape[1] != text_part.shape[1]:
            raise ValueError(
                f"COCO retrieval rank {rank} embedding dimensions differ: "
                f"image={image_part.shape[1]}, text={text_part.shape[1]}."
            )
        if embedding_dim is None:
            embedding_dim = image_part.shape[1]
        elif image_part.shape[1] != embedding_dim:
            raise ValueError(
                f"COCO retrieval rank {rank} embedding dimension {image_part.shape[1]} does not match {embedding_dim}."
            )
        image_parts.append(image_part)
        text_parts.append(text_part)
        merged_caption_counts.extend(rank_caption_counts)
        merged_keyed_caption_counts.extend(rank_keyed_caption_counts)

    if not image_parts:
        raise ValueError("COCO retrieval evaluation produced no samples across all ranks.")
    image_embeddings = torch.cat(image_parts, dim=0)  # [N_images,D]
    text_embeddings = torch.cat(text_parts, dim=0)  # [N_captions,D]
    _require_finite_tensor(image_embeddings, name="gathered COCO image embeddings")
    _require_finite_tensor(text_embeddings, name="gathered COCO text embeddings")
    keyed_counts = dict(merged_keyed_caption_counts)
    if len(keyed_counts) != len(merged_keyed_caption_counts):
        raise ValueError("COCO retrieval coverage contains duplicate sample keys.")
    return image_embeddings, text_embeddings, merged_caption_counts, merged_keyed_caption_counts


@torch.no_grad()
def evaluate_imagenet_zeroshot(
    model: Any,
    dataloader: Any,
    device: torch.device,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    precision: str = "bfloat16",
) -> dict[str, float]:
    """Evaluate ImageNet zero-shot classification.

    Args:
        model: The tokenizer model
        dataloader: ImageNet validation dataloader with labels
        device: Device for evaluation
        max_batches: Maximum number of batches (None for full dataset)
        rank: Current process rank
        world_size: Total number of processes

    Returns:
        Dictionary with top1 and top5 accuracy
    """
    from cosmos_framework.evaluation.tokenizer.visual.imagenet_utils import (
        imagenet_classes,
        imagenet_templates,
        resolve_imagenet_label_indices,
    )
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

    # Initialize zero-shot classifier
    if model.zeroshot_weights is None:
        if rank == 0:
            logging.info("Building zero-shot classifier...")
        model.zeroshot_weights = model.init_zeroshot_classifier(imagenet_classes, imagenet_templates)
    _require_finite_tensor(model.zeroshot_weights, name="ImageNet zero-shot classifier weights")

    correct_top1 = 0
    correct_top5 = 0
    total = 0

    dtype = _DTYPE_MAP[precision]

    # Each rank exhausts its finite local partition independently. The model is
    # replicated for offline evaluation, so no per-batch collective is required.
    batch_idx = 0
    dataloader_iter = iter(dataloader)

    if rank == 0:
        pbar = tqdm(desc="ImageNet Zero-shot")

    while max_batches is None or batch_idx < max_batches:
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            break

        if rank == 0:
            pbar.update(1)

        feats = batch["feats"].to(device, dtype=dtype)  # [T,C]
        coords = batch["coords"].to(device).int()  # [T,D_coord]
        labels_raw = batch.get("label", [])
        if isinstance(labels_raw, torch.Tensor):
            normalized_labels: list[object] = labels_raw.detach().cpu().tolist()
        elif isinstance(labels_raw, list | tuple):
            normalized_labels = list(labels_raw)
        else:
            normalized_labels = [labels_raw]
        label_indices = resolve_imagenet_label_indices(normalized_labels)
        if not label_indices:
            raise ValueError("ImageNet zero-shot evaluation received a batch without labels.")

        labels = torch.tensor(label_indices, device=device)  # [B]

        # Encode
        x = SparseTensor(feats=feats, coords=coords)
        _, image_feat, _ = model.network.encode(x, normalize=True)  # image_feat: [B,D]
        _require_finite_tensor(image_feat, name="ImageNet image embeddings")
        if image_feat.shape[0] != labels.shape[0]:
            raise ValueError(
                "ImageNet zero-shot batch has mismatched image and label counts: "
                f"images={image_feat.shape[0]}, labels={labels.shape[0]}."
            )

        # Zero-shot classification
        logits = 100.0 * image_feat @ model.zeroshot_weights  # [B,N_classes]
        _require_finite_tensor(logits, name="ImageNet logits")

        # Top-k predictions
        _, pred = logits.topk(5, dim=1)  # pred: [B,5]
        correct = pred.eq(labels.view(-1, 1).expand_as(pred))  # [B,5]

        correct_top1 += correct[:, :1].sum().item()
        correct_top5 += correct[:, :5].sum().item()
        total += labels.size(0)

        batch_idx += 1

    # Close progress bar
    if rank == 0:
        pbar.close()

    # Gather across ranks
    if world_size > 1:
        stats = torch.tensor([correct_top1, correct_top5, total], device=device, dtype=torch.float64)  # [3]
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        correct_top1, correct_top5, total = stats.tolist()

    return {
        "imagenet_top1_acc": 100.0 * correct_top1 / max(total, 1),
        "imagenet_top5_acc": 100.0 * correct_top5 / max(total, 1),
        "imagenet_samples": int(total),
    }


@torch.no_grad()
def evaluate_coco_retrieval(
    model: Any,
    dataloader: Any,
    device: torch.device,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    precision: str = "bfloat16",
) -> dict[str, float]:
    """Evaluate COCO image-text retrieval.

    Args:
        model: The tokenizer model
        dataloader: COCO retrieval dataloader
        device: Device for evaluation
        max_batches: Maximum number of batches (None for full dataset)
        rank: Current process rank
        world_size: Total number of processes

    Returns:
        Dictionary with T2I and I2T recall metrics
    """
    from cosmos_framework.evaluation.tokenizer.visual.retrieval_utils import (
        build_ground_truth_mapping,
        calculate_recall_at_k,
    )
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

    image_embeddings: list[torch.Tensor] = []
    text_embeddings: list[torch.Tensor] = []
    caption_counts: list[int] = []
    keyed_caption_counts: list[tuple[str, int]] = []

    dtype = _DTYPE_MAP[precision]

    # Never use the checkpoint-owned training text encoder for a reportable
    # semantic probe. The separately pinned dependency is attested on every rank.
    text_encoder, _ = prepare_offline_semantic_text_encoder(model, device, rank=rank)

    # Each rank exhausts its finite local partition independently. The model is
    # replicated for offline evaluation, so no per-batch collective is required.
    batch_idx = 0
    dataloader_iter = iter(dataloader)

    if rank == 0:
        pbar = tqdm(desc="COCO Retrieval")

    while max_batches is None or batch_idx < max_batches:
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            break

        if rank == 0:
            pbar.update(1)

        feats = batch["feats"].to(device, dtype=dtype)  # [T,C]
        coords = batch["coords"].to(device).int()  # [T,D_coord]
        text_tokens = batch.get("text")
        batch_caption_counts = batch.get("caption_counts")
        batch_keys = batch_sample_keys(batch)

        if text_tokens is None:
            continue

        text_tokens = text_tokens.to(device)  # [N_captions,L]

        # Encode image
        x = SparseTensor(feats=feats, coords=coords)
        _, image_feat, _ = model.network.encode(x, normalize=True)  # image_feat: [B,D]
        _require_finite_tensor(image_feat, name="COCO image embeddings")

        # Encode text with the independently pinned probe encoder, never with
        # checkpoint-specific text-alignment weights.
        text_outputs = text_encoder(text_tokens)
        text_feat = F.normalize(text_outputs.pooler_output, dim=-1)  # [N_captions,D]
        _require_finite_tensor(text_feat, name="COCO text embeddings")

        image_embeddings.append(image_feat.float().cpu())  # each [B,D]
        text_embeddings.append(text_feat.float().cpu())  # each [N_captions,D]

        if batch_caption_counts is not None:
            if isinstance(batch_caption_counts, torch.Tensor):
                batch_caption_counts = batch_caption_counts.tolist()
            resolved_batch_caption_counts = [int(count) for count in batch_caption_counts]
        else:
            resolved_batch_caption_counts = [1] * image_feat.shape[0]
        if len(batch_keys) != image_feat.shape[0] or len(resolved_batch_caption_counts) != image_feat.shape[0]:
            raise ValueError(
                "COCO retrieval batch identity mismatch: "
                f"keys={len(batch_keys)}, caption_counts={len(resolved_batch_caption_counts)}, "
                f"images={image_feat.shape[0]}."
            )
        caption_counts.extend(resolved_batch_caption_counts)
        keyed_caption_counts.extend(zip(batch_keys, resolved_batch_caption_counts, strict=True))

        batch_idx += 1

    # Close progress bar
    if rank == 0:
        pbar.close()

    local_image_embeddings = torch.cat(image_embeddings, dim=0) if image_embeddings else None  # [N_local_images,D]
    local_text_embeddings = torch.cat(text_embeddings, dim=0) if text_embeddings else None  # [N_local_captions,D]
    local_payload = (
        local_image_embeddings,
        local_text_embeddings,
        list(caption_counts),
        list(keyed_caption_counts),
    )

    # Gather one composite payload so each rank's image, text, and caption-count
    # ordering remains aligned even when some local partitions are empty.
    if world_size > 1:
        gathered_payloads: list[
            tuple[torch.Tensor | None, torch.Tensor | None, list[int], list[tuple[str, int]]] | None
        ] = [None] * world_size
        dist.all_gather_object(gathered_payloads, local_payload)
    else:
        gathered_payloads = [local_payload]

    image_embs, text_embs, caption_counts, keyed_caption_counts = _merge_coco_retrieval_payloads(gathered_payloads)

    # Compute retrieval metrics on rank 0
    results = {}
    if rank == 0:
        text_to_image, image_to_text = build_ground_truth_mapping(caption_counts)

        # Move to GPU for faster computation
        image_embs = image_embs.to(device)  # [N_images,D]
        text_embs = text_embs.to(device)  # [N_captions,D]

        # Text-to-Image retrieval
        t2i_recalls = calculate_recall_at_k(
            query=text_embs,
            target=image_embs,
            top_k=[1, 5, 10],
            ground_truth=text_to_image,
        )

        # Image-to-Text retrieval
        i2t_recalls = calculate_recall_at_k(
            query=image_embs,
            target=text_embs,
            top_k=[1, 5, 10],
            ground_truth=image_to_text,
        )

        ordered_caption_counts = [{"key": key, "caption_count": count} for key, count in sorted(keyed_caption_counts)]
        results = {
            "coco_t2i_r1": t2i_recalls[1] * 100,
            "coco_t2i_r5": t2i_recalls[5] * 100,
            "coco_t2i_r10": t2i_recalls[10] * 100,
            "coco_i2t_r1": i2t_recalls[1] * 100,
            "coco_i2t_r5": i2t_recalls[5] * 100,
            "coco_i2t_r10": i2t_recalls[10] * 100,
            "coco_images": image_embs.shape[0],
            "coco_captions": text_embs.shape[0],
            "coco_caption_counts_by_key": ordered_caption_counts,
            "coco_caption_counts_sha256": hashlib.sha256(
                json.dumps(ordered_caption_counts, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }

    return results


__all__ = ["evaluate_coco_retrieval", "evaluate_imagenet_zeroshot", "prepare_offline_semantic_text_encoder"]
