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

# Lance-backed SFT *image* dataset. All the Lance plumbing (table mirroring,
# sharding, caption selection, download prefetch, tokenization) lives in
# ``LanceSFTDatasetBase``; this module adds still-image decoding + cropping and
# s3r byte-range downloads (images live as tar-shard members, not whole objects).
#
# Table schema (see ``step_3_build_sft_image_lance.py``):
#   uuid, image_s3_range, source_dataset, height, width, format,
#   caption_short, caption_descriptive, caption_dense,
#   caption_cosmos_captioner_image, legacy_tag, new_tag

import json
import random
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image as _PIL_Image

from cosmos_framework.datasets.generator.local_datasets.helper import (
    contains_lone_surrogate,
    download_s3_range,
    find_first_string_value,
    get_aspect_ratio_for_image_stochastic,
    normalize_unicode_to_ascii,
)
from cosmos_framework.datasets.generator.local_datasets.lance_sft_dataset import (
    _NULL_TEXT,
    DEFAULT_CREDENTIAL_PATH,
    LanceSFTDatasetBase,
)
from cosmos_framework.datasets.generator.utils import IMAGE_RES_SIZE_INFO
from cosmos_framework.runtime.logging import log


# Plain-text caption columns from the image SFT table.
_TEXT_CAPTION_FIELDS: tuple[str, ...] = (
    "caption_dense",
    "caption_descriptive",
    "caption_short",
)
# Structured JSON caption column; ``comprehensive_t2i_caption`` is extracted.
_STRUCTURED_CAPTION_FIELDS: tuple[str, ...] = ("caption_cosmos_captioner_image",)
_STRUCTURED_CAPTION_KEYS: frozenset[str] = frozenset(_STRUCTURED_CAPTION_FIELDS)

# All caption columns a user may reference via ``caption_keys``.
_ALL_CAPTION_KEYS: tuple[str, ...] = (
    *_TEXT_CAPTION_FIELDS,
    *_STRUCTURED_CAPTION_FIELDS,
)

# Default sampling weights across caption columns (used when ``caption_keys`` is None).
_DEFAULT_CAPTION_KEYS: dict[str, float] = {
    "caption_short": 0.1,
    "caption_descriptive": 0.2,
    "caption_dense": 0.7,
    "caption_cosmos_captioner_image": 0.3,
}


class LanceSFTImageDataset(LanceSFTDatasetBase):
    """Lance-backed SFT dataset that decodes images referenced by ``image_s3_range``."""

    DEFAULT_DATASOURCE_NAME = "lance_sft_image"

    ALL_CAPTION_KEYS = _ALL_CAPTION_KEYS
    DEFAULT_CAPTION_KEYS = _DEFAULT_CAPTION_KEYS

    def _res_size_info(self) -> dict[str, Any]:
        return IMAGE_RES_SIZE_INFO

    def _media_columns(self) -> list[str]:
        # Images use uuid + s3r byte-range URI (not video_span_uuid / clip_url).
        return ["uuid", "source_dataset", "image_s3_range", "width", "height", "format"]

    def _row_uuid(self, row: dict[str, Any]) -> str:
        return str(row["uuid"])

    def _media_url(self, row: dict[str, Any]) -> str:
        return str(row["image_s3_range"])

    def _download_media_bytes(self, client: Any, url: str) -> bytes | None:
        # ``image_s3_range`` is an s3r tar-member byte range, not a whole object.
        return download_s3_range(client, url)

    def _download_filename(self, row: dict[str, Any]) -> str:
        uuid = self._row_uuid(row).replace("/", "_")
        fmt = str(row.get("format") or "jpg").lstrip(".").lower() or "jpg"
        return f"{uuid}.{fmt}"

    def _select_caption(self, uuid: str, row: dict[str, Any]) -> tuple[str, str] | None:
        """Weighted pick of one populated caption column from the row.

        Images have no temporal windows, so a caption is drawn directly from the
        row: one of the ``caption_keys`` columns is chosen with probability
        proportional to its weight (restricted to columns that are actually
        populated). Returns ``(text, caption_style)`` — structured JSON columns
        yield the extracted ``comprehensive_t2i_caption`` (style
        ``"caption_json"``); plain-text columns yield the raw text (style = column
        name). Returns ``None`` if no selected column is populated or parsing
        fails.
        """
        present = [(k, w) for k, w in self.caption_keys.items() if row.get(k)]
        if not present:
            return None
        keys = [k for k, _ in present]
        weights = [w for _, w in present]
        caption_key = random.choices(keys, weights=weights, k=1)[0]
        raw = row[caption_key]

        if caption_key not in _STRUCTURED_CAPTION_KEYS:  # Plain-text dense caption
            return raw, caption_key

        # Structured caption is a JSON-encoded dict; extract the t2i field.
        caption_dict = json.loads(raw)
        if isinstance(caption_dict, list):
            # Sometimes the caption is a list with a single dict element
            caption_dict = caption_dict[0] if caption_dict else None
        if not isinstance(caption_dict, dict):
            log.warning(f"caption_dict is not a dict! {caption_dict}")
            return None
        text = find_first_string_value(caption_dict, "comprehensive_t2i_caption")
        if text is None:
            log.warning(f"Failed to extract comprehensive_t2i_caption {uuid} {caption_dict}", rank0_only=False)
            return None
        return text, "caption_json"

    def process_one_sample(
        self,
        uuid: str,
        row: dict,
        media_path: str,
    ) -> dict | None:
        """Decode an image, sample a caption, and prepare a training sample."""
        try:
            pil_image = _PIL_Image.open(media_path).convert("RGB")
        except Exception as e:
            log.warning(f"Failed to decode image {uuid}: {e}", rank0_only=False)
            return None

        input_w, input_h = pil_image.size
        aspect_ratio = get_aspect_ratio_for_image_stochastic(input_w, input_h)
        image_output_sizes = self.output_sizes  # IMAGE_RES_SIZE_INFO[resolution]
        if aspect_ratio not in image_output_sizes:
            return None

        target_w, target_h = image_output_sizes[aspect_ratio]
        resize_ratio = max(target_w / input_w, target_h / input_h)
        pil_image = pil_image.resize(
            (round(input_w * resize_ratio), round(input_h * resize_ratio)),
            _PIL_Image.Resampling.BICUBIC,
        )
        crop_x = round((pil_image.width - target_w) / 2)
        crop_y = round((pil_image.height - target_h) / 2)
        pil_image = pil_image.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))

        img_np = np.transpose(np.array(pil_image), (2, 0, 1))
        image_tensor = torch.from_numpy(np.ascontiguousarray(img_np)).to(torch.uint8)

        # Pick a caption directly from the row (no temporal windows for images).
        selected = self._select_caption(uuid, row)
        if selected is None:
            return None
        text, caption_style = selected

        if random.random() < 0.5:
            text = normalize_unicode_to_ascii(text)
        if contains_lone_surrogate(text):
            log.warning(
                f"Skipping {uuid}: caption contains lone surrogate(s) (unencodable to utf-8): {text!r}",
                rank0_only=False,
            )
            return None
        caption = self._jsonify_caption(
            {"comprehensive_t2i_caption": text},
            resolution={"H": target_h, "W": target_w},
            aspect_ratio=aspect_ratio,
        )

        if self.cfg_dropout_rate > 0 and random.random() < self.cfg_dropout_rate:
            caption = _NULL_TEXT
        text_ids, caption = self._tokenize_caption(caption)

        return dict(
            __key__=uuid,
            __url__=media_path,
            dataset_name=self.datasource_name,
            images=image_tensor,
            padding_mask=torch.zeros((1, target_h, target_w), dtype=torch.float32),
            image_size=torch.tensor([target_h, target_w, target_h, target_w], dtype=torch.float32),
            ai_caption=caption,
            sampled_caption_style=caption_style,
            text_token_ids=torch.tensor(text_ids),
            fps=24,
            num_frames=1,
        )


def get_lance_sft_image_dataset(
    lance_uri: str,
    credential_path: str = DEFAULT_CREDENTIAL_PATH,
    resolution: str = "480",
    tokenizer_config: Optional[Any] = None,
    cfg_dropout_rate: float = 0.1,
    caption_keys: dict[str, float] | None = None,
    global_shuffle_seed: int = 1234,
    num_download_threads: int = 4,
    max_samples_per_shard: int | None = None,
    datasource_name: str | None = None,
    sample_weight_column: str = "sample_weight",
    **kwargs,
) -> LanceSFTImageDataset:
    """Create an SFT *image* dataset backed by a Lance table.

    Shares the sharding / caption-selection machinery with the video loader but
    decodes still images fetched via ``image_s3_range`` (s3r tar-member ranges)
    and emits ``images`` samples. Valid ``caption_keys`` are
    ``caption_short`` / ``caption_descriptive`` / ``caption_dense`` /
    ``caption_cosmos_captioner_image``. Default weights are 0.1 / 0.2 / 0.7 / 0.3.
    See ``get_lance_sft_video_dataset`` for the common arguments.

    Returns:
        A ``LanceSFTImageDataset`` instance.
    """
    if kwargs:
        log.info(f"Unknown kwargs for get_lance_sft_image_dataset: {kwargs}")
    assert resolution in IMAGE_RES_SIZE_INFO.keys(), "The provided resolution cannot be found in IMAGE_RES_SIZE_INFO."

    return LanceSFTImageDataset(
        lance_uri=lance_uri,
        credential_path=credential_path,
        resolution=resolution,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        caption_keys=caption_keys,
        global_shuffle_seed=global_shuffle_seed,
        num_download_threads=num_download_threads,
        max_samples_per_shard=max_samples_per_shard,
        datasource_name=datasource_name,
        sample_weight_column=sample_weight_column,
    )


if __name__ == "__main__":
    import os  # noqa: I001
    from pathlib import Path

    import torch.distributed as dist

    from cosmos_framework.configs.core.lazy_call import LazyCall as L
    from cosmos_framework.configs.base.defaults.reasoner import create_qwen2_tokenizer_with_download
    from cosmos_framework.datasets.generator.joint_dataloader import custom_collate_fn

    debug_image_dir = Path("results/debug_lance_images")
    debug_image_dir.mkdir(parents=True, exist_ok=True)

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    if rank == 0:
        print(f"World size: {world_size}")

    tokenizer_config: Any = L(create_qwen2_tokenizer_with_download)(
        pretrained_model_name="Qwen/Qwen3-VL-8B-Instruct",
        config_variant="gcp",
    )
    dataset = get_lance_sft_image_dataset(
        resolution="480",
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=0.0,
        # max_samples_per_shard=200,
    )
    print(f"\n[Rank {rank}] Dataset created successfully!")

    num_workers = 2
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=custom_collate_fn,
        in_order=False,
    )

    max_batches = 20
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= max_batches:
            break
        sample = {}
        for key, value in batch.items():
            if isinstance(value, list):
                sample[key] = value[0]
            elif isinstance(value, torch.Tensor):
                sample[key] = value[0]
            else:
                sample[key] = value

        print("-" * 100)
        print(f"[Rank {rank}] Batch {batch_idx + 1}")
        print(f"  UUID:          {sample.get('__key__', 'N/A')}")
        print(f"  Dataset:       {sample.get('dataset_name', 'N/A')}")
        print(f"  Caption style: {sample.get('sampled_caption_style', 'N/A')}")

        image_tensor = sample.get("images")
        if isinstance(image_tensor, torch.Tensor):
            print(f"  Image Shape:   {tuple(image_tensor.shape)} (C x H x W)")
            image_array = image_tensor.permute(1, 2, 0).cpu().numpy()  # [H,W,C]
            image = _PIL_Image.fromarray(image_array)
            image_id = str(sample.get("__key__", f"batch_{batch_idx}")).replace("/", "_")[:120]
            out_path = debug_image_dir / f"rank{rank}_{image_id}.jpg"
            image.save(out_path, quality=95)
            print(f"  Saved image:   {out_path}")

        caption = sample.get("ai_caption", "")
        if caption:
            print(f"  Caption Len:   {len(caption)} chars")
            print(f"  Caption:       {caption[:500]}")

    dist.barrier()
    if rank == 0:
        print("\nAll ranks completed.")
    dist.destroy_process_group()
