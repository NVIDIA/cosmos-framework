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

"""Recipe-system example for Stage-3 tokenizer DataCollections.

This script defines recipe-system sources, collections, and a top-level recipe
for the three-task Stage-3 tokenizer config:
- image caption
- image reconstruction
- video reconstruction

It mirrors the source mixtures already defined in tokenizer_data_sources.py and
produces collection names consumed by the datacollection-backed dataloader
helpers in dataset_provider.py (e.g., get_sparse_image_caption_datacollection_dataloader).

After changing collection names or weights, re-ingest into dev dirdb with:
    uv run python projects/cosmos3/cosmos3/tools/tokenizer/visual/data/cli_ingest_recipe_script.py \
        --script projects/cosmos3/cosmos3/tools/tokenizer/visual/stage3_recipe_collections.py \
        --storage-type gcp \
        --env-type dev \
        --access-type editor \
        --no-dry-run
"""

from __future__ import annotations

from typing import Any

IMAGE_CAPTION_DATASET = "image_caption_llava_ov_85m_en"
IMAGE_REC_DATASET = "image_rec_20260115_weighted_v3"
VIDEO_REC_DATASET = "video_rec_20260201_weighted_v3"

IMAGE_CAPTION_COLLECTION = "tok_image_caption_llava_ov_85m_en"
IMAGE_REC_COLLECTION = "tok_image_rec_20260115_weighted_v3"
VIDEO_REC_COLLECTION = "tok_video_rec_20260201_weighted_v3"

STAGE3_RECIPE_NAME = "TOK_STAGE3_RECIPE_GCP_EQMIX_V3"

TOKENIZER_IMAGE_DATASETS = {
    "image_caption_llava_ov_85m_en": {
        "nonsensitive": [
            "webdataset_image_v5/llava_ov_midtrain_85m_en",
        ],
    },
    "image_rec_20260115_weighted_v3": {
        "nonsensitive": [
            {"source": "webdataset_image_v5/coyo_700m", "sampling_rate": 0.055},
            {"source": "webdataset_image_v5/datacomp_1b", "sampling_rate": 0.055},
            {"source": "webdataset_image_v5/midjourney_v6_20240703", "sampling_rate": 0.12},
            {
                "source": "webdataset_synthetic/generations_hidream_filtered/gpt4o_mini_color_attribution",
                "sampling_rate": 0.35,
            },
            {
                "source": "webdataset_synthetic/generations_hidream_filtered/gpt4o_mini_counting",
                "sampling_rate": 0.35,
            },
            {
                "source": "webdataset_synthetic/generations_hidream_filtered/gpt4o_mini_spatial_relationships",
                "sampling_rate": 0.35,
            },
            {
                "source": "webdataset_synthetic/generations_hidream/stable_diffusion_prompts/stable_diffusion",
                "sampling_rate": 0.29,
            },
            {
                "source": "webdataset_synthetic/synthetic_scene_text",
                "sampling_rate": 1.34,
            },
            {
                "source": "webdataset_synthetic/synthetic_chinese_scene_text_v0",
                "sampling_rate": 1.34,
            },
            {
                "source": "webdataset_synthetic/synthetic_traditional_chinese_scene_text_v0",
                "sampling_rate": 2.16,
            },
            {
                "source": "webdataset_image_regular_text/screen2words_rico",
                "sampling_rate": 180.0,
            },
            {
                "source": "webdataset_image_regular_text/voxel51_rico",
                "sampling_rate": 46.0,
            },
            {
                "source": "webdataset_image_regular_text/slide_audit",
                "sampling_rate": 900.0,
            },
            {
                "source": "webdataset_image_regular_text/zennodo10k",
                "sampling_rate": 11.0,
            },
        ],
        "nonsensitive_sft_images": [
            {"source": "cosmos_reason2/eagle_sft/wdinfo/sam_77k/v2", "sampling_rate": 18.0},
            {
                "source": "cosmos_reason2/eagle_sft/wdinfo/object365_coordinate_train_coord_formatted/v1",
                "sampling_rate": 0.9,
            },
            {"source": "cosmos_reason2/eagle_sft/wdinfo/face_emotion/v1", "sampling_rate": 1500.0},
            {"source": "cosmos_reason2/eagle_sft/wdinfo/tmdb-celeb-10k/v1", "sampling_rate": 180.0},
            {"source": "cosmos_reason2/eagle_sft/wdinfo/synthdog/v1", "sampling_rate": 5.5},
            {"source": "cosmos_reason2/eagle_sft/wdinfo/gpt_hiertext/v1", "sampling_rate": 140.0},
            {"source": "cosmos_reason2/eagle_sft/wdinfo/textocr_gpt4v/v1", "sampling_rate": 75.0},
        ],
    },
}

TOKENIZER_VIDEO_DATASETS = {
    "video_rec_20260201_weighted_v3": {
        "sensitive": [
            {
                "source": "pretrainvideo_20260101_dedup_fullreshard_accumulated/v0",
                "sampling_rate": 0.0029063554668706778,
            },
            {"source": "spatialcropping_20250605/v0", "sampling_rate": 0.20515450354381254},
            {"source": "highquality_20250603/v0", "sampling_rate": 0.23934692080111467},
            {"source": "4k_20250607/v0", "sampling_rate": 0.23934692080111467},
            {"source": "a2d2/v2.6", "sampling_rate": 700.0},
            {"source": "agibot_202505/v2.4", "sampling_rate": 2.9063554668706777},
            {"source": "agibot_hand_left_202505/v2", "sampling_rate": 10.0},
            {"source": "agibot_hand_right_202505/v2", "sampling_rate": 20.0},
            {"source": "alpamayo_20252905/v0", "sampling_rate": 0.30773175531571884},
            {"source": "bridgev2p1_202505/v2.3", "sampling_rate": 5.0},
            {"source": "droid_success_left_202505/v2", "sampling_rate": 4.5},
            {"source": "droid_success_right_202505/v2", "sampling_rate": 4.5},
            {"source": "droid_success_wrist_202505/v2", "sampling_rate": 4.5},
            {"source": "gr00t_short_202505/v2.3", "sampling_rate": 50.0},
            {"source": "hq_finegym_202505/v3", "sampling_rate": 120.0},
            {"source": "hq_human_dynamics_202504/v4.1", "sampling_rate": 1.4531777334353388},
            {"source": "nexar/v2.6", "sampling_rate": 4.5},
            {"source": "onex_202505/v2.3", "sampling_rate": 12.0},
            {"source": "openx_short_cmu_playing_with_food_202505/v2.3", "sampling_rate": 7000.0},
            {
                "source": "openx_short_dlr_sara_pour_converted_externally_to_rlds_202505/v2.3",
                "sampling_rate": 2200.0,
            },
            {
                "source": "openx_short_iamlab_cmu_pickup_insert_converted_externally_to_rlds_202505/v2.3",
                "sampling_rate": 360.0,
            },
            {"source": "pexels_20250430/v4", "sampling_rate": 12.0},
            {"source": "physical-ai-special_202505/v4", "sampling_rate": 2.393469208011146},
            {"source": "physics-cosmos-db_202505/v2", "sampling_rate": 0.30773175531571884},
            {"source": "smartspace_20250425/v3", "sampling_rate": 6.5},
            {"source": "robomind_tienkung_top_202506/v2", "sampling_rate": 32.0},
            {"source": "robomind_agilex_left_202506/v2", "sampling_rate": 32.0},
            {"source": "robomind_agilex_right_202506/v2", "sampling_rate": 32.0},
            {"source": "robomind_agilex_front_202506/v2", "sampling_rate": 32.0},
        ],
    },
}


def _normalize_recipe_source_path(source: str, data_type: str) -> str:
    """Convert tokenizer source names into recipe-system wdinfo paths."""
    if data_type == "video":
        return source if source.startswith("wdinfo/") else f"wdinfo/{source}"
    return source if "wdinfo" in source else f"{source}/wdinfo"


def _flatten_dataset_sources(
    dataset_config: dict[str, list[str | dict[str, Any]]],
    data_type: str,
) -> tuple[dict[str, dict[str, str]], dict[str, float]]:
    """Convert one tokenizer dataset definition into recipe sources/weights."""
    recipe_sources: dict[str, dict[str, str]] = {}
    collection_weights: dict[str, float] = {}

    for sensitivity, entries in dataset_config.items():
        recipe_sources.setdefault(sensitivity, {})
        for entry in entries:
            if isinstance(entry, dict):
                source_name = str(entry["source"])
                sampling_rate = float(entry.get("sampling_rate", 1.0))
            else:
                source_name = str(entry)
                sampling_rate = 1.0

            recipe_sources[sensitivity][source_name] = _normalize_recipe_source_path(source_name, data_type)
            collection_weights[source_name] = sampling_rate

    return recipe_sources, collection_weights


def _build_sources() -> dict[str, dict[str, dict[str, str]]]:
    """Build the recipe `sources` dictionary for the Stage-3 tokenizer tasks."""
    image_sources: dict[str, dict[str, str]] = {}
    video_sources: dict[str, dict[str, str]] = {}

    for dataset_name in [IMAGE_CAPTION_DATASET, IMAGE_REC_DATASET]:
        dataset_sources, _ = _flatten_dataset_sources(TOKENIZER_IMAGE_DATASETS[dataset_name], data_type="image")
        for sensitivity, sources_by_name in dataset_sources.items():
            image_sources.setdefault(sensitivity, {})
            image_sources[sensitivity].update(sources_by_name)

    dataset_sources, _ = _flatten_dataset_sources(TOKENIZER_VIDEO_DATASETS[VIDEO_REC_DATASET], data_type="video")
    for sensitivity, sources_by_name in dataset_sources.items():
        video_sources.setdefault(sensitivity, {})
        video_sources[sensitivity].update(sources_by_name)

    return {
        "image": image_sources,
        "video": video_sources,
    }


def _build_collections() -> dict[str, dict[str, dict[str, float]]]:
    """Build the recipe `collections` dictionary for the Stage-3 tokenizer tasks."""
    _, image_caption_collection = _flatten_dataset_sources(
        TOKENIZER_IMAGE_DATASETS[IMAGE_CAPTION_DATASET], data_type="image"
    )
    _, image_rec_collection = _flatten_dataset_sources(TOKENIZER_IMAGE_DATASETS[IMAGE_REC_DATASET], data_type="image")
    _, video_rec_collection = _flatten_dataset_sources(TOKENIZER_VIDEO_DATASETS[VIDEO_REC_DATASET], data_type="video")

    return {
        "image": {
            IMAGE_CAPTION_COLLECTION: image_caption_collection,
            IMAGE_REC_COLLECTION: image_rec_collection,
        },
        "video": {
            VIDEO_REC_COLLECTION: video_rec_collection,
        },
    }


sources = _build_sources()

collections = _build_collections()

recipes = {
    STAGE3_RECIPE_NAME: {
        IMAGE_CAPTION_COLLECTION: {"type": "image", "ratio": 1.0},
        IMAGE_REC_COLLECTION: {"type": "image", "ratio": 1.0},
        VIDEO_REC_COLLECTION: {"type": "video", "ratio": 1.0},
    }
}
