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


"""Reasoner data settings.

Moved unchanged from ``configs/base/reasoner/defaults/config.py`` (OWNERSHIP_MAP M-2.16). The
legacy root ``Config`` that carried it as ``data_setting`` stays with its legacy config groups.
"""

import attrs


@attrs.define(slots=False)
class DataSetting:
    """Configuration for data.

    Attributes:
        qwen_min_video_token_length: Minimum video token length per video.
        qwen_max_video_token_length: Maximum video token length.
        qwen_max_video_frames: Optional deterministic decoded-frame ceiling per video.
        qwen_adaptive_video_token_budget: Shrink video tokens when a row exceeds max_tokens.
        qwen_adaptive_video_token_safety_margin: Tokens reserved after adaptive retokenization.
        qwen_max_fps_thres: Maximum accepted native video FPS.
        qwen_target_fps: Target fps for video sampling.
        qwen_video_total_decoding_timeout: Seconds allowed for decoding one whole video, on top of the 60-s per-chunk
            limit; None bounds only the chunks, so one slow 768-frame video may hold a worker for 24 minutes.
        keep_raw_media: Emit the debug-only raw_image / raw_video tensors; disable for long-context runs.
        qwen_media_policy: "budget" sizes images and videos by the per-sample budgets above. "per_item" shows every
            image and video by the processor's saved config (preprocessor_config.json / video_preprocessor_config.json
            of the checkpoint), one rule for every turn and every video length. Images are left to the processor,
            which applies the config itself. Videos are decoded by the dataloader (BytesToMedia) at the config's rate
            and pixel budget, each frame shrunk while decoding so that a long video never sits in memory at full
            size. A vLLM server loading the same checkpoint applies the same pixel bounds to every request; its
            frame rate and frame cap are engine settings (--media-io-kwargs video fps, a 768-frame cap), so set those
            to the config's values. Which pixels an item carries is decided before loading, by the data builder or by
            the model's own tool calls; a row whose item asks for its own view with qwen-vl-utils keys is dropped. The
            qwen_video_* settings below replace single video rules, in training only. Media are never shrunk to fit
            max_tokens: with qwen_drop_over_max_length=False an over-length row keeps its first max_tokens tokens when
            no media token lies beyond the cut; with True it is dropped whole, the recommended setting for
            trajectories, whose answer sits at the end. Presets (stock, K3 no-cap 4 fps, K3-mirror) and how to stage,
            train, pack, export and serve with them: cosmos_framework/docs/reasoner_qwen3vl_media_policy.md.
        qwen_drop_without_training_target: Drop a row whose truncation leaves no supervised token, whatever
            qwen_drop_over_max_length says. Off by default so existing runs and their packing catalogs are unchanged;
            turn it on for trajectory recipes.
        qwen_video_fps: per_item: sampling rate of a video; None follows the config's fps.
        qwen_video_total_tokens: per_item: tokens per video, shared by its frames (no single frame is capped, as in
            HF); None follows the config's video longest_edge (pixels of all frames together).
        qwen_video_max_frames: per_item: frame cap per video (the per_item counterpart of qwen_max_video_frames); None
            follows the config's max_frames.
        qwen_video_min_frames: per_item: frame floor; None follows the config's min_frames.
        qwen_video_min_pair_tokens: per_item: floor per frame pair; None follows the config's video shortest_edge at
            its min_frames.
        text_chat_order: Order of text items in user messages.
        strip_thinking_prob: Per-sample probability of converting thinking data into non-thinking data.
        text_media_shuffle_ratio: Probability of swapping a single-media user turn's media and text (ordinary loader);
            0 keeps every conversation's order, e.g. when distilling another model's traces.
        offline_pack_text_media_shuffle_ratio: Offline packing only. Probability of swapping a user turn's
            media and text, pinned to sample epoch 0 so measurement, restarts and training see the same order.
            0.01 matches the ordinary loader; 0 reproduces packs built without the swap. Part of the packing
            contract: changing it needs a new packing plan (the Lance cache is reused).
        custom_system_prompt: Fallback prompt used when probabilistic replacement is disabled.
        strip_original_system_prompt: Legacy removal of all source system messages before optional injection.
        system_prompt_injection_prob: None preserves legacy behavior. A probability opts into augmentation and requires stripping to be disabled.
        distributor_type: "with_replace" (WeightedShardlistBasic) or "no_replace" (NoReplaceShardlistBasic).
        distributor_seed: Seed for the distributor.
        max_batch_size: Hard cap on the number of samples in each dynamic batch.
        max_tokens: Per-sample token limit used by filtering.
        max_tokens_in_batch: Padded-token budget for dynamic batching.
        long_threshold: Single seed-sample length threshold that emits the sample alone.
        data_stats_writer_enabled: Write per-sample parquet rows at every checkpoint save; a checkpoint
            counts as complete only once its rows are flushed and merged.
        lance_cache_manifest: Recipe cache manifest reusing pinned local or remote Lance sources.
        lance_data_root: Absolute local root of a receipt-backed conversation Lance export.
    """

    qwen_min_video_token_length: int = 16
    qwen_max_video_token_length: int = 8192
    qwen_max_video_frames: int | None = None
    qwen_max_image_token_length: int = 8192
    qwen_adaptive_video_token_budget: bool = False
    qwen_adaptive_video_token_safety_margin: int = 128
    qwen_max_fps_thres: float = 60.0
    qwen_target_fps: float = 4.0
    qwen_video_total_decoding_timeout: int | None = None
    keep_raw_media: bool = True
    qwen_media_policy: str = attrs.field(default="budget", validator=attrs.validators.in_({"budget", "per_item"}))
    qwen_video_fps: float | None = None
    qwen_video_total_tokens: int | None = None
    qwen_video_max_frames: int | None = None
    qwen_video_min_frames: int | None = None
    qwen_video_min_pair_tokens: int | None = None
    use_native_edge_processor: bool = False
    video_timestamp_mode: str = attrs.field(
        default="qwen_index",
        validator=attrs.validators.in_({"qwen_index", "legacy_fps", "source_pts"}),
    )
    qwen_video_temporal_mode: str = attrs.field(
        default="native", validator=attrs.validators.in_({"native", "framewise"})
    )
    qwen_drop_over_max_length: bool = False
    qwen_drop_without_training_target: bool = False
    text_chat_order: str = attrs.field(
        default="text_end",
        validator=attrs.validators.in_({"text_end", "text_start", "random"}),
    )
    strip_thinking_prob: float = attrs.field(
        default=0.0,
        validator=attrs.validators.and_(
            attrs.validators.instance_of((int, float)),
            attrs.validators.ge(0.0),
            attrs.validators.le(1.0),
        ),
    )
    text_media_shuffle_ratio: float = attrs.field(
        default=0.01,
        validator=attrs.validators.and_(
            attrs.validators.instance_of((int, float)),
            attrs.validators.ge(0.0),
            attrs.validators.le(1.0),
        ),
    )
    offline_pack_text_media_shuffle_ratio: float = attrs.field(
        default=0.01,
        validator=attrs.validators.and_(
            attrs.validators.instance_of((int, float)),
            attrs.validators.ge(0.0),
            attrs.validators.le(1.0),
        ),
    )
    # Preserve processor-specific supervision unless reproducing an older packed run.
    mask_inserted_reasoning_prefix: bool = False
    # Optional Jinja template file; None keeps the model native template.
    chat_template_path: str | None = None
    custom_system_prompt: str | None = "You are a helpful assistant."
    strip_original_system_prompt: bool = False
    system_prompt_injection_prob: float | None = None
    temporal_localization_output_format: str = attrs.field(
        default="random",
        validator=attrs.validators.in_({"dense_video_caption", "temporal_localization", "temporal_caption", "random"}),
    )
    temporal_localization_fps: float = 1.0
    # FormatDescribeAnything URL matcher, shared by training and offline packing.
    describe_anything_timestamp_urls: list[str] = attrs.field(
        factory=lambda: ["describe-anything-dataset", "describe_anything_judged_strict_20261006"]
    )
    # For packed dataset
    max_batch_size: int = 1
    max_tokens: int = 16000
    max_tokens_in_batch: int = 16000
    long_threshold: int = 6400
    # "with_replace" (WeightedShardlistBasic) or "no_replace" (NoReplaceShardlistBasic).
    distributor_type: str = attrs.field(
        default="with_replace",
        validator=attrs.validators.in_({"with_replace", "no_replace"}),
    )
    distributor_seed: int = 1993
    webdataset_detshuffle: bool = False
    num_data_workers: int = 8
    data_prefetch_factor: int | None = 1
    val_split_ratio: float = 0.0
    recipe_name: str | None = None
    data_stats_writer_enabled: bool = False
    lance_cache_manifest: str | None = None
    lance_data_root: str | None = None
    # Safe opt-in switch used by ``lance_recipe_selectable``. The legacy explicit
    # ``lance_offline_pack_recipe`` config remains available for exact resume compatibility.
    offline_pack_enabled: bool = False
    # Complete planned packs per rank/forward; distinct from the unpacked sample cap.
    offline_pack_batch_size: int = attrs.field(default=1, validator=attrs.validators.ge(1))
    # Inert unless an offline-pack data config is selected.
    offline_pack_recipe_manifest: str | None = None
    # Explicitly permit runtime preprocessing/length changes; artifact integrity remains strict.
    offline_pack_allow_augmentor_mismatch: bool = False
    offline_pack_allow_length_mismatch: bool = False
    offline_pack_schedule_path: str | None = None
    offline_pack_validation_schedule_path: str | None = None
    # Used only by the opt-in mixed-pack loader groups; existing defaults are unchanged.
    offline_pack_mixture_schedule_paths: list[str] | None = None
    offline_pack_recipe_source_manifest: str | None = None
    offline_pack_recipe_output_root: str | None = None
    # Opt-in persistent publication root; catalogs must already have been published offline.
    offline_pack_artifact_root: str | None = None
    # Optional integrity pin for the local recipe manifest.
    # Required with an explicit published manifest; pin this alongside the URI on resume.
    offline_pack_recipe_manifest_sha256: str | None = None
    offline_pack_recipe_auto_prepare: bool = False
    # Per-epoch launch requirement; does not change a published plan's content identity.
    offline_pack_minimum_required_packs: int = attrs.field(default=0, validator=attrs.validators.ge(0))
    # The packed training resolver rejects setting both draw options before artifact I/O.
    # Coverage computes total draws from all catalog rows plus weighted extras.
    offline_pack_recipe_total_draws: int | None = None
    offline_pack_recipe_weighted_extra_draws: int | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.ge(0)),
    )
    offline_pack_recipe_required_training_epochs: int = attrs.field(
        default=1,
        validator=attrs.validators.ge(1),
    )
    offline_pack_recipe_max_members_per_shard: int = attrs.field(
        default=262_144,
        validator=attrs.validators.ge(1),
    )
    offline_pack_recipe_packing_workers: int = attrs.field(
        default=1,
        validator=attrs.validators.ge(1),
    )
    offline_pack_recipe_global_ordering_mode: str = attrs.field(
        default="epoch_permuted",
        validator=attrs.validators.in_({"epoch_permuted", "legacy_direct"}),
    )
    offline_pack_skip_recoverable_drops: bool = False
    offline_pack_max_consecutive_skipped_packs: int = attrs.field(
        default=32,
        validator=attrs.validators.ge(1),
    )
