#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Run LiDAR tokenizer verification inside the allocated GPU job container.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH=.

LOG=/tmp/lidar_tokenizer_verify_$$.log
exec > >(tee "$LOG") 2>&1

echo "=== host/gpu ==="
hostname
nvidia-smi -L || true
python -c 'import torch,sys; print(sys.executable, torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")'
python -c 'import natten; print("natten", getattr(natten, "__version__", "ok"))'

echo "=== CPU L0 pytest ==="
python -m pytest -q cosmos_framework/model/tokenizer/lidar/range_math_test.py::test_normalize_range_map_clips_and_scales \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_unnormalize_range_map_applies_validity \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_downsampler_keeps_nearest_nonzero_return \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_downsampler_keeps_value_from_nearest_return \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_prepare_lidar_video_shape_and_prepend \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_prepare_lidar_video_3ch_shape_channels_and_range \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_prepare_lidar_video_3ch_without_intensity_fills_occupied_rays_with_one \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_prepare_lidar_video_3ch_reduces_to_1800_with_matched_values \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_lidar_circular_padding_and_central_crop_round_trip \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_undo_model_width_transform_restores_v0_semantic_width \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_prepare_lidar_video_3ch_invalidates_out_of_range_returns \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_lidar_range_normalization_differs_between_100m_and_300m \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_validate_lidar_layout_rejects_asymmetric_or_non_divisor_widths \
  cosmos_framework/tools/tokenizer/lidar/visualize_test.py::test_visualization_loader_uses_native_three_channel_input \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_load_prepared_lidar_video_3ch_selects_source_frame_interval \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_frame_count_and_compression_math_lidar \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_load_prepared_range_video_selects_source_frame_interval_from_bytes \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_normalize_intensity_values_accepts_unit_float_and_uint8 \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_normalize_intensity_values_clips_small_float_roundoff_without_rescaling \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_normalize_intensity_values_rejects_unscaled_float_values \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_load_prepared_range_video_rejects_clip_mismatch \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_load_prepared_range_video_rejects_incomplete_selected_frame \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_load_prepared_range_video_ignores_incomplete_out_of_interval_frame \
  cosmos_framework/checkpoint/tokenizer_lidar_remap_test.py::test_checkpoint_key_remapping_ignores_training_state \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_frame_count_and_compression_math \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_rasterize_sparse_range_frame_scatters_returns \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_rasterize_sparse_range_frame_rejects_out_of_range_indices \
  cosmos_framework/data/tokenizer/lidar/preprocessing_test.py::test_load_real_lidar_sample_and_preprocessing \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_encode_passes_the_whole_clip_in_one_call \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_encode_ignores_an_empty_intensity_channel \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_encode_metric_three_channel_uses_shared_normalization \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_decode_passes_the_whole_latent_in_one_call \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_decode_takes_a_per_call_validity_threshold \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_configured_streaming_windows_long_clips \
  cosmos_framework/model/tokenizer/lidar/codec_v1_test.py::test_lidar_compression_is_inferred_from_network_architecture \
  cosmos_framework/model/tokenizer/lidar/codec_v1_test.py::test_four_level_stack_reaches_symmetric_16x16_compression \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_decode_resolves_the_mask_channel_to_the_dataloader_convention \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_decode_without_a_cut_hands_out_probability_not_logits \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_decode_normalized_resolves_the_mask_channel_too \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_decode_validity_threshold_moves_the_resolved_mask \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_decoded_mask_channel_survives_the_display_path \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_v0_and_v1_decode_agree_on_the_public_contract \
  cosmos_framework/runtime/manifests/lidar_tokenizer_test.py::test_v0_decode_reaches_the_display_path_without_a_version_branch \
  cosmos_framework/model/tokenizer/lidar/network/transformer_vae_test.py::test_streaming_encode_decode_matches_oneshot_for_short_clips \
  cosmos_framework/model/tokenizer/lidar/network/transformer_vae_test.py::test_streaming_cache_limit_keeps_only_prior_context_frames \
  cosmos_framework/model/tokenizer/lidar/network/transformer_vae_test.py::test_transformer_vae_imports_without_natten_and_explains_at_use_site \
  --override-ini='addopts=' -m 'L0' -s

echo "=== GPU reconstruction (S3 assets) ==="
python -m pytest -q cosmos_framework/runtime/manifests/lidar_reconstruction_test.py::test_real_checkpoint_reconstruction \
  -k 'test_real_checkpoint_reconstruction' \
  --override-ini='addopts=' --L1 -s

echo "=== graphify ==="
python -c "from graphify.watch import _rebuild_code; from pathlib import Path; _rebuild_code(Path('.'))" || echo "graphify unavailable"

echo "LOG=$LOG"
echo "DONE"
