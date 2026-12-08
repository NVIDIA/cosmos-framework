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

from __future__ import annotations  # noqa: I001 - preserve source import order

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_framework.tools.tokenizer.visual.visualize_encoder_attention import (
    AttentionQuerySelection,
    ImageResizeCropMetadata,
    PatchTextAlignmentResult,
    PromptEmbeddingSpec,
    ReconstructionSensitivityResult,
    apply_backend_environment_overrides,
    build_patch_attention_grid,
    build_probe_outlier_audit,
    build_self_attention_attn_artifact,
    build_self_attention_drift_metadata,
    build_self_attention_qkv_artifact,
    compute_attention_rollout,
    compute_patch_text_alignment_from_pooling_head,
    compute_patch_token_norms,
    compute_per_layer_drift_summaries,
    compute_query_patch_box_in_original_image,
    compute_reconstruction_error_map,
    compute_reconstruction_sensitivity_from_final_features,
    extract_drift_metric_series,
    extract_probe_attention_heads,
    get_patch_token_index,
    model_range_tensor_to_pil_image,
    normalize_attention_map,
    prepare_image_for_visualization,
    project_attention_crop_to_original_resolution,
    project_crop_map_to_original_resolution,
    recompute_attention_chunks_from_saved_qk,
    reduce_attention_matrix_to_mean_received_attention,
    reduce_rollout_to_mean_received_attention,
    render_attention_overlay,
    render_comparison_panel,
    render_outlier_token_analysis,
    render_patch_text_alignment_maps,
    render_probe_attention_maps,
    render_reconstruction_artifacts,
    render_reconstruction_sensitivity_artifacts,
    render_saved_self_attention_rollout,
    resolve_query_patch_from_original_pixel,
    resolve_rollout_query_selection,
    restore_backend_environment,
    select_top_fraction_outliers,
    slugify_artifact_name,
    summarize_layerwise_patch_norms,
    summarize_top_patch_coordinates,
    validate_saved_self_attention_artifacts,
    write_bundle_summary,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_prepare_image_for_visualization_matches_exact_sparse_eval_geometry() -> None:
    image = Image.fromarray(np.zeros((400, 600, 3), dtype=np.uint8), mode="RGB")

    model_input, _, model_view_image, metadata = prepare_image_for_visualization(
        image,
        patch_size=(4, 16, 16),
    )

    assert tuple(model_input.shape) == (1, 4, 336, 512, 3)
    assert model_view_image.size == (512, 336)
    assert metadata.resized_width == 512
    assert metadata.resized_height == 341
    assert metadata.crop_left == 0
    assert metadata.crop_top == 2
    assert metadata.crop_width == 512
    assert metadata.crop_height == 336
    assert metadata.original_projection_mode == "resample"


def test_extract_probe_attention_heads_returns_one_row_per_head() -> None:
    payload = {
        "attn": [
            torch.tensor(
                [
                    [
                        [0.10, 0.30, 0.50],
                        [0.20, 0.40, 0.60],
                    ]
                ],
                dtype=torch.float32,
            )
        ]
    }

    per_head_attention = extract_probe_attention_heads(payload)

    expected = torch.tensor(
        [
            [0.10, 0.30, 0.50],
            [0.20, 0.40, 0.60],
        ],
        dtype=torch.float32,
    )  # [H,N]
    torch.testing.assert_close(per_head_attention, expected, atol=1e-7, rtol=1e-7)


def test_slugify_artifact_name_normalizes_prompt_labels() -> None:
    assert slugify_artifact_name("Woman With Hat!") == "woman-with-hat"
    assert slugify_artifact_name("   ") == "prompt"


def test_compute_patch_token_norms_and_select_top_fraction_outliers() -> None:
    patch_features = torch.tensor(
        [
            [3.0, 4.0],
            [0.0, 2.0],
            [0.0, 0.5],
            [1.0, 0.0],
        ],
        dtype=torch.float32,
    )  # [N,C]

    patch_norms = compute_patch_token_norms(patch_features)  # [N]
    outlier_mask, threshold_value = select_top_fraction_outliers(patch_norms, top_fraction=0.25)  # [N], scalar

    expected_norms = torch.tensor([5.0, 2.0, 0.5, 1.0], dtype=torch.float32)  # [N]
    expected_mask = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)  # [N]
    torch.testing.assert_close(patch_norms, expected_norms, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(outlier_mask, expected_mask, atol=1e-7, rtol=1e-7)
    assert threshold_value == pytest.approx(5.0, abs=1e-7)


def test_summarize_layerwise_patch_norms_reports_percentiles() -> None:
    layer_outputs = [
        torch.tensor(
            [
                [3.0, 4.0],
                [0.0, 2.0],
            ],
            dtype=torch.float32,
        ),  # [N,C]
        torch.tensor(
            [
                [6.0, 8.0],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
        ),  # [N,C]
    ]

    summaries = summarize_layerwise_patch_norms(layer_outputs)

    assert [summary["layer_idx"] for summary in summaries] == [0, 1]
    assert summaries[0]["max"] == pytest.approx(5.0, abs=1e-7)
    assert summaries[1]["max"] == pytest.approx(10.0, abs=1e-7)
    assert summaries[1]["p98"] >= summaries[1]["p95"]


def test_summarize_top_patch_coordinates_returns_ranked_patch_locations() -> None:
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    patch_values = torch.tensor([0.1, 0.9, 0.3], dtype=torch.float32)  # [N]

    summary = summarize_top_patch_coordinates(coords, patch_values, top_k=2)

    assert summary == [
        {"rank": 1, "token_index": 1, "patch_y": 0, "patch_x": 1, "value": 0.8999999761581421},
        {"rank": 2, "token_index": 2, "patch_y": 1, "patch_x": 0, "value": 0.30000001192092896},
    ]


def test_build_patch_attention_grid_maps_h_to_row_and_w_to_col() -> None:
    coords = torch.tensor(
        [
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    values = torch.tensor([0.2, 0.3, 0.1, 0.4], dtype=torch.float32)  # [N]

    grid = build_patch_attention_grid(coords, values)

    expected = torch.tensor([[0.1, 0.3], [0.2, 0.4]], dtype=torch.float32)  # [Y,X]
    torch.testing.assert_close(grid, expected, atol=0.0, rtol=0.0)


def test_build_patch_attention_grid_rejects_non_image_coords() -> None:
    coords = torch.tensor([[1, 0, 0, 0]], dtype=torch.int64)  # [N,4]
    values = torch.tensor([1.0], dtype=torch.float32)  # [N]

    with pytest.raises(AssertionError, match="coords\\[:,0\\] == 0"):
        build_patch_attention_grid(coords, values)


def test_project_attention_crop_to_original_resolution_places_crop_back_correctly() -> None:
    grid = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)  # [Y,X]
    metadata = ImageResizeCropMetadata(
        original_width=8,
        original_height=4,
        resized_width=8,
        resized_height=4,
        crop_left=2,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )

    crop_heatmap, original_heatmap = project_attention_crop_to_original_resolution(grid, metadata)

    expected_crop = torch.tensor(
        [
            [1.0, 1.0, 2.0, 2.0],
            [1.0, 1.0, 2.0, 2.0],
            [3.0, 3.0, 4.0, 4.0],
            [3.0, 3.0, 4.0, 4.0],
        ],
        dtype=torch.float32,
    )  # [Hc,Wc]
    expected_original = torch.tensor(
        [
            [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 3.0, 4.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 3.0, 4.0, 4.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )  # [Ho,Wo]
    torch.testing.assert_close(crop_heatmap, expected_crop, atol=0.0, rtol=0.0)
    torch.testing.assert_close(original_heatmap, expected_original, atol=0.0, rtol=0.0)


def test_project_attention_crop_to_original_resolution_keeps_top_right_hotspot_in_top_right() -> None:
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 2, 0],
            [0, 0, 3, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    values = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)  # [N]
    metadata = ImageResizeCropMetadata(
        original_width=8,
        original_height=2,
        resized_width=8,
        resized_height=2,
        crop_left=0,
        crop_top=0,
        crop_width=8,
        crop_height=2,
        resize_scale=1.0,
    )

    grid = build_patch_attention_grid(coords, values)
    _, original_heatmap = project_attention_crop_to_original_resolution(grid, metadata)

    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )  # [H,W]
    torch.testing.assert_close(original_heatmap, expected, atol=0.0, rtol=0.0)


def test_render_attention_overlay_preserves_original_size() -> None:
    image = Image.fromarray(np.full((4, 8, 3), 32, dtype=np.uint8), mode="RGB")
    heatmap = torch.ones((4, 8), dtype=torch.float32)  # [H,W]

    overlay = render_attention_overlay(image, heatmap, alpha=0.5)
    overlay_array = np.asarray(overlay)

    assert overlay.size == image.size
    assert overlay_array.shape == (4, 8, 3)
    assert overlay_array.dtype == np.uint8


def test_project_crop_map_to_original_resolution_pastes_crop_region() -> None:
    crop_map = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32)  # [Hc,Wc]
    metadata = ImageResizeCropMetadata(
        original_width=8,
        original_height=4,
        resized_width=8,
        resized_height=4,
        crop_left=2,
        crop_top=1,
        crop_width=2,
        crop_height=2,
        resize_scale=1.0,
    )

    original_map = project_crop_map_to_original_resolution(crop_map, metadata)

    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.2, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )  # [H,W]
    torch.testing.assert_close(original_map, expected, atol=0.0, rtol=0.0)


def test_compute_reconstruction_error_map_averages_absolute_rgb_error() -> None:
    input_image = torch.tensor(
        [
            [[-1.0, -1.0], [-1.0, -1.0]],
            [[-1.0, -1.0], [-1.0, -1.0]],
            [[-1.0, -1.0], [-1.0, -1.0]],
        ],
        dtype=torch.float32,
    )  # [3,H,W]
    reconstruction_image = torch.tensor(
        [
            [[1.0, -1.0], [-1.0, -1.0]],
            [[-1.0, 1.0], [-1.0, -1.0]],
            [[-1.0, -1.0], [1.0, -1.0]],
        ],
        dtype=torch.float32,
    )  # [3,H,W]

    error_map = compute_reconstruction_error_map(input_image, reconstruction_image)

    expected = torch.tensor(
        [[1.0 / 3.0, 1.0 / 3.0], [1.0 / 3.0, 0.0]],
        dtype=torch.float32,
    )  # [H,W]
    torch.testing.assert_close(error_map, expected, atol=1e-7, rtol=1e-7)


def test_model_range_tensor_to_pil_image_returns_rgb_image() -> None:
    image_tensor = torch.tensor(
        [
            [[-1.0, 1.0], [-1.0, 1.0]],
            [[-1.0, 1.0], [-1.0, 1.0]],
            [[-1.0, 1.0], [-1.0, 1.0]],
        ],
        dtype=torch.float32,
    )  # [3,H,W]

    image = model_range_tensor_to_pil_image(image_tensor)

    assert image.mode == "RGB"
    assert image.size == (2, 2)


def test_normalize_attention_map_keeps_uniform_positive_maps_visible() -> None:
    heatmap = torch.full((2, 3), 0.25, dtype=torch.float32)  # [H,W]

    normalized = normalize_attention_map(heatmap)

    expected = torch.ones((2, 3), dtype=torch.float32)  # [H,W]
    torch.testing.assert_close(normalized, expected, atol=0.0, rtol=0.0)


def test_normalize_attention_map_log_scaling_boosts_weak_values() -> None:
    heatmap = torch.tensor([[0.0, 0.01, 1.0]], dtype=torch.float32)  # [H,W]

    linear = normalize_attention_map(heatmap, scaling="linear")  # [H,W]
    log_scaled = normalize_attention_map(heatmap, scaling="log")  # [H,W]

    assert log_scaled[0, 0].item() == pytest.approx(0.0, abs=1e-8)
    assert log_scaled[0, 2].item() == pytest.approx(1.0, abs=1e-8)
    assert log_scaled[0, 1].item() > linear[0, 1].item()
    assert log_scaled[0, 0].item() < log_scaled[0, 1].item() < log_scaled[0, 2].item()


def test_apply_backend_environment_overrides_round_trips_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COSMOS_ATTN_BACKENDS", raising=False)
    monkeypatch.setenv("SPARSE_BACKEND", "pytorch")

    previous_environment = apply_backend_environment_overrides("flash2", "torchsparse")

    assert previous_environment == {
        "COSMOS_ATTN_BACKENDS": None,
        "SPARSE_BACKEND": "pytorch",
    }
    assert os.environ["COSMOS_ATTN_BACKENDS"] == "flash2"
    assert os.environ["SPARSE_BACKEND"] == "torchsparse"

    restore_backend_environment(previous_environment)

    assert "COSMOS_ATTN_BACKENDS" not in os.environ
    assert os.environ["SPARSE_BACKEND"] == "pytorch"


def test_recompute_attention_chunks_from_saved_qk_matches_expected_weights() -> None:
    q_tensor = torch.tensor(
        [
            [[1.0, 0.0]],
            [[0.0, 1.0]],
        ],
        dtype=torch.float32,
    )  # [T,H,D]
    k_tensor = torch.tensor(
        [
            [[1.0, 0.0]],
            [[0.0, 1.0]],
        ],
        dtype=torch.float32,
    )  # [T,H,D]

    attn_chunks = recompute_attention_chunks_from_saved_qk(q_tensor, k_tensor, [2], [2])

    assert len(attn_chunks) == 1
    expected_scores = torch.einsum("qhd,khd->qhk", q_tensor, k_tensor) * (float(q_tensor.shape[-1]) ** -0.5)  # [Q,H,K]
    expected = torch.softmax(
        expected_scores,
        dim=-1,
    )  # [Q,H,K]
    torch.testing.assert_close(attn_chunks[0], expected, atol=1e-7, rtol=1e-7)


def test_validate_saved_self_attention_artifacts_round_trips_saved_attention(tmp_path: Path) -> None:
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    q_tensor = torch.tensor(
        [
            [[1.0, 0.0]],
            [[0.0, 1.0]],
        ],
        dtype=torch.float32,
    )  # [T,H,D]
    k_tensor = torch.tensor(
        [
            [[1.0, 0.0]],
            [[0.0, 1.0]],
        ],
        dtype=torch.float32,
    )  # [T,H,D]
    v_tensor = torch.tensor(
        [
            [[0.5, 0.0]],
            [[0.0, 0.5]],
        ],
        dtype=torch.float32,
    )  # [T,H,D]
    attn_chunks = recompute_attention_chunks_from_saved_qk(q_tensor, k_tensor, [2], [2])
    payload = {
        "mode": "self_tensor_no_cache",
        "layer_idx": 3,
        "q_seqlen": [2],
        "kv_seqlen": [2],
        "i4_attn_backends": "flash2",
        "sparse_backend": "pytorch",
        "resolved_attention_backend": "flash2",
        "q": q_tensor,
        "k": k_tensor,
        "v": v_tensor,
        "attn": attn_chunks,
    }

    qkv_path = tmp_path / "qkv_layer_03.pt"
    attn_path = tmp_path / "attn_layer_03.pt"
    torch.save(build_self_attention_qkv_artifact(payload, coords), qkv_path)
    torch.save(build_self_attention_attn_artifact(payload, coords), attn_path)

    validation_summary = validate_saved_self_attention_artifacts(qkv_path, attn_path)

    assert validation_summary["layer_idx"] == 3
    assert validation_summary["attn_path"] == "attn_layer_03.pt"
    assert validation_summary["attn_self_consistency_max_abs_diff"] == pytest.approx(0.0, abs=1e-8)


def test_compute_per_layer_drift_summaries_tracks_layerwise_max_and_mean() -> None:
    reference_layers = [
        torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float32),  # [T,C]
        torch.tensor([[4.0, 5.0]], dtype=torch.float32),  # [T,C]
    ]
    candidate_layers = [
        torch.tensor([[0.5, 1.0], [2.0, 2.5]], dtype=torch.float32),  # [T,C]
        torch.tensor([[3.5, 5.5]], dtype=torch.float32),  # [T,C]
    ]

    summaries = compute_per_layer_drift_summaries(reference_layers, candidate_layers)

    assert [summary["layer_idx"] for summary in summaries] == [0, 1]
    assert extract_drift_metric_series(summaries, "max_abs_diff") == pytest.approx([0.5, 0.5], abs=1e-8)
    assert extract_drift_metric_series(summaries, "mean_abs_diff") == pytest.approx([0.25, 0.5], abs=1e-8)


def test_build_self_attention_drift_metadata_uses_attention_as_primary_signal() -> None:
    attention_output_drift = [
        {"layer_idx": 0, "shape": [2, 3], "max_abs_diff": 0.01, "mean_abs_diff": 0.001},
        {"layer_idx": 1, "shape": [2, 3], "max_abs_diff": 0.02, "mean_abs_diff": 0.002},
    ]
    block_output_drift = [
        {"layer_idx": 0, "shape": [2, 3], "max_abs_diff": 0.10, "mean_abs_diff": 0.010},
        {"layer_idx": 1, "shape": [2, 3], "max_abs_diff": 0.20, "mean_abs_diff": 0.020},
    ]
    encoder_post_layernorm_drift = {"shape": [2, 3], "max_abs_diff": 2.0, "mean_abs_diff": 0.03}
    latent_drift = {"shape": [2, 1], "max_abs_diff": 0.4, "mean_abs_diff": 0.04}

    drift_metadata = build_self_attention_drift_metadata(
        attention_output_drift=attention_output_drift,
        block_output_drift=block_output_drift,
        encoder_post_layernorm_drift=encoder_post_layernorm_drift,
        latent_drift=latent_drift,
    )

    assert drift_metadata["per_layer_attention_output_max_abs"] == pytest.approx([0.01, 0.02], abs=1e-8)
    assert drift_metadata["per_layer_block_output_max_abs"] == pytest.approx([0.10, 0.20], abs=1e-8)
    assert drift_metadata["final_block_output_prenorm_max_abs"] == pytest.approx(0.20, abs=1e-8)
    assert drift_metadata["encoder_post_layernorm_max_abs"] == pytest.approx(2.0, abs=1e-8)
    assert "not the rollout-trust signal" in drift_metadata["note"]


def test_compute_attention_rollout_preserves_row_stochasticity() -> None:
    attention_matrices = [
        torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
        ),  # [N,N]
        torch.tensor(
            [
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=torch.float32,
        ),  # [N,N]
    ]

    rollout, rollout_metadata = compute_attention_rollout(attention_matrices)

    expected = torch.tensor(
        [
            [0.5, 0.5],
            [0.5, 0.5],
        ],
        dtype=torch.float32,
    )  # [N,N]
    torch.testing.assert_close(rollout, expected, atol=0.0, rtol=0.0)
    assert rollout_metadata["row_sum_deviation_max"] == pytest.approx(0.0, abs=1e-8)
    assert rollout_metadata["num_layers"] == 2
    assert rollout_metadata["rollout_regime"] == "fp32_debug_path"


def test_reduce_rollout_to_mean_received_attention_averages_query_rows() -> None:
    rollout = torch.tensor(
        [
            [0.8, 0.2],
            [0.4, 0.6],
        ],
        dtype=torch.float32,
    )  # [N,N]

    mean_received = reduce_rollout_to_mean_received_attention(rollout)

    expected = torch.tensor([0.6, 0.4], dtype=torch.float32)  # [N]
    torch.testing.assert_close(mean_received, expected, atol=0.0, rtol=0.0)


def test_get_patch_token_index_returns_unique_matching_token() -> None:
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]

    token_index = get_patch_token_index(coords, patch_y=1, patch_x=0)

    assert token_index == 2


def test_resolve_query_patch_from_original_pixel_maps_into_patch_grid() -> None:
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    metadata = ImageResizeCropMetadata(
        original_width=4,
        original_height=4,
        resized_width=4,
        resized_height=4,
        crop_left=0,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )

    patch_y, patch_x = resolve_query_patch_from_original_pixel(coords, metadata, pixel_y=3, pixel_x=3)

    assert (patch_y, patch_x) == (1, 1)


def test_resolve_query_patch_from_original_pixel_rejects_pixels_outside_crop() -> None:
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    metadata = ImageResizeCropMetadata(
        original_width=8,
        original_height=4,
        resized_width=8,
        resized_height=4,
        crop_left=2,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )

    with pytest.raises(ValueError, match="falls outside the model crop"):
        resolve_query_patch_from_original_pixel(coords, metadata, pixel_y=1, pixel_x=0)


def test_resolve_rollout_query_selection_rejects_dual_query_modes() -> None:
    coords = torch.tensor([[0, 0, 0, 0]], dtype=torch.int64)  # [N,4]
    metadata = ImageResizeCropMetadata(
        original_width=1,
        original_height=1,
        resized_width=1,
        resized_height=1,
        crop_left=0,
        crop_top=0,
        crop_width=1,
        crop_height=1,
        resize_scale=1.0,
    )

    with pytest.raises(ValueError, match="Use only one of --query_patch or --query_pixel"):
        resolve_rollout_query_selection(
            coords,
            metadata,
            query_patch=(0, 0),
            query_pixel=(0, 0),
        )


def test_compute_query_patch_box_in_original_image_matches_projected_patch_box() -> None:
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    metadata = ImageResizeCropMetadata(
        original_width=4,
        original_height=4,
        resized_width=4,
        resized_height=4,
        crop_left=0,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )

    marker_box_xyxy = compute_query_patch_box_in_original_image(coords, token_index=1, metadata=metadata)

    assert marker_box_xyxy == (2, 0, 4, 2)


def test_reduce_attention_matrix_to_mean_received_attention_averages_query_rows() -> None:
    attention_matrix = torch.tensor(
        [
            [0.8, 0.2],
            [0.4, 0.6],
        ],
        dtype=torch.float32,
    )  # [N,N]

    mean_received = reduce_attention_matrix_to_mean_received_attention(attention_matrix)

    expected = torch.tensor([0.6, 0.4], dtype=torch.float32)  # [N]
    torch.testing.assert_close(mean_received, expected, atol=0.0, rtol=0.0)


def test_render_saved_self_attention_rollout_writes_query_variants_and_last_layer_view(tmp_path: Path) -> None:
    output_dir = tmp_path
    export_dir = output_dir / "encoder_self_attention"
    export_dir.mkdir(parents=True, exist_ok=True)
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    attention_chunk = torch.eye(4, dtype=torch.float32).unsqueeze(1)  # [N,H,N]
    torch.save(
        {
            "coords": coords,
            "layer_idx": 0,
            "attn": [attention_chunk],
        },
        export_dir / "attn_layer_00.pt",
    )
    metadata = ImageResizeCropMetadata(
        original_width=4,
        original_height=4,
        resized_width=4,
        resized_height=4,
        crop_left=0,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )
    original_image = Image.fromarray(np.full((4, 4, 3), 32, dtype=np.uint8), mode="RGB")
    query_selection = AttentionQuerySelection(
        mode="patch",
        input_y=1,
        input_x=1,
        patch_y=1,
        patch_x=1,
        token_index=3,
    )

    rollout_summary = render_saved_self_attention_rollout(
        output_dir,
        coords=coords,
        preprocess=metadata,
        original_image=original_image,
        overlay_alpha=0.5,
        query_selection=query_selection,
    )

    assert rollout_summary["query"]["mode"] == "patch"
    assert rollout_summary["query"]["raw"]["diagonal_handling"] == "raw"
    assert rollout_summary["query"]["zero_diagonal"]["diagonal_handling"] == "zeroed"
    assert rollout_summary["query"]["marker_box_xyxy"] == [2, 2, 4, 4]
    assert rollout_summary["last_layer_mean_received"]["layer_idx"] == 0
    assert (output_dir / "patch_self_attn_rollout_mean_received.png").is_file()
    assert (output_dir / "patch_self_attn_rollout_mean_received_heatmap.png").is_file()
    assert (output_dir / "patch_self_attn_last_layer_mean_received.png").is_file()
    assert (output_dir / "patch_self_attn_last_layer_mean_received_heatmap.png").is_file()
    assert (output_dir / "encoder_self_attention" / "rollout_matrix.pt").is_file()
    assert (output_dir / rollout_summary["query"]["raw"]["overlay"]).is_file()
    assert (output_dir / rollout_summary["query"]["raw"]["heatmap"]).is_file()
    assert (output_dir / rollout_summary["query"]["zero_diagonal"]["overlay"]).is_file()
    assert (output_dir / rollout_summary["query"]["zero_diagonal"]["heatmap"]).is_file()


def test_render_probe_attention_maps_writes_readout_artifacts_and_shared_norm_grid(tmp_path: Path) -> None:
    output_dir = tmp_path
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    payload = {
        "attn": [
            torch.tensor(
                [
                    [
                        [0.10, 0.20, 0.30, 0.40],
                        [0.40, 0.30, 0.20, 0.10],
                    ]
                ],
                dtype=torch.float32,
            )
        ]
    }
    metadata = ImageResizeCropMetadata(
        original_width=4,
        original_height=4,
        resized_width=4,
        resized_height=4,
        crop_left=0,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )
    original_image = Image.fromarray(np.full((4, 4, 3), 32, dtype=np.uint8), mode="RGB")

    mean_attention, patch_grid, visualization_summary = render_probe_attention_maps(
        output_dir,
        coords=coords,
        payload=payload,
        preprocess=metadata,
        original_image=original_image,
        overlay_alpha=0.5,
        threshold=0.60,
    )

    expected_mean_attention = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)  # [N]
    expected_patch_grid = torch.tensor([[0.25, 0.25], [0.25, 0.25]], dtype=torch.float32)  # [Gh,Gw]
    torch.testing.assert_close(mean_attention, expected_mean_attention, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(patch_grid, expected_patch_grid, atol=1e-7, rtol=1e-7)
    assert visualization_summary["num_heads"] == 2
    assert visualization_summary["heatmap_colormap"] == "viridis"
    assert visualization_summary["heatmap_scaling"] == "linear"
    assert visualization_summary["head_grid"]["heatmap"] == "pooling-readout-heads-grid.png"
    assert visualization_summary["head_grid"]["overlay"] == "pooling-readout-heads-grid_overlay.png"
    assert visualization_summary["head_grid"]["layout"] == [1, 2]
    assert visualization_summary["head_grid"]["ordering"] == [0, 1]
    assert visualization_summary["head_grid"]["tile_labels"] == ["Probe Head 0", "Probe Head 1"]
    assert visualization_summary["head_grid"]["axis_mode"] == "original_image_pixels_bottom_row_left_col"
    assert visualization_summary["head_grid"]["axis_labels"] == {"x": "x (px)", "y": "y (px)"}
    assert visualization_summary["head_grid"]["pixel_ticks_x"] == [0, 2, 3]
    assert visualization_summary["head_grid"]["pixel_ticks_y"] == [0, 2, 3]
    assert visualization_summary["head_grid"]["normalization"] == "shared_across_all_probe_heads"
    assert len(visualization_summary["head_statistics"]) == 2
    assert "Matplotlib 'viridis'" in visualization_summary["style_note"]
    assert "does not change saved attention tensors" in visualization_summary["scaling_note"]
    assert "shared normalization range" in visualization_summary["normalization_note"]
    assert "row-major contact sheet" in visualization_summary["naming_note"]
    assert (output_dir / "pooling-readout-heads-grid.png").is_file()
    assert (output_dir / "pooling-readout-heads-grid_overlay.png").is_file()
    assert not (output_dir / "attn-head0.png").exists()
    assert not (output_dir / "attn-head0_overlay.png").exists()
    assert not (output_dir / "mask_th0.60_head0.png").exists()
    assert not (output_dir / "mask_th0.60_head0_heatmap.png").exists()
    heatmap_grid_size = Image.open(output_dir / "pooling-readout-heads-grid.png").size
    overlay_grid_size = Image.open(output_dir / "pooling-readout-heads-grid_overlay.png").size
    assert heatmap_grid_size == overlay_grid_size
    assert heatmap_grid_size[0] > original_image.size[0]
    assert heatmap_grid_size[1] > original_image.size[1]


def test_render_outlier_token_analysis_writes_expected_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "outlier_outputs"
    output_dir.mkdir()
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    final_encoder_features = torch.tensor(
        [
            [3.0, 4.0],
            [0.0, 2.0],
            [0.0, 0.5],
            [1.0, 0.0],
        ],
        dtype=torch.float32,
    )  # [N,C]
    layer_outputs = [
        final_encoder_features * 0.5,  # [N,C]
        final_encoder_features,  # [N,C]
    ]
    metadata = ImageResizeCropMetadata(
        original_width=4,
        original_height=4,
        resized_width=4,
        resized_height=4,
        crop_left=0,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )
    original_image = Image.fromarray(np.full((4, 4, 3), 32, dtype=np.uint8), mode="RGB")

    summary = render_outlier_token_analysis(
        output_dir,
        coords=coords,
        final_encoder_features=final_encoder_features,
        layer_outputs=layer_outputs,
        preprocess=metadata,
        original_image=original_image,
        overlay_alpha=0.5,
        heatmap_scaling="log",
        outlier_top_fraction=0.25,
    )

    assert "high-norm patches" in summary["method"]
    assert summary["outlier_threshold"]["method"] == "top_fraction_0.2500_per_image"
    assert summary["outlier_threshold"]["outlier_count"] == 1
    assert summary["final_patch_norm_distribution"]["max"] == pytest.approx(5.0, abs=1e-7)
    assert summary["top_outlier_patch_coordinates"][0]["patch_x"] == 0
    assert len(summary["layerwise_patch_norms"]) == 2
    assert (output_dir / "final-patch-norm_overlay.png").is_file()
    assert (output_dir / "final-patch-outlier-mask_overlay.png").is_file()
    assert (output_dir / "final-patch-norm-histogram.png").is_file()
    assert (output_dir / "layerwise-patch-norm-summary.png").is_file()


def test_build_probe_outlier_audit_summarizes_peak_modes_and_outlier_overlap() -> None:
    probe_visualization = {
        "head_statistics": [
            {
                "head_index": 0,
                "max_attention": 0.4,
                "top_patches": [{"patch_y": 4, "patch_x": 0}],
            },
            {
                "head_index": 1,
                "max_attention": 0.3,
                "top_patches": [{"patch_y": 4, "patch_x": 0}],
            },
            {
                "head_index": 2,
                "max_attention": 0.2,
                "top_patches": [{"patch_y": 10, "patch_x": 4}],
            },
            {
                "head_index": 3,
                "max_attention": 0.1,
                "top_patches": [{"patch_y": 6, "patch_x": 12}],
            },
        ]
    }
    outlier_token_visualization = {
        "top_outlier_patch_coordinates": [
            {"patch_y": 4, "patch_x": 0},
            {"patch_y": 20, "patch_x": 31},
        ]
    }

    summary = build_probe_outlier_audit(
        probe_visualization=probe_visualization,
        outlier_token_visualization=outlier_token_visualization,
    )

    assert summary["num_heads"] == 4
    assert summary["unique_head_peak_count"] == 3
    assert summary["left_edge_peak_head_count"] == 2
    assert summary["left_edge_peak_head_fraction"] == pytest.approx(0.5, abs=1e-7)
    assert summary["outlier_overlap_head_count"] == 2
    assert summary["outlier_overlap_head_fraction"] == pytest.approx(0.5, abs=1e-7)
    assert summary["head_peak_histogram"][0] == {
        "patch_y": 4,
        "patch_x": 0,
        "count": 2,
        "head_indices": [0, 1],
    }
    assert summary["dominant_readout_modes"][1]["patch_y"] == 6
    assert summary["dominant_readout_modes"][2]["patch_y"] == 10
    assert summary["outlier_overlap_heads"] == [
        {"head_index": 0, "patch_y": 4, "patch_x": 0, "max_attention": 0.4},
        {"head_index": 1, "patch_y": 4, "patch_x": 0, "max_attention": 0.3},
    ]


def test_compute_patch_text_alignment_from_pooling_head_uses_value_output_projection() -> None:
    class FakeSparseTensor:
        def __init__(self, feats: torch.Tensor) -> None:  # feats: [N,C]
            self.feats = feats

    class FakeAttention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_kv = torch.nn.Linear(2, 4, bias=False)
            self.to_out = torch.nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.to_kv.weight.zero_()
                self.to_kv.weight[2:] = torch.eye(2, dtype=torch.float32)
                self.to_out.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32))

    class FakeMlp(torch.nn.Module):
        def forward_tensor(self, feats: torch.Tensor) -> torch.Tensor:  # feats: [N,C]
            return torch.zeros_like(feats)  # [N,C]

    pooling_head = SimpleNamespace(
        attention=FakeAttention(),
        layernorm=torch.nn.Identity(),
        mlp=FakeMlp(),
    )
    encoder_hidden = FakeSparseTensor(
        torch.tensor(
            [
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=torch.float32,
        )
    )
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    prompt_spec = PromptEmbeddingSpec(
        mode="text",
        label="a squirrel",
        display_label="Text: a squirrel",
        artifact_slug="00-text-a-squirrel",
        embedding=torch.tensor([1.0, 0.0], dtype=torch.float32),  # [C]
        template_count=1,
    )

    prompt_result = compute_patch_text_alignment_from_pooling_head(
        pooling_head,
        encoder_hidden,
        coords=coords,
        prompt_spec=prompt_spec,
    )

    expected_cosine = torch.tensor([1.0, 0.0], dtype=torch.float32)  # [N]
    torch.testing.assert_close(prompt_result.patch_cosine_similarity, expected_cosine, atol=1e-7, rtol=1e-7)
    assert prompt_result.top_positive_patch_coordinates[0]["patch_x"] == 0


def test_render_patch_text_alignment_maps_writes_expected_files(tmp_path: Path) -> None:
    output_dir = tmp_path / "patch_text_alignment_outputs"
    output_dir.mkdir()
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    metadata = ImageResizeCropMetadata(
        original_width=4,
        original_height=4,
        resized_width=4,
        resized_height=4,
        crop_left=0,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )
    original_image = Image.fromarray(np.full((4, 4, 3), 48, dtype=np.uint8), mode="RGB")
    prompt_results = [
        PatchTextAlignmentResult(
            spec=PromptEmbeddingSpec(
                mode="text",
                label="a squirrel",
                display_label="Text: a squirrel",
                artifact_slug="00-text-a-squirrel",
                embedding=torch.ones(4, dtype=torch.float32),  # [C]
                template_count=1,
            ),
            patch_cosine_similarity=torch.tensor([0.6, 0.3, -0.1, 0.2], dtype=torch.float32),  # [N]
            positive_patch_similarity=torch.tensor([0.6, 0.3, 0.0, 0.2], dtype=torch.float32),  # [N]
            top_positive_patch_coordinates=[{"rank": 1, "token_index": 0, "patch_y": 0, "patch_x": 0, "value": 0.6}],
        ),
        PatchTextAlignmentResult(
            spec=PromptEmbeddingSpec(
                mode="text",
                label="a dog",
                display_label="Text: a dog",
                artifact_slug="01-text-a-dog",
                embedding=torch.ones(4, dtype=torch.float32),  # [C]
                template_count=1,
            ),
            patch_cosine_similarity=torch.tensor([0.1, 0.5, 0.2, -0.4], dtype=torch.float32),  # [N]
            positive_patch_similarity=torch.tensor([0.1, 0.5, 0.2, 0.0], dtype=torch.float32),  # [N]
            top_positive_patch_coordinates=[{"rank": 1, "token_index": 1, "patch_y": 0, "patch_x": 1, "value": 0.5}],
        ),
    ]

    summary = render_patch_text_alignment_maps(
        output_dir,
        coords=coords,
        prompt_results=prompt_results,
        preprocess=metadata,
        original_image=original_image,
        overlay_alpha=0.5,
        heatmap_scaling="linear",
        grid_prefix="patch-text-alignment-grid",
        method_description="Patch-text alignment test method",
        feature_source="test_feature_source",
        absolute_threshold=0.5,
    )

    assert summary["grid"]["heatmap"] == "patch-text-alignment-grid.png"
    assert summary["grid"]["overlay"] == "patch-text-alignment-grid_overlay.png"
    assert summary["grid"]["tile_labels"] == ["Text: a squirrel", "Text: a dog"]
    assert summary["shared_positive_normalization_range"] == pytest.approx([0.0, 0.6], abs=1e-7)
    assert summary["absolute_threshold_grid"]["heatmap"] == "patch-text-alignment-grid_absthresh-0p5.png"
    assert summary["absolute_threshold_grid"]["overlay"] == "patch-text-alignment-grid_absthresh-0p5_overlay.png"
    assert summary["prompts"][0]["prompt_signal"]["max_positive_cosine"] == pytest.approx(0.6, abs=1e-7)
    assert summary["prompts"][0]["absolute_threshold"]["num_positive_patches"] == 1
    assert summary["prompts"][0]["top_positive_patch_coordinates"][0]["patch_x"] == 0
    assert (output_dir / "patch-text-alignment-grid.png").is_file()
    assert (output_dir / "patch-text-alignment-grid_overlay.png").is_file()
    assert (output_dir / "patch-text-alignment-grid_absthresh-0p5.png").is_file()
    assert (output_dir / "patch-text-alignment-grid_absthresh-0p5_overlay.png").is_file()
    assert not (output_dir / "prompt-00-text-a-squirrel_dense.png").exists()
    assert not (output_dir / "prompt-00-text-a-squirrel_dense_overlay.png").exists()


def test_render_reconstruction_artifacts_writes_expected_pngs(tmp_path: Path) -> None:
    output_dir = tmp_path / "reconstruction_outputs"
    output_dir.mkdir()
    input_image = torch.full((3, 2, 2), -1.0, dtype=torch.float32)  # [3,H,W]
    reconstruction_image = torch.tensor(
        [
            [[1.0, -1.0], [-1.0, -1.0]],
            [[-1.0, 1.0], [-1.0, -1.0]],
            [[-1.0, -1.0], [1.0, -1.0]],
        ],
        dtype=torch.float32,
    )  # [3,H,W]
    metadata = ImageResizeCropMetadata(
        original_width=2,
        original_height=2,
        resized_width=2,
        resized_height=2,
        crop_left=0,
        crop_top=0,
        crop_width=2,
        crop_height=2,
        resize_scale=1.0,
    )
    original_image = Image.fromarray(np.full((2, 2, 3), 32, dtype=np.uint8), mode="RGB")

    reconstruction_summary = render_reconstruction_artifacts(
        output_dir,
        input_image=input_image,
        reconstruction_image=reconstruction_image,
        preprocess=metadata,
        original_image=original_image,
        overlay_alpha=0.5,
        heatmap_scaling="log",
    )

    assert reconstruction_summary["artifacts"]["reconstruction"] == "reconstruction.png"
    assert reconstruction_summary["artifacts"]["reconstruction_error_overlay"] == "reconstruction_error_overlay.png"
    assert reconstruction_summary["error_metric"] == "mean_abs_rgb"
    assert reconstruction_summary["heatmap_scaling"] == "log"
    assert reconstruction_summary["error_stats"]["max"] == pytest.approx(1.0 / 3.0, abs=1e-7)
    assert (output_dir / "reconstruction.png").is_file()
    assert (output_dir / "reconstruction_error_overlay.png").is_file()


def test_compute_reconstruction_sensitivity_from_final_features_uses_error_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSparseTensor:
        def __init__(self, feats: torch.Tensor) -> None:  # feats: [N,C]
            self.feats = feats

        def replace(self, feats: torch.Tensor) -> "FakeSparseTensor":  # feats: [N,C]
            return FakeSparseTensor(feats)

    def fake_decode_reconstruction_from_encoder_hidden(
        model: object,
        encoder_hidden: FakeSparseTensor,
        *,
        target_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        del model
        image = (encoder_hidden.feats[:, 0].reshape(2, 2).unsqueeze(0).repeat(3, 1, 1) * 2.0 - 1.0).to(
            torch.float32
        )  # [3,H,W]
        if target_hw is not None:
            image = image[:, : target_hw[0], : target_hw[1]]
        return image

    monkeypatch.setattr(
        "cosmos_framework.tools.tokenizer.visual.visualize_encoder_attention.decode_reconstruction_from_encoder_hidden",
        fake_decode_reconstruction_from_encoder_hidden,
    )

    encoder_hidden = FakeSparseTensor(
        torch.tensor(
            [
                [1.0],
                [0.5],
                [0.25],
                [0.0],
            ],
            dtype=torch.float32,
        )
    )
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    baseline_reconstruction = fake_decode_reconstruction_from_encoder_hidden(object(), encoder_hidden)  # [3,H,W]
    input_image = baseline_reconstruction.clone()  # [3,H,W]

    result = compute_reconstruction_sensitivity_from_final_features(
        object(),
        encoder_hidden,
        coords=coords,
        input_image=input_image,
        baseline_reconstruction_image=baseline_reconstruction,
    )

    assert result.baseline_error_mean == pytest.approx(0.0, abs=1e-7)
    assert result.patch_sensitivity[0] > result.patch_sensitivity[1] > result.patch_sensitivity[2]
    assert result.patch_sensitivity[3] == pytest.approx(0.0, abs=1e-7)
    assert result.top_positive_patch_coordinates[0]["patch_x"] == 0
    assert result.top_positive_patch_coordinates[0]["patch_y"] == 0


def test_render_reconstruction_sensitivity_artifacts_writes_expected_pngs(tmp_path: Path) -> None:
    output_dir = tmp_path / "reconstruction_sensitivity_outputs"
    output_dir.mkdir()
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    metadata = ImageResizeCropMetadata(
        original_width=4,
        original_height=4,
        resized_width=4,
        resized_height=4,
        crop_left=0,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )
    original_image = Image.fromarray(np.full((4, 4, 3), 32, dtype=np.uint8), mode="RGB")
    sensitivity_result = ReconstructionSensitivityResult(
        patch_sensitivity=torch.tensor([0.4, 0.3, 0.1, 0.0], dtype=torch.float32),  # [N]
        baseline_error_mean=0.05,
        top_positive_patch_coordinates=[{"rank": 1, "token_index": 0, "patch_y": 0, "patch_x": 0, "value": 0.4}],
    )

    summary = render_reconstruction_sensitivity_artifacts(
        output_dir,
        coords=coords,
        sensitivity_result=sensitivity_result,
        preprocess=metadata,
        original_image=original_image,
        overlay_alpha=0.5,
        heatmap_scaling="log",
    )

    assert summary["artifacts"]["reconstruction_sensitivity_heatmap"] == "reconstruction-sensitivity.png"
    assert summary["artifacts"]["reconstruction_sensitivity_overlay"] == "reconstruction-sensitivity_overlay.png"
    assert summary["latent_decode_mode"] == "posterior_mode_deterministic"
    assert summary["sensitivity_stats"]["num_positive_patches"] == 3
    assert summary["top_positive_patch_coordinates"][0]["patch_x"] == 0
    assert (output_dir / "reconstruction-sensitivity.png").is_file()
    assert (output_dir / "reconstruction-sensitivity_overlay.png").is_file()


def test_render_comparison_panel_writes_expected_strip(tmp_path: Path) -> None:
    output_dir = tmp_path / "comparison_panel_outputs"
    output_dir.mkdir()
    coords = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=torch.int64,
    )  # [N,4]
    metadata = ImageResizeCropMetadata(
        original_width=4,
        original_height=4,
        resized_width=4,
        resized_height=4,
        crop_left=0,
        crop_top=0,
        crop_width=4,
        crop_height=4,
        resize_scale=1.0,
    )
    original_image = Image.fromarray(np.full((4, 4, 3), 48, dtype=np.uint8), mode="RGB")
    patch_text_alignment_result = PatchTextAlignmentResult(
        spec=PromptEmbeddingSpec(
            mode="text",
            label="a squirrel",
            display_label="Text: a squirrel",
            artifact_slug="00-text-a-squirrel",
            embedding=torch.ones(4, dtype=torch.float32),  # [C]
            template_count=1,
        ),
        patch_cosine_similarity=torch.tensor([0.6, 0.3, -0.1, 0.2], dtype=torch.float32),  # [N]
        positive_patch_similarity=torch.tensor([0.6, 0.3, 0.0, 0.2], dtype=torch.float32),  # [N]
        top_positive_patch_coordinates=[{"rank": 1, "token_index": 0, "patch_y": 0, "patch_x": 0, "value": 0.6}],
    )
    siglip2_patch_text_alignment_result = PatchTextAlignmentResult(
        spec=patch_text_alignment_result.spec,
        patch_cosine_similarity=torch.tensor([0.5, 0.1, 0.0, 0.2], dtype=torch.float32),  # [N]
        positive_patch_similarity=torch.tensor([0.5, 0.1, 0.0, 0.2], dtype=torch.float32),  # [N]
        top_positive_patch_coordinates=[{"rank": 1, "token_index": 0, "patch_y": 0, "patch_x": 0, "value": 0.5}],
    )
    sensitivity_result = ReconstructionSensitivityResult(
        patch_sensitivity=torch.tensor([0.4, 0.3, 0.1, 0.0], dtype=torch.float32),  # [N]
        baseline_error_mean=0.05,
        top_positive_patch_coordinates=[{"rank": 1, "token_index": 0, "patch_y": 0, "patch_x": 0, "value": 0.4}],
    )
    Image.fromarray(np.full((4, 4, 3), 64, dtype=np.uint8), mode="RGB").save(
        output_dir / "reconstruction-sensitivity_overlay.png"
    )
    Image.fromarray(np.full((4, 4, 3), 96, dtype=np.uint8), mode="RGB").save(
        output_dir / "reconstruction_error_overlay.png"
    )
    Image.fromarray(np.full((4, 4, 3), 112, dtype=np.uint8), mode="RGB").save(output_dir / "reconstruction.png")

    summary = render_comparison_panel(
        output_dir,
        coords=coords,
        preprocess=metadata,
        original_image=original_image,
        patch_text_alignment_result=patch_text_alignment_result,
        siglip2_patch_text_alignment_result=siglip2_patch_text_alignment_result,
        reconstruction_sensitivity_result=sensitivity_result,
        overlay_alpha=0.5,
        heatmap_scaling="linear",
    )

    assert summary["artifact"] == "comparison-panel.png"
    assert summary["selected_prompt"]["label"] == "a squirrel"
    assert summary["layout"] == [2, 3]
    assert summary["panels"][1] == "Patch-Text Alignment\nText: a squirrel"
    assert summary["panels"][2] == "SigLIP2 Patch-Text Alignment\nText: a squirrel"
    assert summary["panels"][3] == "Reconstruction"
    assert summary["panels"][-1] == "Recon Error\nOverlay"
    assert (output_dir / "comparison-panel.png").is_file()


def test_write_bundle_summary_reports_existing_review_files(tmp_path: Path) -> None:
    output_dir = tmp_path / "run_outputs"
    output_dir.mkdir()
    for filename in [
        "original.png",
        "model_input.png",
        "reconstruction.png",
        "reconstruction_projected.png",
        "reconstruction_error_overlay.png",
        "reconstruction-sensitivity.png",
        "reconstruction-sensitivity_overlay.png",
        "comparison-panel.png",
        "pooling-readout-heads-grid.png",
        "pooling-readout-heads-grid_overlay.png",
        "final-patch-norm_overlay.png",
        "final-patch-outlier-mask_overlay.png",
        "final-patch-norm-histogram.png",
        "layerwise-patch-norm-summary.png",
        "patch-text-alignment-grid.png",
        "patch-text-alignment-grid_overlay.png",
        "siglip2-patch-text-alignment-grid.png",
        "siglip2-patch-text-alignment-grid_overlay.png",
        "extra-debug.pt",
    ]:
        (output_dir / filename).write_bytes(b"test")
    (output_dir / "metadata.json").write_text("{}")

    metadata = {
        "outlier_token_visualization": {"feature_source": "last_encoder_block_output_pre_post_layernorm"},
        "probe_outlier_audit": {
            "num_heads": 16,
            "unique_head_peak_count": 6,
            "left_edge_peak_head_count": 7,
            "outlier_overlap_head_count": 3,
            "dominant_readout_modes": [{"patch_y": 10, "patch_x": 4, "count": 6, "head_indices": [3, 4, 6, 8, 11, 14]}],
        },
        "patch_text_alignment_visualization": {
            "grid": {
                "heatmap": "patch-text-alignment-grid.png",
                "overlay": "patch-text-alignment-grid_overlay.png",
            },
            "prompts": [
                {"display_label": "Text: a squirrel"},
                {"display_label": "Text: a cat"},
            ],
        },
        "siglip2_patch_text_alignment_visualization": {
            "grid": {
                "heatmap": "siglip2-patch-text-alignment-grid.png",
                "overlay": "siglip2-patch-text-alignment-grid_overlay.png",
            },
            "prompts": [
                {"display_label": "Text: a squirrel"},
                {"display_label": "Text: a cat"},
            ],
        },
    }

    summary_path = write_bundle_summary(output_dir, metadata)

    assert summary_path == output_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    assert summary["prompt_labels"] == ["Text: a squirrel", "Text: a cat"]
    assert summary["outlier_feature_source"] == "last_encoder_block_output_pre_post_layernorm"
    assert summary["probe_outlier_audit"]["left_edge_peak_head_count"] == 7
    assert summary["probe_outlier_audit"]["dominant_readout_modes"][0]["patch_x"] == 4
    assert "extra-debug.pt" in summary["selected_files"]
