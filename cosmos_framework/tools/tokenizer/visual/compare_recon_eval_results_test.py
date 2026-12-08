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

from __future__ import annotations  # noqa: I001

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import cosmos_framework.tools.tokenizer.visual.compare_recon_eval_results as compare_recon_eval_results
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    SEMANTIC_SIGLIP2_MODEL_ID,
    SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES,
    SEMANTIC_SIGLIP2_REVISION,
    SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256,
    TOKENBENCH_RFVD_MAX_FRAMES,
    WAN2PT2_PINNED_CHECKPOINT,
    WAN2PT2_PINNED_CHECKPOINT_SHA256,
    get_tokenbench_reportable_runtime_contract,
)
from cosmos_framework.data.tokenizer.visual.dataset_identity import build_dataset_identity
from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import build_executed_sample_manifest
from cosmos_framework.tools.tokenizer.visual.compare_recon_eval_results import (
    build_rows,
    extract_cli_value,
    get_activitynet_boundary_interval_frames,
    get_activitynet_framewise_psnr_curve,
    get_eval_results_path,
    infer_label,
    load_results,
    main,
    maybe_write_activitynet_curve_plot,
    render_grouped_markdown_report,
    render_markdown_table,
    resolve_activitynet_plot_output_path,
    resolve_eval_command,
    resolve_results_path,
    validate_activitynet_comparison_compatibility,
    validate_comparison_compatibility,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _complete_davis_result(recon_model: str, psnr: float) -> dict[str, object]:
    """Return one complete DAVIS comparison artifact."""
    task = "rec_davis_720x1280"
    keys = ["sequence-a/frame-1", "sequence-b/frame-1"]
    result: dict[str, object] = {
        "recon_model": recon_model,
        "tasks": [task],
        "completion": {"status": "complete", "partial_reasons": [], "validated_tasks": [task]},
        "sample_manifests": {task: build_executed_sample_manifest(task, keys, len(keys))},
        "dataset_identities": {task: build_dataset_identity("test_dataset_v1", selected_files_sha256="a" * 64)},
        "checkpoint_identity": {"kind": "test", "identity_sha256": "b" * 64},
        "checkpoint_loaded_state_sha256": "c" * 64,
        "checkpoint_loaded_state_sha256_by_rank": ["c" * 64],
        "gpu_count": 1,
        "davis_720x1280_psnr_vae": psnr,
        "davis_720x1280_cds_vae": 0.03,
        "davis_720x1280_ssim_vae": 0.9,
        "davis_720x1280_lpips_vae": 0.1,
        "davis_720x1280_fid_vae": 5.0,
    }
    if recon_model == "wan2pt2":
        result.update(
            {
                "precision": "bfloat16",
                "parameter_precision": "bfloat16",
                "inference_backend": "wan_native_dense",
                "checkpoint_path": WAN2PT2_PINNED_CHECKPOINT,
            }
        )
        checkpoint_identity = result["checkpoint_identity"]
        assert isinstance(checkpoint_identity, dict)
        checkpoint_identity["sha256"] = WAN2PT2_PINNED_CHECKPOINT_SHA256
    else:
        result.update(
            {
                "precision": "float32",
                "parameter_precision": "float32",
                "tf32_enabled": True,
                "use_ema": True,
                "checkpoint_weights_requested": "ema",
                "checkpoint_weights_loaded": "ema",
            }
        )
    return result


def _semantic_dependency_identity() -> dict[str, object]:
    """Return one valid pinned SigLIP2 dependency identity for comparisons."""
    required_files = [
        {"path": path, "sha256": sha256, "size": size}
        for path, size, sha256 in SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES
    ]
    tree_sha256 = hashlib.sha256(
        json.dumps(required_files, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()
    return {
        "model_id": SEMANTIC_SIGLIP2_MODEL_ID,
        "revision": SEMANTIC_SIGLIP2_REVISION,
        "snapshot_path": "/cache/siglip2",
        "required_files": required_files,
        "tree_sha256": tree_sha256,
    }


def _complete_semantic_result() -> dict[str, object]:
    """Return one complete ImageNet semantic artifact for comparison tests."""
    task = "und_imagenet"
    result = _complete_davis_result("uniae", 30.0)
    for key in list(result):
        if key.startswith("davis_") or key in {"tasks", "sample_manifests", "dataset_identities"}:
            result.pop(key)
    result.update(
        {
            "tasks": [task],
            "completion": {"status": "complete", "partial_reasons": [], "validated_tasks": [task]},
            "sample_manifests": {task: build_executed_sample_manifest(task, ["image-a"], 1)},
            "dataset_identities": {task: build_dataset_identity("test_dataset_v1", selected_files_sha256="a" * 64)},
            "semantic_dependency_identities": {"siglip2": _semantic_dependency_identity()},
            "semantic_text_encoder_state_sha256": SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256,
            "semantic_text_encoder_state_sha256_by_rank": [SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256],
            "imagenet_top1_acc": 20.0,
            "imagenet_top5_acc": 40.0,
        }
    )
    return result


def _complete_activitynet_result(recon_model: str) -> dict[str, object]:
    """Return one complete ActivityNet comparison artifact."""
    result = _complete_davis_result(recon_model, 30.0)
    for key in list(result):
        if key.startswith("davis_") or key in {"tasks", "sample_manifests", "dataset_identities"}:
            result.pop(key)
    selected_objects = [{"key": "video-a", "size_bytes": 7, "sha256": hashlib.sha256(b"video-a").hexdigest()}]
    selected_objects_sha256 = hashlib.sha256(
        json.dumps(selected_objects, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    result.update(
        {
            "recon_model": recon_model,
            "completion": {"status": "complete"},
            "activitynet_framewise_psnr_mean": 30.5,
            "activitynet_framewise_psnr_mean_curve": [30.0, 31.0],
            "activitynet_framewise_psnr_expected_frames_per_video": 2,
            "activitynet_framewise_psnr_scored_frames_per_video": 2,
            "activitynet_framewise_selected_keys": ["video-a"],
            "activitynet_sample_manifest": build_executed_sample_manifest("activitynet_framewise_psnr", ["video-a"], 1),
            "activitynet_dataset_identity": build_dataset_identity(
                "activitynet_evaluated_video_bytes_v1",
                bucket="test",
                selected_object_count=1,
                selected_objects=selected_objects,
                selected_objects_sha256=selected_objects_sha256,
            ),
        }
    )
    return result


def _complete_tokenbench_result(recon_model: str, temporal_frame_count: int) -> dict[str, object]:
    """Return one complete canonical-runtime TokenBench comparison artifact."""
    task = "rec_tokenbench_fps16_720p"
    result = _complete_davis_result(recon_model, 30.0)
    result["tasks"] = [task]
    result["sample_manifests"] = {
        task: build_executed_sample_manifest(
            task,
            ["video-a"],
            1,
            temporal_frame_counts_by_key={"video-a": temporal_frame_count},
        )
    }
    result["dataset_identities"] = {task: build_dataset_identity("test_tokenbench_v1", selected_files_sha256="d" * 64)}
    runtime_preset, boundary_settings = get_tokenbench_reportable_runtime_contract(recon_model, "720p")
    result.update(
        {
            "tokenbench_fps16_720p_psnr": 28.0,
            "tokenbench_fps16_720p_cds": 0.03,
            "tokenbench_fps16_720p_ssim": 0.85,
            "tokenbench_fps16_720p_lpips": 0.15,
            "tokenbench_fps16_720p_rfvd": 40.0,
            "tokenbench_fps16_720p_reconstruction_frames": temporal_frame_count,
            "tokenbench_fps16_720p_rfvd_max_frames": TOKENBENCH_RFVD_MAX_FRAMES,
            "tokenbench_runtime_presets": {task: runtime_preset},
            "tokenbench_boundary_padding": {task: boundary_settings},
        }
    )
    return result


def test_build_rows_for_imagenet_uses_namespaced_metrics() -> None:
    rows = build_rows(
        left_results={"imagenet_256_psnr_vae": 30.5},
        right_results={"imagenet_256_psnr_vae": 31.0},
        tasks=["rec_imagenet_256"],
    )

    assert rows[0] == ("rec_imagenet_256", "PSNR", "30.5000", "31.0000")


def test_build_rows_for_davis_and_tokenbench() -> None:
    left_results = {
        "davis_720x1280_psnr_vae": 31.25,
        "davis_720x1280_cds_vae": 0.031,
        "davis_720x1280_ssim_vae": 0.9123,
        "davis_720x1280_lpips_vae": 0.0412,
        "davis_720x1280_fid_vae": 8.75,
        "davis_720x1280_model_total_seconds": 12.0,
        "davis_720x1280_model_total_images_per_second": 3.5,
        "tokenbench_fps16_240p_psnr": 29.5,
        "tokenbench_fps16_240p_cds": 0.027,
        "tokenbench_fps16_240p_ssim": 0.9011,
        "tokenbench_fps16_240p_lpips": 0.0521,
        "tokenbench_fps16_240p_rfvd": 122.0,
        "tokenbench_fps16_240p_model_total_seconds": 44.0,
        "tokenbench_fps16_240p_model_total_videos_per_second": 1.25,
    }
    right_results = {
        "davis_720x1280_psnr_vae": 30.75,
        "davis_720x1280_ssim_vae": 0.905,
        "davis_720x1280_lpips_vae": 0.046,
        "davis_720x1280_fid_vae": 9.5,
        "davis_720x1280_model_total_seconds": 10.0,
        "davis_720x1280_model_total_images_per_second": 4.2,
        "tokenbench_fps16_240p_psnr": 28.75,
        "tokenbench_fps16_240p_ssim": 0.887,
        "tokenbench_fps16_240p_lpips": 0.061,
        "tokenbench_fps16_240p_rfvd": 140.5,
        "tokenbench_fps16_240p_model_total_seconds": 40.0,
        "tokenbench_fps16_240p_model_total_videos_per_second": 1.5,
    }

    rows = build_rows(
        left_results=left_results,
        right_results=right_results,
        tasks=["rec_davis_720x1280", "rec_tokenbench_fps16_240p"],
    )

    assert rows == [
        ("rec_davis_720x1280", "PSNR", "31.2500", "30.7500"),
        ("rec_davis_720x1280", "CDS", "0.0310", "-"),
        ("rec_davis_720x1280", "SSIM", "0.9123", "0.9050"),
        ("rec_davis_720x1280", "LPIPS", "0.0412", "0.0460"),
        ("rec_davis_720x1280", "FID", "8.7500", "9.5000"),
        ("rec_davis_720x1280", "Model sec", "12.0000", "10.0000"),
        ("rec_davis_720x1280", "Model images/s", "3.5000", "4.2000"),
        ("rec_tokenbench_fps16_240p", "PSNR", "29.5000", "28.7500"),
        ("rec_tokenbench_fps16_240p", "CDS", "0.0270", "-"),
        ("rec_tokenbench_fps16_240p", "SSIM", "0.9011", "0.8870"),
        ("rec_tokenbench_fps16_240p", "LPIPS", "0.0521", "0.0610"),
        ("rec_tokenbench_fps16_240p", "rFVD", "122.0000", "140.5000"),
        ("rec_tokenbench_fps16_240p", "Model sec", "44.0000", "40.0000"),
        ("rec_tokenbench_fps16_240p", "Model videos/s", "1.2500", "1.5000"),
    ]


def test_comparison_compatibility_requires_complete_matching_sample_coverage() -> None:
    """Comparison must bind both sides to the same complete evaluated sample set."""
    left = _complete_davis_result("wan2pt2", 31.25)
    right = _complete_davis_result("uniae", 30.75)

    validate_comparison_compatibility(left, right, ["rec_davis_720x1280"])

    right_manifest = right["sample_manifests"]
    assert isinstance(right_manifest, dict)
    task_manifest = right_manifest["rec_davis_720x1280"]
    assert isinstance(task_manifest, dict)
    task_manifest["ordered_keys_sha256_newline_v1"] = "c" * 64
    with pytest.raises(ValueError, match="invalid sample manifest"):
        validate_comparison_compatibility(left, right, ["rec_davis_720x1280"])


def test_semantic_comparison_requires_identical_pinned_dependency_bytes() -> None:
    """ImageNet/COCO scores are comparable only under the same text model and tokenizer bytes."""
    left = _complete_semantic_result()
    right = _complete_semantic_result()
    validate_comparison_compatibility(left, right, ["und_imagenet"])

    right_identity = _semantic_dependency_identity()
    required_files = right_identity["required_files"]
    assert isinstance(required_files, list)
    required_files[0] = {**required_files[0], "sha256": "f" * 64}
    right_identity["tree_sha256"] = hashlib.sha256(
        json.dumps(required_files, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    right["semantic_dependency_identities"] = {"siglip2": right_identity}
    with pytest.raises(ValueError, match="semantic dependency identity is invalid"):
        validate_comparison_compatibility(left, right, ["und_imagenet"])


def test_semantic_comparison_exposes_finite_understanding_metric_rows() -> None:
    """The comparison table must include retained semantic-probe metrics."""
    left = _complete_semantic_result()
    right = _complete_semantic_result()
    rows = build_rows(left, right, ["und_imagenet"])

    assert rows == [
        ("und_imagenet", "Top-1 accuracy", "20.0000", "20.0000"),
        ("und_imagenet", "Top-5 accuracy", "40.0000", "40.0000"),
    ]


def test_comparison_compatibility_rejects_partial_or_missing_metrics() -> None:
    """Partial artifacts and silently missing quality metrics are not comparable by default."""
    left = _complete_davis_result("wan2pt2", 31.25)
    right = _complete_davis_result("uniae", 30.75)
    right["completion"] = {"status": "partial"}
    with pytest.raises(ValueError, match="not complete"):
        validate_comparison_compatibility(left, right, ["rec_davis_720x1280"])

    right = _complete_davis_result("uniae", 30.75)
    right.pop("davis_720x1280_fid_vae")
    with pytest.raises(ValueError, match="fid_vae"):
        validate_comparison_compatibility(left, right, ["rec_davis_720x1280"])


@pytest.mark.parametrize("missing_field", ["sample_count", "sample_keys", "ordered_keys_sha256_newline_v1"])
def test_comparison_compatibility_rejects_missing_sample_identity_fields(missing_field: str) -> None:
    """Two absent manifest fields must never compare as compatible through None equality."""
    left = _complete_davis_result("wan2pt2", 31.25)
    right = _complete_davis_result("uniae", 30.75)
    for result in (left, right):
        manifests = result["sample_manifests"]
        assert isinstance(manifests, dict)
        manifest = manifests["rec_davis_720x1280"]
        assert isinstance(manifest, dict)
        manifest.pop(missing_field)

    with pytest.raises(ValueError, match="invalid sample manifest"):
        validate_comparison_compatibility(left, right, ["rec_davis_720x1280"])


def test_comparison_compatibility_rejects_nonreportable_compute_contract() -> None:
    """A complete label cannot make BF16 regular UniAE weights reportable."""
    left = _complete_davis_result("wan2pt2", 31.25)
    right = _complete_davis_result("uniae", 30.75)
    right.update(
        {
            "precision": "bfloat16",
            "parameter_precision": "bfloat16",
            "use_ema": False,
            "checkpoint_weights_requested": "regular",
            "checkpoint_weights_loaded": "regular",
        }
    )

    with pytest.raises(ValueError, match="reportable compute contract"):
        validate_comparison_compatibility(left, right, ["rec_davis_720x1280"])


def test_comparison_compatibility_rejects_tokenbench_temporal_mismatch() -> None:
    """TokenBench artifacts with the same videos but different input-frame coverage cannot compare."""
    left = _complete_tokenbench_result("wan2pt2", temporal_frame_count=32)
    right = _complete_tokenbench_result("uniae", temporal_frame_count=300)

    with pytest.raises(ValueError, match="sample coverage differs"):
        validate_comparison_compatibility(left, right, ["rec_tokenbench_fps16_720p"])


def test_comparison_rejects_compensating_tokenbench_per_video_frame_counts() -> None:
    """Equal temporal totals cannot hide frame-count swaps between TokenBench videos."""
    task = "rec_tokenbench_fps16_720p"
    left = _complete_tokenbench_result("wan2pt2", temporal_frame_count=332)
    right = _complete_tokenbench_result("uniae", temporal_frame_count=332)
    left["sample_manifests"] = {
        task: build_executed_sample_manifest(
            task,
            ["video-a", "video-b"],
            2,
            temporal_frame_counts_by_key={"video-a": 32, "video-b": 300},
        )
    }
    right["sample_manifests"] = {
        task: build_executed_sample_manifest(
            task,
            ["video-a", "video-b"],
            2,
            temporal_frame_counts_by_key={"video-a": 300, "video-b": 32},
        )
    }

    with pytest.raises(ValueError, match="sample coverage differs"):
        validate_comparison_compatibility(left, right, [task])


def test_comparison_rejects_tokenbench_without_keyed_temporal_coverage() -> None:
    """Two legacy aggregate-only manifests cannot bypass TokenBench temporal identity checks."""
    task = "rec_tokenbench_fps16_720p"
    left = _complete_tokenbench_result("wan2pt2", temporal_frame_count=300)
    right = _complete_tokenbench_result("uniae", temporal_frame_count=300)
    for results in (left, right):
        manifests = results["sample_manifests"]
        assert isinstance(manifests, dict)
        manifest = manifests[task]
        assert isinstance(manifest, dict)
        manifest.pop("temporal_frame_counts_by_key")
        manifest.pop("temporal_frame_counts_sha256")

    with pytest.raises(ValueError, match="missing per-sample temporal coverage"):
        validate_comparison_compatibility(left, right, [task])


def test_comparison_compatibility_rejects_dataset_byte_identity_mismatch() -> None:
    """Matching object keys cannot hide different immutable dataset bytes."""
    left = _complete_davis_result("wan2pt2", 31.25)
    right = _complete_davis_result("uniae", 30.75)
    right["dataset_identities"] = {
        "rec_davis_720x1280": build_dataset_identity("test_dataset_v1", selected_files_sha256="e" * 64)
    }

    with pytest.raises(ValueError, match="dataset content differs"):
        validate_comparison_compatibility(left, right, ["rec_davis_720x1280"])


def test_activitynet_comparison_requires_matching_temporal_and_sample_coverage() -> None:
    """Frame-wise curves are comparable only under the same clips and frame count."""
    left = _complete_activitynet_result("wan2pt2")
    right = _complete_activitynet_result("uniae")

    validate_activitynet_comparison_compatibility(left, right)

    right["activitynet_framewise_psnr_scored_frames_per_video"] = 1
    with pytest.raises(ValueError, match="protocol differs"):
        validate_activitynet_comparison_compatibility(left, right)


def test_activitynet_comparison_binds_selected_keys_to_sample_manifest() -> None:
    """Matching byte identities cannot describe different videos than the sample manifest."""
    left = _complete_activitynet_result("wan2pt2")
    right = _complete_activitynet_result("uniae")
    selected_objects = [
        {
            "key": "other-video",
            "size_bytes": 11,
            "sha256": hashlib.sha256(b"other-video").hexdigest(),
        }
    ]
    selected_objects_sha256 = hashlib.sha256(
        json.dumps(selected_objects, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    replacement_identity = build_dataset_identity(
        "activitynet_evaluated_video_bytes_v1",
        bucket="test",
        selected_object_count=1,
        selected_objects=selected_objects,
        selected_objects_sha256=selected_objects_sha256,
    )
    for results in (left, right):
        results["activitynet_framewise_selected_keys"] = ["other-video"]
        results["activitynet_dataset_identity"] = replacement_identity

    with pytest.raises(ValueError, match="selected-video list does not match its sample manifest"):
        validate_activitynet_comparison_compatibility(left, right)


@pytest.mark.parametrize(
    "invalid_curve",
    ([float("nan"), 31.0], [float("inf"), 31.0], [-1.0, 31.0], [31.0]),
)
def test_activitynet_comparison_rejects_invalid_plotted_curve(invalid_curve: list[float]) -> None:
    """ActivityNet plots fail closed on non-finite, negative, or wrong-length curves."""
    left = _complete_activitynet_result("wan2pt2")
    right = _complete_activitynet_result("uniae")
    right["activitynet_framewise_psnr_mean_curve"] = invalid_curve

    with pytest.raises(ValueError, match="ActivityNet mean PSNR curve"):
        validate_activitynet_comparison_compatibility(left, right)


def test_render_markdown_table() -> None:
    table = render_markdown_table(
        ("Task", "Metric", "Wan2.2", "UniAE"),
        [("rec_davis_720x1280", "PSNR", "31.2500", "30.7500")],
    )

    assert table == (
        "| Task | Metric | Wan2.2 | UniAE |\n"
        "| --- | --- | --- | --- |\n"
        "| rec_davis_720x1280 | PSNR | 31.2500 | 30.7500 |\n"
    )


def test_render_grouped_markdown_report_adds_task_separators() -> None:
    report = render_grouped_markdown_report(
        "Wan2.2",
        "UniAE",
        [
            ("rec_davis_720x1280", "PSNR", "31.2500", "30.7500"),
            ("rec_davis_720x1280", "SSIM", "0.9123", "0.9050"),
            ("rec_tokenbench_fps16_240p", "PSNR", "29.5000", "28.7500"),
        ],
    )

    assert report == (
        "### `rec_davis_720x1280`\n\n"
        "| Metric | Wan2.2 | UniAE |\n"
        "| --- | --- | --- |\n"
        "| PSNR | 31.2500 | 30.7500 |\n"
        "| SSIM | 0.9123 | 0.9050 |\n\n"
        "---\n\n"
        "### `rec_tokenbench_fps16_240p`\n\n"
        "| Metric | Wan2.2 | UniAE |\n"
        "| --- | --- | --- |\n"
        "| PSNR | 29.5000 | 28.7500 |\n"
    )


def test_infer_label_prefers_override_then_recon_model() -> None:
    path = Path("/tmp/eval_results_iter_000123_uniae.json")
    assert infer_label({"recon_model": "wan2pt2"}, path, "Wan 2.2") == "Wan 2.2"
    assert infer_label({"recon_model": "wan2pt2"}, path, None) == "wan2pt2"
    assert infer_label({}, path, None) == "eval_results_iter_000123_uniae"


def test_load_results_reads_json_object(tmp_path: Path) -> None:
    payload_path = tmp_path / "eval.json"
    payload_path.write_text('{"recon_model": "uniae", "davis_720x1280_psnr_vae": 31.25}\n', encoding="utf-8")

    loaded = load_results(payload_path)

    assert loaded["recon_model"] == "uniae"
    assert loaded["davis_720x1280_psnr_vae"] == 31.25


def test_get_eval_results_path_uses_checkpoint_stem() -> None:
    result_path = get_eval_results_path(
        checkpoint_path="s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth",
        recon_model="wan2pt2",
        output_dir=Path("/tmp/eval"),
    )

    assert result_path == Path("/tmp/eval/eval_results_Wan2.2_VAE_wan2pt2.json")


def test_resolve_eval_command_supports_space_and_equals_forms() -> None:
    command_tokens, result_path = resolve_eval_command(
        "torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline "
        "--checkpoint /tmp/example-tokenizer.pt "
        "--tasks rec_davis_720x1280 "
        "--output_dir=/tmp/tokenizer_eval_compare"
    )

    assert command_tokens[0] == "torchrun"


    assert result_path == Path("/tmp/tokenizer_eval_compare/eval_results_example-tokenizer_uniae.json")


def test_extract_cli_value_prefers_last_occurrence() -> None:
    command_tokens = [
        "torchrun",
        "--output_dir",
        "/tmp/default",
        "--checkpoint",
        "/tmp/iter_000050000.pt",
        "--output_dir=/tmp/override",
    ]

    assert extract_cli_value(command_tokens, "--output_dir") == "/tmp/override"


def test_resolve_results_path_runs_eval_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    checkpoint_path = tmp_path / "iter_000050000.pt"
    expected_results_path = output_dir / "eval_results_iter_000050000_uniae.json"
    captured_commands: list[list[str]] = []

    def fake_run(command_tokens: list[str], check: bool) -> SimpleNamespace:
        assert check is True
        captured_commands.append(command_tokens)
        expected_results_path.write_text('{"recon_model": "uniae"}\n', encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(compare_recon_eval_results.subprocess, "run", fake_run)

    resolved_path = resolve_results_path(
        path=None,
        eval_cmd=(
            "python -m cosmos_framework.evaluation.tokenizer.visual.offline "
            f"--checkpoint {checkpoint_path} "
            "--tasks rec_davis_720x1280 "
            f"--output_dir {output_dir}"
        ),
        side="left",
    )

    assert captured_commands == [
        [
            "python",
            "-m",
            "cosmos_framework.evaluation.tokenizer.visual.offline",
            "--checkpoint",
            str(checkpoint_path),
            "--tasks",
            "rec_davis_720x1280",
            "--output_dir",
            str(output_dir),
        ]
    ]
    assert resolved_path == expected_results_path


def test_resolve_results_path_discovers_identity_suffixed_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    checkpoint_path = tmp_path / "iter_000050000.pt"
    emitted_results_path = output_dir / "eval_results_iter_000050000_uniae_0123456789abcdef.json"

    def fake_run(command_tokens: list[str], check: bool) -> SimpleNamespace:
        del command_tokens
        assert check is True
        emitted_results_path.write_text('{"evaluation_id": "0123456789abcdef"}\n', encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(compare_recon_eval_results.subprocess, "run", fake_run)

    resolved_path = resolve_results_path(
        path=None,
        eval_cmd=(
            "python -m cosmos_framework.evaluation.tokenizer.visual.offline "
            f"--checkpoint {checkpoint_path} "
            "--tasks rec_davis_720x1280 "
            f"--output_dir {output_dir}"
        ),
        side="left",
    )

    assert resolved_path == emitted_results_path


def test_get_activitynet_framewise_psnr_curve_returns_float_list() -> None:
    curve = get_activitynet_framewise_psnr_curve(
        {
            "activitynet_framewise_psnr_mean_curve": [30, 31.5, 29.25],
        }
    )

    assert curve == [30.0, 31.5, 29.25]


def test_get_activitynet_boundary_interval_frames_returns_positive_int() -> None:
    interval = get_activitynet_boundary_interval_frames(
        {
            "activitynet_framewise_psnr_boundary_interval_frames": 192,
        }
    )

    assert interval == 192


def test_resolve_activitynet_plot_output_path_defaults_from_markdown_output() -> None:
    plot_path = resolve_activitynet_plot_output_path(
        markdown_output=Path("/tmp/compare.md"),
        override=None,
    )

    assert plot_path == Path("/tmp/compare_activitynet_framewise_psnr.png")


def test_maybe_write_activitynet_curve_plot_calls_plotter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_plot_framewise_psnr(
        curves: dict[str, list[float]],
        output_path: Path,
        title: str = "Frame-wise PSNR — ActivityNet (≥1000 frames, first 1000 frames)",
        boundary_interval_frames: int | None = None,
    ) -> None:
        captured["curves"] = curves
        captured["output_path"] = output_path
        captured["title"] = title
        captured["boundary_interval_frames"] = boundary_interval_frames

    monkeypatch.setattr(compare_recon_eval_results, "plot_framewise_psnr", fake_plot_framewise_psnr)

    plot_path = maybe_write_activitynet_curve_plot(
        left_results={
            "activitynet_framewise_psnr_mean_curve": [30.0, 31.0],
            "activitynet_framewise_psnr_boundary_interval_frames": 192,
        },
        right_results={"activitynet_framewise_psnr_mean_curve": [29.5, 30.5]},
        left_label="Wan2.2",
        right_label="UniAE",
        plot_output=tmp_path / "activitynet.png",
    )

    assert plot_path == tmp_path / "activitynet.png"
    assert captured["curves"] == {
        "Wan2.2": [30.0, 31.0],
        "UniAE": [29.5, 30.5],
    }
    assert captured["output_path"] == tmp_path / "activitynet.png"
    assert captured["boundary_interval_frames"] == 192


def test_main_creates_output_parent_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    left_path = tmp_path / "eval_results_left.json"
    right_path = tmp_path / "eval_results_right.json"
    left_path.write_text(json.dumps(_complete_davis_result("wan2pt2", 31.25)), encoding="utf-8")
    right_path.write_text(json.dumps(_complete_davis_result("uniae", 30.75)), encoding="utf-8")
    output_path = tmp_path / "nested" / "compare" / "table.md"

    monkeypatch.setattr(
        compare_recon_eval_results,
        "parse_args",
        lambda: SimpleNamespace(
            left=left_path,
            left_eval_cmd=None,
            right=right_path,
            right_eval_cmd=None,
            left_label="Wan2.2",
            right_label="UniAE",
            tasks=["rec_davis_720x1280"],
            output=output_path,
            activitynet_plot_output=None,
        ),
    )

    assert main() == 0
    assert output_path.is_file()
    output_text = output_path.read_text(encoding="utf-8")
    assert "### `rec_davis_720x1280`" in output_text
    assert "| Metric | Wan2.2 | UniAE |" in output_text


def test_main_validates_activitynet_when_markdown_and_plot_are_both_requested(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An implicit ActivityNet plot must not bypass its compatibility gate."""
    left = _complete_davis_result("wan2pt2", 31.25)
    right = _complete_davis_result("uniae", 30.75)
    for result, activitynet in (
        (left, _complete_activitynet_result("wan2pt2")),
        (right, _complete_activitynet_result("uniae")),
    ):
        result.update({key: value for key, value in activitynet.items() if key.startswith("activitynet_")})
    right["activitynet_framewise_psnr_scored_frames_per_video"] = 1
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")
    monkeypatch.setattr(
        compare_recon_eval_results,
        "parse_args",
        lambda: SimpleNamespace(
            left=left_path,
            left_eval_cmd=None,
            right=right_path,
            right_eval_cmd=None,
            left_label="Wan2.2",
            right_label="UniAE",
            tasks=["rec_davis_720x1280"],
            output=tmp_path / "comparison.md",
            activitynet_plot_output=None,
        ),
    )

    with pytest.raises(ValueError, match="ActivityNet comparison protocol differs"):
        main()


def test_main_writes_only_activitynet_plot_when_requested(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    left_path = tmp_path / "wan2pt2_activitynet.json"
    right_path = tmp_path / "uniae_activitynet.json"
    left_path.write_text(json.dumps(_complete_activitynet_result("wan2pt2")), encoding="utf-8")
    right_payload = _complete_activitynet_result("uniae")
    right_payload["activitynet_framewise_psnr_mean_curve"] = [29.5, 30.5]
    right_payload["activitynet_framewise_psnr_mean"] = 30.0
    right_path.write_text(json.dumps(right_payload), encoding="utf-8")
    plot_path = tmp_path / "activitynet_compare.png"
    captured: dict[str, object] = {}

    def fake_plot_framewise_psnr(
        curves: dict[str, list[float]],
        output_path: Path,
        title: str = "Frame-wise PSNR — ActivityNet (≥1000 frames, first 1000 frames)",
        boundary_interval_frames: int | None = None,
    ) -> None:
        captured["curves"] = curves
        captured["output_path"] = output_path
        captured["title"] = title
        captured["boundary_interval_frames"] = boundary_interval_frames

    monkeypatch.setattr(compare_recon_eval_results, "plot_framewise_psnr", fake_plot_framewise_psnr)
    monkeypatch.setattr(
        compare_recon_eval_results,
        "parse_args",
        lambda: SimpleNamespace(
            left=left_path,
            left_eval_cmd=None,
            right=right_path,
            right_eval_cmd=None,
            left_label="Wan2.2",
            right_label="UniAE",
            tasks=["rec_davis_720x1280"],
            output=None,
            activitynet_plot_output=plot_path,
        ),
    )

    assert main() == 0
    assert capsys.readouterr().out == ""
    assert captured["curves"] == {
        "Wan2.2": [30.0, 31.0],
        "UniAE": [29.5, 30.5],
    }
    assert captured["output_path"] == plot_path
    assert captured["boundary_interval_frames"] is None
