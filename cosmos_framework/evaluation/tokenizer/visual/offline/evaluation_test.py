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

"""Tests for evaluation module.

Verifies that:
1. Metric computation functions work correctly
2. FIDComputer accumulates features properly
"""

import hashlib
import json
import math
import os
import sys
from collections.abc import Callable, Iterator
from datetime import timedelta
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _read_only_eval_results(
    output_dir: Path,
    checkpoint_stem: str = "ckpt",
    recon_model: str = "uniae",
) -> dict[str, object]:
    """Load the only identity-suffixed offline result emitted by one test run."""
    matches = list(output_dir.glob(f"eval_results_{checkpoint_stem}_{recon_model}_*.json"))
    assert len(matches) == 1, matches
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _stub_evaluation_checkpoint_identity(monkeypatch: pytest.MonkeyPatch, offline_cli: ModuleType) -> None:
    """Supply immutable checkpoint provenance when a CLI test mocks model loading."""
    monkeypatch.setattr(
        offline_cli,
        "_summarize_evaluation_checkpoint_identity",
        lambda _args: {"kind": "test_checkpoint", "identity_sha256": "a" * 64},
    )
    monkeypatch.setattr(offline_cli, "compute_loaded_model_state_sha256", lambda _model: "c" * 64)
    monkeypatch.setattr(offline_cli, "resolve_semantic_siglip2_identity", _semantic_dependency_identity)
    monkeypatch.setattr(
        offline_cli,
        "prepare_offline_semantic_text_encoder",
        lambda _model, _device, rank=0: (object(), _semantic_text_encoder_state_sha256()),
    )


def _semantic_text_encoder_state_sha256() -> str:
    """Return the canonical standalone semantic-encoder tensor digest."""
    from cosmos_framework.evaluation.tokenizer.visual.protocol import (
        SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256,
    )

    return SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256


def _semantic_dependency_identity() -> dict[str, object]:
    """Return one canonical self-validating pinned SigLIP2 dependency identity."""
    from cosmos_framework.evaluation.tokenizer.visual.protocol import (
        SEMANTIC_SIGLIP2_MODEL_ID,
        SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES,
        SEMANTIC_SIGLIP2_REVISION,
    )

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
        "snapshot_path": "/test/siglip2",
        "required_files": required_files,
        "tree_sha256": tree_sha256,
    }


def _sample_manifest(keys: list[str]) -> dict[str, object]:
    """Return a valid ordered sample-key manifest for evaluator fakes."""
    ordered_keys = sorted(keys)
    return {
        "sample_count": len(ordered_keys),
        "expected_sample_count": len(ordered_keys),
        "protocol_expected_sample_count": len(ordered_keys),
        "sample_key_order": "lexicographic_v1",
        "sample_keys": ordered_keys,
        "ordered_keys_sha256_newline_v1": hashlib.sha256("\n".join(ordered_keys).encode()).hexdigest(),
    }


def _temporal_sample_manifest(frame_counts_by_key: dict[str, int]) -> dict[str, object]:
    """Return a valid sample manifest with exact per-key temporal coverage."""
    from cosmos_framework.evaluation.tokenizer.visual.sample_coverage import (
        build_executed_sample_manifest,
    )

    return build_executed_sample_manifest(
        "test_temporal_task",
        list(frame_counts_by_key),
        len(frame_counts_by_key),
        temporal_frame_counts_by_key=frame_counts_by_key,
    )


def _test_dataset_identity() -> dict[str, object]:
    """Return one self-validating immutable input identity for evaluator fakes."""
    from cosmos_framework.data.tokenizer.visual.dataset_identity import build_dataset_identity

    return build_dataset_identity("test_dataset_v1", selected_files_sha256="a" * 64)


def _reportable_uniae_metadata() -> dict[str, object]:
    """Return the canonical UniAE reportable compute metadata for result-validation tests."""
    return {
        "recon_model": "uniae",
        "checkpoint_identity": {"kind": "test", "identity_sha256": "b" * 64},
        "checkpoint_loaded_state_sha256": "c" * 64,
        "checkpoint_loaded_state_sha256_by_rank": ["c" * 64],
        "gpu_count": 1,
        "semantic_dependency_identities": {"siglip2": _semantic_dependency_identity()},
        "semantic_text_encoder_state_sha256": _semantic_text_encoder_state_sha256(),
        "semantic_text_encoder_state_sha256_by_rank": [_semantic_text_encoder_state_sha256()],
        "precision": "float32",
        "parameter_precision": "float32",
        "tf32_enabled": True,
        "use_ema": True,
        "checkpoint_weights_requested": "ema",
        "checkpoint_weights_loaded": "ema",
    }


def _valid_tokenbench_result(sample_count: int = 1, frame_count: int = 16) -> dict[str, float | int]:
    """Return one minimal complete unnamespaced TokenBench evaluator payload."""
    return {
        "tokenbench_psnr": 30.0,
        "tokenbench_ssim": 0.9,
        "tokenbench_lpips": 0.1,
        "tokenbench_reconstruction_samples": sample_count,
        "tokenbench_reconstruction_frames": frame_count,
        "tokenbench_rfvd_max_frames": 300,
    }


def _valid_movirec_result() -> dict[str, object]:
    """Return one minimal complete MoViRec evaluator payload."""
    return {
        "movirec_jedi_vjepa_probe_mse": 0.1,
        "movirec_reconstruction_samples": 1,
        "movirec_protocol_samples": 1,
        "movirec_dataset_identity": _test_dataset_identity(),
        "movirec_feature_elements": 16,
        "movirec_video_frames": 75,
        "movirec_effective_jedi_frames": 74,
        "movirec_source_fps": 15,
        "movirec_resolution": 256,
        "movirec_min_scored_frames": 75,
        "movirec_max_scored_frames": 75,
        "movirec_sample_manifest": _sample_manifest(["sample.mp4"]),
    }


def _valid_activitynet_result(video_count: int, frame_count: int) -> dict[str, object]:
    """Return one minimal complete ActivityNet evaluator payload."""
    from cosmos_framework.data.tokenizer.visual.dataset_identity import build_dataset_identity

    selected_keys = [f"video_{index:04d}.mp4" for index in range(video_count)]
    selected_objects = [
        {"key": key, "size_bytes": 1, "sha256": hashlib.sha256(key.encode()).hexdigest()} for key in selected_keys
    ]
    selected_objects_sha256 = hashlib.sha256(
        json.dumps(selected_objects, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "activitynet_framewise_psnr_mean": 30.0,
        "activitynet_framewise_psnr_mean_curve": [30.0] * frame_count,
        "activitynet_framewise_psnr_num_videos": video_count,
        "activitynet_framewise_lpips_mean": 0.1,
        "activitynet_framewise_lpips_mean_curve": [0.1] * frame_count,
        "activitynet_framewise_lpips_num_videos": video_count,
        "activitynet_protocol_available_videos": video_count,
        "activitynet_dataset_identity": build_dataset_identity(
            "activitynet_evaluated_video_bytes_v1",
            bucket="test",
            selected_object_count=video_count,
            selected_objects=selected_objects,
            selected_objects_sha256=selected_objects_sha256,
        ),
        "activitynet_framewise_selected_keys": selected_keys,
        "activitynet_framewise_psnr_expected_frames_per_video": frame_count,
        "activitynet_framewise_psnr_scored_frames_per_video": frame_count,
        "activitynet_sample_manifest": _sample_manifest(selected_keys),
    }


def _native_batched_runtime_factory(runtime_factory: Callable[[], object]) -> Callable[..., object]:
    """Build a dense-runtime test factory that enforces native offline video semantics."""

    def from_autoencoder(
        _network: object,
        *,
        backend: str,
        chunk_size: int,
        video_temporal_mode: str,
    ) -> object:
        assert backend == "batched"
        assert chunk_size == int(getattr(_network, "num_sample_frames_batch_size", 16))
        assert video_temporal_mode == "native"
        return runtime_factory()

    return from_autoencoder


def test_coordinated_loaded_model_state_rejects_rank_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every evaluation rank must attest to one identical instantiated model state."""
    import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

    monkeypatch.setattr(offline_cli, "compute_loaded_model_state_sha256", lambda _model: "a" * 64)
    monkeypatch.setattr(offline_cli.dist, "get_world_size", lambda: 2)

    def fake_all_gather_object(outputs: list[object], payload: object) -> None:
        del payload
        outputs[:] = [
            {"rank": 0, "sha256": "a" * 64},
            {"rank": 1, "sha256": "b" * 64},
        ]

    monkeypatch.setattr(offline_cli.dist, "all_gather_object", fake_all_gather_object)
    with pytest.raises(RuntimeError, match="loaded different model tensor states"):
        offline_cli._coordinated_validate_loaded_model_state(object(), rank=0, is_distributed=True)


def test_semantic_probe_ignores_checkpoint_owned_text_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Semantic probes must use a separately loaded canonical encoder even when the checkpoint has one."""
    import cosmos_framework.evaluation.tokenizer.visual.offline.understanding as understanding
    from cosmos_framework.evaluation.tokenizer.visual.semantic_identity import (
        compute_semantic_module_state_sha256,
    )

    checkpoint_encoder = torch.nn.Linear(2, 2)
    canonical_encoder = torch.nn.Linear(2, 2)
    canonical_sha256 = compute_semantic_module_state_sha256(canonical_encoder)
    model = SimpleNamespace(
        network=SimpleNamespace(text_encoder=checkpoint_encoder),
        zeroshot_weights=torch.ones(1),
    )
    monkeypatch.setattr(understanding, "SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256", canonical_sha256)
    monkeypatch.setattr(
        understanding,
        "load_semantic_siglip2_text_encoder",
        lambda _device: (canonical_encoder, canonical_sha256),
    )

    resolved_encoder, resolved_sha256 = understanding.prepare_offline_semantic_text_encoder(
        model,
        torch.device("cpu"),
    )

    assert resolved_encoder is canonical_encoder
    assert resolved_encoder is not checkpoint_encoder
    assert resolved_sha256 == canonical_sha256
    assert model.zeroshot_weights is None


def test_coordinated_semantic_encoder_state_rejects_rank_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every evaluation rank must attest the canonical standalone semantic encoder state."""
    import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

    expected_sha256 = _semantic_text_encoder_state_sha256()
    monkeypatch.setattr(
        offline_cli,
        "prepare_offline_semantic_text_encoder",
        lambda _model, _device, rank=0: (object(), expected_sha256),
    )
    monkeypatch.setattr(offline_cli.dist, "get_world_size", lambda: 2)

    def fake_all_gather_object(outputs: list[object], payload: object) -> None:
        del payload
        outputs[:] = [
            {"rank": 0, "sha256": expected_sha256},
            {"rank": 1, "sha256": "b" * 64},
        ]

    monkeypatch.setattr(offline_cli.dist, "all_gather_object", fake_all_gather_object)
    with pytest.raises(RuntimeError, match="did not load the canonical semantic text-encoder state"):
        offline_cli._coordinated_prepare_semantic_text_encoder(
            object(),
            torch.device("cpu"),
            rank=0,
            is_distributed=True,
        )


def test_semantic_dependency_validation_rejects_self_consistent_noncanonical_bytes() -> None:
    """A substituted cache tree cannot become reportable by recomputing its own manifest digest."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_semantic_dependency_identity,
    )

    results = _reportable_uniae_metadata()
    identity = results["semantic_dependency_identities"]["siglip2"]
    required_files = identity["required_files"]
    required_files[0] = {**required_files[0], "sha256": "f" * 64}
    identity["tree_sha256"] = hashlib.sha256(
        json.dumps(required_files, allow_nan=False, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()

    with pytest.raises(ValueError, match="canonical byte identities"):
        validate_semantic_dependency_identity(results)


def test_remote_checkpoint_prefix_summary_includes_object_tree_sha256() -> None:
    """A remote DCP identity must bind the complete resolved object manifest, not only its count."""
    import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

    identity = {
        "kind": "s3_prefix",
        "bucket": "checkpoint-bucket",
        "prefix": "run/checkpoints/iter_10/",
        "objects": [
            {"key": "a.distcp", "etag": "etag-a", "content_length": 7},
            {"key": "b.distcp", "etag": "etag-b", "content_length": 11},
        ],
    }

    summary = offline_cli._summarize_resolved_checkpoint_identity(identity)
    assert summary["object_count"] == 2
    assert summary["tree_sha256"] == offline_cli._canonical_json_sha256(identity["objects"])


def test_offline_result_validation_rejects_missing_full_fid() -> None:
    """A full image reconstruction artifact cannot complete without finite FID."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_offline_results,
    )

    payload: dict[str, object] = {
        **_reportable_uniae_metadata(),
        "imagenet_256_psnr_vae": 30.0,
        "imagenet_256_ssim_vae": 0.9,
        "imagenet_256_lpips_vae": 0.1,
        "imagenet_256_reconstruction_samples": 2,
        "sample_manifests": {"rec_imagenet_256": _sample_manifest(["image-a", "image-b"])},
        "dataset_identities": {"rec_imagenet_256": _test_dataset_identity()},
    }

    with pytest.raises(ValueError, match="imagenet_256_fid_vae"):
        validate_offline_results(
            payload,
            ["rec_imagenet_256"],
            max_batches=None,
            tokenbench_speed_only=False,
            protocol_expected_sample_counts={"rec_imagenet_256": 2},
        )

    completion = validate_offline_results(
        payload,
        ["rec_imagenet_256"],
        max_batches=1,
        tokenbench_speed_only=False,
        protocol_expected_sample_counts={"rec_imagenet_256": 2},
    )
    assert completion["status"] == "partial"


def test_offline_result_validation_anchors_complete_imagenet_to_canonical_count() -> None:
    """Self-consistent short ImageNet metrics and keys cannot claim full protocol completion."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_offline_results,
    )

    payload: dict[str, object] = {
        **_reportable_uniae_metadata(),
        "imagenet_256_psnr_vae": 30.0,
        "imagenet_256_ssim_vae": 0.9,
        "imagenet_256_lpips_vae": 0.1,
        "imagenet_256_fid_vae": 4.0,
        "imagenet_256_reconstruction_samples": 2,
        "sample_manifests": {"rec_imagenet_256": _sample_manifest(["image-a", "image-b"])},
        "dataset_identities": {"rec_imagenet_256": _test_dataset_identity()},
    }

    with pytest.raises(ValueError, match="expected 50000"):
        validate_offline_results(
            payload,
            ["rec_imagenet_256"],
            max_batches=None,
            tokenbench_speed_only=False,
        )


def test_offline_result_validation_marks_nonreportable_compute_contract_partial() -> None:
    """A valid metric payload with BF16 regular UniAE weights remains explicitly partial."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_offline_results,
    )

    payload: dict[str, object] = {
        **_reportable_uniae_metadata(),
        "precision": "bfloat16",
        "parameter_precision": "bfloat16",
        "use_ema": False,
        "checkpoint_weights_requested": "regular",
        "checkpoint_weights_loaded": "regular",
        "imagenet_256_psnr_vae": 30.0,
        "imagenet_256_ssim_vae": 0.9,
        "imagenet_256_lpips_vae": 0.1,
        "imagenet_256_fid_vae": 4.0,
        "imagenet_256_reconstruction_samples": 2,
        "sample_manifests": {"rec_imagenet_256": _sample_manifest(["image-a", "image-b"])},
        "dataset_identities": {"rec_imagenet_256": _test_dataset_identity()},
    }

    completion = validate_offline_results(
        payload,
        ["rec_imagenet_256"],
        max_batches=None,
        tokenbench_speed_only=False,
        protocol_expected_sample_counts={"rec_imagenet_256": 2},
    )

    assert completion["status"] == "partial"
    assert str(completion["partial_reasons"][0]).startswith("non_reportable_compute_contract:")


def test_offline_reportable_contract_requires_identical_loaded_state_on_every_rank() -> None:
    """Checkpoint metadata alone cannot make a mixed-model distributed artifact reportable."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_reportable_compute_contract,
    )

    payload = _reportable_uniae_metadata()
    payload["gpu_count"] = 2
    payload["checkpoint_loaded_state_sha256_by_rank"] = ["c" * 64, "d" * 64]

    with pytest.raises(ValueError, match="identical loaded-model state"):
        validate_reportable_compute_contract(payload)


def test_offline_semantic_dependency_identity_is_required_and_self_validating() -> None:
    """Semantic metrics cannot complete without the exact pinned model/tokenizer byte manifest."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_semantic_dependency_identity,
    )

    payload = _reportable_uniae_metadata()
    validate_semantic_dependency_identity(payload)

    dependencies = payload["semantic_dependency_identities"]
    assert isinstance(dependencies, dict)
    identity = dependencies["siglip2"]
    assert isinstance(identity, dict)
    identity["tree_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="tree SHA256"):
        validate_semantic_dependency_identity(payload)


def test_offline_result_validation_rejects_one_coco_caption_per_image() -> None:
    """A canonical-size COCO image set cannot hide a one-caption-per-image parser regression."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_offline_results,
    )

    keys = [f"coco-{index:05d}" for index in range(5_000)]
    payload: dict[str, object] = {
        **_reportable_uniae_metadata(),
        "coco_images": 5_000,
        "coco_captions": 5_000,
        "coco_t2i_r1": 10.0,
        "coco_t2i_r5": 20.0,
        "coco_t2i_r10": 30.0,
        "coco_i2t_r1": 11.0,
        "coco_i2t_r5": 21.0,
        "coco_i2t_r10": 31.0,
        "sample_manifests": {"und_coco_retrieval": _sample_manifest(keys)},
        "dataset_identities": {"und_coco_retrieval": _test_dataset_identity()},
        "coco_split": "val",
    }

    with pytest.raises(ValueError, match="requires exactly 25000"):
        validate_offline_results(
            payload,
            ["und_coco_retrieval"],
            max_batches=None,
            tokenbench_speed_only=False,
        )


def test_offline_result_validation_rejects_noncanonical_coco_split_cleanly() -> None:
    """An unknown COCO split must produce the validation API's documented ValueError."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_offline_results,
    )

    payload: dict[str, object] = {
        **_reportable_uniae_metadata(),
        "coco_split": "unexpected-split",
    }

    with pytest.raises(
        ValueError,
        match="Offline evaluation task 'und_coco_retrieval' has no canonical protocol sample count",
    ):
        validate_offline_results(
            payload,
            ["und_coco_retrieval"],
            max_batches=None,
            tokenbench_speed_only=False,
        )


def test_offline_result_validation_rejects_missing_rfvd_and_wrong_sample_hash() -> None:
    """TokenBench needs rFVD for two or more videos and a valid executed-key hash."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_offline_results,
    )

    task = "rec_tokenbench_fps16_720p"
    payload: dict[str, object] = {
        **_reportable_uniae_metadata(),
        "tokenbench_fps16_720p_psnr": 30.0,
        "tokenbench_fps16_720p_ssim": 0.9,
        "tokenbench_fps16_720p_lpips": 0.1,
        "tokenbench_fps16_720p_reconstruction_samples": 2,
        "tokenbench_fps16_720p_reconstruction_frames": 150,
        "tokenbench_fps16_720p_rfvd_max_frames": 300,
        "sample_manifests": {task: _temporal_sample_manifest({"video-a": 75, "video-b": 75})},
        "dataset_identities": {task: _test_dataset_identity()},
        "tokenbench_runtime_presets": {task: "e8_d8_s8_c0"},
        "tokenbench_boundary_padding": {
            task: {"pad_frames": 1, "encode_chunk_size_before_padding": 6, "pixel_trim": True}
        },
    }

    with pytest.raises(ValueError, match="tokenbench_fps16_720p_rfvd"):
        validate_offline_results(
            payload,
            [task],
            max_batches=None,
            tokenbench_speed_only=False,
            protocol_expected_sample_counts={task: 2},
        )

    payload["tokenbench_fps16_720p_rfvd"] = 100.0
    manifest = payload["sample_manifests"]
    assert isinstance(manifest, dict)
    task_manifest = manifest[task]
    assert isinstance(task_manifest, dict)
    task_manifest["ordered_keys_sha256_newline_v1"] = "0" * 64
    with pytest.raises(ValueError, match="sample-key hash"):
        validate_offline_results(
            payload,
            [task],
            max_batches=None,
            tokenbench_speed_only=False,
            protocol_expected_sample_counts={task: 2},
        )


def test_offline_result_validation_requires_activitynet_lpips() -> None:
    """A reportable ActivityNet run cannot silently omit a benchmark submetric."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_offline_results,
    )

    payload = {
        **_reportable_uniae_metadata(),
        **_valid_activitynet_result(video_count=2, frame_count=400),
        "activitynet_protocol": "online_400f",
    }
    payload.pop("activitynet_framewise_lpips_mean")

    with pytest.raises(ValueError, match="activitynet_framewise_lpips_mean"):
        validate_offline_results(
            payload,
            ["activitynet_framewise_psnr"],
            max_batches=None,
            tokenbench_speed_only=False,
        )


def test_activitynet_validation_requires_wan_native_boundary_metrics() -> None:
    """A reportable Wan ActivityNet run must score its real cache handoffs."""
    from cosmos_framework.evaluation.tokenizer.visual.offline.validation import (
        validate_offline_results,
    )
    from cosmos_framework.evaluation.tokenizer.visual.protocol import (
        WAN2PT2_PINNED_CHECKPOINT,
        WAN2PT2_PINNED_CHECKPOINT_SHA256,
        WAN2PT2_REPORTABLE_PRECISION,
    )

    payload = {
        **_valid_activitynet_result(video_count=2, frame_count=400),
        "recon_model": "wan2pt2",
        # Synthetic provenance for schema validation; no checkpoint or model is loaded.
        "checkpoint_identity": {
            "kind": "test_checkpoint",
            "identity_sha256": "b" * 64,
            "sha256": WAN2PT2_PINNED_CHECKPOINT_SHA256,
        },
        "checkpoint_loaded_state_sha256": "c" * 64,
        "checkpoint_loaded_state_sha256_by_rank": ["c" * 64],
        "gpu_count": 1,
        "checkpoint_path": WAN2PT2_PINNED_CHECKPOINT,
        "precision": WAN2PT2_REPORTABLE_PRECISION,
        "parameter_precision": WAN2PT2_REPORTABLE_PRECISION,
        "inference_backend": "wan_native_dense",
        "activitynet_protocol": "online_400f",
        "wan_temporal_chunk_frames": 4,
        "activitynet_framewise_psnr_boundary_interval_frames": 4,
        "activitynet_framewise_psnr_first_boundary_frame": 5,
        "activitynet_framewise_psnr_boundary_radius_frames": 0,
        "activitynet_framewise_psnr_boundary_context_radius_frames": 2,
        "activitynet_framewise_psnr_boundary_num_videos": 2,
        "activitynet_framewise_psnr_boundary_num_windows": 198,
        "activitynet_framewise_psnr_boundary_mean": 29.9,
        "activitynet_framewise_psnr_boundary_context_mean": 30.0,
        "activitynet_framewise_psnr_boundary_delta": 0.1,
        "activitynet_framewise_lpips_boundary_num_videos": 2,
        "activitynet_framewise_lpips_boundary_mean": 0.11,
        "activitynet_framewise_lpips_boundary_context_mean": 0.1,
        "activitynet_framewise_lpips_boundary_delta": 0.01,
    }

    completion = validate_offline_results(
        payload,
        ["activitynet_framewise_psnr"],
        max_batches=None,
        tokenbench_speed_only=False,
    )

    assert completion["status"] == "complete"

    payload.pop("activitynet_framewise_psnr_boundary_delta")
    with pytest.raises(ValueError, match="activitynet_framewise_psnr_boundary_delta"):
        validate_offline_results(
            payload,
            ["activitynet_framewise_psnr"],
            max_batches=None,
            tokenbench_speed_only=False,
        )


class TestEvaluationLatentSelection:
    """Test deterministic latent selection used during evaluation."""

    def test_get_deterministic_eval_latent_uses_posterior_mode(self):
        """Evaluation latents should use posterior mode, not random sampling."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import get_deterministic_eval_latent

        mode_token = object()

        class FakeSparseTensor:
            def __init__(self) -> None:
                self.replaced_with = None

            def replace(self, value: object) -> object:
                self.replaced_with = value
                return ("latent", value)

        class FakePosterior:
            def __init__(self, _: object) -> None:
                pass

            def sample(self) -> object:
                raise AssertionError("Evaluation should not sample from the posterior.")

            def mode(self) -> object:
                return mode_token

        z = FakeSparseTensor()
        latent = get_deterministic_eval_latent(z, posterior_cls=FakePosterior)

        assert z.replaced_with is mode_token
        assert latent == ("latent", mode_token)


class TestOfflineEvalCli:
    """Tests for the task-based offline evaluation CLI."""

    def test_evaluation_enters_model_compute_autocast(self) -> None:
        from cosmos_framework.evaluation.tokenizer.visual.offline.cli import (
            _run_with_model_compute_precision,
        )

        class _AutocastModel:
            @staticmethod
            def _compute_autocast() -> torch.autocast:
                return torch.autocast(device_type="cpu", dtype=torch.bfloat16)

        def _evaluation(*, marker: str) -> str:
            assert torch.is_autocast_enabled("cpu")
            return marker

        assert _run_with_model_compute_precision(_AutocastModel(), _evaluation, marker="active") == "active"

    @pytest.fixture(autouse=True)
    def _mock_cuda_device_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep CLI unit tests independent of CUDA availability."""
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "NVIDIA Test GPU")

    def test_init_distributed_accepts_a_collective_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Long uneven evaluation shards should be able to extend the NCCL timeout."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        process_group_kwargs: list[dict[str, object]] = []

        def record_process_group_kwargs(**kwargs: object) -> None:
            process_group_kwargs.append(kwargs)

        monkeypatch.setenv("RANK", "2")
        monkeypatch.setenv("WORLD_SIZE", "4")
        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setattr(torch.cuda, "set_device", lambda local_rank: None)
        monkeypatch.setattr(offline_cli.dist, "init_process_group", record_process_group_kwargs)

        assert offline_cli.init_distributed(timeout_seconds=3_600) == (2, 4, True)
        assert process_group_kwargs[0]["backend"] == "nccl"
        timeout = process_group_kwargs[0]["timeout"]
        assert isinstance(timeout, timedelta)
        assert timeout.total_seconds() == 3_600

    def test_offline_eval_canonical_package_exports_cli(self) -> None:
        """The offline evaluation package should be the canonical CLI/runtime home."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli
        from cosmos_framework.evaluation.tokenizer.visual import offline

        assert offline.main is offline_cli.main
        assert offline.load_uniae_model is not None

    def test_offline_eval_exports_only_intentional_public_api(self) -> None:
        """Offline package exports should include entry points without leaking dependencies."""
        from cosmos_framework.evaluation.tokenizer.visual import offline

        exported_names = set(offline.__all__)
        expected_public_names = {
            "evaluate_activitynet_framewise_psnr",
            "evaluate_coco_retrieval",
            "evaluate_imagenet_zeroshot",
            "evaluate_movirec_uniae",
            "evaluate_reconstruction",
            "evaluate_tokenbench",
            "load_uniae_model",
            "main",
            "parse_args",
        }
        dependency_names = {
            "Any",
            "Callable",
            "DataLoader",
            "Dataset",
            "F",
            "Literal",
            "Mapping",
            "Path",
            "ThreadPoolExecutor",
            "argparse",
            "as_completed",
            "dist",
            "hashlib",
            "json",
            "logging",
            "math",
            "np",
            "os",
            "sys",
            "time",
            "torch",
            "tqdm",
        }

        assert expected_public_names <= exported_names
        assert dependency_names.isdisjoint(exported_names)
        assert all(hasattr(offline, name) for name in expected_public_names)

    def test_convert_ema_state_to_model_state_maps_tokenizer_ema_buffer_names(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Tokenizer EMA buffer keys should map back to regular parameter names."""
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _FakeParam:
            def __init__(self, requires_grad: bool = True) -> None:
                self.requires_grad = requires_grad

        class _FakeModel:
            def named_parameters(self):
                return [
                    ("network.encoder.weight", _FakeParam()),
                    ("network.decoder.bias", _FakeParam()),
                    ("network.frozen.weight", _FakeParam(requires_grad=False)),
                ]

        warning_messages: list[str] = []
        monkeypatch.setattr(checkpoint_module.logging, "warning", lambda message: warning_messages.append(message))

        converted = checkpoint_module._convert_ema_state_to_model_state(
            _FakeModel(),
            {
                "network-encoder-weight": 1,
                "network-decoder-bias": 2,
                "network-frozen-weight": 3,
            },
        )

        assert converted == {
            "network.encoder.weight": 1,
            "network.decoder.bias": 2,
            "network.frozen.weight": 3,
        }
        assert warning_messages == []

    def test_load_model_disables_training_only_latent_denoising(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Reconstruction evaluation must not initialize latent-corruption training state."""
        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(precision="bfloat16")
                self.network = torch.nn.Linear(1, 1, bias=False)

        latent_denoising = SimpleNamespace(enabled=True)
        model_config = SimpleNamespace(config=SimpleNamespace(latent_denoising=latent_denoising))
        config = SimpleNamespace(model=model_config)
        instantiated_model = _TinyModel()

        monkeypatch.setattr(lazy_module.LazyConfig, "load", staticmethod(lambda _path: config))

        def _instantiate(received_model_config: object) -> _TinyModel:
            assert received_model_config is model_config
            assert latent_denoising.enabled is False
            return instantiated_model

        monkeypatch.setattr(lazy_config, "instantiate", _instantiate)
        monkeypatch.setattr(
            checkpoint_module,
            "load_torch_checkpoint",
            lambda *_args, **_kwargs: {"model": instantiated_model.state_dict()},
        )

        checkpoint_module.load_uniae_model(
            "fake_config.py",
            "checkpoint.pt",
            device=torch.device("cpu"),
        )

        assert latent_denoising.enabled is False
        assert instantiated_model.config.precision == "float32"
        assert instantiated_model.network.weight.dtype == torch.float32

    def test_load_model_uses_bfloat16_compute_without_rounding_parameters(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Mixed evaluation retains FP32 parameters and decoder output projection."""
        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyTransformer(torch.nn.Linear):
            def __init__(self) -> None:
                super().__init__(1, 1, bias=False)
                self.preserve_fp32_residual_stream: bool = False
                self.force_fp32_output_projection: bool = False

        class _TinyNetwork(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder: _TinyTransformer = _TinyTransformer()
                self.decoder: _TinyTransformer = _TinyTransformer()

        class _TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(precision="float32")
                self.network: _TinyNetwork = _TinyNetwork()

        model_config = SimpleNamespace(config=SimpleNamespace())
        config = SimpleNamespace(model=model_config)
        instantiated_model = _TinyModel()
        monkeypatch.setattr(lazy_module.LazyConfig, "load", staticmethod(lambda _path: config))
        monkeypatch.setattr(lazy_config, "instantiate", lambda _config: instantiated_model)
        monkeypatch.setattr(
            checkpoint_module,
            "load_torch_checkpoint",
            lambda *_args, **_kwargs: {"model": instantiated_model.state_dict()},
        )

        checkpoint_module.load_uniae_model(
            "fake_config.py",
            "checkpoint.pt",
            precision="bfloat16",
            device=torch.device("cpu"),
        )

        assert instantiated_model.config.precision == "bfloat16"
        assert instantiated_model.network.encoder.weight.dtype == torch.float32
        assert instantiated_model.network.decoder.weight.dtype == torch.float32
        assert instantiated_model.network.encoder.preserve_fp32_residual_stream is False
        assert instantiated_model.network.decoder.preserve_fp32_residual_stream is True
        assert instantiated_model.network.encoder.force_fp32_output_projection is False
        assert instantiated_model.network.decoder.force_fp32_output_projection is True

    def test_load_model_disables_video_adversary_before_loading_gan_dcp_ema(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Offline EMA evaluation must ignore the checkpointed training-only adversary."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyModel(torch.nn.Module):
            def __init__(self, weight: float) -> None:
                super().__init__()
                self.network = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    self.network.weight.fill_(weight)

        checkpoint_dir = tmp_path / "gan_dcp_with_ema"
        checkpoint_state = {
            "model": {
                "network.weight": torch.full((1, 1), 1.0),  # [1,1]
                "ema.network-weight": torch.full((1, 1), 9.0),  # [1,1]
                "video_adversary.discriminator.backbone.weight": torch.full((1, 1), 7.0),  # [1,1]
            }
        }
        save(checkpoint_state, checkpoint_id=str(checkpoint_dir), no_dist=True)

        latent_denoising = SimpleNamespace(enabled=True)
        video_adversarial = SimpleNamespace(enabled=True)
        model_config = SimpleNamespace(
            config=SimpleNamespace(
                latent_denoising=latent_denoising,
                video_adversarial=video_adversarial,
            )
        )
        config = SimpleNamespace(model=model_config)
        instantiated_model = _TinyModel(0.0)
        monkeypatch.setattr(lazy_module.LazyConfig, "load", staticmethod(lambda _path: config))

        def _instantiate(received_model_config: object) -> _TinyModel:
            assert received_model_config is model_config
            assert latent_denoising.enabled is False
            assert video_adversarial.enabled is False
            return instantiated_model

        monkeypatch.setattr(lazy_config, "instantiate", _instantiate)

        loaded_model, loaded_config = checkpoint_module.load_uniae_model(
            "fake_config.py",
            str(checkpoint_dir),
            use_ema=True,
            precision="float32",
            device=torch.device("cpu"),
        )

        torch.testing.assert_close(loaded_model.network.weight, torch.full((1, 1), 9.0))
        assert not hasattr(loaded_model, "video_adversary")
        assert loaded_config.model.config.video_adversarial.enabled is False
        assert loaded_model._offline_eval_weights_source == "ema"

    def test_load_model_rejects_missing_dcp_ema_when_requested(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An explicit EMA request must not silently evaluate regular DCP weights."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyModel(torch.nn.Module):
            def __init__(self, weight: float) -> None:
                super().__init__()
                self.network = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    self.network.weight.fill_(weight)

        saved_model = _TinyModel(7.0)
        checkpoint_dir = tmp_path / "dcp"
        save({"model": saved_model.state_dict()}, checkpoint_id=str(checkpoint_dir), no_dist=True)

        instantiated_model = _TinyModel(0.0)
        monkeypatch.setattr(
            lazy_module.LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: instantiated_model)

        with pytest.raises(ValueError, match="does not contain EMA state"):
            checkpoint_module.load_uniae_model(
                "fake_config.py",
                str(checkpoint_dir),
                use_ema=True,
                precision="float32",
                device=torch.device("cpu"),
            )

    def test_load_model_rejects_historical_legacy_rq_depth_mismatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Offline legacy evaluation must not silently use one of four persisted RQ stages."""
        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyResidualQuantizer(torch.nn.Module):
            def __init__(self, depth: int) -> None:
                super().__init__()
                self.codebooks = torch.nn.ModuleList([torch.nn.Linear(1, 1, bias=False) for _ in range(depth)])

        class _TinyRQModel(torch.nn.Module):
            def __init__(self, depth: int) -> None:
                super().__init__()
                self.network = torch.nn.Module()
                self.network.quantizer = _TinyResidualQuantizer(depth)

        saved_state = {"model": _TinyRQModel(depth=4).state_dict()}
        monkeypatch.setattr(
            lazy_module.LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="historical_rq")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: _TinyRQModel(depth=1))
        monkeypatch.setattr(checkpoint_module, "load_torch_checkpoint", lambda *_args, **_kwargs: saved_state)

        with pytest.raises(ValueError, match=r"instantiated model has 1 stage\(s\), but the checkpoint contains 4"):
            checkpoint_module.load_uniae_model(
                "fake_config.py",
                "historical_rq.pt",
                precision="float32",
                device=torch.device("cpu"),
            )

    def test_load_model_uses_dcp_model_state_ema_buffers(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Offline loader should map DCP model-state EMA buffers when requested."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyModel(torch.nn.Module):
            def __init__(self, weight: float) -> None:
                super().__init__()
                self.network = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    self.network.weight.fill_(weight)

        checkpoint_dir = tmp_path / "dcp_with_ema"
        checkpoint_state = {
            "model": {
                "network.weight": torch.full((1, 1), 1.0),  # [1,1]
                "ema.network-weight": torch.full((1, 1), 9.0),  # [1,1]
            }
        }
        save(checkpoint_state, checkpoint_id=str(checkpoint_dir), no_dist=True)

        instantiated_model = _TinyModel(0.0)
        monkeypatch.setattr(
            lazy_module.LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: instantiated_model)

        loaded_model, _config = checkpoint_module.load_uniae_model(
            "fake_config.py",
            str(checkpoint_dir),
            use_ema=True,
            precision="float32",
            device=torch.device("cpu"),
        )

        expected_weight = torch.full((1, 1), 9.0)  # [1,1]
        torch.testing.assert_close(loaded_model.network.weight, expected_weight)
        assert loaded_model._offline_eval_weights_source == "ema"

    def test_load_model_overlays_frozen_and_trainable_ema_onto_regular_dcp_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Explicit EMA entries must overlay both frozen and trainable model parameters."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = torch.nn.ModuleDict(
                    {
                        "frozen": torch.nn.Linear(1, 1, bias=False),
                        "trainable": torch.nn.Linear(1, 1, bias=False),
                    }
                )
                self.network["frozen"].requires_grad_(False)

        checkpoint_dir = tmp_path / "dcp_partial_ema"
        checkpoint_state = {
            "model": {
                "network.frozen.weight": torch.full((1, 1), 5.0),  # [1,1]
                "network.trainable.weight": torch.full((1, 1), 6.0),  # [1,1]
                "ema.network-frozen-weight": torch.full((1, 1), 8.0),  # [1,1]
                "ema.network-trainable-weight": torch.full((1, 1), 9.0),  # [1,1]
            }
        }
        save(checkpoint_state, checkpoint_id=str(checkpoint_dir), no_dist=True)

        instantiated_model = _TinyModel()
        monkeypatch.setattr(
            lazy_module.LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: instantiated_model)

        loaded_model, _config = checkpoint_module.load_uniae_model(
            "fake_config.py",
            str(checkpoint_dir),
            use_ema=True,
            precision="float32",
            device=torch.device("cpu"),
        )

        expected_frozen_weight = torch.full((1, 1), 8.0)  # [1,1]
        expected_trainable_weight = torch.full((1, 1), 9.0)  # [1,1]
        torch.testing.assert_close(loaded_model.network["frozen"].weight, expected_frozen_weight)
        torch.testing.assert_close(loaded_model.network["trainable"].weight, expected_trainable_weight)

    def test_load_model_uses_trainer_dcp_iteration_model_component_with_ema(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Offline loader should accept trainer-written DCP iteration directories."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyModel(torch.nn.Module):
            def __init__(self, weight: float) -> None:
                super().__init__()
                self.network = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    self.network.weight.fill_(weight)

        iteration_dir = tmp_path / "checkpoints" / "iter_000100000"
        model_component_dir = iteration_dir / "model"
        checkpoint_state = {
            "network.weight": torch.full((1, 1), 1.0),  # [1,1]
            "ema.network-weight": torch.full((1, 1), 9.0),  # [1,1]
        }
        save(checkpoint_state, checkpoint_id=str(model_component_dir), no_dist=True)

        instantiated_model = _TinyModel(0.0)
        monkeypatch.setattr(
            lazy_module.LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: instantiated_model)

        loaded_model, _config = checkpoint_module.load_uniae_model(
            "fake_config.py",
            str(iteration_dir),
            use_ema=True,
            precision="float32",
            device=torch.device("cpu"),
        )

        expected_weight = torch.full((1, 1), 9.0)  # [1,1]
        torch.testing.assert_close(loaded_model.network.weight, expected_weight)

    def test_load_model_reads_raw_model_dcp_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Offline loader should also accept raw model-state DCP directories."""
        from torch.distributed.checkpoint import save  # noqa: I001

        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyModel(torch.nn.Module):
            def __init__(self, weight: float) -> None:
                super().__init__()
                self.network = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    self.network.weight.fill_(weight)

        saved_model = _TinyModel(11.0)
        checkpoint_dir = tmp_path / "raw_model_dcp"
        save(saved_model.state_dict(), checkpoint_id=str(checkpoint_dir), no_dist=True)

        instantiated_model = _TinyModel(0.0)
        monkeypatch.setattr(
            lazy_module.LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: instantiated_model)

        loaded_model, _config = checkpoint_module.load_uniae_model(
            "fake_config.py",
            str(checkpoint_dir),
            precision="float32",
            device=torch.device("cpu"),
        )

        expected_weight = torch.full((1, 1), 11.0)  # [1,1]
        torch.testing.assert_close(loaded_model.network.weight, expected_weight)

    def test_load_model_routes_remote_dcp_checkpoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Offline eval should not route a remote trainer DCP URI through torch.load."""
        import cosmos_framework.configs.core as lazy_config
        import cosmos_framework.configs.core.lazy as lazy_module
        from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

        class _TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.network = torch.nn.Linear(1, 1, bias=False)

        instantiated_model = _TinyModel()
        calls: list[tuple[str, bool, str | None]] = []

        def _fake_load_dcp_model_checkpoint(
            model: torch.nn.Module,
            checkpoint_path: str,
            *,
            include_ema: bool,
            s3_credential: str | None,
        ) -> dict[str, object]:
            assert model is instantiated_model
            calls.append((checkpoint_path, include_ema, s3_credential))
            return {"model": {"network.weight": torch.full((1, 1), 19.0)}}  # [1,1]

        monkeypatch.setattr(
            lazy_module.LazyConfig,
            "load",
            staticmethod(lambda _path: SimpleNamespace(model="tiny")),
        )
        monkeypatch.setattr(lazy_config, "instantiate", lambda _cfg: instantiated_model)
        monkeypatch.setattr(
            checkpoint_module,
            "load_dcp_model_checkpoint",
            _fake_load_dcp_model_checkpoint,
        )

        loaded_model, _config = checkpoint_module.load_uniae_model(
            "fake_config.py",
            "s3://bucket/run/checkpoints/iter_000000100",
            use_ema=False,
            precision="float32",
            device=torch.device("cpu"),
            s3_credential="credentials/gcp.secret",
        )

        assert calls == [
            (
                "s3://bucket/run/checkpoints/iter_000000100/model",
                False,
                "credentials/gcp.secret",
            )
        ]
        torch.testing.assert_close(loaded_model.network.weight, torch.full((1, 1), 19.0))

    def test_parse_args_requires_tasks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The offline CLI should require explicit task selection."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            ["offline.py", "--config", "cfg.py", "--checkpoint", "ckpt.pt"],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_uses_task_selection_without_tokenbench_dataset_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The CLI should encode TokenBench dataset choice directly in the task name."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_imagenet_256",
                "rec_davis_720x1280",
                "rec_tokenbench_fps16_480p",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.tasks == ["rec_imagenet_256", "rec_davis_720x1280", "rec_tokenbench_fps16_480p"]
        assert args.video_runtime == "tokenbench_resolution"
        assert args.inference_backend == "auto"
        assert args.video_pad_frames == 1
        assert args.video_encode_chunk_size_before_padding == 158
        assert args.video_pixel_trim is True
        assert not hasattr(args, "tokenbench_dataset")
        assert not hasattr(args, "temporal_window")

    def test_parse_args_rejects_weight_source_flags_for_wan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Native tokenizer loaders must not accept UniAE-only checkpoint weight selection."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "rec_davis_720x1280",
                "--use_regular_weights",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_tokenbench_speed_adds_one_fixed_warmup_batch(self) -> None:
        """Speed-only max_batches should count measured batches, excluding one fixed warmup."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        assert evaluate_module.get_tokenbench_total_batches(16, speed_only=True) == 17
        assert evaluate_module.get_tokenbench_total_batches(16, speed_only=False) == 16
        assert evaluate_module.get_tokenbench_total_batches(None, speed_only=True) is None

    def test_tokenbench_speed_requires_one_distributed_rank(self) -> None:
        """One rank ensures the fixed warmup excludes exactly one global video."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        offline_cli.validate_tokenbench_speed_world_size(speed_only=True, world_size=1)
        offline_cli.validate_tokenbench_speed_world_size(speed_only=False, world_size=2)
        with pytest.raises(ValueError, match="requires exactly one GPU"):
            offline_cli.validate_tokenbench_speed_world_size(speed_only=True, world_size=2)

    def test_tokenizer_dataset_caches_share_one_configurable_root(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Dataset caches should derive stable subdirectories from one root."""
        from cosmos_framework.data.tokenizer.visual.cache import resolve_tokenizer_cache_dir

        monkeypatch.setenv("TOKENIZER_CACHE_DIR", str(tmp_path))

        assert resolve_tokenizer_cache_dir("imagenet", "/tmp/imagenet_val_cache") == str(tmp_path / "imagenet")
        assert resolve_tokenizer_cache_dir("coco", "/tmp/coco_retrieval_cache") == str(tmp_path / "coco")
        assert resolve_tokenizer_cache_dir("davis", "/tmp/davis_recon_cache") == str(tmp_path / "davis")
        assert resolve_tokenizer_cache_dir("tokenbench", "/tmp/tokenbench_cache") == str(tmp_path / "tokenbench")

    def test_parse_args_rejects_configurable_tokenbench_speed_warmup(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """TokenBench speed warmup should remain fixed rather than user-configurable."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--tokenbench_speed_warmup_batches",
                "2",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_accepts_dense_inference_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The offline CLI should expose dense runtime selection for reconstruction eval."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_imagenet_256",
                "--inference_backend",
                "dense_batched",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.inference_backend == "dense_batched"
        assert args.compile_dense_runtime is False
        assert args.dense_runtime_compile_fullgraph is False
        assert args.dense_runtime_compile_target == "all"

    def test_auto_inference_backend_selects_dense_batched_for_supported_uniae(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Automatic UniAE inference should select the faster parity-tested dense backend."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )
        from cosmos_framework.inference.optimization.tokenizer.dense_runtime import (
            DenseAutoencoderRuntime,
        )

        network = object()
        model = SimpleNamespace(network=network)
        monkeypatch.setattr(
            DenseAutoencoderRuntime,
            "get_autoencoder_incompatibility",
            staticmethod(lambda _autoencoder: None),
        )

        assert reconstruction_module.resolve_uniae_inference_backend(model, "auto") == "dense_batched"
        assert reconstruction_module.resolve_uniae_inference_backend(model, "sparse") == "sparse"

    @pytest.mark.parametrize(
        "reason",
        [
            "dual latent",
            "decoder KV cache",
        ],
    )
    def test_auto_inference_backend_falls_back_for_unsupported_uniae(
        self,
        reason: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Automatic UniAE inference should preserve unsupported checkpoints via sparse fallback."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )
        from cosmos_framework.inference.optimization.tokenizer.dense_runtime import (
            DenseAutoencoderRuntime,
        )

        warnings: list[str] = []
        monkeypatch.setattr(reconstruction_module.logging, "warning", warnings.append)
        monkeypatch.setattr(
            DenseAutoencoderRuntime,
            "get_autoencoder_incompatibility",
            staticmethod(lambda _autoencoder: reason),
        )

        assert (
            reconstruction_module.resolve_uniae_inference_backend(
                SimpleNamespace(network=object()),
                "auto",
            )
            == "sparse"
        )
        assert len(warnings) == 1
        assert reason in warnings[0]

    def test_dense_boundary_chunk_batch_size_uses_memory_aware_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only large-memory GPUs should receive the benchmarked larger batch cap."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        monkeypatch.delenv("TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE", raising=False)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _device: SimpleNamespace(total_memory=80 * 1024**3),
        )
        assert reconstruction_module._get_dense_boundary_chunk_batch_size(torch.device("cpu")) == 4
        assert reconstruction_module._get_dense_boundary_chunk_batch_size(torch.device("cuda")) == 4

        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _device: SimpleNamespace(total_memory=160 * 1024**3),
        )
        assert reconstruction_module._get_dense_boundary_chunk_batch_size(torch.device("cuda")) == 16

        monkeypatch.setenv("TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE", "3")
        assert reconstruction_module._get_dense_boundary_chunk_batch_size(torch.device("cuda")) == 3

    def test_parse_args_accepts_compiled_dense_runtime(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The offline CLI should expose compiled dense_batched runtime selection."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--inference_backend",
                "dense_batched",
                "--compile_dense_runtime",
                "--dense_runtime_compile_fullgraph",
                "--dense_runtime_compile_target",
                "encoder",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.inference_backend == "dense_batched"
        assert args.compile_dense_runtime is True
        assert args.dense_runtime_compile_fullgraph is True
        assert args.dense_runtime_compile_target == "encoder"

    def test_parse_args_rejects_compile_target_without_compile_runtime(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dense runtime compile target selection should require torch.compile to be enabled."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--inference_backend",
                "dense_batched",
                "--dense_runtime_compile_target",
                "encoder",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_compiled_dense_runtime_without_dense_batched(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Compiled dense runtime is only valid for the UniAE dense_batched backend."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--compile_dense_runtime",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_accepts_new_e160_runtime_ablation_preset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The offline CLI should accept cache-only and overlap-only ablation presets for e160."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "activitynet_framewise_psnr",
                "--video_runtime",
                "e160_d160_s160_c32",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.video_runtime == "e160_d160_s160_c32"

    def test_main_auto_backend_resolves_after_tokenbench_kv_cache_override(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A task preset that enables KV cache should make auto fall back after the override."""
        import cosmos_framework.data.tokenizer.visual.tokenbench as tokenizer_datasets
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        network = SimpleNamespace(
            num_sample_frames_batch_size=16,
            num_sample_frames_stride=16,
            inference_num_sample_frames_batch_size=16,
            inference_num_sample_frames_stride=16,
            inference_kv_cache_size=0,
        )
        model = SimpleNamespace(network=network)
        observed_cache_sizes: list[int] = []
        captured_eval_kwargs: dict[str, object] = {}

        def fake_resolve_backend(resolved_model: object, requested_backend: str) -> str:
            assert resolved_model is model
            assert requested_backend == "auto"
            resolved_network = getattr(resolved_model, "network")
            cache_size = int(getattr(resolved_network, "inference_kv_cache_size"))
            observed_cache_sizes.append(cache_size)
            return "sparse" if cache_size else "dense_batched"

        def fake_evaluate_tokenbench(**kwargs: object) -> dict[str, float | int]:
            captured_eval_kwargs.update(kwargs)
            assert network.inference_kv_cache_size == 32
            list(kwargs["dataloader"])  # type: ignore[call-overload]
            return _valid_tokenbench_result()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--video_runtime",
                "e160_d160_s160_c32",
                "--output_dir",
                str(tmp_path),
            ],
        )
        monkeypatch.setattr(offline_cli, "setup_environment", lambda user=None: None)
        monkeypatch.setattr(offline_cli, "init_distributed", lambda: (0, 1, False))
        _stub_evaluation_checkpoint_identity(monkeypatch, offline_cli)
        monkeypatch.setattr(offline_cli, "load_uniae_model", lambda **_kwargs: (model, None))
        monkeypatch.setattr(offline_cli, "create_eval_dataloaders", lambda **_kwargs: {})
        monkeypatch.setattr(offline_cli, "print_results", lambda _results: None)
        monkeypatch.setattr(offline_cli, "resolve_uniae_inference_backend", fake_resolve_backend)
        monkeypatch.setattr(offline_cli, "evaluate_tokenbench", fake_evaluate_tokenbench)

        class FakeTokenBenchDataloader:
            """Expose the finite protocol and input identity required by reportable evaluation."""

            dataset: tuple[object, ...] = (object(),)
            evaluation_dataset_identity: dict[str, object] = _test_dataset_identity()

            def __iter__(self) -> Iterator[dict[str, object]]:
                yield {
                    "__key__": ["tokenbench-1"],
                    "video_shape": torch.tensor([[16, 1, 1]], dtype=torch.int32),  # [B,3]
                }

        monkeypatch.setattr(
            tokenizer_datasets,
            "get_tokenbench_dataloader",
            lambda **_kwargs: FakeTokenBenchDataloader(),
        )

        offline_cli.main()

        assert observed_cache_sizes == [32]
        assert captured_eval_kwargs["inference_backend"] == "sparse"
        assert network.inference_kv_cache_size == 0
        saved_results = _read_only_eval_results(tmp_path)
        assert saved_results["inference_backend_requested"] == "auto"
        assert saved_results["inference_backend"] == "sparse"
        assert saved_results["inference_backend_by_task"] == {"rec_tokenbench_fps16_480p": "sparse"}

    def test_parse_args_rejects_legacy_tokenbench_runtime_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Dataset-specific runtime flags should remain unsupported."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "activitynet_framewise_psnr",
                "--tokenbench_runtime",
                "e160_d160",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_accepts_wan_without_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Wan offline eval should not require a tokenizer config file."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "rec_imagenet_256",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.recon_model == "wan2pt2"
        assert args.config is None
        assert args.tasks == ["rec_imagenet_256"]

    def test_parse_args_accepts_dc_ae_without_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """DC-AE offline eval should not require a tokenizer config file."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "dc_ae",
                "--checkpoint",
                "dcae.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.recon_model == "dc_ae"
        assert args.config is None
        assert args.tasks == ["rec_tokenbench_fps16_480p"]

    def test_parse_args_accepts_minimax_h3_with_pinned_revision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MiniMax H3 eval should accept a Hugging Face model ID without a UniAE config."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "minimax_h3",
                "--checkpoint",
                "MiniMaxAI/MiniMax-H3",
                "--h3_revision",
                "revision-under-test",
                "--tasks",
                "rec_tokenbench_fps16_480p",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.recon_model == "minimax_h3"
        assert args.config is None
        assert args.h3_revision == "revision-under-test"

    def test_parse_args_rejects_understanding_tasks_for_minimax_h3(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """H3 VisualVAE does not provide the shared text/image embeddings required by understanding tasks."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "minimax_h3",
                "--checkpoint",
                "MiniMaxAI/MiniMax-H3",
                "--tasks",
                "und_imagenet",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_explains_minimax_h3_backend_requirement(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """H3 backend validation should identify the one supported value."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "minimax_h3",
                "--checkpoint",
                "MiniMaxAI/MiniMax-H3",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--inference_backend",
                "dense_varlen",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

        error = capsys.readouterr().err
        assert "--inference_backend only selects the UniAE runtime" in error
        assert "minimax_h3 always uses H3's native dense implementation" in error

    def test_parse_args_accepts_dc_ae_model_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """DC-AE eval should allow explicit architecture selection."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "dc_ae",
                "--checkpoint",
                "dcae.pt",
                "--dc_ae_model_name",
                "dcae4x32x32_c64_t120_256p_fps_all_encoder_causal_decoder_chunk_causal_4_nogan_cosmos_pad_7_v0.2",
                "--tasks",
                "rec_tokenbench_fps16_480p",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.dcae_model_name == (
            "dcae4x32x32_c64_t120_256p_fps_all_encoder_causal_decoder_chunk_causal_4_nogan_cosmos_pad_7_v0.2"
        )

    def test_parse_args_rejects_understanding_tasks_for_dc_ae(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """DC-AE offline eval should reject non-reconstruction task families."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "dc_ae",
                "--checkpoint",
                "dcae.pt",
                "--tasks",
                "und_imagenet",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_movirec_for_dc_ae(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """DC-AE is not wired into the MoViRec JEDi probe path."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "dc_ae",
                "--checkpoint",
                "dcae.pt",
                "--tasks",
                "rec_movirec_fps15_256p",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_non_bfloat16_precision_for_dc_ae(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """DC-AE interface eval currently runs in bfloat16 only."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "dc_ae",
                "--checkpoint",
                "dcae.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--precision",
                "float32",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_video_padding_for_wan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Wan offline eval should reject UniAE-only video boundary padding flags."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--video_pad_frames",
                "4",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_compiled_dense_runtime_for_wan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Wan offline eval should reject UniAE-only dense compile flags."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--compile_dense_runtime",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_accepts_movirec_wan_first_operational_flags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MoViRec CLI should expose only production operational knobs."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "rec_movirec_fps15_256p",
                "--movirec_batch_size",
                "2",
                "--movirec_credential",
                "credentials/pdx_cosmos_benchmark.secret",
                "--movirec_verify_sha256",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.recon_model == "wan2pt2"
        assert args.tasks == ["rec_movirec_fps15_256p"]
        assert args.movirec_batch_size == 2
        assert args.movirec_s3_credential == "credentials/pdx_cosmos_benchmark.secret"
        assert args.movirec_verify_sha256 is True
        assert not hasattr(args, "movirec_local_dir")
        assert not hasattr(args, "movirec_cache_dir")
        assert not hasattr(args, "movirec_max_videos")
        assert not hasattr(args, "movirec_jedi_cache_dir")
        assert not hasattr(args, "movirec_jedi_config_path")
        assert not hasattr(args, "movirec_jedi_encoder_weights")
        assert not hasattr(args, "movirec_jedi_probe_weights")

    def test_parse_args_verifies_movirec_sha256_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Official MoViRec evaluation must verify cached benchmark and scorer bytes by default."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "rec_movirec_fps15_256p",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.movirec_verify_sha256 is True

    def test_parse_args_accepts_movirec_for_uniae(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MoViRec should support UniAE once the Wan parity path is established."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_movirec_fps15_256p",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.recon_model == "uniae"
        assert args.config == "cfg.py"
        assert args.checkpoint == "ckpt.pt"
        assert args.tasks == ["rec_movirec_fps15_256p"]

    def test_main_plumbs_movirec_operational_flags_to_wan(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The CLI should pass MoViRec operational flags through to the Wan evaluator."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        captured_kwargs: dict[str, object] = {}

        def fake_evaluate_movirec_wan2pt2(**kwargs: object) -> dict[str, object]:
            captured_kwargs.update(kwargs)
            return _valid_movirec_result()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "rec_movirec_fps15_256p",
                "--output_dir",
                str(tmp_path),
                "--movirec_s3_credential",
                "credentials/pdx_cosmos_benchmark.secret",
                "--movirec_verify_sha256",
            ],
        )
        monkeypatch.setattr(offline_cli, "setup_environment", lambda user=None: None)
        monkeypatch.setattr(offline_cli, "init_distributed", lambda: (0, 1, False))
        _stub_evaluation_checkpoint_identity(monkeypatch, offline_cli)
        monkeypatch.setattr(offline_cli, "load_wan2pt2_runner", lambda **_kwargs: object())
        monkeypatch.setattr(offline_cli, "create_eval_dataloaders", lambda **_kwargs: {})
        monkeypatch.setattr(offline_cli, "print_results", lambda _results: None)
        monkeypatch.setattr(offline_cli, "evaluate_movirec_wan2pt2", fake_evaluate_movirec_wan2pt2)

        offline_cli.main()

        assert str(captured_kwargs["cache_dir"]).endswith("/movirec")
        assert str(captured_kwargs["jedi_cache_dir"]).endswith("/movirec/jedi_vjepa_h16")
        assert captured_kwargs["s3_credential"] == "credentials/pdx_cosmos_benchmark.secret"
        assert captured_kwargs["verify_sha256"] is True
        assert "local_dir" not in captured_kwargs
        assert "max_videos" not in captured_kwargs
        assert "jedi_config_path" not in captured_kwargs
        assert "jedi_encoder_weights" not in captured_kwargs
        assert "jedi_probe_weights" not in captured_kwargs

    def test_main_plumbs_movirec_operational_flags_to_uniae_and_records_metadata(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """UniAE MoViRec should receive operational flags and write provenance metadata."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        captured_kwargs: dict[str, object] = {}

        def fake_evaluate_movirec_uniae(**kwargs: object) -> dict[str, object]:
            captured_kwargs.update(kwargs)
            return _valid_movirec_result()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_movirec_fps15_256p",
                "--output_dir",
                str(tmp_path),
                "--use_ema",
                "--precision",
                "float32",
                "--inference_backend",
                "dense_batched",
                "--movirec_s3_credential",
                "credentials/pdx_cosmos_benchmark.secret",
            ],
        )
        monkeypatch.setattr(offline_cli, "setup_environment", lambda user=None: None)
        monkeypatch.setattr(offline_cli, "init_distributed", lambda: (0, 1, False))
        _stub_evaluation_checkpoint_identity(monkeypatch, offline_cli)
        monkeypatch.setattr(offline_cli, "load_uniae_model", lambda **_kwargs: (object(), None))
        monkeypatch.setattr(offline_cli, "create_eval_dataloaders", lambda **_kwargs: {})
        monkeypatch.setattr(offline_cli, "print_results", lambda _results: None)
        monkeypatch.setattr(offline_cli, "capture_tokenbench_runtime_settings", lambda _model: None)
        monkeypatch.setattr(offline_cli, "get_tokenbench_runtime_settings", lambda _preset: None)
        monkeypatch.setattr(
            offline_cli,
            "maybe_apply_restorable_tokenbench_runtime_override",
            lambda **_kwargs: False,
        )
        monkeypatch.setattr(offline_cli, "apply_tokenbench_runtime_settings", lambda *_args: None)
        monkeypatch.setattr(offline_cli, "evaluate_movirec_uniae", fake_evaluate_movirec_uniae)

        offline_cli.main()

        assert captured_kwargs["inference_backend"] == "dense_batched"
        assert captured_kwargs["precision"] == "float32"
        assert captured_kwargs["s3_credential"] == "credentials/pdx_cosmos_benchmark.secret"
        assert captured_kwargs["pad_frames"] == 1
        assert captured_kwargs["encode_chunk_size_before_padding"] == 158
        assert captured_kwargs["pixel_trim"] is True
        assert "max_videos" not in captured_kwargs
        saved_results = _read_only_eval_results(tmp_path)
        assert saved_results["checkpoint_path"] == "ckpt.pt"
        assert saved_results["precision"] == "float32"
        assert saved_results["use_ema"] is True
        assert saved_results["video_runtime_preset"] == "tokenbench_resolution"
        assert saved_results["non_tokenbench_video_runtime_presets"] == {"rec_movirec_fps15_256p": "e160_d160"}
        assert saved_results["video_pad_frames"] == 1
        assert saved_results["video_encode_chunk_size_before_padding"] == 158
        assert saved_results["video_pixel_trim"] is True

    def test_main_activitynet_defaults_match_online_protocol(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Offline ActivityNet should differ from online validation only in sample count."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        captured_eval_kwargs: dict[str, object] = {}
        captured_load_kwargs: dict[str, object] = {}
        captured_runtime_presets: list[str] = []

        def fake_load_uniae_model(**kwargs: object) -> tuple[object, None]:
            captured_load_kwargs.update(kwargs)
            return object(), None

        def fake_get_runtime_settings(runtime_preset: str) -> dict[str, int]:
            captured_runtime_presets.append(runtime_preset)
            return {
                "encoder_batch_frames": 16,
                "decoder_window_frames": 16,
                "decoder_stride_frames": 16,
                "decoder_cache_frames": 0,
            }

        def fake_evaluate_activitynet(**kwargs: object) -> dict[str, object]:
            captured_eval_kwargs.update(kwargs)
            return _valid_activitynet_result(video_count=50, frame_count=400)

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "activitynet_framewise_psnr",
                "--output_dir",
                str(tmp_path),
            ],
        )
        monkeypatch.setattr(offline_cli, "setup_environment", lambda user=None: None)
        monkeypatch.setattr(offline_cli, "init_distributed", lambda: (0, 1, False))
        _stub_evaluation_checkpoint_identity(monkeypatch, offline_cli)
        monkeypatch.setattr(offline_cli, "load_uniae_model", fake_load_uniae_model)
        monkeypatch.setattr(offline_cli, "create_eval_dataloaders", lambda **_kwargs: {})
        monkeypatch.setattr(offline_cli, "print_results", lambda _results: None)
        monkeypatch.setattr(
            offline_cli,
            "capture_tokenbench_runtime_settings",
            lambda _model: {
                "encoder_batch_frames": 160,
                "decoder_window_frames": 160,
                "decoder_stride_frames": 160,
                "decoder_cache_frames": 0,
            },
        )
        monkeypatch.setattr(offline_cli, "get_tokenbench_runtime_settings", fake_get_runtime_settings)
        monkeypatch.setattr(
            offline_cli,
            "maybe_apply_restorable_tokenbench_runtime_override",
            lambda **_kwargs: True,
        )
        monkeypatch.setattr(offline_cli, "apply_tokenbench_runtime_settings", lambda *_args: None)
        monkeypatch.setattr(offline_cli, "evaluate_activitynet_framewise_psnr", fake_evaluate_activitynet)

        offline_cli.main()

        assert captured_load_kwargs["use_ema"] is True
        assert captured_runtime_presets == ["e16_d16"]
        assert captured_eval_kwargs["num_videos"] == 9999
        assert captured_eval_kwargs["inference_backend"] == "sparse"
        assert captured_load_kwargs["precision"] == "float32"
        assert captured_eval_kwargs["precision"] == "float32"
        assert captured_eval_kwargs["start_frame"] == 0
        assert captured_eval_kwargs["process_frames"] == 400
        assert captured_eval_kwargs["pad_frames"] == 1
        assert captured_eval_kwargs["encode_chunk_size_before_padding"] == 14
        assert captured_eval_kwargs["pixel_trim"] is True
        assert captured_eval_kwargs["compute_lpips_traces"] is True
        assert captured_eval_kwargs["manifest_key"] == "datasets/activitynet_online_400f_v1/manifest.json"
        assert str(captured_eval_kwargs["local_cache_dir"]).endswith("/activitynet_online_400f_v1")
        assert captured_eval_kwargs["preprocessed_input"] is True

        saved_results = _read_only_eval_results(tmp_path)
        assert saved_results["activitynet_protocol"] == "online_400f"
        assert saved_results["checkpoint_weights_requested"] == "ema"
        assert saved_results["checkpoint_weights_loaded"] == "ema"
        assert saved_results["parameter_precision"] == "float32"
        assert saved_results["decoder_residual_precision"] == "float32"
        assert saved_results["decoder_output_precision"] == "float32"
        assert "activitynet_compute_lpips" not in saved_results
        assert saved_results["activitynet_input"] == {
            "manifest_key": "datasets/activitynet_online_400f_v1/manifest.json",
            "preprocessed_input": True,
            "start_frame": 0,
            "process_frames": 400,
        }
        assert saved_results["activitynet_boundary_padding"] == {
            "pad_frames": 1,
            "encode_chunk_size_before_padding": 14,
            "pixel_trim": True,
        }
        assert saved_results["non_tokenbench_video_runtime_presets"] == {"activitynet_framewise_psnr": "e16_d16"}
        assert "video_encode_chunk_size_before_padding" not in saved_results

    def test_main_activitynet_preserves_explicit_legacy_long_protocol(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """The legacy ActivityNet diagnostic should retain its historical input and weight contract explicitly."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        captured_eval_kwargs: dict[str, object] = {}
        captured_runtime_presets: list[str] = []

        def fake_get_runtime_settings(runtime_preset: str) -> dict[str, int]:
            captured_runtime_presets.append(runtime_preset)
            return {
                "encoder_batch_frames": 160,
                "decoder_window_frames": 160,
                "decoder_stride_frames": 160,
                "decoder_cache_frames": 0,
            }

        def fake_evaluate_activitynet(**kwargs: object) -> dict[str, object]:
            captured_eval_kwargs.update(kwargs)
            return _valid_activitynet_result(video_count=50, frame_count=1000)

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "activitynet_framewise_psnr",
                "--activitynet_protocol",
                "long_1000f",
                "--use_regular_weights",
                "--output_dir",
                str(tmp_path),
            ],
        )
        monkeypatch.setattr(offline_cli, "setup_environment", lambda user=None: None)
        monkeypatch.setattr(offline_cli, "init_distributed", lambda: (0, 1, False))
        _stub_evaluation_checkpoint_identity(monkeypatch, offline_cli)
        monkeypatch.setattr(offline_cli, "load_uniae_model", lambda **_kwargs: (object(), None))
        monkeypatch.setattr(offline_cli, "create_eval_dataloaders", lambda **_kwargs: {})
        monkeypatch.setattr(offline_cli, "print_results", lambda _results: None)
        monkeypatch.setattr(
            offline_cli,
            "capture_tokenbench_runtime_settings",
            lambda _model: {
                "encoder_batch_frames": 16,
                "decoder_window_frames": 16,
                "decoder_stride_frames": 16,
                "decoder_cache_frames": 0,
            },
        )
        monkeypatch.setattr(offline_cli, "get_tokenbench_runtime_settings", fake_get_runtime_settings)
        monkeypatch.setattr(
            offline_cli,
            "maybe_apply_restorable_tokenbench_runtime_override",
            lambda **_kwargs: True,
        )
        monkeypatch.setattr(offline_cli, "apply_tokenbench_runtime_settings", lambda *_args: None)
        monkeypatch.setattr(offline_cli, "evaluate_activitynet_framewise_psnr", fake_evaluate_activitynet)

        offline_cli.main()

        assert captured_runtime_presets == ["e160_d160"]
        assert captured_eval_kwargs["start_frame"] == 100
        assert captured_eval_kwargs["process_frames"] == 1000
        assert captured_eval_kwargs["pad_frames"] == 1
        assert captured_eval_kwargs["encode_chunk_size_before_padding"] == 158
        assert captured_eval_kwargs["pixel_trim"] is True
        assert captured_eval_kwargs["compute_lpips_traces"] is True
        assert captured_eval_kwargs["manifest_key"] is None
        assert captured_eval_kwargs["local_cache_dir"] is None
        assert captured_eval_kwargs["preprocessed_input"] is False

        saved_results = _read_only_eval_results(tmp_path)
        assert saved_results["activitynet_protocol"] == "long_1000f"
        assert saved_results["checkpoint_weights_requested"] == "regular"
        assert saved_results["checkpoint_weights_loaded"] == "regular"
        assert "activitynet_compute_lpips" not in saved_results
        assert saved_results["activitynet_input"] == {
            "manifest_key": None,
            "preprocessed_input": False,
            "start_frame": 100,
            "process_frames": 1000,
        }
        assert saved_results["activitynet_boundary_padding"] == {
            "pad_frames": 1,
            "encode_chunk_size_before_padding": 158,
            "pixel_trim": True,
        }

    def test_main_runs_imagenet_zeroshot_without_storage_kwarg(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """ImageNet zero-shot CLI should match the evaluator call signature."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        captured_kwargs: dict[str, object] = {}
        fake_model = object()
        fake_dataloader = [{"__key__": ["image-a", "image-b"]}]

        def fake_evaluate_imagenet_zeroshot(
            *,
            model: object,
            dataloader: object,
            device: torch.device,
            max_batches: int | None,
            rank: int,
            world_size: int,
            precision: str,
        ) -> dict[str, float | int]:
            captured_kwargs.update(
                {
                    "model": model,
                    "dataloader": dataloader,
                    "device": device,
                    "max_batches": max_batches,
                    "rank": rank,
                    "world_size": world_size,
                    "precision": precision,
                }
            )
            list(dataloader)  # type: ignore[call-overload]
            return {
                "imagenet_top1_acc": 1.0,
                "imagenet_top5_acc": 5.0,
                "imagenet_samples": 2,
            }

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "und_imagenet",
                "--output_dir",
                str(tmp_path),
                "--max_batches",
                "2",
                "--precision",
                "float32",
                "--s3_credential",
                "credentials/gcp_training.secret",
            ],
        )
        monkeypatch.setattr(offline_cli, "setup_environment", lambda user=None: None)
        monkeypatch.setattr(offline_cli, "init_distributed", lambda: (0, 1, False))
        _stub_evaluation_checkpoint_identity(monkeypatch, offline_cli)
        monkeypatch.setattr(offline_cli, "load_uniae_model", lambda **_kwargs: (fake_model, None))
        monkeypatch.setattr(
            offline_cli,
            "create_eval_dataloaders",
            lambda **_kwargs: {"imagenet_zeroshot": fake_dataloader},
        )
        monkeypatch.setattr(offline_cli, "print_results", lambda _results: None)
        monkeypatch.setattr(offline_cli, "evaluate_imagenet_zeroshot", fake_evaluate_imagenet_zeroshot)

        offline_cli.main()

        assert captured_kwargs["model"] is fake_model
        tracked_dataloader = captured_kwargs["dataloader"]
        assert getattr(tracked_dataloader, "dataloader") is fake_dataloader
        assert captured_kwargs["max_batches"] == 2
        assert captured_kwargs["rank"] == 0
        assert captured_kwargs["world_size"] == 1
        assert captured_kwargs["precision"] == "float32"
        saved_results = _read_only_eval_results(tmp_path)
        assert saved_results["imagenet_top1_acc"] == 1.0
        assert saved_results["completion"]["status"] == "partial"
        assert saved_results["gpu_type"] == "NVIDIA Test GPU"
        assert saved_results["evaluation_request"]["runtime"] == {
            "gpu_type": saved_results["gpu_type"],
            "world_size": saved_results["gpu_count"],
            "tf32_enabled": saved_results["tf32_enabled"],
        }

    def test_main_namespaces_imagenet_reconstruction_results(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Saved ImageNet reconstruction keys should carry their task namespace."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        fake_model = object()

        class FakeImageNetDataloader(list[dict[str, object]]):
            """Expose the finite ImageNet protocol and immutable input identity."""

            dataset: tuple[object, ...] = (object(), object())
            evaluation_dataset_identity: dict[str, object] = _test_dataset_identity()

        fake_dataloader = FakeImageNetDataloader([{"__key__": ["image-a", "image-b"]}])
        fid_weights_path = tmp_path / "fid-weights.pt"
        fid_weights_path.write_bytes(b"test-fid-weights")
        monkeypatch.setenv("TOKENIZER_FID_WEIGHTS_PATH", str(fid_weights_path))
        monkeypatch.setattr(offline_cli, "IMAGENET_VAL_SAMPLE_COUNT", 2)

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_imagenet_256",
                "--output_dir",
                str(tmp_path),
            ],
        )
        monkeypatch.setattr(offline_cli, "setup_environment", lambda user=None: None)
        monkeypatch.setattr(offline_cli, "init_distributed", lambda: (0, 1, False))
        _stub_evaluation_checkpoint_identity(monkeypatch, offline_cli)
        monkeypatch.setattr(offline_cli, "load_uniae_model", lambda **_kwargs: (fake_model, None))
        monkeypatch.setattr(
            offline_cli,
            "create_eval_dataloaders",
            lambda **_kwargs: {"imagenet_rec": fake_dataloader},
        )
        monkeypatch.setattr(offline_cli, "print_results", lambda _results: None)

        def fake_evaluate_reconstruction(**kwargs: object) -> dict[str, float | int]:
            list(kwargs["dataloader"])  # type: ignore[call-overload]
            return {
                "psnr_vae": 30.0,
                "ssim_vae": 0.9,
                "lpips_vae": 0.1,
                "fid_vae": 4.0,
                "reconstruction_samples": 2,
            }

        monkeypatch.setattr(offline_cli, "evaluate_reconstruction", fake_evaluate_reconstruction)

        offline_cli.main()

        saved_results = _read_only_eval_results(tmp_path)
        assert saved_results["imagenet_256_psnr_vae"] == pytest.approx(30.0)
        assert saved_results["imagenet_256_ssim_vae"] == pytest.approx(0.9)
        assert saved_results["imagenet_256_reconstruction_samples"] == pytest.approx(2.0)
        assert "psnr_vae" not in saved_results

    def test_main_namespaces_wan_imagenet_reconstruction_results(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """ImageNet reconstruction metrics should use the task-prefixed publication contract."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        fid_weights_path = tmp_path / "fid-weights.pt"
        fid_weights_path.write_bytes(b"test-fid-weights")
        monkeypatch.setenv("TOKENIZER_FID_WEIGHTS_PATH", str(fid_weights_path))
        monkeypatch.setattr(offline_cli, "IMAGENET_VAL_SAMPLE_COUNT", 4)

        class FakeImageNetDataloader(list[dict[str, object]]):
            """Expose the finite ImageNet protocol and immutable input identity."""

            dataset: tuple[object, ...] = (object(), object(), object(), object())
            evaluation_dataset_identity: dict[str, object] = _test_dataset_identity()

        fake_dataloader = FakeImageNetDataloader([{"__key__": ["image-a", "image-b", "image-c", "image-d"]}])

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "rec_imagenet_256",
                "--output_dir",
                str(tmp_path),
            ],
        )
        monkeypatch.setattr(offline_cli, "setup_environment", lambda user=None: None)
        monkeypatch.setattr(offline_cli, "init_distributed", lambda: (0, 1, False))
        _stub_evaluation_checkpoint_identity(monkeypatch, offline_cli)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "Fake GPU")
        monkeypatch.setattr(offline_cli, "load_wan2pt2_runner", lambda **_kwargs: object())
        monkeypatch.setattr(
            offline_cli,
            "create_eval_dataloaders",
            lambda **_kwargs: {"imagenet_rec": fake_dataloader},
        )
        monkeypatch.setattr(offline_cli, "print_results", lambda _results: None)

        def fake_evaluate_reconstruction_wan(**kwargs: object) -> dict[str, float | int]:
            list(kwargs["dataloader"])  # type: ignore[call-overload]
            return {
                "psnr_vae": 31.25,
                "ssim_vae": 0.9,
                "lpips_vae": 0.1,
                "fid_vae": 4.0,
                "reconstruction_samples": 4,
            }

        monkeypatch.setattr(offline_cli, "evaluate_reconstruction_wan2pt2", fake_evaluate_reconstruction_wan)

        offline_cli.main()

        saved_results = _read_only_eval_results(tmp_path, checkpoint_stem="wan", recon_model="wan2pt2")
        assert saved_results["imagenet_256_psnr_vae"] == pytest.approx(31.25)
        assert saved_results["imagenet_256_ssim_vae"] == pytest.approx(0.9)
        assert saved_results["imagenet_256_lpips_vae"] == pytest.approx(0.1)
        assert saved_results["imagenet_256_reconstruction_samples"] == 4
        assert "psnr_vae" not in saved_results

    def test_parse_args_rejects_understanding_tasks_for_wan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Wan offline eval should reject unsupported understanding tasks at parse time."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--recon_model",
                "wan2pt2",
                "--checkpoint",
                "wan.pt",
                "--tasks",
                "und_imagenet",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_accepts_offline_davis_480p_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The offline CLI must retain the Cosmos Benchmark DAVIS 480p task."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_davis_480x864",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.tasks == ["rec_davis_480x864"]

    def test_parse_args_rejects_legacy_generic_boundary_padding_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Legacy generic boundary padding flag should remain unsupported."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--pad_frames",
                "4",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_legacy_tokenbench_padding_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dataset-specific TokenBench padding flags should remain unsupported."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--tokenbench_pad_frames",
                "4",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_accepts_video_boundary_padding(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """UniAE video reconstruction should accept explicit generic boundary padding."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--video_runtime",
                "e160_d160",
                "--video_pad_frames",
                "8",
                "--video_encode_chunk_size_before_padding",
                "144",
                "--no_video_pixel_trim",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.video_pad_frames == 8
        assert args.video_encode_chunk_size_before_padding == 144
        assert args.video_pixel_trim is False

    def test_parse_args_accepts_pixel_trim_video_boundary_padding_below_patch_size(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pixel-trim video padding may use sub-patch frame padding when chunks stay patch-aligned."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--video_runtime",
                "e160_d160",
                "--video_pad_frames",
                "1",
                "--video_encode_chunk_size_before_padding",
                "158",
                "--video_pixel_trim",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.video_pad_frames == 1
        assert args.video_encode_chunk_size_before_padding == 158
        assert args.video_pixel_trim is True

    def test_parse_args_accepts_e16_video_boundary_padding(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Boundary-padded chunks should match the selected e16 encoder runtime."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--video_runtime",
                "e16_d16",
                "--video_pad_frames",
                "1",
                "--video_encode_chunk_size_before_padding",
                "14",
                "--video_pixel_trim",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.video_runtime == "e16_d16"
        assert args.video_pad_frames == 1
        assert args.video_encode_chunk_size_before_padding == 14

    def test_parse_args_uses_e96_video_boundary_padding_defaults(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The e96 runtime should default to the chunk94 + pad1 boundary contract."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_240p",
                "--video_runtime",
                "e96_d96",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.video_runtime == "e96_d96"
        assert args.video_pad_frames == 1
        assert args.video_encode_chunk_size_before_padding == 94
        assert args.video_pixel_trim is True

    def test_parse_args_rejects_video_runtime_boundary_window_mismatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Boundary-padded encoder windows should not silently disagree with the runtime preset."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--video_runtime",
                "e160_d160",
                "--video_pad_frames",
                "1",
                "--video_encode_chunk_size_before_padding",
                "14",
                "--video_pixel_trim",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_latent_trim_video_boundary_padding_not_divisible_by_four(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Latent-trim video padding should stay aligned to patch_time=4."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--video_pad_frames",
                "2",
                "--video_encode_chunk_size_before_padding",
                "156",
                "--no_video_pixel_trim",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_pixel_trim_video_boundary_padding_with_misaligned_chunk(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pixel-trim video padding still requires encoder chunks to align to patch_time=4."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--video_pad_frames",
                "1",
                "--video_encode_chunk_size_before_padding",
                "152",
                "--video_pixel_trim",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_defaults_activitynet_online_protocol(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The S3/S4-compatible online input protocol should remain the default."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "activitynet_framewise_psnr",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.activitynet_save_videos is False
        assert args.activitynet_artifact_video_limit == 2
        assert args.activitynet_protocol == "online_400f"

    def test_parse_args_can_select_legacy_long_activitynet_protocol(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The historical 1,000-frame source-video diagnostic should remain available explicitly."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "activitynet_framewise_psnr",
                "--activitynet_protocol",
                "long_1000f",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.activitynet_protocol == "long_1000f"

    def test_parse_args_accepts_activitynet_save_videos(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """ActivityNet frame-wise PSNR should optionally save original/reconstruction MP4s."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "activitynet_framewise_psnr",
                "--activitynet_save_videos",
                "--activitynet_artifact_video_limit",
                "1",
            ],
        )

        args = evaluate_module.parse_args()

        assert args.activitynet_save_videos is True
        assert args.activitynet_artifact_video_limit == 1

    def test_parse_args_rejects_legacy_group_flags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Legacy grouped flags should no longer be accepted."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_imagenet_256",
                "--reconstruction",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_parse_args_rejects_legacy_tokenbench_dataset_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """TokenBench dataset selection should be encoded in the task, not a separate flag."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "offline.py",
                "--config",
                "cfg.py",
                "--checkpoint",
                "ckpt.pt",
                "--tasks",
                "rec_tokenbench_fps16_480p",
                "--tokenbench_dataset",
                "tokenbench-v1-fps-16-480p",
            ],
        )

        with pytest.raises(SystemExit):
            evaluate_module.parse_args()

    def test_normalize_requested_tasks_preserves_order_and_deduplicates(self) -> None:
        """Duplicate tasks should collapse without changing the first-seen order."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import normalize_requested_tasks

        normalized_tasks = normalize_requested_tasks(
            ["rec_tokenbench_fps16_480p", "rec_imagenet_256", "rec_tokenbench_fps16_480p", "und_imagenet"]
        )

        assert normalized_tasks == ["rec_tokenbench_fps16_480p", "rec_imagenet_256", "und_imagenet"]

    def test_get_eval_results_filename_includes_evaluation_identity(self) -> None:
        """Protocol-distinct runs should resolve to collision-resistant filenames."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import get_eval_results_filename

        assert (
            get_eval_results_filename(
                "checkpoints/iter_000123.pt",
                recon_model="uniae",
                evaluation_id="0123456789abcdef",
            )
            == "eval_results_iter_000123_uniae_0123456789abcdef.json"
        )
        assert (
            get_eval_results_filename(
                "checkpoints/iter_000123.pt",
                recon_model="wan2pt2",
                evaluation_id="fedcba9876543210",
            )
            == "eval_results_iter_000123_wan2pt2_fedcba9876543210.json"
        )

        with pytest.raises(ValueError, match="16 lowercase hexadecimal"):
            get_eval_results_filename(
                "checkpoints/iter_000123.pt",
                recon_model="uniae",
                evaluation_id="../unsafe",
            )

    def test_evaluation_request_identity_tracks_protocol_config_source_and_checkpoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Every material evaluation input should contribute to the published run identity."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        config_path = tmp_path / "config.py"
        config_path.write_text("VALUE = 1\n", encoding="utf-8")
        checkpoint_path = tmp_path / "checkpoint.pt"
        checkpoint_path.write_bytes(b"checkpoint-v1")
        fid_weights_path = tmp_path / "fid-weights.pt"
        fid_weights_path.write_bytes(b"fid-weights-v1")
        monkeypatch.setenv("TOKENIZER_FID_WEIGHTS_PATH", str(fid_weights_path))
        source_identity = {
            "git_commit": "a" * 40,
            "git_commit_source": "environment",
            "repository_head": "a" * 40,
            "worktree_state": "dirty",
            "worktree_dirty": True,
            "tracked_diff_sha256": "b" * 64,
        }
        monkeypatch.setattr(offline_cli, "_resolve_evaluation_source_identity", lambda: source_identity)
        args = SimpleNamespace(
            config=str(config_path),
            checkpoint=str(checkpoint_path),
            checkpoint_source=None,
            s3_credential="unused.secret",
            tasks=["rec_imagenet_256"],
            output_dir=str(tmp_path),
            user="test-user",
            precision="bfloat16",
        )
        provenance = offline_cli._capture_evaluation_provenance(args)
        runtime = {"gpu_type": "NVIDIA GB200", "world_size": 8, "tf32_enabled": True}

        evaluation_id, request = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_imagenet_256"],
            provenance=provenance,
            runtime=runtime,
        )
        repeated_id, repeated_request = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_imagenet_256"],
            provenance=provenance,
            runtime=runtime,
        )
        changed_task_id, _ = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_davis_720x1280"],
            provenance=provenance,
            runtime=runtime,
        )
        changed_runtime_id, _ = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_imagenet_256"],
            provenance=provenance,
            runtime={**runtime, "world_size": 4},
        )

        assert evaluation_id == repeated_id
        assert request == repeated_request
        assert changed_task_id != evaluation_id
        assert changed_runtime_id != evaluation_id
        assert len(evaluation_id) == 16
        assert request["tasks"] == ["rec_imagenet_256"]
        assert request["source_git_commit"] == "a" * 40
        assert request["source"]["worktree_dirty"] is True
        assert request["runtime"] == runtime
        assert request["config"]["sha256"] == offline_cli.hashlib.sha256(b"VALUE = 1\n").hexdigest()
        assert request["fid_weights"] == {
            "resolved_path": str(fid_weights_path.resolve()),
            "size": len(b"fid-weights-v1"),
            "sha256": offline_cli.hashlib.sha256(b"fid-weights-v1").hexdigest(),
        }
        assert request["checkpoint_identity"]["kind"] == "local_file"
        assert request["checkpoint_identity"]["sha256"] == offline_cli.hashlib.sha256(b"checkpoint-v1").hexdigest()

        checkpoint_path.write_bytes(b"checkpoint-v2")
        with pytest.raises(RuntimeError, match="checkpoint_identity"):
            offline_cli._verify_evaluation_provenance_unchanged(args, provenance, include_checkpoint=True)

    def test_wan_evaluation_request_identity_records_effective_backend_and_ignores_ema(self) -> None:
        """Wan identity must describe native execution without UniAE-only no-op arguments."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        args = SimpleNamespace(
            recon_model="wan2pt2",
            inference_backend="sparse",
            use_ema=True,
            precision="bfloat16",
        )
        provenance = {
            "source": {"git_commit": "a" * 40, "worktree_state": "clean"},
            "config": None,
            "fid_weights": None,
            "checkpoint_recorded_path": "s3://bucket/wan.pt",
            "checkpoint_loaded_path": "/cache/wan.pt",
            "checkpoint_identity": {"kind": "local_file", "sha256": "b" * 64},
        }
        runtime = {"gpu_type": "NVIDIA GB200", "world_size": 4, "tf32_enabled": False}

        evaluation_id, request = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_davis_720x1280"],
            provenance=provenance,
            runtime=runtime,
        )
        args.use_ema = False
        alternate_ema_id, alternate_ema_request = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_davis_720x1280"],
            provenance=provenance,
            runtime=runtime,
        )

        protocol_arguments = request["protocol_arguments"]
        assert isinstance(protocol_arguments, dict)
        assert request["schema_version"] == 5
        assert protocol_arguments["inference_backend"] == "wan_native_dense"
        assert "use_ema" not in protocol_arguments
        assert alternate_ema_id == evaluation_id
        assert alternate_ema_request == request

    def test_semantic_evaluation_request_identity_binds_bytes_not_cache_path(self) -> None:
        """Equivalent pinned dependencies remain one protocol across machine-local cache roots."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        args = SimpleNamespace(tasks=["und_imagenet"], recon_model="uniae")
        dependency = _semantic_dependency_identity()
        provenance: dict[str, object] = {
            "config": None,
            "source": {"git_commit": "a" * 40},
            "fid_weights": None,
            "checkpoint_recorded_path": "checkpoint.pt",
            "checkpoint_loaded_path": "checkpoint.pt",
            "checkpoint_identity": {"kind": "test", "identity_sha256": "b" * 64},
            "semantic_dependency_identities": {"siglip2": dependency},
            "semantic_text_encoder_state": {
                "sha256": _semantic_text_encoder_state_sha256(),
                "sha256_by_rank": [_semantic_text_encoder_state_sha256()],
            },
        }
        runtime = {"gpu_type": "NVIDIA GB200", "world_size": 1, "tf32_enabled": True}

        evaluation_id, request = offline_cli._build_evaluation_request_identity(
            args,
            ["und_imagenet"],
            provenance=provenance,
            runtime=runtime,
        )
        alternate_path_id, alternate_path_request = offline_cli._build_evaluation_request_identity(
            args,
            ["und_imagenet"],
            provenance={
                **provenance,
                "semantic_dependency_identities": {
                    "siglip2": {**dependency, "snapshot_path": "/another/cache/siglip2"}
                },
            },
            runtime=runtime,
        )
        changed_dependency_id, _ = offline_cli._build_evaluation_request_identity(
            args,
            ["und_imagenet"],
            provenance={
                **provenance,
                "semantic_dependency_identities": {"siglip2": {**dependency, "tree_sha256": "c" * 64}},
            },
            runtime=runtime,
        )
        changed_encoder_state_id, _ = offline_cli._build_evaluation_request_identity(
            args,
            ["und_imagenet"],
            provenance={
                **provenance,
                "semantic_text_encoder_state": {
                    "sha256": "d" * 64,
                    "sha256_by_rank": ["d" * 64],
                },
            },
            runtime=runtime,
        )

        semantic_request_identities = request["semantic_dependency_identities"]
        assert isinstance(semantic_request_identities, dict)
        siglip2_request_identity = semantic_request_identities["siglip2"]
        assert isinstance(siglip2_request_identity, dict)
        assert alternate_path_id == evaluation_id
        assert alternate_path_request == request
        assert "snapshot_path" not in siglip2_request_identity
        assert changed_dependency_id != evaluation_id
        assert changed_encoder_state_id != evaluation_id

    @pytest.mark.parametrize("checkpoint", ["/missing/checkpoint.pt", "s3://bucket/missing.pt"])
    def test_evaluation_checkpoint_identity_fails_closed_for_unresolved_paths(
        self,
        monkeypatch: pytest.MonkeyPatch,
        checkpoint: str,
    ) -> None:
        """Local and S3 checkpoints must resolve immutably before an evaluation can be reportable."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        def fail_identity_resolution(*_args: object, **_kwargs: object) -> dict[str, object]:
            raise FileNotFoundError(checkpoint)

        monkeypatch.setattr(offline_cli, "resolve_checkpoint_identity", fail_identity_resolution)
        args = SimpleNamespace(
            checkpoint=checkpoint,
            recon_model="uniae",
            s3_credential=None,
        )

        with pytest.raises(RuntimeError, match="refusing to produce a reportable evaluation artifact"):
            offline_cli._summarize_evaluation_checkpoint_identity(args)

    def test_evaluation_checkpoint_identity_allows_pinned_minimax_repository(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The recognized H3 repository is immutable when its exact commit and component are recorded."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        def fail_filesystem_identity(*_args: object, **_kwargs: object) -> dict[str, object]:
            raise FileNotFoundError("non-filesystem model ID")

        monkeypatch.setattr(offline_cli, "resolve_checkpoint_identity", fail_filesystem_identity)
        args = SimpleNamespace(
            checkpoint=offline_cli.MINIMAX_H3_MODEL_ID,
            recon_model="minimax_h3",
            s3_credential=None,
            h3_revision=offline_cli.MINIMAX_H3_DEFAULT_REVISION,
            h3_vae_subfolder=offline_cli.MINIMAX_H3_DEFAULT_VAE_SUBFOLDER,
        )

        identity = offline_cli._summarize_evaluation_checkpoint_identity(args)

        assert identity["kind"] == "huggingface_repository"
        assert identity["model_id"] == offline_cli.MINIMAX_H3_MODEL_ID
        assert identity["revision"] == offline_cli.MINIMAX_H3_DEFAULT_REVISION
        assert identity["subfolder"] == offline_cli.MINIMAX_H3_DEFAULT_VAE_SUBFOLDER
        assert len(identity["identity_sha256"]) == 64

    @pytest.mark.parametrize(
        ("checkpoint", "revision", "match"),
        [
            ("OtherOrg/OtherModel", "a" * 40, "refusing to produce a reportable evaluation artifact"),
            ("MiniMaxAI/MiniMax-H3", "main", "full immutable Git commit"),
        ],
    )
    def test_evaluation_checkpoint_identity_rejects_unrecognized_or_unpinned_model_ids(
        self,
        monkeypatch: pytest.MonkeyPatch,
        checkpoint: str,
        revision: str,
        match: str,
    ) -> None:
        """A remote model name is not an immutable checkpoint identity without an explicit allowlist and commit."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        def fail_filesystem_identity(*_args: object, **_kwargs: object) -> dict[str, object]:
            raise FileNotFoundError("non-filesystem model ID")

        monkeypatch.setattr(offline_cli, "resolve_checkpoint_identity", fail_filesystem_identity)
        args = SimpleNamespace(
            checkpoint=checkpoint,
            recon_model="minimax_h3",
            s3_credential=None,
            h3_revision=revision,
            h3_vae_subfolder=offline_cli.MINIMAX_H3_DEFAULT_VAE_SUBFOLDER,
        )

        with pytest.raises(RuntimeError, match=match):
            offline_cli._summarize_evaluation_checkpoint_identity(args)

    def test_checkpoint_identity_uses_boto_default_credentials_when_unspecified(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Identity resolution should share boto's ambient credential behavior instead of opening ``None``."""
        from cosmos_framework.checkpoint import tokenizer_uniae as checkpoint_identity

        sentinel_client = object()
        captured: dict[str, object] = {}

        def fake_boto_client(service_name: str, **kwargs: object) -> object:
            captured.update({"service_name": service_name, "kwargs": kwargs})
            return sentinel_client

        monkeypatch.setattr(checkpoint_identity.boto3, "client", fake_boto_client)

        assert checkpoint_identity.make_s3_client(None) is sentinel_client
        assert captured == {"service_name": "s3", "kwargs": {}}

    def test_evaluation_request_identity_tracks_and_verifies_fid_weights(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """FID result identity must bind the exact resolved Inception weight bytes."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        weights_path = tmp_path / "fid-weights.pt"
        weights_path.write_bytes(b"fid-weights-v1")
        monkeypatch.setenv("TOKENIZER_FID_WEIGHTS_PATH", str(weights_path))
        monkeypatch.setattr(
            offline_cli,
            "_resolve_evaluation_source_identity",
            lambda: {"git_commit": "a" * 40, "worktree_state": "clean"},
        )
        monkeypatch.setattr(
            offline_cli,
            "_summarize_evaluation_checkpoint_identity",
            lambda *_args: {"kind": "test", "sha256": "b" * 64},
        )
        args = SimpleNamespace(
            config=None,
            checkpoint="checkpoint.pt",
            checkpoint_source=None,
            s3_credential="unused.secret",
            tasks=["rec_imagenet_256"],
            output_dir=str(tmp_path),
            user="test-user",
            precision="bfloat16",
        )
        runtime = {"gpu_type": "NVIDIA H200", "world_size": 1, "tf32_enabled": False}

        provenance_v1 = offline_cli._capture_evaluation_provenance(args)
        evaluation_id_v1, _ = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_imagenet_256"],
            provenance=provenance_v1,
            runtime=runtime,
        )
        alternate_weights_path = tmp_path / "alternate-fid-weights.pt"
        alternate_weights_path.write_bytes(b"fid-weights-v1")
        monkeypatch.setenv("TOKENIZER_FID_WEIGHTS_PATH", str(alternate_weights_path))
        alternate_path_provenance = offline_cli._capture_evaluation_provenance(args)
        alternate_path_evaluation_id, _ = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_imagenet_256"],
            provenance=alternate_path_provenance,
            runtime=runtime,
        )
        monkeypatch.setenv("TOKENIZER_FID_WEIGHTS_PATH", str(weights_path))
        weights_path.write_bytes(b"fid-weights-v2")
        provenance_v2 = offline_cli._capture_evaluation_provenance(args)
        evaluation_id_v2, _ = offline_cli._build_evaluation_request_identity(
            args,
            ["rec_imagenet_256"],
            provenance=provenance_v2,
            runtime=runtime,
        )

        assert alternate_path_evaluation_id != evaluation_id_v1
        assert evaluation_id_v2 != evaluation_id_v1
        with pytest.raises(RuntimeError, match="fid_weights"):
            offline_cli._verify_evaluation_provenance_unchanged(args, provenance_v1, include_checkpoint=False)

    def test_distributed_fid_provenance_rejects_rank_local_weight_mismatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Every rank must resolve the same FID weights path and content hash."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        weights_path = tmp_path / "fid-weights.pt"
        weights_path.write_bytes(b"fid-weights-v1")
        monkeypatch.setenv("TOKENIZER_FID_WEIGHTS_PATH", str(weights_path))
        args = SimpleNamespace(tasks=["rec_imagenet_256"])
        monkeypatch.setattr(offline_cli.dist, "get_world_size", lambda: 2)

        def fake_all_gather_object(gathered: list[object], local_payload: object) -> None:
            assert isinstance(local_payload, dict)
            gathered[:] = [
                local_payload,
                {
                    "rank": 1,
                    "identity": {
                        "resolved_path": "/rank-1/fid-weights.pt",
                        "size": len(b"different-fid-weights"),
                        "sha256": offline_cli.hashlib.sha256(b"different-fid-weights").hexdigest(),
                    },
                },
            ]

        monkeypatch.setattr(offline_cli.dist, "all_gather_object", fake_all_gather_object)

        with pytest.raises(RuntimeError, match="different FID weights paths or bytes"):
            offline_cli._coordinated_resolve_evaluation_fid_weights_identity(
                args,
                rank=0,
                is_distributed=True,
            )

    def test_fid_provenance_requires_existing_local_weights(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """FID tasks must not defer an unidentified weight download until evaluation."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        monkeypatch.setenv("TOKENIZER_FID_WEIGHTS_PATH", str(tmp_path / "missing.pt"))

        with pytest.raises(FileNotFoundError, match="does not resolve to an existing file"):
            offline_cli._resolve_evaluation_fid_weights_identity(["rec_imagenet_256"])

    def test_evaluation_source_identity_hashes_dirty_tracked_and_untracked_source(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A dirty worktree must never be represented by its clean commit alone."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        untracked_relative_path = Path("projects/cosmos3/tokenizer/uniae/new_source.py")
        untracked_path = tmp_path / untracked_relative_path
        untracked_path.parent.mkdir(parents=True)
        untracked_path.write_text("VALUE = 2\n", encoding="utf-8")
        tracked_diff = b"tracked source diff"

        def fake_run(command: list[str], **_kwargs: object) -> SimpleNamespace:
            if command[1:3] == ["rev-parse", "HEAD"]:
                return SimpleNamespace(stdout="c" * 40 + "\n")
            if command[1:3] == ["diff", "--binary"]:
                return SimpleNamespace(stdout=tracked_diff)
            if command[1:3] == ["ls-files", "--others"]:
                return SimpleNamespace(stdout=os.fsencode(untracked_relative_path) + b"\0")
            raise AssertionError(command)

        monkeypatch.delenv("TOKENIZER_SOURCE_GIT_COMMIT", raising=False)
        monkeypatch.setattr(offline_cli, "resolve_repo_root", lambda: tmp_path)
        monkeypatch.setattr(offline_cli.subprocess, "run", fake_run)

        identity = offline_cli._resolve_evaluation_source_identity()

        assert identity["git_commit"] == "c" * 40
        assert identity["worktree_state"] == "dirty"
        assert identity["worktree_dirty"] is True
        assert identity["tracked_diff_sha256"] == offline_cli.hashlib.sha256(tracked_diff).hexdigest()
        assert identity["untracked_source_file_count"] == 1
        assert identity["untracked_source_manifest_sha256"] is not None

    def test_evaluation_source_identity_uses_clean_launcher_snapshot_provenance(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Lepton snapshots without `.git` should retain their staged commit and clean state."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        (tmp_path / "git_commit.txt").write_text("d" * 40 + "\n", encoding="utf-8")
        (tmp_path / "git_diff.txt").write_bytes(b"")
        (tmp_path / "git_status.txt").write_bytes(b"")
        monkeypatch.delenv("TOKENIZER_SOURCE_GIT_COMMIT", raising=False)
        monkeypatch.delenv("TOKENIZER_SOURCE_GIT_DIRTY", raising=False)
        monkeypatch.setattr(offline_cli, "resolve_repo_root", lambda: tmp_path)

        def _fail_git(*_args: object, **_kwargs: object) -> object:
            raise offline_cli.subprocess.CalledProcessError(128, "git")

        monkeypatch.setattr(offline_cli.subprocess, "run", _fail_git)
        monkeypatch.setattr(
            offline_cli,
            "_snapshot_source_manifest",
            lambda _repo_root: pytest.fail("clean launcher snapshots must not hash the source tree"),
        )

        identity = offline_cli._resolve_evaluation_source_identity()

        assert identity["git_commit"] == "d" * 40
        assert identity["git_commit_source"] == "launcher_snapshot"
        assert identity["worktree_state"] == "clean"
        assert identity["worktree_dirty"] is False
        assert identity["worktree_source"] == "launcher_snapshot"
        assert "snapshot_source_file_count" not in identity
        assert "snapshot_source_manifest_sha256" not in identity

    def test_evaluation_source_identity_uses_clean_environment_attestation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A clean submission gate may attest worktree state when the snapshot omits complete status."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        monkeypatch.setenv("TOKENIZER_SOURCE_GIT_COMMIT", "d" * 40)
        monkeypatch.setenv("TOKENIZER_SOURCE_GIT_DIRTY", "false")
        monkeypatch.setattr(offline_cli, "resolve_repo_root", lambda: tmp_path)

        def _fail_git(*_args: object, **_kwargs: object) -> object:
            raise offline_cli.subprocess.CalledProcessError(128, "git")

        monkeypatch.setattr(offline_cli.subprocess, "run", _fail_git)

        identity = offline_cli._resolve_evaluation_source_identity()

        assert identity["git_commit"] == "d" * 40
        assert identity["worktree_state"] == "clean"
        assert identity["worktree_dirty"] is False
        assert identity["worktree_source"] == "environment"

    def test_evaluation_source_identity_rejects_empty_incomplete_snapshot_diff(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """An empty plain diff cannot rule out staged or untracked snapshot changes."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        (tmp_path / "git_commit.txt").write_text("d" * 40 + "\n", encoding="utf-8")
        (tmp_path / "git_diff.txt").write_bytes(b"")
        monkeypatch.delenv("TOKENIZER_SOURCE_GIT_COMMIT", raising=False)
        monkeypatch.delenv("TOKENIZER_SOURCE_GIT_DIRTY", raising=False)
        monkeypatch.setattr(offline_cli, "resolve_repo_root", lambda: tmp_path)

        def _fail_git(*_args: object, **_kwargs: object) -> object:
            raise offline_cli.subprocess.CalledProcessError(128, "git")

        monkeypatch.setattr(offline_cli.subprocess, "run", _fail_git)

        identity = offline_cli._resolve_evaluation_source_identity()

        assert identity["git_commit"] == "d" * 40
        assert identity["worktree_state"] == "unavailable"
        assert "worktree_dirty" not in identity

    def test_evaluation_source_identity_hashes_dirty_launcher_snapshot_source(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Dirty Lepton snapshots should bind the exact staged source bytes in their identity."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        source_path = tmp_path / "projects/cosmos3/tokenizer/uniae/source.py"
        source_path.parent.mkdir(parents=True)
        source_path.write_text("VALUE = 1\n", encoding="utf-8")
        (tmp_path / "git_commit.txt").write_text("e" * 40 + "\n", encoding="utf-8")
        (tmp_path / "git_diff.txt").write_bytes(b"diff --git a/source.py b/source.py\n")
        (tmp_path / "git_status.txt").write_bytes(b" M projects/cosmos3/tokenizer/uniae/source.py\n")
        monkeypatch.delenv("TOKENIZER_SOURCE_GIT_COMMIT", raising=False)
        monkeypatch.delenv("TOKENIZER_SOURCE_GIT_DIRTY", raising=False)
        monkeypatch.setattr(offline_cli, "resolve_repo_root", lambda: tmp_path)

        def _fail_git(*_args: object, **_kwargs: object) -> object:
            raise offline_cli.subprocess.CalledProcessError(128, "git")

        monkeypatch.setattr(offline_cli.subprocess, "run", _fail_git)

        identity_v1 = offline_cli._resolve_evaluation_source_identity()
        source_path.write_text("VALUE = 2\n", encoding="utf-8")
        identity_v2 = offline_cli._resolve_evaluation_source_identity()

        assert identity_v1["worktree_state"] == "dirty"
        assert identity_v1["snapshot_source_file_count"] == 1
        assert identity_v1["snapshot_source_manifest_sha256"] != identity_v2["snapshot_source_manifest_sha256"]

    def test_write_evaluation_results_atomic_preserves_existing_file_on_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A failed serialization must not truncate the last complete result."""
        import cosmos_framework.evaluation.tokenizer.visual.offline.cli as offline_cli

        results_path = tmp_path / "results.json"
        results_path.write_text('{"status": "complete"}\n', encoding="utf-8")

        def _fail_dump(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("serialization failed")

        monkeypatch.setattr(offline_cli.json, "dump", _fail_dump)
        with pytest.raises(RuntimeError, match="serialization failed"):
            offline_cli._write_evaluation_results_atomic(results_path, {"status": "new"})

        assert json.loads(results_path.read_text(encoding="utf-8")) == {"status": "complete"}
        assert list(tmp_path.glob(".results.json.*.tmp")) == []

    def test_get_tokenbench_dataset_for_task_maps_cli_variant(self) -> None:
        """TokenBench task names should map to one concrete dataset variant."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            get_tokenbench_dataset_for_task,
        )

        assert get_tokenbench_dataset_for_task("rec_tokenbench_fps16_240p") == "tokenbench-v1-fps-16-240p"
        assert get_tokenbench_dataset_for_task("rec_tokenbench_fps16_480p") == "tokenbench-v1-fps-16-480p"
        assert get_tokenbench_dataset_for_task("rec_tokenbench_fps16_720p") == "tokenbench-v1-fps-16-720p"

    def test_tokenbench_resolution_runtime_defaults_map_by_task(self) -> None:
        """TokenBench default runtime should be resolution-specific."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            get_tokenbench_boundary_padding_defaults_for_task,
            get_tokenbench_runtime_preset_for_task,
        )

        assert get_tokenbench_runtime_preset_for_task("rec_tokenbench_fps16_240p", "tokenbench_resolution") == (
            "e96_d96_s96_c0"
        )
        assert get_tokenbench_runtime_preset_for_task("rec_tokenbench_fps16_480p", "tokenbench_resolution") == (
            "e16_d16_s16_c0"
        )
        assert get_tokenbench_runtime_preset_for_task("rec_tokenbench_fps16_720p", "tokenbench_resolution") == (
            "e8_d8_s8_c0"
        )
        assert (
            get_tokenbench_boundary_padding_defaults_for_task("rec_tokenbench_fps16_240p", "tokenbench_resolution")[
                "encode_chunk_size_before_padding"
            ]
            == 94
        )
        assert (
            get_tokenbench_boundary_padding_defaults_for_task("rec_tokenbench_fps16_480p", "tokenbench_resolution")[
                "encode_chunk_size_before_padding"
            ]
            == 14
        )
        assert (
            get_tokenbench_boundary_padding_defaults_for_task("rec_tokenbench_fps16_720p", "tokenbench_resolution")[
                "encode_chunk_size_before_padding"
            ]
            == 6
        )

    def test_offline_tokenbench_settings_match_the_shared_online_protocol(self) -> None:
        """Offline TokenBench must consume the canonical online runtime and boundary contract."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            get_tokenbench_boundary_padding_defaults_for_task,
            get_tokenbench_runtime_preset_for_task,
            get_tokenbench_runtime_settings,
        )
        from cosmos_framework.evaluation.tokenizer.visual.protocol import (
            TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS,
            TOKENBENCH_RESOLUTION_RUNTIME_PRESETS,
            TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS,
        )

        for resolution_label, runtime_preset in TOKENBENCH_RESOLUTION_RUNTIME_PRESETS.items():
            task = f"rec_tokenbench_fps16_{resolution_label}"
            assert get_tokenbench_runtime_preset_for_task(task, "tokenbench_resolution") == runtime_preset
            assert (
                get_tokenbench_runtime_settings(runtime_preset)
                == TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS[resolution_label]
            )
            assert (
                get_tokenbench_boundary_padding_defaults_for_task(
                    task,
                    "tokenbench_resolution",
                )
                == TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS[resolution_label]
            )

    def test_get_tokenbench_runtime_settings_maps_presets(self) -> None:
        """TokenBench runtime presets should resolve to the expected frame settings."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            get_tokenbench_runtime_settings,
        )

        assert get_tokenbench_runtime_settings("config") is None
        assert get_tokenbench_runtime_settings("e8_d8") == {
            "encoder_batch_frames": 8,
            "decoder_window_frames": 8,
            "decoder_stride_frames": 8,
            "decoder_cache_frames": 0,
        }
        assert get_tokenbench_runtime_settings("e16_d16") == {
            "encoder_batch_frames": 16,
            "decoder_window_frames": 16,
            "decoder_stride_frames": 16,
            "decoder_cache_frames": 0,
        }
        assert get_tokenbench_runtime_settings("e160_d160") == {
            "encoder_batch_frames": 160,
            "decoder_window_frames": 160,
            "decoder_stride_frames": 160,
            "decoder_cache_frames": 0,
        }
        assert get_tokenbench_runtime_settings("e96_d96") == {
            "encoder_batch_frames": 96,
            "decoder_window_frames": 96,
            "decoder_stride_frames": 96,
            "decoder_cache_frames": 0,
        }
        assert get_tokenbench_runtime_settings("e96_d96_s96_c0") == {
            "encoder_batch_frames": 96,
            "decoder_window_frames": 96,
            "decoder_stride_frames": 96,
            "decoder_cache_frames": 0,
        }
        assert get_tokenbench_runtime_settings("e160_d160_s160_c0") == {
            "encoder_batch_frames": 160,
            "decoder_window_frames": 160,
            "decoder_stride_frames": 160,
            "decoder_cache_frames": 0,
        }
        assert get_tokenbench_runtime_settings("e160_d160_s160_c32") == {
            "encoder_batch_frames": 160,
            "decoder_window_frames": 160,
            "decoder_stride_frames": 160,
            "decoder_cache_frames": 32,
        }
        assert get_tokenbench_runtime_settings("e160_d160_s128_c0") == {
            "encoder_batch_frames": 160,
            "decoder_window_frames": 160,
            "decoder_stride_frames": 128,
            "decoder_cache_frames": 0,
        }
        assert get_tokenbench_runtime_settings("e192_d192") == {
            "encoder_batch_frames": 192,
            "decoder_window_frames": 192,
            "decoder_stride_frames": 192,
            "decoder_cache_frames": 0,
        }

    def test_e160_tokenbench_aliases_use_pad1_content158_defaults(self) -> None:
        """Every e160 alias should preserve the native pad1/content158 boundary contract."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            get_tokenbench_boundary_padding_defaults_for_task,
        )

        expected = {
            "pad_frames": 1,
            "encode_chunk_size_before_padding": 158,
            "pixel_trim": True,
        }
        for runtime_preset in (
            "e160_d160",
            "e160_d160_s160_c0",
            "e160_d160_s160_c32",
            "e160_d160_s128_c0",
        ):
            assert (
                get_tokenbench_boundary_padding_defaults_for_task(
                    "rec_tokenbench_fps16_480p",
                    runtime_preset,
                )
                == expected
            )

    def test_compute_activitynet_boundary_delta_from_trace_detects_periodic_psnr_drop(self) -> None:
        """ActivityNet boundary delta should be positive when PSNR falls near periodic boundaries."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            compute_activitynet_boundary_delta_from_trace,
        )

        frame_psnr_trace = [30.0] * 400
        for frame_idx in range(188, 197):
            frame_psnr_trace[frame_idx] = 28.0
        for frame_idx in range(380, 389):
            frame_psnr_trace[frame_idx] = 28.0
        summary = compute_activitynet_boundary_delta_from_trace(
            frame_psnr_trace=frame_psnr_trace,
            boundary_interval_frames=192,
            boundary_radius_frames=4,
            context_radius_frames=12,
        )

        assert summary is not None
        assert summary["boundary_mean"] == pytest.approx(28.0)
        assert summary["boundary_context_mean"] == pytest.approx(30.0)
        assert summary["boundary_delta"] == pytest.approx(2.0)
        assert summary["boundary_num_windows"] == pytest.approx(2.0)

    def test_compute_activitynet_boundary_delta_from_trace_returns_none_without_valid_boundary_windows(self) -> None:
        """Short traces should not fabricate ActivityNet boundary-dip metrics."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            compute_activitynet_boundary_delta_from_trace,
        )

        assert (
            compute_activitynet_boundary_delta_from_trace(
                frame_psnr_trace=[30.0] * 128,
                boundary_interval_frames=192,
                boundary_radius_frames=4,
                context_radius_frames=12,
            )
            is None
        )

    def test_compute_activitynet_boundary_delta_supports_offset_first_boundary(self) -> None:
        """KVAE's initial causal segment is one frame longer than later segments."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            compute_activitynet_boundary_delta_from_trace,
        )

        frame_psnr_trace = [30.0] * 50
        for boundary_center in (17, 33, 49):
            for frame_idx in range(max(0, boundary_center - 1), min(len(frame_psnr_trace), boundary_center + 2)):
                frame_psnr_trace[frame_idx] = 28.0

        summary = compute_activitynet_boundary_delta_from_trace(
            frame_psnr_trace=frame_psnr_trace,
            boundary_interval_frames=16,
            boundary_radius_frames=1,
            context_radius_frames=3,
            first_boundary_frame=17,
        )

        assert summary is not None
        assert summary["boundary_mean"] == pytest.approx(28.0)
        assert summary["boundary_context_mean"] == pytest.approx(30.0)
        assert summary["boundary_delta"] == pytest.approx(2.0)
        assert summary["boundary_num_windows"] == pytest.approx(3.0)

    def test_compute_activitynet_boundary_delta_supports_single_frame_boundaries(self) -> None:
        """Tightly spaced Wan chunks should score each handoff without overlapping windows."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            compute_activitynet_boundary_delta_from_trace,
        )

        frame_psnr_trace = [30.0] * 18
        for boundary_center in (5, 9, 13, 17):
            frame_psnr_trace[boundary_center] = 28.0

        summary = compute_activitynet_boundary_delta_from_trace(
            frame_psnr_trace=frame_psnr_trace,
            boundary_interval_frames=4,
            boundary_radius_frames=0,
            context_radius_frames=2,
            first_boundary_frame=5,
        )

        assert summary is not None
        assert summary["boundary_mean"] == pytest.approx(28.0)
        assert summary["boundary_context_mean"] == pytest.approx(30.0)
        assert summary["boundary_delta"] == pytest.approx(2.0)
        assert summary["boundary_num_windows"] == pytest.approx(4.0)

    def test_compute_activitynet_boundary_lpips_delta_from_trace_detects_periodic_increase(self) -> None:
        """ActivityNet LPIPS boundary delta should be positive when LPIPS worsens near boundaries."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            compute_activitynet_boundary_lpips_delta_from_trace,
        )

        frame_lpips_trace = [0.02] * 400
        for frame_idx in range(188, 197):
            frame_lpips_trace[frame_idx] = 0.05
        for frame_idx in range(380, 389):
            frame_lpips_trace[frame_idx] = 0.05

        summary = compute_activitynet_boundary_lpips_delta_from_trace(
            frame_lpips_trace=frame_lpips_trace,
            boundary_interval_frames=192,
            boundary_radius_frames=4,
            context_radius_frames=12,
        )

        assert summary is not None
        assert summary["boundary_mean"] == pytest.approx(0.05)
        assert summary["boundary_context_mean"] == pytest.approx(0.02)
        assert summary["boundary_delta"] == pytest.approx(0.03)
        assert summary["boundary_num_windows"] == pytest.approx(2.0)

    def test_select_activitynet_eval_keys_uses_fixed_sorted_prefix(self) -> None:
        """ActivityNet evaluation subset should be deterministic and world-size agnostic."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import select_activitynet_eval_keys

        all_keys = [
            "long_activitynet/video_0003.mp4",
            "long_activitynet/video_0007.mp4",
            "long_activitynet/video_0011.mp4",
        ]

        assert select_activitynet_eval_keys(all_keys, num_videos=1) == ["long_activitynet/video_0003.mp4"]
        assert select_activitynet_eval_keys(all_keys, num_videos=2) == [
            "long_activitynet/video_0003.mp4",
            "long_activitynet/video_0007.mp4",
        ]

    def test_default_activitynet_credential_path_uses_repo_root(self) -> None:
        """Default ActivityNet credentials should resolve from the repo root after the offline split."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
            _default_activitynet_credential_path,
        )
        from cosmos_framework.evaluation.tokenizer.visual.offline.common import ACTIVITYNET_CREDENTIALS
        from cosmos_framework.runtime.io.tokenizer.uniae_paths import resolve_repo_root

        assert Path(_default_activitynet_credential_path()) == resolve_repo_root() / ACTIVITYNET_CREDENTIALS

    def test_load_activitynet_manifest_video_keys_accepts_record_manifest(self) -> None:
        """Preclipped ActivityNet manifests should define a deterministic clip order."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            load_activitynet_manifest_video_keys,
        )

        class FakeBody:
            def read(self) -> bytes:
                return json.dumps(
                    {
                        "records": [
                            {"key": "datasets/activitynet_online_400f_v1/videos/video_0003.mp4"},
                            {
                                "path": "s3://example-benchmark/datasets/activitynet_online_400f_v1/videos/video_0007.mp4"
                            },
                        ]
                    }
                ).encode("utf-8")

        class FakeS3Client:
            def get_object(self, Bucket: str, Key: str) -> dict[str, FakeBody]:
                assert Bucket == "example-benchmark"
                assert Key == "datasets/activitynet_online_400f_v1/manifest.json"
                return {"Body": FakeBody()}

        assert load_activitynet_manifest_video_keys(
            FakeS3Client(),
            manifest_key="datasets/activitynet_online_400f_v1/manifest.json",
            bucket="example-benchmark",
        ) == [
            "datasets/activitynet_online_400f_v1/videos/video_0003.mp4",
            "datasets/activitynet_online_400f_v1/videos/video_0007.mp4",
        ]

    def test_load_activitynet_manifest_video_keys_rejects_duplicates(self) -> None:
        """A duplicated ActivityNet manifest key must not produce ambiguous sample coverage."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            load_activitynet_manifest_video_keys,
        )

        class FakeBody:
            def read(self) -> bytes:
                return json.dumps({"videos": ["video_0001.mp4", "video_0001.mp4"]}).encode("utf-8")

        class FakeS3Client:
            def get_object(self, Bucket: str, Key: str) -> dict[str, FakeBody]:
                del Bucket, Key
                return {"Body": FakeBody()}

        with pytest.raises(ValueError, match="duplicate video keys"):
            load_activitynet_manifest_video_keys(FakeS3Client(), manifest_key="manifest.json")

    def test_activitynet_cache_repairs_same_size_content_corruption(self, tmp_path: Path) -> None:
        """A nonempty cached MP4 is reusable only when its content hash still matches."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import ensure_activitynet_local_cache

        selected_keys = ["prefix/video_0001.mp4", "prefix/video_0002.mp4"]
        downloads: list[str] = []

        class FakeS3Client:
            def download_file(self, bucket: str, key: str, local_path: str) -> None:
                assert bucket == "benchmark"
                downloads.append(key)
                Path(local_path).write_bytes(f"content:{key}".encode())

        paths = ensure_activitynet_local_cache(
            s3_client=FakeS3Client(),
            selected_keys=selected_keys,
            cache_dir=str(tmp_path),
            bucket="benchmark",
            cache_prefix="prefix/",
        )
        assert downloads == selected_keys
        manifest = json.loads((tmp_path / ".activitynet_cache_manifest.json").read_text())
        assert manifest["schema_version"] == 2
        assert set(manifest["files"]) == set(selected_keys)

        first_path = Path(paths[selected_keys[0]])
        first_path.write_bytes(b"x" * first_path.stat().st_size)
        ensure_activitynet_local_cache(
            s3_client=FakeS3Client(),
            selected_keys=selected_keys,
            cache_dir=str(tmp_path),
            bucket="benchmark",
            cache_prefix="prefix/",
        )

        assert downloads == [*selected_keys, *selected_keys]
        assert first_path.read_bytes() == f"content:{selected_keys[0]}".encode()

    def test_activitynet_checkpoint_paths_bind_full_video_key(self, tmp_path: Path) -> None:
        """Videos sharing a basename in different sequences must use distinct checkpoint files."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
            _activitynet_video_checkpoint_path,
        )

        first = _activitynet_video_checkpoint_path(str(tmp_path), "sequence_a/frame.mp4")
        second = _activitynet_video_checkpoint_path(str(tmp_path), "sequence_b/frame.mp4")

        assert first != second

    def test_load_activitynet_results_from_output_dir_uses_rank_manifests(
        self,
        tmp_path: Path,
    ) -> None:
        """Filesystem aggregation should wait on rank manifests and preserve selected-key order."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
            _activitynet_video_checkpoint_path,
            _load_activitynet_results_from_output_dir,
            _write_activitynet_rank_manifest,
        )

        output_dir = tmp_path / "activitynet_eval"
        output_dir.mkdir(parents=True, exist_ok=True)
        selected_keys = [
            "long_activitynet/video_0001.mp4",
            "long_activitynet/video_0002.mp4",
            "long_activitynet/video_0003.mp4",
        ]
        payloads = {
            "long_activitynet/video_0001.mp4": {
                "key": "long_activitynet/video_0001.mp4",
                "curve": [1.0, 2.0],
            },
            "long_activitynet/video_0002.mp4": {
                "key": "long_activitynet/video_0002.mp4",
                "curve": [3.0, 4.0],
                "lpips_curve": [0.1, 0.2],
            },
            "long_activitynet/video_0003.mp4": {"key": "long_activitynet/video_0003.mp4", "curve": [5.0, 6.0]},
        }
        for video_key, payload in payloads.items():
            payload["source_size_bytes"] = len(video_key)
            payload["source_sha256"] = hashlib.sha256(video_key.encode()).hexdigest()
            checkpoint_path = Path(_activitynet_video_checkpoint_path(str(output_dir), video_key))
            checkpoint_path.write_text(json.dumps(payload), encoding="utf-8")

        _write_activitynet_rank_manifest(str(output_dir), rank=0, video_keys=[selected_keys[0], selected_keys[2]])
        _write_activitynet_rank_manifest(str(output_dir), rank=1, video_keys=[selected_keys[1]])

        (
            video_keys,
            frame_psnr_traces,
            frame_lpips_traces_by_key,
            content_entries_by_key,
        ) = _load_activitynet_results_from_output_dir(
            output_dir=str(output_dir),
            selected_keys=selected_keys,
            world_size=2,
            timeout_seconds=0.1,
            poll_interval_seconds=0.01,
        )

        assert video_keys == selected_keys
        assert frame_psnr_traces == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        assert frame_lpips_traces_by_key == {"long_activitynet/video_0002.mp4": [0.1, 0.2]}
        assert content_entries_by_key == {
            key: {"size_bytes": len(key), "sha256": hashlib.sha256(key.encode()).hexdigest()} for key in selected_keys
        }

    def test_build_activitynet_framewise_results_aligns_sparse_lpips_by_key(self) -> None:
        """LPIPS traces should attach by video key even when only some videos have them."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
            _build_activitynet_framewise_results,
        )

        video_keys = ["video_a.mp4", "video_b.mp4", "video_c.mp4"]
        results = _build_activitynet_framewise_results(
            frame_psnr_traces=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            frame_lpips_traces_by_key={"video_b.mp4": [0.1, 0.2]},
            video_keys=video_keys,
            boundary_interval_frames=None,
        )

        per_video = results["activitynet_framewise_psnr_per_video"]
        assert results["activitynet_framewise_psnr_mean"] == pytest.approx(3.5)
        assert results["activitynet_framewise_lpips_mean"] == pytest.approx(0.15)
        assert "lpips_curve" not in per_video[0]
        assert per_video[1]["lpips_curve"] == [0.1, 0.2]
        assert "lpips_curve" not in per_video[2]

    @pytest.mark.parametrize(
        ("psnr_trace", "lpips_trace"),
        (([-1.0, 30.0], [0.1, 0.2]), ([30.0, 31.0], [-0.5, 0.2])),
    )
    def test_activitynet_per_video_traces_reject_out_of_range_values(
        self,
        psnr_trace: list[float],
        lpips_trace: list[float],
    ) -> None:
        """Invalid per-video samples cannot be hidden by a valid aggregate mean."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
            _validate_and_order_activitynet_traces,
        )

        with pytest.raises(ValueError, match="invalid (PSNR|LPIPS) trace"):
            _validate_and_order_activitynet_traces(
                selected_keys=["video.mp4"],
                video_keys=["video.mp4"],
                frame_psnr_traces=[psnr_trace],
                frame_lpips_traces_by_key={"video.mp4": lpips_trace},
                expected_frames=2,
                require_lpips=True,
            )

    def test_activitynet_dataset_identity_binds_exact_decoded_bytes(self) -> None:
        """ActivityNet identity stores each selected video's exact content SHA256."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
            _build_activitynet_dataset_identity,
        )

        keys = ["long_activitynet/video-a.mp4", "long_activitynet/video-b.mp4"]
        entries = {key: {"size_bytes": len(key), "sha256": hashlib.sha256(key.encode()).hexdigest()} for key in keys}

        identity = _build_activitynet_dataset_identity(keys, entries)

        assert identity["kind"] == "activitynet_evaluated_video_bytes_v1"
        assert identity["selected_objects"] == [{"key": key, **entries[key]} for key in keys]
        with pytest.raises(ValueError, match="does not cover the exact selected videos"):
            _build_activitynet_dataset_identity(keys, {keys[0]: entries[keys[0]]})

    def test_clear_activitynet_rank_manifests_removes_stale_world(self, tmp_path: Path) -> None:
        """Rank manifest cleanup should remove stale completion markers before a new run."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
            _activitynet_rank_manifest_path,
            _clear_activitynet_rank_manifests,
        )

        output_dir = tmp_path / "activitynet_eval"
        output_dir.mkdir(parents=True, exist_ok=True)
        stale_paths = [Path(_activitynet_rank_manifest_path(str(output_dir), rank)) for rank in range(2)]
        for stale_path in stale_paths:
            stale_path.write_text("{}", encoding="utf-8")

        _clear_activitynet_rank_manifests(str(output_dir), world_size=2)

        assert all(not stale_path.exists() for stale_path in stale_paths)

    def test_activitynet_framewise_psnr_creates_output_dir_before_per_video_json(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """ActivityNet eval should create output_dir before writing per-video JSON checkpoints."""
        from cosmos_framework.data.tokenizer.visual import tokenbench as tokenbench_module
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module
        from cosmos_framework.evaluation.tokenizer.visual import (
            tokenbench_metrics as tokenbench_metrics_module,
        )

        class FakePaginator:
            def paginate(self, Bucket: str, Prefix: str):
                del Bucket, Prefix
                yield {"Contents": [{"Key": "long_activitynet/video_0001.mp4"}]}

        class FakeS3Client:
            def get_paginator(self, name: str) -> FakePaginator:
                assert name == "list_objects_v2"
                return FakePaginator()

            def download_fileobj(self, bucket: str, key: str, fileobj: object) -> None:
                del bucket, key
                fileobj.write(b"fake_mp4")

            def head_object(self, Bucket: str, Key: str) -> dict[str, object]:
                del Bucket
                return {"ContentLength": 8, "ETag": f'"{Key}"', "VersionId": "test-v1"}

        def fake_probe_video(_source: object, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(num_frames=4, average_fps=16.0, height=16, width=16)

        def fake_decode_frames_nhwc_uint8(
            _source: object, indices: list[int], **_kwargs: object
        ) -> tuple[np.ndarray, SimpleNamespace]:
            assert indices == [0, 1, 2, 3]
            return np.zeros((4, 16, 16, 3), dtype=np.uint8), fake_probe_video(_source)

        encoder_calls: list[tuple[tuple[int, ...], torch.dtype, float, str]] = []

        class FakeVideoEncoder:
            frames_shape: tuple[int, ...]
            frames_dtype: torch.dtype
            frame_rate: float

            def __init__(self, frames: torch.Tensor, *, frame_rate: float) -> None:  # frames: [T,C,H,W]
                self.frames_shape = tuple(frames.shape)
                self.frames_dtype = frames.dtype
                self.frame_rate = frame_rate
                assert frames.min().item() == 0
                assert frames.max().item() == 0

            def to_file(self, output_path: str) -> None:
                encoder_calls.append((self.frames_shape, self.frames_dtype, self.frame_rate, output_path))

        class FakeWanRunner:
            temporal_chunk_frames: int = 4

            def encode(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
                return media  # [B,C,T,H,W]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [B,C,T,H,W], returns [B,C,T,H,W]
                return latent  # [B,C,T,H,W]

            def reconstruct(self, media: torch.Tensor) -> torch.Tensor:
                return media

        fake_boto3 = ModuleType("boto3")
        fake_boto3.client = lambda *_args, **_kwargs: FakeS3Client()
        fake_boto3.__spec__ = ModuleSpec("boto3", loader=None)
        monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
        monkeypatch.setattr("torchcodec.encoders.VideoEncoder", FakeVideoEncoder)

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.activitynet.probe_video",
            fake_probe_video,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.activitynet.decode_frames_nhwc_uint8",
            fake_decode_frames_nhwc_uint8,
        )
        monkeypatch.setattr(
            tokenbench_module,
            "_align_tokenbench_video_for_evaluation",
            lambda video, **_kwargs: (
                video,
                torch.tensor([video.shape[0], video.shape[1], video.shape[2]], dtype=torch.int32),
            ),
        )
        monkeypatch.setattr(
            tokenbench_metrics_module,
            "compute_tokenbench_frame_psnr_trace",
            lambda original_video, reconstructed_video: (
                [42.0] * int(min(original_video.shape[0], reconstructed_video.shape[0]))
            ),
        )

        credential_path = tmp_path / "activitynet_creds.json"
        credential_path.write_text(json.dumps({}), encoding="utf-8")
        output_dir = tmp_path / "nested" / "activitynet_eval"

        results = evaluate_module.evaluate_activitynet_framewise_psnr(
            model=FakeWanRunner(),
            recon_model="wan2pt2",
            device=torch.device("cpu"),
            num_videos=1,
            rank=0,
            world_size=1,
            credential_path=str(credential_path),
            output_dir=str(output_dir),
            save_videos=True,
            inference_backend="sparse",
            precision="float32",
            compute_lpips_traces=False,
            start_frame=0,
            process_frames=4,
            preprocessed_input=True,
        )

        from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
            _activitynet_video_checkpoint_path,
        )

        checkpoint_path = Path(_activitynet_video_checkpoint_path(str(output_dir), "long_activitynet/video_0001.mp4"))
        assert checkpoint_path.exists()
        assert results["activitynet_framewise_selected_keys"] == ["long_activitynet/video_0001.mp4"]
        assert results["activitynet_framewise_psnr_expected_frames_per_video"] == 4
        assert results["activitynet_framewise_psnr_scored_frames_per_video"] == 4
        video_dir = output_dir / "activitynet_videos"
        assert encoder_calls == [
            ((4, 3, 16, 16), torch.uint8, 30.0, str(video_dir / "rank0_video_0001_orig.mp4")),
            ((4, 3, 16, 16), torch.uint8, 30.0, str(video_dir / "rank0_video_0001_rec.mp4")),
        ]

    def test_activitynet_framewise_psnr_raises_when_all_selected_videos_skip(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """ActivityNet eval should not silently emit an empty result when every selected clip is skipped."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        class FakePaginator:
            def paginate(self, Bucket: str, Prefix: str):
                del Bucket, Prefix
                yield {"Contents": [{"Key": "long_activitynet/video_0001.mp4"}]}

        class FakeS3Client:
            def get_paginator(self, name: str) -> FakePaginator:
                assert name == "list_objects_v2"
                return FakePaginator()

            def download_fileobj(self, bucket: str, key: str, fileobj: object) -> None:
                del bucket, key
                fileobj.write(b"fake_mp4")

            def head_object(self, Bucket: str, Key: str) -> dict[str, object]:
                del Bucket
                return {"ContentLength": 8, "ETag": f'"{Key}"', "VersionId": "test-v1"}

        def fake_probe_video(_source: object, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(num_frames=399, average_fps=16.0, height=480, width=640)

        def fake_decode_frames_nhwc_uint8(
            _source: object, indices: list[int], **_kwargs: object
        ) -> tuple[np.ndarray, SimpleNamespace]:
            raise AssertionError(f"Skipped ActivityNet clip should not decode batch indices: {indices}")

        class FakeWanRunner:
            def encode(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
                return media  # [B,C,T,H,W]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [B,C,T,H,W], returns [B,C,T,H,W]
                return latent  # [B,C,T,H,W]

            def reconstruct(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
                return media  # [B,C,T,H,W]

        fake_boto3 = ModuleType("boto3")
        fake_boto3.client = lambda *_args, **_kwargs: FakeS3Client()
        fake_boto3.__spec__ = ModuleSpec("boto3", loader=None)
        monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.activitynet.probe_video",
            fake_probe_video,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.activitynet.decode_frames_nhwc_uint8",
            fake_decode_frames_nhwc_uint8,
        )

        credential_path = tmp_path / "activitynet_creds.json"
        credential_path.write_text(json.dumps({}), encoding="utf-8")

        with pytest.raises(ValueError, match="evaluated-video coverage mismatch"):
            evaluate_module.evaluate_activitynet_framewise_psnr(
                model=FakeWanRunner(),
                recon_model="wan2pt2",
                device=torch.device("cpu"),
                num_videos=1,
                process_frames=400,
                rank=0,
                world_size=1,
                credential_path=str(credential_path),
                inference_backend="sparse",
                precision="float32",
                preprocessed_input=True,
            )

    def test_apply_tokenbench_runtime_settings_roundtrips(self) -> None:
        """Applying and restoring one runtime preset should leave the model unchanged afterward."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            apply_tokenbench_runtime_settings,
            capture_tokenbench_runtime_settings,
            get_tokenbench_runtime_settings,
        )

        model = SimpleNamespace(
            network=SimpleNamespace(
                num_sample_frames_batch_size=16,
                num_sample_frames_stride=16,
                inference_num_sample_frames_batch_size=16,
                inference_num_sample_frames_stride=16,
                inference_kv_cache_size=0,
            )
        )

        original_settings = capture_tokenbench_runtime_settings(model)
        assert original_settings == {
            "encoder_batch_frames": 16,
            "decoder_window_frames": 16,
            "decoder_stride_frames": 16,
            "decoder_cache_frames": 0,
        }

        override_settings = get_tokenbench_runtime_settings("e160_d160")
        assert override_settings is not None
        apply_tokenbench_runtime_settings(model, override_settings)

        assert model.network.num_sample_frames_batch_size == 160
        assert model.network.inference_num_sample_frames_batch_size == 160
        assert model.network.inference_num_sample_frames_stride == 160
        assert model.network.inference_kv_cache_size == 0

        apply_tokenbench_runtime_settings(model, original_settings)

        assert model.network.num_sample_frames_batch_size == 16
        assert model.network.inference_num_sample_frames_batch_size == 16
        assert model.network.inference_num_sample_frames_stride == 16
        assert model.network.inference_kv_cache_size == 0

    def test_maybe_apply_restorable_tokenbench_runtime_override_requires_restore_snapshot(self) -> None:
        """Runtime overrides should only apply when the original settings can be restored."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            capture_tokenbench_runtime_settings,
            get_tokenbench_runtime_settings,
            maybe_apply_restorable_tokenbench_runtime_override,
        )

        model = SimpleNamespace(
            network=SimpleNamespace(
                num_sample_frames_batch_size=16,
                num_sample_frames_stride=16,
                inference_num_sample_frames_batch_size=16,
                inference_num_sample_frames_stride=16,
                inference_kv_cache_size=0,
            )
        )

        override_settings = get_tokenbench_runtime_settings("e192_d192")
        assert override_settings is not None

        applied = maybe_apply_restorable_tokenbench_runtime_override(
            model=model,
            original_runtime_settings=None,
            runtime_override_settings=override_settings,
        )
        assert applied is False
        assert capture_tokenbench_runtime_settings(model) == {
            "encoder_batch_frames": 16,
            "decoder_window_frames": 16,
            "decoder_stride_frames": 16,
            "decoder_cache_frames": 0,
        }

        original_settings = capture_tokenbench_runtime_settings(model)
        applied = maybe_apply_restorable_tokenbench_runtime_override(
            model=model,
            original_runtime_settings=original_settings,
            runtime_override_settings=override_settings,
        )
        assert applied is True
        assert capture_tokenbench_runtime_settings(model) == override_settings

    def test_capture_tokenbench_runtime_settings_falls_back_to_decode_stride(self) -> None:
        """Missing inference stride should fall back to the decode stride, not batch size."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            capture_tokenbench_runtime_settings,
        )

        model = SimpleNamespace(
            network=SimpleNamespace(
                num_sample_frames_batch_size=16,
                num_sample_frames_stride=12,
                inference_num_sample_frames_batch_size=32,
                inference_kv_cache_size=4,
            )
        )

        original_settings = capture_tokenbench_runtime_settings(model)

        assert original_settings == {
            "encoder_batch_frames": 16,
            "decoder_window_frames": 32,
            "decoder_stride_frames": 12,
            "decoder_cache_frames": 4,
        }

    def test_namespace_tokenbench_results_scopes_metrics_by_task(self) -> None:
        """TokenBench result keys should stay distinct across multiple dataset variants."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import namespace_tokenbench_results

        namespaced_results = namespace_tokenbench_results(
            "rec_tokenbench_fps16_480p",
            {
                "tokenbench_psnr": 30.0,
                "tokenbench_ssim": 0.8,
                "tokenbench_lpips": 0.2,
                "tokenbench_rfvd": 5.0,
                "tokenbench_reconstruction_samples": 16,
                "tokenbench_reconstruction_frames": 2560,
            },
        )

        assert namespaced_results == {
            "tokenbench_fps16_480p_psnr": 30.0,
            "tokenbench_fps16_480p_ssim": 0.8,
            "tokenbench_fps16_480p_lpips": 0.2,
            "tokenbench_fps16_480p_rfvd": 5.0,
            "tokenbench_fps16_480p_reconstruction_samples": 16,
            "tokenbench_fps16_480p_reconstruction_frames": 2560,
        }

    @pytest.mark.parametrize(
        "result_key",
        [
            "tokenbench_fps16_480p_reconstruction_samples",
            "tokenbench_fps16_480p_reconstruction_frames",
        ],
    )
    def test_tokenbench_counts_use_resolution_specific_task_name(self, result_key: str) -> None:
        """TokenBench counts should be attributed to their resolution-specific task."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.results import _get_result_task_name

        assert _get_result_task_name(result_key) == "rec_tokenbench_fps16_480p"

    def test_namespace_reconstruction_results_scopes_davis_metrics(self) -> None:
        """DAVIS reconstruction keys should not collide with ImageNet reconstruction keys."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            namespace_reconstruction_results,
        )

        namespaced_results = namespace_reconstruction_results(
            "rec_davis_480x864",
            {
                "psnr_vae": 28.0,
                "ssim_vae": 0.75,
                "lpips_vae": 0.1,
                "fid_vae": 8.5,
                "reconstruction_samples": 42,
            },
        )

        assert namespaced_results == {
            "davis_480x864_psnr_vae": 28.0,
            "davis_480x864_ssim_vae": 0.75,
            "davis_480x864_lpips_vae": 0.1,
            "davis_480x864_fid_vae": 8.5,
            "davis_480x864_reconstruction_samples": 42,
        }

    def test_namespace_reconstruction_results_scopes_imagenet_metrics(self) -> None:
        """ImageNet reconstruction should use the same task-prefixed contract as other datasets."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            namespace_reconstruction_results,
        )

        namespaced_results = namespace_reconstruction_results(
            "rec_imagenet_256",
            {
                "psnr_vae": 30.0,
                "reconstruction_samples": 50,
                "model_total_images_per_second": 4.0,
            },
        )

        assert namespaced_results == {
            "imagenet_256_psnr_vae": 30.0,
            "imagenet_256_reconstruction_samples": 50,
            "imagenet_256_model_total_images_per_second": 4.0,
        }

    def test_build_model_phase_speed_results(self) -> None:
        """Model speed metrics should report encode, decode, and combined throughput."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            build_model_phase_speed_results,
        )

        speed_results = build_model_phase_speed_results(
            result_prefix="activitynet_framewise_psnr_",
            sample_count=50,
            sample_unit="videos",
            frame_count=400,
            model_timing={
                "model_encode_seconds": 10.0,
                "model_decode_seconds": 15.0,
                "model_total_seconds": 25.0,
            },
        )

        assert speed_results == {
            "activitynet_framewise_psnr_model_encode_seconds": 10.0,
            "activitynet_framewise_psnr_model_encode_videos_per_second": 5.0,
            "activitynet_framewise_psnr_model_decode_seconds": 15.0,
            "activitynet_framewise_psnr_model_decode_videos_per_second": pytest.approx(50.0 / 15.0),
            "activitynet_framewise_psnr_model_total_seconds": 25.0,
            "activitynet_framewise_psnr_model_total_videos_per_second": 2.0,
            "activitynet_framewise_psnr_model_encode_frames_per_second": 40.0,
            "activitynet_framewise_psnr_model_decode_frames_per_second": pytest.approx(400.0 / 15.0),
            "activitynet_framewise_psnr_model_total_frames_per_second": 16.0,
        }

    def test_movirec_video_paths_use_lexicographic_sort(self, tmp_path: Path) -> None:
        """MoViRec should match the notebook's normal sorted path order."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
            resolve_movirec_video_paths,
        )

        video_dir = tmp_path / "video-patches"
        video_dir.mkdir()
        for name in ["patch_2.mp4", "patch_10.mp4", ".hidden.mp4", "patch_1.mp4"]:
            (video_dir / name).write_bytes(b"")

        video_paths = resolve_movirec_video_paths(local_dir=str(tmp_path), cache_dir=None, download=False)

        assert [path.name for path in video_paths] == ["patch_1.mp4", "patch_10.mp4", "patch_2.mp4"]

    def test_movirec_manifest_video_paths_are_authoritative(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mirrored MoViRec paths should come from the manifest, not a loose glob."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import movirec

        video_dir = tmp_path / "video-patches"
        video_dir.mkdir()
        (video_dir / "a.mp4").write_bytes(b"a")
        (video_dir / "b.mp4").write_bytes(b"bb")
        extra_path = video_dir / "extra.mp4"
        extra_path.write_bytes(b"x")
        manifest = {
            "benchmark": "rec_movirec_fps15_256p",
            "version": movirec.MOVIREC_MANIFEST_VERSION,
            "remote_prefix": movirec._movirec_remote_uri(),
            "file_count": 2,
            "files": [
                {
                    "path": "video-patches/a.mp4",
                    "size_bytes": 1,
                    "sha256": "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
                },
                {
                    "path": "video-patches/b.mp4",
                    "size_bytes": 2,
                    "sha256": "3b64db95cb55c763391c707108489ae18b4112d783300de38e033b4c98c3deaf",
                },
            ],
        }
        (tmp_path / "sha256_manifest.json").write_text(json.dumps(manifest))
        monkeypatch.setattr(movirec, "_get_movirec_s3_client", lambda _credential: object())

        with pytest.raises(ValueError, match="Local MoViRec video cache does not match"):
            movirec.resolve_movirec_video_paths(local_dir=None, cache_dir=str(tmp_path), download=False)

        extra_path.unlink()
        video_paths = movirec.resolve_movirec_video_paths(local_dir=None, cache_dir=str(tmp_path), download=False)

        assert [path.name for path in video_paths] == ["a.mp4", "b.mp4"]

    def test_movirec_manifest_sha256_verification_rejects_same_size_drift(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Optional SHA-256 verification should catch same-size content drift."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import movirec

        video_dir = tmp_path / "video-patches"
        video_dir.mkdir()
        (video_dir / "a.mp4").write_bytes(b"b")
        manifest = {
            "benchmark": "rec_movirec_fps15_256p",
            "version": movirec.MOVIREC_MANIFEST_VERSION,
            "remote_prefix": movirec._movirec_remote_uri(),
            "file_count": 1,
            "files": [
                {
                    "path": "video-patches/a.mp4",
                    "size_bytes": 1,
                    "sha256": "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
                },
            ],
        }
        (tmp_path / "sha256_manifest.json").write_text(json.dumps(manifest))
        monkeypatch.setattr(movirec, "_get_movirec_s3_client", lambda _credential: object())

        with pytest.raises(ValueError, match="Cached MoViRec file does not match manifest"):
            movirec.resolve_movirec_video_paths(
                local_dir=None,
                cache_dir=str(tmp_path),
                download=False,
                verify_sha256=True,
            )

    def test_movirec_jedi_explicit_paths_do_not_require_pbss(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Spike A workstations should be able to use explicit JEDi assets without PBSS."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import movirec

        config_path = tmp_path / "vith16_ssv2_16x2x3.yaml"
        encoder_path = tmp_path / "vith16.pth.tar"
        probe_path = tmp_path / "ssv2-probe.pth.tar"
        for path in (config_path, encoder_path, probe_path):
            path.write_bytes(b"x")
        monkeypatch.setattr(
            movirec,
            "_get_movirec_s3_client",
            lambda _credential: pytest.fail("Explicit JEDi paths should not open PBSS credentials."),
        )

        resolved_paths = movirec.resolve_movirec_jedi_paths(
            cache_dir=None,
            config_path=str(config_path),
            encoder_weights_path=str(encoder_path),
            probe_weights_path=str(probe_path),
            download=False,
        )

        assert resolved_paths == (config_path, encoder_path, probe_path)

    def test_movirec_missing_gcs_credential_error_is_actionable(self, tmp_path: Path) -> None:
        """Missing GCS credentials should fail before boto3 raises an opaque auth error."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import _get_movirec_s3_client

        with pytest.raises(FileNotFoundError, match="MoViRec requires GCS credentials"):
            _get_movirec_s3_client(str(tmp_path / "missing.secret"))

    def test_movirec_precision_controls_jedi_dtype(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """MoViRec precision should apply to both tokenizer reconstruction and JEDi scoring."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import movirec

        captured: dict[str, torch.dtype] = {}

        def fake_build_movirec_jedi_scorer(**kwargs: object) -> object:
            dtype = kwargs["dtype"]
            assert isinstance(dtype, torch.dtype)
            captured["build_dtype"] = dtype
            return object()

        def fake_evaluate_movirec_feature_mse(**kwargs: object) -> dict[str, float]:
            dtype = kwargs["jedi_dtype"]
            assert isinstance(dtype, torch.dtype)
            captured["score_dtype"] = dtype
            return {"movirec_reconstruction_samples": 1.0}

        monkeypatch.setattr(movirec, "_resolve_movirec_paths_for_rank", lambda **_kwargs: [])
        monkeypatch.setattr(movirec, "build_movirec_jedi_scorer", fake_build_movirec_jedi_scorer)
        monkeypatch.setattr(movirec, "_evaluate_movirec_feature_mse", fake_evaluate_movirec_feature_mse)

        movirec.evaluate_movirec_wan2pt2(
            model=object(),  # type: ignore[arg-type]
            device=torch.device("cuda"),
            precision="float32",
        )

        assert captured == {"build_dtype": torch.float32, "score_dtype": torch.float32}

    def test_movirec_frame_count_policy_truncates_extra_and_rejects_missing(self) -> None:
        """Decoded MoViRec clips may discard alignment excess but never invent missing content."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
            _normalize_movirec_frame_count,
        )

        long_video = torch.arange(76 * 2 * 2 * 3, dtype=torch.uint8).reshape(76, 2, 2, 3)  # [76,2,2,3]
        truncated = _normalize_movirec_frame_count(long_video, video_path=Path("long.mp4"))  # [75,2,2,3]
        assert torch.equal(truncated, long_video[:75])

        short_video = torch.arange(74 * 2 * 2 * 3, dtype=torch.uint8).reshape(74, 2, 2, 3)  # [74,2,2,3]
        with pytest.raises(ValueError, match="official protocol requires at least 75"):
            _normalize_movirec_frame_count(short_video, video_path=Path("short.mp4"))

    def test_movirec_wan_alignment_pads_to_4n_plus_1(self) -> None:
        """MoViRec T=75 should be padded to T=77 before Wan 2.2 reconstruction."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
            _align_movirec_media_for_wan2pt2,
        )

        media = torch.arange(1 * 3 * 75 * 1 * 1, dtype=torch.float32).reshape(1, 3, 75, 1, 1)  # [1,3,75,1,1]
        padded, original_frames = _align_movirec_media_for_wan2pt2(media)  # [1,3,77,1,1], int

        assert original_frames == 75
        assert padded.shape == (1, 3, 77, 1, 1)
        assert torch.equal(padded[:, :, :75], media)
        assert torch.equal(padded[:, :, 75], media[:, :, 74])
        assert torch.equal(padded[:, :, 76], media[:, :, 74])

    def test_movirec_uniae_alignment_pads_to_patch_multiple(self) -> None:
        """MoViRec T=75 should be padded to T=76 for UniAE 4-frame patch grids."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
            _align_movirec_media_for_uniae,
        )

        media = torch.arange(1 * 75 * 2 * 2 * 3, dtype=torch.float32).reshape(1, 75, 2, 2, 3)  # [1,75,2,2,3]
        padded, original_frames = _align_movirec_media_for_uniae(media, patch_size=(4, 1, 1))  # [1,76,2,2,3], int

        assert original_frames == 75
        assert padded.shape == (1, 76, 2, 2, 3)
        assert torch.equal(padded[:, :75], media)
        assert torch.equal(padded[:, 75], media[:, 74])

    def test_movirec_sharding_is_a_partition(self) -> None:
        """MoViRec distributed sharding should not drop or duplicate sorted paths."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
            shard_movirec_video_paths,
        )

        all_paths = [Path(f"patch_{index}.mp4") for index in range(10)]
        shards = [shard_movirec_video_paths(all_paths, rank, 3) for rank in range(3)]

        assert sum(len(shard) for shard in shards) == len(all_paths)
        assert sorted(path for shard in shards for path in shard) == all_paths

    def test_movirec_wan_reconstruction_rejects_short_output(self) -> None:
        """MoViRec must not score a Wan reconstruction missing official source frames."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
            _reconstruct_movirec_wan2pt2,
        )

        class ShortWanRunner:
            def encode(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
                assert media.shape[2] == 77
                return media.contiguous()  # [B,C,T,H,W]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [B,C,T,H,W], returns [B,C,T-4,H,W]
                assert latent.shape[2] == 77
                return latent[:, :, :73].contiguous()  # [B,C,73,H,W]

            def reconstruct(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T-4,H,W]
                latent = self.encode(media)  # [B,C,T,H,W]
                return self.decode(latent)  # [B,C,T-4,H,W]

        video = torch.rand(1, 3, 75, 1, 1)  # [1,3,75,1,1]
        model_timing = {
            "model_encode_seconds": 0.0,
            "model_decode_seconds": 0.0,
            "model_total_seconds": 0.0,
        }
        with pytest.raises(ValueError, match="official protocol requires 75"):
            _reconstruct_movirec_wan2pt2(
                ShortWanRunner(),
                video,
                device=torch.device("cpu"),
                dtype=torch.float32,
                model_timing=model_timing,
            )
        assert model_timing["model_encode_seconds"] >= 0.0
        assert model_timing["model_decode_seconds"] >= 0.0
        assert model_timing["model_total_seconds"] >= 0.0

    def test_movirec_uniae_reconstruction_without_boundary_padding_rejects_short_output(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Explicit pad_frames=0 must still return every official MoViRec frame."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import movirec

        class DummyNetwork:
            patch_size = (4, 1, 1)

        class DummyModel:
            network = DummyNetwork()

        def fake_reconstruct_uniae_dense_media(
            model: DummyModel,
            dense_runtime: None,
            dense_input: torch.Tensor,
            model_timing: dict[str, float] | None = None,
        ) -> torch.Tensor:  # dense_input: [B,76,H,W,C], returns [B,74,H,W,C]
            del model, dense_runtime, model_timing
            assert dense_input.shape == (1, 76, 1, 1, 3)
            return dense_input[:, :74].contiguous()  # [B,74,H,W,C]

        monkeypatch.setattr(movirec, "_reconstruct_uniae_dense_media", fake_reconstruct_uniae_dense_media)
        video = torch.rand(1, 3, 75, 1, 1)  # [1,3,75,1,1]
        with pytest.raises(ValueError, match="official protocol requires 75"):
            movirec._reconstruct_movirec_uniae(
                DummyModel(),
                None,
                video,
                device=torch.device("cpu"),
                dtype=torch.float32,
                pad_frames=0,
            )

    def test_movirec_uniae_pad1_batches_native_t80_and_crops_to_t75(self) -> None:
        """MoViRec pad1 should batch native chunks as T=80 and restore every official frame."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import movirec

        class DummyNetwork:
            patch_size = (4, 1, 1)
            use_quantizer = False

        class DummyModel:
            network = DummyNetwork()

        class FakeDenseRuntime:
            encoded_media: torch.Tensor | None

            decoder_cache_spec = SimpleNamespace(patch_frames=0)
            decoder_window_spec = SimpleNamespace(patch_frames=20)

            def __init__(self) -> None:
                self.encoded_media = None

            def encode_moments(
                self,
                media: torch.Tensor,
                chunk_raw_frames: int | None = None,
            ) -> torch.Tensor:  # media: [B,80,H,W,C], returns [B,20,Hp,Wp,2C]
                assert chunk_raw_frames == 80
                assert media.shape == (2, 80, 1, 1, 3)
                assert torch.equal(media[:, 0], media[:, 1])
                expected_tail = media[:, 75:76].expand(-1, 4, -1, -1, -1)  # [B,4,H,W,C]
                assert torch.equal(media[:, 76:80], expected_tail)
                self.encoded_media = media.clone()  # [B,80,H,W,C]
                return torch.zeros(2, 20, 1, 1, 4, dtype=media.dtype)  # [B,20,Hp,Wp,2C]

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                # latent_chunk: [B,20,Hp,Wp,C], returns [B,80,H,W,C]
                assert latent_chunk.shape == (2, 20, 1, 1, 2)
                assert self.encoded_media is not None
                return self.encoded_media  # [B,80,H,W,C]

        video = torch.linspace(0.0, 1.0, steps=2 * 3 * 75).reshape(2, 3, 75, 1, 1)  # [B,3,75,H,W]
        source, reconstruction, _elapsed, actual_scored_frames = movirec._reconstruct_movirec_uniae(
            DummyModel(),
            FakeDenseRuntime(),
            video,
            device=torch.device("cpu"),
            dtype=torch.float32,
            pad_frames=1,
            encode_chunk_size_before_padding=158,
            pixel_trim=True,
        )

        assert source.shape == (2, 3, 75, 1, 1)
        assert reconstruction.shape == (2, 3, 75, 1, 1)
        assert actual_scored_frames == 75
        torch.testing.assert_close(reconstruction, source)

    def test_movirec_feature_mse_accumulates_in_fp64(self) -> None:
        """MoViRec MSE should reduce by squared-error sum and element count."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
            _accumulate_movirec_feature_mse,
        )

        source_features = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)  # [2,2]
        reconstruction_features = torch.tensor([[0.0, 2.0], [1.0, 1.0]], dtype=torch.bfloat16)  # [2,2]

        squared_error_sum, feature_count = _accumulate_movirec_feature_mse(
            source_features,
            reconstruction_features,
        )

        assert squared_error_sum == 14.0
        assert feature_count == 4

    def test_movirec_feature_mse_reports_model_phase_speed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """MoViRec result payload should include encode/decode model-only throughput."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import movirec

        class FakeMoViRecVideoDataset:
            def __init__(self, video_paths: list[Path]) -> None:
                self.video_paths = video_paths

            def __len__(self) -> int:
                return len(self.video_paths)

            def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
                video_path = self.video_paths[index]
                frames = torch.zeros(75, 256, 256, 3, dtype=torch.uint8)  # [75,256,256,3]
                return {
                    "__key__": video_path.name,
                    "frames": frames,
                    "decode_mismatch": torch.tensor(0, dtype=torch.int64),
                    "decoded_frames": torch.tensor(75, dtype=torch.int64),
                }

        class FakeJediScorer:
            def eval(self) -> None:
                return None

            def __call__(self, video: torch.Tensor) -> torch.Tensor:  # video: [B,3,T,H,W], returns [B,D]
                return torch.ones(video.shape[0], 2, dtype=video.dtype)  # [B,2]

        model_timing = {
            "model_encode_seconds": 2.0,
            "model_decode_seconds": 3.0,
            "model_total_seconds": 5.0,
        }

        def fake_reconstruct_batch(video_0_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, int]:
            source = video_0_1[:, :, :75].contiguous()  # [B,3,75,256,256]
            reconstruction = source.clone()  # [B,3,75,256,256]
            return source, reconstruction, 5.0, 75

        monkeypatch.setattr(movirec, "MoViRecVideoDataset", FakeMoViRecVideoDataset)
        video_path = tmp_path / "a.mp4"
        video_path.write_bytes(b"test-movirec-video")
        results = movirec._evaluate_movirec_feature_mse(
            video_paths=[video_path],
            reconstruct_batch=fake_reconstruct_batch,
            jedi_scorer=FakeJediScorer(),
            device=torch.device("cpu"),
            batch_size=1,
            num_workers=0,
            max_batches=None,
            rank=0,
            world_size=1,
            jedi_dtype=torch.float32,
            model_timing=model_timing,
        )

        assert results["movirec_reconstruction_samples"] == 1
        assert results["movirec_model_encode_seconds"] == pytest.approx(2.0)
        assert results["movirec_model_encode_videos_per_second"] == pytest.approx(0.5)
        assert results["movirec_model_decode_seconds"] == pytest.approx(3.0)
        assert results["movirec_model_decode_videos_per_second"] == pytest.approx(1.0 / 3.0)
        assert results["movirec_model_total_seconds"] == pytest.approx(5.0)
        assert results["movirec_model_total_videos_per_second"] == pytest.approx(0.2)

    def test_movirec_jedi_config_key_fallback_handles_case_drift(self) -> None:
        """JEDi config parsing should accept upstream SiLU key casing variants."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import _read_config_key

        assert _read_config_key({"use_silu": False}, "use_silu", "use_SiLU") is False
        assert _read_config_key({"use_SiLU": True}, "use_silu", "use_SiLU") is True

    def test_movirec_jedi_state_load_uses_fallback_key_and_rejects_drift(self, tmp_path: Path) -> None:
        """JEDi checkpoint loading should not silently accept missing pooler/encoder keys."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import _load_jedi_state

        module = torch.nn.Linear(2, 2)
        good_checkpoint_path = tmp_path / "good.pt"
        torch.save(
            {
                "encoder": {
                    "module.weight": torch.ones_like(module.weight),
                    "module.bias": torch.zeros_like(module.bias),
                }
            },
            good_checkpoint_path,
        )

        _load_jedi_state(module, good_checkpoint_path, "target_encoder", fallback_checkpoint_keys=("encoder",))
        assert torch.equal(module.weight, torch.ones_like(module.weight))
        assert torch.equal(module.bias, torch.zeros_like(module.bias))

        bad_checkpoint_path = tmp_path / "bad.pt"
        torch.save({"encoder": {"module.weight": torch.ones(3, 3)}}, bad_checkpoint_path)
        with pytest.raises(ValueError, match="Shape mismatch"):
            _load_jedi_state(module, bad_checkpoint_path, "encoder")

    def test_movirec_jedi_reference_fixture_matches_local_scorer(self) -> None:
        """Optional Spike A parity guard against a frozen external-vjepa reference."""
        fixture_path = Path(__file__).parent / "test_data" / "movirec_jedi_reference.pt"
        if not fixture_path.exists():
            pytest.skip("MoViRec JEDi reference fixture is not present.")

        from cosmos_framework.evaluation.tokenizer.visual.offline.movirec import (
            MoViRecJediVjepaScorer,
            resolve_movirec_jedi_paths,
        )

        reference = torch.load(fixture_path, map_location="cpu", weights_only=True)
        input_video = reference.get("input_video", reference.get("inputs"))  # [B,3,T,256,256]
        expected_features = reference.get(
            "pooled_features",
            reference.get("features"),
        )  # [B,D]
        if input_video is None or expected_features is None:
            raise KeyError("MoViRec reference fixture must contain input_video/inputs and pooled_features/features.")

        config_path, encoder_weights_path, probe_weights_path = resolve_movirec_jedi_paths(
            cache_dir=None,
            config_path=None,
            encoder_weights_path=None,
            probe_weights_path=None,
            download=False,
        )
        scorer = MoViRecJediVjepaScorer(
            config_path=config_path,
            encoder_weights_path=encoder_weights_path,
            probe_weights_path=probe_weights_path,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        actual_features = scorer(input_video.float()).float()  # [B,D]
        torch.testing.assert_close(
            actual_features,
            expected_features.float(),
            rtol=1e-3,
            atol=1e-3,
        )

    def test_create_eval_dataloaders_is_task_specific(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Only the requested dataloaders should be instantiated."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        imagenet_calls: list[bool] = []
        coco_calls = {"count": 0}
        davis_batch_sizes: list[int] = []

        def fake_instantiate(config: dict[str, object]) -> dict[str, object]:
            return config

        def fake_get_imagenet_val_dataloader(
            *,
            object_store: str,
            batch_size: int,
            num_workers: int,
            prefetch_factor: int | None,
            config: object,
            include_labels: bool,
            include_keys: bool,
            strict_local_cache: bool,
        ) -> dict[str, object]:
            del object_store, batch_size, num_workers, prefetch_factor, config
            assert include_keys is True
            assert strict_local_cache is True
            imagenet_calls.append(include_labels)
            return {"include_labels": include_labels}

        def fake_get_coco_retrieval_val_dataloader(
            *,
            object_store: str,
            batch_size: int,
            num_workers: int,
            prefetch_factor: int | None,
            config: object,
            split: str,
        ) -> dict[str, object]:
            del object_store, batch_size, num_workers, prefetch_factor, config, split
            coco_calls["count"] += 1
            return {"split": "val"}

        def fake_get_davis_reconstruction_dataloader(
            *,
            batch_size: int,
            num_workers: int,
            prefetch_factor: int | None,
            config: object,
            image_size: tuple[int, int],
        ) -> dict[str, object]:
            del num_workers, prefetch_factor, config
            davis_batch_sizes.append(batch_size)
            return {"dataset": "davis", "image_size": image_size}

        monkeypatch.setattr("cosmos_framework.configs.core.instantiate", fake_instantiate)
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.dataset_provider.get_imagenet_val_dataloader",
            fake_get_imagenet_val_dataloader,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.dataset_provider.get_coco_retrieval_val_dataloader",
            fake_get_coco_retrieval_val_dataloader,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis.get_davis_reconstruction_dataloader",
            fake_get_davis_reconstruction_dataloader,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.dataloaders.materialize_semantic_siglip2_tokenizer_snapshot",
            lambda: Path("/test/private-siglip2"),
        )

        dataloaders = evaluate_module.create_eval_dataloaders(
            batch_size=8,
            davis_batch_size=4,
            num_workers=0,
            tasks={"und_imagenet", "rec_imagenet_256", "rec_davis_720x1280"},
            coco_split="val",
        )

        assert set(dataloaders) == {"imagenet_zeroshot", "imagenet_rec", "rec_davis_720x1280"}
        assert dataloaders["rec_davis_720x1280"]["image_size"] == (720, 1280)
        assert imagenet_calls == [True, False]
        assert coco_calls["count"] == 0
        assert davis_batch_sizes == [4]

    def test_create_eval_dataloaders_uses_dense_wan_loaders(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Wan reconstruction tasks should instantiate the dense image-rec loaders."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        instantiate_calls: list[dict[str, object]] = []
        imagenet_dense_calls: list[dict[str, object]] = []
        davis_dense_calls: list[dict[str, object]] = []

        def fake_instantiate(config: dict[str, object]) -> dict[str, object]:
            instantiate_calls.append(config)
            return config

        def fake_get_imagenet_val_dataloader(**_: object) -> dict[str, object]:
            return {
                "data_sources": [{"data_dir": "/tmp/imagenet/**/*.tar"}],
                "credentials": "cred.json",
            }

        def fake_get_imagenet_dense_reconstruction_dataloader(**kwargs: object) -> dict[str, object]:
            imagenet_dense_calls.append(dict(kwargs))
            return {"dataset": "imagenet_dense"}

        def fake_get_davis_dense_reconstruction_dataloader(**kwargs: object) -> dict[str, object]:
            davis_dense_calls.append(dict(kwargs))
            return {"dataset": "davis_dense", "image_size": kwargs["image_size"]}

        monkeypatch.setattr("cosmos_framework.configs.core.instantiate", fake_instantiate)
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.dataset_provider.get_imagenet_val_dataloader",
            fake_get_imagenet_val_dataloader,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.dataset_provider.get_imagenet_dense_reconstruction_dataloader",
            fake_get_imagenet_dense_reconstruction_dataloader,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.davis.get_davis_dense_reconstruction_dataloader",
            fake_get_davis_dense_reconstruction_dataloader,
        )

        dataloaders = evaluate_module.create_eval_dataloaders(
            batch_size=4,
            davis_batch_size=2,
            num_workers=0,
            tasks={"rec_imagenet_256", "rec_davis_720x1280"},
            recon_model="wan2pt2",
        )

        assert set(dataloaders) == {"imagenet_rec", "rec_davis_720x1280"}
        assert dataloaders["rec_davis_720x1280"]["image_size"] == (720, 1280)
        assert len(imagenet_dense_calls) == 1
        assert imagenet_dense_calls[0]["data_path"] == "/tmp/imagenet/**/*.tar"
        assert imagenet_dense_calls[0]["credentials"] == "cred.json"
        assert len(davis_dense_calls) == 1
        assert davis_dense_calls[0]["batch_size"] == 2
        assert instantiate_calls == [{"dataset": "imagenet_dense"}]

    def test_print_results_includes_metric_table(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Printed evaluation output should include a compact table of logged metrics."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import print_results

        print_results(
            {
                "video_runtime_preset": "e160_d160",
                "activitynet_framewise_psnr_mean_curve": [40.0, 39.5, 39.0],
                "activitynet_framewise_psnr_per_video": [{"key": "video_0001", "curve": [40.0, 39.5]}],
                "imagenet_top1_acc": 82.5,
                "coco_t2i_r1": 65.25,
                "imagenet_256_psnr_vae": 31.125,
                "imagenet_256_model_encode_seconds": 2.0,
                "imagenet_256_model_encode_images_per_second": 12.0,
                "imagenet_256_model_decode_seconds": 3.0,
                "imagenet_256_model_decode_images_per_second": 8.0,
                "imagenet_256_model_total_seconds": 5.0,
                "imagenet_256_model_total_images_per_second": 4.8,
                "davis_480x864_psnr_vae": 29.5,
                "davis_480x864_reconstruction_samples": 42,
                "davis_480x864_model_encode_seconds": 6.0,
                "davis_480x864_model_encode_images_per_second": 7.0,
                "davis_480x864_model_decode_seconds": 8.0,
                "davis_480x864_model_decode_images_per_second": 5.25,
                "davis_480x864_model_total_seconds": 14.0,
                "davis_480x864_model_total_images_per_second": 3.0,
                "tokenbench_fps16_480p_rfvd": 4.5,
                "tokenbench_fps16_480p_reconstruction_samples": 498,
                "tokenbench_fps16_480p_reconstruction_frames": 79680,
                "tokenbench_fps16_480p_model_encode_seconds": 11.0,
                "tokenbench_fps16_480p_model_encode_videos_per_second": 45.2727,
                "tokenbench_fps16_480p_model_encode_frames_per_second": 1358.181,
                "tokenbench_fps16_480p_model_decode_seconds": 12.0,
                "tokenbench_fps16_480p_model_decode_videos_per_second": 41.5,
                "tokenbench_fps16_480p_model_decode_frames_per_second": 1245.0,
                "tokenbench_fps16_480p_model_total_seconds": 23.0,
                "tokenbench_fps16_480p_model_total_videos_per_second": 21.6522,
                "tokenbench_fps16_480p_model_total_frames_per_second": 649.5652,
                "activitynet_framewise_psnr_boundary_delta": 0.42,
                "activitynet_framewise_psnr_model_encode_seconds": 30.0,
                "activitynet_framewise_psnr_model_encode_videos_per_second": 1.6667,
                "activitynet_framewise_psnr_model_decode_seconds": 20.0,
                "activitynet_framewise_psnr_model_decode_videos_per_second": 2.5,
                "activitynet_framewise_psnr_model_total_seconds": 50.0,
                "activitynet_framewise_psnr_model_total_videos_per_second": 1.0,
                "movirec_jedi_vjepa_probe_mse": 0.125,
                "movirec_reconstruction_samples": 5,
                "movirec_model_encode_seconds": 2.0,
                "movirec_model_encode_videos_per_second": 2.5,
                "movirec_model_decode_seconds": 3.0,
                "movirec_model_decode_videos_per_second": 1.6667,
                "movirec_model_total_seconds": 5.0,
                "movirec_model_total_videos_per_second": 1.0,
            },
            title="Smoke",
        )

        printed = capsys.readouterr().out

        assert "ALL LOGGED METRICS" in printed
        assert "SUPPRESSED STRUCTURED PAYLOADS" in printed
        assert "Task" in printed
        assert "Result Key" in printed
        assert "Value" in printed
        assert "video_runtime_preset" in printed
        assert "activitynet_framewise_psnr_mean_curve" in printed
        assert "activitynet_framewise_psnr_per_video" in printed
        assert "und_imagenet" in printed
        assert "und_coco_retrieval" in printed
        assert "rec_imagenet_256" in printed
        assert "rec_davis_480x864" in printed
        assert "rec_tokenbench_fps16_480p" in printed
        assert "rec_movirec_fps15_256p" in printed
        assert "activitynet_framewise_psnr" in printed
        assert "imagenet_256_model_encode_seconds" in printed
        assert "imagenet_256_model_encode_images_per_second" in printed
        assert "davis_480x864_psnr_vae" in printed
        assert "davis_480x864_model_decode_images_per_second" in printed
        assert "davis_480x864_reconstruction_samples" in printed
        assert "tokenbench_fps16_480p_rfvd" in printed
        assert "tokenbench_fps16_480p_model_total_videos_per_second" in printed
        assert "tokenbench_fps16_480p_model_total_frames_per_second" in printed
        assert "activitynet_framewise_psnr_boundary_delta" in printed
        assert "activitynet_framewise_psnr_model_encode_seconds" in printed
        assert "activitynet_framewise_psnr_model_total_videos_per_second" in printed
        assert "movirec_model_total_videos_per_second" in printed
        assert "Total samples: 498" in printed
        assert "[40.0, 39.5, 39.0]" not in printed
        assert "tokenbench_fps16_480p_reconstruction_samples" not in printed
        understanding_section = printed.split(" UNDERSTANDING (Encoder Evaluation)", maxsplit=1)[1].split(
            " RECONSTRUCTION (Decoder Evaluation)", maxsplit=1
        )[0]
        assert "imagenet_top1_acc" in understanding_section
        assert "imagenet_256_" not in understanding_section


def test_retrieval_metrics_reject_nonfinite_embeddings_before_ranking() -> None:
    """NaN/Inf embeddings cannot be hidden by top-k ordering into finite recall."""
    from cosmos_framework.evaluation.tokenizer.visual.retrieval_utils import calculate_recall_at_k

    query = torch.tensor([[float("nan"), 0.0], [1.0, 0.0]])  # [N,D]
    target = torch.eye(2)  # [N,D]
    with pytest.raises(ValueError, match="finite values"):
        calculate_recall_at_k(query, target, [1])


def test_coco_retrieval_threads_exact_tokenizer_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    """COCO captions must use the same pinned tokenizer snapshot as the text encoder."""
    import cosmos_framework.data.tokenizer.visual.coco_retrieval as coco_retrieval

    captured: dict[str, object] = {}

    class FakeTextTokenizer:
        def __init__(
            self,
            tokenizer_name: str,
            context_length: int,
            revision: str | None,
            tokenizer_snapshot_path: str | None,
        ) -> None:
            captured.update(
                {
                    "tokenizer_name": tokenizer_name,
                    "context_length": context_length,
                    "revision": revision,
                    "tokenizer_snapshot_path": tokenizer_snapshot_path,
                }
            )

    monkeypatch.setattr(coco_retrieval, "TextTokenizer", FakeTextTokenizer)
    process_fn = coco_retrieval.coco_retrieval_process_fn(
        tokenizer_name="siglip2",
        tokenizer_revision="a" * 40,
    )

    assert callable(process_fn)
    assert captured == {
        "tokenizer_name": "siglip2",
        "context_length": 64,
        "revision": "a" * 40,
        "tokenizer_snapshot_path": None,
    }


class TestTokenizerModelEvalAttributes:
    """Tests for TokenizerModel evaluation attributes."""

    def test_evaluate_reconstruction_preserves_native_resolution_when_requested(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Image reconstruction should skip the generic 256x256 resize when resize_target_length=None."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        original_image = torch.zeros(3, 480, 864, dtype=torch.float32)  # [C,H,W]
        reconstructed_image = torch.ones(3, 480, 864, dtype=torch.float32)  # [C,H,W]
        reconstruction_marker = object()

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

            def has_cls_token(self) -> bool:
                return False

            def extract_first_token(self) -> tuple[None, "FakeSparseTensor"]:
                return None, self

            def replace(self, value: object) -> "FakeSparseTensor":
                del value
                return self

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False

            def encode(self, x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                assert normalize is True
                return x, None, None

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                assert training is False
                return SimpleNamespace(sample=reconstruction_marker)

        class FakePSNRMetric:
            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert original.shape == (1, 3, 480, 864)
                assert reconstructed.shape == (1, 3, 480, 864)
                return {"sum": 12.0, "count": 1}

        class FakeSSIMMetric:
            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert original.shape == (1, 3, 480, 864)
                assert reconstructed.shape == (1, 3, 480, 864)
                return {"sum": 0.5, "count": 1}

        class FakeLPIPSMetric:
            def to(self, _device: torch.device) -> "FakeLPIPSMetric":
                return self

            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert original.shape == (1, 3, 480, 864)
                assert reconstructed.shape == (1, 3, 480, 864)
                return {"sum": 0.25, "count": 1}

        class FakeFIDComputer:
            def __init__(self, device: str, normalize: bool = True) -> None:
                assert device == "cpu"
                assert normalize is True
                self._update_shapes: list[tuple[int, ...]] = []

            def update(self, images: torch.Tensor, real: bool) -> None:
                del real
                self._update_shapes.append(tuple(images.shape))

            def compute(self) -> float:
                assert self._update_shapes == [(1, 3, 480, 864), (1, 3, 480, 864)]
                return 3.0

        def fake_sparse_to_img_list(obj: object, _patch_size: object, task_type: str) -> list[torch.Tensor]:
            assert task_type == "image_rec"
            return [reconstructed_image if obj is reconstruction_marker else original_image]

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction.get_deterministic_eval_latent",
            lambda z: z,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._sparse_latent_to_cds_grid",
            lambda _latent: torch.zeros(1, 4, 1, 1, 1),  # [B,C,T,H,W]
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_img_list",
            fake_sparse_to_img_list,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.crop_tensors_to_match",
            lambda reconstructed, original: reconstructed,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.resize_and_crop",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Native-resolution reconstruction should not call resize_and_crop.")
            ),
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.PSNRMetric",
            FakePSNRMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.SSIMMetric",
            FakeSSIMMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.LPIPSMetric",
            FakeLPIPSMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.metric.FIDComputer", FakeFIDComputer
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
            }
        ]

        results = evaluate_module.evaluate_reconstruction(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
            resize_target_length=None,
            output_dir=str(tmp_path),
            artifact_task="rec_davis_480x864",
            artifact_image_limit=1,
        )

        assert results["psnr_vae"] == pytest.approx(12.0)
        assert results["ssim_vae"] == pytest.approx(0.5)
        assert results["lpips_vae"] == pytest.approx(0.25)
        assert results["fid_vae"] == pytest.approx(3.0)
        assert results["cds_vae"] == pytest.approx(0.0)
        assert results["cds_dmax"] == 8
        assert results["cds_latent_frames"] == 1
        assert results["reconstruction_samples"] == 1
        assert results["model_encode_seconds"] >= 0.0
        assert results["model_decode_seconds"] >= 0.0
        assert results["model_total_seconds"] >= 0.0
        assert results["model_encode_images_per_second"] > 0.0
        assert results["model_decode_images_per_second"] > 0.0
        assert results["model_total_images_per_second"] > 0.0
        artifact_dir = tmp_path / "reconstruction_images" / "rec_davis_480x864"
        assert (artifact_dir / "rank0_0000_orig.png").is_file()
        assert (artifact_dir / "rank0_0000_rec.png").is_file()

    def test_evaluate_tokenbench_does_not_resize(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The canonical TokenBench CLI path should not call resize_and_crop."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._compute_uniae_tokenbench_frame_cds",
            lambda _model, _dense_runtime, videos: (0.0, sum(video.shape[0] for video in videos), 2),
        )

        original_video = torch.zeros(2, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        reconstructed_video = torch.ones(2, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        original_video_padded = torch.full((4, 3, 16, 16), -1.0, dtype=torch.float32)  # [T_pad,C,H_pad,W_pad]
        reconstructed_video_padded = torch.full((4, 3, 16, 16), 1.0, dtype=torch.float32)  # [T_pad,C,H_pad,W_pad]
        original_video_padded[:2, :, :8, :8] = original_video  # [T_pad,C,H_pad,W_pad]
        reconstructed_video_padded[:2, :, :8, :8] = reconstructed_video  # [T_pad,C,H_pad,W_pad]
        reconstruction_marker = object()

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

            def has_cls_token(self) -> bool:
                return False

            def extract_first_token(self) -> tuple[None, "FakeSparseTensor"]:
                return None, self

            def replace(
                self,
                value: object | None = None,
                *,
                feats: torch.Tensor | None = None,
            ) -> "FakeSparseTensor":
                replacement = feats if feats is not None else value
                if isinstance(replacement, torch.Tensor):
                    return FakeSparseTensor(replacement, self.coords)
                return self

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False

            def encode(self, x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                assert normalize is True
                x.feats = x.feats[:-1]  # [N-1,C]
                x.coords = x.coords[:-1]  # [N-1,D]
                return x, None, None

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                assert training is False
                return SimpleNamespace(sample=reconstruction_marker)

        def fake_sparse_to_img_list(obj: object, _patch_size: object, task_type: str) -> list[torch.Tensor]:
            assert task_type == "video_rec"
            if obj is not reconstruction_marker:
                assert isinstance(obj, FakeSparseTensor)
                assert obj.feats.shape[0] == 1
            return [reconstructed_video_padded if obj is reconstruction_marker else original_video_padded]

        def fail_resize(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("TokenBench evaluation should not call resize_and_crop.")

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction.get_deterministic_eval_latent",
            lambda z: z,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._sparse_latent_to_cds_grid",
            lambda _latent: torch.zeros(1, 4, 2, 1, 1),  # [B,C,T,H,W]
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_img_list",
            fake_sparse_to_img_list,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.crop_tensors_to_match",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("TokenBench evaluation should not call crop_tensors_to_match.")
            ),
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.resize_and_crop", fail_resize
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )

        def fake_summarize(
            *,
            original_videos: list[torch.Tensor],
            reconstructed_videos: list[torch.Tensor],
            device: torch.device,
        ) -> dict[str, dict[str, float | int]]:
            del device
            assert len(original_videos) == 1
            assert len(reconstructed_videos) == 1
            assert torch.equal(original_videos[0], original_video)
            assert torch.equal(reconstructed_videos[0], reconstructed_video)
            return {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            }

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            fake_summarize,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            lambda: None,
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "video_shape": torch.tensor([[2, 8, 8]], dtype=torch.int32),  # [B,3]
            }
        ]

        results = evaluate_module.evaluate_tokenbench(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
        )

        assert results["tokenbench_psnr"] == pytest.approx(30.0)
        assert results["tokenbench_cds"] == pytest.approx(0.0)
        assert results["tokenbench_cds_dmax"] == 8
        assert results["tokenbench_cds_latent_frames"] == 2
        assert results["tokenbench_reconstruction_samples"] == 1
        assert "tokenbench_videos" not in results

    def test_build_dense_eval_runtime_can_compile_batched_backend(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dense eval runtime compilation should wrap the hot encode/decode calls."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        compile_calls: list[tuple[str, bool, str | None, str | None, bool | None]] = []

        class FakeRuntime:
            def __init__(self) -> None:
                self.decoder_cache_spec = SimpleNamespace(patch_frames=0)
                self.decoder_window_spec = SimpleNamespace(patch_frames=4)

            def eval(self) -> "FakeRuntime":
                return self

            def encode_moments(self, media: torch.Tensor) -> torch.Tensor:
                return media  # [B,T,H,W,C]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:
                return latent  # [B,T,H,W,C]

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                return latent_chunk  # [B,T,H,W,C]

        class FakeNetwork:
            def __init__(self) -> None:
                self.use_dual_latent = False
                self.inference_kv_cache_size = 0

        def fake_compile(
            fn: object,
            fullgraph: bool = False,
            backend: str | None = None,
            mode: str | None = None,
            dynamic: bool | None = None,
        ) -> object:
            compile_calls.append((getattr(fn, "__name__", "<unknown>"), fullgraph, backend, mode, dynamic))
            return fn

        monkeypatch.setattr(reconstruction_module.torch, "compile", fake_compile)
        monkeypatch.setattr(
            "cosmos_framework.inference.optimization.tokenizer.dense_runtime.DenseAutoencoderRuntime.from_autoencoder",
            _native_batched_runtime_factory(FakeRuntime),
        )

        runtime = reconstruction_module._build_dense_eval_runtime(
            SimpleNamespace(network=FakeNetwork()),
            "dense_batched",
            compile_runtime=True,
            compile_fullgraph=True,
        )

        assert runtime is not None
        assert compile_calls[-3:] == [
            ("encode_moments", True, "inductor", None, True),
            ("decode", True, "inductor", None, True),
            ("_decode_latent_chunk", True, "inductor", None, True),
        ]

    def test_build_dense_eval_runtime_preserves_configured_encoder_window(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dense offline evaluation must keep the runtime preset applied by its caller."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        captured_kwargs: dict[str, object] = {}

        class FakeRuntime:
            def eval(self) -> "FakeRuntime":
                return self

        class FakeNetwork:
            use_dual_latent = False
            inference_kv_cache_size = 0
            num_sample_frames_batch_size = 160

        def fake_from_autoencoder(_network: object, **kwargs: object) -> FakeRuntime:
            captured_kwargs.update(kwargs)
            return FakeRuntime()

        monkeypatch.setattr(
            "cosmos_framework.inference.optimization.tokenizer.dense_runtime.DenseAutoencoderRuntime.from_autoencoder",
            fake_from_autoencoder,
        )

        runtime = reconstruction_module._build_dense_eval_runtime(
            SimpleNamespace(network=FakeNetwork()),
            "dense_varlen",
        )

        assert runtime is not None
        assert captured_kwargs == {
            "backend": "varlen",
            "chunk_size": 160,
            "video_temporal_mode": "native",
        }

    def test_build_dense_eval_runtime_can_compile_encoder_only(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dense eval runtime compilation should support compiling only the encoder hot path."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        compile_calls: list[str] = []

        class FakeRuntime:
            def eval(self) -> "FakeRuntime":
                return self

            def encode_moments(self, media: torch.Tensor) -> torch.Tensor:
                return media  # [B,T,H,W,C]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:
                return latent  # [B,T,H,W,C]

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                return latent_chunk  # [B,T,H,W,C]

        class FakeNetwork:
            def __init__(self) -> None:
                self.use_dual_latent = False
                self.inference_kv_cache_size = 0

        def fake_compile(
            fn: object,
            fullgraph: bool = False,
            backend: str | None = None,
            mode: str | None = None,
            dynamic: bool | None = None,
        ) -> object:
            del fullgraph, backend, mode, dynamic
            compile_calls.append(getattr(fn, "__name__", "<unknown>"))
            return fn

        monkeypatch.setattr(reconstruction_module.torch, "compile", fake_compile)
        monkeypatch.setattr(
            "cosmos_framework.inference.optimization.tokenizer.dense_runtime.DenseAutoencoderRuntime.from_autoencoder",
            _native_batched_runtime_factory(FakeRuntime),
        )

        runtime = reconstruction_module._build_dense_eval_runtime(
            SimpleNamespace(network=FakeNetwork()),
            "dense_batched",
            compile_runtime=True,
            compile_fullgraph=False,
            compile_target="encoder",
        )

        assert runtime is not None
        assert compile_calls == ["encode_moments"]
        assert runtime.compile_target == "encoder"

    def test_evaluate_reconstruction_dense_backend_uses_dense_runtime(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Offline image reconstruction should be able to route through the dense runtime."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        dense_input = torch.zeros(1, 4, 480, 864, 3, dtype=torch.float32)  # [B,T_pad,H,W,C]
        dense_reconstruction = torch.ones(1, 4, 480, 864, 3, dtype=torch.float32)  # [B,T_pad,H,W,C]
        dense_batched = dense_input.permute(0, 1, 4, 2, 3).contiguous()  # [B,T,C,H,W]

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

            def replace(self, *, feats: torch.Tensor) -> "FakeSparseTensor":
                return FakeSparseTensor(feats, self.coords)

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False
                self.latent_channels = 2
                self.inference_kv_cache_size = 0

            def encode(self, _x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                del normalize
                raise AssertionError("Dense reconstruction should not call sparse encode().")

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                del training
                raise AssertionError("Dense reconstruction should not call sparse decode().")

        class FakeDenseRuntime:
            def __init__(self) -> None:
                self.decoder_cache_spec = SimpleNamespace(patch_frames=0)
                self.decoder_window_spec = SimpleNamespace(patch_frames=4)

            def eval(self) -> "FakeDenseRuntime":
                return self

            def encode_moments(self, media: torch.Tensor) -> torch.Tensor:
                assert tuple(media.shape) == (1, 4, 480, 864, 3)
                return torch.zeros(1, 4, 1, 1, 4, dtype=media.dtype)  # [B,Tp,Hp,Wp,2C]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:
                del latent
                raise AssertionError("Dense eval should decode via _decode_latent_chunk().")

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                assert tuple(latent_chunk.shape) == (1, 4, 1, 1, 2)
                return dense_reconstruction  # [B,T,H,W,C]

        class FakePSNRMetric:
            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert original.shape == (1, 3, 480, 864)
                assert reconstructed.shape == (1, 3, 480, 864)
                return {"sum": 12.0, "count": 1}

        class FakeSSIMMetric:
            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert original.shape == (1, 3, 480, 864)
                assert reconstructed.shape == (1, 3, 480, 864)
                return {"sum": 0.5, "count": 1}

        class FakeLPIPSMetric:
            def to(self, _device: torch.device) -> "FakeLPIPSMetric":
                return self

            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert original.shape == (1, 3, 480, 864)
                assert reconstructed.shape == (1, 3, 480, 864)
                return {"sum": 0.25, "count": 1}

        class FakeFIDComputer:
            def __init__(self, device: str, normalize: bool = True) -> None:
                assert device == "cpu"
                assert normalize is True
                self._update_shapes: list[tuple[int, ...]] = []

            def update(self, images: torch.Tensor, real: bool) -> None:
                del real
                self._update_shapes.append(tuple(images.shape))

            def compute(self) -> float:
                assert self._update_shapes == [(1, 3, 480, 864), (1, 3, 480, 864)]
                return 3.0

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.inference.optimization.tokenizer.dense_runtime.DenseAutoencoderRuntime.from_autoencoder",
            _native_batched_runtime_factory(FakeDenseRuntime),
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_batched_tensor",
            lambda *_args, **kwargs: (
                dense_batched
                if kwargs.get("task_type") == "video_rec"
                else (_ for _ in ()).throw(
                    AssertionError("Dense image reconstruction should preserve padded temporal frames.")
                )
            ),
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.crop_tensors_to_match",
            lambda reconstructed, original: reconstructed,
        )
        monkeypatch.setattr(
            "cosmos_framework.data.tokenizer.visual.model_batch.resize_and_crop",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Native-resolution dense reconstruction should not call resize_and_crop.")
            ),
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.PSNRMetric",
            FakePSNRMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.SSIMMetric",
            FakeSSIMMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.LPIPSMetric",
            FakeLPIPSMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.metric.FIDComputer", FakeFIDComputer
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
            }
        ]

        results = evaluate_module.evaluate_reconstruction(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
            resize_target_length=None,
            inference_backend="dense_batched",
        )

        assert results["psnr_vae"] == pytest.approx(12.0)
        assert results["ssim_vae"] == pytest.approx(0.5)
        assert results["lpips_vae"] == pytest.approx(0.25)
        assert results["fid_vae"] == pytest.approx(3.0)
        assert results["reconstruction_samples"] == 1

    def test_evaluate_tokenbench_dense_backend_restores_original_shapes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Offline TokenBench dense evaluation should preserve the current restore-before-metrics contract."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._compute_uniae_tokenbench_frame_cds",
            lambda _model, _dense_runtime, videos: (0.0, sum(video.shape[0] for video in videos), 2),
        )

        dense_input = torch.full((1, 4, 16, 16, 3), -1.0, dtype=torch.float32)  # [B,T_pad,H_pad,W_pad,C]
        dense_reconstruction = torch.full((1, 4, 16, 16, 3), 1.0, dtype=torch.float32)  # [B,T_pad,H_pad,W_pad,C]
        dense_input[:, :2, :8, :8, :] = 0.0  # [B,T_pad,H_pad,W_pad,C]
        dense_reconstruction[:, :2, :8, :8, :] = 0.5  # [B,T_pad,H_pad,W_pad,C]
        dense_batched = dense_input.permute(0, 1, 4, 2, 3).contiguous()  # [B,T_pad,C,H_pad,W_pad]

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False
                self.latent_channels = 2
                self.inference_kv_cache_size = 0

            def encode(self, _x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                del normalize
                raise AssertionError("Dense TokenBench should not call sparse encode().")

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                del training
                raise AssertionError("Dense TokenBench should not call sparse decode().")

        class FakeDenseRuntime:
            def __init__(self) -> None:
                self.decoder_cache_spec = SimpleNamespace(patch_frames=0)
                self.decoder_window_spec = SimpleNamespace(patch_frames=4)

            def eval(self) -> "FakeDenseRuntime":
                return self

            def encode_moments(self, media: torch.Tensor) -> torch.Tensor:
                assert tuple(media.shape) == (1, 4, 16, 16, 3)
                return torch.zeros(1, 4, 1, 1, 4, dtype=media.dtype)  # [B,Tp,Hp,Wp,2C]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:
                del latent
                raise AssertionError("Dense eval should decode via _decode_latent_chunk().")

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                assert tuple(latent_chunk.shape) == (1, 4, 1, 1, 2)
                return dense_reconstruction  # [B,T_pad,H_pad,W_pad,C]

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.inference.optimization.tokenizer.dense_runtime.DenseAutoencoderRuntime.from_autoencoder",
            _native_batched_runtime_factory(FakeDenseRuntime),
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_batched_tensor",
            lambda *_args, **_kwargs: dense_batched,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )

        def fake_summarize(
            *,
            original_videos: list[torch.Tensor],
            reconstructed_videos: list[torch.Tensor],
            device: torch.device,
        ) -> dict[str, dict[str, float | int]]:
            del device
            assert len(original_videos) == 1
            assert len(reconstructed_videos) == 1
            assert original_videos[0].shape == (2, 3, 8, 8)
            assert reconstructed_videos[0].shape == (2, 3, 8, 8)
            return {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            }

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            fake_summarize,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            lambda: None,
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "video_shape": torch.tensor([[2, 8, 8]], dtype=torch.int32),  # [B,3]
            }
        ]

        results = evaluate_module.evaluate_tokenbench(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
            inference_backend="dense_batched",
        )

        assert results["tokenbench_psnr"] == pytest.approx(30.0)
        assert results["tokenbench_ssim"] == pytest.approx(0.8)
        assert results["tokenbench_lpips"] == pytest.approx(0.2)
        assert results["tokenbench_reconstruction_samples"] == 1
        assert results["tokenbench_reconstruction_frames"] == 2
        assert results["tokenbench_model_encode_seconds"] >= 0.0
        assert results["tokenbench_model_decode_seconds"] >= 0.0
        assert results["tokenbench_model_total_seconds"] >= 0.0
        assert results["tokenbench_model_encode_videos_per_second"] > 0.0
        assert results["tokenbench_model_decode_videos_per_second"] > 0.0
        assert results["tokenbench_model_total_videos_per_second"] > 0.0
        assert results["tokenbench_model_encode_frames_per_second"] > 0.0
        assert results["tokenbench_model_decode_frames_per_second"] > 0.0
        assert results["tokenbench_model_total_frames_per_second"] > 0.0

    def test_evaluate_tokenbench_dense_backend_decodes_ambiguous_channels_last_latent(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dense TokenBench eval should not rely on runtime.decode() when latent layout is ambiguous."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._compute_uniae_tokenbench_frame_cds",
            lambda _model, _dense_runtime, videos: (0.0, sum(video.shape[0] for video in videos), 2),
        )

        dense_input = torch.zeros(1, 2, 16, 16, 3, dtype=torch.float32)  # [B,T_pad,H_pad,W_pad,C]
        dense_reconstruction = torch.ones(1, 2, 16, 16, 3, dtype=torch.float32)  # [B,T_pad,H_pad,W_pad,C]
        dense_batched = dense_input.permute(0, 1, 4, 2, 3).contiguous()  # [B,T_pad,C,H_pad,W_pad]

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False
                self.latent_channels = 2
                self.inference_kv_cache_size = 0

            def encode(self, _x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                del normalize
                raise AssertionError("Dense TokenBench should not call sparse encode().")

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                del training
                raise AssertionError("Dense TokenBench should not call sparse decode().")

        class FakeDenseRuntime:
            def __init__(self) -> None:
                self.decoder_cache_spec = SimpleNamespace(patch_frames=0)
                self.decoder_window_spec = SimpleNamespace(patch_frames=2)

            def eval(self) -> "FakeDenseRuntime":
                return self

            def encode_moments(self, media: torch.Tensor) -> torch.Tensor:
                assert tuple(media.shape) == (1, 2, 16, 16, 3)
                return torch.zeros(1, 2, 1, 1, 4, dtype=media.dtype)  # [B,Tp,Hp,Wp,2C]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:
                del latent
                raise AssertionError("Dense eval should bypass runtime.decode() for ambiguous channels-last latents.")

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                assert tuple(latent_chunk.shape) == (1, 2, 1, 1, 2)
                return dense_reconstruction  # [B,T_pad,H_pad,W_pad,C]

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.inference.optimization.tokenizer.dense_runtime.DenseAutoencoderRuntime.from_autoencoder",
            _native_batched_runtime_factory(FakeDenseRuntime),
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_batched_tensor",
            lambda *_args, **_kwargs: dense_batched,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            lambda **_kwargs: {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            },
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            lambda: None,
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "video_shape": torch.tensor([[2, 16, 16]], dtype=torch.int32),  # [B,3]
            }
        ]

        results = evaluate_module.evaluate_tokenbench(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
            inference_backend="dense_batched",
        )

        assert results["tokenbench_psnr"] == pytest.approx(30.0)
        assert results["tokenbench_reconstruction_samples"] == 1

    def test_evaluate_tokenbench_uniae_boundary_padding_trims_back_before_metrics(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """UniAE TokenBench boundary padding should be removed before metric computation."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._compute_uniae_tokenbench_frame_cds",
            lambda _model, _dense_runtime, videos: (0.0, sum(video.shape[0] for video in videos), 2),
        )

        dense_input = torch.zeros(1, 4, 16, 16, 3, dtype=torch.float32)  # [B,T,H,W,C]
        dense_input[:, :2, :8, :8, :] = 0.25  # [B,T,H,W,C]
        dense_batched = dense_input.permute(0, 1, 4, 2, 3).contiguous()  # [B,T,C,H,W]

        dense_reconstruction_padded = torch.full((1, 12, 16, 16, 3), -1.0, dtype=torch.float32)  # [B,T_pad,H,W,C]
        dense_reconstruction_padded[:, 4:8, :, :, :] = 1.0  # [B,T_pad,H,W,C]
        dense_reconstruction_padded[:, 4:6, :8, :8, :] = 0.5  # [B,T_pad,H,W,C]

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (4, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False
                self.latent_channels = 2
                self.inference_kv_cache_size = 0

            def encode(self, _x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                del normalize
                raise AssertionError("Boundary-padded dense TokenBench should not call sparse encode().")

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                del training
                raise AssertionError("Boundary-padded dense TokenBench should not call sparse decode().")

        class FakeDenseRuntime:
            def __init__(self) -> None:
                self.decoder_cache_spec = SimpleNamespace(patch_frames=0)
                self.decoder_window_spec = SimpleNamespace(patch_frames=12)

            def eval(self) -> "FakeDenseRuntime":
                return self

            def encode_moments(self, media: torch.Tensor, chunk_raw_frames: int | None = None) -> torch.Tensor:
                assert chunk_raw_frames == 12
                assert tuple(media.shape) == (1, 12, 16, 16, 3)
                return torch.zeros(1, 12, 1, 1, 4, dtype=media.dtype)  # [B,Tp,Hp,Wp,2C]

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                assert tuple(latent_chunk.shape) == (1, 12, 1, 1, 2)
                return dense_reconstruction_padded  # [B,T_pad,H,W,C]

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.inference.optimization.tokenizer.dense_runtime.DenseAutoencoderRuntime.from_autoencoder",
            _native_batched_runtime_factory(FakeDenseRuntime),
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_batched_tensor",
            lambda *_args, **_kwargs: dense_batched,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )

        def fake_summarize(
            *,
            original_videos: list[torch.Tensor],
            reconstructed_videos: list[torch.Tensor],
            device: torch.device,
        ) -> dict[str, dict[str, float | int]]:
            del device
            assert len(original_videos) == 1
            assert len(reconstructed_videos) == 1
            assert tuple(original_videos[0].shape) == (2, 3, 8, 8)
            assert tuple(reconstructed_videos[0].shape) == (2, 3, 8, 8)
            assert torch.allclose(reconstructed_videos[0], torch.full((2, 3, 8, 8), 0.5))
            return {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            }

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            fake_summarize,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            lambda: None,
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "video_shape": torch.tensor([[2, 8, 8]], dtype=torch.int32),  # [B,3]
            }
        ]

        results = evaluate_module.evaluate_tokenbench(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
            inference_backend="dense_batched",
            pad_frames=4,
            encode_chunk_size_before_padding=4,
            pixel_trim=True,
        )

        assert results["tokenbench_psnr"] == pytest.approx(30.0)
        assert results["tokenbench_ssim"] == pytest.approx(0.8)
        assert results["tokenbench_lpips"] == pytest.approx(0.2)
        assert results["tokenbench_reconstruction_samples"] == 1

    def test_evaluate_tokenbench_uniae_boundary_padding_batches_dense_chunks(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dense TokenBench boundary padding should batch same-shaped chunks for speed."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._compute_uniae_tokenbench_frame_cds",
            lambda _model, _dense_runtime, videos: (0.0, sum(video.shape[0] for video in videos), 8),
        )

        dense_input = torch.zeros(1, 8, 16, 16, 3, dtype=torch.float32)  # [B,T,H,W,C]
        dense_batched = dense_input.permute(0, 1, 4, 2, 3).contiguous()  # [B,T,C,H,W]

        dense_reconstruction_padded = torch.full((2, 12, 16, 16, 3), -1.0, dtype=torch.float32)  # [G,T_pad,H,W,C]
        dense_reconstruction_padded[0, 4:8, :, :, :] = 0.2  # [t,H,W,C]
        dense_reconstruction_padded[1, 4:8, :, :, :] = 0.6  # [t,H,W,C]

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (4, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False
                self.latent_channels = 2
                self.inference_kv_cache_size = 0

            def encode(self, _x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                del normalize
                raise AssertionError("Boundary-padded dense TokenBench should not call sparse encode().")

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                del training
                raise AssertionError("Boundary-padded dense TokenBench should not call sparse decode().")

        class FakeDenseRuntime:
            def __init__(self) -> None:
                self.decoder_cache_spec = SimpleNamespace(patch_frames=0)
                self.decoder_window_spec = SimpleNamespace(patch_frames=12)

            def eval(self) -> "FakeDenseRuntime":
                return self

            def encode_moments(self, media: torch.Tensor, chunk_raw_frames: int | None = None) -> torch.Tensor:
                assert chunk_raw_frames == 12
                assert tuple(media.shape) == (2, 12, 16, 16, 3)
                return torch.zeros(2, 12, 1, 1, 4, dtype=media.dtype)  # [G,Tp,Hp,Wp,2C]

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                assert tuple(latent_chunk.shape) == (2, 12, 1, 1, 2)
                return dense_reconstruction_padded  # [G,T_pad,H,W,C]

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.inference.optimization.tokenizer.dense_runtime.DenseAutoencoderRuntime.from_autoencoder",
            _native_batched_runtime_factory(FakeDenseRuntime),
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_batched_tensor",
            lambda *_args, **_kwargs: dense_batched,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )

        def fake_summarize(
            *,
            original_videos: list[torch.Tensor],
            reconstructed_videos: list[torch.Tensor],
            device: torch.device,
        ) -> dict[str, dict[str, float | int]]:
            del device
            assert len(original_videos) == 1
            assert len(reconstructed_videos) == 1
            assert tuple(reconstructed_videos[0].shape) == (8, 3, 8, 8)
            assert torch.allclose(reconstructed_videos[0][:4], torch.full((4, 3, 8, 8), 0.2))
            assert torch.allclose(reconstructed_videos[0][4:], torch.full((4, 3, 8, 8), 0.6))
            return {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            }

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            fake_summarize,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            lambda: None,
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "video_shape": torch.tensor([[8, 8, 8]], dtype=torch.int32),  # [B,3]
            }
        ]

        results = evaluate_module.evaluate_tokenbench(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
            inference_backend="dense_batched",
            pad_frames=4,
            encode_chunk_size_before_padding=4,
            pixel_trim=True,
        )

        assert results["tokenbench_psnr"] == pytest.approx(30.0)
        assert results["tokenbench_reconstruction_samples"] == 1

    def test_reconstruct_dense_boundary_padding_patch_aligns_short_tail_chunks(self) -> None:
        """Dense boundary padding should patch-align short tails and crop them back per chunk."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        dense_input = torch.zeros(1, 10, 16, 16, 3, dtype=torch.float32)  # [B,T,H,W,C]
        dense_reconstruction_padded = torch.full((2, 8, 16, 16, 3), -1.0, dtype=torch.float32)  # [G,T_pad,H,W,C]
        dense_reconstruction_padded[0, 1:7, :, :, :] = 0.2  # [t,H,W,C]
        dense_reconstruction_padded[1, 1:5, :, :, :] = 0.6  # [t,H,W,C]

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (4, 16, 16)
                self.use_quantizer = False

        class FakeDenseRuntime:
            def __init__(self) -> None:
                self.decoder_cache_spec = SimpleNamespace(patch_frames=0)
                self.decoder_window_spec = SimpleNamespace(patch_frames=8)

            def encode_moments(self, media: torch.Tensor, chunk_raw_frames: int | None = None) -> torch.Tensor:
                assert chunk_raw_frames == 8
                assert tuple(media.shape) == (2, 8, 16, 16, 3)
                return torch.zeros(2, 8, 1, 1, 4, dtype=media.dtype)  # [G,Tp,Hp,Wp,2C]

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                assert tuple(latent_chunk.shape) == (2, 8, 1, 1, 2)
                return dense_reconstruction_padded  # [G,T_pad,H,W,C]

        model = SimpleNamespace(network=FakeNetwork())

        reconstruction = reconstruction_module._reconstruct_video_with_boundary_padding(
            model=model,
            dense_runtime=FakeDenseRuntime(),
            dense_input=dense_input,
            pad_frames=1,
            encode_chunk_size_before_padding=6,
            pixel_trim=True,
        )  # [B,T,H,W,C]

        assert tuple(reconstruction.shape) == (1, 10, 16, 16, 3)
        assert torch.allclose(reconstruction[0, :6], torch.full((6, 16, 16, 3), 0.2))  # [t,H,W,C]
        assert torch.allclose(reconstruction[0, 6:], torch.full((4, 16, 16, 3), 0.6))  # [t,H,W,C]

    @pytest.mark.parametrize("num_frames", [4, 5, 75, 158, 159, 317])
    def test_reconstruct_dense_pad1_preserves_frame_alignment(self, num_frames: int) -> None:
        """Pad1 encode/decode/crop should preserve frame order for short, tail, and multi-chunk videos."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        class FakeNetwork:
            patch_size = (4, 1, 1)
            use_quantizer = False

        class PassthroughDenseRuntime:
            encoded_media: torch.Tensor | None

            decoder_cache_spec = SimpleNamespace(patch_frames=0)
            decoder_window_spec = SimpleNamespace(patch_frames=1_000)

            def __init__(self) -> None:
                self.encoded_media = None

            def encode_moments(
                self,
                media: torch.Tensor,
                chunk_raw_frames: int | None = None,
            ) -> torch.Tensor:  # media: [G,T_pad,H,W,C], returns [G,Tp,Hp,Wp,2C]
                assert chunk_raw_frames == int(media.shape[1])
                assert chunk_raw_frames % 4 == 0
                self.encoded_media = media.clone()  # [G,T_pad,H,W,C]
                return torch.zeros(
                    media.shape[0],
                    chunk_raw_frames // 4,
                    1,
                    1,
                    4,
                    dtype=media.dtype,
                )  # [G,Tp,Hp,Wp,2C]

            def _decode_latent_chunk(self, latent_chunk: torch.Tensor) -> torch.Tensor:
                # latent_chunk: [G,Tp,Hp,Wp,C], returns [G,T_pad,H,W,C]
                assert self.encoded_media is not None
                assert int(latent_chunk.shape[1]) * 4 == int(self.encoded_media.shape[1])
                return self.encoded_media  # [G,T_pad,H,W,C]

        dense_input = torch.arange(num_frames, dtype=torch.float32).view(1, num_frames, 1, 1, 1)  # [B,T,H,W,1]
        dense_input = dense_input.expand(-1, -1, -1, -1, 3).contiguous()  # [B,T,H,W,C]
        model = SimpleNamespace(network=FakeNetwork())
        reconstruction = reconstruction_module._reconstruct_video_with_boundary_padding(
            model=model,
            dense_runtime=PassthroughDenseRuntime(),
            dense_input=dense_input,
            pad_frames=1,
            encode_chunk_size_before_padding=158,
            pixel_trim=True,
        )  # [B,T,H,W,C]

        torch.testing.assert_close(reconstruction, dense_input)

    def test_video_content_chunk_size_zero_uses_sparse_network_window_minus_boundaries(self) -> None:
        """The sparse backend should resolve content size from the active encoder window."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        model = SimpleNamespace(network=SimpleNamespace(num_sample_frames_batch_size=16))

        assert reconstruction_module._get_video_content_chunk_size(model, None, 0, 1) == 14

    def test_evaluate_tokenbench_uniae_boundary_padding_trims_back_before_metrics_sparse_backend(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Sparse UniAE TokenBench boundary padding should be removed before metric computation."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._compute_uniae_tokenbench_frame_cds",
            lambda _model, _dense_runtime, videos: (0.0, sum(video.shape[0] for video in videos), 2),
        )

        dense_input = torch.zeros(1, 4, 16, 16, 3, dtype=torch.float32)  # [B,T,H,W,C]
        dense_input[:, :2, :8, :8, :] = 0.25  # [B,T,H,W,C]
        dense_batched = dense_input.permute(0, 1, 4, 2, 3).contiguous()  # [B,T,C,H,W]

        dense_reconstruction_padded = torch.full((1, 12, 16, 16, 3), -1.0, dtype=torch.float32)  # [B,T_pad,H,W,C]
        dense_reconstruction_padded[:, 4:8, :, :, :] = 1.0  # [B,T_pad,H,W,C]
        dense_reconstruction_padded[:, 4:6, :8, :8, :] = 0.5  # [B,T_pad,H,W,C]
        dense_reconstruction_batched = dense_reconstruction_padded.permute(
            0, 1, 4, 2, 3
        ).contiguous()  # [B,T_pad,C,H,W]

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor, tag: str = "input") -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]
                self.tag = tag

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (4, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False
                self.use_dual_latent = False
                self.latent_channels = 2
                self.inference_kv_cache_size = 0

            def encode(self, x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                del normalize
                assert x.tag == "padded_input"
                return FakeSparseTensor(x.feats, x.coords, tag="posterior"), None, None

            def decode(self, latent: object, training: bool = False) -> SimpleNamespace:
                del training
                assert latent == "latent"
                return SimpleNamespace(
                    sample=FakeSparseTensor(
                        torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                        torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                        tag="reconstruction",
                    )
                )

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction.get_deterministic_eval_latent",
            lambda _z: "latent",
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._sparse_latent_to_cds_grid",
            lambda _latent: torch.zeros(1, 2, 3, 1, 1),  # [B,C,T,H,W]
        )

        def fake_sparse_to_batched_tensor(
            sparse_tensor: FakeSparseTensor,
            patch_size: tuple[int, int, int],
            var_patch_axis: int = 0,
            task_type: str = "image",
            channels: int = 3,
        ) -> torch.Tensor:
            del patch_size, var_patch_axis, channels
            assert task_type == "video_rec"
            if sparse_tensor.tag == "input":
                return dense_batched  # [B,T,C,H,W]
            if sparse_tensor.tag == "reconstruction":
                return dense_reconstruction_batched  # [B,T_pad,C,H,W]
            raise AssertionError(f"Unexpected sparse tensor tag: {sparse_tensor.tag}")

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_batched_tensor",
            fake_sparse_to_batched_tensor,
        )

        def fake_batch_tensor_to_sparse(
            batch_tensor: torch.Tensor,
            patch_size: tuple[int, int, int],
        ) -> FakeSparseTensor:
            del patch_size
            assert tuple(batch_tensor.shape) == (1, 12, 16, 16, 3)
            return FakeSparseTensor(
                torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                tag="padded_input",
            )

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.batch_tensor_to_sparse",
            fake_batch_tensor_to_sparse,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )

        def fake_summarize(
            *,
            original_videos: list[torch.Tensor],
            reconstructed_videos: list[torch.Tensor],
            device: torch.device,
        ) -> dict[str, dict[str, float | int]]:
            del device
            assert len(original_videos) == 1
            assert len(reconstructed_videos) == 1
            assert tuple(original_videos[0].shape) == (2, 3, 8, 8)
            assert tuple(reconstructed_videos[0].shape) == (2, 3, 8, 8)
            assert torch.allclose(reconstructed_videos[0], torch.full((2, 3, 8, 8), 0.5))
            return {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            }

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            fake_summarize,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            lambda: None,
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
                "video_shape": torch.tensor([[2, 8, 8]], dtype=torch.int32),  # [B,3]
            }
        ]

        results = evaluate_module.evaluate_tokenbench(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
            inference_backend="sparse",
            pad_frames=4,
            encode_chunk_size_before_padding=4,
            pixel_trim=True,
        )

        assert results["tokenbench_psnr"] == pytest.approx(30.0)
        assert results["tokenbench_ssim"] == pytest.approx(0.8)
        assert results["tokenbench_lpips"] == pytest.approx(0.2)
        assert results["tokenbench_cds"] == pytest.approx(0.0)
        assert results["tokenbench_cds_latent_frames"] == 2
        assert results["tokenbench_reconstruction_samples"] == 1

    def test_evaluate_reconstruction_wan2pt2_scores_dense_image_media(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Wan image reconstruction should reuse the standard image-rec metric contract."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        class FakePSNRMetric:
            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert tuple(original.shape) == (1, 1, 3, 256, 256)
                assert tuple(reconstructed.shape) == (1, 1, 3, 256, 256)
                return {"sum": 12.0, "count": 1}

        class FakeSSIMMetric:
            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert tuple(original.shape) == (1, 1, 3, 256, 256)
                assert tuple(reconstructed.shape) == (1, 1, 3, 256, 256)
                return {"sum": 0.5, "count": 1}

        class FakeLPIPSMetric:
            def to(self, _device: torch.device) -> "FakeLPIPSMetric":
                return self

            def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
                assert tuple(original.shape) == (1, 1, 3, 256, 256)
                assert tuple(reconstructed.shape) == (1, 1, 3, 256, 256)
                return {"sum": 0.25, "count": 1}

        class FakeFIDComputer:
            def __init__(self, device: str, normalize: bool = True) -> None:
                assert device == "cpu"
                assert normalize is True
                self._update_shapes: list[tuple[int, ...]] = []

            def update(self, images: torch.Tensor, real: bool) -> None:
                del real
                self._update_shapes.append(tuple(images.shape))

            def compute(self) -> float:
                assert self._update_shapes == [(1, 3, 256, 256), (1, 3, 256, 256)]
                return 3.0

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.PSNRMetric",
            FakePSNRMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.SSIMMetric",
            FakeSSIMMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.LPIPSMetric",
            FakeLPIPSMetric,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.metric.FIDComputer", FakeFIDComputer
        )

        class FakeWanRunner(evaluate_module.DenseEvalRunner):
            cds_dmax: int = 8

            def encode(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
                assert tuple(media.shape) == (1, 3, 1, 256, 256)
                return media.clone()  # [B,C,T,H,W]

            def get_cds_latent(self, encoded: object) -> torch.Tensor:
                assert isinstance(encoded, torch.Tensor)
                return encoded  # [B,C,T,H,W]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [B,C,T,H,W], returns [B,C,T,H,W]
                assert tuple(latent.shape) == (1, 3, 1, 256, 256)
                return latent.clone()  # [B,C,T,H,W]

            def reconstruct(self, media: torch.Tensor) -> torch.Tensor:
                latent = self.encode(media)  # [B,C,T,H,W]
                return self.decode(latent)  # [B,C,T,H,W]

        dataloader = [{"media": torch.zeros(1, 3, 1, 256, 256, dtype=torch.float32)}]
        results = evaluate_module.evaluate_reconstruction_wan2pt2(
            model=FakeWanRunner(),
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
            output_dir=str(tmp_path),
            artifact_task="rec_imagenet_256",
            artifact_image_limit=1,
        )

        assert results["psnr_vae"] == pytest.approx(12.0)
        assert results["ssim_vae"] == pytest.approx(0.5)
        assert results["lpips_vae"] == pytest.approx(0.25)
        assert results["fid_vae"] == pytest.approx(3.0)
        assert results["cds_vae"] == pytest.approx(0.0)
        assert results["cds_dmax"] == 8
        assert results["cds_latent_frames"] == 1
        assert results["reconstruction_samples"] == 1
        artifact_dir = tmp_path / "reconstruction_images" / "rec_imagenet_256"
        assert (artifact_dir / "rank0_0000_orig.png").is_file()
        assert (artifact_dir / "rank0_0000_rec.png").is_file()

    def test_uniae_cds_accumulator_weights_chunks_by_latent_frames(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Chunked UniAE CDS should reduce to one latent-frame-weighted score per original video."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        metric_outputs = iter(
            [
                torch.tensor([1.0, 2.0], dtype=torch.float32),  # [B]
                torch.tensor([3.0], dtype=torch.float32),  # [B]
            ]
        )

        def fake_cds(latent: torch.Tensor, *, dmax: int) -> torch.Tensor:  # latent: [B,C,T,H,W], returns [B]
            assert dmax == 8
            return next(metric_outputs)  # [B]

        monkeypatch.setattr(reconstruction_module, "compute_video_correlation_decay_slope", fake_cds)
        accumulator = reconstruction_module._UniAECDSBatchAccumulator()
        accumulator.observe(torch.zeros(2, 4, 2, 3, 3), [0, 1])  # [B,C,T,H,W]
        accumulator.observe(torch.zeros(1, 4, 6, 3, 3), [0])  # [B,C,T,H,W]

        scores, latent_frame_count = accumulator.finalize(batch_size=2)  # [B], scalar

        torch.testing.assert_close(scores, torch.tensor([2.5, 2.0]))  # [B]
        assert latent_frame_count == 10

    def test_dense_tokenbench_cds_encodes_source_frames_independently(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """TokenBench CDS must not form latents from multiple source frames."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        encoded_shapes: list[tuple[int, ...]] = []

        class FakeRunner(reconstruction_module.DenseEvalRunner):
            cds_dmax: int = 8

            def encode(self, media: torch.Tensor) -> torch.Tensor:  # media: [F,C,1,H,W], returns [F,C,1,H,W]
                encoded_shapes.append(tuple(media.shape))
                return media  # [F,C,1,H,W]

            def get_cds_latent(self, encoded: object) -> torch.Tensor:
                assert isinstance(encoded, torch.Tensor)
                return encoded  # [F,C,1,H,W]

        def fake_cds(latent: torch.Tensor, *, dmax: int) -> torch.Tensor:  # latent: [F,C,1,H,W], returns [F]
            assert dmax == 8
            return latent.mean(dim=(1, 2, 3, 4))  # [F]

        monkeypatch.setattr(reconstruction_module, "compute_video_correlation_decay_slope", fake_cds)
        first_video = torch.stack(  # [2,C,H,W]
            [torch.full((3, 2, 2), value, dtype=torch.float32) for value in (1.0, 2.0)]
        )
        second_video = torch.stack(  # [3,C,H,W]
            [torch.full((3, 2, 2), value, dtype=torch.float32) for value in (3.0, 4.0, 5.0)]
        )

        cds_sum, source_frame_count, latent_frame_count = reconstruction_module._compute_dense_tokenbench_frame_cds(
            FakeRunner(),
            [first_video, second_video],
            frame_batch_size=2,
        )

        assert cds_sum == pytest.approx(15.0)
        assert source_frame_count == 5
        assert latent_frame_count == 5
        assert encoded_shapes == [(2, 3, 1, 2, 2), (2, 3, 1, 2, 2), (1, 3, 1, 2, 2)]

    def test_uniae_tokenbench_cds_encodes_source_frames_independently(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """UniAE TokenBench CDS must use the same independent-frame contract."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        encoded_shapes: list[tuple[int, ...]] = []

        def fake_encode(
            model: object,
            dense_runtime: object,
            dense_input: torch.Tensor,
            chunk_raw_frames: int | None,
            model_timing: dict[str, float] | None = None,
        ) -> torch.Tensor:  # dense_input: [F,1,H,W,C], returns [F,1,H,W,Cz]
            del model, dense_runtime, model_timing
            assert chunk_raw_frames is None
            encoded_shapes.append(tuple(dense_input.shape))
            return dense_input  # [F,1,H,W,Cz]

        def fake_cds(latent: torch.Tensor, *, dmax: int) -> torch.Tensor:  # latent: [F,C,1,H,W], returns [F]
            assert dmax == 8
            return latent.mean(dim=(1, 2, 3, 4))  # [F]

        monkeypatch.setattr(reconstruction_module, "_encode_dense_eval_latent_from_dense_media", fake_encode)
        monkeypatch.setattr(reconstruction_module, "compute_video_correlation_decay_slope", fake_cds)
        video = torch.stack(  # [3,C,H,W]
            [torch.full((3, 2, 2), value, dtype=torch.float32) for value in (1.0, 2.0, 3.0)]
        )

        cds_sum, source_frame_count, latent_frame_count = reconstruction_module._compute_uniae_tokenbench_frame_cds(
            SimpleNamespace(network=SimpleNamespace(use_quantizer=False)),
            object(),
            [video],
            frame_batch_size=2,
        )

        assert cds_sum == pytest.approx(6.0)
        assert source_frame_count == 3
        assert latent_frame_count == 3
        assert encoded_shapes == [(2, 1, 2, 2, 3), (1, 1, 2, 2, 3)]

    def test_sparse_uniae_latent_is_densified_for_cds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Sparse UniAE decoder latents should be converted into the common CDS grid layout."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        sparse_latent = SimpleNamespace(feats=torch.zeros(8, 4))  # [N,C]
        dense_latent = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 2, 2)  # [B,T,C,H,W]

        def fake_sparse_to_batched_tensor(
            latent: object,
            patch_size: tuple[int, int, int],
            task_type: str,
            channels: int,
        ) -> torch.Tensor:  # returns [B,T,C,H,W]
            assert latent is sparse_latent
            assert patch_size == (1, 1, 1)
            assert task_type == "video_rec"
            assert channels == 4
            return dense_latent

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_batched_tensor",
            fake_sparse_to_batched_tensor,
        )

        actual = reconstruction_module._sparse_latent_to_cds_grid(sparse_latent)  # [B,C,T,H,W]

        expected = dense_latent.permute(0, 2, 1, 3, 4).contiguous()  # [B,C,T,H,W]
        torch.testing.assert_close(actual, expected)

    def test_evaluate_tokenbench_wan2pt2_restores_original_shapes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Wan TokenBench eval should preserve the existing restore-before-metrics contract."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        original = torch.full((1, 3, 5, 16, 16), -1.0, dtype=torch.float32)
        reconstructed = torch.full((1, 3, 5, 16, 16), 1.0, dtype=torch.float32)
        original[:, :, :2, :8, :8] = 0.0
        reconstructed[:, :, :2, :8, :8] = 0.5

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )

        def fake_summarize(
            *,
            original_videos: list[torch.Tensor],
            reconstructed_videos: list[torch.Tensor],
            device: torch.device,
        ) -> dict[str, dict[str, float | int]]:
            del device
            assert len(original_videos) == 1
            assert len(reconstructed_videos) == 1
            assert original_videos[0].shape == (2, 3, 8, 8)
            assert reconstructed_videos[0].shape == (2, 3, 8, 8)
            return {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            }

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            fake_summarize,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            lambda: None,
        )

        class FakeWanRunner(evaluate_module.DenseEvalRunner):
            cds_dmax: int = 8

            def encode(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
                if media.shape[2] == 1:
                    # CDS encodes independent source frames after restoring their unpadded spatial extent.
                    assert tuple(media.shape) == (2, 3, 1, 8, 8)
                else:
                    # Reconstruction still encodes the original padded video before metric restoration.
                    assert tuple(media.shape) == (1, 3, 5, 16, 16)
                return media.clone()  # [B,C,T,H,W]

            def get_cds_latent(self, encoded: object) -> torch.Tensor:
                assert isinstance(encoded, torch.Tensor)
                return encoded  # [B,C,T,H,W]

            def decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [B,C,T,H,W], returns [B,C,T,H,W]
                assert tuple(latent.shape) == (1, 3, 5, 16, 16)
                return reconstructed.clone()  # [B,C,T,H,W]

            def reconstruct(self, media: torch.Tensor) -> torch.Tensor:
                latent = self.encode(media)  # [B,C,T,H,W]
                return self.decode(latent)  # [B,C,T,H,W]

        dataloader = [
            {
                "media": original,
                "video_shape": torch.tensor([[2, 8, 8]], dtype=torch.int32),
            }
        ]
        results = evaluate_module.evaluate_tokenbench_wan2pt2(
            model=FakeWanRunner(),
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
        )

        assert results["tokenbench_psnr"] == pytest.approx(30.0)
        assert results["tokenbench_ssim"] == pytest.approx(0.8)
        assert results["tokenbench_lpips"] == pytest.approx(0.2)
        assert math.isfinite(results["tokenbench_cds"])
        assert results["tokenbench_cds_dmax"] == 8
        assert results["tokenbench_cds_latent_frames"] == 2
        assert results["tokenbench_reconstruction_samples"] == 1

    def test_dc_ae_runner_pads_and_crops_dense_media(self) -> None:
        """DC-AE dense wrapper should hide compression-factor padding from metrics."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import DCAE4x32x32EvalRunner

        class FakeDCAEInterface:
            model = SimpleNamespace(cfg=SimpleNamespace(num_pad_frames=7))

            def encode(self, media: torch.Tensor) -> torch.Tensor:
                assert tuple(media.shape) == (1, 3, 5, 64, 64)
                return torch.ones(1, 4, 3, 2, 2, dtype=media.dtype)

            def decode(self, latent: torch.Tensor) -> torch.Tensor:
                assert tuple(latent.shape) == (1, 4, 3, 2, 2)
                return torch.ones(1, 3, 5, 64, 64, dtype=latent.dtype)

        runner = DCAE4x32x32EvalRunner(
            FakeDCAEInterface(),
            spatial_compression_factor=32,
            temporal_compression_factor=4,
        )
        media = torch.zeros(1, 3, 2, 40, 48, dtype=torch.float32)

        encoded = runner.encode(media)
        reconstruction = runner.decode(encoded)

        assert runner.get_cds_latent(encoded) is encoded.latents
        assert tuple(encoded.latents.shape) == (1, 4, 3, 2, 2)
        assert tuple(reconstruction.shape) == (1, 3, 2, 40, 48)
        assert reconstruction.dtype == torch.float32
        assert torch.all(reconstruction == 1.0)

    def test_minimax_h3_runner_uses_temporal_codec_for_single_frame_input(self) -> None:
        """H3 still images should follow the same deterministic temporal codec path as videos."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import MiniMaxH3EvalRunner

        class FakeProcessor:
            latent_patch_size = 1
            vae_ratio = 16

            def align_video_length(self, video_length: int, *, mode: str, granularity: str) -> int:
                assert video_length == 1
                assert mode == "pad"
                assert granularity == "chunk"
                return 22 - video_length

        class FakeH3VAE(torch.nn.Module):
            processor = FakeProcessor()

            def __init__(self) -> None:
                super().__init__()
                self.dtype_anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.bfloat16))  # []

            def encode_temporal(self, media: torch.Tensor) -> torch.Tensor:  # returns [B,2C,T,H,W]
                assert media.dtype == self.dtype_anchor.dtype
                logvar = torch.full_like(media, 20.0)  # [B,C,T,H,W]
                return torch.cat([media, logvar], dim=1)  # [B,2C,T,H,W]

            def decode_temporal(self, latents: torch.Tensor) -> torch.Tensor:  # latents: [B,C,T,H,W]
                return latents  # [B,C,T,H,W]

        runner = MiniMaxH3EvalRunner(
            FakeH3VAE(),
            model_id="example/h3",
            revision="revision-under-test",
            vae_subfolder="FL2VA/video_vae",
        )
        media = torch.linspace(-1.0, 1.0, steps=2 * 3 * 17 * 18).reshape(2, 3, 1, 17, 18)  # [B,C,1,H,W]

        encoded = runner.encode(media)
        reconstruction = runner.decode(encoded)  # [B,C,1,H,W]

        assert runner.get_cds_latent(encoded) is encoded.latents
        assert tuple(encoded.latents.shape) == (2, 3, 22, 32, 32)
        assert tuple(reconstruction.shape) == tuple(media.shape)
        torch.testing.assert_close(reconstruction, media, atol=1e-2, rtol=1e-2)

    def test_minimax_h3_runner_uses_temporal_codec_for_video(self) -> None:
        """H3 videos should retain temporal chunk alignment and deterministic posterior means."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import MiniMaxH3EvalRunner

        class FakeProcessor:
            latent_patch_size = 1
            vae_ratio = 16

            def align_video_length(self, video_length: int, *, mode: str, granularity: str) -> int:
                assert mode == "pad"
                assert granularity == "chunk"
                return 22 - video_length

        class FakeH3VAE(torch.nn.Module):
            processor = FakeProcessor()

            def __init__(self) -> None:
                super().__init__()
                self.dtype_anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.float32))  # []

            def encode_images(
                self,
                images: list[torch.Tensor],
                *,
                transform_input: bool,
            ) -> list[torch.Tensor]:  # images: B * [C,H,W]
                raise AssertionError("Videos must not use encode_images")

            def encode_temporal(self, media: torch.Tensor) -> torch.Tensor:  # returns [B,2C,T,H,W]
                logvar = torch.full_like(media, 20.0)  # [B,C,T,H,W]
                return torch.cat([media, logvar], dim=1)  # [B,2C,T,H,W]

            def decode_temporal(self, latents: torch.Tensor) -> torch.Tensor:  # returns [B,C,T,H,W]
                return latents  # [B,C,T,H,W]

        runner = MiniMaxH3EvalRunner(
            FakeH3VAE(),
            model_id="example/h3",
            revision="revision-under-test",
            vae_subfolder="FL2VA/video_vae",
        )
        media = torch.linspace(-1.0, 1.0, steps=3 * 3 * 17 * 18).reshape(1, 3, 3, 17, 18)  # [B,C,T,H,W]

        encoded = runner.encode(media)
        reconstruction = runner.decode(encoded)  # [B,C,T,H,W]

        assert runner.get_cds_latent(encoded) is encoded.latents
        assert tuple(encoded.latents.shape) == (1, 3, 22, 32, 32)
        assert tuple(reconstruction.shape) == tuple(media.shape)
        torch.testing.assert_close(reconstruction, media, atol=1e-6, rtol=1e-6)

    def test_load_minimax_h3_runner_snapshots_only_visual_vae_component(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """The Hub loader should resolve the H3 component locally before invoking its custom model code."""
        import diffusers  # noqa: I001
        import huggingface_hub

        from cosmos_framework.evaluation.tokenizer.visual.offline import load_minimax_h3_runner

        component_dir = tmp_path / "snapshot" / "FL2VA" / "video_vae"
        component_dir.mkdir(parents=True)
        (component_dir / "config.json").write_text("{}", encoding="utf-8")
        calls: dict[str, object] = {}

        def fake_snapshot_download(**kwargs: object) -> str:
            calls["snapshot"] = kwargs
            return str(tmp_path / "snapshot")

        class FakeLoadedH3(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dtype_anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.float32))  # []

        def fake_from_pretrained(path: str, **kwargs: object) -> FakeLoadedH3:
            calls["model_path"] = path
            calls["model_kwargs"] = kwargs
            return FakeLoadedH3()

        monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
        monkeypatch.setattr(diffusers.AutoModel, "from_pretrained", fake_from_pretrained)

        runner = load_minimax_h3_runner(
            "MiniMaxAI/MiniMax-H3",
            precision="bfloat16",
            device=torch.device("cpu"),
            revision="revision-under-test",
            vae_subfolder="FL2VA/video_vae",
        )

        assert calls["snapshot"] == {
            "repo_id": "MiniMaxAI/MiniMax-H3",
            "revision": "revision-under-test",
            "allow_patterns": ["FL2VA/video_vae/**"],
        }
        assert calls["model_path"] == str(component_dir)
        assert calls["model_kwargs"] == {"trust_remote_code": True}
        assert next(runner._model.parameters()).dtype == torch.bfloat16

    def test_load_dc_ae_runner_accepts_local_checkpoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """DC-AE evaluation should pass cached local files through to its interface."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import load_dc_ae_runner

        checkpoint_path = tmp_path / "dc_ae.pt"
        checkpoint_path.touch()
        captured_kwargs: dict[str, object] = {}

        class FakeDCAEInterface:
            spatial_compression_factor = 32
            temporal_compression_factor = 4
            model = SimpleNamespace(cfg=SimpleNamespace(num_pad_frames=7))

            def __init__(self, **kwargs: object) -> None:
                captured_kwargs.update(kwargs)

        module_name = "cosmos_framework.runtime.manifests.tokenizer"
        fake_module = ModuleType(module_name)
        setattr(fake_module, "DCAE4x32x32Interface", FakeDCAEInterface)
        monkeypatch.setitem(sys.modules, module_name, fake_module)

        runner = load_dc_ae_runner(
            str(checkpoint_path),
            device=torch.device("cpu"),
            s3_credential=None,
            model_name="dc_ae_test",
        )

        assert captured_kwargs["checkpoint_path"] == str(checkpoint_path)
        assert "bucket_name" not in captured_kwargs
        assert runner.model_name == "dc_ae_test"

    def test_evaluate_tokenbench_caps_rfvd_inputs_to_300_frames(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """TokenBench rFVD inputs should follow the official 300-frame cap."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module

        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._compute_uniae_tokenbench_frame_cds",
            lambda _model, _dense_runtime, videos: (0.0, sum(video.shape[0] for video in videos), 320),
        )

        original_video = torch.zeros(320, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        reconstructed_video = torch.ones(320, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        reconstruction_marker = object()
        recorded_lengths: list[int] = []

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

            def has_cls_token(self) -> bool:
                return False

            def extract_first_token(self) -> tuple[None, "FakeSparseTensor"]:
                return None, self

            def replace(self, _value: object) -> "FakeSparseTensor":
                return self

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False

            def encode(self, x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                assert normalize is True
                return x, None, None

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                assert training is False
                return SimpleNamespace(sample=reconstruction_marker)

        class FakeFVDMetric:
            def update(self, videos: torch.Tensor, real: bool) -> None:
                del real
                recorded_lengths.append(int(videos.shape[1]))

            def compute(self) -> torch.Tensor:
                return torch.tensor(1.0, dtype=torch.float32)

        def fake_sparse_to_img_list(obj: object, _patch_size: object, task_type: str) -> list[torch.Tensor]:
            assert task_type == "video_rec"
            return [reconstructed_video if obj is reconstruction_marker else original_video]

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction.get_deterministic_eval_latent",
            lambda z: z,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._sparse_latent_to_cds_grid",
            lambda _latent: torch.zeros(1, 4, 320, 1, 1),  # [B,C,T,H,W]
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_img_list",
            fake_sparse_to_img_list,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            lambda **_kwargs: {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            },
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            FakeFVDMetric,
        )

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
            },
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
            },
        ]

        results = evaluate_module.evaluate_tokenbench(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=1,
        )

        assert recorded_lengths == [300, 300, 300, 300]
        assert results["tokenbench_rfvd"] == pytest.approx(1.0)

    def test_evaluate_tokenbench_computes_rfvd_in_distributed_mode(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Distributed TokenBench eval should still compute rFVD on the accumulated global state."""
        from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate_module
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        monkeypatch.setattr(
            reconstruction_module,
            "_compute_uniae_tokenbench_frame_cds",
            lambda _model, _dense_runtime, videos: (0.0, sum(video.shape[0] for video in videos), 8),
        )

        original_video = torch.zeros(8, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        reconstructed_video = torch.ones(8, 3, 8, 8, dtype=torch.float32)  # [T,C,H,W]
        reconstruction_marker = object()
        rfvd_compute_calls: list[bool] = []
        reduced_tensors: list[torch.Tensor] = []

        class FakeSparseTensor:
            def __init__(self, feats: torch.Tensor, coords: torch.Tensor) -> None:
                self.feats = feats  # [N,C]
                self.coords = coords  # [N,D]

            def has_cls_token(self) -> bool:
                return False

            def extract_first_token(self) -> tuple[None, "FakeSparseTensor"]:
                return None, self

            def replace(self, _value: object) -> "FakeSparseTensor":
                return self

        class FakeNetwork:
            def __init__(self) -> None:
                self.patch_size = (1, 16, 16)
                self.config = SimpleNamespace(use_decoder=True)
                self.use_quantizer = False

            def encode(self, x: FakeSparseTensor, normalize: bool = True) -> tuple[FakeSparseTensor, None, None]:
                assert normalize is True
                return x, None, None

            def decode(self, _latent: FakeSparseTensor, training: bool = False) -> SimpleNamespace:
                assert training is False
                return SimpleNamespace(sample=reconstruction_marker)

        class FakeFVDMetric:
            all_update_calls: list[tuple[int, bool]] = []

            def __init__(self) -> None:
                self.update_calls: list[tuple[int, bool]] = []

            def update(self, videos: torch.Tensor, real: bool) -> None:
                update = (int(videos.shape[1]), real)
                self.update_calls.append(update)
                FakeFVDMetric.all_update_calls.append(update)

            def compute(self) -> torch.Tensor:
                rfvd_compute_calls.append(True)
                return torch.tensor(2.5, dtype=torch.float32)

        def fake_sparse_to_img_list(obj: object, _patch_size: object, task_type: str) -> list[torch.Tensor]:
            assert task_type == "video_rec"
            return [reconstructed_video if obj is reconstruction_marker else original_video]

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            del op
            reduced_tensors.append(tensor.clone())
            if tuple(tensor.shape) == (2,):
                tensor[0] = 2
                tensor[1] = 2

        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor.SparseTensor",
            FakeSparseTensor,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction.get_deterministic_eval_latent",
            lambda z: z,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction._sparse_latent_to_cds_grid",
            lambda _latent: torch.zeros(1, 4, 8, 1, 1),  # [B,C,T,H,W]
        )
        monkeypatch.setattr(
            "cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion.sparse_to_img_list",
            fake_sparse_to_img_list,
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.get_tokenbench_lpips_model",
            lambda _device: object(),
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics.summarize_tokenbench_batch_metrics",
            lambda **_kwargs: {
                "psnr": {"sum": 30.0, "count": 1},
                "ssim": {"sum": 0.8, "count": 1},
                "lpips": {"sum": 0.2, "count": 1},
            },
        )
        monkeypatch.setattr(
            "cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics.FVDMetric",
            FakeFVDMetric,
        )
        monkeypatch.setattr(reconstruction_module.dist, "barrier", lambda: None)
        monkeypatch.setattr(reconstruction_module.dist, "all_reduce", fake_all_reduce)

        model = SimpleNamespace(
            config=SimpleNamespace(precision="float32"),
            network=FakeNetwork(),
        )
        dataloader = [
            {
                "feats": torch.zeros(1, 4, dtype=torch.float32),  # [N,C]
                "coords": torch.zeros(1, 5, dtype=torch.int32),  # [N,D]
            }
        ]

        results = evaluate_module.evaluate_tokenbench(
            model=model,
            dataloader=dataloader,
            device=torch.device("cpu"),
            world_size=2,
        )

        assert rfvd_compute_calls == [True]
        assert len(reduced_tensors) == 4
        assert tuple(reduced_tensors[0].shape) == (3,)
        assert tuple(reduced_tensors[1].shape) == (9,)
        assert tuple(reduced_tensors[2].shape) == (2,)
        assert tuple(reduced_tensors[3].shape) == (2,)
        assert FakeFVDMetric.all_update_calls == [(8, True), (8, False)]
        assert results["tokenbench_rfvd"] == pytest.approx(2.5)

    def test_tokenbench_rfvd_guard_allows_zero_local_rank_when_global_samples_exist(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A zero-sample local rank should still enter rFVD compute when global samples exist."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        class FakeFVDMetric:
            def __init__(self) -> None:
                self.ensure_calls = 0

            def ensure_initialized(self) -> bool:
                self.ensure_calls += 1
                return True

        metric = FakeFVDMetric()

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            del op
            assert tuple(tensor.shape) == (2,)
            tensor[0] = 4
            tensor[1] = 3

        monkeypatch.setattr(reconstruction_module.dist, "all_reduce", fake_all_reduce)

        assert reconstruction_module._should_compute_tokenbench_rfvd(
            metric,
            local_video_count=0,
            device=torch.device("cpu"),
            world_size=4,
        )
        assert metric.ensure_calls == 1

    def test_tokenbench_rfvd_guard_skips_when_not_all_ranks_are_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """rFVD compute must be skipped if any rank cannot initialize the metric."""
        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            reconstruction as reconstruction_module,
        )

        class FakeFVDMetric:
            def ensure_initialized(self) -> bool:
                return False

        def fake_all_reduce(tensor: torch.Tensor, op: object | None = None) -> None:
            del op
            assert tuple(tensor.shape) == (2,)
            tensor[0] = 1
            tensor[1] = 2

        monkeypatch.setattr(reconstruction_module.dist, "all_reduce", fake_all_reduce)

        assert not reconstruction_module._should_compute_tokenbench_rfvd(
            FakeFVDMetric(),
            local_video_count=1,
            device=torch.device("cpu"),
            world_size=2,
        )
