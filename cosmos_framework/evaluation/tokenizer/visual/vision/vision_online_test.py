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

"""Bounded online vision-canary configuration and aggregation regressions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback
from cosmos_framework.evaluation.tokenizer import model_runners
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    WAN2PT2_PINNED_CHECKPOINT,
    WAN2PT2_PINNED_CHECKPOINT_SHA256,
)
from cosmos_framework.evaluation.tokenizer.visual.vision import cli as vision_cli
from cosmos_framework.evaluation.tokenizer.visual.vision import data as vision_data
from cosmos_framework.evaluation.tokenizer.visual.vision import online as online_module
from cosmos_framework.evaluation.tokenizer.visual.vision import runner as vision_runner
from cosmos_framework.evaluation.tokenizer.visual.vision.cli import (
    _validate_vision_artifact_payload,
    _verify_vision_checkpoint_identity_unchanged,
    _verify_vision_source_config_identity_unchanged,
    _vision_completion_metadata,
)
from cosmos_framework.evaluation.tokenizer.visual.vision.coverage import validate_vision_task_coverage
from cosmos_framework.evaluation.tokenizer.visual.vision.data import (
    BUNDLE_MANIFEST_SHA256,
    BUNDLE_SHA256_MANIFEST_SHA256,
    TASKS,
    BundleItem,
    resolve_bundle,
    sync_bundle_from_mirror,
    sync_bundle_items_from_mirror,
)
from cosmos_framework.evaluation.tokenizer.visual.vision.online import (
    VISION_ONLINE_METRIC_PREFIX,
    _summarize_online_records,
    _validate_model_blind_selection,
    load_online_canary_selection,
    run_online_vision_canary,
)
from cosmos_framework.evaluation.tokenizer.visual.vision.runner import (
    TaskImageReconstructor,
    _materialize_verified_checkpoint,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _reportable_source_identity() -> dict[str, object]:
    """Return a clean, commit-bound source identity for reportability tests."""
    return {
        "git_commit": "c" * 40,
        "worktree_state": "clean",
        "worktree_dirty": False,
        "worktree_source": "repository",
    }


def _reportable_run_provenance(checkpoint_iteration: int = 50_000) -> dict[str, object]:
    """Return complete standalone producing-run identity for reportability tests."""
    return {
        "checkpoint_iteration": checkpoint_iteration,
        "checkpoint_iteration_source": "cli",
        "checkpoint_iteration_issue": None,
        "output_path": "/workspace/results.json",
        "job_id": "slurm-123",
        "job_id_source": "cli",
    }


def _reportable_vision_uniae_result() -> dict[str, object]:
    """Return standalone-vision metadata satisfying the canonical compute contract."""
    return {
        "recon_model": "uniae",
        "checkpoint_identity": {"kind": "test", "identity_sha256": "a" * 64},
        "checkpoint_loader_verified_sha256": "d" * 64,
        "checkpoint_loader_verified_sha256_by_rank": ["d" * 64],
        "world_size": 1,
        "precision": "float32",
        "parameter_precision": "float32",
        "tf32_enabled": True,
        "use_ema": True,
        "checkpoint_weights_requested": "ema",
        "checkpoint_weights_loaded": "ema",
        "config": "config.py",
        "config_identity": {
            "path": "config.py",
            "resolved_path": "/workspace/config.py",
            "size": 1,
            "sha256": "b" * 64,
        },
        "source_identity": _reportable_source_identity(),
        **_reportable_run_provenance(),
        "source_bundle_manifest_sha256": BUNDLE_MANIFEST_SHA256,
        "source_bundle_sha256_manifest_sha256": BUNDLE_SHA256_MANIFEST_SHA256,
    }


def test_standalone_vision_completion_requires_full_data_and_compute_contract() -> None:
    """Subsets and non-reportable UniAE execution cannot claim standalone completion."""
    canonical_args = SimpleNamespace(
        selection_manifest=None,
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = _reportable_vision_uniae_result()

    completion = _vision_completion_metadata(canonical_args, list(TASKS), None, result)
    assert completion["status"] == "complete"

    subset_completion = _vision_completion_metadata(canonical_args, ["depth"], ["nyuv2"], result)
    assert subset_completion["status"] == "partial"
    assert subset_completion["partial_reasons"][:2] == ["task subset=['depth']", "benchmark subset=['nyuv2']"]

    nonreportable_result = {**result, "precision": "bfloat16", "use_ema": False}
    nonreportable_completion = _vision_completion_metadata(
        canonical_args,
        list(TASKS),
        None,
        nonreportable_result,
    )
    assert nonreportable_completion["status"] == "partial"
    assert any(
        str(reason).startswith("non_reportable_compute_contract:")
        for reason in nonreportable_completion["partial_reasons"]
    )


def test_standalone_vision_selection_uses_source_digests_and_remains_partial() -> None:
    """An exact canary selection cannot inherit the full-bundle completion identity."""
    args = SimpleNamespace(
        selection_manifest="canary.json",
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = {
        **_reportable_vision_uniae_result(),
        "source_bundle_manifest_sha256": "b" * 64,
        "source_bundle_sha256_manifest_sha256": "c" * 64,
    }

    completion = _vision_completion_metadata(args, list(TASKS), None, result)

    assert completion["status"] == "partial"
    assert completion["partial_reasons"][:3] == [
        "selection manifest=canary.json",
        "noncanonical source bundle manifest",
        "noncanonical source bundle content manifest",
    ]


def test_standalone_vision_unpinned_wan_checkpoint_remains_partial() -> None:
    """Wan vision results require both the canonical URI and verified checkpoint content digest."""
    args = SimpleNamespace(
        selection_manifest=None,
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = {
        "recon_model": "wan2pt2",
        "checkpoint_identity": {"kind": "s3_object", "identity_sha256": "a" * 64},
        "precision": "bfloat16",
        "parameter_precision": "bfloat16",
        "inference_backend": "wan_native_dense",
        "checkpoint_path": "s3://example/unpinned.pth",
        "config": None,
        "config_identity": None,
        "source_identity": _reportable_source_identity(),
        **_reportable_run_provenance(0),
        "source_bundle_manifest_sha256": BUNDLE_MANIFEST_SHA256,
        "source_bundle_sha256_manifest_sha256": BUNDLE_SHA256_MANIFEST_SHA256,
    }

    completion = _vision_completion_metadata(args, list(TASKS), None, result)

    assert completion["status"] == "partial"
    assert any(str(reason).startswith("non_reportable_compute_contract:") for reason in completion["partial_reasons"])


def test_standalone_vision_wan_uses_separate_loader_verified_digest() -> None:
    """A remote Wan identity remains observed metadata while its loader verification is recorded separately."""
    args = SimpleNamespace(
        selection_manifest=None,
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = {
        "recon_model": "wan2pt2",
        "checkpoint_identity": {"kind": "s3_object", "identity_sha256": "a" * 64},
        "expected_checkpoint_sha256": WAN2PT2_PINNED_CHECKPOINT_SHA256,
        "checkpoint_loader_verified_sha256": WAN2PT2_PINNED_CHECKPOINT_SHA256,
        "checkpoint_loader_verified_sha256_by_rank": [WAN2PT2_PINNED_CHECKPOINT_SHA256],
        "world_size": 1,
        "precision": "bfloat16",
        "parameter_precision": "bfloat16",
        "inference_backend": "wan_native_dense",
        "checkpoint_path": WAN2PT2_PINNED_CHECKPOINT,
        "config": None,
        "config_identity": None,
        "source_identity": _reportable_source_identity(),
        **_reportable_run_provenance(0),
        "source_bundle_manifest_sha256": BUNDLE_MANIFEST_SHA256,
        "source_bundle_sha256_manifest_sha256": BUNDLE_SHA256_MANIFEST_SHA256,
    }

    completion = _vision_completion_metadata(args, list(TASKS), None, result)

    assert "sha256" not in result["checkpoint_identity"]
    assert completion["status"] == "complete"


def test_standalone_vision_rejects_malformed_checkpoint_identity_sha256() -> None:
    """A non-digest checkpoint identity cannot make a standalone vision artifact complete."""
    args = SimpleNamespace(
        selection_manifest=None,
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = _reportable_vision_uniae_result()
    result["checkpoint_identity"] = {"kind": "test", "identity_sha256": "not-a-sha256"}

    completion = _vision_completion_metadata(args, list(TASKS), None, result)

    assert completion["status"] == "partial"
    assert any("immutable checkpoint identity" in str(reason) for reason in completion["partial_reasons"])


def test_standalone_vision_checkpoint_identity_change_fails_closed() -> None:
    """A checkpoint mutation detected after loading or evaluation prevents artifact publication."""
    before = {"kind": "local_file", "identity_sha256": "a" * 64, "sha256": "b" * 64}
    after = {"kind": "local_file", "identity_sha256": "c" * 64, "sha256": "d" * 64}

    with pytest.raises(RuntimeError, match="changed during evaluation"):
        _verify_vision_checkpoint_identity_unchanged(before, after, phase="during evaluation")


def test_expected_checkpoint_sha256_does_not_mask_observed_local_mutation(tmp_path: Path) -> None:
    """Expected content identity remains separate from local bytes observed before and after loading."""
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"AAAA")
    args = SimpleNamespace(
        checkpoint=str(checkpoint_path),
        s3_credential=None,
        expected_checkpoint_sha256="f" * 64,
    )
    before = vision_cli._resolve_vision_checkpoint_identity(args)

    checkpoint_path.write_bytes(b"BBBB")
    after = vision_cli._resolve_vision_checkpoint_identity(args)

    assert before["sha256"] == hashlib.sha256(b"AAAA").hexdigest()
    assert after["sha256"] == hashlib.sha256(b"BBBB").hexdigest()
    assert before["sha256"] != args.expected_checkpoint_sha256
    with pytest.raises(RuntimeError, match="changed during evaluation"):
        _verify_vision_checkpoint_identity_unchanged(before, after, phase="during evaluation")


def test_vision_loader_consumes_private_snapshot_during_source_aba_swap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The model loader sees verified snapshot bytes while the mutable source performs an ABA swap."""
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"AAAA")
    expected_sha256 = hashlib.sha256(b"AAAA").hexdigest()
    monkeypatch.setattr(
        vision_runner,
        "_materialize_verified_checkpoint",
        lambda *_args, **_kwargs: str(checkpoint_path),
    )

    observed: dict[str, object] = {}

    def mutate_during_load(snapshot_path: str, **_kwargs: object) -> SimpleNamespace:
        checkpoint_path.write_bytes(b"BBBB")
        observed["snapshot_path"] = snapshot_path
        observed["snapshot_bytes"] = Path(snapshot_path).read_bytes()
        observed["snapshot_exists_during_load"] = Path(snapshot_path).is_file()
        checkpoint_path.write_bytes(b"AAAA")
        return SimpleNamespace()

    monkeypatch.setattr(vision_runner, "load_wan2pt2_runner", mutate_during_load)

    reconstructor = vision_runner.load_reconstructor(
        "wan2pt2",
        str(checkpoint_path),
        device=torch.device("cpu"),
        s3_credential=None,
        expected_checkpoint_sha256=expected_sha256,
    )

    assert observed["snapshot_path"] != str(checkpoint_path)
    assert Path(str(observed["snapshot_path"])).name == checkpoint_path.name
    assert Path(str(observed["snapshot_path"])).parent.name == expected_sha256
    assert observed["snapshot_bytes"] == b"AAAA"
    assert observed["snapshot_exists_during_load"] is True
    assert not Path(str(observed["snapshot_path"])).exists()
    assert checkpoint_path.read_bytes() == b"AAAA"
    assert reconstructor.checkpoint_loader_verified_sha256 == expected_sha256


def test_vision_loader_consumes_content_bound_private_dcp_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A local DCP tree is byte-bound before its private snapshot reaches the model loader."""
    checkpoint_path = tmp_path / "iter_000050000"
    checkpoint_path.mkdir()
    (checkpoint_path / ".metadata").write_bytes(b"metadata")
    shard_path = checkpoint_path / "__0_0.distcp"
    shard_path.write_bytes(b"AAAA")
    checkpoint_identity = vision_cli.resolve_evaluation_checkpoint_identity(str(checkpoint_path), None)
    expected_sha256 = checkpoint_identity["tree_sha256"]
    assert isinstance(expected_sha256, str)

    observed: dict[str, object] = {}

    def mutate_during_load(snapshot_path: str, **_kwargs: object) -> SimpleNamespace:
        shard_path.write_bytes(b"BBBB")
        observed["snapshot_path"] = snapshot_path
        observed["snapshot_shard"] = (Path(snapshot_path) / "__0_0.distcp").read_bytes()
        observed["snapshot_is_directory"] = Path(snapshot_path).is_dir()
        shard_path.write_bytes(b"AAAA")
        return SimpleNamespace()

    monkeypatch.setattr(vision_runner, "load_wan2pt2_runner", mutate_during_load)
    reconstructor = vision_runner.load_reconstructor(
        "wan2pt2",
        str(checkpoint_path),
        device=torch.device("cpu"),
        s3_credential=None,
        expected_checkpoint_sha256=expected_sha256,
    )

    assert observed["snapshot_path"] != str(checkpoint_path)
    assert Path(str(observed["snapshot_path"])).name == checkpoint_path.name
    assert Path(str(observed["snapshot_path"])).parent.name == expected_sha256
    assert observed["snapshot_shard"] == b"AAAA"
    assert observed["snapshot_is_directory"] is True
    assert not Path(str(observed["snapshot_path"])).exists()
    assert shard_path.read_bytes() == b"AAAA"
    assert reconstructor.checkpoint_loader_verified_sha256 == expected_sha256


def test_vision_loader_rejects_dcp_snapshot_not_matching_preload_tree_identity(tmp_path: Path) -> None:
    """A DCP mutation before snapshotting cannot be hidden by a later source restoration."""
    checkpoint_path = tmp_path / "iter_000050000"
    checkpoint_path.mkdir()
    shard_path = checkpoint_path / "__0_0.distcp"
    shard_path.write_bytes(b"AAAA")
    checkpoint_identity = vision_cli.resolve_evaluation_checkpoint_identity(str(checkpoint_path), None)
    expected_sha256 = checkpoint_identity["tree_sha256"]
    assert isinstance(expected_sha256, str)
    shard_path.write_bytes(b"BBBB")

    with pytest.raises(ValueError, match="private loader snapshot"):
        with vision_runner._private_verified_checkpoint_snapshot(
            str(checkpoint_path),
            expected_sha256=expected_sha256,
            s3_credential=None,
        ):
            pass


def test_standalone_vision_source_or_config_change_fails_closed() -> None:
    """Source and config identities captured before loading are rechecked after evaluation."""
    before = {
        "source_identity": _reportable_source_identity(),
        "config_identity": {"path": "config.py", "sha256": "a" * 64},
    }
    after = {
        "source_identity": {**_reportable_source_identity(), "worktree_state": "dirty", "worktree_dirty": True},
        "config_identity": {"path": "config.py", "sha256": "b" * 64},
    }

    with pytest.raises(RuntimeError, match="Changed identities: .*config_identity.*source_identity"):
        _verify_vision_source_config_identity_unchanged(before, after, phase="during evaluation")


def test_standalone_vision_requires_identical_loader_snapshot_digest_on_every_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A distributed artifact cannot combine metrics produced by different checkpoint bytes."""
    local_digest = "a" * 64

    def gather_matching_digests(output: list[object | None], digest: str | None) -> None:
        assert digest == local_digest
        output[:] = [local_digest, local_digest, local_digest]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_matching_digests)

    assert vision_cli._coordinated_validate_loader_checkpoint_digest(local_digest, world_size=3) == (
        local_digest,
        [local_digest, local_digest, local_digest],
    )


def test_standalone_vision_rejects_loader_snapshot_digest_disagreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An S3-prefix ABA race that gives ranks different trees fails before task evaluation."""
    local_digest = "a" * 64
    remote_digest = "b" * 64

    def gather_mismatched_digests(output: list[object | None], digest: str | None) -> None:
        assert digest == local_digest
        output[:] = [local_digest, remote_digest]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_mismatched_digests)

    with pytest.raises(RuntimeError, match="differs across distributed vision-evaluation ranks"):
        vision_cli._coordinated_validate_loader_checkpoint_digest(local_digest, world_size=2)


def test_vision_private_snapshot_preserves_default_dcae_architecture_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """DC-AE continues to infer its registered architecture from the original checkpoint basename."""
    model_name = model_runners._infer_dcae_model_name("", None)
    checkpoint_path = tmp_path / f"{model_name}.pt"
    checkpoint_path.write_bytes(b"dc-ae checkpoint")
    observed: dict[str, object] = {}

    def infer_from_snapshot(
        snapshot_path: str,
        *,
        model_name: str | None,
        **_kwargs: object,
    ) -> SimpleNamespace:
        observed["snapshot_path"] = snapshot_path
        resolved_model_name = model_runners._infer_dcae_model_name(snapshot_path, model_name)
        return SimpleNamespace(model_name=resolved_model_name)

    monkeypatch.setattr(vision_runner, "load_dc_ae_runner", infer_from_snapshot)

    reconstructor = vision_runner.load_reconstructor(
        "dc_ae",
        str(checkpoint_path),
        device=torch.device("cpu"),
        s3_credential=None,
    )

    assert Path(str(observed["snapshot_path"])).name == checkpoint_path.name
    assert reconstructor.resolved_model_name == model_name


def test_standalone_vision_completion_requires_source_and_config_identity() -> None:
    """Compute-valid standalone results remain partial without immutable execution provenance."""
    args = SimpleNamespace(
        selection_manifest=None,
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = _reportable_vision_uniae_result()
    result.pop("source_identity")
    result.pop("config_identity")

    completion = _vision_completion_metadata(args, list(TASKS), None, result)

    assert completion["status"] == "partial"
    assert any("non_reportable_source_identity" in str(reason) for reason in completion["partial_reasons"])
    assert any("non_reportable_config_identity" in str(reason) for reason in completion["partial_reasons"])


def test_standalone_vision_completion_requires_producing_run_identity() -> None:
    """Missing iteration, output, or producing job provenance keeps the artifact partial."""
    args = SimpleNamespace(
        selection_manifest=None,
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = _reportable_vision_uniae_result()
    for key in ("checkpoint_iteration", "output_path", "job_id"):
        result.pop(key)

    completion = _vision_completion_metadata(args, list(TASKS), None, result)

    assert completion["status"] == "partial"
    assert any("non_reportable_run_provenance" in str(reason) for reason in completion["partial_reasons"])


def test_standalone_vision_completion_requires_auditable_per_rank_loader_digests() -> None:
    """A common digest without a matching entry for every rank remains non-reportable."""
    args = SimpleNamespace(
        selection_manifest=None,
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = _reportable_vision_uniae_result()
    result["world_size"] = 2
    result["checkpoint_loader_verified_sha256_by_rank"] = ["d" * 64, "e" * 64]

    completion = _vision_completion_metadata(args, list(TASKS), None, result)

    assert completion["status"] == "partial"
    assert any("identical checkpoint bytes on every rank" in str(reason) for reason in completion["partial_reasons"])


def test_standalone_vision_coordinated_identity_resolution_detects_load_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-load and post-load checkpoint snapshots expose a model-loading provenance race."""
    identities = iter(
        [
            {"kind": "local_file", "identity_sha256": "a" * 64, "sha256": "b" * 64},
            {"kind": "local_file", "identity_sha256": "c" * 64, "sha256": "d" * 64},
        ]
    )
    monkeypatch.setattr(vision_cli, "_resolve_vision_checkpoint_identity", lambda _args: next(identities))
    args = SimpleNamespace(checkpoint="checkpoint.pt", s3_credential=None, expected_checkpoint_sha256=None)

    before = vision_cli._coordinated_resolve_vision_checkpoint_identity(args, world_size=1)
    after = vision_cli._coordinated_resolve_vision_checkpoint_identity(args, world_size=1)

    with pytest.raises(RuntimeError, match="changed while loading the model"):
        _verify_vision_checkpoint_identity_unchanged(before, after, phase="while loading the model")


def test_standalone_vision_dcae_uses_inferred_runner_model_name() -> None:
    """The default DC-AE path exposes the architecture name inferred by its loader."""
    fake_runner = SimpleNamespace(model_name="dc-ae-f32c32-sana-1.0")
    reconstructor = TaskImageReconstructor(
        fake_runner,  # type: ignore[arg-type]
        spatial_factor=32,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    args = SimpleNamespace(
        selection_manifest=None,
        limit=0,
        depth_sparse_protocol="completed",
        seg_decode="guarded",
    )
    result = {
        "recon_model": "dc_ae",
        "checkpoint_identity": {"kind": "local_file", "identity_sha256": "a" * 64, "sha256": "b" * 64},
        "checkpoint_loader_verified_sha256": "b" * 64,
        "checkpoint_loader_verified_sha256_by_rank": ["b" * 64],
        "world_size": 1,
        "precision": "bfloat16",
        "parameter_precision": "bfloat16",
        "inference_backend": "dc_ae_native_dense",
        "dcae_model_name": reconstructor.resolved_model_name,
        "config": None,
        "config_identity": None,
        "source_identity": _reportable_source_identity(),
        **_reportable_run_provenance(0),
        "source_bundle_manifest_sha256": BUNDLE_MANIFEST_SHA256,
        "source_bundle_sha256_manifest_sha256": BUNDLE_SHA256_MANIFEST_SHA256,
    }

    completion = _vision_completion_metadata(args, list(TASKS), None, result)

    assert reconstructor.resolved_model_name == "dc-ae-f32c32-sana-1.0"
    assert completion["status"] == "complete"


def test_standalone_vision_rejects_nonfinite_aggregate_before_completion() -> None:
    """Finite records whose mean overflows cannot be serialized or marked complete."""
    items = [BundleItem("depth", "nyuv2", "sample-a"), BundleItem("depth", "nyuv2", "sample-b")]
    records = [
        {
            "benchmark": "nyuv2",
            "key": item.key,
            "completed": False,
            "codec_n": 10,
            "codec_d1": 1.0,
            "codec_absrel": 1e308,
            "tok_n": 10,
            "tok_d1": 0.9,
            "tok_absrel": 1e308,
        }
        for item in items
    ]
    manifest = validate_vision_task_coverage("depth", items, records)
    with np.errstate(over="ignore"):
        depth_payload = vision_cli.summarize_depth(records, "completed")
    depth_payload["records"] = records
    result: dict[str, object] = {
        "sample_manifests": {"depth": manifest},
        "depth_sparse_protocol": "completed",
        "depth": depth_payload,
    }

    assert depth_payload["summary"]["tok_absrel_mean"] == float("inf")
    with pytest.raises(ValueError, match=r"non-finite value at results\.depth\."):
        _validate_vision_artifact_payload(result, ["depth"])


def test_standalone_vision_requires_every_task_aggregate() -> None:
    """A finite but incomplete task summary cannot reach completion assignment."""
    item = BundleItem("depth", "nyuv2", "sample-a")
    record = {
        "benchmark": "nyuv2",
        "key": item.key,
        "completed": False,
        "codec_n": 10,
        "codec_d1": 1.0,
        "codec_absrel": 0.0,
        "tok_n": 10,
        "tok_d1": 0.9,
        "tok_absrel": 0.1,
    }
    manifest = validate_vision_task_coverage("depth", [item], [record])
    depth_payload = vision_cli.summarize_depth([record], "completed")
    depth_payload["records"] = [record]
    del depth_payload["per_benchmark"]["nyuv2"]["codec_d1"]
    result: dict[str, object] = {
        "sample_manifests": {"depth": manifest},
        "depth_sparse_protocol": "completed",
        "depth": depth_payload,
    }

    with pytest.raises(ValueError, match="aggregates do not exactly match their published records"):
        _validate_vision_artifact_payload(result, ["depth"])


def test_standalone_vision_rejects_aggregates_forged_independently_of_records() -> None:
    """Published counts and means must be exactly recomputable from manifest-bound records."""
    item = BundleItem("depth", "nyuv2", "sample-a")
    record = {
        "benchmark": "nyuv2",
        "key": item.key,
        "completed": False,
        "codec_n": 10,
        "codec_d1": 1.0,
        "codec_absrel": 0.0,
        "tok_n": 10,
        "tok_d1": 0.9,
        "tok_absrel": 0.1,
    }
    depth_payload = vision_cli.summarize_depth([record], "completed")
    depth_payload["records"] = [record]
    depth_payload["per_benchmark"]["nyuv2"]["n"] = 999
    depth_payload["per_benchmark"]["nyuv2"]["tok_d1"] = 0.1
    result: dict[str, object] = {
        "sample_manifests": {"depth": validate_vision_task_coverage("depth", [item], [record])},
        "depth_sparse_protocol": "completed",
        "depth": depth_payload,
    }

    with pytest.raises(ValueError, match="aggregates do not exactly match their published records"):
        _validate_vision_artifact_payload(result, ["depth"])


def test_standalone_vision_accepts_complete_finite_aggregate_schema() -> None:
    """Current depth, normal, and segmentation summaries satisfy the publication validator."""
    depth_item = BundleItem("depth", "nyuv2", "depth-a")
    depth_record = {
        "benchmark": "nyuv2",
        "key": depth_item.key,
        "completed": False,
        "codec_n": 10,
        "codec_d1": 1.0,
        "codec_absrel": 0.0,
        "tok_n": 10,
        "tok_d1": 0.9,
        "tok_absrel": 0.1,
    }
    normal_item = BundleItem("normal", "nyuv2", "normal-a")
    normal_record: dict[str, object] = {
        "benchmark": "nyuv2",
        "key": normal_item.key,
        "codec_n": 10,
        "codec_mean_deg": 1.0,
        "codec_median_deg": 1.0,
        "tok_n": 10,
        "tok_mean_deg": 2.0,
        "tok_median_deg": 2.0,
    }
    for tag in ("codec", "tok"):
        for threshold in (11.25, 22.5, 30.0):
            normal_record[f"{tag}_within_{threshold}"] = 0.9
    seg_item = BundleItem("seg", "ade20k", "seg-a")
    seg_record = {
        "benchmark": "ade20k",
        "num_classes": 1,
        "n_images": 1,
        "sample_keys": [seg_item.key],
        "codec_cm": [[10]],
        "codec_fn": [0],
        "tok_cm": [[9]],
        "tok_fn": [1],
    }
    depth_payload = vision_cli.summarize_depth([depth_record], "completed")
    depth_payload["records"] = [depth_record]
    normal_payload = vision_cli.summarize_normal([normal_record])
    normal_payload["records"] = [normal_record]
    seg_payload = vision_cli.summarize_seg([seg_record])
    seg_payload["records"] = [seg_record]
    result: dict[str, object] = {
        "sample_manifests": {
            "depth": validate_vision_task_coverage("depth", [depth_item], [depth_record]),
            "normal": validate_vision_task_coverage("normal", [normal_item], [normal_record]),
            "seg": validate_vision_task_coverage("seg", [seg_item], [seg_record]),
        },
        "depth_sparse_protocol": "completed",
        "depth": depth_payload,
        "normal": normal_payload,
        "seg": seg_payload,
    }

    _validate_vision_artifact_payload(result, ["depth", "normal", "seg"])


def test_wan2pt2_online_canary_reference_matches_contract() -> None:
    reference_path = Path(__file__).parents[0] / "wan2pt2_online_canary_v1.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))

    assert reference["label"] == "wan2.2 baseline"
    assert reference["checkpoint_sha256"] == "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"
    assert reference["precision"] == "bfloat16"
    assert reference["sample_count"] == 240
    assert reference["source_bundle_manifest_sha256"] == (
        "5b9cf3d905f74b7ac2c68071f2b07da922b119da84a35eb4e8649b04ec99cd27"
    )
    assert reference["source_bundle_sha256_manifest_sha256"] == (
        "540fc7b5baee1758425d18ebc5d8fc5dba3c6a2bbe0526454ed84099c4b854f2"
    )
    assert reference["metrics"] == {
        f"{VISION_ONLINE_METRIC_PREFIX}/depth/d1": 0.9849913607944507,
        f"{VISION_ONLINE_METRIC_PREFIX}/depth/absrel": 0.06576426614309235,
        f"{VISION_ONLINE_METRIC_PREFIX}/normal/mean_deg": 6.159581430256367,
        f"{VISION_ONLINE_METRIC_PREFIX}/seg/ade20k_miou": 97.88299421133608,
        f"{VISION_ONLINE_METRIC_PREFIX}/seg/cityscapes_miou": 98.81387381300884,
    }


def test_online_canary_selection_is_model_blind_and_stratified() -> None:
    items, source_manifest_sha256, source_sha256_manifest_sha256 = load_online_canary_selection()

    assert len(items) == 240
    assert source_manifest_sha256 == "5b9cf3d905f74b7ac2c68071f2b07da922b119da84a35eb4e8649b04ec99cd27"
    assert source_sha256_manifest_sha256 == "540fc7b5baee1758425d18ebc5d8fc5dba3c6a2bbe0526454ed84099c4b854f2"
    counts = Counter((item.task, item.benchmark) for item in items)
    assert counts == {
        ("depth", "nyuv2"): 16,
        ("depth", "kitti"): 16,
        ("depth", "eth3d"): 16,
        ("depth", "diode_indoor"): 16,
        ("depth", "ibims"): 16,
        ("depth", "diode_outdoor"): 16,
        ("normal", "nyuv2"): 16,
        ("normal", "scannet"): 16,
        ("normal", "ibims"): 16,
        ("normal", "vkitti"): 16,
        ("normal", "diode_indoor"): 16,
        ("seg", "ade20k"): 32,
        ("seg", "cityscapes"): 32,
    }


def test_online_canary_rejects_a_model_biased_item_substitution() -> None:
    class FakeBundle:
        manifest: dict[str, dict[str, dict[str, list[str]]]] = {
            "items": {"depth": {"nyuv2": [f"key-{index}" for index in range(20)]}}
        }

    source_keys = FakeBundle.manifest["items"]["depth"]["nyuv2"]
    ranked = sorted(
        source_keys,
        key=lambda key: (
            hashlib.sha256(f"uniae-s3-vision-canary-v1:depth:nyuv2:{key}".encode()).digest(),
            key,
        ),
    )
    valid_items = [BundleItem("depth", "nyuv2", key) for key in ranked[:4]]
    _validate_model_blind_selection(FakeBundle(), valid_items)  # type: ignore[arg-type]

    biased_items = [*valid_items[:-1], BundleItem("depth", "nyuv2", ranked[-1])]
    with pytest.raises(ValueError, match="not the pinned model-blind hash selection"):
        _validate_model_blind_selection(FakeBundle(), biased_items)  # type: ignore[arg-type]


def test_online_canary_summarizes_only_five_absolute_metrics() -> None:
    depth_benchmarks = ("nyuv2", "kitti", "eth3d", "diode_indoor", "ibims", "diode_outdoor")
    normal_benchmarks = ("nyuv2", "scannet", "ibims", "vkitti", "diode_indoor")
    depth_records = [
        {
            "benchmark": benchmark,
            "key": benchmark,
            "completed": benchmark in {"kitti", "eth3d"},
            "codec_d1": 1.0,
            "codec_absrel": 0.0,
            "tok_d1": 0.9 + index * 0.01,
            "tok_absrel": 0.1 - index * 0.01,
        }
        for index, benchmark in enumerate(depth_benchmarks)
    ]
    normal_records = [
        {
            "benchmark": benchmark,
            "key": benchmark,
            "codec_mean_deg": 0.0,
            "tok_mean_deg": 5.0 + index,
            "tok_within_11.25": 1.0,
            "tok_within_30.0": 1.0,
        }
        for index, benchmark in enumerate(normal_benchmarks)
    ]
    seg_records = []
    for benchmark in ("ade20k", "cityscapes"):
        confusion = np.diag([10, 20]).tolist()
        seg_records.append(
            {
                "benchmark": benchmark,
                "num_classes": 2,
                "n_images": 1,
                "codec_cm": confusion,
                "codec_fn": [0, 0],
                "tok_cm": confusion,
                "tok_fn": [0, 0],
            }
        )

    result = _summarize_online_records({"depth": depth_records, "normal": normal_records, "seg": seg_records})

    assert set(result) == {
        f"{VISION_ONLINE_METRIC_PREFIX}/depth/d1",
        f"{VISION_ONLINE_METRIC_PREFIX}/depth/absrel",
        f"{VISION_ONLINE_METRIC_PREFIX}/normal/mean_deg",
        f"{VISION_ONLINE_METRIC_PREFIX}/seg/ade20k_miou",
        f"{VISION_ONLINE_METRIC_PREFIX}/seg/cityscapes_miou",
    }
    assert result[f"{VISION_ONLINE_METRIC_PREFIX}/depth/d1"] == pytest.approx(0.925)
    assert result[f"{VISION_ONLINE_METRIC_PREFIX}/depth/absrel"] == pytest.approx(0.075)
    assert result[f"{VISION_ONLINE_METRIC_PREFIX}/normal/mean_deg"] == pytest.approx(7.0)
    assert result[f"{VISION_ONLINE_METRIC_PREFIX}/seg/ade20k_miou"] == pytest.approx(100.0)
    assert result[f"{VISION_ONLINE_METRIC_PREFIX}/seg/cityscapes_miou"] == pytest.approx(100.0)


def test_vision_depth_coverage_binds_every_selected_key() -> None:
    """Depth completion requires exact keyed coverage and positive scored-pixel counts."""
    items = [BundleItem("depth", "nyuv2", "sample-b"), BundleItem("depth", "nyuv2", "sample-a")]
    records = [
        {
            "benchmark": "nyuv2",
            "key": item.key,
            "codec_n": 10,
            "codec_d1": 1.0,
            "codec_absrel": 0.0,
            "tok_n": 10,
            "tok_d1": 0.9,
            "tok_absrel": 0.1,
        }
        for item in items
    ]

    manifest = validate_vision_task_coverage("depth", items, records)

    assert manifest["sample_count"] == 2
    assert manifest["protocol_expected_sample_count"] == 2
    assert manifest["sample_keys"] == ["depth/nyuv2/sample-a", "depth/nyuv2/sample-b"]
    assert len(manifest["ordered_keys_sha256_newline_v1"]) == 64


def test_vision_depth_coverage_rejects_missing_or_invalid_records() -> None:
    """A skipped sample or zero-valid-pixel score cannot become a completed canary."""
    items = [BundleItem("depth", "nyuv2", "sample-a"), BundleItem("depth", "nyuv2", "sample-b")]
    record = {
        "benchmark": "nyuv2",
        "key": "sample-a",
        "codec_n": 10,
        "codec_d1": 1.0,
        "codec_absrel": 0.0,
        "tok_n": 10,
        "tok_d1": 0.9,
        "tok_absrel": 0.1,
    }

    with pytest.raises(ValueError, match="sample coverage mismatch"):
        validate_vision_task_coverage("depth", items, [record])

    invalid_record = {**record, "tok_n": 0}
    with pytest.raises(ValueError, match="tok_n"):
        validate_vision_task_coverage("depth", items[:1], [invalid_record])

    partial_pixel_record = {**record, "tok_n": 1}
    with pytest.raises(ValueError, match="discarded tokenizer depth pixels"):
        validate_vision_task_coverage("depth", items[:1], [partial_pixel_record])


def test_vision_normal_coverage_rejects_partially_finite_tokenizer_pixels() -> None:
    """A finite score over one tokenizer pixel cannot stand in for the full reference mask."""
    item = BundleItem("normal", "nyuv2", "sample-a")
    record: dict[str, object] = {
        "benchmark": "nyuv2",
        "key": "sample-a",
        "codec_n": 100,
        "codec_mean_deg": 5.0,
        "codec_median_deg": 4.0,
        "tok_n": 1,
        "tok_mean_deg": 6.0,
        "tok_median_deg": 5.0,
    }
    for tag in ("codec", "tok"):
        for threshold in (11.25, 22.5, 30.0):
            record[f"{tag}_within_{threshold}"] = 0.9

    with pytest.raises(ValueError, match="codec_n=100, tok_n=1"):
        validate_vision_task_coverage("normal", [item], [record])


def test_vision_segmentation_coverage_sums_rank_records_exactly() -> None:
    """Segmentation coverage is the exact sum of rank-local benchmark image counts."""
    items = [BundleItem("seg", "ade20k", f"sample-{index}") for index in range(3)]
    record = {
        "benchmark": "ade20k",
        "num_classes": 2,
        "n_images": 2,
        "sample_keys": ["sample-0", "sample-1"],
        "codec_cm": [[1, 0], [0, 1]],
        "codec_fn": [0, 0],
        "tok_cm": [[1, 0], [0, 1]],
        "tok_fn": [0, 0],
    }

    with pytest.raises(ValueError, match="sample coverage mismatch"):
        validate_vision_task_coverage("seg", items, [record])

    manifest = validate_vision_task_coverage(
        "seg",
        items,
        [{**record, "n_images": 3, "sample_keys": ["sample-0", "sample-1", "sample-2"]}],
    )
    assert manifest["sample_count"] == 3


def test_wandb_payload_keeps_vision_metrics_outside_reconstruction() -> None:
    callback = ValidationMetricsCallback()
    metric_key = f"{VISION_ONLINE_METRIC_PREFIX}/depth/d1"

    assert callback._wandb_validation_payload({metric_key: 0.98}) == {metric_key: 0.98}


def test_selected_bundle_sync_downloads_only_pinned_payloads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manifest = {
        "schema": 1,
        "items": {
            "depth": {"kitti": ["depth-key"]},
            "normal": {"nyuv2": ["normal-key"]},
            "seg": {"ade20k": ["seg-key"]},
        },
        "completed_depth_benchmarks": ["kitti"],
        "depth_codec": {"colormap": "rainbow8", "lam": 2.0, "c": 0.03, "dmax": 80.0},
        "seg_palette": {"ade20k": [[0, 0, 0], [255, 0, 0]]},
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    payload_bytes = b"payload"
    payload_relpaths = [
        "depth/kitti/depth-key.npz",
        "depth_completed/kitti/depth-key.npz",
        "normal/nyuv2/normal-key.npz",
        "seg/ade20k/seg-key.npz",
    ]
    checksum_manifest = {
        "manifest_version": "1.0",
        "files": {
            relpath: {
                "size_bytes": len(payload_bytes),
                "sha256": hashlib.sha256(payload_bytes).hexdigest(),
            }
            for relpath in payload_relpaths
        },
    }
    checksum_manifest_bytes = json.dumps(checksum_manifest, sort_keys=True).encode()
    downloaded: list[str] = []

    class FakeS3Client:
        def download_file(self, _bucket: str, key: str, local_path: str) -> None:
            relpath = key.removeprefix(f"{vision_data.REMOTE_PREFIX}/")
            downloaded.append(relpath)
            content = {
                "manifest.json": manifest_bytes,
                "sha256_manifest.json": checksum_manifest_bytes,
            }.get(relpath, payload_bytes)
            Path(local_path).write_bytes(content)

    monkeypatch.setattr(
        "cosmos_framework.evaluation.tokenizer.visual.vision.data._s3_client",
        lambda _path: FakeS3Client(),
    )
    items = [
        BundleItem("depth", "kitti", "depth-key"),
        BundleItem("normal", "nyuv2", "normal-key"),
        BundleItem("seg", "ade20k", "seg-key"),
    ]
    stale_path = tmp_path / "normal" / "nyuv2" / "normal-key.npz"
    stale_path.parent.mkdir(parents=True)
    stale_path.write_bytes(b"stale-but-nonempty")

    sync_bundle_items_from_mirror(
        tmp_path,
        None,
        items,
        source_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        source_sha256_manifest_sha256=hashlib.sha256(checksum_manifest_bytes).hexdigest(),
    )

    assert Counter(downloaded) == Counter(["manifest.json", "sha256_manifest.json", *payload_relpaths])
    assert stale_path.read_bytes() == payload_bytes


def test_full_bundle_sync_verifies_and_repairs_every_selected_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The full offline path must not accept stale-but-nonempty cache files."""
    manifest = {
        "schema": 1,
        "items": {"depth": {}, "normal": {"nyuv2": ["normal-key"]}, "seg": {}},
        "completed_depth_benchmarks": [],
        "depth_codec": {"colormap": "rainbow8", "lam": 2.0, "c": 0.03, "dmax": 80.0},
        "seg_palette": {},
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    payload_bytes = b"verified payload"
    payload_relpath = "normal/nyuv2/normal-key.npz"
    checksum_manifest = {
        "manifest_version": "1.0",
        "files": {
            payload_relpath: {
                "size_bytes": len(payload_bytes),
                "sha256": hashlib.sha256(payload_bytes).hexdigest(),
            }
        },
    }
    checksum_manifest_bytes = json.dumps(checksum_manifest, sort_keys=True).encode()
    downloaded: list[str] = []

    class FakeS3Client:
        def download_file(self, _bucket: str, key: str, local_path: str) -> None:
            relpath = key.removeprefix(f"{vision_data.REMOTE_PREFIX}/")
            downloaded.append(relpath)
            content = {
                "manifest.json": manifest_bytes,
                "sha256_manifest.json": checksum_manifest_bytes,
            }.get(relpath, payload_bytes)
            Path(local_path).write_bytes(content)

    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    checksum_manifest_sha256 = hashlib.sha256(checksum_manifest_bytes).hexdigest()
    monkeypatch.setattr(vision_data, "BUNDLE_MANIFEST_SHA256", manifest_sha256)
    monkeypatch.setattr(vision_data, "BUNDLE_SHA256_MANIFEST_SHA256", checksum_manifest_sha256)
    monkeypatch.setattr(vision_data, "_s3_client", lambda _path: FakeS3Client())
    stale_path = tmp_path / payload_relpath
    stale_path.parent.mkdir(parents=True)
    stale_path.write_bytes(b"stale-but-nonempty")

    sync_bundle_from_mirror(tmp_path, None, ["normal"])

    assert Counter(downloaded) == Counter(["manifest.json", "sha256_manifest.json", payload_relpath])
    assert stale_path.read_bytes() == payload_bytes
    assert resolve_bundle(str(tmp_path), None, ["normal"], download=False).root == tmp_path

    stale_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="payload identity mismatch"):
        resolve_bundle(str(tmp_path), None, ["normal"], download=False)


def test_checkpoint_sha256_verification_accepts_exact_file_and_rejects_mismatch(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "wan.pt"
    checkpoint_path.write_bytes(b"pinned checkpoint")
    expected_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    assert _materialize_verified_checkpoint(
        str(checkpoint_path),
        expected_sha256=expected_sha256,
        s3_credential=None,
    ) == str(checkpoint_path)
    with pytest.raises(ValueError, match="Checkpoint SHA256 mismatch"):
        _materialize_verified_checkpoint(
            str(checkpoint_path),
            expected_sha256="0" * 64,
            s3_credential=None,
        )


def test_checkpoint_sha256_verification_atomically_repairs_stale_s3_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint_bytes = b"pinned checkpoint"
    expected_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    downloads: list[str] = []

    def fake_copyfile_to_local(
        source: str,
        destination: Path,
        *,
        dst_type: str,
        backend_args: dict[str, str],
    ) -> Path:
        assert dst_type == "file"
        assert backend_args["backend"] == "s3"
        downloads.append(source)
        Path(destination).write_bytes(checkpoint_bytes)
        return Path(destination)

    monkeypatch.setattr(
        "cosmos_framework.evaluation.tokenizer.visual.vision.runner.resolve_checkpoint_cache_root",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        "cosmos_framework.evaluation.tokenizer.visual.vision.runner.easy_io.copyfile_to_local",
        fake_copyfile_to_local,
    )

    resolved = Path(
        _materialize_verified_checkpoint(
            "s3://bucket/Wan2.2_VAE.pth",
            expected_sha256=expected_sha256,
            s3_credential="credentials.secret",
        )
    )
    assert resolved.read_bytes() == checkpoint_bytes
    resolved.write_bytes(b"stale-but-nonempty")
    repaired = _materialize_verified_checkpoint(
        "s3://bucket/Wan2.2_VAE.pth",
        expected_sha256=expected_sha256,
        s3_credential="credentials.secret",
    )

    assert repaired == str(resolved)
    assert resolved.read_bytes() == checkpoint_bytes
    assert downloads == ["s3://bucket/Wan2.2_VAE.pth", "s3://bucket/Wan2.2_VAE.pth"]


def test_online_canary_synchronizes_local_reconstructor_setup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = torch.nn.Module()
    model.network = None
    task_calls: list[str] = []
    gather_calls = 0

    monkeypatch.setattr(online_module, "_distributed_rank_and_world_size", lambda: (0, 2))
    monkeypatch.setattr(
        online_module,
        "load_online_canary_selection",
        lambda _path: ([BundleItem("depth", "nyuv2", "sample")], "a" * 64, "b" * 64),
    )
    monkeypatch.setattr(online_module, "_resolve_selected_bundle", lambda *_args: object())

    def fake_all_gather_object(output: list[str | None], local_error: str | None) -> None:
        nonlocal gather_calls
        gather_calls += 1
        output[:] = [local_error, None]

    def fail_if_task_runs(*_args: object) -> list[dict[str, object]]:
        task_calls.append("called")
        return []

    monkeypatch.setattr(online_module.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(online_module, "_run_task_shard", fail_if_task_runs)

    with pytest.raises(RuntimeError, match="reconstructor setup failed on rank 0: TypeError"):
        run_online_vision_canary(model)

    assert gather_calls == 2
    assert task_calls == []


def test_online_canary_returns_every_validated_coverage_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reportable runner must be able to persist exact depth, normal, and segmentation coverage."""
    items = [
        BundleItem("depth", "nyuv2", "depth-sample"),
        BundleItem("normal", "nyuv2", "normal-sample"),
        BundleItem("seg", "ade20k", "seg-sample"),
    ]
    monkeypatch.setattr(online_module, "_distributed_rank_and_world_size", lambda: (0, 1))
    monkeypatch.setattr(
        online_module,
        "next",
        lambda _parameters: SimpleNamespace(device=torch.device("cuda")),
        raising=False,
    )
    monkeypatch.setattr(
        online_module,
        "load_online_canary_selection",
        lambda _path: (items, "a" * 64, "b" * 64),
    )
    monkeypatch.setattr(online_module, "_resolve_selected_bundle", lambda *_args: object())
    monkeypatch.setattr(
        online_module,
        "_run_task_shard",
        lambda task, _bundle, _reconstructor, shard, _rank: [{"task": task, "key": shard[0].key}],
    )

    def fake_validate_coverage(
        task: str,
        task_items: list[BundleItem],
        _records: list[dict[str, object]],
    ) -> dict[str, object]:
        return {
            "sample_count": len(task_items),
            "protocol_expected_sample_count": len(task_items),
            "sample_keys": [task_items[0].key],
        }

    monkeypatch.setattr(online_module, "validate_vision_task_coverage", fake_validate_coverage)
    monkeypatch.setattr(online_module, "_summarize_online_records", lambda _records: {"metric": 1.0})

    class FakeReconstructor:
        """Provide only the compute context required by the canary loop."""

        def compute_autocast(self) -> nullcontext[None]:
            return nullcontext()

    coverage_manifests: dict[str, dict[str, object]] = {}
    model = torch.nn.Module()
    model.network = torch.nn.Module()
    metrics = run_online_vision_canary(
        model,
        reconstructor_factory=lambda _model, _device: FakeReconstructor(),  # type: ignore[arg-type,return-value]
        coverage_manifests=coverage_manifests,
    )

    assert metrics == {"metric": 1.0}
    assert set(coverage_manifests) == {"depth", "normal", "seg"}
    assert all(manifest["sample_count"] == 1 for manifest in coverage_manifests.values())


def test_online_canary_rejects_remote_reconstructor_setup_failure_before_task_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = torch.nn.Module()
    model.network = torch.nn.Module()
    task_calls: list[str] = []
    gather_calls = 0

    monkeypatch.setattr(online_module, "_distributed_rank_and_world_size", lambda: (1, 2))
    monkeypatch.setattr(
        online_module,
        "next",
        lambda _parameters: SimpleNamespace(device=torch.device("cuda")),
        raising=False,
    )
    monkeypatch.setattr(
        online_module,
        "load_online_canary_selection",
        lambda _path: ([BundleItem("depth", "nyuv2", "sample")], "a" * 64, "b" * 64),
    )
    monkeypatch.setattr(online_module, "_resolve_selected_bundle", lambda *_args: object())

    def fake_all_gather_object(output: list[str | None], local_error: str | None) -> None:
        nonlocal gather_calls
        gather_calls += 1
        if gather_calls == 1:
            output[:] = [None, local_error]
        else:
            output[:] = ["RuntimeError: remote setup failure", local_error]

    def fail_if_task_runs(*_args: object) -> list[dict[str, object]]:
        task_calls.append("called")
        return []

    monkeypatch.setattr(online_module.dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(online_module, "_run_task_shard", fail_if_task_runs)

    with pytest.raises(RuntimeError, match="reconstructor setup failed on rank 0: RuntimeError: remote setup failure"):
        run_online_vision_canary(model, reconstructor_factory=lambda _model, _device: object())  # type: ignore[arg-type]

    assert gather_calls == 2
    assert task_calls == []
