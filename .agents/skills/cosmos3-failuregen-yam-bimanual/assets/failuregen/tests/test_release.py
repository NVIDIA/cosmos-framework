# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import hashlib
import json

import pytest
import yaml
from failuregen.release import label_free_metadata, materialize_run


def test_label_free_export_removes_episode_annotations_and_preserves_inputs():
    manifest = dict(
        status="prepared",
        contract={"domain": "yam"},
        stats_sha256="unchanged",
        annotations="private.json",
        annotations_sha256="private-hash",
        episodes=[
            dict(
                episode=40,
                split="train",
                states="40.npz",
                states_sha256="states-hash",
                caption="Move the reel.",
                valid_starts=[0, 1],
                outcome="failed_pickup",
                labels=["private label"],
                excluded_intervals=[dict(start=0, end=1, label="private interval")],
            )
        ],
    )
    source = json.dumps(manifest).encode()
    training = json.dumps(
        dict(
            prepared_manifest_sha256=hashlib.sha256(source).hexdigest(),
            stats_sha256="unchanged",
            contract=manifest["contract"],
        )
    ).encode()
    clean_bytes, contract_bytes = label_free_metadata(source, training)
    clean, contract = json.loads(clean_bytes), json.loads(contract_bytes)
    assert clean["episodes"] == [
        dict(
            episode=40,
            split="train",
            states="40.npz",
            states_sha256="states-hash",
            caption="Move the reel.",
            valid_starts=[0, 1],
        )
    ]
    assert "annotations" not in clean and "annotations_sha256" not in clean
    assert clean["stats_sha256"] == contract["stats_sha256"] == "unchanged"
    assert clean["contract"] == contract["contract"] == manifest["contract"]
    assert contract["prepared_manifest_sha256"] == hashlib.sha256(clean_bytes).hexdigest()
    assert contract["source_prepared_manifest_sha256"] == hashlib.sha256(source).hexdigest()
    assert contract["source_training_contract_sha256"] == hashlib.sha256(training).hexdigest()
    assert clean["inference_export"] == contract["inference_export"]
    assert json.loads(source) == manifest


def test_label_free_export_rejects_mismatched_training_inputs():
    with pytest.raises(ValueError, match="Source manifest differs"):
        label_free_metadata(b'{"episodes": []}', b'{"prepared_manifest_sha256": "different"}')


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    (root / "auxiliary/tokenizer").mkdir(parents=True)
    (root / "auxiliary/vae.pth").write_bytes(b"vae")
    (root / "release.json").write_text(
        json.dumps(dict(format_version=1, vae="auxiliary/vae.pth", tokenizer="auxiliary/tokenizer"))
    )
    config = dict(
        model=dict(
            config=dict(
                tokenizer=dict(vae_path="auxiliary/vae.pth"),
                vlm_config=dict(
                    tokenizer=dict(pretrained_model_name="auxiliary/tokenizer"),
                    pretrained_weights=dict(enabled=True, backbone_path="s3://unused"),
                ),
            )
        )
    )
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    (root / "yam_training_contract.json").write_text('{"saved_contract": true}\n')
    return root


def test_release_resolves_assets_without_changing_frozen_inputs(bundle, tmp_path):
    original = (bundle / "config.yaml").read_bytes()
    runtime = materialize_run(bundle, tmp_path / "outputs")
    cfg = yaml.safe_load((runtime / "config.yaml").read_text())["model"]["config"]
    assert cfg["tokenizer"]["vae_path"] == str(bundle / "auxiliary/vae.pth")
    assert cfg["vlm_config"]["tokenizer"]["pretrained_model_name"] == str(bundle / "auxiliary/tokenizer")
    assert cfg["vlm_config"]["pretrained_weights"] == dict(enabled=False, backbone_path="")
    assert (bundle / "config.yaml").read_bytes() == original
    assert (runtime / "yam_training_contract.json").read_bytes() == (bundle / "yam_training_contract.json").read_bytes()
    assert materialize_run(bundle, tmp_path / "outputs") == runtime


def test_release_supports_hf_cache_symlinks(bundle, tmp_path):
    asset = bundle / "auxiliary/vae.pth"
    blob = tmp_path / "cached-blob"
    asset.rename(blob)
    asset.symlink_to(blob)
    assert materialize_run(bundle, tmp_path / "outputs").is_dir()


def test_release_rejects_missing_assets(bundle, tmp_path):
    (bundle / "auxiliary/vae.pth").unlink()
    with pytest.raises(FileNotFoundError):
        materialize_run(bundle, tmp_path / "outputs")


def test_release_rejects_parent_path(bundle, tmp_path):
    (bundle / "release.json").write_text(
        json.dumps(dict(format_version=1, vae="../outside", tokenizer="auxiliary/tokenizer"))
    )
    with pytest.raises(ValueError, match="within the release"):
        materialize_run(bundle, tmp_path / "outputs")
