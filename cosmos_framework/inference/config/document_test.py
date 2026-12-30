# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Explicit values, legacy-conversion boundaries and portable model targets."""

from copy import deepcopy

import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.core.config import CuDNNConfig, JobConfig
from cosmos_framework.inference.config.document import (
    is_legacy_config_document,
    make_inference_document,
    project_inference_config_document,
    structure_inference_model,
    unstructure_inference_model,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _view() -> dict:
    return {
        "model": {
            "_target_": "custom_package.CustomModel.from_config",
            "width": 7,
            "nested": {"_type": "custom.Schema", "x": 4},
        },
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "job_name": "original-job",
    }


def test_exported_values_round_trip_without_importing_custom_targets() -> None:
    view = _view()
    document = make_inference_document(view, metadata={"experiment": "original"})
    original = deepcopy(document)
    result = project_inference_config_document(document)
    assert result == view
    assert unstructure_inference_model(structure_inference_model(result["model"])) == view["model"]
    result["model"]["nested"]["x"] = 9
    assert document == original


def test_explicit_overrides_and_interpolation_preserve_runtime_values() -> None:
    document = make_inference_document(_view())
    document["model"]["width"] = "${model.nested.x}"
    result = project_inference_config_document(
        document, overrides=["model.nested.x=11", "trainer.cudnn.benchmark=true", "job.name=override"]
    )
    assert result["model"]["width"] == 11
    assert result["cudnn_benchmark"] is True
    assert result["cudnn_deterministic"] is True
    assert result["job_name"] == "override"


def test_hf_document_resolves_root_references_and_reuses_shared_runtime_defaults() -> None:
    result = project_inference_config_document(
        {"model_type": "cosmos3_omni", "text_config": {"width": 13}, "model": {"width": "${text_config.width}"}}
    )
    assert result["model"] == {"width": 13}
    assert result["cudnn_deterministic"] == CuDNNConfig().deterministic
    assert result["cudnn_benchmark"] == CuDNNConfig().benchmark
    assert result["job_name"] == JobConfig().name


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("exported", [False, True])
def test_overrides_precede_resolution_for_every_document_form(structured: bool, exported: bool) -> None:
    document = make_inference_document(_view()) if exported else {"model": {}}
    document["model"].update({"width": "???", "copy": "${model.width}"})
    if not exported:
        document["text_config"] = {"width": "${model.width}"}
        document["model"]["from_metadata"] = "${text_config.width}"
    before = deepcopy(document)
    source = OmegaConf.create(document) if structured else document
    result = project_inference_config_document(source, overrides=["model.width=19"])
    assert result["model"]["width"] == result["model"]["copy"] == 19
    if not exported:
        assert result["model"]["from_metadata"] == 19
    assert (OmegaConf.to_container(source, resolve=False) if structured else source) == before


@pytest.mark.parametrize("key", ["model", "cudnn_deterministic", "cudnn_benchmark", "job_name"])
def test_exported_document_cannot_silently_fill_missing_values(key: str) -> None:
    document = make_inference_document(_view())
    del document[key]
    with pytest.raises(ValueError, match="Incomplete"):
        project_inference_config_document(document)


@pytest.mark.parametrize("version", [0, 2, True, "1", None])
def test_unsupported_version_is_rejected(version: object) -> None:
    document = make_inference_document(_view())
    document["version"] = version
    with pytest.raises(ValueError, match="version"):
        project_inference_config_document(document)


@pytest.mark.parametrize("key,value", [("model", None), ("job_name", 3), ("cudnn_benchmark", "false")])
def test_malformed_values_are_rejected(key: str, value: object) -> None:
    document = make_inference_document(_view())
    document[key] = value
    with pytest.raises(ValueError):
        project_inference_config_document(document)


def test_legacy_graph_requires_export_instead_of_partial_projection() -> None:
    with pytest.raises(ValueError, match="original environment"):
        project_inference_config_document({"_type": "original.Config", "model": {}})
    with pytest.raises(ValueError, match="legacy configuration composition"):
        project_inference_config_document(make_inference_document(_view()), overrides=["trainer.max_iter=2"])


def test_omegaconf_input_is_not_mutated() -> None:
    document = OmegaConf.create(make_inference_document(_view()))
    before = OmegaConf.to_container(document)
    project_inference_config_document(document, overrides=["model.width=19"])
    assert OmegaConf.to_container(document) == before


def test_model_document_keeps_original_cross_root_override_resolution() -> None:
    document = {
        "model": {"enabled": "${checkpoint.load_from_object_store.enabled}", "width": "${runtime.width}"},
        "unused_metadata": "${not_present}",
    }
    view = project_inference_config_document(
        document,
        overrides=[
            "checkpoint.load_from_object_store.enabled=false",
            "runtime.width=31",
            "trainer.cudnn.benchmark=false",
            "job.name=from-original-setup",
        ],
    )
    assert view["model"] == {"enabled": False, "width": 31}
    assert view["cudnn_benchmark"] is False
    assert view["job_name"] == "from-original-setup"
    assert "checkpoint" not in view


@pytest.mark.parametrize("exported", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "alias,canonical,field,alias_value,canonical_value",
    [
        ("trainer.cudnn.benchmark=false", "cudnn_benchmark=true", "cudnn_benchmark", False, True),
        ("trainer.cudnn.deterministic=true", "cudnn_deterministic=false", "cudnn_deterministic", True, False),
        ("job.name=legacy", "job_name=explicit", "job_name", "legacy", "explicit"),
    ],
)
def test_runtime_aliases_preserve_override_order(
    exported: bool, reverse: bool, alias: str, canonical: str, field: str, alias_value: object, canonical_value: object
) -> None:
    document = make_inference_document(_view()) if exported else {"model": {"width": 3}}
    overrides = [canonical, alias] if reverse else [alias, canonical]
    result = project_inference_config_document(document, overrides=overrides)
    assert result[field] == (alias_value if reverse else canonical_value)


def test_untyped_runtime_values_and_opaque_roots_resolve_after_overrides() -> None:
    document = {
        "model": {"width": "${job.width}", "steps": "${scheduler.steps}"},
        "job": {"width": 3, "name": "${runtime.name}"},
        "trainer": {"cudnn": {"benchmark": False, "deterministic": "${runtime.deterministic}"}},
        "scheduler": {"steps": 8},
        "optimizer": {"unconsumed": "${does_not_exist}"},
        "runtime": {"name": "before", "deterministic": False},
    }
    before = deepcopy(document)
    assert not is_legacy_config_document(document)
    result = project_inference_config_document(
        document, overrides=["runtime.name=after", "runtime.deterministic=true", "job.width=11"]
    )
    assert result == {
        "model": {"width": 11, "steps": 8},
        "job_name": "after",
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }
    assert document == before


def test_only_explicit_serialized_root_types_require_original_export() -> None:
    assert is_legacy_config_document({"_type": "unavailable.TrainingConfig", "model": {}})
    assert is_legacy_config_document({"_metadata": {"object_type": "unavailable.TrainingConfig"}, "model": {}})
    assert not is_legacy_config_document({"_type": "omegaconf.dictconfig.DictConfig", "model": {}})


def test_unversioned_metadata_uses_original_pure_normalization() -> None:
    document = {
        "model": {
            "width": 3,
            "_metadata": {"object_type": "omegaconf.dictconfig.DictConfig"},
            "options": {"_metadata": {"object_type": "unavailable.Options"}, "scale": 1.5},
        }
    }
    before = deepcopy(document)
    result = project_inference_config_document(document)
    assert result["model"] == {"width": 3, "options": {"_type": "unavailable.Options", "scale": 1.5}}
    assert document == before


@pytest.mark.parametrize("per_view", [False, True])
def test_caption_layout_survives_document_projection(per_view: bool) -> None:
    view = {**_view(), "per_view_captions": per_view, "generation_geometry_captions": per_view}
    document = make_inference_document(view)
    assert project_inference_config_document(document) == view
    # Published checkpoint documents carry the same flag without a versioned wrapper.
    assert project_inference_config_document(view)["per_view_captions"] is per_view


def test_caption_layout_requires_a_boolean() -> None:
    with pytest.raises(ValueError, match="per_view_captions must be a boolean"):
        project_inference_config_document({**_view(), "per_view_captions": "false"})


def test_geometry_caption_flags_must_belong_to_one_generation_stream() -> None:
    from cosmos_framework.inference.config.caption_layout import uses_generation_geometry_captions

    stream = {
        "_target_": "datasets.get_multiview_lance_generation_dataset",
        "separate_view_text_tokenization": True,
        "add_camera_pose_info_to_caption": True,
        "unified_camera_geometry": True,
        "append_camera_role_to_caption": True,
    }
    assert uses_generation_geometry_captions({"dataloader_train": [stream]})
    assert not uses_generation_geometry_captions(
        {
            "dataloader_train": [
                {**stream, "unified_camera_geometry": False},
                {**stream, "append_camera_role_to_caption": False},
            ]
        }
    )
