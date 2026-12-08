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


"""Post-typed YAML assembly controls; full model construction is separate."""

from pathlib import Path
from typing import Any

import attrs
import pytest
from omegaconf import DictConfig, OmegaConf, open_dict
from omegaconf.errors import InterpolationKeyError

from cosmos_framework.configs.base import config as root_config
from cosmos_framework.configs.base.defaults.spatial_loss import SpatialLossConfig
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core.registry import convert_target_to_string, locate
from cosmos_framework.configs.core.serialization import (
    deserialize_config,
    deserialize_config_dict,
    serialize_config,
    serialize_config_dict,
    structure_config,
    unstructure_config,
)
from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig, make_executor_config
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _root(executor: dict[str, Any] | None = None) -> root_config.Cosmos3Config:
    model = L(MoTPipeline)(config=MoTPipelineConfig(), _recursive_=False)
    with open_dict(model.config):
        model.config.log_enc_time_every_n = 137
        model.config.use_kv_cache_training = False
        model.config.rectified_flow_training_config.shift = {"256": 3, "720": 10}
        model.config.rectified_flow_training_config.loss_scale = 10.0
    config = root_config.Cosmos3Config(
        model=model,
        optimizer=None,
        scheduler=None,
        dataloader_train=None,
        dataloader_val=None,
        executor=OmegaConf.create(executor) if executor is not None else None,
        defaults=["_self_", {"experiment": "source-value"}],
    )
    config.job.project = "assembly"
    config.job.group = "source-group"
    config.job.name = "source-name"
    config.trainer.max_iter = 7
    return config


def _link_paths(config: DictConfig, prefix: str = "") -> list[str]:
    paths: list[str] = []
    for name, value in config.items_ex(resolve=False):
        if not prefix and name in ("spatial_loss", "caption_auxiliary"):
            # Executor-only policy has no model.config source link.
            continue
        path = f"{prefix}.{name}" if prefix else str(name)
        if isinstance(value, DictConfig) and not OmegaConf.is_interpolation(config, name):
            paths.extend(_link_paths(value, path))
        else:
            paths.append(path)
    return paths


def test_preserves_whole_root_and_all_factory_sources() -> None:
    config = _root()
    before = unstructure_config(config)
    original_trainer = config.trainer
    original_model = config.model
    original_model_config = config.model.config
    assembled = root_config.assemble_yaml_training_config(config)
    assert assembled is config
    assert assembled.trainer is original_trainer
    assert assembled.model is original_model
    assert assembled.model.config is original_model_config
    assert isinstance(assembled.model, DictConfig)
    assert isinstance(assembled.model.config, DictConfig)
    after = unstructure_config(assembled)
    projected = dict(after)
    projected["executor"] = before["executor"]
    projected["model"] = dict(after["model"])
    projected["model"]["executor_config"] = before["model"]["executor_config"]
    assert projected == before
    assert assembled.executor.config.spatial_loss is None
    assert assembled.model.executor_config.spatial_loss is None
    paths = _link_paths(make_executor_config())
    # RF-056 sync 4: main a835c1bc4a7 drops correct_cp_gradients from MoTExecutorConfig (mirrored), so the
    # executor factory links 40 model.config fields (41 before).
    # Sync 5: the 673ce7641df port adds rectified_flow_training_config.hr_sr_loss_scale, so 41 fields again.
    # Removing MoTExecutorConfig.multiview_action_conditioning (the separate-camera multiview action layout)
    # leaves 40. Caption auxiliary policy uses executor-owned defaults, not model links.
    assert len(paths) == 40
    assert not assembled.executor.config.caption_auxiliary.roi_weighting_enabled
    for path in paths:
        expected = OmegaConf.select(assembled.model.config, path)
        assert OmegaConf.select(assembled.executor.config, path) == expected
        assert OmegaConf.select(assembled.model.executor_config, path) == expected


@pytest.mark.parametrize("as_list", [False, True])
def test_padding_binding_preserves_explicit_and_unrelated_callbacks(as_list: bool) -> None:
    config = _root()
    target = "cosmos_framework.callbacks.sequence_packing_padding.SequencePackingPadding"
    entries = [
        {"_target_": target, "every_n": 17},
        {"_target_": target, "get_padding_stats": "explicit-source-binding", "every_n": 19},
        {"_target_": "unrelated.Callback", "every_n": 23},
        {"source_field": "missing-target"},
        "source-entry-without-target",
    ]
    config.trainer.callbacks = OmegaConf.create(
        entries if as_list else {str(index): value for index, value in enumerate(entries)}
    )
    callbacks = config.trainer.callbacks
    before = OmegaConf.to_container(callbacks, resolve=False)
    root_config.assemble_yaml_training_config(config)
    assert config.trainer.callbacks is callbacks
    actual = list(callbacks) if as_list else list(callbacks.values())
    assert isinstance(before, (dict, list))
    expected = before if isinstance(before, list) else list(before.values())
    assert unstructure_config(actual[0]) == entries[0] | {
        "get_padding_stats": {
            "_target_": "cosmos_framework.configs.core.registry.locate",
            "name": "cosmos_framework.runtime.manifests.mot.get_padding_stats",
        }
    }
    assert [OmegaConf.to_container(value, resolve=False) for value in actual[1:4]] == expected[1:4]
    assert actual[4] == expected[4]


def test_executor_overlay_precedence_and_nested_snapshot_isolation() -> None:
    config = _root({"config": {"ema": {"rate": 0.5}, "lbl": {"coeff_gen": 0.75}}})
    config.model.config.ema.rate = 0.25
    before = unstructure_config(config.model.config)
    root_config.assemble_yaml_training_config(config)
    assert config.executor.config.ema.rate == 0.5
    assert config.executor.config.lbl.coeff_gen == 0.75
    assert config.model.config.ema.rate == 0.25
    assert unstructure_config(config.model.config) == before
    config.executor.config.rectified_flow_training_config.shift["256"] = 99
    config.executor.config.ema.rate = 0.875
    assert unstructure_config(config.model.config) == before
    assert config.model.executor_config.rectified_flow_training_config.shift["256"] == 3
    assert config.model.executor_config.ema.rate == 0.5


@pytest.mark.parametrize(
    "policy",
    [
        None,
        {
            "group_names": ["detail", "base"],
            "group_weights": {"detail": "${trainer.max_iter}", "base": 2.0},
            "group_priority": {"base": 0},
        },
    ],
)
def test_executor_only_spatial_policy_overlay_and_roundtrip(policy: dict[str, Any] | None, tmp_path: Path) -> None:
    original = _root({"config": {"spatial_loss": policy}})
    raw = OmegaConf.create(unstructure_config(original))
    OmegaConf.resolve(raw)
    config = structure_config(raw)
    model_before = unstructure_config(config.model.config)

    root_config.assemble_yaml_training_config(config)

    expected = None
    if policy is not None:
        expected = OmegaConf.to_container(
            OmegaConf.structured(SpatialLossConfig(("detail", "base"), {"detail": 7.0, "base": 2.0}, {"base": 0}))
        )
    assert OmegaConf.to_container(config.executor.config, resolve=False)["spatial_loss"] == expected
    assert OmegaConf.to_container(config.model.executor_config, resolve=False)["spatial_loss"] == expected
    assert unstructure_config(config.model.config) == model_before
    assert "spatial_loss" not in config.model.config
    path = tmp_path / "spatial-policy.yaml"
    serialize_config(config, path)
    restored = deserialize_config(path)
    assert unstructure_config(restored) == unstructure_config(config)
    if policy is not None:
        assert list(restored.executor.config.spatial_loss.group_names) == ["detail", "base"]


def test_executor_override_resolves_against_other_root_fields() -> None:
    config = _root({"config": {"rectified_flow_training_config": {"loss_scale": "${trainer.max_iter}"}}})
    raw = OmegaConf.create(unstructure_config(config))
    OmegaConf.resolve(raw)
    config = structure_config(raw)
    root_config.assemble_yaml_training_config(config)
    assert config.executor.config.rectified_flow_training_config.loss_scale == 7
    assert config.model.config.rectified_flow_training_config.loss_scale == 10.0
    assert config.defaults == ["_self_", {"experiment": "source-value"}]


@pytest.mark.parametrize("route", ["model", "executor", "bound_policy", "recursive"])
def test_conflicting_route_is_rejected_without_mutation(route: str) -> None:
    config = _root()
    if route == "model":
        config.model._target_ = "builtins.dict"
    elif route == "executor":
        config.executor = OmegaConf.create({"_target_": "builtins.dict"})
    elif route == "bound_policy":
        config.model.executor_config = {"ema": {"rate": 0.125}}
    else:
        config.executor = OmegaConf.create({"_recursive_": True})
    before = unstructure_config(config)
    with pytest.raises(ValueError):
        root_config.assemble_yaml_training_config(config)
    assert unstructure_config(config) == before


def test_typed_root_reference_preserves_the_original_object() -> None:
    config = _root({"config": {"rectified_flow_training_config": {"shift": "${trainer.type}"}}})
    raw = OmegaConf.create(attrs.asdict(config, recurse=False), flags={"allow_objects": True})
    OmegaConf.resolve(raw)
    config.executor = raw.executor
    trainer_type = config.trainer.type
    root_config.assemble_yaml_training_config(config)
    assert config.executor.config.rectified_flow_training_config.shift is trainer_type
    assert config.trainer.type is trainer_type


@pytest.mark.parametrize("executor_reference", [False, True])
def test_resolved_literals_preserve_root_and_declaration_source_values(executor_reference: bool) -> None:
    overlay = {"config": {"rectified_flow_training_config": {"shift": "${job.name}"}}} if executor_reference else None
    original = _root(overlay)
    original.job.name = r"run_\${literal}"
    original.model.config.resolution = r"policy_\${literal}"
    raw_values = unstructure_config(original)
    # A YAML document may resolve the executor's reference before resolving its source scalar.
    raw = OmegaConf.create({"executor": raw_values.pop("executor"), **raw_values})
    OmegaConf.resolve(raw)
    config = structure_config(raw)
    assert config.job.name == "run_${literal}"
    before = unstructure_config(config)
    original_fields = {field.name: getattr(config, field.name) for field in attrs.fields(type(config))}

    root_config.assemble_yaml_training_config(config)

    for name, value in original_fields.items():
        if name != "executor":
            assert getattr(config, name) is value
    after = unstructure_config(config)
    projected = dict(after)
    projected["executor"] = before["executor"]
    projected["model"] = dict(after["model"])
    projected["model"]["executor_config"] = before["model"]["executor_config"]
    assert projected == before
    assert after["executor"]["config"]["resolution"] == "policy_${literal}"
    assert after["model"]["executor_config"]["resolution"] == "policy_${literal}"
    if executor_reference:
        assert after["executor"]["config"]["rectified_flow_training_config"]["shift"] == "run_${literal}"


def test_real_root_structure_freeze_and_serialization(tmp_path: Path) -> None:
    original = _root({"config": {"ema": {"rate": 0.5}}})
    raw = OmegaConf.create(unstructure_config(original))
    OmegaConf.resolve(raw)
    config = structure_config(raw)
    assert type(config) is root_config.Cosmos3Config
    assert config.defaults == original.defaults
    assert config.executor.config.ema.rate == 0.5
    root_config.assemble_yaml_training_config(config)
    snapshot = unstructure_config(config)
    config.freeze()
    with pytest.raises(AttributeError, match="Cannot modify frozen instance"):
        config.trainer.max_iter = 99
    path = tmp_path / "assembled.yaml"
    serialize_config(config, path)
    restored = deserialize_config(path)
    assert type(restored) is root_config.Cosmos3Config
    assert unstructure_config(restored) == snapshot


def test_serialized_canonical_targets_are_accepted() -> None:
    config = _root({"_target_": "cosmos_framework.trainer.pipelines.mot.executor.MoTPipelineExecutor"})
    config.model._target_ = "cosmos_framework.trainer.pipelines.mot.pipeline.MoTPipeline"
    root_config.assemble_yaml_training_config(config)
    assert config.executor.config.ema.rate == config.model.config.ema.rate


@pytest.mark.parametrize("field", ["quantization", "activation_checkpointing", "multiview_attention"])
def test_raw_yaml_omitted_source_instance_defaults_survive_lazy_conversion(tmp_path: Path, field: str) -> None:
    original = _root()
    expected = unstructure_config(original.model.config)[field]
    raw_values = unstructure_config(original)
    for omitted in ("quantization", "activation_checkpointing", "multiview_attention"):
        del raw_values["model"]["config"][omitted]
    path = tmp_path / "omitted-source-defaults.yaml"
    serialize_config_dict(raw_values, path)
    raw = OmegaConf.create(deserialize_config_dict(path))
    OmegaConf.resolve(raw)
    config = structure_config(raw)
    assert type(config) is root_config.Cosmos3Config
    assert isinstance(config.model, DictConfig)
    assert isinstance(config.model.config, DictConfig)
    assert field in config.model.config
    assert unstructure_config(config.model.config)[field] == expected


def _assert_source_fields_preserved(expected: Any, actual: Any) -> None:
    """Check every serialized source field; structuring may add original typed defaults."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        for key, value in expected.items():
            assert key in actual, key
            if key in {"_type", "_target_", "type"} and isinstance(value, str) and value != actual[key]:
                left, right = locate(value), locate(actual[key])
                assert left is right or (
                    getattr(left, "__func__", None) is not None
                    and left.__func__ is right.__func__
                    and left.__self__ is right.__self__
                ), (value, actual[key])
            else:
                _assert_source_fields_preserved(value, actual[key])
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual)
        for left, right in zip(expected, actual, strict=True):
            _assert_source_fields_preserved(left, right)
    else:
        assert expected == actual


@pytest.mark.parametrize(
    "suffix",
    [
        "action_fdm_sft_nano.yaml",
        "action_fdm_sft_super.yaml",
        "action_policy_sft_nano.yaml",
        "vision_sft_nano.yaml",
        "vision_sft_super.yaml",
    ],
)
def test_six_delivered_serialized_roots_preserve_fields_and_assembly(
    suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise complete delivered documents without constructing model, data, or executor."""
    monkeypatch.setenv("DATASET_PATH", "/source-qualified-dataset")
    path = Path(__file__).resolve().parents[1] / "experiment" / suffix
    raw = OmegaConf.create(deserialize_config_dict(path))
    # Preserve the original early interpolation failure; do not fill a missing field.
    missing = OmegaConf.merge(raw, OmegaConf.from_dotlist(["job.group=${model.config.attention_io_layout}"]))
    with pytest.raises(InterpolationKeyError):
        OmegaConf.resolve(missing)
    OmegaConf.resolve(raw)
    config = structure_config(raw)
    assert type(config) is root_config.Cosmos3Config
    # The sealed parity module owns the source-qualified raw-only root projection.
    # This native test starts at the canonical typed boundary and checks assembly-only changes.
    before = unstructure_config(config)
    root_config.assemble_yaml_training_config(config)
    after = unstructure_config(config)
    before_callbacks = before["trainer"]["callbacks"]
    after_callbacks = after["trainer"]["callbacks"]
    assert isinstance(before_callbacks, dict)
    assert isinstance(after_callbacks, dict)
    assert before_callbacks.keys() == after_callbacks.keys()
    padding_before = before_callbacks["sequence_packing_padding"]
    assert isinstance(padding_before, dict)
    assert "get_padding_stats" not in padding_before
    expected_callbacks = dict(before_callbacks)
    expected_callbacks["sequence_packing_padding"] = padding_before | {
        "get_padding_stats": {
            "_target_": "cosmos_framework.configs.core.registry.locate",
            "name": "cosmos_framework.runtime.manifests.mot.get_padding_stats",
        }
    }
    assert after_callbacks == expected_callbacks
    projected = dict(after)
    projected["executor"] = before["executor"]
    projected["model"] = dict(after["model"])
    projected["model"]["executor_config"] = before["model"]["executor_config"]
    projected["trainer"] = dict(after["trainer"])
    projected["trainer"]["callbacks"] = before_callbacks
    assert projected == before
    paths = _link_paths(make_executor_config())
    # RF-056 sync 4: main a835c1bc4a7 drops correct_cp_gradients from MoTExecutorConfig (mirrored), so the
    # executor factory links 40 model.config fields (41 before).
    # Sync 5: the 673ce7641df port adds rectified_flow_training_config.hr_sr_loss_scale, so 41 fields again.
    # Removing MoTExecutorConfig.multiview_action_conditioning (the separate-camera multiview action layout)
    # leaves 40. Caption auxiliary policy uses executor-owned defaults, not model links.
    assert len(paths) == 40
    assert not config.executor.config.caption_auxiliary.roi_weighting_enabled
    for field in paths:
        expected = OmegaConf.select(config.model.config, field)
        assert OmegaConf.select(config.executor.config, field) == expected
        assert OmegaConf.select(config.model.executor_config, field) == expected
    config.freeze()
    output = tmp_path / "six-resource-roundtrip.yaml"
    serialize_config(config, output)
    restored = deserialize_config(output)
    restored_snapshot = unstructure_config(restored)
    canonical_roundtrip = tmp_path / "six-resource-canonical-roundtrip.yaml"
    serialize_config(restored, canonical_roundtrip)
    assert unstructure_config(deserialize_config(canonical_roundtrip)) == restored_snapshot


def test_distillation_pipeline_targets_select_their_own_executor() -> None:
    """A DMD2-RF document (the public distillation cookbook) binds the DMD2 executor, not the MoT one."""
    from cosmos_framework.configs.base.defaults.interactive_dmd2 import DMD2RFConfig
    from cosmos_framework.configs.base.defaults.interactive_model import FSDP_DMD2_RF_MODEL

    def _target_string(node: Any) -> str:
        target = node["_target_"]
        return target if isinstance(target, str) else convert_target_to_string(target)

    pipeline_target = _target_string(FSDP_DMD2_RF_MODEL["model"])
    executor_target = _target_string(FSDP_DMD2_RF_MODEL["executor"])
    model = L(locate(pipeline_target))(config=DMD2RFConfig(), _recursive_=False)
    with open_dict(model.config):
        model.config.rectified_flow_training_config.loss_scale = 10.0
    config = root_config.Cosmos3Config(
        model=model, optimizer=None, scheduler=None, dataloader_train=None, dataloader_val=None, executor=None
    )
    root_config.assemble_yaml_training_config(config)
    assert _target_string(config.executor) == executor_target
    assert config.executor.config.rectified_flow_training_config.loss_scale == 10.0
    assert config.model.executor_config["rectified_flow_training_config"]["loss_scale"] == 10.0
    # The MoT executor is refused for a distillation pipeline.
    mismatched = root_config.Cosmos3Config(
        model=L(locate(pipeline_target))(config=DMD2RFConfig(), _recursive_=False),
        optimizer=None,
        scheduler=None,
        dataloader_train=None,
        dataloader_val=None,
        executor=OmegaConf.create(
            {"_target_": "cosmos_framework.trainer.pipelines.mot.executor.MoTPipelineExecutor"}
        ),
    )
    with pytest.raises(ValueError):
        root_config.assemble_yaml_training_config(mismatched)
