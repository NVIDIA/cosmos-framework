# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``source_model``: the document side of the retired HF wrapper's surface (RF-032-4 section 41.4; shadow venue)."""

from __future__ import annotations

import ast
import functools
import json
from pathlib import Path

import pytest
import torch

from cosmos_framework.tools.export import source_model
from cosmos_framework.tools.export.source_config_view import LegacyDefaultsView
from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_FIXTURES = Path(__file__).resolve().parents[2] / "checkpoint/formats/tests/fixtures"


def _nano_model() -> dict:
    return json.loads((_FIXTURES / "Cosmos3-Nano.e59a53c2.config.json").read_text(encoding="utf-8"))["model"]


def test_source_model_dict_restores_the_public_aliases_as_the_wrapper_did(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model": _nano_model(), "model_type": "cosmos3_omni"}))
    model = source_model.source_model_dict(tmp_path)
    assert "_target_" in model and "_target" not in model  # legacy Cosmos3OmniConfig.__init__ restored the aliases
    assert model["config"]["vlm_config"]["model_instance"]["config"]["base_config"]["json_file"].endswith(
        "Qwen3-VL-8B-Instruct.json"
    )


def test_write_source_config_writes_the_wrapper_s_file_with_the_inference_blocks(tmp_path: Path) -> None:
    path = source_model.write_source_config(tmp_path / "model", _nano_model())
    document = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(document) == ["auto_map", "model", "model_type", "transformers_version"]
    assert document["model_type"] == "cosmos3_omni" and document["auto_map"] == source_model.AUTO_MAP
    config = document["model"]["config"]
    assert config["attention_io_layout"] == "sequence_sharded"
    for block in ("parallelism", "compile", "quantization"):
        assert "_target" in config[block], block  # public alias form, as the wrapper's to_dict rebuilt it
    assert config["parallelism"]["data_parallel_shard_degree"] == -1
    assert "context_parallel" not in config["parallelism"]
    assert path.read_text(encoding="utf-8").endswith("}\n")
    # the written file reads back through the same surface
    assert (
        source_model.source_model_dict(tmp_path / "model")["config"]["state_ch"] == _nano_model()["config"]["state_ch"]
    )


def test_reasoner_resource_resolves_the_document_s_uri_and_the_restored_legacy_path() -> None:
    public = "cosmos3://vfm/models/vlm/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
    legacy = "projects/cosmos3/cosmos3/models/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
    resolved = source_model._reasoner_resource(public)
    assert resolved.is_file() and resolved.name == "Qwen3-VL-8B-Instruct.json"
    assert source_model._reasoner_resource(legacy) == resolved
    assert source_model._reasoner_resource(str(resolved)) == resolved
    with pytest.raises(FileNotFoundError):
        source_model._reasoner_resource("cosmos3://vfm/models/vlm/qwen3_vl/configs/Absent.json")
    with pytest.raises(FileNotFoundError):
        source_model._reasoner_resource("somewhere/else.json")


@pytest.mark.parametrize(
    ("saved", "resource"),
    [
        (
            "cosmos3://vfm/models/vlm/nemotron_3_dense_vl/configs/Nemotron-2B-Dense-VL.json",
            "nemotron/configs/Nemotron-2B-Dense-VL.json",
        ),
        (
            "projects/archive/vfm/models/vlm/qwen3_vl/configs/Qwen3-VL-32B-Instruct.json",
            "qwen3_vl/configs/Qwen3-VL-32B-Instruct.json",
        ),
    ],
)
def test_published_edge_and_super_resolve_shipped_reasoner_json(saved: str, resource: str) -> None:
    expected = Path(source_model.__file__).resolve().parents[2] / "model/reasoner" / resource
    assert source_model._reasoner_resource(saved) == expected
    assert expected.is_file()


def test_non_project_paths_are_not_treated_as_bundled_resources() -> None:
    for prefix in ("workspace/archive", "projects/..", "projects/extra/archive"):
        with pytest.raises(FileNotFoundError):
            source_model._reasoner_resource(f"{prefix}/vfm/models/vlm/qwen3_vl/configs/Qwen3-VL-32B-Instruct.json")


def test_unsupported_language_model_targets_are_refused() -> None:
    with pytest.raises(ValueError, match="base configuration target"):
        source_model._mot_config_class("unknown_alias")
    assert source_model._MOT_CONFIG_CLASSES["qwen3_vl_mot_config_from_json_file"] == "Qwen3VLMoTConfig"


def _write_flat_export(path: Path, shards: dict[str, dict[str, object]], *, indexed: bool) -> None:
    import safetensors.torch

    weight_map = {}
    for shard, tensors in shards.items():
        safetensors.torch.save_file(tensors, str(path / shard))
        weight_map.update(dict.fromkeys(tensors, shard))
    if indexed:
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def test_flat_export_is_read_from_its_safetensors_and_renamed_to_the_trainer_namespace(tmp_path: Path) -> None:
    import torch

    weight = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    _write_flat_export(
        tmp_path,
        {
            "model-00001-of-00002.safetensors": {"model.net.blocks.0.weight": weight},
            "model-00002-of-00002.safetensors": {
                "model.net.language_model.visual.proj.bias": torch.ones(3),
                "model.not_the_network": torch.zeros(1),
            },
        },
        indexed=True,
    )
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert not source_model._is_diffusers_snapshot(tmp_path)
    state = source_model.load_source_state_dict(tmp_path)
    assert set(state) == {"net.blocks.0.weight", "net.language_model.visual.proj.bias"}
    assert state["net.blocks.0.weight"].dtype == torch.bfloat16
    assert torch.equal(state["net.blocks.0.weight"], weight)


def test_single_file_flat_export_without_an_index_is_read(tmp_path: Path) -> None:
    import torch

    _write_flat_export(tmp_path, {"model.safetensors": {"model.net.x.weight": torch.ones(2)}}, indexed=False)
    assert set(source_model.load_source_state_dict(tmp_path)) == {"net.x.weight"}


def test_a_flat_directory_without_network_tensors_is_refused(tmp_path: Path) -> None:
    import torch

    _write_flat_export(tmp_path, {"model.safetensors": {"model.other.weight": torch.ones(2)}}, indexed=False)
    with pytest.raises(ValueError, match="no 'model.net.\\*' tensors"):
        source_model.load_source_state_dict(tmp_path)


@pytest.mark.parametrize(
    ("weight_map", "model_index", "diffusers"),
    [
        ({"model.net.a": "model-00001.safetensors"}, False, False),
        ({"a": "transformer/diffusion_pytorch_model.safetensors"}, False, True),
        ({"a": "vision_encoder/model.safetensors"}, False, True),
        ({"model.net.a": "model-00001.safetensors"}, True, True),
    ],
)
def test_diffusers_layout_is_told_from_a_flat_export_as_the_legacy_loader_did(
    tmp_path: Path, weight_map: dict[str, str], model_index: bool, diffusers: bool
) -> None:
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    if model_index:
        (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
    assert source_model._is_diffusers_snapshot(tmp_path) is diffusers
    assert not source_model._is_diffusers_snapshot(tmp_path / "missing")


def test_a_snapshot_with_only_the_transformer_component_index_is_refused_as_legacy_would(tmp_path: Path) -> None:
    """Legacy's loader needs the root index (model.py _diffusers_weight_map raises FileNotFoundError without it); a component-only
    layout gets an explicit error naming the requirement instead of the flat-export reader (Maosheng, tracked change P1#2)."""
    snapshot = tmp_path / "component_only"
    (snapshot / "transformer").mkdir(parents=True)
    (snapshot / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "diffusion_pytorch_model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="no root model.safetensors.index.json"):
        source_model._is_diffusers_snapshot(snapshot)


def test_a_snapshot_with_model_index_json_but_no_root_weight_index_is_refused_as_legacy_would(tmp_path: Path) -> None:
    snapshot = tmp_path / "model_index_only"
    snapshot.mkdir()
    (snapshot / "model_index.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="model_index.json present"):
        source_model._is_diffusers_snapshot(snapshot)


def test_a_flat_export_has_no_diffusers_marker(tmp_path: Path) -> None:
    """Root ``model*.safetensors`` + index without diffusers weight paths and without model_index.json / a component index."""
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.net.a": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )
    assert not source_model._is_diffusers_snapshot(tmp_path)


def test_source_architecture_reads_the_legacy_defaults_for_fields_the_nano_document_omits() -> None:
    # Acceptance run 2026-11-02 (hold 2833169): the main converter reads ``_tmp.config.lidar_state_ch`` / ``.max_action_dim`` /
    # ``.diffusion_expert_config.unified_3d_mrope_*`` directly; legacy's instantiated config carried the class default for a
    # field the document omits (lidar_state_ch) and the document's value for the rest.
    document = _nano_model()["config"]
    assert "lidar_state_ch" not in document
    config = source_model.source_architecture(_nano_model()).config
    assert config.lidar_state_ch is MoTPipelineConfig().lidar_state_ch is None
    assert config.max_action_dim == document["max_action_dim"]
    assert config.state_ch == document["state_ch"]
    expert = document["diffusion_expert_config"]
    assert (
        config.diffusion_expert_config.unified_3d_mrope_reset_spatial_ids
        == expert["unified_3d_mrope_reset_spatial_ids"]
    )
    assert (
        config.diffusion_expert_config.unified_3d_mrope_temporal_modality_margin
        == expert["unified_3d_mrope_temporal_modality_margin"]
    )


def _converter_direct_config_reads() -> set[tuple[str, ...]]:
    """Every ``_tmp.config.<a>.<b>...`` attribute chain the copied converter reads (``_convert_model_to_diffusers.py``)."""
    tree = ast.parse(Path(__file__).with_name("_convert_model_to_diffusers.py").read_text(encoding="utf-8"))
    paths: set[tuple[str, ...]] = set()
    for node in ast.walk(tree):
        chain: list[str] = []
        current: ast.AST = node
        while isinstance(current, ast.Attribute):
            chain.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name) and current.id == "_tmp" and len(chain) >= 2 and chain[-1] == "config":
            paths.add(tuple(reversed(chain[:-1])))
    return paths


def test_every_attribute_the_converter_reads_directly_resolves_on_the_nano_document_as_legacy_s_config_did() -> None:
    """Drift guard (QA, 2026-11-02): a new direct ``_tmp.config.*`` read in a future re-copy must resolve on the view -- the
    document's value when the document carries the field, the configuration class's default (legacy's instantiated config)
    when it does not -- instead of surfacing in the acceptance run."""
    reads = _converter_direct_config_reads()
    assert {
        ("lidar_state_ch",),
        ("max_action_dim",),
        ("diffusion_expert_config", "unified_3d_mrope_reset_spatial_ids"),
    } <= reads
    model = _nano_model()
    config = source_model.source_architecture(model).config
    defaults = MoTPipelineConfig()
    for path in sorted(reads):
        actual = functools.reduce(getattr, path, config)
        if isinstance(actual, LegacyDefaultsView):
            continue  # a block: its leaves are checked by their own paths
        block: object = model["config"]
        try:
            for part in path:
                block = block[part]  # type: ignore[index]
            expected = block
        except (KeyError, TypeError):
            expected = functools.reduce(getattr, path, defaults)
        assert actual == expected, (path, actual, expected)


def test_a_causal_multiview_snapshot_is_built_as_the_interactive_manifest_builds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1b (acceptance run_2946469, F1): the exporter's source loader builds a causal student's network the way legacy's
    OmniMoTCausalModel.build_net and the route's Interactive manifest do -- a multiview replay student as a non-causal multiview
    network under the InteractiveCosmos3VFMNetwork class patch, a single-view causal student from the causal config, a
    bidirectional snapshot untouched (the base ``Cosmos3VFMNetwork`` refuses ``multiview`` + causal)."""
    from types import SimpleNamespace

    from cosmos_framework.inference.loading import mot as loading_mot
    from cosmos_framework.model.mot.causal.network import InteractiveCosmos3VFMNetwork
    from cosmos_framework.runtime.manifests import mot as mot_manifest
    from cosmos_framework.runtime.manifests.interactive import causal_selectors, mot_inference

    base_class = mot_manifest.Cosmos3VFMNetwork

    def snapshot(causal: bool) -> SimpleNamespace:
        return SimpleNamespace(config={"model": {"config": {"video_temporal_causal": causal}}}, transformer={})

    # bidirectional: no construction, no class patch, the pipeline config is not even built
    monkeypatch.setattr(
        loading_mot, "_pipeline_config_from_snapshot", lambda *a, **k: pytest.fail("not for a bidirectional snapshot")
    )
    construction, network_class = source_model._source_network_construction(snapshot(False))
    assert construction is None
    with network_class:
        assert mot_manifest.Cosmos3VFMNetwork is base_class

    # causal: the manifest's causal config, the replay construction (multiview, non-causal for the build) under the class patch
    resolved = SimpleNamespace(
        video_temporal_causal=True,
        joint_attn_implementation="two_way",
        teacher_forcing_replay_policy=SimpleNamespace(
            multiview_attention_scope="decomposed", decomposed_temporal_window_seconds=0.4
        ),
        multiview_attention=SimpleNamespace(
            backend="flex",
            mask=SimpleNamespace(
                attention_scope="all_views",
                cross_view=SimpleNamespace(temporal_window_bounds=None, attends_first_frame=False),
            ),
        ),
    )
    monkeypatch.setattr(
        loading_mot, "_pipeline_config_from_snapshot", lambda s: SimpleNamespace(video_temporal_causal=True)
    )
    monkeypatch.setattr(mot_inference, "causal_pipeline_config", lambda config, model_config: resolved)
    requested: list[torch.device | None] = []

    def resolve(config: object, *, device: torch.device | None) -> causal_selectors.MultiviewReplayConstruction:
        requested.append(device)
        return causal_selectors.MultiviewReplayConstruction(device=device)

    monkeypatch.setattr(causal_selectors, "resolve_construction", resolve)
    construction, network_class = source_model._source_network_construction(snapshot(True))
    # The CPU exporter runs no attention: it takes the device-independent geometry (no device), not cuDNN.
    assert requested == [None]
    assert construction is not resolved and construction.joint_attn_implementation == "multiview"
    assert construction.video_temporal_causal is False and construction.multiview_attention.backend == "flex_triton"
    assert construction.multiview_attention.mask.attention_scope == "decomposed"
    assert resolved.joint_attn_implementation == "two_way"  # the pipeline's own config stays untouched
    with network_class:
        assert mot_manifest.Cosmos3VFMNetwork is InteractiveCosmos3VFMNetwork
    assert mot_manifest.Cosmos3VFMNetwork is base_class

    # single-view causal student: the causal config itself, no class patch
    monkeypatch.setattr(causal_selectors, "resolve_construction", lambda config, *, device: None)
    construction, network_class = source_model._source_network_construction(snapshot(True))
    assert construction is resolved
    with network_class:
        assert mot_manifest.Cosmos3VFMNetwork is base_class


def test_checkpoint_json_is_carried_when_the_source_publishes_it(tmp_path: Path):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "checkpoint.json").write_text('{"checkpoint_path": "x"}')

    assert source_model.copy_source_checkpoint_json(source, output)
    assert (output / "checkpoint.json").read_text() == '{"checkpoint_path": "x"}'


def test_diffusers_layout_source_without_checkpoint_json_converts(tmp_path: Path):
    """Cosmos3-Edge is published in the Diffusers layout and has no ``checkpoint.json`` to carry."""
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()

    assert not source_model.copy_source_checkpoint_json(source, output)
    assert not (output / "checkpoint.json").exists()
