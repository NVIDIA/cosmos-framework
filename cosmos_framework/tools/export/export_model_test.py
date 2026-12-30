# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import ast
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _load_export_model_dict_builder() -> Any:
    """Load the pure config builder without importing export_model's GPU dependencies."""
    source_path = Path(__file__).with_name("export_model.py")
    syntax_tree = ast.parse(source_path.read_text())
    function_node = next(
        node
        for node in syntax_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_build_export_model_dict"
    )
    isolated_tree = ast.fix_missing_locations(ast.Module(body=[function_node], type_ignores=[]))

    def convert_target_to_string(target: object) -> str:
        del target
        return "export_video_tokenizer"

    namespace: dict[str, Any] = {
        "Any": Any,
        "_ExportVideoTokenizer": object,
        "convert_target_to_string": convert_target_to_string,
        "copy": copy,
    }
    exec(compile(isolated_tree, source_path, "exec"), namespace)
    return namespace["_build_export_model_dict"]


def _load_tied_weight_normalizer() -> Any:
    """Load the tied-weight compatibility helper without importing GPU dependencies."""
    source_path = Path(__file__).with_name("export_model.py")
    syntax_tree = ast.parse(source_path.read_text())
    function_node = next(
        node
        for node in syntax_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_normalize_tied_weight_keys_for_save"
    )
    isolated_tree = ast.fix_missing_locations(ast.Module(body=[function_node], type_ignores=[]))
    namespace: dict[str, Any] = {
        "Any": Any,
        "_LEGACY_TIED_WEIGHT_SOURCE_CANDIDATES": {
            "lm_head.weight": ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"),
        },
    }
    exec(compile(isolated_tree, source_path, "exec"), namespace)
    return namespace["_normalize_tied_weight_keys_for_save"]


class _FakeTiedWeightModule:
    def __init__(self, tied_weight_keys: list[str] | dict[str, str], parameter_names: set[str]) -> None:
        self._tied_weights_keys = tied_weight_keys
        self._parameter_names = parameter_names

    def modules(self) -> list["_FakeTiedWeightModule"]:
        return [self]

    def get_parameter(self, name: str) -> object:
        if name not in self._parameter_names:
            raise AttributeError(name)
        return object()


@pytest.mark.parametrize(
    ("parameter_names", "expected_source"),
    [
        ({"model.embed_tokens.weight"}, "model.embed_tokens.weight"),
        ({"model.language_model.embed_tokens.weight"}, "model.language_model.embed_tokens.weight"),
    ],
)
def test_normalize_tied_weight_keys_for_transformers_5(parameter_names: set[str], expected_source: str) -> None:
    normalize_tied_weight_keys = _load_tied_weight_normalizer()
    model = _FakeTiedWeightModule(["lm_head.weight"], parameter_names)

    normalize_tied_weight_keys(model)

    assert model._tied_weights_keys == {"lm_head.weight": expected_source}


def test_normalize_tied_weight_keys_preserves_current_mapping() -> None:
    normalize_tied_weight_keys = _load_tied_weight_normalizer()
    mapping = {"lm_head.weight": "model.embed_tokens.weight"}
    model = _FakeTiedWeightModule(mapping, set())

    normalize_tied_weight_keys(model)

    assert model._tied_weights_keys is mapping


def test_normalize_tied_weight_keys_converts_empty_legacy_list() -> None:
    normalize_tied_weight_keys = _load_tied_weight_normalizer()
    model = _FakeTiedWeightModule([], set())

    normalize_tied_weight_keys(model)

    assert model._tied_weights_keys == {}


def test_normalize_tied_weight_keys_rejects_unknown_legacy_target() -> None:
    normalize_tied_weight_keys = _load_tied_weight_normalizer()
    model = _FakeTiedWeightModule(["unknown.weight"], {"unknown.weight"})

    with pytest.raises(RuntimeError, match="unknown.weight"):
        normalize_tied_weight_keys(model)


def test_export_model_does_not_import_internal_interactive_modules() -> None:
    source_path = Path(__file__).with_name("export_model.py")
    syntax_tree = ast.parse(source_path.read_text())
    imported_modules = {
        node.module for node in ast.walk(syntax_tree) if isinstance(node, ast.ImportFrom) and node.module is not None
    }

    assert not any(module.startswith("projects.cosmos3.interactive") for module in imported_modules)


def test_cosmos3_nano_sim_bimanual_export_uses_binary_opt_in_without_manifest_input() -> None:
    source_path = Path(__file__).with_name("export_model.py")
    syntax_tree = ast.parse(source_path.read_text())
    args_class = next(node for node in syntax_tree.body if isinstance(node, ast.ClassDef) and node.name == "Args")
    argument_names = {
        node.target.id
        for node in args_class.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }

    assert "cosmos3_nano_sim_bimanual" in argument_names
    assert "cosmos3_nano_sim_bimanual_window_frames" in argument_names
    assert "cosmos3_nano_sim_bimanual_manifest" not in argument_names
    assert not any(name.startswith("cosmos_dreams") for name in argument_names)


def test_published_lidar_vae_bundle_switch_is_accepted_and_defaults_on() -> None:
    """The published Sim-Auto export command passes --bundle-lidar-vae; the framework export always bundles."""
    source_path = Path(__file__).with_name("export_model.py")
    args_class = next(
        node
        for node in ast.parse(source_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "Args"
    )
    defaults = {
        node.target.id: ast.literal_eval(node.value)
        for node in args_class.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    assert defaults["bundle_lidar_vae"] is True


def test_outer_converter_exclusively_finalizes_causal_artifacts() -> None:
    scripts_dir = Path(__file__).parent
    inner_tree = ast.parse((scripts_dir / "_convert_model_to_diffusers.py").read_text())
    outer_tree = ast.parse((scripts_dir / "convert_model_to_diffusers.py").read_text())

    def count_calls(syntax_tree: ast.AST, function_name: str) -> int:
        return sum(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == function_name
            for node in ast.walk(syntax_tree)
        )

    for function_name in ("copy_action_contract_sources", "apply_causal_manifest"):
        assert count_calls(inner_tree, function_name) == 0
        assert count_calls(outer_tree, function_name) == 1

    outer_calls = {
        node.func.id: node.lineno
        for node in ast.walk(outer_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"_write_diffusers_weight_index", "_write_modular_model_index", "apply_causal_manifest"}
    }
    finalization_line = outer_calls["apply_causal_manifest"]
    assert outer_calls["_write_diffusers_weight_index"] < finalization_line
    assert outer_calls["_write_modular_model_index"] < finalization_line

    checkpoint_copy_lines = [
        node.lineno
        for node in ast.walk(outer_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "copy"
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "checkpoint_metadata_path"
    ]
    assert len(checkpoint_copy_lines) == 1
    assert finalization_line < checkpoint_copy_lines[0]


@pytest.mark.parametrize("skip_source_video_tokenizer", [False, True])
def test_build_export_model_dict_uses_single_process_parallelism(skip_source_video_tokenizer: bool) -> None:
    build_export_model_dict = _load_export_model_dict_builder()
    model_dict = {
        "config": {
            "state_ch": 16,
            "parallelism": {
                "data_parallel_shard_degree": 8,
                "data_parallel_replicate_degree": 2,
                "context_parallel_shard_degree": 4,
                "cfg_parallel_shard_degree": 2,
                "fsdp_master_dtype": "float32",
            },
            "tokenizer": {
                "_target_": "source_video_tokenizer",
                "spatial_compression_factor": 8,
                "temporal_compression_factor": 2,
                "chunk_duration": 25,
                "causal": False,
            },
        }
    }
    original_model_dict = copy.deepcopy(model_dict)

    export_model_dict = build_export_model_dict(
        model_dict,
        skip_source_video_tokenizer=skip_source_video_tokenizer,
    )

    assert model_dict == original_model_dict
    assert export_model_dict["config"]["parallelism"] == {
        "data_parallel_shard_degree": 1,
        "data_parallel_replicate_degree": 1,
        "context_parallel_shard_degree": 1,
        "cfg_parallel_shard_degree": 1,
        "fsdp_master_dtype": "float32",
    }
    if skip_source_video_tokenizer:
        assert export_model_dict["config"]["tokenizer"] == {
            "_target_": "export_video_tokenizer",
            "latent_ch": 16,
            "spatial_compression_factor": 8,
            "temporal_compression_factor": 2,
            "chunk_duration": 25,
            "causal": False,
        }
    else:
        assert export_model_dict["config"]["tokenizer"] == model_dict["config"]["tokenizer"]


def _load_export_model() -> ModuleType:
    """Keep CLI initialization from changing the test process's training mode or autograd state."""
    from unittest.mock import patch

    import torch

    with patch.dict(os.environ), torch.no_grad():
        from cosmos_framework.tools.export import export_model

    return export_model


@pytest.mark.parametrize("prefix", ["model.visual.", "visual."])
def test_visual_checkpoint_selector_accepts_supported_prefixes(prefix: str) -> None:
    _select_visual_checkpoint_tensors = _load_export_model()._select_visual_checkpoint_tensors

    names = [f"{prefix}patch_embed.weight", f"{prefix}blocks.0.weight", "model.language_model.weight"]

    selected_prefix, selected_names = _select_visual_checkpoint_tensors(names)

    assert selected_prefix == prefix
    assert selected_names == names[:2]


def test_visual_checkpoint_selector_rejects_mixed_prefixes() -> None:
    _select_visual_checkpoint_tensors = _load_export_model()._select_visual_checkpoint_tensors

    with pytest.raises(ValueError, match="mixes both supported key prefixes"):
        _select_visual_checkpoint_tensors(["visual.patch_embed.weight", "model.visual.patch_embed.weight"])


@pytest.mark.parametrize("source_prefix", ["model.visual.", "visual."])
def test_visual_checkpoint_rewrite_normalizes_supported_prefixes(source_prefix: str) -> None:
    _rewrite_visual_fqns_for_vfm = _load_export_model()._rewrite_visual_fqns_for_vfm

    state = {f"{source_prefix}patch_embed.weight": object()}

    assert list(_rewrite_visual_fqns_for_vfm(state)) == ["model.net.language_model.visual.patch_embed.weight"]


@pytest.mark.L0
@pytest.mark.CPU
def test_per_view_caption_overrides_follow_the_public_export_tool_rules() -> None:
    from cosmos_framework.inference.config.caption_layout import (
        PER_VIEW_CAPTION_TASK_KEY,
        PER_VIEW_CAPTIONS_KEY,
    )

    resolve_per_view_caption_overrides = _load_export_model().resolve_per_view_caption_overrides

    derived = {PER_VIEW_CAPTIONS_KEY: True, PER_VIEW_CAPTION_TASK_KEY: "av_joint_camera_lidar_transfer"}
    assert resolve_per_view_caption_overrides("auto", None, derived) == derived
    assert resolve_per_view_caption_overrides("off", None, derived) == {PER_VIEW_CAPTIONS_KEY: False}
    # A prepared student config has no dataloaders: the derivation records a merged layout, 'on' overrides it.
    assert (
        resolve_per_view_caption_overrides("on", "av_joint_camera_lidar_transfer", {PER_VIEW_CAPTIONS_KEY: False})
        == derived
    )
    assert resolve_per_view_caption_overrides("on", None, {PER_VIEW_CAPTIONS_KEY: False}) == {
        PER_VIEW_CAPTIONS_KEY: True
    }
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_per_view_caption_overrides("off", "av_joint_camera_lidar_transfer", derived)
    with pytest.raises(ValueError, match="do not tokenize per-view captions"):
        resolve_per_view_caption_overrides("auto", "av_joint_camera_lidar_transfer", {PER_VIEW_CAPTIONS_KEY: False})


@pytest.mark.L0
@pytest.mark.CPU
def test_verify_reads_the_sample_where_the_inference_entry_writes_it(tmp_path: Path) -> None:
    """A multi-output sample is read from its ``0/`` directory, a single-output or receipt-only sample from itself."""
    _verify_sample_output_dir = _load_export_model()._verify_sample_output_dir

    sample_dir = tmp_path / "verify_t2i"
    (sample_dir / "0").mkdir(parents=True)
    assert _verify_sample_output_dir(sample_dir) == sample_dir / "0"
    assert _verify_sample_output_dir(tmp_path / "absent") == tmp_path / "absent"


def test_geometry_caption_layout_survives_hf_snapshot_and_diffusers_export(tmp_path: Path) -> None:
    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
    from cosmos_framework.inference.loading.settings import published_inference_config
    from cosmos_framework.tools.export.export_model import export_caption_metadata
    from cosmos_framework.tools.export.hf_snapshot import write_root_config
    from cosmos_framework.tools.export.multiview_export import carry_exported_caption_metadata

    stream = {
        "_target_": "datasets.get_multiview_lance_generation_dataset",
        "separate_view_text_tokenization": True,
        "unified_camera_geometry": True,
        "add_camera_pose_info_to_caption": True,
        "append_camera_role_to_caption": True,
    }
    training = {"dataloader_train": [stream]}
    exported = export_caption_metadata(training)
    assert exported == {"per_view_captions": True, "generation_geometry_captions": True}
    assert export_caption_metadata(training, mode="off") == {"per_view_captions": False}
    base = {"model": {"config": {}}, **exported}
    (tmp_path / "config.json").write_text(json.dumps(base))
    output = tmp_path / "snapshot"
    output.mkdir()
    for metadata, enabled in ((exported, True), ({"per_view_captions": True}, False)):
        write_root_config(tmp_path, output, None, input_root=metadata)
        converted = dict(base)
        carry_exported_caption_metadata(converted, metadata)
        for root in (json.loads((output / "config.json").read_text()), converted):
            view = published_inference_config(DiffusersSnapshot(output, root, {}, {}, {}))
            assert view.get("per_view_captions") is True
            assert view.get("generation_geometry_captions", False) is enabled


@pytest.mark.parametrize(
    "repository",
    [
        "Qwen/Qwen3-VL-4B-Instruct",
        "Qwen/Qwen3-VL-8B-Instruct",
        "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "Qwen/Qwen3-VL-235B-A22B-Instruct",
        "nvidia/Cosmos-Reason2-2B",
    ],
)
def test_export_registry_pins_public_reasoner_backbones(repository: str) -> None:
    from cosmos_framework.checkpoint.loading import CheckpointConfig
    from cosmos_framework.checkpoint.registrations import register_checkpoints

    register_checkpoints()
    checkpoint = CheckpointConfig.from_uri(f"hf://{repository}")
    assert checkpoint.hf.repository == repository
    assert len(checkpoint.hf.revision) == 40


@pytest.mark.parametrize("training", ["0", "1"])
@pytest.mark.parametrize("first", ["configs.base.defaults.reasoner", "scripts.export_model"])
def test_vit_download_in_fresh_process(training: str, first: str, tmp_path: Path) -> None:
    """The first import fixes the registry's training mode for the lifetime of this process."""
    env = os.environ.copy()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        env.pop(key, None)
    env.update(COSMOS_DEVICE="cpu", COSMOS_INTERNAL="0", COSMOS_TRAINING=training, HF_HUB_OFFLINE="1")
    script = (
        f"import cosmos_framework.{first}\n"
        f"from {__name__} import _check_vit_download\n"
        f"_check_vit_download({training == '0' and first.endswith('.reasoner')})"
    )
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], env=env, check=True, timeout=240)


def _check_vit_download(inference_first: bool) -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    from huggingface_hub.utils import filter_repo_objects

    from cosmos_framework.checkpoint.loading import CheckpointConfig, CheckpointDirHf
    from cosmos_framework.configs.base.defaults import reasoner
    from cosmos_framework.scripts import export_model as entry
    from cosmos_framework.tools.export import export_model as exporter

    class DownloadReached(Exception):
        pass

    root = Path(sys.argv[1])
    argv = ["export_model", "--checkpoint-path", str(root), "--output-dir", str(root / "out"), "--vit"]
    checkpoint = SimpleNamespace(checkpoint_type=exporter.CheckpointType.DCP)
    exporter.register_checkpoints()
    for preset in (
        reasoner.Qwen3VLMoT_VLM_4b_Instruct_Config,
        reasoner.Qwen3VLMoT_VLM_8b_Instruct_Config,
        reasoner.Qwen3VLMoT_VLM_30b_a3b_Instruct_Config,
        reasoner.Qwen3VLMoT_VLM_235b_a22b_Instruct_GCP_Config,
        reasoner.CosmosReason2_VLM_2b_GCP_Config,
    ):
        uri = f"hf://{preset.model_name}"
        registered = CheckpointConfig.from_uri(uri).hf
        assert isinstance(registered, CheckpointDirHf)
        original = registered.include
        if inference_first:
            assert original == ("*.json", "*.txt")
            # Prime the inference request's memoized path. A shallow copy would reuse this text-only snapshot.
            with patch.object(CheckpointDirHf, "_download", return_value=str(root / "tokenizer")):
                registered.download()
        config = {
            "action_gen": False,
            "ema": {"enabled": False},
            "parallelism": {},
            "vlm_config": {"model_name": preset.model_name, "pretrained_weights": {"backbone_path": uri}},
        }
        with (
            patch.object(exporter.CheckpointOverrides, "build_checkpoint", return_value=checkpoint),
            patch.object(exporter, "_load_export_config", return_value=SimpleNamespace(model={"config": config})),
            patch.object(sys, "argv", argv),
            patch.object(exporter, "_coerce_to_base_model", side_effect=AssertionError("Skipped weight download")),
            patch.object(CheckpointDirHf, "_download", autospec=True, side_effect=DownloadReached) as fetch,
            pytest.raises(DownloadReached),
        ):
            entry.main()
        requested = fetch.call_args.args[0]
        assert registered.include == original
        assert requested.repository == preset.model_name
        assert requested.revision == registered.revision
        # Check effective selection from an empty cache for both single-file and sharded checkpoints.
        files = ["config.json", "model.safetensors", "model.safetensors.index.json", "model-00001-of-00002.safetensors"]
        selected = filter_repo_objects(
            files, allow_patterns=list(requested.include) or None, ignore_patterns=list(requested.exclude)
        )
        assert list(selected) == files, (preset.model_name, requested.include)
