# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import struct
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pydantic
import pytest
import torch
from safetensors.torch import load_file, save_file

from cosmos_framework.checkpoint.formats.diffusers_export import (
    REASONER_AUDIO_SUBFOLDER,
    export_reasoner_audio,
)
from cosmos_framework.checkpoint.loading import sanitize_uri
from cosmos_framework.checkpoint.tokenizer_lidar import resolve_artifact_path
from cosmos_framework.configs.core.serialization import (
    deserialize_config_dict,
    serialize_config_dict,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import V1P2_TRANSFER_RANGE_PROJECTION
from cosmos_framework.tools.export import lidar_vae_export

from cosmos_framework.tools.export.export_config_utils import load_json_object
from cosmos_framework.tools.export.lidar_vae_export import (
    LIDAR_VAE_SUBFOLDER,
    LIDAR_VAE_WEIGHTS,
    export_lidar_vae,
    validate_lidar_vae,
    validate_lidar_vae_destination,
)
from cosmos_framework.tools.export.multiview_export import (
    COSMOS3_MULTIVIEW_BACKBONE_TYPE,
    build_lidar_export_config,
    build_multiview_export_config,
    carry_exported_caption_metadata,
    validate_multiview_attention_metadata,
    write_multiview_diffusers_metadata,
)
from cosmos_framework.tools.export.multiview_export_test import _lidar_model_config, _training_config
from cosmos_framework.tools.export.radar_vae_export import (
    RADAR_VAE_SUBFOLDER,
    RADAR_VAE_WEIGHTS,
    radar_model_declarations,
    radar_vae_config,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(scope="module")
def reference_tokenizer() -> Iterator[tuple[Any, dict[str, Any], dict[str, Any]]]:
    # These tests construct the real reference architecture but never execute its
    # attention kernels. Permit header/export testing on machines without NATTEN.
    with pytest.MonkeyPatch.context() as patch:
        if importlib.util.find_spec("natten") is None:
            natten = ModuleType("natten")
            natten.functional = SimpleNamespace(na2d=Mock(side_effect=AssertionError("Unexpected attention execution")))
            patch.setitem(sys.modules, "natten", natten)
        from cosmos_framework.model.tokenizer.lidar.network.transformer_vae import TransformerVAE

        network = {
            "resolution": [128, 1808],
            "in_channels": 3,
            "out_channels": 3,
            "z_dim": 4,
            "formulation": "VAE",
            "base_channels": 4,
            "patch_size": [2, 2],
            "depths": [1, 1, 1, 1],
            "num_heads": [1, 1, 1, 1],
            "temporal_downsample": [False, False, False],
            "temporal_upsample": [False, False, False],
            "bottleneck_3d": True,
            "bottleneck_3d_causal_time": True,
            "bottleneck_3d_rope": True,
        }
        model_config = {
            "lidar_state_ch": 4,
            "lidar_fps": 10,
            "lidar_tokenizer": {
                "network_config": network,
                "range_projection": V1P2_TRANSFER_RANGE_PROJECTION.to_dict(),
                "streaming_chunk_frames": 9,
                "streaming_context_frames": 9,
            },
        }
        model = TransformerVAE(**network).float()
        # Include values that would change if the export rounded through BF16.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.1234567)
        tokenizer = SimpleNamespace(
            model=model,
            latent_mean=torch.arange(4, dtype=torch.float32).reshape(1, 4, 1, 1, 1) / 7,
            latent_std=torch.full((1, 4, 1, 1, 1), 0.9876543),
        )
        yield tokenizer, model_config, lidar_vae_export._resolve_network_config(network)


@pytest.fixture
def artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference_tokenizer: tuple[Any, dict[str, Any], dict[str, Any]]
) -> tuple[Path, dict[str, Any]]:
    tokenizer, model_config, network = reference_tokenizer
    monkeypatch.setattr(lidar_vae_export, "_load_lidar_tokenizer", lambda _: (tokenizer, network))
    config = build_lidar_export_config(model_config)
    source = tmp_path / "hf"
    export_lidar_vae(model_config, source, config)
    return source, config


def test_complete_vae_export_preserves_reference_state(
    artifact: tuple[Path, dict[str, Any]], reference_tokenizer: tuple[Any, dict[str, Any], dict[str, Any]]
) -> None:
    source, config = artifact
    tokenizer, _, network = reference_tokenizer
    folder = validate_lidar_vae(source, config)
    assert {path.name for path in source.iterdir()} == {"lidar_vae"}
    assert {path.name for path in folder.iterdir()} == {"config.json", LIDAR_VAE_WEIGHTS}
    weights = load_file(folder / LIDAR_VAE_WEIGHTS)
    expected = dict(tokenizer.model.state_dict(), latent_mean=tokenizer.latent_mean, latent_std=tokenizer.latent_std)
    assert weights.keys() == expected.keys()
    for name, value in expected.items():
        assert weights[name].dtype == torch.float32
        assert weights[name].is_contiguous()
        assert torch.equal(weights[name], value), name
    metadata = json.loads((folder / "config.json").read_text())
    assert metadata == dict(config, network_config=network)
    assert metadata["dtype"] == "float32"
    assert metadata["sample_posterior"] is False
    assert metadata["apply_validity_mask"] is True
    assert metadata["network_config"]["temporal_mixer"] == "attention"
    assert metadata["range_projection"]["validity_threshold"] == 0.5
    assert metadata["streaming_chunk_frames"] == metadata["streaming_context_frames"] == 9


def test_export_stays_fp32_under_bf16_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference_tokenizer: tuple[Any, dict[str, Any], dict[str, Any]]
) -> None:
    tokenizer, model_config, network = reference_tokenizer
    monkeypatch.setattr(lidar_vae_export, "_load_lidar_tokenizer", lambda _: (tokenizer, network))
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        export_lidar_vae(model_config, tmp_path, build_lidar_export_config(model_config))
    finally:
        torch.set_default_dtype(previous_dtype)
    weights = load_file(tmp_path / LIDAR_VAE_SUBFOLDER / LIDAR_VAE_WEIGHTS)
    assert torch.equal(weights["post_quant_conv.weight"], tokenizer.model.post_quant_conv.weight)


@pytest.mark.parametrize("prefix", ["encoder.", "decoder.", "quant_conv.", "post_quant_conv.", "coords", "latent_mean"])
def test_missing_vae_tensor_fails(artifact: tuple[Path, dict[str, Any]], prefix: str) -> None:
    source, config = artifact
    path = source / LIDAR_VAE_SUBFOLDER / LIDAR_VAE_WEIGHTS
    weights = load_file(path)
    del weights[next(name for name in weights if name.startswith(prefix))]
    save_file(weights, path)
    with pytest.raises(ValueError, match="inventory mismatch.*missing="):
        validate_lidar_vae(source, config)


@pytest.mark.parametrize("change", ["shape", "dtype", "extra", "mean_nan", "std_nan", "std_inf", "std_zero"])
def test_invalid_vae_weights_fail(artifact: tuple[Path, dict[str, Any]], change: str) -> None:
    source, config = artifact
    path = source / LIDAR_VAE_SUBFOLDER / LIDAR_VAE_WEIGHTS
    weights = load_file(path)
    if change == "shape":
        weights["post_quant_conv.weight"] = weights["post_quant_conv.weight"].flatten()
    elif change == "dtype":
        weights["post_quant_conv.weight"] = weights["post_quant_conv.weight"].bfloat16()
    elif change == "extra":
        weights["optimizer.momentum"] = torch.ones(1)
    else:
        name, value = change.split("_")
        weights[f"latent_{name}"].fill_(0.0 if value == "zero" else float(value))
    save_file(weights, path)
    with pytest.raises(ValueError, match="Re-run cosmos_framework.tools.export.export_model"):
        validate_lidar_vae(source, config)


@pytest.mark.parametrize("change", ["network", "missing_default", "range", "streaming", "mask", "version"])
def test_invalid_vae_metadata_fails(artifact: tuple[Path, dict[str, Any]], change: str) -> None:
    source, config = artifact
    path = source / LIDAR_VAE_SUBFOLDER / "config.json"
    metadata = json.loads(path.read_text())
    if change == "network":
        metadata["network_config"]["depths"] = [2, 1, 1, 1]
    elif change == "missing_default":
        metadata["network_config"].pop("temporal_mixer")
    elif change == "range":
        metadata["range_projection"]["max_range_m"] = 99.0
    elif change == "streaming":
        metadata["streaming_context_frames"] = 8
    elif change == "mask":
        metadata["apply_validity_mask"] = "true"
    else:
        metadata["version"] = "1.0"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Invalid LiDAR VAE artifact"):
        validate_lidar_vae(source, config)


@pytest.mark.parametrize("filename", ["config.json", LIDAR_VAE_WEIGHTS])
def test_partial_vae_requires_reexport(artifact: tuple[Path, dict[str, Any]], filename: str) -> None:
    source, config = artifact
    (source / LIDAR_VAE_SUBFOLDER / filename).unlink()
    with pytest.raises(ValueError, match="Re-run cosmos_framework.tools.export.export_model"):
        validate_lidar_vae(source, config)


def test_corrupt_safetensors_has_reexport_error(artifact: tuple[Path, dict[str, Any]]) -> None:
    source, config = artifact
    (source / LIDAR_VAE_SUBFOLDER / LIDAR_VAE_WEIGHTS).write_bytes(b"broken")
    with pytest.raises(ValueError, match="Re-run cosmos_framework.tools.export.export_model"):
        validate_lidar_vae(source, config)


@pytest.mark.parametrize("legacy", ["lidar_encoder", "lidar_decoder"])
def test_legacy_destination_fails_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: str) -> None:
    (tmp_path / legacy).mkdir()
    loader = Mock(side_effect=AssertionError("Tokenizer must not load into a legacy destination"))
    monkeypatch.setattr(lidar_vae_export, "_load_lidar_tokenizer", loader)
    with pytest.raises(ValueError, match="fresh output directory"):
        export_lidar_vae({}, tmp_path, {})
    loader.assert_not_called()


def _converter_namespace() -> dict[str, Any]:
    """Exercise orchestration and real index writers without importing GPU entrypoint setup."""
    source = Path(__file__).with_name("convert_model_to_diffusers.py")
    names = {
        "convert_model_to_diffusers",
        "_local_tokenizer_file",
        "_prepare_tokenizers",
        "_is_edge_model_config",
        "_refuse_existing_weights",
        "_copy_bundled_lidar_vae",
        "_write_bimanual_transformer_metadata",
        "_require_multiview_export_metadata",
        "_write_diffusers_weight_index",
        "_write_modular_model_index",
        "SafetensorsIndexMetadata",
        "SafetensorsIndex",
    }
    nodes = [
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    namespace = {
        "Any": Any,
        "Path": Path,
        "TemporaryDirectory": TemporaryDirectory,
        "nullcontext": nullcontext,
        "pydantic": pydantic,
        "json": json,
        "os": os,
        "shutil": shutil,
        "struct": struct,
        "resolve_artifact_path": resolve_artifact_path,
        "sanitize_uri": sanitize_uri,
        "log": Mock(),
        "register_checkpoints": lambda: None,
        "_initialize_distributed_conversion": lambda _: (0, 1),
        "OmniSetupOverrides": SimpleNamespace(CHECKPOINTS={}),
        "ConfigFileType": SimpleNamespace(MODULE="module"),
        "find_causal_manifest": lambda _: None,
        "find_sim_auto_manifest": lambda _: None,
        "deserialize_config_dict": deserialize_config_dict,
        "serialize_config_dict": serialize_config_dict,
        "load_json_object": load_json_object,
        "build_public_export_model_config": lambda model: model,
        "COSMOS3_MULTIVIEW_BACKBONE_TYPE": COSMOS3_MULTIVIEW_BACKBONE_TYPE,
        "LIDAR_VAE_SUBFOLDER": LIDAR_VAE_SUBFOLDER,
        "LIDAR_VAE_WEIGHTS": LIDAR_VAE_WEIGHTS,
        "RADAR_VAE_SUBFOLDER": RADAR_VAE_SUBFOLDER,
        "RADAR_VAE_WEIGHTS": RADAR_VAE_WEIGHTS,
        "export_lidar_vae": lidar_vae_export.export_lidar_vae,
        "validate_lidar_vae": validate_lidar_vae,
        "validate_lidar_vae_destination": validate_lidar_vae_destination,
        "carry_exported_caption_metadata": carry_exported_caption_metadata,
        "export_reasoner_audio": export_reasoner_audio,
        "REASONER_AUDIO_SUBFOLDER": REASONER_AUDIO_SUBFOLDER,
        "validate_multiview_attention_metadata": validate_multiview_attention_metadata,
        "write_multiview_diffusers_metadata": write_multiview_diffusers_metadata,
        "MODULAR_PIPELINE_CLASSES": {False: ("Cosmos3OmniModularPipeline", "Cosmos3OmniBlocks")},
    }
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(tree, str(source), "exec"), namespace)
    namespace["SafetensorsIndex"].model_rebuild(_types_namespace=namespace)
    return namespace


@pytest.mark.parametrize(
    ("internal", "credential", "error"),
    [
        pytest.param(False, "tokenizer.secret", None, id="public"),
        pytest.param(True, None, None, id="no-credential"),
        pytest.param(True, "tokenizer.secret", FileNotFoundError, id="missing-file"),
        pytest.param(True, "tokenizer.secret", ValueError, id="missing-env"),
        pytest.param(True, "tokenizer.secret", RuntimeError, id="denied"),
    ],
)
def test_conversion_uses_hf_mirrors_when_s3_is_unavailable(
    tmp_path: Path, internal: bool, credential: str | None, error: type[Exception] | None
) -> None:
    namespace = _converter_namespace()
    namespace["INTERNAL"] = internal
    copy = Mock(side_effect=error)
    namespace["easy_io"] = SimpleNamespace(copyfile_to_local=copy)
    sound_path = tmp_path / "diffusion_pytorch_model.safetensors"
    sound_config = tmp_path / "config.json"
    sound_path.touch()
    sound_config.touch()
    lookup = Mock(return_value=SimpleNamespace(hf=SimpleNamespace(download=lambda: tmp_path)))
    namespace["CheckpointConfig"] = SimpleNamespace(maybe_from_uri=lookup)
    storage = {"bucket_name": "bucket", "object_store_credential_path_pretrained": credential}
    sources = {
        "tokenizer": {**storage, "vae_path": "pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth"},
        "sound_tokenizer": {**storage, "avae_path": "s3://bucket/pretrained/tokenizers/audio/avae/model_unwrap.ckpt"},
    }

    paths = namespace["_prepare_tokenizers"](sources, {**sources, "sound_gen": True}, str(tmp_path))

    assert paths == (None, sound_path, sound_config)
    lookup.assert_called_once_with("s3://bucket/pretrained/tokenizers/audio/avae")
    assert copy.call_count == (2 if error else 0)


@pytest.mark.parametrize("source", ["local", "hf", "s3"])
def test_conversion_resolves_configured_tokenizer(tmp_path: Path, source: str) -> None:
    namespace = _converter_namespace()
    namespace["INTERNAL"] = source == "s3"
    video_path = tmp_path / "Wan2.2_VAE.pth"
    video_path.touch()
    copy = Mock(return_value=video_path)
    download = Mock(return_value=video_path)
    namespace["easy_io"] = SimpleNamespace(copyfile_to_local=copy)
    namespace["_download_hf_checkpoint"] = download
    vae_path = {
        "local": str(video_path),
        "hf": "hf://org/repo/Wan2.2_VAE.pth",
        "s3": video_path.name,
    }[source]
    tokenizer = {
        "vae_path": vae_path,
        "bucket_name": "training-bucket",
        "object_store_credential_path_pretrained": "tokenizer.secret",
    }

    assert namespace["_prepare_tokenizers"]({"tokenizer": tokenizer}, {"sound_gen": False}, str(tmp_path)) == (
        video_path,
        None,
        None,
    )
    assert download.call_count == (1 if source == "hf" else 0)
    assert copy.call_count == (1 if source == "s3" else 0)


@pytest.mark.parametrize("layer_module", ["Qwen3VLTextMoTDecoderLayer", "Qwen3VLMoeTextMoTDecoderLayer"])
def test_conversion_rejects_missing_multiview_metadata(layer_module: str) -> None:
    require_metadata = _converter_namespace()["_require_multiview_export_metadata"]
    config = {
        "joint_attn_implementation": "multiview",
        "vlm_config": {"layer_module": layer_module},
    }
    with pytest.raises(ValueError, match="Complete HF multiview export metadata is required"):
        require_metadata(config)


@pytest.mark.parametrize("layer_module", ["Qwen3VLTextMoTDecoderLayer", "Qwen3VLMoeTextMoTDecoderLayer"])
def test_conversion_allows_single_view_without_multiview_metadata(layer_module: str) -> None:
    require_metadata = _converter_namespace()["_require_multiview_export_metadata"]
    require_metadata({"joint_attn_implementation": "flex", "vlm_config": {"layer_module": layer_module}})


def _conversion(
    source: Path,
    output: Path,
    config: dict[str, Any] | None,
    monkeypatch: pytest.MonkeyPatch,
    *,
    config_only: bool = False,
    carry_lidar_vae: bool = False,
    direct_dcp: bool = False,
    radar_config: dict[str, Any] | None = None,
    tokenizer_sources: dict[str, Any] | None = None,
    sensor_tokenizer_sources: dict[str, Any] | None = None,
) -> tuple[Any, Mock]:
    source.mkdir(parents=True, exist_ok=True)
    training = _training_config()
    model_dict = training["model"]
    model_dict["config"].update(
        {
            "action_gen": False,
            "sound_gen": False,
            "vlm_config": {"tokenizer": {}, "model_name": "fixture"},
        }
    )
    if config is not None:
        model_dict["config"].update(
            {
                "lidar_state_ch": config["latent_channels"],
                "lidar_fps": config["fps"],
                "lidar_tokenizer": {
                    name: config[name]
                    for name in (
                        "dtype",
                        "sample_posterior",
                        "apply_validity_mask",
                        "network_config",
                        "range_projection",
                        "streaming_chunk_frames",
                        "streaming_context_frames",
                    )
                },
            }
        )
    if radar_config is not None:
        model_dict["config"].update(radar_model_declarations(radar_config))
        model_dict["config"]["diffusion_expert_config"]["patch_spatial"] = 2
    deployment = (
        build_multiview_export_config(training)
    )
    serialize_config_dict(
        {
            "backbone_type": COSMOS3_MULTIVIEW_BACKBONE_TYPE,
            "per_view_captions": True,
            "multiview": deployment,
        },
        source / "config.json",
    )
    checkpoint_path = source
    vlm = source.parent / "vlm"
    vlm.mkdir(exist_ok=True)
    (vlm / "config.json").write_text("{}")
    checkpoint_metadata = {}
    if direct_dcp:
        checkpoint_path = source.parent / "dcp"
        checkpoint_path.mkdir()
        (checkpoint_path / ".metadata").touch()
        checkpoint_metadata = {"checkpoint_path": str(checkpoint_path), "use_ema_weights": False}
        (source / "deployment_source.json").write_text(
            json.dumps(
                {
                    "checkpoint_path": str(checkpoint_path),
                    "exclude_reasoner_weights_from_checkpoint": True,
                    "reasoner_checkpoint_path": str(vlm),
                    **({"tokenizer_sources": tokenizer_sources} if tokenizer_sources is not None else {}),
                    **(
                        {"sensor_tokenizer_sources": sensor_tokenizer_sources}
                        if sensor_tokenizer_sources is not None
                        else {}
                    ),
                }
            )
        )
    (source / "checkpoint.json").write_text(json.dumps(checkpoint_metadata))
    namespace = _converter_namespace()
    namespace["_prepare_tokenizers"] = lambda *_: (None, None, None)
    namespace["load_model_config_from_hf_config"] = lambda _: model_dict
    namespace["CheckpointDirHf"] = lambda **_: SimpleNamespace(include=("*.json",), download=lambda: vlm)
    if direct_dcp:
        namespace["CheckpointDirHf"] = Mock(side_effect=AssertionError("use the Reasoner recorded in Phase 1"))
    if tokenizer_sources is not None:
        namespace["_load_training_config_with_experiment_discovery"] = Mock(
            side_effect=AssertionError("Tokenizer resolution must not reload the experiment config")
        )

        def prepare_tokenizers(sources: dict[str, Any], *_: Any) -> tuple[Path | None, None, None]:
            assert sources == tokenizer_sources
            video_path = Path(sources["tokenizer"]["vae_path"]) if "tokenizer" in sources else None
            return video_path, None, None

        namespace["_prepare_tokenizers"] = prepare_tokenizers

    def convert(args: Any, **kwargs: Any) -> None:
        if kwargs.get("prepare_tokenizers") is not None:
            backend.tokenizer_paths = kwargs["prepare_tokenizers"]()
        for export_sensor_vae in kwargs.get("sensor_vae_exports", ()):
            export_sensor_vae()
        transformer = Path(args.output) / "transformer"
        transformer.mkdir()
        (transformer / "config.json").write_text("{}")
        save_file({"transformer.weight": torch.ones(1)}, transformer / LIDAR_VAE_WEIGHTS)
        (Path(args.output) / "model_index.json").write_text(
            json.dumps(
                {
                    "_class_name": "Cosmos3OmniDiffusersPipeline",
                    "transformer": ["diffusers", "Cosmos3OmniTransformer"],
                }
            )
        )

    backend = Mock(side_effect=convert)
    inner = ModuleType(
        "cosmos_framework.tools.export._convert_model_to_diffusers"
    )  # G2a (declared): the route wrapper imports the inner converter from cosmos_framework.tools.export
    inner.Args = SimpleNamespace
    inner.convert_model_to_diffusers = backend
    monkeypatch.setitem(sys.modules, inner.__name__, inner)
    # `from cosmos_framework.tools.export import _convert_model_to_diffusers` (the wrapper, :440) returns the
    # package attribute first and consults sys.modules only when it is absent, so a test module that imported the real inner
    # converter earlier in the session (source_model_network_test) would bypass the stub; patch the attribute too.
    import cosmos_framework.tools.export as tools_export

    monkeypatch.setattr(tools_export, "_convert_model_to_diffusers", inner, raising=False)
    checkpoint = SimpleNamespace(
        build_checkpoint=lambda **_: SimpleNamespace(
            download_checkpoint=lambda: checkpoint_path,
            config_file_type="module" if tokenizer_sources is not None else "file",
            experiment="fixture",
            load_model_config_dict=lambda: model_dict,
        )
    )
    args = SimpleNamespace(
        checkpoint=checkpoint,
        output_path=output,
        config_only=config_only,
        skip_vision_encoder=True,
        carry_lidar_vae=carry_lidar_vae,
        distilled_scheduler="auto",
        repo_id=None,
        vlm_checkpoint_path=None,
        reasoner_checkpoint_cache_root=None,
        deployment_metadata_dir=source if direct_dcp else None,
        max_load_size_gib=1.0,
        max_shard_size_gib=1.0,
    )
    return lambda: namespace["convert_model_to_diffusers"](args), backend


def test_conversion_carries_a_legacy_lidar_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, output = tmp_path / "hf", tmp_path / "diffusers"
    run, _ = _conversion(source, output, None, monkeypatch, carry_lidar_vae=True)
    bundle = source / LIDAR_VAE_SUBFOLDER
    bundle.mkdir()
    save_file({"weight": torch.ones(1)}, bundle / LIDAR_VAE_WEIGHTS)
    run()
    assert (output / LIDAR_VAE_SUBFOLDER / LIDAR_VAE_WEIGHTS).read_bytes() == (bundle / LIDAR_VAE_WEIGHTS).read_bytes()


@pytest.mark.parametrize(
    "direct_dcp",
    [
        pytest.param(False, id="flat-hf"),
    ],
)
def test_conversion_copies_vae_and_excludes_it_from_indexes(
    artifact: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct_dcp: bool
) -> None:
    source, config = artifact
    output = tmp_path / "diffusers"
    run, backend = _conversion(
        source,
        output,
        config,
        monkeypatch,
        direct_dcp=direct_dcp,
    )
    run()
    backend.assert_called_once()
    for name in ("config.json", LIDAR_VAE_WEIGHTS):
        assert (source / LIDAR_VAE_SUBFOLDER / name).read_bytes() == (output / LIDAR_VAE_SUBFOLDER / name).read_bytes()
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {"transformer.weight": f"transformer/{LIDAR_VAE_WEIGHTS}"}
    assert index["metadata"]["total_size"] == 4
    for name in ("model_index.json", "modular_model_index.json"):
        assert "lidar_vae" not in json.loads((output / name).read_text())
    assert not (output / "lidar_encoder").exists()
    validate_lidar_vae(output, config)


def test_legacy_hf_fails_before_transformer_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "hf"
    (source / "lidar_encoder").mkdir(parents=True)
    run, backend = _conversion(
        source, tmp_path / "output", build_lidar_export_config(_lidar_model_config()), monkeypatch
    )
    with pytest.raises(ValueError, match="Re-run cosmos_framework.tools.export.export_model"):
        run()
    backend.assert_not_called()
    assert not (tmp_path / "output").exists()


def test_incomplete_decoder_fails_before_transformer_conversion(
    artifact: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, config = artifact
    path = source / LIDAR_VAE_SUBFOLDER / LIDAR_VAE_WEIGHTS
    weights = load_file(path)
    del weights["post_quant_conv.bias"]
    save_file(weights, path)
    run, backend = _conversion(source, tmp_path / "output", config, monkeypatch)
    with pytest.raises(ValueError, match="inventory mismatch"):
        run()
    backend.assert_not_called()


@pytest.mark.parametrize("config_only", [False, True])
def test_camera_only_conversion_does_not_require_vae(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_only: bool
) -> None:
    run, backend = _conversion(tmp_path / "hf", tmp_path / "output", None, monkeypatch, config_only=config_only)
    run()
    assert backend.call_count == int(not config_only)
    assert not (tmp_path / "output" / LIDAR_VAE_SUBFOLDER).exists()






def test_conversion_carries_exported_caption_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "hf"
    output = tmp_path / "output"
    run, _ = _conversion(source, output, None, monkeypatch)
    source_config_path = source / "config.json"
    source_config = json.loads(source_config_path.read_text())
    source_config["per_view_caption_task"] = "av_joint_camera_lidar_transfer"
    source_config_path.write_text(json.dumps(source_config))

    run()

    converted_config = json.loads((output / "config.json").read_text())
    assert converted_config["per_view_captions"] is True
    transformer_config = json.loads((output / "transformer" / "config.json").read_text())
    assert transformer_config["multiview"] == source_config["multiview"]
    assert "per_view_captions" not in transformer_config["multiview"]
    assert "separate_view_text_tokenization" not in transformer_config["multiview"]
    assert converted_config["per_view_caption_task"] == "av_joint_camera_lidar_transfer"


@pytest.mark.parametrize("value", [None, "false", 0, False])
def test_conversion_rejects_missing_or_invalid_caption_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: Any
) -> None:
    source = tmp_path / "hf"
    run, backend = _conversion(source, tmp_path / "output", None, monkeypatch)
    config_path = source / "config.json"
    config = json.loads(config_path.read_text())
    if value is None:
        config.pop("per_view_captions")
    else:
        config["per_view_captions"] = value
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="per_view_captions"):
        run()
    backend.assert_not_called()


def test_raw_multiview_dcp_requires_hf_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "dcp"
    output = tmp_path / "output"
    run, backend = _conversion(source, output, None, monkeypatch)
    (source / ".metadata").write_bytes(b"")
    with pytest.raises(ValueError, match="export_model.py"):
        run()
    backend.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("change", ["missing", "obsolete", "missing_rig"])
def test_incomplete_hf_metadata_fails_before_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    source = tmp_path / "hf"
    run, backend = _conversion(source, tmp_path / "output", None, monkeypatch)
    path = source / "config.json"
    config = json.loads(path.read_text())
    if change == "missing":
        del config["multiview"]
    elif change == "obsolete":
        config["multiview"]["schema_version"] = 3
    else:
        del config["multiview"]["rig_view_embedding"]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        run()
    backend.assert_not_called()
    assert not (tmp_path / "output").exists()


def test_joint_config_only_skips_vae_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loader = Mock(side_effect=AssertionError("Config-only must not construct a VAE"))
    monkeypatch.setattr(lidar_vae_export, "_expected_state", loader)
    run, backend = _conversion(
        tmp_path / "hf",
        tmp_path / "output",
        build_lidar_export_config(_lidar_model_config()),
        monkeypatch,
        config_only=True,
    )
    run()
    backend.assert_not_called()
    loader.assert_not_called()
    assert not (tmp_path / "output" / LIDAR_VAE_SUBFOLDER).exists()
