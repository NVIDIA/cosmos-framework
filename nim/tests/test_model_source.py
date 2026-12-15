# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from pathlib import Path

import pytest

from cosmos3_serving.model.model_source import (
    inspect_checkpoint_config,
    materialize_model_source,
    parse_model_source,
    validate_checkpoint_directory,
    validate_dflash_checkpoint_directory,
)


def _config(*, size="nano", precision="bf16", layout="reasoner"):
    hidden_size, layers = {
        "edge": (2048, 28),
        "nano": (4096, 36),
        "super": (5120, 64),
    }[size]
    architectures = {
        "edge": "Cosmos3EdgeForConditionalGeneration",
        "omni": "Cosmos3ForConditionalGeneration",
        "reasoner": "Qwen3VLForConditionalGeneration",
    }
    model_types = {
        "edge": "cosmos3_edge",
        "omni": "cosmos3_omni",
        "reasoner": "qwen3_vl",
    }
    config = {
        "architectures": [architectures[layout]],
        "model_type": model_types[layout],
        "text_config": {
            "hidden_size": hidden_size,
            "num_hidden_layers": layers,
            "torch_dtype": "bfloat16",
        },
    }
    if precision != "bf16":
        config["quantization_config"] = {
            "quant_algo": {"fp8": "FP8", "nvfp4": "NVFP4"}[precision]
        }
    return config


def _checkpoint(root: Path, **config_kwargs) -> Path:
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(_config(**config_kwargs)), encoding="utf-8"
    )
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "processor_config.json").write_text("{}", encoding="utf-8")
    return root


def _dflash_checkpoint(root: Path) -> Path:
    root.mkdir()
    (root / "config.json").write_text('{"model_type": "dflash"}', encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    return root


@pytest.mark.parametrize(
    ("source_value", "repo_id", "revision"),
    [
        ("/models/reasoner", None, "main"),
        (
            "hf://nvidia/cosmos3-reasoner",
            "nvidia/cosmos3-reasoner",
            "main",
        ),
        ("hf://org/model:v2", "org/model", "v2"),
    ],
)
def test_parse_model_source(source_value, repo_id, revision):
    source = parse_model_source(source_value)
    assert source is not None
    assert source.original_value == source_value
    assert source.repo_id == repo_id
    assert source.revision == revision


@pytest.mark.parametrize(
    "source_value",
    [
        "relative/model",
        "https://huggingface.co/org/model",
        "hf://token@org/model",
        "hf://org/model:",
        "/",
        "/..",
    ],
)
def test_parse_model_source_rejects_unsupported_or_unsafe_values(source_value):
    with pytest.raises(ValueError):
        parse_model_source(source_value)


@pytest.mark.parametrize(
    "source_value",
    ["relative/dflash", "hf://nvidia/cosmos3-dflash:release"],
)
def test_parse_dflash_source_requires_an_absolute_local_path(source_value):
    with pytest.raises(ValueError, match="COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH"):
        parse_model_source(
            source_value,
            env_var_name="COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH",
            allow_huggingface=False,
        )


def test_config_inference_supports_edge_standalone_and_full_omni_layouts():
    edge = inspect_checkpoint_config(_config(size="edge", layout="edge"))
    assert (edge.model_variant, edge.precision) == (
        "edge",
        "bf16",
    )

    standalone = inspect_checkpoint_config(_config(size="nano", precision="fp8"))
    assert (standalone.model_variant, standalone.precision) == (
        "nano",
        "fp8",
    )

    omni = inspect_checkpoint_config(
        _config(size="super", precision="nvfp4", layout="omni")
    )
    assert (omni.model_variant, omni.precision) == (
        "super",
        "nvfp4",
    )


def test_config_inference_rejects_nonexistent_reasoner_architecture():
    config = _config()
    config["architectures"] = ["Cosmos3ReasonerForConditionalGeneration"]
    config["model_type"] = "cosmos3_reasoner"

    with pytest.raises(ValueError, match="not a supported Cosmos3 Reasoner"):
        inspect_checkpoint_config(config)


def test_validate_checkpoint_directory_checks_indexed_shards(tmp_path):
    root = _checkpoint(tmp_path / "model")
    (root / "model.safetensors").unlink()
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="indexed weight"):
        validate_checkpoint_directory(root)


def test_validate_edge_checkpoint_with_nested_transformer_weights(tmp_path):
    root = _checkpoint(tmp_path / "model", size="edge", layout="edge")
    (root / "model.safetensors").unlink()
    transformer = root / "transformer"
    transformer.mkdir()
    (transformer / "model.safetensors").write_bytes(b"weights")

    checkpoint = validate_checkpoint_directory(root)

    assert (checkpoint.model_variant, checkpoint.precision) == (
        "edge",
        "bf16",
    )


@pytest.mark.parametrize("n_routed_experts", [None, 0])
def test_validate_edge_checkpoint_requires_dense_config(tmp_path, n_routed_experts):
    root = _checkpoint(tmp_path / "edge", size="edge", layout="edge")
    config = json.loads((root / "config.json").read_text())
    if n_routed_experts is not None:
        config["text_config"]["n_routed_experts"] = n_routed_experts
    (root / "config.json").write_text(json.dumps(config))
    validate_checkpoint_directory(root)


@pytest.mark.parametrize("n_routed_experts", [1, 8, True, "0"])
def test_validate_edge_checkpoint_rejects_moe(tmp_path, n_routed_experts):
    root = _checkpoint(tmp_path / "edge", size="edge", layout="edge")
    config = json.loads((root / "config.json").read_text())
    config["text_config"]["n_routed_experts"] = n_routed_experts
    (root / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Edge checkpoint must be dense"):
        validate_checkpoint_directory(root)


def test_validate_dflash_checkpoint_requires_only_config_and_weights(tmp_path):
    root = _dflash_checkpoint(tmp_path / "dflash")

    validate_dflash_checkpoint_directory(root)

    assert {path.name for path in root.iterdir()} == {
        "config.json",
        "model.safetensors",
    }


@pytest.mark.parametrize("missing", ["config.json", "model.safetensors"])
def test_validate_dflash_checkpoint_rejects_missing_required_file(tmp_path, missing):
    root = _dflash_checkpoint(tmp_path / "dflash")
    (root / missing).unlink()

    with pytest.raises(FileNotFoundError, match=missing):
        validate_dflash_checkpoint_directory(root)


def test_local_checkpoint_allows_disabled_downloads(tmp_path):
    checkpoint = _checkpoint(tmp_path / "local-reasoner")
    source = parse_model_source(str(checkpoint))
    assert source is not None

    local_path = materialize_model_source(
        source,
        cache_dir=tmp_path / "unused-cache",
        hf_token=None,
        download_disabled=True,
    )

    assert local_path == checkpoint
    assert validate_checkpoint_directory(local_path).model_variant == "nano"


def test_huggingface_rejects_disabled_model_downloads(
    tmp_path,
):
    source = parse_model_source("hf://nvidia/cosmos3-reasoner:release")
    assert source is not None
    with pytest.raises(ValueError, match="resolving hf:// requires a model download"):
        materialize_model_source(
            source,
            cache_dir=tmp_path / "cache",
            hf_token="secret",
            download_disabled=True,
        )


def test_edge_modelopt_precision_is_read_from_quantization_sidecar(tmp_path):
    root = _checkpoint(tmp_path / "edge", size="edge", layout="edge")
    (root / "hf_quant_config.json").write_text(
        json.dumps({"quant_method": "modelopt", "quant_algo": "FP8"})
    )
    info = validate_checkpoint_directory(root)
    assert (info.model_variant, info.precision) == ("edge", "fp8")
