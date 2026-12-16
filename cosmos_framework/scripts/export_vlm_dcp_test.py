# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cosmos_framework.scripts.export_vlm_dcp import (
    fingerprint_model_files,
    infer_vlm_base_model,
    infer_vlm_lora_config,
    is_vlm_training_config,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_export_inputs_are_inferred_without_rewriting_user_path(tmp_path) -> None:
    supplied = tmp_path / "model-source"
    supplied.mkdir()
    (supplied / "config.json").write_text('{"model_type":"qwen3_vl"}\n')
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "_target_": "cosmos_framework.model.generator.vlm_model.VLMModel",
                "model": {
                    "config": {
                        "policy": {
                            "backbone": {"model_name": str(supplied)},
                            "lora_enabled": True,
                            "lora_rank": 8,
                            "lora_alpha": 16,
                            "lora_target_modules": "q_proj,v_proj",
                        }
                    }
                },
            }
        )
    )
    assert is_vlm_training_config(config)
    assert infer_vlm_base_model(config) == str(supplied)
    assert infer_vlm_lora_config(config)["rank"] == 8
    fingerprint = fingerprint_model_files(supplied)
    assert fingerprint["source"] == str(supplied)
    assert fingerprint["resolved"] == str(supplied.resolve())
    assert fingerprint["files"]["config.json"]


@pytest.mark.parametrize("route", ["reasoner", "videophy2", "export"])
def test_edge_registration_before_loading_weights(tmp_path, monkeypatch, route):
    """Run each loader up to the HF weights call, including the actual Edge import."""
    from transformers import AutoConfig, AutoModelForImageTextToText

    from cosmos_framework.data.reasoner.processors import cosmos3_edge_processing
    from cosmos_framework.inference.reasoner import runtime
    from cosmos_framework.scripts import export_vlm_dcp
    from cosmos_framework.scripts.reasoner import eval_videophy2

    (tmp_path / "config.json").write_text('{"model_type": "cosmos3_edge"}')
    (tmp_path / ".metadata").touch()
    (tmp_path / "meta.json").write_text("[]")
    monkeypatch.setattr(runtime, "ensure_evaluation_checkpoint", lambda *a, **kw: str(tmp_path))
    monkeypatch.setattr(cosmos3_edge_processing, "build_cosmos3_edge_processor", lambda *_: None)

    class BeforeWeights(Exception):
        pass

    def check_registered(path, **kwargs):
        assert AutoConfig.from_pretrained(path, trust_remote_code=False).model_type == "cosmos3_edge"
        raise BeforeWeights

    monkeypatch.setattr(AutoModelForImageTextToText, "from_pretrained", check_registered)
    with pytest.raises(BeforeWeights):
        if route == "reasoner":
            runtime.CosmosFrameworkRuntime(str(tmp_path))
        elif route == "videophy2":
            args = SimpleNamespace(val_root=tmp_path, results_dir=tmp_path, hf_ckpt=str(tmp_path), n=None, batch_size=1)
            eval_videophy2._run_inference(args, 0, 1, 0)
        else:
            export_vlm_dcp.export_vlm_dcp(
                tmp_path,
                config_file=tmp_path / "config.json",
                output_dir=tmp_path / "out",
                base_model_path_or_uri=str(tmp_path),
            )


@pytest.mark.parametrize("legacy", [False, True])
def test_evaluation_routes_saved_reasoner_to_vlm_export(tmp_path, monkeypatch, legacy):
    from cosmos_framework.checkpoint import reasoner
    from cosmos_framework.configs.base.reasoner.defaults.model import VLM_FSDP_CONFIG
    from cosmos_framework.configs.core.serialization import serialize_config
    from cosmos_framework.scripts import export_vlm_dcp

    config = tmp_path / "config.yaml"
    if legacy:
        config.write_text("model:\n  _target_: cosmos_framework.model.generator.vlm_model.VLMModel\n")
    else:
        serialize_config(VLM_FSDP_CONFIG, config)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / ".metadata").touch()

    def export(source, *, config_file, output_dir, base_model_path_or_uri):
        assert source == checkpoint and config_file == config
        output_dir.mkdir()
        (output_dir / "config.json").write_text("{}")
        (output_dir / "checkpoint.json").write_text("{}")
        (output_dir / "model.safetensors").write_bytes(b"test")

    monkeypatch.setattr(export_vlm_dcp, "export_vlm_dcp", export)
    out = tmp_path / "export"
    assert reasoner._ensure_hf_checkpoint(str(checkpoint), config_file=str(config), export_dir=str(out)) == str(out)
    config.write_text("model:\n  _target_: other.Model\n# cosmos_framework.model.generator.vlm_model.VLMModel\n")
    assert not is_vlm_training_config(config)


def test_edge_sft_recipe_loads_nemotron_resource(tmp_path, monkeypatch):
    from cosmos_framework.configs.base.experiment.sft.models.edge_model_config import EDGE_MODEL_CONFIG
    from cosmos_framework.model.mot.unified_mot import Nemotron3DenseVLMoTConfig

    monkeypatch.chdir(tmp_path)
    base = EDGE_MODEL_CONFIG["vlm_config"]["model_instance"].config.base_config
    assert isinstance(Nemotron3DenseVLMoTConfig.from_json_file(base.json_file), Nemotron3DenseVLMoTConfig)


def test_reasoner_checkpoint_registration(monkeypatch):
    from hydra.core.config_store import ConfigStore

    from cosmos_framework.configs.base.reasoner.defaults import checkpointer
    from cosmos_framework.configs.core.registry import locate

    store = ConfigStore.instance()
    monkeypatch.setattr(store, "repo", {})
    checkpointer.register_checkpoint()
    checkpointer.register_ckpt_type()
    assert store.load("checkpoint/local.yaml").node.load_from_object_store.enabled is False
    assert store.load("checkpoint/s3.yaml").node.load_from_object_store.enabled is True
    target = store.load("ckpt_type/dcp.yaml").node._target_
    assert (locate(target) if isinstance(target, str) else target) is checkpointer.DistributedCheckpointer
