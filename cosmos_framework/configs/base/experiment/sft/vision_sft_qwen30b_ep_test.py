# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Compose the public sparse SFT experiment without downloading weights or opening a GPU."""

import json
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_EXPERIMENT = "vision_sft_qwen30b_ep"
_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"


@pytest.fixture
def compose(monkeypatch, tmp_path):
    from cosmos_framework.configs.base.config import load_config

    monkeypatch.setenv("DATASET_PATH", str(tmp_path))
    monkeypatch.setenv("QWEN30B_PATH", str(tmp_path / "qwen"))
    monkeypatch.setenv("WAN_VAE_PATH", str(tmp_path / "Wan2.2_VAE.pth"))

    def load(*overrides):
        return load_config(
            "cosmos_framework/configs/base/config.py",
            ["--", f"experiment={_EXPERIMENT}", *overrides],
            experiment_module=f"cosmos_framework.configs.base.experiment.sft.{_EXPERIMENT}",
        )

    return load


def test_sparse_backbone_and_training_inputs(compose, tmp_path):
    from cosmos_framework.configs.base.defaults.reasoner import Qwen3VLMoT_VLM_30b_a3b_Instruct_Config
    from cosmos_framework.configs.base.experiment.sft.vision_sft_nano import vision_sft_nano
    from cosmos_framework.configs.core.registry import locate
    from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM

    preset = Qwen3VLMoT_VLM_30b_a3b_Instruct_Config
    original = (
        preset.tokenizer.config_variant,
        preset.tokenizer.tokenizer_type,
        preset.pretrained_weights.backbone_path,
    )
    config = compose()
    model = config.model.config
    vlm = model.vlm_config
    assert vlm.model_name == _MODEL
    assert vlm.tokenizer.tokenizer_type == str(tmp_path / "qwen")
    assert vlm.tokenizer.config_variant == "hf"
    target = vlm.model_instance._target_
    assert (locate(target) if isinstance(target, str) else target) is Qwen3VLMoeTextForCausalLM
    path = Path(vlm.model_instance.config.base_config.json_file)
    text = json.loads(path.read_text(encoding="utf-8"))["text_config"]
    assert (text["num_hidden_layers"], text["num_experts"], text["num_experts_per_tok"]) == (48, 128, 8)
    assert vlm.pretrained_weights.enabled and not vlm.pretrained_weights.credentials_path
    assert vlm.pretrained_weights.backbone_path == str(tmp_path / "qwen")
    assert model.diffusion_expert_config.load_weights_from_pretrained
    assert not model.exclude_reasoner_weights_from_checkpoint
    assert not model.compile.enabled and not model.ema.enabled
    assert not config.executor.config.ema.enabled
    assert model.tokenizer.vae_path == str(tmp_path / "Wan2.2_VAE.pth")
    assert config.dataloader_train.max_samples_per_batch == 1
    assert config.dataloader_train.dataloader.num_workers == 1
    assert config.trainer.grad_accum_iter == 2 and config.trainer.seed == 42
    assert vision_sft_nano.dataloader_train.max_samples_per_batch is None
    video = config.dataloader_train.dataloader.datasets.video.dataset
    assert list(video.jsonl_paths) == [str(tmp_path / "train/video_dataset_file.jsonl")]
    assert video.tokenizer_config.tokenizer_type == vlm.tokenizer.tokenizer_type
    assert video.tokenizer_config.config_variant == "hf"
    assert list(config.optimizer.keys_to_select) == ["moe_gen", "time_embedder", "vae2llm", "llm2vae"]
    assert config.trainer.callbacks.load_pretrained is not None
    assert config.optimizer.optimizer_type == "AdamW" and config.optimizer.fused
    assert config.checkpoint.save_on_train_end and not config.checkpoint.save_to_object_store.enabled
    assert not config.checkpoint.load_path and not config.checkpoint.load_from_object_store.enabled
    assert config.checkpoint.strict_resume and config.checkpoint.load_training_state
    assert not config.checkpoint.keys_not_to_resume and not config.checkpoint.keys_to_skip_loading
    assert config.checkpoint.save_iter == 20 < config.trainer.max_iter == 25
    assert vision_sft_nano.model.config.vlm_config.model_name == "Qwen/Qwen3-VL-8B-Instruct"
    assert vision_sft_nano.model.config.ema.enabled and vision_sft_nano.model.config.compile.enabled
    assert (
        preset.tokenizer.config_variant,
        preset.tokenizer.tokenizer_type,
        preset.pretrained_weights.backbone_path,
    ) == original


def test_first_segment_keeps_resume_directory(compose):
    config = compose("trainer.max_iter=20")
    assert config.checkpoint.save_iter == config.trainer.max_iter == 20
    assert config.job.name == "vision_sft_qwen30b_ep2"


@pytest.mark.parametrize("degree", [2, 1, 4, 3], ids=["default", "reference", "four-way", "invalid"])
def test_four_rank_topology(compose, degree):
    from cosmos_framework.parallelism.mesh import ParallelDims

    overrides = [] if degree == 2 else [f"model.config.parallelism.expert_parallel_shard_degree={degree}"]
    config = compose(*overrides)
    parallel = config.model.config.parallelism
    assert config.job.name == f"{_EXPERIMENT}{degree}"
    assert parallel.expert_parallel_backend == "all_to_all"
    assert parallel.expert_parallel_shard_degree == degree
    assert parallel.context_parallel_shard_degree == parallel.data_parallel_replicate_degree == 1
    assert parallel.data_parallel_shard_degree == 4
    # Older releases infer expert DP from world size and EP. Newer configs
    # expose the same defaults. Check both before exercising the common API.
    assert getattr(parallel, "expert_data_parallel_shard_degree", -1) == -1
    assert getattr(parallel, "expert_data_parallel_replicate_degree", 1) == 1
    kwargs = dict(
        world_size=4,
        ep=parallel.expert_parallel_shard_degree,
        dp_shard=parallel.data_parallel_shard_degree,
        dp_replicate=parallel.data_parallel_replicate_degree,
        cp=parallel.context_parallel_shard_degree,
        lb=parallel.vae_load_balance_group_size,
        cfgp=parallel.cfg_parallel_shard_degree,
    )
    if degree == 3:
        with pytest.raises(ValueError, match="Invalid parallel dims"):
            ParallelDims(**kwargs)
    else:
        dims = ParallelDims(**kwargs)
        if degree > 1:
            assert dims.dp_shard_with_ep == 4 // degree
