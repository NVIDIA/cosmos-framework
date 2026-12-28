# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The public T2I DPO recipe is catalog-free and uses synthetic preference pairs."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.configs.dpo_t2i_public import make_config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_public_dpo_recipe_is_self_contained(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve operator artifacts without importing an inherited experiment."""
    monkeypatch.setenv("DPO_TOKENIZER_PATH", "/models/Wan2.2_VAE.pth")
    monkeypatch.setenv("DPO_BASE_CHECKPOINT", "/models/cosmos3-dpo-base")

    config = make_config()

    assert config.defaults == ["_self_"]
    assert config.algorithm == "dpo"
    assert config.grid.backend == "local"
    assert config.grid.grouping == "single"
    assert config.grid.ranks == 4
    assert config.trainer.distributed_parallelism == "fsdp"

    model = config.model.config
    assert model.resolution == "256"
    assert model.state_t == 1
    assert model.sound_gen is False
    assert model.action_gen is False
    assert model.parallelism.data_parallel_shard_degree == 4
    assert model.tokenizer.bucket_name == ""
    assert model.tokenizer.object_store_credential_path_pretrained is None
    assert model.tokenizer.vae_path == "/models/Wan2.2_VAE.pth"
    assert model.vlm_config.model_name == "Qwen/Qwen3-VL-8B-Instruct"
    assert model.vlm_config.tokenizer.config_variant == "hf"
    assert model.vlm_config.pretrained_weights.enabled is False
    assert model.vlm_config.pretrained_weights.backbone_path == ""
    assert model.vlm_config.pretrained_weights.credentials_path == ""
    # Cosmos3-Nano carries the Qwen3-VL vision tower; build it so the base DCP loads key for key.
    assert model.vlm_config.model_instance.config.include_visual is True

    assert config.rl.init_from == "/models/cosmos3-dpo-base"
    # The sound and action heads exist only in the base checkpoint; T2I DPO does not build them.
    assert config.rl.init_keys_to_skip_loading == [
        "llm2sound.weight",
        "llm2sound.bias",
        "sound2llm.weight",
        "sound2llm.bias",
        "sound_modality_embed",
        "action2llm.bias.weight",
        "action2llm.fc.weight",
        "action_modality_embed",
        "llm2action.bias.weight",
        "llm2action.fc.weight",
    ]
    assert config.rl.max_steps == 1000
    assert config.rl.save_every == 0
    assert config.rl.optimizer.name == "adamw"
    assert config.rl.ref.build_ref is True
    assert config.rl.ref.update_every == 0
    assert config.rl.data.synthetic_pairs == 64
    assert config.rl.data.media == "image"
    assert config.rl.data.num_frames == 1
    assert config.rl.data.shuffle is False


def test_public_dpo_recipe_loads_and_interpolates_executor_config(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise load_config + dump_resolved + OmegaConf interpolation so ${executor.config} resolves standalone."""
    from omegaconf import OmegaConf

    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.posttrain.utils.entry import dump_resolved

    monkeypatch.setenv("DPO_TOKENIZER_PATH", "/models/Wan2.2_VAE.pth")
    monkeypatch.setenv("DPO_BASE_CHECKPOINT", "/models/cosmos3-dpo-base")

    loaded = load_config("cosmos_framework/posttrain/configs/dpo_t2i_public.py", ["--"])
    assert getattr(loaded, "executor", None) is not None
    dump_resolved(loaded, str(tmp_path))
    resolved = OmegaConf.to_container(OmegaConf.load(tmp_path / "config_resolved.yaml"), resolve=True)
    assert isinstance(resolved, dict)
    assert resolved["model"]["executor_config"] == resolved["executor"]["config"]


def test_public_ppo_4gpu_recipe_passes_policy_and_critic_preflight() -> None:
    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.posttrain.config.config_ppo import validate_ppo_config

    config = load_config("cosmos_framework/posttrain/configs/ppo_qwen06b_public_4gpu.py", ["--"])
    assert config.rl.master_dtype == "float32"
    assert config.rl.optimizer.name == "adamw"
    assert config.rl.critic_optimizer.name == "adamw"
    validate_ppo_config(config)


@pytest.mark.parametrize("role", ["reference", "critic"])
def test_public_ppo_single_rank_role_setup(role: str, tmp_path) -> None:
    """Load a small local Qwen checkpoint through the same single-rank path used by PPO."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.posttrain.entrypoints.ppo import _build_model_role, model_parallelism

    config = load_config("cosmos_framework/posttrain/configs/ppo_qwen06b_public_4gpu.py", ["--"])
    ranks = getattr(config.grid, f"{role}_ranks")
    assert ranks == 1 and model_parallelism(config, role, ranks) == (1, 1)
    tiny = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    Qwen3ForCausalLM(tiny).save_pretrained(tmp_path)
    getattr(config, f"{role}_model_hf").name_or_path = str(tmp_path)
    model, pdims = _build_model_role(config, role, config.rl)
    assert pdims is None
    base = model.base_model if role == "critic" else model
    assert base.compute_dtype == torch.bfloat16
    assert base.mixed_precision_mode == "autocast"
    assert base.shard_plan.param_dtype is None
    assert {p.dtype for p in model.parameters()} == {torch.float32}


def test_public_opd_4gpu_recipe_passes_controller_preflight() -> None:
    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.config.build import select_policy_backend
    from cosmos_framework.posttrain.config.model import DataPackerConfig
    from cosmos_framework.posttrain.entrypoints import opd

    config = load_config("cosmos_framework/posttrain/configs/opd_qwen1p5b_countdown_public_4gpu.py", ["--"])
    assert config.rl.master_dtype == "float32"
    assert config.rl.optimizer.name == "adamw"
    selection = select_policy_backend(config)
    with pytest.raises(SystemExit) as ok_exit:
        opd._validate_and_exit(
            instantiate(config.rl),
            instantiate(config.rollout),
            instantiate(config.grid),
            selection.backend,
            selection.model_config,
            selection.model_id,
            instantiate(getattr(config, "data_packer", DataPackerConfig())),
            config=config,
        )
    assert ok_exit.value.code == 0

    # Verify the OPD preflight rejects BF16 master storage with plain AdamW.
    bad_config = load_config(
        "cosmos_framework/posttrain/configs/opd_qwen1p5b_countdown_public_4gpu.py",
        ["--", "rl.master_dtype=bfloat16"],
    )
    bad_selection = select_policy_backend(bad_config)
    with pytest.raises(SystemExit) as bad_exit:
        opd._validate_and_exit(
            instantiate(bad_config.rl),
            instantiate(bad_config.rollout),
            instantiate(bad_config.grid),
            bad_selection.backend,
            bad_selection.model_config,
            bad_selection.model_id,
            instantiate(getattr(bad_config, "data_packer", DataPackerConfig())),
            config=bad_config,
        )
    assert bad_exit.value.code == 1


def test_language_nft_qwen3vl_gsm8k_uses_portable_native_backend(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.posttrain.config.build import normalize_model_backend

    jsonl = tmp_path / "gsm8k.jsonl"
    jsonl.write_text('{"question": [{"role": "user", "content": "1+1?"}], "answer": "#### 2"}\n')
    monkeypatch.setenv("TRAIN_JSONL", str(jsonl))
    config = load_config("cosmos_framework/posttrain/configs/language_nft_qwen3vl_gsm8k.py", ["--"])
    assert config.model_backend == "native"
    assert normalize_model_backend(config.model_backend) in ("i4", "native")


def test_dpo_init_keys_to_skip_loading_must_be_unique_non_empty_strings() -> None:
    from cosmos_framework.posttrain.config.rl import DPOConfig

    with pytest.raises(TypeError):
        DPOConfig(init_keys_to_skip_loading="llm2sound.weight")
    with pytest.raises(TypeError):
        DPOConfig(init_keys_to_skip_loading=[""])
    with pytest.raises(ValueError):
        DPOConfig(init_keys_to_skip_loading=["llm2sound.weight", "llm2sound.weight"])
