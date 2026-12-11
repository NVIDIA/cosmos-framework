# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Generator settings survive vLLM-Omni's own config and attention planning."""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm_omni")
from cosmos3_serving.configs import GeneratorConfig  # noqa: E402
from cosmos3_serving.generator.runtime import diffusion  # noqa: E402

from conftest import host, use_host  # noqa: E402


def generator(*, cfg=1, tp=1, ulysses=1, dp=1, precision="bf16"):
    return GeneratorConfig(
        core={
            "model_variant": "nano", "precision": precision, "num_gpus": cfg * tp * ulysses * dp,
            "performance_profile": "throughput" if dp > 1 else "latency",
        },
        parallelism={"cfg_size": cfg, "tp_size": tp, "ulysses_size": ulysses, "dp_replicas": dp},
    ).resolve()


@pytest.mark.parametrize("cfg,tp,ulysses", [(1, 1, 1), (2, 1, 1), (1, 2, 1), (2, 1, 4)])
@pytest.mark.parametrize("chunk_size", [None, 1, 4])
def test_vae_settings_survive_omni_config_conversion(monkeypatch, tmp_path, cfg, tp, ulysses, chunk_size):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    if chunk_size is not None:
        monkeypatch.setenv("COSMOS3_ACCELERATION__VAE_SPATIAL_TEMPORAL_CHUNK_SIZE", str(chunk_size))

    def configure_omni(**kwargs):
        stages = StageConfigFactory.create_default_diffusion(kwargs)
        return OmniDiffusionConfig.from_kwargs(**dict(stages[0]["engine_args"]))

    monkeypatch.setattr(diffusion, "AsyncOmni", configure_omni)
    config = generator(cfg=cfg, tp=tp, ulysses=ulysses)
    # vLLM-Omni resolves the model path, so it must exist.
    config = config.model_copy(update={"model": config.model.model_copy(update={"model_path": tmp_path})})
    config = diffusion.build_omni(config, 0)
    world_size = cfg * tp * ulysses
    assert config.vae_fast_path == "channels_last"
    assert config.parallel_config.world_size == world_size
    assert config.parallel_config.vae_patch_parallel_size == world_size
    assert config.vae_spatial_temporal_chunk_size == (chunk_size if world_size > 1 else None)
    if world_size > 1:
        assert config.parallel_config.vae_parallel_mode == "spatial_shard_width"


def test_hopper_recipe_resolves_all_attention_roles():
    from vllm_omni.diffusion.attention.strategy import AttentionOperation, AttentionStrategy

    use_host(host(sm="sm_90"))
    policy = generator(precision="fp8").acceleration.diffusion_attention_config
    strategy = AttentionStrategy(layout=None, **policy)
    operations = [
        AttentionOperation(f"{role}.{layer}", layer, role, "self", component="transformer")
        for role in ("cosmos3.gen", "cosmos3.und", "cosmos3.gen_multi_control")
        for layer in range(36)
    ]
    strategy.validate_inventory(operations)
    for operation in operations:
        warmup, mixed = strategy.assignments(operation)
        if operation.role != "cosmos3.gen":
            assert warmup == mixed == {"backend": "FLASH_ATTN"}
        else:
            assert warmup == {"backend": "SAGE_ATTN"}
            if operation.layer in {1, 2, 22, 31, 32, 33}:
                assert mixed == warmup
            else:
                assert mixed == policy["presets"]["sparse"]


@pytest.mark.parametrize("precision", ["fp8", "nvfp4"])
def test_nano_model_uses_selected_sparse_layers(monkeypatch, precision):
    import torch
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear
    from vllm_omni.diffusion.attention import layer as attention_layer
    from vllm_omni.diffusion.attention.block_sparse import BlockSparseAttention
    from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as cosmos

    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA runtime")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in {(9, 0), (10, 0), (10, 3)}:
        pytest.skip("Requires Hopper or Blackwell")
    if major == 9 and precision == "nvfp4":
        pytest.skip("NVFP4 Nano profiles require Blackwell")
    use_host(host(sm=f"sm_{major}{minor}"))
    policy = generator(precision=precision).acceleration.diffusion_attention_config
    assert policy is not None
    # Only distributed-process metadata is stubbed; model and attention are real.
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(cosmos, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(cosmos, "_get_ulysses_state", lambda: (1, 0, None))
    monkeypatch.setattr(
        attention_layer, "build_parallel_attention_strategy", lambda **kwargs: NoParallelAttention()
    )
    config = SimpleNamespace(
        tf_model_config=dict(
            hidden_size=256, intermediate_size=512, num_hidden_layers=36,
            num_attention_heads=2, num_key_value_heads=1, head_dim=128,
            vocab_size=32, latent_patch_size=1, latent_channel=2,
            rope_scaling={"mrope_section": [24, 20, 20]},
        ),
        dtype=torch.bfloat16,
        diffusion_attention_config=AttentionConfig(**policy),
        parallel_config=SimpleNamespace(ring_degree=1, ulysses_degree=1),
        diffusion_kv_cache_dtype=None,
    )
    with set_current_diffusion_config(config), torch.device("meta"):
        model = cosmos.Cosmos3VFMTransformer(config)
    plan = model._attention_strategy_runner.plan
    layers = [m for m in model.modules() if isinstance(m, attention_layer.StrategyAttention)]
    assert len([m for m in layers if m.role == "cosmos3.gen"]) == 36
    for step in (0, 9, 10, 49):
        layout = plan.layout_for_step(step, 50)
        sparse_layers = set()
        for module in layers:
            executor = module.for_layout(layout)
            if isinstance(executor.attention, BlockSparseAttention):
                assert module.role == "cosmos3.gen"
                assert executor.attention.selector.sparsity == 0.60
                sparse_layers.add(executor.layer_idx)
        expected = set() if step < 10 else set(range(36)) - {1, 2, 22, 31, 32, 33}
        assert sparse_layers == expected
