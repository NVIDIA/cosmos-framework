# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Pipeline/factory integration and lifecycle order, not numerical training parity."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.configs.base.defaults.moe import MoEConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.core.flags import Device
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork
from cosmos_framework.model.mot.network_construction_test import _high_level_config, _TinyLanguageModel
from cosmos_framework.parallelism.strategies.ep_backends import ExpertParallelBackendConfig
from cosmos_framework.runtime.assembly import build_from_manifest
from cosmos_framework.runtime.manifests.mot import MOT_MANIFEST
from cosmos_framework.trainer.pipelines.mot.pipeline_scope_test import MOT_DIR, _source_class

pytestmark = [pytest.mark.L0]


@pytest.mark.parametrize(
    "device", [pytest.param("cpu", marks=pytest.mark.CPU), pytest.param("cuda", marks=pytest.mark.GPU)]
)
@pytest.mark.parametrize("lora_override", [None, False, True])
def test_pipeline_uses_registered_factory_before_transforms_and_materialization(
    monkeypatch: pytest.MonkeyPatch, device: str, lora_override: bool | None
) -> None:
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"build_net"})
    pipeline = cls()
    config = _high_level_config(_TinyLanguageModel, tokenizer_temporal_factor=12)
    config.lora_enabled = True
    config.lora_rank, config.lora_alpha, config.lora_target_modules = 2, 4, ["proj"]
    config.lora_expert_rank, config.lora_expert_alpha = 0, 0.0
    config.quantization = SimpleNamespace(modelopt_fp8_checkpoint_path="fp8", modelopt_fp8_target_fqns=["proj"])
    # The default resident placement; CPU initialization is the offloading frontend's opt-in.
    config.parallelism = ParallelismConfig()
    config.moe = MoEConfig()  # default torch._grouped_mm; this tiny network has no routed experts
    config.activation_checkpointing = object()
    pipeline.config = config
    pipeline.parallel_dims = SimpleNamespace(ep_enabled=False)  # no expert parallelism
    mp_policy = torch.distributed.fsdp.MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    events: list[str] = []
    parameter_ids: list[int] = []
    keys: list[str] = []
    use_lora = config.lora_enabled if lora_override is None else lora_override

    def construct(received: Any, manifest_target: str) -> Cosmos3VFMNetwork:
        assert received is config
        assert manifest_target == "cosmos_framework.runtime.manifests.mot.MOT_MANIFEST"
        events.append("construct")
        net = build_from_manifest(received, manifest_target)
        assert isinstance(net, Cosmos3VFMNetwork)
        assert all(p.device.type == "meta" for p in net.parameters())
        # RF-020's explicit constructor exception retains the default of 4.
        assert net.config.temporal_compression_factor_vision == 4
        assert callable(net.build_packed_sequence)
        assert net.sequence_execution.sequence_shard_size == 1
        parameter_ids.extend(id(p) for p in net.parameters())
        keys.extend(net.state_dict())

        def initialize(*, buffer_device: str) -> None:
            assert buffer_device == device
            assert all(p.device.type == device for p in net.parameters())
            events.append("initialize")

        net.init_weights = initialize
        return net

    def lora(net: torch.nn.Module, **kwargs: Any) -> torch.nn.Module:
        assert net.pad_for_cuda_graphs is True
        assert kwargs == {
            "lora_rank": 2,
            "lora_alpha": 4,
            "lora_target_modules": ["proj"],
            "lora_expert_rank": 0,
            "lora_expert_alpha": 0.0,
        }
        assert all(p.device.type == "meta" for p in net.parameters())
        events.append("lora")
        return net

    def fp8(net: torch.nn.Module, targets: list[str]) -> None:
        assert targets is config.quantization.modelopt_fp8_target_fqns
        assert all(p.device.type == "meta" for p in net.parameters())
        events.append("fp8")

    def attention(net: torch.nn.Module) -> None:
        assert all(p.device.type == "meta" for p in net.parameters())
        events.append("attention")

    def selected_policy(net: torch.nn.Module, **kwargs: Any) -> torch.nn.Module:
        assert kwargs == {
            "parallel_dims": pipeline.parallel_dims,
            "compile_config": config.compile,
            "ac_config": config.activation_checkpointing,
            "attention_io_layout": "sequence_sharded",
            "mp_policy": mp_policy,
            # Without expert parallelism no EP backend config is built.
            "ep_backend_config": None,
        }
        assert [id(p) for p in net.parameters()] == parameter_ids
        assert all(p.device.type == "meta" and p.dtype == torch.bfloat16 for p in net.parameters())
        events.append("parallelize")
        return net

    def initialize_lora(net: torch.nn.Module) -> None:
        assert all(p.device.type == device for p in net.parameters())
        events.append("initialize_lora")

    monkeypatch.setitem(MOT_MANIFEST, "parallelize", selected_policy)
    monkeypatch.setattr("cosmos_framework.runtime.assembly.build_from_manifest", construct)
    cls.build_net.__globals__.update(
        swap_modelopt_fp8_linears_on_meta=fp8,
        timer=lambda _: nullcontext(),
        DEVICE=device,
        Device=Device,
        ExpertParallelBackendConfig=ExpertParallelBackendConfig,
    )
    pipeline.add_lora = lora
    pipeline.install_attention_dispatch = attention
    pipeline._init_lora_weights_post_materialization = initialize_lora
    net = pipeline.build_net(torch.bfloat16, mp_policy=mp_policy, lora_enabled=lora_override)
    expected = ["construct", *(["lora"] if use_lora else []), "fp8", "attention", "parallelize"]
    if device == "cuda":
        expected += ["initialize", *(["initialize_lora"] if use_lora else [])]
    assert events == expected
    assert list(net.state_dict()) == keys
    assert all(p.device.type == device for p in net.parameters())
    assert config.vlm_config.model_instance["_target_"] is _TinyLanguageModel
