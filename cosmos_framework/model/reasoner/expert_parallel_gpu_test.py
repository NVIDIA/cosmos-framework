# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Reasoner expert parallelism against the same setup without it.

``build_hf_model`` and ``parallelize`` run for real (activation checkpointing, optional compile,
FSDP, bf16 compute) on tiny Qwen3-VL-MoE decoders, once with EP and once without, with
different tokens and padding on every rank. Only EP differs between the two.
"""

# Run with four local processes
# torchrun --standalone --nproc_per_node=4 -m pytest -p no:randomly -m "L1 and GPU" \
#     cosmos_framework/model/reasoner/expert_parallel_gpu_test.py -q

import os
from collections.abc import Callable, Iterator
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextDecoderLayer

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.model.common.moe import collect_hf_moe_lbl_metadata, set_hf_moe_token_mask
from cosmos_framework.model.reasoner.hf_model import HFModel
from cosmos_framework.model.reasoner.parallelize import parallelize
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.expert_parallel import ExpertParallelExperts
from cosmos_framework.runtime.manifests.reasoner import build_hf_model

MANIFEST = "cosmos_framework.runtime.manifests.reasoner"
EP = 2
LENGTH = 24
# Only the order of a few bf16 sums differs (the experts' outputs return through the EP combine).
RTOL = 0.02
ATOL = 0.005
LAYOUTS = pytest.mark.parametrize("expert_replicas", [1, 2], ids=["fsdp-experts", "hsdp-experts"])
COMPILE = pytest.mark.parametrize("compile_enabled", [False, True], ids=["eager", "compiled"])


@pytest.fixture(scope="module")
def process_group() -> Iterator[None]:
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("Requires torchrun with 4 processes")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
    try:
        yield
    finally:
        dist.destroy_process_group()


def parallel_dims(expert_replicas: int, ep: int = EP) -> ParallelDims:
    """FSDP over all four ranks; with EP, the experts EP2, FSDP- or HSDP-sharded over the rest."""
    dims = ParallelDims(world_size=4, dp_shard=4, ep=ep, dp_replicate_with_ep=expert_replicas)
    dims.build_meshes(device_type="cuda")
    return dims


class _QwenDecoders(nn.Module):
    """Qwen3-VL-MoE decoder layers behind one forward, so the FSDP root unit runs as in production."""

    _no_split_modules: list[str] = ["Qwen3VLMoeTextDecoderLayer"]

    def __init__(self, config: Qwen3VLMoeTextConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([Qwen3VLMoeTextDecoderLayer(config, layer_idx=index) for index in range(2)])

    def forward(
        self,
        hidden: torch.Tensor,  # [B,N,D]
        position_embeddings: tuple[torch.Tensor, torch.Tensor],  # [B,N,head_dim] each
    ) -> torch.Tensor:  # [B,N,D]
        for layer in self.layers:
            hidden = layer(hidden, position_embeddings=position_embeddings)  # [B,N,D]
        return hidden


def _qwen3_vl_moe() -> _QwenDecoders:
    """Two Qwen3-VL-MoE decoder layers, as ``HFModel`` finds them in the full VLM."""
    config = Qwen3VLMoeTextConfig(
        hidden_size=128,
        moe_intermediate_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        hidden_act="silu",
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    root = _QwenDecoders(config)
    with torch.no_grad():
        for layer in root.layers:
            # HF leaves the fused experts to PreTrainedModel._init_weights, which a bare layer never runs.
            nn.init.normal_(layer.mlp.experts.gate_up_proj, mean=0.0, std=0.02)
            nn.init.normal_(layer.mlp.experts.down_proj, mean=0.0, std=0.02)
    return root


def _build() -> HFModel:
    """The production model setup on CUDA (grouped-MM experts, LBL decoders) for a tiny model."""
    inner = _qwen3_vl_moe()
    with (
        patch(
            f"{MANIFEST}.AutoConfig.from_pretrained",
            return_value=SimpleNamespace(model_type="qwen3_vl_moe", vision_config=SimpleNamespace()),
        ),
        patch(f"{MANIFEST}.AutoModelForImageTextToText.from_config", return_value=inner.cuda()),
    ):
        return build_hf_model("cuda-test-model", dtype=torch.float32, attn_implementation="sdpa")


def rank_inputs(rank: int) -> tuple[torch.Generator, torch.Tensor]:
    """Use the same per-rank random stream and padding in the EP and reference runs."""
    generator = torch.Generator().manual_seed(100 + rank)
    attention_mask = torch.ones(1, LENGTH, dtype=torch.long)  # [B,N]
    attention_mask[0, LENGTH - 2 * rank :] = 0  # [B,N], a different amount of padding on each rank
    attention_mask = attention_mask.cuda()  # [B,N]
    return generator, attention_mask


def _forward(inner: nn.Module, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's own tokens and padding through ``inner``; returns the output and the input gradient leaf."""
    generator, attention_mask = rank_inputs(rank)
    config = inner.config
    inputs = torch.randn(1, LENGTH, config.hidden_size, generator=generator).cuda()  # [B,N,D]
    inputs = inputs.to(torch.bfloat16).requires_grad_()  # [B,N,D]
    positions = (
        torch.ones(1, LENGTH, config.head_dim, device="cuda", dtype=torch.bfloat16),  # [B,N,head_dim]
        torch.zeros(1, LENGTH, config.head_dim, device="cuda", dtype=torch.bfloat16),  # [B,N,head_dim]
    )
    set_hf_moe_token_mask(inner, attention_mask)
    return inner(inputs, positions), inputs  # [B,N,D]


def canonical(name: str) -> str:
    return name.replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", "")


def parallelized(model: HFModel, compile_enabled: bool, expert_replicas: int, ep: int) -> nn.Module:
    parallelize(
        model,
        parallel_dims(expert_replicas, ep),
        ParallelismConfig(expert_parallel_shard_degree=ep, expert_data_parallel_replicate_degree=expert_replicas),
        "bfloat16",
        ActivationCheckpointingConfig(mode="full"),
        CompileConfig(enabled=compile_enabled, compile_dynamic=True),
    )
    return model.model.train()


def parallelized_pair(
    build: Callable[[], HFModel], compile_enabled: bool, expert_replicas: int
) -> tuple[nn.Module, nn.Module]:
    """Build two seeded models and verify the expert sharding and compilation before comparing them."""
    inner = parallelized(build(), compile_enabled, expert_replicas, ep=EP)
    reference = parallelized(build(), compile_enabled, expert_replicas=1, ep=1)

    moe_blocks = [module for module in inner.modules() if hasattr(module, "_ep_compiled_regions")]
    assert moe_blocks
    for block in moe_blocks:
        assert isinstance(block.experts, ExpertParallelExperts)
        assert "ep" in (block.experts.gate_up_proj.device_mesh.mesh_dim_names or ())
        if compile_enabled:
            assert hasattr(block._route_fn, "_ep_region_original"), "the routing must run compiled"
    return inner, reference


def assert_parameter_gradients(inner: nn.Module, reference: nn.Module) -> None:
    reference_grads = {
        canonical(name): param.grad.full_tensor().float()  # [*param_shape]
        for name, param in reference.named_parameters()
        if param.grad is not None
    }
    checked = set()
    for name, param in inner.named_parameters():
        name = canonical(name)
        if param.grad is None:
            assert name not in reference_grads, name
            continue
        assert isinstance(param.grad, DTensor), name
        actual = param.grad.full_tensor().float()  # [*param_shape]
        expected_grad = reference_grads[name]  # [*param_shape]
        # Relative norm error detects a wrong divide factor even for small expert gradients.
        error = torch.linalg.vector_norm(actual - expected_grad)  # []
        assert error <= 0.02 * torch.linalg.vector_norm(expected_grad) + 1e-6, f"{name}: gradient error {error}"
        checked.add(name)
    assert checked == set(reference_grads) and any(".experts." in name for name in checked)


@pytest.mark.parametrize("build", [_build], ids=["qwen3_vl_moe"])
@COMPILE
@LAYOUTS
@pytest.mark.L1
@pytest.mark.GPU
def test_expert_parallel_matches_the_same_setup_without_it(
    process_group: None, build: Callable[[], HFModel], compile_enabled: bool, expert_replicas: int
) -> None:
    rank = dist.get_rank()
    inner, reference = parallelized_pair(build, compile_enabled, expert_replicas)
    output, inputs = _forward(inner, rank)
    expected, ref_inputs = _forward(reference, rank)
    torch.testing.assert_close(output.float(), expected.float(), rtol=RTOL, atol=ATOL)
    metadata = collect_hf_moe_lbl_metadata(inner)
    assert metadata is not None
    real_tokens = LENGTH - 2 * rank
    # Stacked over both MoE layers; every real token reaches top_k=2 experts in each.
    assert metadata.num_tokens.sum().item() == 2 * real_tokens
    assert metadata.num_tokens_per_expert.sum().item() == 2 * real_tokens * 2
    assert collect_hf_moe_lbl_metadata(reference) is not None

    output.float().square().mean().backward()
    expected.float().square().mean().backward()
    assert inputs.grad is not None and ref_inputs.grad is not None
    torch.testing.assert_close(inputs.grad.float(), ref_inputs.grad.float(), rtol=RTOL, atol=ATOL)
    assert_parameter_gradients(inner, reference)
