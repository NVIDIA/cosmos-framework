# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU checks of the HF Qwen3.5-MoE routing-replay capability (`model/qwen3_5_moe.py`)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

transformers = pytest.importorskip("transformers", minversion="5.8.1")
from transformers import AutoModelForImageTextToText, Qwen3_5MoeConfig

from cosmos_framework.posttrain.config.build import forward_replay_source
from cosmos_framework.posttrain.config.model import HFModelConfig
from cosmos_framework.posttrain.config.rl import GRPOConfig
from cosmos_framework.posttrain.model.hf import HFModel, build_hf_model
from cosmos_framework.posttrain.model.protocol import ForwardReplayPolicy
from cosmos_framework.posttrain.model.qwen3_5_moe import Qwen35MoePolicy
from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

LAYERS, EXPERTS, TOP_K, TOKENS = 2, 4, 2, 6


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        yield
    torch.set_num_threads(threads)


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    config = Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=LAYERS,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            num_experts=EXPERTS,
            num_experts_per_tok=TOP_K,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 3, 3],
            },
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    source = AutoModelForImageTextToText.from_config(config, attn_implementation="eager", dtype=torch.float32)
    source.config.save_pretrained(tmp_path)
    # The released layout (fused experts as the module stores them), which the generic loader reads.
    save_file(
        {name: tensor.contiguous() for name, tensor in source.state_dict().items()}, tmp_path / "model.safetensors"
    )
    return tmp_path


def _policy(path: Path, *, grad_ckpt: bool = False) -> Qwen35MoePolicy:
    policy = Qwen35MoePolicy(str(path), dtype=torch.float32, attn_implementation="eager", grad_ckpt=grad_ckpt)
    policy.setup(None)
    return policy.train()


def _batch() -> dict[str, torch.Tensor]:
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])  # [1,T]
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


def _natural_selection(policy: Qwen35MoePolicy) -> torch.Tensor:
    """The upstream top-k of each router for `_batch`, as a ``[1,T,L,K]`` routing record."""
    captured = []
    hooks = [
        router.register_forward_hook(lambda _module, _args, output: captured.append(output[2].detach().clone()))
        for router in policy._geometry()[0]
    ]
    try:
        with torch.no_grad():
            policy.forward_policy_batch(policy.prepare_policy_batch(_batch()))
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(captured, dim=1).reshape(1, TOKENS, LAYERS, TOP_K).to(torch.uint8)  # [1,T,L,K]


def _loss_and_grads(policy: Qwen35MoePolicy, routing: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
    policy.zero_grad(set_to_none=True)
    batch = _batch() if routing is None else {**_batch(), FORWARD_REPLAY_BATCH_KEY: routing}
    logits = policy.forward_policy_batch(policy.prepare_policy_batch(batch)).logits  # [1,T,V]
    logits.square().mean().backward()
    return logits.detach(), {
        name: param.grad.clone() for name, param in policy.named_parameters() if param.grad is not None
    }


def test_pinning_the_natural_selection_reproduces_upstream_exactly(checkpoint: Path) -> None:
    policy = _policy(checkpoint)
    natural_logits, natural_grads = _loss_and_grads(policy, None)
    assert not policy.replay_pinned()
    pinned_logits, pinned_grads = _loss_and_grads(policy, _natural_selection(policy))
    assert policy.replay_pinned() and policy.replay_pinned_extent() == (TOKENS, LAYERS)
    torch.testing.assert_close(pinned_logits, natural_logits, rtol=0, atol=0)
    assert pinned_grads.keys() == natural_grads.keys()
    for name, grad in pinned_grads.items():
        torch.testing.assert_close(grad, natural_grads[name], rtol=0, atol=0, msg=name)


def _complement(natural: torch.Tensor) -> torch.Tensor:
    """Every row swapped to the experts the router did NOT choose (4 experts, top-2), ``[1,T,L,K]``."""
    return (
        torch.stack(
            [torch.tensor([e for e in range(EXPERTS) if e not in row.tolist()]) for row in natural.reshape(-1, TOP_K)]
        )
        .reshape(natural.shape)
        .to(torch.uint8)
    )


def test_a_pin_decides_the_dispatch_and_the_router_keeps_its_gradient(checkpoint: Path) -> None:
    policy = _policy(checkpoint)
    complement = _complement(_natural_selection(policy))  # [1,T,L,K]
    dispatched = []
    hooks = [
        router.register_forward_hook(lambda _module, _args, output: dispatched.append(output[2].detach().clone()))
        for router in policy._geometry()[0]
    ]
    natural_logits, _ = _loss_and_grads(policy, None)
    dispatched.clear()
    pinned_logits, grads = _loss_and_grads(policy, complement)
    for hook in hooks:
        hook.remove()
    assert torch.equal(torch.stack(dispatched, dim=1).reshape(complement.shape), complement.long())
    assert not torch.equal(pinned_logits, natural_logits)
    for layer in range(LAYERS):
        router_grad = grads.get(f"model.model.language_model.layers.{layer}.mlp.gate.weight")
        assert router_grad is not None, f"router {layer} received no gradient through the pinned combine weights"
        assert torch.isfinite(router_grad).all() and torch.count_nonzero(router_grad) > 0


def test_checkpoint_recompute_replays_the_same_pin(checkpoint: Path) -> None:
    routing = _natural_selection(_policy(checkpoint)).flip(-1)  # the same experts, swapped order: still a valid pin
    plain_logits, plain_grads = _loss_and_grads(_policy(checkpoint), routing)
    recomputed_logits, recomputed_grads = _loss_and_grads(_policy(checkpoint, grad_ckpt=True), routing)
    torch.testing.assert_close(recomputed_logits, plain_logits, rtol=0, atol=0)
    for name, grad in plain_grads.items():
        torch.testing.assert_close(recomputed_grads[name], grad, rtol=1e-6, atol=1e-7, msg=name)


def test_backward_recompute_dispatches_the_pin(checkpoint: Path) -> None:
    """Under gradient checkpointing the backward recomputes every block at every position: its dispatch is the pin
    again, never a fresh top-k (a pin off the natural selection would expose one)."""
    policy = _policy(checkpoint, grad_ckpt=True)
    complement = _complement(_natural_selection(policy))  # [1,T,L,K]
    dispatched = []
    hooks = [
        router.register_forward_hook(
            lambda _module, _args, output, layer=layer: dispatched.append((layer, output[2].detach().clone()))
        )
        for layer, router in enumerate(policy._geometry()[0])
    ]
    try:
        _loss_and_grads(policy, complement)
    finally:
        for hook in hooks:
            hook.remove()
    # Each block dispatched twice: in the forward, then in its backward recomputation.
    assert sorted(layer for layer, _ in dispatched) == sorted(list(range(LAYERS)) * 2)
    for layer, indices in dispatched:
        assert torch.equal(indices.reshape(TOKENS, TOP_K), complement[0, :, layer, :].long()), layer


@pytest.mark.parametrize(
    ("routing", "message"),
    [
        (torch.zeros(1, TOKENS, LAYERS, TOP_K), "integer tensor"),
        (torch.zeros(1, TOKENS - 1, LAYERS, TOP_K, dtype=torch.uint8), "shape"),
        (torch.full((1, TOKENS, LAYERS, TOP_K), EXPERTS, dtype=torch.uint8), "expert ids"),
        (torch.zeros(1, TOKENS, LAYERS, TOP_K, dtype=torch.uint8), "repeats an expert"),
    ],
)
def test_an_invalid_record_is_refused_before_any_router_changes(
    checkpoint: Path, routing: torch.Tensor, message: str
) -> None:
    policy = _policy(checkpoint)
    staged = _natural_selection(policy)
    policy.prepare_policy_batch({**_batch(), FORWARD_REPLAY_BATCH_KEY: staged})
    before = [router._posttrain_routing_replay_indices.clone() for router in policy._geometry()[0]]
    with pytest.raises(ValueError, match=message):
        policy.prepare_policy_batch({**_batch(), FORWARD_REPLAY_BATCH_KEY: routing})
    for router, pin in zip(policy._geometry()[0], before, strict=True):
        assert torch.equal(router._posttrain_routing_replay_indices, pin)


def test_a_batch_without_routing_clears_the_pin(checkpoint: Path) -> None:
    policy = _policy(checkpoint)
    policy.prepare_policy_batch({**_batch(), FORWARD_REPLAY_BATCH_KEY: _natural_selection(policy)})
    assert policy.replay_pinned()
    policy.prepare_policy_batch(_batch())
    assert not policy.replay_pinned() and policy.replay_pinned_extent() == (0, 0)
    assert all(router._posttrain_routing_replay_indices is None for router in policy._geometry()[0])


def test_only_the_moe_policy_declares_routing_replay(checkpoint: Path) -> None:
    policy = _policy(checkpoint)
    assert isinstance(policy, ForwardReplayPolicy)
    assert policy.replay_identity() == {
        "kind": "qwen3_5_moe_top_k_experts",
        "blocks": LAYERS,
        "top_k": TOP_K,
        "num_experts": EXPERTS,
    }
    assert not isinstance(
        HFModel(str(checkpoint), dtype=torch.float32, attn_implementation="eager"), ForwardReplayPolicy
    )


def test_the_hf_backend_builds_a_qwen3_5_moe_checkpoint_as_the_replaying_policy(checkpoint: Path) -> None:
    model = build_hf_model(HFModelConfig(name_or_path=str(checkpoint), dtype="float32", attn_impl="eager"))
    assert type(model) is Qwen35MoePolicy
    assert forward_replay_source(GRPOConfig(grpo_surrogate="clipped", routing_replay="rollout"), model) == "rollout"
    with pytest.raises(ValueError, match="requires a policy that can replay"):
        forward_replay_source(
            GRPOConfig(grpo_surrogate="clipped", routing_replay="rollout"),
            HFModel(str(checkpoint), dtype=torch.float32, attn_implementation="eager"),
        )
