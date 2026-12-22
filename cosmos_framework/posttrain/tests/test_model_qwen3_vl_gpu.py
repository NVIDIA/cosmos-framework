# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L1 @GPU: real native tiny dense/MoE Qwen3-VL forward/backward."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward import (
    install_single_vision_forward,
)
from cosmos_framework.posttrain.algorithm.primitives.policy_forward import (
    completion_projection_request,
    completion_token_logprobs,
    project_policy,
)
from cosmos_framework.posttrain.data.packer.qwen3_vl import Qwen3VLDataPacker, Qwen3VLPolicyInput
from cosmos_framework.posttrain.data.packer.sequence import pack_policy_batch
from cosmos_framework.posttrain.model.qwen3_vl import (
    Qwen3VLBuildHooks,
    Qwen3VLPolicy,
    build_qwen3_vl_policy,
)
from cosmos_framework.posttrain.model.qwen3_vl_moe import override_qwen3_vl_moe_for_padded_batches

_IMAGE_TOKEN_ID = 120
_VISION_START_TOKEN_ID = 118
_VISION_END_TOKEN_ID = 119


def _dense_config() -> Any:
    from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

    return Qwen3VLConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 512,
            "deepstack_visual_indexes": [0],
        },
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=121,
        vision_start_token_id=_VISION_START_TOKEN_ID,
        vision_end_token_id=_VISION_END_TOKEN_ID,
        tie_word_embeddings=False,
    )


def _moe_config() -> Any:
    from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
        Qwen3VLMoeConfig,
    )

    return Qwen3VLMoeConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "pad_token_id": 0,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "decoder_sparse_step": 1,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 512,
            "deepstack_visual_indexes": [0],
        },
        image_token_id=_IMAGE_TOKEN_ID,
        video_token_id=121,
        vision_start_token_id=_VISION_START_TOKEN_ID,
        vision_end_token_id=_VISION_END_TOKEN_ID,
        tie_word_embeddings=False,
    )


def _prepare_native(net: torch.nn.Module, *, moe: bool) -> None:
    install_single_vision_forward(net.model)
    if moe:
        assert override_qwen3_vl_moe_for_padded_batches(net) == 2


def _batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor(  # [B,T]
            [[1, _VISION_START_TOKEN_ID, *([_IMAGE_TOKEN_ID] * 4), _VISION_END_TOKEN_ID, 2]],
            dtype=torch.long,
        ),
        "attention_mask": torch.ones((1, 8), dtype=torch.bool),  # [B,T]
        "pixel_values": torch.randn((16, 24), dtype=torch.float32),  # [N_patch,D_patch]
        "image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long),  # [N_image,3]
    }


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("backend", ["dense", "tiled", "fused"])
def test_native_packed_microbatch_matches_padded_eager(
    moe: bool, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real native attention: unequal image/text sequences preserve eager's scores and gradients.

    Packed ``cosmos`` and unpacked sdpa both run without a padding mask; sdpa relies on the right padding
    that ``prepare_policy_batch`` enforces.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for packed native attention")
    if backend == "fused" and torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 or SM103 is required for the fused projection")
    torch.manual_seed(27)
    config = _moe_config() if moe else _dense_config()
    # Use head dimensions supported by both Hopper and Blackwell fused attention.
    config.text_config.hidden_size = 128
    config.text_config.head_dim = 32
    config.text_config.rope_scaling = {"rope_type": "default", "mrope_section": [6, 5, 5]}
    config.vision_config.hidden_size = 128
    config.vision_config.out_hidden_size = 128
    packer = Qwen3VLDataPacker(model_config=config)
    packer.tokenizer = SimpleNamespace(pad_token_id=0)
    image = _batch()
    samples = [
        Qwen3VLPolicyInput(input_ids=[5, 6, 7, 8], attention_mask=[True] * 4, logprob_masks=[0, 1, 1, 0]),
        Qwen3VLPolicyInput(
            input_ids=image["input_ids"][0].tolist() + [3, 4],
            attention_mask=[True] * 10,
            logprob_masks=[0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
            model_inputs={key: value for key, value in image.items() if key in ("pixel_values", "image_grid_thw")},
        ),
    ]
    state: dict[str, torch.Tensor] | None = None
    results: list[tuple[str, torch.Tensor, dict[str, torch.Tensor]]] = []
    # The sdpa forward does not depend on the projection backend, so it runs once per model.
    arms = [("eager", False), ("cosmos", True)] + ([("sdpa", False)] if backend == "dense" else [])
    for attn_implementation, packed in arms:
        policy = build_qwen3_vl_policy(
            model_type="qwen3_vl_moe" if moe else "qwen3_vl",
            model_config=copy.deepcopy(config),
            attn_implementation=attn_implementation,
            dtype=torch.bfloat16,
            hooks=Qwen3VLBuildHooks(prepare_model=lambda net: _prepare_native(net, moe=moe)),
            initialize_on_meta=False,
        )
        if state is None:
            state = {name: tensor.detach().clone() for name, tensor in policy.net.state_dict().items()}  # each [*]
        else:
            policy.net.load_state_dict(state)
        batch = packer.policy_collate_fn(samples, 10)
        if packed:
            batch = pack_policy_batch(batch, [4, 10])
        prepared = policy.prepare_policy_batch(batch)
        ids = prepared["input_ids"]  # [1,S] or [B,T]
        selection = batch["logprob_masks"][:, :-1].to(ids.device)
        if backend != "dense" and packed:
            monkeypatch.setenv("POSTTRAIN_POLICY_PROJECTION", backend)
            (projected,) = project_policy(policy, prepared, completion_projection_request(ids, selection))
            scores = projected.selected[:, 0]
        else:
            logits = policy.forward_policy_batch(prepared).logits
            scores = completion_token_logprobs(logits, ids, selection, temperature=1.0, dtype=torch.float32)
        (-scores.mean()).backward()
        gradients = {
            name: parameter.grad.detach().float().clone()
            for name, parameter in policy.net.named_parameters()
            if parameter.grad is not None
        }  # each [*parameter]
        results.append((attn_implementation, scores.detach(), gradients))
    _, reference_scores, reference_gradients = results[0]
    for attn_implementation, scores, gradients in results[1:]:
        torch.testing.assert_close(reference_scores, scores, atol=2e-2, rtol=2e-3)
        assert reference_gradients.keys() == gradients.keys(), attn_implementation
        for name, reference in reference_gradients.items():
            actual = gradients[name]  # [*parameter]
            # BF16 matmul shapes differ between layouts; bound total gradient error without
            # letting tiny individual entries dominate a relative-error comparison.
            error = torch.linalg.vector_norm(actual - reference)  # []
            scale = torch.linalg.vector_norm(reference)  # []
            assert error <= 0.05 * scale + 1e-5, (attn_implementation, name)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize(
    ("model_type", "model_config", "moe"),
    [
        ("qwen3_vl", _dense_config, False),
        ("qwen3_vl_moe", _moe_config, True),
    ],
)
def test_real_native_tiny_qwen3_vl_forward_backward(
    model_type: str,
    model_config: Any,
    moe: bool,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the native Qwen3-VL GPU gate")
    policy = build_qwen3_vl_policy(
        model_type=model_type,
        model_config=model_config(),
        dtype=torch.bfloat16,
        hooks=Qwen3VLBuildHooks(prepare_model=lambda net: _prepare_native(net, moe=moe)),
        initialize_on_meta=False,
    )
    assert isinstance(policy, Qwen3VLPolicy)
    batch = policy.prepare_policy_batch(_batch())

    output = policy.forward_policy_batch(batch)
    loss = output.logits.float().square().mean()  # []
    loss.backward()

    assert output.logits.shape == (1, 8, 128)
    assert torch.isfinite(output.logits).all()
    gradients = [parameter.grad for parameter in policy.net.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    if moe:
        expert_gradients = [
            parameter.grad
            for name, parameter in policy.net.named_parameters()
            if ".mlp.experts." in name and parameter.grad is not None
        ]
        assert expert_gradients
        assert any(float(gradient.float().abs().sum()) > 0.0 for gradient in expert_gradients)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("moe", [False, True])
def test_real_native_sft_reasoner_window_matches_posttrain_ce_and_auxiliary(moe: bool) -> None:
    from cosmos_framework.trainer.pipelines.reasoner.config import (
        ReasonerExecutorConfig,
        ReasonerPipelineConfig,
    )
    from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
    from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline
    from cosmos_framework.posttrain.algorithm.sft import load_balancing_loss
    from cosmos_framework.posttrain.integrations.framework_sft.model import ReasonerModelAdapter

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for native Reasoner SFT")
    torch.manual_seed(43)
    config = _moe_config() if moe else _dense_config()
    policy = build_qwen3_vl_policy(
        model_type="qwen3_vl_moe" if moe else "qwen3_vl",
        model_config=config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        hooks=Qwen3VLBuildHooks(prepare_model=lambda net: _prepare_native(net, moe=moe)),
        initialize_on_meta=False,
    )
    baseline = build_qwen3_vl_policy(
        model_type="qwen3_vl_moe" if moe else "qwen3_vl",
        model_config=copy.deepcopy(config),
        dtype=torch.bfloat16,
        attn_implementation="eager",
        hooks=Qwen3VLBuildHooks(prepare_model=lambda net: _prepare_native(net, moe=moe)),
        initialize_on_meta=False,
    )
    baseline.net.load_state_dict(policy.net.state_dict())
    batches = []
    for count in (1, 2):
        batch = _batch()
        batch["labels"] = torch.full_like(batch["input_ids"], -100)
        batch["labels"][:, -count:] = batch["input_ids"][:, -count:]
        batches.append(batch)
    weights = []
    for raw in batches:
        batch = dict(raw)
        labels = batch.pop("labels").cuda()
        prepared = baseline.prepare_policy_batch(batch)
        if moe:
            from cosmos_framework.posttrain.model.protocol import LoadBalancingPolicy

            assert isinstance(baseline, LoadBalancingPolicy)
            baseline.begin_lbl_collection()
        logits = baseline.forward_policy_batch(prepared).logits
        ce_sum = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        count = (labels[:, 1:] != -100).sum().float()
        weight = count.sqrt()
        loss = ce_sum / count
        if moe:
            from cosmos_framework.posttrain.model.protocol import LoadBalancingPolicy

            assert isinstance(baseline, LoadBalancingPolicy)
            loss = loss + load_balancing_loss(baseline.collect_lbl_metadata(), coeff=0.08, method="local")[0]
        # Match LLMTrainer TOKEN_SUM: backward each numerator, then normalize the accumulated BF16 gradients once.
        (loss * weight).backward()
        weights.append(weight)
    for parameter in baseline.net.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(1.0 / sum(weights))
    pipeline_config = ReasonerPipelineConfig()
    pipeline_config.policy.use_weighted_ce = True
    pipeline_config.policy.normalize_weighted_ce_over_accumulation_window = True
    adapter = ReasonerModelAdapter(policy, collect_routing=moe)
    pipeline = ReasonerPipeline.from_model(
        adapter,
        config=pipeline_config,
        hf_config=config,
        routing_metadata=adapter.routing_metadata,
    )
    settings = ReasonerExecutorConfig(auxiliary_weighting="objective_weight")
    settings.policy.use_weighted_ce = True
    settings.policy.weighted_ce_exponent = 0.5
    settings.lbl.coeff = 0.08 if moe else None
    settings.lbl.method = "local"
    executor = ReasonerExecutor(pipeline, settings)
    if moe:
        executor.prepare_accumulation_window(tuple(batches))
    for raw in batches:
        device_batch = {key: value.cuda() for key, value in raw.items()}
        output, loss = executor.training_step(device_batch, 0)
        (output["_backward_loss"] / len(batches)).backward()
    optimizer = torch.optim.SGD(pipeline.parameters(), lr=0.01)
    executor.on_before_optimizer_step(optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0), 0)
    actual_parameters = dict(policy.net.named_parameters())
    for name, expected in baseline.net.named_parameters():
        actual = actual_parameters[name]
        assert (actual.grad is None) == (expected.grad is None), name
        if expected.grad is not None:
            assert actual.grad is not None
            assert torch.isfinite(actual.grad).all(), name
            error = torch.linalg.vector_norm(actual.grad.float() - expected.grad.float())
            scale = torch.linalg.vector_norm(expected.grad.float())
            # Window scaling straddles BF16 accumulation differently in the two engines.
            assert error <= 0.02 * scale + 1e-5, (name, float(error), float(scale))


@pytest.mark.L0
@pytest.mark.CPU
def test_native_dense_image_tiled_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(469)
    policy = build_qwen3_vl_policy(
        model_type="qwen3_vl",
        model_config=_dense_config(),
        dtype=torch.float32,
        hooks=Qwen3VLBuildHooks(prepare_model=lambda net: _prepare_native(net, moe=False)),
        initialize_on_meta=False,
    )
    batch = policy.prepare_policy_batch(_batch())
    ids = batch["input_ids"]
    selection = torch.zeros_like(ids[:, :-1], dtype=torch.bool)
    selection[:, [0, 6]] = True
    dense = completion_token_logprobs(
        policy.forward_policy_batch(batch).logits, ids, selection, temperature=0.8, dtype=torch.float32
    )
    dense.square().mean().backward()
    reference = {name: p.grad.clone() for name, p in policy.net.named_parameters() if p.grad is not None}
    policy.net.zero_grad(set_to_none=True)
    monkeypatch.setenv("POSTTRAIN_POLICY_PROJECTION", "tiled")
    (scores,) = project_policy(policy, batch, completion_projection_request(ids, selection, temperature=0.8))
    actual = scores.selected[:, 0]
    actual.square().mean().backward()
    torch.testing.assert_close(actual, dense, atol=3e-6, rtol=3e-6)
    gradients = {name: p.grad for name, p in policy.net.named_parameters() if p.grad is not None}
    assert gradients.keys() == reference.keys()
    for name, expected in reference.items():
        torch.testing.assert_close(gradients[name], expected, atol=1e-5, rtol=3e-4, msg=name)
