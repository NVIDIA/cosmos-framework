# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Packed/padded RL value and gradient parity with a CPU causal-attention oracle."""

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from cosmos_framework.model.reasoner.qwen3_vl.utils import get_rope_index
from cosmos_framework.posttrain.algorithm.grpo import make_clipped_objective
from cosmos_framework.posttrain.config.rl import GRPOConfig, GRPORefConfig, OPDConfig, ScoreCenteringConfig
from cosmos_framework.posttrain.data.packer.qwen3_vl import Qwen3VLDataPacker, Qwen3VLPolicyInput
from cosmos_framework.posttrain.data.packer.sequence import get_per_sample_loss_mask, pack_policy_batch
from cosmos_framework.posttrain.model.qwen3_vl import Qwen3VLPolicy
from cosmos_framework.posttrain.schema import (
    ROLLOUT_TOPK_IDS_KEY,
    ROLLOUT_TOPK_LOGPROBS_KEY,
    ObsBundle,
    Trajectory,
    Transition,
)
from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_pack_policy_batch_concatenates_tensors_without_a_model() -> None:
    batch = {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]]),  # [B,T]
        "logprob_masks": torch.ones((2, 3), dtype=torch.bool),  # [B,T]
        "attention_mask": torch.tensor([[True, True, True], [True, True, False]]),  # [B,T]
        "position_ids": torch.tensor([[0, 1, 2], [0, 1, 0]]),  # [B,T]
    }
    packed = pack_policy_batch(batch, [3, 2])
    assert packed["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert packed["position_ids"].tolist() == [[0, 1, 2, 0, 1]]
    assert packed["logprob_masks"].tolist() == [[True, True, False, True, False]]
    assert packed["cu_seq_lens_q"].tolist() == [0, 3, 5]
    assert packed["cu_seq_lens_q"] is packed["cu_seq_lens_k"]
    assert packed["max_length_q"] == packed["max_length_k"] == 3
    assert batch["logprob_masks"].all()


class _Packer(Qwen3VLDataPacker):
    """Use fixed token IDs; exercise the production Qwen collators and position builder."""

    def __init__(self) -> None:
        super().__init__(
            model_config=SimpleNamespace(
                model_type="qwen3_vl",
                vision_config=SimpleNamespace(spatial_merge_size=2),
                image_token_id=28,
                video_token_id=29,
                vision_start_token_id=26,
                vision_end_token_id=27,
            )
        )
        self.tokenizer = SimpleNamespace(pad_token_id=0)

    def get_policy_input(
        self,
        sample: ObsBundle,
        rollout_output: Any,
        n_ignore_prefix_tokens: int = 0,
        *,
        prompt_ids: list[int] | None = None,
    ) -> Qwen3VLPolicyInput:
        prompt = prompt_ids if prompt_ids is not None else sample.representations["tokens"]
        completion = list(rollout_output)
        ids = prompt + completion
        return Qwen3VLPolicyInput(
            input_ids=ids,
            attention_mask=[True] * len(ids),
            logprob_masks=[0] * (len(prompt) - 1 + n_ignore_prefix_tokens)
            + [1] * (len(completion) - n_ignore_prefix_tokens)
            + [0],
        )


class _AttentionNet(nn.Module):
    """Independent block-causal attention oracle; production kernels are covered on GPU."""

    def __init__(self) -> None:
        super().__init__()
        self.config = _Packer().model_config
        self.config.text_config = SimpleNamespace(_attn_implementation="cosmos")
        self.embedding = nn.Embedding(32, 12)
        self.position = nn.Embedding(32, 12)
        self.head = nn.Linear(12, 32, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,  # [B,T]
        position_ids: torch.Tensor | None = None,  # [3,B,T]
        cu_seq_lens_q: torch.Tensor | None = None,  # [N_sequence+1]
        **kwargs: Any,
    ) -> SimpleNamespace:
        length = input_ids.shape[1]
        positions = torch.arange(length).expand_as(input_ids) if position_ids is None else position_ids[0]  # [B,T]
        hidden = self.embedding(input_ids) + self.position(positions)  # [B,T,H]
        allowed = torch.ones((length, length), dtype=torch.bool).tril()  # [T,T]
        if cu_seq_lens_q is not None:
            boundaries = cu_seq_lens_q.tolist()
            segment = torch.repeat_interleave(torch.arange(len(boundaries) - 1), cu_seq_lens_q.diff())  # [T]
            allowed &= segment[:, None] == segment[None, :]  # [T,T]
        attended = torch.nn.functional.scaled_dot_product_attention(
            hidden[:, None], hidden[:, None], hidden[:, None], attn_mask=allowed
        ).squeeze(1)  # [B,T,H]
        return SimpleNamespace(logits=self.head(attended))  # [B,T,V]


def _trajectories() -> list[Trajectory]:
    result: list[Trajectory] = []
    for index, (prompt, response, advantage, ignore) in enumerate(
        [([1, 2], [3, 4, 5], 0.7, 1), ([6, 7, 8], [10], -0.4, 0)]
    ):
        transition = Transition(
            obs=ObsBundle(representations={"tokens": prompt}, id=str(index)),
            action=response,
            policy_info={"rollout_logprobs": [-3.2 - j * 0.1 for j in range(len(response))]},
            algo_extra={"n_ignore_prefix_tokens": ignore},
            advantage=advantage,
        )
        result.append(Trajectory(id=str(index), group_id="group", transitions=[transition]))
    return result


@pytest.mark.parametrize(
    ("loss_type", "level"),
    [
        pytest.param("token-mean", "token", id="token-mean"),
        pytest.param("seq-mean-token-mean", "sequence", id="sequence-mean"),
        pytest.param("seq-mean-token-sum-fixed", "token", id="fixed-response"),
    ],
)
def test_packed_grpo_preserves_loss_gradients_and_reference(loss_type: str, level: str) -> None:
    torch.manual_seed(12)
    policy = Qwen3VLPolicy(_AttentionNet(), "qwen3_vl")
    reference = Qwen3VLPolicy(_AttentionNet(), "qwen3_vl")
    outputs: list[tuple[torch.Tensor, dict[str, Any], list[torch.Tensor]]] = []
    for packed in (False, True):
        model = copy.deepcopy(policy)
        cfg = GRPOConfig(
            sequence_packing=packed,
            loss_type=loss_type,
            importance_sampling_level=level,
            lower_bound_ratio=0.0,
            kl_beta=0.1,
            kl_coeff_clamp=5.0,
            ref=GRPORefConfig(build_ref=True),
            use_rollout_logprobs_for_loss=True,
        )
        objective = make_clipped_objective(_Packer(), cfg, max_response_length=8)
        objective.reference_scorer.attach(copy.deepcopy(reference))
        loss, metrics = objective(model, _trajectories())  # []
        loss.backward()
        gradients = [parameter.grad.clone() for parameter in model.net.parameters()]  # each [*parameter]
        outputs.append((loss.detach(), metrics, gradients))
    torch.testing.assert_close(outputs[0][0], outputs[1][0])
    assert outputs[0][1] == pytest.approx(outputs[1][1], abs=2e-6)
    for padded, packed in zip(outputs[0][2], outputs[1][2], strict=True):
        torch.testing.assert_close(padded, packed, atol=2e-6, rtol=2e-5)


def test_oversized_singleton_preserves_loss_and_gradients() -> None:
    policy = Qwen3VLPolicy(_AttentionNet(), "qwen3_vl")
    results: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
    for budget in (0, 3):
        model = copy.deepcopy(policy)
        objective = make_clipped_objective(
            _Packer(),
            GRPOConfig(
                train_order="token_pack" if budget else None, sequence_packing=True, train_token_budget=budget or None
            ),
        )
        loss, _ = objective(model, _trajectories()[:1])  # []
        loss.backward()
        gradients: list[torch.Tensor] = []
        for parameter in model.net.parameters():
            assert parameter.grad is not None
            gradients.append(parameter.grad.clone())  # [*parameter]
        results.append((loss.detach(), gradients))
    torch.testing.assert_close(results[0][0], results[1][0])
    for expected, actual in zip(results[0][1], results[1][1], strict=True):
        torch.testing.assert_close(expected, actual)
    with pytest.raises(ValueError, match="Collated tokens exceed"):
        objective(policy, _trajectories())


def test_packed_old_policy_cache_replays_the_same_token_order() -> None:
    torch.manual_seed(13)
    initial = Qwen3VLPolicy(_AttentionNet(), "qwen3_vl")
    results: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
    for packed in (False, True):
        policy = copy.deepcopy(initial)
        objective = make_clipped_objective(_Packer(), GRPOConfig(sequence_packing=packed))
        cache = objective.old_logp_cache
        cache.begin_record()
        with torch.no_grad():
            objective(policy, _trajectories())
            policy.net.head.weight.mul_(1.1)
        cache.begin_replay(expected=1)
        loss, _ = objective(policy, _trajectories())  # []
        loss.backward()
        results.append((loss.detach(), [parameter.grad.clone() for parameter in policy.net.parameters()]))
    torch.testing.assert_close(results[0][0], results[1][0])
    for padded, packed in zip(results[0][1], results[1][1], strict=True):
        torch.testing.assert_close(padded, packed, atol=2e-6, rtol=2e-5)


def test_packed_score_centering_preserves_record_alignment() -> None:
    torch.manual_seed(14)
    initial = Qwen3VLPolicy(_AttentionNet(), "qwen3_vl")
    trajectories = _trajectories()
    for trajectory in trajectories:
        transition = trajectory.transitions[0]
        count = len(transition.action)
        transition.policy_info[ROLLOUT_TOPK_IDS_KEY] = torch.tensor([[3, 4]] * count, dtype=torch.int32)  # [T,2]
        transition.policy_info[ROLLOUT_TOPK_LOGPROBS_KEY] = torch.tensor([[-2.5, -2.8]] * count)  # [T,2]
    results: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
    for packed in (False, True):
        policy = copy.deepcopy(initial)
        cfg = GRPOConfig(sequence_packing=packed, score_centering=ScoreCenteringConfig(enabled=True, top_k=2))
        loss, _ = make_clipped_objective(_Packer(), cfg)(policy, trajectories)  # []
        loss.backward()
        results.append((loss.detach(), [parameter.grad.clone() for parameter in policy.net.parameters()]))
    torch.testing.assert_close(results[0][0], results[1][0])
    for padded, packed in zip(results[0][1], results[1][1], strict=True):
        torch.testing.assert_close(padded, packed, atol=2e-6, rtol=2e-5)


def test_packed_filtered_microbatch_keeps_zero_contribution_forward() -> None:
    policy = Qwen3VLPolicy(_AttentionNet(), "qwen3_vl")
    trajectories = _trajectories()
    for trajectory in trajectories:
        trajectory.transitions[0].policy_info["finish_reason"] = "length"
    objective = make_clipped_objective(_Packer(), GRPOConfig(sequence_packing=True, mask_truncated_completions=True))
    loss, metrics = objective(policy, trajectories)  # []
    loss.backward()
    assert metrics["grpo_valid_tokens"] == 0
    assert metrics["grpo_n"] == 0
    assert loss.item() == 0
    assert all(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0 for parameter in policy.net.parameters()
    )


def test_qwen_packed_positions_media_routing_and_sample_masks() -> None:
    packer = _Packer()
    samples = [
        Qwen3VLPolicyInput(
            input_ids=[5, 6, 7],
            attention_mask=[True] * 3,
            logprob_masks=[0, 1, 0],
            forward_routing=torch.tensor([[[2, 3]]] * 2),  # [T-1,L,K]
        ),
        Qwen3VLPolicyInput(
            input_ids=[1, 26, 28, 28, 28, 28, 27, 3, 4],
            attention_mask=[True] * 9,
            logprob_masks=[0, 0, 0, 0, 0, 0, 1, 1, 0],
            model_inputs={
                "pixel_values": torch.randn(16, 24),  # [N_patch,D]
                "image_grid_thw": torch.tensor([[1, 4, 4]]),  # [N_image,3]
            },
            forward_routing=torch.tensor([[[1, 2]]] * 8),  # [T-1,L,K]
        ),
    ]
    padded = packer.policy_collate_fn(samples, 9)
    packed = pack_policy_batch(padded, [3, 9])
    model = Qwen3VLPolicy(_AttentionNet(), "qwen3_vl")
    prepared = model.prepare_policy_batch(packed)
    padded_positions, _ = get_rope_index(
        SimpleNamespace(config=model.net.config),
        input_ids=padded["input_ids"],
        attention_mask=padded["attention_mask"],
        image_grid_thw=padded["image_grid_thw"],
    )  # [3,B,T], [B,1]
    torch.testing.assert_close(get_per_sample_loss_mask(packed), get_per_sample_loss_mask(padded))
    torch.testing.assert_close(packed["pixel_values"], samples[1].model_inputs["pixel_values"])
    offset = 0
    for index, sample in enumerate(samples):
        length = len(sample.input_ids)
        single = pack_policy_batch(packer.policy_collate_fn([sample], length), [length])
        single_prepared = model.prepare_policy_batch(single)
        torch.testing.assert_close(
            prepared["position_ids"][..., offset : offset + length], single_prepared["position_ids"]
        )
        torch.testing.assert_close(
            prepared["position_ids"][..., offset : offset + length], padded_positions[:, index : index + 1, :length]
        )
        torch.testing.assert_close(
            packed[FORWARD_REPLAY_BATCH_KEY][:, offset : offset + length], single[FORWARD_REPLAY_BATCH_KEY]
        )
        offset += length
    assert "sequence_lengths" not in prepared
    assert prepared["cu_seq_lens_q"] is prepared["cu_seq_lens_k"]


def test_packing_rejects_unsupported_objective_and_attention() -> None:
    with pytest.raises(ValueError, match="clipped"):
        GRPOConfig(sequence_packing=True, grpo_surrogate="legacy_pg")
    with pytest.raises(ValueError, match="OPD"):
        OPDConfig(sequence_packing=True)
    packer = _Packer()
    sample = packer.get_policy_input(ObsBundle(representations={"tokens": [1, 2]}), [3])
    model = Qwen3VLPolicy(_AttentionNet(), "qwen3_vl")
    model.net.config.text_config._attn_implementation = "eager"
    with pytest.raises(ValueError, match="cosmos"):
        model.prepare_policy_batch(pack_policy_batch(packer.policy_collate_fn([sample], 3), [3]))


def test_packing_preflight_and_checkpoint_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from omegaconf import OmegaConf

    from cosmos_framework.posttrain.config.build import build_objective
    from cosmos_framework.posttrain.config.model import NativePolicyBuildSpec, Qwen3VLModelConfig
    from cosmos_framework.posttrain.config.rl import RolloutConfig
    from cosmos_framework.posttrain.entrypoints.grpo import _validate_online_backend

    spec = OmegaConf.structured(
        NativePolicyBuildSpec(
            builder="cosmos_framework.posttrain.model.qwen3_vl.build_qwen3_vl_native_policy",
            model_id="dummy/qwen",
            # float32 storage: adamw refuses bfloat16 (refuse_rounding_or_unavailable_optimizer).
            model_config=Qwen3VLModelConfig(attn_impl="eager", dtype="float32"),
        )
    )
    config = SimpleNamespace(model_backend="i4", model=spec, rollout=RolloutConfig(name_or_path="dummy/qwen"))
    monkeypatch.setattr(
        "cosmos_framework.posttrain.config.build.validate_online_policy_backend", lambda *args, **kw: None
    )
    rl = GRPOConfig(sequence_packing=True)
    _validate_online_backend(config, GRPOConfig())
    assert spec.model_config.attn_impl == "eager"
    _validate_online_backend(config, rl)
    assert OmegaConf.to_object(spec).model_config.attn_impl == "cosmos"
    _validate_online_backend(config, GRPOConfig())
    assert spec.model_config.attn_impl == "cosmos"
    packed = build_objective(rl, "dummy/qwen", packer=_Packer())
    padded = build_objective(GRPOConfig(), "dummy/qwen", packer=_Packer())
    assert packed.identity == padded.identity
