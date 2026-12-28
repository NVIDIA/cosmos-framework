# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Context-parallel PPO on a tiny native Qwen3-VL reproduces the unsplit model (CPU, Gloo).

The real Ulysses exchange and posttrain's slicing, scoring and objectives run unchanged. Only the
attention kernel behind the ``cosmos`` adapter becomes CPU SDPA, as the shared CP tests replace
only the CUDA CE kernel. One episode set leaves the leading CP ranks without any response token,
the long-context case; the other splits every response across slice boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import Tensor  # noqa: E402

from cosmos_framework.model.reasoner.parallelize import apply_cp  # noqa: E402
from cosmos_framework.model.reasoner.qwen3_vl.context_parallel import (  # noqa: E402
    qwen3_vl_context_parallel_spec,
)
from cosmos_framework.parallelism.vlm_context_parallel import SequenceShard  # noqa: E402
from cosmos_framework.posttrain.algorithm.ppo.batch import prepare_ppo_training_batch  # noqa: E402
from cosmos_framework.posttrain.algorithm.ppo.objective import (  # noqa: E402
    make_ppo_policy_objective,
    make_ppo_value_objective,
)
from cosmos_framework.posttrain.algorithm.ppo.views import (  # noqa: E402
    PPOEpisode,
    PPOTrainingEpisode,
    episode_to_trajectory,
    processor_inputs_for_role,
    training_episode_to_trajectory,
    trajectory_to_critic_score,
    trajectory_to_reference_score,
)
from cosmos_framework.posttrain.model.context_parallel import shard_episode_inputs  # noqa: E402
from cosmos_framework.posttrain.model.qwen3_vl import Qwen3VLBuildHooks, build_qwen3_vl_policy  # noqa: E402
from cosmos_framework.posttrain.model.value import DenseValueModel  # noqa: E402
from cosmos_framework.posttrain.roles.critic import PPOCriticRole  # noqa: E402
from cosmos_framework.posttrain.roles.reference import PPOReferenceRole  # noqa: E402
from cosmos_framework.posttrain.roles.trainer.ppo import PPOPolicyTrainer  # noqa: E402
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory  # noqa: E402
from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY  # noqa: E402

pytestmark = [pytest.mark.CPU]

_VOCAB = 128
# (prompt length, response length) per episode. "idle" leaves CP rank 0 (and rank 1 at CP4) with
# prompt positions only in every episode; "straddling" splits each response across ranks at CP2/CP4.
_EPISODE_SETS: dict[str, tuple[tuple[int, int], ...]] = {
    "idle": ((13, 6), (11, 3)),
    "straddling": ((5, 8), (4, 9)),
}
_POLICY_SEED, _REFERENCE_SEED, _CRITIC_SEED = 0, 1, 2


def _config() -> Any:
    from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

    # Four query and four KV heads, so both CP2 and CP4 divide them.
    return Qwen3VLConfig(
        text_config={
            "vocab_size": _VOCAB,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "max_position_embeddings": 256,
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
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=118,
        vision_end_token_id=119,
        tie_word_embeddings=False,
    )


def _cpu_attention(
    module: torch.nn.Module,
    query: torch.Tensor,  # [B,H,N,D]
    key: torch.Tensor,  # [B,H_kv,N,D]
    value: torch.Tensor,  # [B,H_kv,N,D]
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    cu_seq_lens_q: torch.Tensor | None = None,
    **_kwargs: Any,
) -> tuple[torch.Tensor, None]:  # returns [B,N,H,D]
    """CPU stand-in for imaginaire.attention behind the ``cosmos`` adapter."""
    assert attention_mask is None and dropout == 0.0 and sliding_window is None
    repeats = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(repeats, dim=1)  # [B,H,N,D]
    value = value.repeat_interleave(repeats, dim=1)  # [B,H,N,D]
    bounds = [0, query.shape[2]] if cu_seq_lens_q is None else [int(bound) for bound in cu_seq_lens_q.tolist()]
    causal = bool(getattr(module, "is_causal", False))
    outputs = [
        F.scaled_dot_product_attention(
            query[:, :, start:stop], key[:, :, start:stop], value[:, :, start:stop], is_causal=causal, scale=scaling
        )  # [B,H,n,D]
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    return torch.cat(outputs, dim=2).transpose(1, 2).contiguous(), None


def _use_cpu_attention() -> None:
    from cosmos_framework.model.attention import hf_attention_cosmos

    hf_attention_cosmos._hf_attention_cosmos_local = _cpu_attention


def _install_single_vision_forward(net: Any) -> None:
    from cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward import (
        install_single_vision_forward,
    )

    install_single_vision_forward(net.model)


def _materialize_cpu(net: torch.nn.Module) -> None:
    # These Gloo fixtures keep their inputs on CPU, including on CUDA-capable hosts.
    net.cpu()


def _native_policy(seed: int) -> Any:
    torch.manual_seed(seed)
    return build_qwen3_vl_policy(
        model_type="qwen3_vl",
        model_config=_config(),
        dtype=torch.float32,
        attn_implementation="cosmos",
        hooks=Qwen3VLBuildHooks(prepare_model=_install_single_vision_forward, materialize=_materialize_cpu),
        initialize_on_meta=False,
    )


def _native_critic(seed: int) -> DenseValueModel:
    critic = DenseValueModel(_native_policy(seed))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():  # a zero head would predict identical values everywhere
        critic.value_head.weight.copy_(0.1 * torch.randn(critic.value_head.weight.shape, generator=generator))
        critic.value_head.bias.fill_(0.05)
    return critic


def _apply_context_parallel(policy: Any, group: Any) -> None:
    """Bind CP the way the posttrain native build does, without FSDP."""
    net = policy.net
    shim: Any = SimpleNamespace(
        model=net,
        context_parallel_batch_policy=None,
        context_parallel_spec=lambda: qwen3_vl_context_parallel_spec(net, external_objective=True),
    )
    apply_cp(shim, group)


def _episodes(shapes: str, behavior: Sequence[Sequence[float]] | None = None) -> list[PPOEpisode]:
    generator = torch.Generator().manual_seed(5)
    episodes: list[PPOEpisode] = []
    for index, (prompt_length, action_length) in enumerate(_EPISODE_SETS[shapes]):
        tokens = torch.randint(1, 100, (prompt_length + action_length,), generator=generator).tolist()
        actions = tuple(tokens[prompt_length:])
        episodes.append(
            PPOEpisode(
                episode_id=f"episode-{index}",
                policy_version=0,
                rendered_prompt=f"prompt {index}",
                prompt_token_ids=tuple(tokens[:prompt_length]),
                action_token_ids=actions,
                action_mask=tuple(offset < action_length - 1 for offset in range(action_length)),
                terminated=True,
                truncated=False,
                old_logprobs=tuple(behavior[index]) if behavior is not None else (-1.0,) * action_length,
                behavior_topk_token_ids=tuple((token, (token + 1) % _VOCAB) for token in actions),
                terminal_reward=float(index + 1),
                process_rewards=tuple(0.1 * offset for offset in range(action_length)),
            )
        )
    return episodes


def _trajectory(episode: PPOEpisode) -> Trajectory:
    """The rollout as the native packer emits it, bookkeeping mask included."""
    input_ids = torch.tensor([episode.prompt_token_ids + episode.action_token_ids])  # [1,P+T]
    logprob_masks = torch.zeros_like(input_ids, dtype=torch.bool)  # [1,P+T]
    logprob_masks[:, len(episode.prompt_token_ids) :] = True
    inputs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids, dtype=torch.bool),  # [1,P+T]
        "logprob_masks": logprob_masks,
    }
    return episode_to_trajectory(
        episode,
        observation=ObsBundle(representations={"prompt": episode.rendered_prompt}, id=episode.episode_id),
        processor_inputs_by_role=dict.fromkeys(("policy", "reference", "critic"), inputs),
        completion_text="x",
    )


def _behavior_logprobs(policy: Any, shapes: str) -> list[list[float]]:
    """The unsplit policy's own action log-probabilities, so the first PPO ratios are one."""
    rows: list[list[float]] = []
    with torch.no_grad():
        for episode in _episodes(shapes):
            ids = torch.tensor([episode.prompt_token_ids + episode.action_token_ids])  # [1,P+T]
            logits = policy.net(input_ids=ids, use_cache=False).logits[0]  # [P+T,V]
            start = len(episode.prompt_token_ids) - 1
            window = torch.log_softmax(logits[start : start + len(episode.action_token_ids)].float(), dim=-1)
            rows.append(window.gather(-1, torch.tensor(episode.action_token_ids)[:, None])[:, 0].tolist())
    return rows


def _training(items: Sequence[PPOTrainingEpisode]) -> list[Trajectory]:
    return [training_episode_to_trajectory(_trajectory(item.scored.episode), item) for item in items]


def _gradients(model: Any) -> dict[str, torch.Tensor]:
    net = getattr(model, "net", model)
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in net.named_parameters()
        if parameter.grad is not None
    }


def _run(
    shapes: str,
    parallel_dims: Any,
    behavior: Sequence[Sequence[float]],
    reference_inputs: dict[str, Any] | None,
) -> dict[str, Any]:
    """One full scoring and objective pass; ``reference_inputs`` carries the unsplit scores."""
    group = dist.group.WORLD if dist.is_initialized() else None
    reference_policy = _native_policy(_REFERENCE_SEED)
    policy = _native_policy(_POLICY_SEED)
    critic = _native_critic(_CRITIC_SEED)
    if group is not None:
        for model in (reference_policy, policy, critic.base_model):
            _apply_context_parallel(model, group)
    episodes = _episodes(shapes, behavior)
    rollouts = [_trajectory(episode) for episode in episodes]
    referenced = PPOReferenceRole(reference_policy, top_k=4).score(rollouts)
    critic_role = PPOCriticRole(critic, torch.optim.SGD(critic.parameters(), lr=0.1), parallel_dims=parallel_dims)
    valued = critic_role.predict(list(referenced))
    reference_scores = [trajectory_to_reference_score(item) for item in valued]
    critic_scores = [trajectory_to_critic_score(item) for item in valued]
    # Training targets come from the unsplit scores, so both runs train on identical targets.
    target_scores = reference_inputs or {"reference": reference_scores, "critic": critic_scores}
    items = prepare_ppo_training_batch(
        tuple(episodes),
        tuple(target_scores["reference"]),
        tuple(target_scores["critic"]),
        gamma=1.0,
        gae_lambda=0.95,
        reference_kl_coef=0.05,
    )
    training = _training(items)
    trainer = PPOPolicyTrainer(
        policy,
        torch.optim.SGD(policy.net.parameters(), lr=0.1),
        parallel_dims=parallel_dims,
        old_logprob_source="bypass",  # text PPO trains on the rollout's log-probabilities
    )
    on_policy = trainer.score_on_policy_metrics(
        list(items),
        inputs_by_episode={item.id: processor_inputs_for_role(item, "policy") for item in training},
    )
    policy_loss, policy_metrics = make_ppo_policy_objective(entropy_coef=0.01, jsd_coef=0.1).fn(policy, training)
    policy_loss.backward()
    value_loss, value_metrics = make_ppo_value_objective(value_clip=0.2).fn(critic, training)
    value_loss.backward()
    return {
        "reference": reference_scores,
        "critic": critic_scores,
        "on_policy": on_policy,
        "policy_loss": policy_loss.detach(),
        "policy_metrics": {name: float(value) for name, value in policy_metrics.items()},
        "policy_gradients": _gradients(policy),
        "value_loss": value_loss.detach(),
        "value_metrics": {name: float(value) for name, value in value_metrics.items()},
        "value_gradients": _gradients(critic),
    }


def _weighted(metrics: dict[str, float], weight: str = "ppo_valid_tokens") -> dict[str, float]:
    """Token-weighted world means, the way the trainer engine reduces rank-local metrics."""
    names = sorted(name for name in metrics if name.startswith("ppo_") and name != weight)
    values = torch.tensor([metrics[name] * metrics[weight] for name in names] + [metrics[weight]], dtype=torch.float64)
    dist.all_reduce(values)
    return {name: float(values[index] / values[-1]) for index, name in enumerate(names)}


def _world_mean(tensor: torch.Tensor) -> torch.Tensor:
    reduced = tensor.detach().clone().double()
    dist.all_reduce(reduced)
    return reduced / dist.get_world_size()


def _close(actual: Any, expected: Any, *, label: str) -> None:
    torch.testing.assert_close(
        torch.as_tensor(actual, dtype=torch.float64),
        torch.as_tensor(expected, dtype=torch.float64),
        rtol=2e-5,
        atol=2e-6,
        msg=lambda message: f"{label}: {message}",
    )


def _context_parallel_worker(
    rank: int,
    world_size: int,
    rendezvous_path: str,
    output_queue: Any,
    shape_names: tuple[str, ...],
    expected_path: str,
) -> None:
    import traceback

    from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group

    try:
        torch.set_num_threads(1)
        _use_cpu_attention()
        init_gloo_process_group(rank, world_size, rendezvous_path, timeout_seconds=120.0)
        expected_by_shape = torch.load(expected_path, weights_only=False)
        # One CP group spanning the world: every rank holds the whole batch and splits each sequence.
        parallel_dims = SimpleNamespace(cp=world_size, dp_enabled=False, dp_mesh=None)
        valid_tokens_by_shape: dict[str, int] = {}
        for shapes in shape_names:
            expected = expected_by_shape[shapes]
            actual = _run(
                shapes,
                parallel_dims,
                expected["behavior"],
                {"reference": expected["reference"], "critic": expected["critic"]},
            )
            for got, want in zip(actual["reference"], expected["reference"], strict=True):
                assert got.support_token_ids == want.support_token_ids
                _close(got.action_logprobs, want.action_logprobs, label=f"{shapes} reference log-probabilities")
                _close(got.residual_probabilities, want.residual_probabilities, label=f"{shapes} reference residuals")
                for got_row, want_row in zip(got.support_probabilities, want.support_probabilities, strict=True):
                    _close(got_row, want_row, label=f"{shapes} reference support probabilities")
            for got, want in zip(actual["critic"], expected["critic"], strict=True):
                _close(got.values, want.values, label=f"{shapes} critic values")
            assert actual["on_policy"].keys() == expected["on_policy"].keys()
            for name, value in expected["on_policy"].items():
                _close(actual["on_policy"][name], value, label=f"{shapes} on-policy {name}")
            for role in ("policy", "value"):
                _close(_world_mean(actual[f"{role}_loss"]), expected[f"{role}_loss"], label=f"{shapes} {role} loss")
                weighted = _weighted(actual[f"{role}_metrics"])
                for name, value in weighted.items():
                    _close(value, expected[f"{role}_metrics"][name], label=f"{shapes} {role} {name}")
                assert actual[f"{role}_gradients"].keys() == expected[f"{role}_gradients"].keys()
                for name, gradient in expected[f"{role}_gradients"].items():
                    _close(
                        _world_mean(actual[f"{role}_gradients"][name]),
                        gradient,
                        label=f"{shapes} {role} gradient {name}",
                    )
            valid_tokens_by_shape[shapes] = actual["policy_metrics"]["ppo_valid_tokens"]
        output_queue.put((rank, {"valid_tokens": valid_tokens_by_shape}))
    except BaseException:  # noqa: BLE001 -- the parent must receive a traceback instead of hanging
        output_queue.put((rank, {"worker_error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.L0
def test_episode_slicing_drops_packer_bookkeeping_and_refuses_other_model_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dist, "get_world_size", lambda _group=None: 4)
    monkeypatch.setattr(dist, "get_rank", lambda _group=None: 3)
    group = MagicMock(spec=dist.ProcessGroup)  # the patched rank and size calls never touch it
    input_ids = torch.arange(1, 11).reshape(1, 10)  # [1,10]
    inputs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids, dtype=torch.bool),
        "logprob_masks": torch.ones_like(input_ids, dtype=torch.bool),
    }

    local, shard = shard_episode_inputs(inputs, group)

    # Ten tokens pad to twelve; rank 3 of 4 holds positions 9-11, of which only 9 is real.
    assert shard == SequenceShard(start=9, width=3, length=10)
    assert sorted(local) == ["attention_mask", "input_ids", "position_ids"]
    assert local["input_ids"].tolist() == [[10, 0, 0]]
    assert local["attention_mask"].tolist() == [[1, 0, 0]]
    assert local["position_ids"].shape == (3, 1, 3)
    assert shard.owned(8, 2) == ([0], [1])
    # A window past the episode, as a processor input shorter than P+T gives, fails as unsplit does.
    for first, count in ((8, 4), (-1, 2)):
        with pytest.raises(ValueError, match="outside the 10-token sequence"):
            shard.owned(first, count)
    for key in ("pixel_values", FORWARD_REPLAY_BATCH_KEY):
        with pytest.raises(NotImplementedError, match=key):
            shard_episode_inputs({**inputs, key: torch.ones(1)}, group)
    with pytest.raises(ValueError, match="unpadded"):
        shard_episode_inputs({**inputs, "attention_mask": torch.tensor([[1] * 9 + [0]])}, group)


@pytest.mark.L0
def test_ppo_context_parallel_refuses_deterministic_algorithms(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.config import build, config_ppo

    config: Any = SimpleNamespace(rl=SimpleNamespace(deterministic=True))
    monkeypatch.setattr(build, "resolve_policy_context_parallel", lambda _config: 1)
    config_ppo._validate_context_parallel_runtime(config)

    # The cosmos attention backing CP has no deterministic Blackwell backward.
    monkeypatch.setattr(build, "resolve_policy_context_parallel", lambda _config: 2)
    with pytest.raises(ValueError, match="rl.deterministic=false"):
        config_ppo._validate_context_parallel_runtime(config)
    config.rl.deterministic = False
    config_ppo._validate_context_parallel_runtime(config)


@pytest.mark.L0
def test_recorded_agent_rows_refuse_a_context_parallel_role() -> None:
    # Construction stops before the model or optimizer is touched.
    placeholder: Any = object()
    dims = SimpleNamespace(cp=2)
    message = "recorded PPO rows do not support context parallelism"

    with pytest.raises(NotImplementedError, match=message):
        PPOPolicyTrainer(placeholder, placeholder, recorded_rows=True, parallel_dims=dims, old_logprob_source="bypass")
    with pytest.raises(NotImplementedError, match=message):
        PPOCriticRole(placeholder, placeholder, recorded_rows=True, parallel_dims=dims)
    with pytest.raises(NotImplementedError, match=message):
        PPOReferenceRole(placeholder, recorded_rows=True, parallel_dims=dims)


# Each degree spawns one Gloo world and exercises both idle and straddling shapes inside it.
@pytest.mark.L1
@pytest.mark.parametrize("context_parallel", [2, 4])
def test_context_parallel_ppo_scores_and_gradients_match_the_unsplit_model(
    context_parallel: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.model.attention import hf_attention_cosmos
    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    monkeypatch.setattr(hf_attention_cosmos, "_hf_attention_cosmos_local", _cpu_attention)
    shape_names = tuple(sorted(_EPISODE_SETS))
    expected_by_shape: dict[str, dict[str, Any]] = {}
    for shapes in shape_names:
        behavior = _behavior_logprobs(_native_policy(_POLICY_SEED), shapes)
        expected = _run(shapes, None, behavior, None)
        expected["behavior"] = behavior
        expected["policy_loss"] = expected["policy_loss"].double()
        expected["value_loss"] = expected["value_loss"].double()
        expected_by_shape[shapes] = expected
    expected_path = tmp_path / "unsplit.pt"
    torch.save(expected_by_shape, expected_path)

    results = run_spawned_ranks(
        _context_parallel_worker,
        world_size=context_parallel,
        rendezvous_path=tmp_path / "rendezvous",
        args=(shape_names, str(expected_path)),
        timeout_seconds=600.0,
        context=f"CP{context_parallel} native Qwen3-VL PPO",
    )

    for shapes in shape_names:
        valid_tokens = [results[rank]["valid_tokens"][shapes] for rank in range(context_parallel)]
        assert sum(valid_tokens) == expected_by_shape[shapes]["policy_metrics"]["ppo_valid_tokens"]
        if shapes == "idle":
            assert valid_tokens[0] == 0
        else:
            assert all(count > 0 for count in valid_tokens[:-1])


def _grpo_moe_policy(seed: int, cp_degree: int) -> Any:
    from cosmos_framework.posttrain.model.qwen3_vl_moe import override_qwen3_vl_moe_for_padded_batches

    config = _config().to_dict()
    config["model_type"] = "qwen3_vl_moe"
    config["text_config"].pop("rope_parameters", None)
    config["text_config"].update(
        model_type="qwen3_vl_moe_text",
        rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
        num_attention_heads=64 if cp_degree > 4 else 4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        decoder_sparse_step=1,
    )

    def prepare(net: Any) -> None:
        _install_single_vision_forward(net)
        assert override_qwen3_vl_moe_for_padded_batches(net) > 0

    torch.manual_seed(seed)
    return build_qwen3_vl_policy(
        model_type="qwen3_vl_moe",
        model_config=config,
        dtype=torch.float32,
        attn_implementation="cosmos",
        hooks=Qwen3VLBuildHooks(prepare_model=prepare, materialize=_materialize_cpu),
        initialize_on_meta=False,
    )


def _grpo_parity_worker(rank: int, world_size: int, rendezvous_path: str, queue: Any, *, packed: bool = False) -> None:
    import traceback

    from cosmos_framework.posttrain.algorithm.grpo import make_clipped_objective
    from cosmos_framework.posttrain.algorithm.primitives.objective import MetricAdapter
    from cosmos_framework.posttrain.config.rl import GRPOConfig, GRPORefConfig
    from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker, shape_policy_input
    from cosmos_framework.posttrain.schema import Transition
    from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group

    try:
        torch.set_num_threads(1)
        _use_cpu_attention()
        packer = DecoderOnlyLLMDataPacker()
        packer.tokenizer = SimpleNamespace(pad_token_id=0)
        cfg = GRPOConfig(use_rollout_logprobs_for_loss=True, kl_beta=0.1, ref=GRPORefConfig(build_ref=True))
        full_objective = make_clipped_objective(packer, cfg)
        split_objective = make_clipped_objective(
            packer,
            GRPOConfig(
                use_rollout_logprobs_for_loss=True,
                kl_beta=0.1,
                ref=GRPORefConfig(build_ref=True),
                sequence_packing=packed,
            ),
        )
        policy = _grpo_moe_policy(_POLICY_SEED, world_size)
        split = _grpo_moe_policy(_POLICY_SEED, world_size)
        full_reference = _grpo_moe_policy(_REFERENCE_SEED, world_size)
        split_reference = _grpo_moe_policy(_REFERENCE_SEED, world_size)
        init_gloo_process_group(rank, world_size, rendezvous_path)
        group = dist.group.WORLD
        _apply_context_parallel(split, group)
        _apply_context_parallel(split_reference, group)
        full_objective.reference_scorer.attach(full_reference)
        split_objective.reference_scorer.attach(split_reference)
        for shape in ("idle", "straddling"):
            trajectories: list[Trajectory] = []
            for index, episode in enumerate(_episodes(shape)):
                action = list(episode.action_token_ids)
                transition = Transition(
                    obs=ObsBundle(id=str(index), representations={}),
                    action=action,
                    policy_info={
                        "prompt_ids": list(episode.prompt_token_ids),
                        "rollout_logprobs": [-4.8] * len(action),
                    },
                    advantage=1.0 if index == 0 else -0.5,
                )
                trajectories.append(Trajectory(id=str(index), group_id="prompt", transitions=[transition]))
            rows = [shape_policy_input(tr.transitions[0], packer) for tr in trajectories]
            batch = packer.policy_collate_fn(rows, packer.policy_compute_max_len(rows))

            def scores(reference: Any) -> Tensor:  # [N_valid]
                return reference.score(
                    batch,
                    batch["input_ids"],
                    batch["logprob_masks"][:, :-1],
                    temperature=1.0,
                    dtype=torch.float32,
                    owner="GRPO parity",
                )

            torch.testing.assert_close(
                scores(split_objective.reference_scorer), scores(full_objective.reference_scorer), atol=2e-5, rtol=2e-5
            )
            ref_loss, ref_stats = full_objective(policy, trajectories)  # []
            loss, stats = split_objective(split, trajectories)  # []
            assert isinstance(split_objective.metric_adapter, MetricAdapter)
            for key, weight in split_objective.metric_adapter.weighted_by.items():
                if stats[weight] == 0:
                    assert stats[key] == 0, key
            ref_loss.backward()
            loss.backward()
            total = torch.tensor([loss.item() / world_size, stats["grpo_valid_tokens"], stats["grpo_n"]])  # [3]
            dist.all_reduce(total)
            torch.testing.assert_close(
                total,
                torch.tensor([ref_loss.item(), ref_stats["grpo_valid_tokens"], len(trajectories)]),
                atol=2e-5,
                rtol=2e-5,
            )
            for cp_param, full in zip(split.net.parameters(), policy.net.parameters(), strict=True):
                if full.grad is None:
                    assert cp_param.grad is None
                    continue
                grad = cp_param.grad  # [*parameter]
                assert grad is not None
                dist.all_reduce(grad)
                grad.div_(world_size)
                torch.testing.assert_close(grad, full.grad, atol=3e-5, rtol=3e-4)
            for model in (policy, split):
                torch.optim.SGD(model.net.parameters(), lr=0.1).step()
                model.net.zero_grad(set_to_none=True)
            for actual, expected in zip(split.net.parameters(), policy.net.parameters(), strict=True):
                torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
        queue.put((rank, {"ok": True}))
    except Exception:
        queue.put((rank, {"worker_error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "degree",
    [
        pytest.param(2, marks=pytest.mark.L1),
        pytest.param(8, marks=pytest.mark.L2),
        pytest.param(16, marks=pytest.mark.L2),
    ],
)
def test_grpo_context_parallel_scores_counts_gradients_and_updates(tmp_path: Path, degree: int) -> None:
    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    run_spawned_ranks(
        _grpo_parity_worker,
        world_size=degree,
        rendezvous_path=tmp_path / "grpo",
        timeout_seconds=300,
        context=f"CP{degree} Qwen GRPO",
    )


@pytest.mark.L1
def test_grpo_packed_context_parallel_matches_unpacked(tmp_path: Path) -> None:
    from functools import partial

    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    run_spawned_ranks(
        partial(_grpo_parity_worker, packed=True),
        world_size=2,
        rendezvous_path=tmp_path / "packed-grpo",
        timeout_seconds=300,
        context="CP2 packed GRPO",
    )


def _grpo_plan_parity_worker(rank: int, world_size: int, rendezvous_path: str, queue: Any) -> None:
    import traceback

    from cosmos_framework.posttrain.algorithm.grpo import make_clipped_objective
    from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM
    from cosmos_framework.posttrain.config.rl import GRPOConfig
    from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
    from cosmos_framework.posttrain.schema import Transition
    from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group
    from cosmos_framework.posttrain.workers.token_batching import token_batch_plan

    try:
        torch.set_num_threads(1)
        _use_cpu_attention()
        packer = DecoderOnlyLLMDataPacker()
        packer.tokenizer = SimpleNamespace(pad_token_id=0)
        full = _grpo_moe_policy(_POLICY_SEED, 2)
        split = _grpo_moe_policy(_POLICY_SEED, 2)
        init_gloo_process_group(rank, world_size, rendezvous_path)
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        _apply_context_parallel(split, groups[rank // 2])
        rows = []
        for index, length in enumerate([20, 16, 15, 13, 6]):
            prompt = [4, 5, 6]
            action = [7 + index] * (length - len(prompt))
            rows.append(
                Trajectory(
                    id=str(index),
                    group_id="g",
                    transitions=[
                        Transition(
                            obs=ObsBundle(id=str(index), representations={}),
                            action=action,
                            advantage=1.0 if index % 2 else -0.5,
                            policy_info={
                                "prompt_ids": prompt,
                                "rollout_logprobs": [-4.8] * len(action),
                                "completion_boundary": {"full_sequence_token_count": length},
                            },
                        )
                    ],
                )
            )
        # An odd logical budget exercises CP padding alongside uneven and empty packs.
        token_budget = 33
        (steps,) = token_batch_plan(rows, 1, 2, token_budget)
        assert len(steps) > 1 and any(not pack for packs in steps for pack in packs)
        full_objective = make_clipped_objective(packer, GRPOConfig(use_rollout_logprobs_for_loss=True))
        packed_objective = make_clipped_objective(
            packer,
            GRPOConfig(
                use_rollout_logprobs_for_loss=True,
                sequence_packing=True,
                train_order="token_pack",
                train_token_budget=token_budget,
            ),
        )
        full_optimizer = torch.optim.AdamW(full.net.parameters(), lr=1e-3)
        split_optimizer = torch.optim.AdamW(split.net.parameters(), lr=1e-3)
        for _ in range(2):
            expected_loss, _stats = full_objective(full, rows)  # []
            expected_loss.backward()
            denominator, numerator = 0.0, 0.0
            for packs in steps:
                loss, stats = packed_objective(split, packs[rank // 2])  # []
                weight = float(stats[OBJECTIVE_WEIGHT_SUM])
                (loss * weight).backward()
                numerator += loss.item() * weight
                denominator += weight
            measured = torch.tensor(numerator / denominator)  # []
            dist.all_reduce(measured)
            measured.div_(world_size)
            torch.testing.assert_close(measured, expected_loss, atol=2e-5, rtol=2e-5)
            for actual, expected in zip(split.net.parameters(), full.net.parameters(), strict=True):
                if expected.grad is None:
                    assert actual.grad is None
                    continue
                assert actual.grad is not None
                actual.grad.div_(denominator)  # [*parameter]
                dist.all_reduce(actual.grad)
                actual.grad.div_(world_size)  # [*parameter]
                torch.testing.assert_close(actual.grad, expected.grad, atol=3e-5, rtol=3e-4)
            full_optimizer.step()
            split_optimizer.step()
            for actual, expected in zip(split.net.parameters(), full.net.parameters(), strict=True):
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
            full_optimizer.zero_grad(set_to_none=True)
            split_optimizer.zero_grad(set_to_none=True)
        queue.put((rank, {"ok": True}))
    except Exception:
        queue.put((rank, {"worker_error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.L1
def test_grpo_token_plan_cp2_accumulation_matches_full_batch(tmp_path: Path) -> None:
    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    run_spawned_ranks(
        _grpo_plan_parity_worker,
        world_size=4,
        rendezvous_path=tmp_path / "token-plan",
        timeout_seconds=180,
        context="two CP2 lanes with uneven token packs",
    )
