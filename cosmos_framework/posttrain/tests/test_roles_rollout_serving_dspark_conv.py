# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L0 @CPU: a ``Qwen3DSparkConvModel`` draft on the rollout engines (``serving.dspark_conv``): how its blocks are
drawn, which targets it may run with, and (in a runtime with vLLM 0.30.0) how vLLM is brought to build it."""

from __future__ import annotations

import importlib.metadata
import json
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.config.speculative import carries_draft_weights, effective_speculative_method
from cosmos_framework.posttrain.roles.rollout.serving.config import (
    RuntimeConfig,
    require_servable_draft,
    runtime_topology,
)
from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv import ARCHITECTURE, STOCK_ARCHITECTURE, VLLM_VERSION
from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv.chain import (
    MarkovHiddenMLP,
    sample_chain,
    shape_draft_logits,
)
from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv.preflight import (
    check_draft_pair,
    draft_vocabulary_tensors,
    target_token_ids,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_VOCAB, _HIDDEN, _RANK, _WIDTH, _STEPS, _REQUESTS = 23, 6, 4, 5, 3, 2


class _Draft:
    """The methods `sample_chain` calls on vLLM's DSpark draft, on random weights."""

    def __init__(self, *, hidden_mlp: bool, skip_first: bool) -> None:
        self.head = torch.randn(_VOCAB, _HIDDEN)
        self.markov_w1 = torch.randn(_VOCAB, _RANK)
        self.markov_w2 = torch.randn(_VOCAB, _RANK)
        self.confidence = torch.randn(_HIDDEN + _RANK)
        mlp = MarkovHiddenMLP(_HIDDEN, _RANK, _WIDTH) if hidden_mlp else None
        self.model = SimpleNamespace(
            markov_hidden_mlp=mlp, markov_skip_first_slot=skip_first, draft_top_k=0, draft_top_p=1.0
        )

    def compute_draft_logits(self, hidden: torch.Tensor) -> torch.Tensor:  # [N,H] -> [N,V]
        return hidden @ self.head.T

    def markov_embed(self, tokens: torch.Tensor) -> torch.Tensor:  # [B] -> [B,rank]
        return self.markov_w1[tokens]

    def markov_bias(self, embed: torch.Tensor) -> torch.Tensor:  # [B,rank] -> [B,V]
        return embed @ self.markov_w2.T

    def compute_confidence(self, hidden: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:  # [N,H],[N,rank] -> [N]
        return torch.sigmoid(torch.cat([hidden, embed], dim=-1) @ self.confidence)


class _Speculator:
    """The buffers of vLLM 0.30.0's ``DSparkSpeculator`` that the chain reads and writes; draws the argmax."""

    def __init__(self, draft: _Draft, anchors: torch.Tensor) -> None:
        self.model = draft
        self.num_speculative_steps = _STEPS
        rows = _REQUESTS * _STEPS
        # The backbone's rows are not in (request, position) order: sample_indices maps to them.
        self.sample_indices = torch.randperm(rows + 4)[:rows]
        self.sample_idx_mapping = torch.arange(_REQUESTS).repeat_interleave(_STEPS)
        self.sample_pos = torch.arange(rows)
        self._anchor_idx = torch.arange(_REQUESTS) * _STEPS
        ids = torch.zeros(rows, dtype=torch.long)
        ids[self._anchor_idx] = anchors
        self.input_buffers = SimpleNamespace(input_ids=ids)
        self.draft_tokens = torch.zeros(_REQUESTS, _STEPS, dtype=torch.long)
        self.use_confidence_head = True
        self.draft_token_confidence_probs = torch.zeros(_REQUESTS, _STEPS)
        # A sampled draft: the cache of draft distributions exists (its contents are vLLM's sampler's business).
        self.draft_logits = torch.zeros(1)
        self.temperature = torch.tensor([1.0, 0.5])
        self.logits: list[torch.Tensor] = []

    def _sample_logits(
        self, logits: torch.Tensor, idx_map: torch.Tensor, sample_pos: torch.Tensor, step: int
    ) -> torch.Tensor:
        self.logits.append(logits.clone())
        return logits.argmax(dim=-1)


def _trained_block(
    draft: _Draft, hidden: torch.Tensor, anchor: int
) -> tuple[list[torch.Tensor], list[int], list[float]]:
    """One request's block as training defines the head, a position at a time.

    hidden: [steps, H]. Returns each position's logits, its argmax token, and the confidence head's probability.
    """
    mlp = draft.model.markov_hidden_mlp
    logits, tokens, confidence = [], [], []
    previous = anchor
    for step in range(_STEPS):
        embed = draft.markov_w1[previous]  # [rank]
        base = draft.head @ hidden[step]  # [V]
        if step == 0 and draft.model.markov_skip_first_slot:
            position = base
        else:
            biased = (
                embed
                if mlp is None
                else embed + mlp.out(torch.nn.functional.silu(mlp.state(hidden[step]) + mlp.token(embed)))
            )
            position = base + draft.markov_w2 @ biased
        # The confidence head reads the embedding itself, without the MLP's addition.
        confidence.append(torch.sigmoid(torch.cat([hidden[step], embed]) @ draft.confidence).item())
        previous = int(position.argmax())
        logits.append(position)
        tokens.append(previous)
    return logits, tokens, confidence


@torch.no_grad()
def test_the_chain_draws_each_position_as_the_head_was_trained() -> None:
    torch.manual_seed(0)
    for hidden_mlp, skip_first in ((True, True), (True, False), (False, True), (False, False)):
        draft = _Draft(hidden_mlp=hidden_mlp, skip_first=skip_first)
        anchors = torch.tensor([7, 19])
        speculator = _Speculator(draft, anchors)
        head_hidden = torch.randn(_REQUESTS * _STEPS + 4, _HIDDEN)
        sample_chain(speculator, _REQUESTS, head_hidden)
        by_request = head_hidden[speculator.sample_indices].view(_REQUESTS, _STEPS, _HIDDEN)
        for request in range(_REQUESTS):
            logits, tokens, confidence = _trained_block(draft, by_request[request], int(anchors[request]))
            assert speculator.draft_tokens[request].tolist() == tokens, (hidden_mlp, skip_first)
            for step in range(_STEPS):
                torch.testing.assert_close(speculator.logits[step][request], logits[step], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(
                speculator.draft_token_confidence_probs[request], torch.tensor(confidence), rtol=1e-5, atol=1e-6
            )
        # The MLP and the skipped first bias both move the draw: neither case is the stock chain in disguise.
        stock = by_request[:, 0] @ draft.head.T + draft.markov_w1[anchors] @ draft.markov_w2.T
        assert torch.allclose(speculator.logits[0], stock, atol=1e-5) == (not skip_first and not hidden_mlp)

    # A truncated draft: every position is drawn from, and so caches, its top-k logits cut to the nucleus of its
    # request's temperature; the rest is -inf. A top-p of 0.8 over 0.5, 0.25, 0.15, 0.1 keeps the first three.
    shaped = shape_draft_logits(torch.tensor([[0.5, 0.25, 0.15, 0.1]]).log(), torch.ones(1), top_k=0, top_p=0.8)
    assert torch.isfinite(shaped).tolist() == [[True, True, True, False]]
    draft = _Draft(hidden_mlp=True, skip_first=True)
    draft.model.draft_top_k, draft.model.draft_top_p = 5, 0.9
    untruncated, truncated = _Speculator(draft, torch.tensor([7, 19])), _Speculator(draft, torch.tensor([7, 19]))
    truncated.sample_indices = untruncated.sample_indices
    head_hidden = torch.randn(_REQUESTS * _STEPS + 4, _HIDDEN)
    untruncated.draft_logits = None  # an argmax draft is never truncated
    sample_chain(untruncated, _REQUESTS, head_hidden)
    sample_chain(truncated, _REQUESTS, head_hidden)
    assert torch.equal(untruncated.draft_tokens, truncated.draft_tokens)  # the argmax survives any truncation
    for full, cut in zip(untruncated.logits, truncated.logits, strict=True):
        expected = shape_draft_logits(full, truncated.temperature, top_k=5, top_p=0.9)
        assert torch.equal(cut, expected) and bool((torch.isfinite(cut).sum(-1) <= 5).all())


_TARGET = {
    "hidden_size": 64,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "vocab_size": 40,
    "num_hidden_layers": 12,
}
_DRAFT = {
    "architectures": [ARCHITECTURE],
    "model_type": "qwen3",
    "hidden_size": 64,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "vocab_size": 40,
    "block_size": 8,
    "dflash_config": {"mask_token_id": 37, "target_layer_ids": [1, 5, 9], "markov_hidden_mlp": 16},
}


def _safetensors(path: Path, names: list[str]) -> None:
    """A safetensors file whose header names one fp32 scalar per entry of ``names``."""
    header = {name: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]} for i, name in enumerate(names)}
    payload = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(payload)) + payload + bytes(4 * len(names)))


def _pair(
    root: Path,
    name: str,
    *,
    target: dict[str, Any] | None = None,
    draft: dict[str, Any] | None = None,
    tensors: tuple[str, ...] = ("fc.weight", "markov_head.markov_w1.weight"),
    added_tokens: int = 3,
) -> tuple[str, str]:
    """A target export (nested text config, 30 base tokens and ``added_tokens`` added ones) and a draft export."""
    target_dir, draft_dir = root / f"{name}-target", root / f"{name}-draft"
    target_dir.mkdir()
    draft_dir.mkdir()
    text = {**_TARGET, **(target or {})}
    (target_dir / "config.json").write_text(json.dumps({"model_type": "test_target", "text_config": text}))
    (target_dir / "vocab.json").write_text(json.dumps({f"t{i}": i for i in range(30)}))
    decoder = {str(30 + i): {"content": f"<a{i}>"} for i in range(added_tokens)}
    (target_dir / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": decoder}))
    config = {**_DRAFT, **(draft or {})}
    config["dflash_config"] = {**_DRAFT["dflash_config"], **(draft or {}).get("dflash_config", {})}
    (draft_dir / "config.json").write_text(json.dumps(config))
    _safetensors(draft_dir / "model.safetensors", list(tensors))
    return str(target_dir), str(draft_dir)


def test_a_draft_is_tied_to_its_target_by_shape_and_a_free_mask_token(tmp_path: Path) -> None:
    # Accepted: any target of the draft's shape, whatever checkpoint or chat template it is.
    target, draft = _pair(tmp_path, "same")
    check_draft_pair(target, draft)
    other_target, _ = _pair(tmp_path, "other", target={"num_hidden_layers": 14, "rope_theta": 10000})
    check_draft_pair(other_target, draft)
    # posttrain resolves the method as the engines' plugin has vLLM resolve it, with or without ``method``.
    assert effective_speculative_method({"model": draft}) == "dspark"
    assert carries_draft_weights({"model": draft})
    assert draft_vocabulary_tensors(draft) == []

    refusals: list[tuple[str, dict[str, Any], str]] = [
        ("hidden", {"target": {"hidden_size": 128}}, "hidden_size: draft 64, target 128"),
        ("heads", {"target": {"num_attention_heads": 16}}, "num_attention_heads: draft 8, target 16"),
        ("kv-heads", {"target": {"num_key_value_heads": 4}}, "num_key_value_heads: draft 2, target 4"),
        ("vocab", {"target": {"vocab_size": 48}}, "vocab_size: draft 40, target 48"),
        ("shallow", {"target": {"num_hidden_layers": 9}}, r"layers \[1, 5, 9\], the target has 9 layers"),
        ("loop", {"target": {"loop_v2_enabled": True}}, "loop checkpoint"),
        ("taken-mask", {"added_tokens": 8}, "mask_token_id 37 is a token of the target's tokenizer"),
        ("mask-outside", {"draft": {"dflash_config": {"mask_token_id": 40}}}, "outside the target's embedding table"),
    ]
    for name, changes, message in refusals:
        bad_target, bad_draft = _pair(tmp_path, name, **changes)
        with pytest.raises(ValueError, match=message) as error:
            check_draft_pair(bad_target, bad_draft)
        assert bad_target in str(error.value) and bad_draft in str(error.value), name

    # The service configuration applies the same check, and its own two refusals.
    speculative = {"method": "dspark", "model": draft, "num_speculative_tokens": 8}
    for load_format in ("auto", "dummy"):
        require_servable_draft(speculative, model_path=target, load_format=load_format, return_routed_experts=True)
    bad_target, _ = _pair(tmp_path, "service", target={"hidden_size": 128})
    with pytest.raises(ValueError, match="cannot run with target"):
        require_servable_draft(speculative, model_path=bad_target, load_format="auto", return_routed_experts=False)
    with pytest.raises(ValueError, match="records no routed experts for completion tokens"):
        require_servable_draft(
            {**speculative, "enable_adaptive_verification": True},
            model_path=target,
            load_format="auto",
            return_routed_experts=True,
        )
    # A draft with its own embedding and LM head keeps them only when it is built from its checkpoint.
    _, own = _pair(tmp_path, "own", tensors=("fc.weight", "embed_tokens.weight", "lm_head.weight"))
    assert draft_vocabulary_tensors(own) == ["embed_tokens.weight", "lm_head.weight"]
    require_servable_draft(
        {**speculative, "model": own}, model_path=target, load_format="auto", return_routed_experts=True
    )
    with pytest.raises(ValueError, match="a dummy-built draft shares the target's embedding and LM head"):
        require_servable_draft(
            {**speculative, "model": own}, model_path=target, load_format="dummy", return_routed_experts=True
        )


def _vllm_0_30() -> None:
    pytest.importorskip("vllm")
    if importlib.metadata.version("vllm") != VLLM_VERSION:
        pytest.skip(f"requires vllm=={VLLM_VERSION}")


def test_an_engine_serving_this_draft_runs_the_rank_exchange_unless_configured(tmp_path: Path) -> None:
    """The draft's workers install the exchange (``on``) when they build it; the service sets that mode on every
    node, or the one the shared ``runtime.engine_environment`` names, and ``off`` for an engine without the draft."""
    from cosmos_framework.posttrain.roles.rollout.serving import tp_ranks
    from cosmos_framework.posttrain.roles.rollout.serving.processes import rank_exchange_environment

    target, draft = _pair(tmp_path, "exchange")
    image = tmp_path / "test.sqsh"
    image.touch()
    arguments = ("--speculative-config", json.dumps({"method": "dspark", "model": draft}))
    runtime = RuntimeConfig(image=str(image), model_path=target, tensor_parallel_size=2, engine_arguments=arguments)
    for service in (runtime, replace(runtime, weight_updates=True)):
        assert rank_exchange_environment(service) == {tp_ranks.ENVIRONMENT: "on", "VLLM_USE_V2_MODEL_RUNNER": "1"}
    for mode in ("check", "observe", "off"):
        configured = replace(runtime, engine_environment={tp_ranks.ENVIRONMENT: mode})
        assert rank_exchange_environment(configured)[tp_ranks.ENVIRONMENT] == mode
    assert rank_exchange_environment(replace(runtime, tensor_parallel_size=1)) == {tp_ranks.ENVIRONMENT: "off"}
    with pytest.raises(ValueError, match="VLLM_USE_V2_MODEL_RUNNER"):
        replace(runtime, engine_environment={"VLLM_USE_V2_MODEL_RUNNER": "0"})

    # A stock DSpark model does not install the Conv draft's exchange.
    stock = ("-sc", json.dumps({"method": "dspark", "model": target}))
    with pytest.raises(ValueError, match="weight_updates"):
        runtime_topology(
            {"tensor_parallel_size": 2, "engine_arguments": stock, "engine_environment": {tp_ranks.ENVIRONMENT: "on"}}
        )


def test_added_tokens_in_tokenizer_json_count_beside_a_vocab_json(tmp_path: Path) -> None:
    """A tokenizer may keep its base vocabulary in vocab.json and its added tokens only in tokenizer.json."""
    (tmp_path / "vocab.json").write_text(json.dumps({f"t{i}": i for i in range(30)}))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 37, "content": "<mask>"}]}))
    assert target_token_ids(str(tmp_path)) == set(range(30)) | {37}


def test_vllm_reads_the_draft_as_a_qwen3_dspark_draft_and_builds_this_packages_class() -> None:
    _vllm_0_30()
    from vllm import ModelRegistry
    from vllm.config.speculative import SpeculativeConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv import hook, model

    hook.install()
    hook.install()  # once per process
    assert SpeculativeConfig.hf_config_override is hook.draft_config_override
    draft = SpeculativeConfig.hf_config_override(SimpleNamespace(architectures=[ARCHITECTURE], model_type="qwen3"))
    # This package's class is named first, so the registry builds it; the stock name keeps vLLM's DSpark rules.
    assert draft.architectures == [ARCHITECTURE, STOCK_ARCHITECTURE]
    stock = SpeculativeConfig.hf_config_override(
        SimpleNamespace(architectures=[STOCK_ARCHITECTURE], model_type="qwen3")
    )
    assert stock.architectures == [STOCK_ARCHITECTURE]
    assert ModelRegistry._try_load_model_cls(ARCHITECTURE) is model.Qwen3DSparkConvForCausalLM

    # Only this draft takes this package's chain; any other DSpark draft keeps vLLM's.
    stock_chain = DSparkSpeculator._sample_sequential
    model.install_chain()
    patched = DSparkSpeculator._sample_sequential
    try:
        assert patched is not stock_chain
        model.install_chain()
        assert DSparkSpeculator._sample_sequential is patched
        calls: list[str] = []
        other = SimpleNamespace(
            model=object(), _draft_topk=1, _sample_sequential_topk=lambda *args: calls.append("stock")
        )
        patched(other, 1, torch.zeros(1, 1))  # vLLM's own chain: with a top-k draft it takes its top-k path
        assert calls == ["stock"]
    finally:
        DSparkSpeculator._sample_sequential = stock_chain
        delattr(DSparkSpeculator, model._CHAIN_INSTALLED)


@torch.no_grad()
def test_a_load_writes_only_what_the_draft_owns() -> None:
    """``owned_weights`` leaves out the tensors of a module the draft shares with the target."""
    _vllm_0_30()
    from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv.model import Qwen3DSparkConvForCausalLM

    weights = [
        ("model.embed_tokens.weight", torch.zeros(3, 2)),
        ("model.fc.weight", torch.ones(2, 4)),
        ("lm_head.weight", torch.zeros(3, 2)),
        ("model.norm.weight", torch.ones(2)),
    ]
    for shared, owned in (
        (("embed_tokens", "lm_head"), ["model.fc.weight", "model.norm.weight"]),
        (("embed_tokens",), ["model.fc.weight", "lm_head.weight", "model.norm.weight"]),
        ((), [name for name, _ in weights]),
    ):
        draft = SimpleNamespace(shared_with_target=lambda shared=shared: shared)
        assert [name for name, _ in Qwen3DSparkConvForCausalLM.owned_weights(draft, iter(weights))] == owned


