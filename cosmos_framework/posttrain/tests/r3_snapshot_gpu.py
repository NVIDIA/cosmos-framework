# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One-GPU, offline R3 replay check at exact in-request weight changes.

Run with python -m cosmos_framework.posttrain.tests.r3_snapshot_gpu --output report.json.
Drive the actual EngineCore one step at a time to place both keep pauses at identical
accepted-token offsets. The model, inputs and changed router weights are generated locally.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_framework.posttrain.roles.rollout.serving.runtime.patch_vllm import apply_patch

_VOCAB, _HIDDEN, _EXPERTS = 128, 256, 8
_PROMPT = list(range(1, 74))
_START = 3
_CUTS = (8, 16)
_OUTPUTS = 24


def _initialize(model: Any) -> None:
    """Give each token a distinct basis vector and a greedy next token."""
    import torch

    with torch.inference_mode():
        body = model.model
        embedding = body.embed_tokens.weight  # [vocab, hidden]
        basis = torch.eye(_VOCAB, _HIDDEN, device=embedding.device, dtype=embedding.dtype)
        embedding[:_VOCAB].copy_(basis)
        model.lm_head.weight[:_VOCAB].copy_(basis.roll(1, dims=0) * 0.25)
        body.norm.weight.fill_(1)
        for layer in body.layers:
            layer.input_layernorm.weight.fill_(1)
            layer.post_attention_layernorm.weight.fill_(1)
        # The first gate sees a normalized basis vector, giving an independent
        # position-by-position oracle. The second layer still runs attention.
        body.layers[0].self_attn.o_proj.weight.zero_()


def _publish(model: Any, *, version: int) -> None:
    """Change the live MoE gates, including the layer used for the analytical check."""
    import torch

    with torch.inference_mode():
        for layer_id, layer in enumerate(model.model.layers):
            weight = layer.mlp.gate.weight  # [experts, hidden]
            token = torch.arange(_VOCAB, device=weight.device)
            expert = (token + 2 * version + layer_id) % _EXPERTS
            weight.zero_()
            weight[expert, token] = 0.125
            weight[(expert + 1) % _EXPERTS, token] = 0.0625


def _switch(engine: Any, version: int) -> None:
    core = engine.engine_core.engine_core
    pending = core.pause_scheduler(mode="keep", clear_cache=True)
    assert pending is None and core.is_scheduler_paused()
    engine.apply_model(partial(_publish, version=version))
    engine.set_weight_version(str(version))
    core.resume_scheduler()


def _trajectory(engine: Any, name: str, target_group: bool, skip_decode: bool) -> dict[str, Any]:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    core = engine.engine_core.engine_core
    scheduler = core.scheduler
    # Only switch strategies on an empty engine. Reuse the exact same model
    # and runner so independently initialized weights cannot affect the comparison.
    assert not engine.has_unfinished_requests() and not scheduler._re_block_ids
    scheduler._r3_target_group = target_group
    scheduler._r3_skip_decode = skip_decode
    _switch(engine, 1)
    params = SamplingParams(
        max_tokens=_OUTPUTS,
        temperature=0.0,
        ignore_eos=True,
        logprobs=0,
        detokenize=False,
        output_kind=RequestOutputKind.CUMULATIVE,
        routed_experts_prompt_start=_START,
    )
    request_id = engine.add_request(name, {"prompt_token_ids": _PROMPT}, params)
    count = 0
    while engine.has_unfinished_requests():
        batch = engine.step()
        if not batch:
            continue
        (item,) = batch
        (sample,) = item.outputs
        assert item.request_id == name and len(sample.token_ids) == count + 1
        count += 1
        if count in _CUTS:
            retained = scheduler.requests[request_id]
            assert retained.num_output_tokens == count
            _switch(engine, 2 + _CUTS.index(count))
            assert scheduler.requests[request_id] is retained and retained.num_computed_tokens == 0
            assert list(retained.output_token_ids) == list(sample.token_ids)
    assert count == _OUTPUTS and item.finished
    assert not scheduler._re_block_ids
    spans = sample.weight_version_spans
    assert spans == [
        {"start": start, "end": end, "weight_version": str(i)}
        for i, (start, end) in enumerate(zip((0, *_CUTS), (*_CUTS, _OUTPUTS), strict=True), 1)
    ]
    tokens = list(sample.token_ids)
    probabilities = [float(row[token].logprob) for row, token in zip(sample.logprobs, tokens, strict=True)]
    assert np.isfinite(probabilities).all()
    routes = sample.routed_experts  # [prompt + output - 1 - start, layers, top_k]
    inputs = np.asarray((_PROMPT + tokens[:-1])[_START:])
    positions = np.arange(_START, _START + len(inputs))
    # Prediction of output k consumes input position len(prompt) - 1 + k.
    versions = 1 + np.searchsorted(_CUTS, positions - (len(_PROMPT) - 1), side="right")
    first = (inputs + 2 * versions) % _EXPERTS
    oracle = np.stack([first, (first + 1) % _EXPERTS], axis=-1)
    assert routes.shape == (len(inputs), 2, 2)
    np.testing.assert_array_equal(np.sort(routes[:, 0], axis=-1), np.sort(oracle, axis=-1))
    return {"tokens": tokens, "logprobs": probabilities, "routes": routes.tolist(), "weight_version_spans": spans}


def verify(directory: Path) -> dict[str, Any]:
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_USE_V2_MODEL_RUNNER="1",
        HF_HUB_OFFLINE="1",
        POSTTRAIN_R3_TARGET_GROUP="0",
        POSTTRAIN_R3_SKIP_DECODE="0",
        POSTTRAIN_R3_NUMA="0",
    )
    apply_patch(check=True, require_r3_snapshot=True)
    from transformers import Qwen3MoeConfig
    from vllm import LLM

    Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=_VOCAB,
        hidden_size=_HIDDEN,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=_EXPERTS,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=_VOCAB - 1,
    ).save_pretrained(directory)
    llm = LLM(
        model=str(directory),
        seed=43,
        skip_tokenizer_init=True,
        load_format="dummy",
        dtype="bfloat16",
        moe_backend="triton",
        enforce_eager=True,
        async_scheduling=False,
        enable_return_routed_experts=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_model_len=160,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        kv_cache_memory_bytes=64 << 20,
    )
    engine = llm.llm_engine
    try:
        engine.apply_model(_initialize)
        baseline = _trajectory(engine, "baseline", False, False)
        comparisons = {}
        for name, target, skip in (("target", True, False), ("skip", False, True), ("both", True, True)):
            candidate = _trajectory(engine, name, target, skip)
            for field in ("tokens", "routes", "weight_version_spans"):
                np.testing.assert_array_equal(candidate[field], baseline[field], err_msg=f"{name} {field}")
            delta = float(np.max(np.abs(np.subtract(candidate["logprobs"], baseline["logprobs"]))))
            assert delta <= 1e-6, (name, delta)
            comparisons[name] = {"max_logprob_delta": delta, "checked_expert_ids": int(np.size(candidate["routes"]))}
        return {
            "prompt_tokens": len(_PROMPT),
            "routing_start": _START,
            "baseline": baseline,
            "comparisons": comparisons,
        }
    finally:
        engine.engine_core.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="r3-snapshot-") as directory:
        report = verify(Path(directory))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("R3_GPU_CHECK_PASSED", json.dumps(report["comparisons"]), flush=True)


if __name__ == "__main__":
    main()
