# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The identity each engine reports at ``/v1/agent/identity`` and the proxy compares across engines.

Any engine may render a session's prompt and another may generate from it, so every engine must load the
same chat template, tokenizer and processor, not only the same model path and revision strings. The engine
computes content digests of what it actually loaded; the proxy refuses a pool whose ``STABLE_KEYS`` differ.
This module imports no vLLM at module level: the proxy imports it in any interpreter.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import socket
from pathlib import Path
from typing import Any

from cosmos_framework.posttrain.roles.rollout.serving import suffix_first
from cosmos_framework.posttrain.roles.rollout.serving.config import R3_OPTIMIZATIONS
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

# The render/generate contract of the patched scale-out server (``runtime/vllm-0.30.0.diff``).
# v4: a finished generation keeps its routed experts when a lagging stream merges outputs (``RequestOutput.add``),
# and the identity reports whether the engine returns them.
# v5: every choice carries ``weight_version_spans``, the weight version of the scheduler step that sampled each of its
# tokens (``serving/versions.py``).
EXTENSION = "agent-token-trace-v5"
# The fields that must be equal on every engine of one service.
STABLE_KEYS = (
    "model",
    "revision",
    "tokenizer",
    "tokenizer_revision",
    "dtype",
    "max_model_len",
    "logprobs_mode",
    "vllm_version",
    "transformers_version",
    "extension",
    "chat_template_sha256",
    "tokenizer_sha256",
    "processor_config_sha256",
    "return_routed_experts",
)
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)
_PROCESSOR_FILES = ("preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json")
SINGLE_TURN_ENGINE_KEY = "single_turn_engine_sha256"


def _single_turn_engine_hash(config: Any) -> str:
    """Bind the live numerical configuration after vLLM resolved the recipe and CLI overrides."""
    from vllm.config.utils import get_hash_factors, hash_factors, normalize_value

    from cosmos_framework.posttrain.roles.rollout.serving import tp_ranks
    from cosmos_framework.posttrain.utils.provenance import VLLM_NUMERICS_ENV_KEYS

    model = config.model_config
    # The service sets the engine's rank-exchange mode explicitly (``processes.run_node``).
    tp_rank_exchange = os.environ.get(tp_ranks.ENVIRONMENT) or "off"
    # HF records the local snapshot path on the model config and sometimes its nested text config.
    hf_config = json.loads(
        model.hf_config.to_json_string(use_diff=False),
        object_hook=lambda values: {key: value for key, value in values.items() if key != "_name_or_path"},
    )
    mm = model.multimodal_config
    # The full VllmConfig hash includes the model's installation path. Use the underlying
    # graph hashes, which omit rank-local ports, compiler caches, timings and live layer objects.
    graphs = {
        name: part.compute_hash()
        for name in (
            "attention_config",
            "cache_config",
            "compilation_config",
            "kernel_config",
            "parallel_config",
            "speculative_config",
        )
        if (part := getattr(config, name, None)) is not None
    }
    # The online quantization recipe (ignore list) beside ``quantization``; absent for an unquantized engine, so
    # the identity of BF16 engines is unchanged.
    recipe = getattr(model, "quantization_config", None)
    quantization_config = {} if recipe is None else {"quantization_config": repr(recipe)}
    return hash_factors(
        {
            **quantization_config,
            "graphs": graphs,
            "scheduler": get_hash_factors(config.scheduler_config, set()),
            "mamba": get_hash_factors(config.mamba_config, set()),
            "model": hf_config,
            "generation": model.try_get_generation_config() | model.override_generation_config,
            "use_model_sampling_defaults": model.generation_config != "vllm",
            "quantization": model.quantization,
            "enforce_eager": model.enforce_eager,
            "disable_cascade_attn": model.disable_cascade_attn,
            "use_fp64_gumbel": model.use_fp64_gumbel,
            "disable_custom_all_reduce": config.parallel_config.disable_custom_all_reduce,
            "kv_cache_memory_bytes": config.cache_config.kv_cache_memory_bytes,
            "gpu_memory_utilization": config.cache_config.gpu_memory_utilization,
            "enable_prefix_caching": config.cache_config.enable_prefix_caching,
            "media": None
            if mm is None
            else {
                "encoder": mm.compute_hash(),
                "limits": normalize_value(mm.limit_per_prompt),
                "processor_kwargs": mm.mm_processor_kwargs,
            },
            "numerics_environment": {key: os.getenv(key) for key in VLLM_NUMERICS_ENV_KEYS},
            # Suffix-first drafting changes the proposed tokens, and so the sampled sequence for a fixed seed,
            # outside vLLM's config; an engine without it keeps the factors it had before the option existed.
            **({"suffix_first": suffix_first.RULE} if os.environ.get(suffix_first.ENVIRONMENT) == "1" else {}),
            # The rank exchange replaces what ranks other than 0 sampled and drafted (``tp_ranks``); an engine
            # without it keeps the factors it had before the exchange existed.
            **({"tp_rank_exchange": tp_rank_exchange} if tp_rank_exchange != "off" else {}),
            # vLLM's speculative hash covers the draft's graph only; an engine without a draft keeps its factors.
            **(
                {"speculative_sampling": _speculative_sampling(config.speculative_config)}
                if getattr(config, "speculative_config", None) is not None
                else {}
            ),
        }
    )


def _speculative_sampling(speculative: Any) -> JsonObject:
    """What changes a speculative engine's sampled tokens and ``SpeculativeConfig.compute_hash`` leaves out (vLLM
    0.30.0 hashes only the draft's graph): the method, the drafted length, the draft's sampling, the verification and
    the posttrain draft's truncation (``dspark_conv``)."""
    from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv import (
        DRAFT_TOP_K_ENVIRONMENT,
        DRAFT_TOP_P_ENVIRONMENT,
    )

    fields = (
        "method",
        "num_speculative_tokens",
        "num_speculative_tokens_per_batch_size",
        "draft_sample_method",
        "rejection_sample_method",
        "enable_adaptive_verification",
    )
    return {
        **{name: getattr(speculative, name, None) for name in fields},
        "draft_truncation": {name: os.environ.get(name) for name in (DRAFT_TOP_K_ENVIRONMENT, DRAFT_TOP_P_ENVIRONMENT)},
    }


def _files_digest(directory: str, names: tuple[str, ...]) -> str:
    """Digest of the named files present in ``directory``, each by name and content."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"agent serving loads its tokenizer and processor from a local directory, not {directory!r}")
    contents = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names if (root / name).is_file()
    }
    return hashlib.sha256(json.dumps(contents, sort_keys=True).encode()).hexdigest()


def tokenizer_files_digest(directory: str) -> str:
    """Digest of the tokenizer files present in local model/tokenizer ``directory``."""
    return _files_digest(directory, _TOKENIZER_FILES)


def engine_identity(engine: Any, app_state: Any) -> JsonObject:
    """This engine's identity; called by the patched ``/v1/agent/identity`` route inside the vLLM server."""
    config = engine.vllm_config.model_config
    online_renderer = app_state.online_renderer
    # ``--chat-template`` (a family's own template) wins; otherwise the tokenizer's own template renders.
    template = online_renderer.chat_template
    if template is None:
        template = online_renderer.renderer.get_tokenizer().chat_template
    # Use the model the engine actually loaded, not the proxy's tokenizer or a served-model alias.
    model_fields: JsonObject = {}
    scheduler = getattr(engine.vllm_config, "scheduler_config", None)
    if scheduler is not None and type(getattr(scheduler, "max_num_seqs", None)) is int:
        model_fields["engine_max_num_seqs"] = scheduler.max_num_seqs
    if config.enable_return_routed_experts and any(key in os.environ for key in R3_OPTIMIZATIONS.values()):
        # The node resolved automatic defaults against the image it actually started.
        model_fields["r3_optimizations"] = {name: os.getenv(key) == "1" for name, key in R3_OPTIMIZATIONS.items()}
    return {
        **model_fields,
        "worker_id": os.environ.get("AGENT_WORKER_ID", socket.gethostname()),
        "model": config.model,
        "revision": config.revision,
        "tokenizer": config.tokenizer,
        "tokenizer_revision": config.tokenizer_revision,
        "dtype": str(config.dtype),
        "max_model_len": config.max_model_len,
        "logprobs_mode": config.logprobs_mode,
        "vllm_version": importlib.metadata.version("vllm"),
        "transformers_version": importlib.metadata.version("transformers"),
        "extension": EXTENSION,
        "chat_template_sha256": hashlib.sha256(json.dumps(template, sort_keys=True).encode()).hexdigest(),
        "tokenizer_sha256": tokenizer_files_digest(config.tokenizer),
        "processor_config_sha256": _files_digest(config.model, _PROCESSOR_FILES),
        **(
            {SINGLE_TURN_ENGINE_KEY: _single_turn_engine_hash(engine.vllm_config)}
            if os.environ.get("POSTTRAIN_SINGLE_TURN_PROMPTS") == "1"
            else {}
        ),
        "return_routed_experts": bool(config.enable_return_routed_experts),
    }
