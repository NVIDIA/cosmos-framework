# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Language NFT on GSM8K: native Qwen3-VL-8B-Instruct policy, one colocated TP4 vLLM replica.

This recipe for ``entrypoints.language_nft`` checks both trainer backends on one 4-GPU node.
The qualification runs it once per backend
(``rl.trainer_backend=posttrain`` / ``framework``) and once more through a checkpoint -> fresh
process -> ``rl.resume=auto`` continuation.

Data. Language NFT requires ``rl.data.factory`` (an immutable map-style source exposing
``cursor_fingerprint()``), so the GSM8K prompts come from a local JSONL through
:class:`StatelessJsonlRows` below (``roles.env.dataset.JsonlRows`` plus the empty cursor-state hook pair
the custom prompt-source contract requires). The rows must already carry the ``gsm8k_items`` conversation of
``configs/grpo_qwen3b_gsm8k.py`` in the ``question`` column (``items_fn`` is not applied on top of a
factory here) and the gold solution in ``answer``; the built-in ``gsm8k`` verifier returns exactly 0 or
1, which is the binary outcome the NFT objective requires. The JSONL location is an operator-owned
environment variable (``TRAIN_JSONL``). The policy/rollout
artifact may be redirected to a local snapshot with ``LANGUAGE_NFT_MODEL`` (default: the hub id).

Sampling is pinned to the full-support T=1 profile the config validates (``top_p=1``, ``top_k=-1``,
``repetition_penalty=1``) and the whole batch is one optimizer mini-batch (``mini_batch_per_replica``
is a fixed NFT field). GSM8K at this model size yields many all-correct groups, so the dynamic-sampling
refill budget is raised above the GRPO default; exhausting it still raises instead of training on a
tied batch.

Run from the repository root with Transformer Engine and its PyTorch bindings installed.
For Slurm, set ``LAUNCH_CONFIG`` to your JSON file with ``account``, ``partition``, ``container_image``,
``container_mounts`` and ``output_root``. Inspect the script before removing ``--dry-run`` to submit.

.. code-block:: bash

    export TRAIN_JSONL=/path/to/gsm8k_train_items.jsonl
    export LANGUAGE_NFT_MODEL=/path/to/Qwen3-VL-8B-Instruct   # optional local snapshot
    PYTHONPATH=. python -m cosmos_framework.posttrain.entrypoints.language_nft \
        --config cosmos_framework/posttrain/configs/language_nft_qwen3vl_gsm8k.py --validate-manifest

    # one node x 4 GPUs, Ray colocated (policy (1,4) + rollout TP4), e.g. through the Slurm launcher
    python3 cosmos_framework/posttrain/utils/launch_multinode.py \
        --launch-config "$LAUNCH_CONFIG" --dry-run \
        --nodes 1 --gpus-per-node 4 --env TRAIN_JSONL="$TRAIN_JSONL" \
        --env LANGUAGE_NFT_MODEL="${LANGUAGE_NFT_MODEL:-Qwen/Qwen3-VL-8B-Instruct}" \
        --run "python -m cosmos_framework.posttrain.entrypoints.language_nft \
               --config cosmos_framework/posttrain/configs/language_nft_qwen3vl_gsm8k.py" \
        -- rl.trainer_backend=framework
"""

from __future__ import annotations

from typing import Any

from cosmos_framework.posttrain.config.config_language_nft import PosttrainLanguageNFTConfig
from cosmos_framework.posttrain.config.config_language_nft import make_config as _make_root_config
from cosmos_framework.posttrain.config.model import (
    NativePolicyBuildSpec,
    NativePolicyParallelismConfig,
    Qwen3VLModelConfig,
)
from cosmos_framework.posttrain.config.rl import DatasetConfig, OptimizerConfig
from cosmos_framework.posttrain.roles.env.dataset import JsonlRows

_NATIVE_QWEN3_VL_BUILDER = "cosmos_framework.posttrain.model.qwen3_vl.build_qwen3_vl_native_policy"
# One artifact identity for the native policy builder, the tokenizer and the vLLM rollout engine.
_MODEL_ID = "${oc.env:LANGUAGE_NFT_MODEL,Qwen/Qwen3-VL-8B-Instruct}"
_TRAIN_JSONL = "${oc.env:TRAIN_JSONL}"


class StatelessJsonlRows(JsonlRows):
    """`JsonlRows` plus the empty cursor-state hook pair the custom prompt-source contract requires.

    `roles.env.dataset._ColumnMapped` refuses a custom prompt factory (`rl.data.factory`) at data
    setup unless the source declares BOTH `cursor_state_dict`/`load_cursor_state_dict` beside its
    `cursor_fingerprint()`; an empty state is the valid declaration for a stateless source. The rows
    of a local file carry no per-item randomness, so the state is `{}` and a non-empty restored state
    is a wiring error rather than something to apply.
    """

    def cursor_state_dict(self) -> dict[str, Any]:
        return {}

    def load_cursor_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            raise ValueError(f"StatelessJsonlRows carries no cursor state, got {sorted(state)!r}")


# Local map-style source with a content-bound cursor fingerprint (required by LanguageNFTConfig).
_JSONL_ROWS_FACTORY = "cosmos_framework.posttrain.configs.language_nft_qwen3vl_gsm8k.StatelessJsonlRows"
# The JSONL column holding the gsm8k_items conversation; see configs/grpo_qwen3b_gsm8k.py.
_PROMPT_COLUMN = "question"
_RESPONSE_COLUMN = "answer"


def build_config() -> PosttrainLanguageNFTConfig:
    """Build the one-node native Qwen3-VL-8B language-NFT GSM8K run."""
    cfg = _make_root_config()
    cfg.job.project = "cosmos_reason2"
    cfg.job.group = "posttrain_language_nft"
    # Stable identity: resume=auto finds the previous attempt of this name under the same output root.
    cfg.job.name = "qwen3vl8b_gsm8k_nft"

    # The inherited Cosmos3 root composes its
    # generative model/EMA/tokenizer groups below ``model.config``; this recipe replaces that tree
    # with a NativePolicyBuildSpec, so those groups must not merge into the spec.
    model_owned_default_groups = {"model", "ema", "tokenizer"}
    cfg.defaults = [
        entry
        for entry in cfg.defaults
        if not (isinstance(entry, dict) and model_owned_default_groups.intersection(entry))
    ]
    cfg.model_backend = "native"
    cfg.model = NativePolicyBuildSpec(
        builder=_NATIVE_QWEN3_VL_BUILDER,
        model_id=_MODEL_ID,
        model_config=Qwen3VLModelConfig(
            # Identity has one source: NativePolicyBuildSpec.model_id (injected by the builder).
            name_or_path="",
            checkpoint_path="",
            dtype="bfloat16",
            attn_impl="eager",
            activation_checkpointing="full",
            fsdp_reduce_dtype="float32",
        ),
        parallelism=NativePolicyParallelismConfig(dp_replicate=1, dp_shard=-1),
        requires_collated_policy_forward=True,
    )

    # --- topology: one Ray replica, policy (1, 4) sharing the 4 GPUs with one TP4 vLLM engine ---
    cfg.grid.backend = "ray"
    cfg.grid.num_replicas = 1  # language NFT requires exactly one rollout/data replica
    cfg.grid.ranks = 4

    # --- rollout: the full-support T=1 behavior distribution the NFT config validates ---
    cfg.rollout.name_or_path = _MODEL_ID
    cfg.rollout.tensor_parallel_size = 4
    cfg.rollout.gpu_memory_utilization = 0.30
    cfg.rollout.max_model_len = 4096
    cfg.rollout.max_tokens = 1024
    cfg.rollout.temperature = 1.0
    cfg.rollout.top_p = 1.0
    cfg.rollout.top_k = -1
    cfg.rollout.repetition_penalty = 1.0
    cfg.rollout.seed = 42

    # --- lifecycle: a short qualification schedule; checkpoints are sharded DCP ---
    cfg.rl.max_steps = 6
    cfg.rl.save_every = 3
    cfg.rl.checkpoint_format = "dcp"
    cfg.rl.optimizer = OptimizerConfig(
        # For bf16 native parameters, fusedadam keeps fp32 master weights and moments.
        name="fusedadam",
        impl="",
        lr=1e-6,
        weight_decay=0.01,
        betas=[0.9, 0.95],
        eps=1e-6,
        grad_clip_norm=1.0,
        # No warmup: a six-step qualification run must apply a non-zero learning rate from step 1.
        warmup_steps=0,
        train_keys=[],
    )

    # --- NFT batch: K=16 candidates per prompt, 2 prompts per step, one optimizer mini-batch ---
    # Only mixed (0/1) groups train. Qwen3-VL-8B solves GSM8K at roughly 0.985 per sample (measured:
    # 4 mixed groups out of 36 at K=8, which exhausted an 8-round refill budget at step 2), so the group
    # is widened to K=16 (P[mixed] ~ 1 - 0.985^16 ~ 0.21 against ~0.11 at K=8) and the refill budget is
    # raised well above GRPO's default of 4 rounds. Exhaustion still raises instead of training a tied batch.
    cfg.rl.group_size = 16
    cfg.rl.batch_per_replica = 32
    cfg.rl.micro_batch_per_replica = 8
    cfg.rl.temperature = 1.0
    cfg.rl.dynamic_sampling_max_extra_rollouts = 24

    cfg.rl.reward = "gsm8k"
    cfg.rl.data = DatasetConfig(
        factory=_JSONL_ROWS_FACTORY,
        factory_kwargs={"path": _TRAIN_JSONL},
        prompt_column=_PROMPT_COLUMN,
        response_column=_RESPONSE_COLUMN,
        shuffle=False,
        cursor_resume="strict",
    )
    return cfg


def make_config() -> PosttrainLanguageNFTConfig:
    """Return the config consumed by ``entrypoints.language_nft --config``."""
    return build_config()
