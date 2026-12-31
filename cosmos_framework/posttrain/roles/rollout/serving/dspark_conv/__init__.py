# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""DSpark drafters on convolution layers (``Qwen3DSparkConvModel``) for the rollout's vLLM 0.30.0 engines.

`packages/cosmos-specdec-train` trains these drafters ("DSpec": DSpark's Markov and confidence heads on DFlash2's
convolution layers, with a hidden MLP in the Markov head) and exports them under the architecture name
``Qwen3DSparkConvModel``. Its own vLLM plugin (`cosmos_specdec_train/vllm_plugin/cosmos_specdec_vllm`) serves them on
vLLM 0.34, where a draft model declares its speculator. The rollout engines run vLLM 0.30.0, which has the parts
(``Qwen3DSparkModel``, ``DFlash2Qwen3DecoderLayer``, ``DSparkSpeculator``) but neither that declaration nor a place for
another DSpark architecture, so this package supplies both for 0.30.0 and nothing for any other version:

    hook.install     registers the draft class and has vLLM read the draft's config as a Qwen3 DSpark draft. Called from
                     the target model plugin's ``register``, the engines' one plugin entry point
    model            the draft class, loaded by vLLM's model registry in the engine workers; building it also has
                     DSpark's speculator draw this draft's blocks the way the draft was trained (``chain``)
    chain            the Markov chain over a block's positions, and the head's hidden MLP (torch only)
    preflight        what a target and a draft must agree on, read from the two checkpoints' files (no torch, no vLLM)

A draft is frozen: the weight sync never writes it. It shares the target's embedding and LM head unless its export
carries its own, and reads the target's hidden states after the layers its config names.
"""

# The architecture `cosmos_specdec_train.export` names in a draft's config.json.
ARCHITECTURE = "Qwen3DSparkConvModel"
# vLLM 0.30.0's own Qwen3 DSpark architecture, which this draft's classes extend.
STOCK_ARCHITECTURE = "Qwen3DSparkModel"
VLLM_VERSION = "0.30.0"
# Engine variables that truncate a sampled draft before each position is drawn: the number of largest logits kept
# and the probability mass of the nucleus within them (``chain.shape_draft_logits``). Unset: the draft as it is,
# which is what an untruncated target (agent RL: temperature only) is drafted for.
DRAFT_TOP_K_ENVIRONMENT = "POSTTRAIN_DRAFT_TOP_K"
DRAFT_TOP_P_ENVIRONMENT = "POSTTRAIN_DRAFT_TOP_P"
