# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Opt-in suffix-first speculation for served DSpark engines (vLLM 0.30.0 V2 model runner).

``GRPORolloutConfig.suffix_first_speculation`` sets ``ENVIRONMENT`` in each engine's environment; the
engine's worker extension (``serving.weight_extension``) then calls ``hook.install`` in every worker
process before the model runner is built. Without the variable nothing in this package is imported and
vLLM is untouched.
"""

ENVIRONMENT = "POSTTRAIN_SUFFIX_FIRST_SPECULATION"
# The proposal rule an enabled engine binds into its single-turn identity (``serving.identity``); change it
# whenever the drafts the index proposes for the same histories change.
RULE = "suffix-first-v2: 4-8-grams, own history and same-prompt rollouts, deterministic load plan"
