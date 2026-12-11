# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The Generator runtime process: guardrails and vLLM-Omni diffusion served by Triton.

Run by ``GeneratorCommand``: python -m cosmos3_serving.generator.runtime

- ``server``: starts Triton and binds the models below.
- ``pipeline``: the ``Cosmos3`` model that the API calls for every request.
- ``diffusion``: the ``Cosmos3OmniDiffusion`` model, one vLLM-Omni engine per replica.
- ``guardrails``: prompt and output safety checks used by the pipeline.
- ``warmup``: requests that warm the pipeline before it reports ready.
"""
