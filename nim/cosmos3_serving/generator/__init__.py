# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos3 Generator serving: two processes started by ``GeneratorCommand``.

- ``api``: the HTTP process. Validates ``POST /v1/infer`` requests, stages their
  media, and forwards one JSON request to the runtime over loopback Triton gRPC.
- ``runtime``: the Triton process. Runs guardrails and vLLM-Omni diffusion and
  returns encoded media.
- ``schemas``: the public request and response contract.
- ``media``: media decoding, validation, and encoding used by both processes.
"""
