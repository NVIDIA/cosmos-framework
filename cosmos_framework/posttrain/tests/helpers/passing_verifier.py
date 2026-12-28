# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A Harbor verifier double: it runs nothing in the environment and grades the trial 1."""

from __future__ import annotations

from harbor.models.verifier.result import VerifierResult
from harbor.verifier.verifier import Verifier


class PassingVerifier(Verifier):
    async def verify(self) -> VerifierResult:
        return VerifierResult(rewards={"reward": 1.0})
