# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import pytest

from cosmos_framework.tools.tokenizer.radar.cluster_score import backends
from cosmos_framework.tools.tokenizer.radar.cluster_score.backends import Backend

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_an_explicit_backend_is_honoured() -> None:
    assert backends.select_backend(Backend.LOCAL) is Backend.LOCAL
    assert (
        backends.select_backend(Backend.TRAINING_CLUSTER, {Backend.TRAINING_CLUSTER: lambda: 0})
        is Backend.TRAINING_CLUSTER
    )


def test_auto_uses_the_training_cluster_with_free_nodes_else_local() -> None:
    assert backends.select_backend(Backend.AUTO, {Backend.TRAINING_CLUSTER: lambda: 3}) is Backend.TRAINING_CLUSTER
    assert backends.select_backend(Backend.AUTO, {Backend.TRAINING_CLUSTER: lambda: 0}) is Backend.LOCAL
    assert (
        backends.select_backend(Backend.AUTO) is Backend.LOCAL
    )  # no capacity probe: auto does not guess a cluster is free


def test_free_node_output_parsing() -> None:
    assert backends.parse_free_nodes_output("7\n") == 7
    assert backends.parse_free_nodes_output("seven") == 0
    assert backends.parse_free_nodes_output("1 2") == 0
    assert backends.parse_free_nodes_output("") == 0
