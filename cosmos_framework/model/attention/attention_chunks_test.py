# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for attention chunk configuration validation."""

from unittest.mock import patch

import pytest

from cosmos_framework.model.attention.attention_chunks import validate_qwen3_vl_attention_chunk_budgets

pytestmark = [pytest.mark.L0]


@pytest.mark.CPU
def test_chunk_budget_rejects_flash4_ban_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "-cudnn,-natten,-flash2,-flash3")
    with pytest.raises(ValueError, match="requires attention chunking to be disabled"):
        validate_qwen3_vl_attention_chunk_budgets("qwen3_vl", "cosmos", vision_max_padded_tokens=1)


@pytest.mark.CPU
def test_chunk_budget_rejects_flash4_allow_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "flash4")
    with pytest.raises(ValueError, match="requires attention chunking to be disabled"):
        validate_qwen3_vl_attention_chunk_budgets("qwen3_vl", "cosmos", decoder_max_padded_tokens=1)


@pytest.mark.CPU
@pytest.mark.parametrize("budget", ["vision_max_padded_tokens", "decoder_max_padded_tokens"])
def test_chunk_budget_rejects_flash4_with_sdpa(monkeypatch: pytest.MonkeyPatch, budget: str) -> None:
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "flash4,sdpa")
    with pytest.raises(ValueError, match="requires attention chunking to be disabled"):
        validate_qwen3_vl_attention_chunk_budgets("qwen3_vl", "cosmos", **{budget: 1})


@pytest.mark.CPU
@pytest.mark.parametrize("backend_filter", ["-sdpa", "sdpa"])
def test_chunk_budget_ignores_sdpa_filter_without_warning(monkeypatch: pytest.MonkeyPatch, backend_filter: str) -> None:
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", backend_filter)
    with patch("cosmos_framework.model.attention.support.environment.log") as mock_log:
        validate_qwen3_vl_attention_chunk_budgets("qwen3_vl", "cosmos", vision_max_padded_tokens=1)
    mock_log.warning.assert_not_called()


@pytest.mark.CPU
def test_chunk_budget_allows_zero_budgets_with_flash4(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "flash4")
    validate_qwen3_vl_attention_chunk_budgets("qwen3_vl", "cosmos")
