# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The speculative method posttrain resolves is the one vLLM 0.30.0 infers when ``method`` is omitted."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.posttrain.config.speculative import carries_draft_weights, effective_speculative_method

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# The layout of a speculators-format DSpark drafter checkpoint: no ``model_type``, a training-only architecture
# that vLLM's speculators loader rebuilds as ``Qwen3DSparkModel``.
_SPECULATORS_DSPARK = {
    "architectures": ["DSparkDraftModel"],
    "speculators_model_type": "dspark",
    "speculators_config": {"algorithm": "dspark", "proposal_methods": [{"speculative_tokens": 7}]},
}


def _draft(tmp_path: Path, name: str, config: dict[str, Any] | None) -> str:
    directory = tmp_path / name
    directory.mkdir()
    if config is not None:
        (directory / "config.json").write_text(json.dumps(config))
    return str(directory)


@pytest.mark.parametrize(
    ("name", "config", "expected"),
    [
        pytest.param("drafter_init", _SPECULATORS_DSPARK, "dspark", id="speculators-model-type"),
        pytest.param(
            "drafter_init",
            {"speculators_config": {"algorithm": "dspark"}},
            "dspark",
            id="speculators-algorithm-fallback",
        ),
        pytest.param("drafter", {"speculators_model_type": "peagle"}, "eagle3", id="speculators-peagle"),
        pytest.param("drafter", {"speculators_model_type": "dflash2"}, "dflash", id="speculators-dflash2"),
        pytest.param("drafter", {"architectures": ["Qwen3DSparkModel"]}, "dspark", id="dspark-architecture"),
        pytest.param(
            "drafter",
            {"architectures": ["DSparkDraftModel"], "model_type": "qwen3"},
            "dspark",
            id="qwen3-dspark-draft-model",
        ),
        pytest.param(
            "drafter",
            {"architectures": ["DSparkDraftModel"], "model_type": "llama"},
            "draft_model",
            id="non-qwen3-dspark-draft-model",
        ),
        pytest.param("dspark_q3_block7", {"architectures": ["LlamaForCausalLM"]}, "dspark", id="dspark-in-path"),
        pytest.param("q3_eagle3_head", None, "eagle3", id="eagle3-in-path"),
        pytest.param("EAGLE-LLaMA3", None, "eagle", id="eagle-in-path"),
        pytest.param("dflash_q3", _SPECULATORS_DSPARK, "dflash", id="vllm-name-rules-come-first"),
        pytest.param("drafter", {"model_type": "medusa"}, "medusa", id="medusa"),
        pytest.param("drafter", {"model_type": "deepseek_mtp"}, "mtp", id="mtp-model-type"),
        pytest.param(
            "drafter", {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}, "draft_model", id="plain"
        ),
    ],
)
def test_an_omitted_method_is_inferred_from_the_draft_as_vllm_infers_it(
    tmp_path: Path, name: str, config: dict[str, Any] | None, expected: str
) -> None:
    draft = _draft(tmp_path, name, config)
    assert effective_speculative_method({"model": draft, "num_speculative_tokens": 7}) == expected


def test_an_explicit_method_wins_and_no_draft_means_no_inference(tmp_path: Path) -> None:
    draft = _draft(tmp_path, "drafter_init", _SPECULATORS_DSPARK)
    assert effective_speculative_method({"method": "ngram", "model": draft}) == "ngram"
    assert effective_speculative_method({"method": "mtp", "num_speculative_tokens": 1}) == "mtp"
    assert effective_speculative_method({"model": "ngram", "num_speculative_tokens": 3}) == "ngram"
    assert effective_speculative_method({"num_speculative_tokens": 3}) is None
    assert effective_speculative_method({}) is None
    # Not a local directory: vLLM's name rules alone.
    assert effective_speculative_method({"model": "org/dspark_qwen3_8b_block7"}) == "dspark"
    assert effective_speculative_method({"model": "org/plain-draft"}) == "draft_model"


@pytest.mark.parametrize(
    ("method", "config", "expected"),
    [
        pytest.param("draft_model", {"architectures": ["Qwen3DSparkModel"]}, "dspark", id="draft-model-dspark-arch"),
        pytest.param("draft_model", _SPECULATORS_DSPARK, "dspark", id="draft-model-speculators-dspark"),
        pytest.param("draft_model", {"model_type": "medusa"}, "medusa", id="draft-model-medusa"),
        pytest.param("draft_model", {"model_type": "qwen3"}, "draft_model", id="draft-model-plain"),
        pytest.param("mtp", {"architectures": ["Qwen3DSparkModel"]}, "dspark", id="mtp-redetected"),
        pytest.param("mtp", {"model_type": "deepseek_mtp"}, "mtp", id="mtp-kept"),
        pytest.param("eagle3", {"architectures": ["Qwen3DSparkModel"]}, "eagle3", id="eagle3-kept"),
        pytest.param("dspark", {"model_type": "medusa"}, "dspark", id="dspark-kept"),
        pytest.param("ngram", _SPECULATORS_DSPARK, "ngram", id="weightless-kept"),
    ],
)
def test_an_explicit_method_vllm_redetects_resolves_like_an_omitted_one(
    tmp_path: Path, method: str, config: dict[str, Any], expected: str
) -> None:
    """vLLM 0.30.0 keeps eagle/eagle3/dflash/dspark and weightless methods; any other method with a draft is re-detected."""
    draft = _draft(tmp_path, "drafter", config)
    assert effective_speculative_method({"method": method, "model": draft}) == expected


def test_an_explicit_draft_model_named_ngram_is_not_the_ngram_proposer() -> None:
    """vLLM maps ``model=ngram`` to the ngram proposer only when ``method`` is omitted."""
    assert effective_speculative_method({"method": "draft_model", "model": "ngram"}) == "draft_model"


@pytest.mark.parametrize(
    ("speculative", "expected"),
    [
        pytest.param({}, False, id="no-speculation"),
        pytest.param({"method": "ngram", "num_speculative_tokens": 3}, False, id="weightless"),
        pytest.param({"method": "dspark", "model": "/d"}, True, id="dspark"),
        pytest.param({"model": "/drafts/plain"}, True, id="inferred-draft-model"),
        pytest.param({"method": "mtp", "num_speculative_tokens": 1}, True, id="mtp-in-target"),
    ],
)
def test_draft_weights_are_carried_by_every_method_but_the_weightless_ones(
    speculative: dict[str, Any], expected: bool
) -> None:
    assert carries_draft_weights(speculative) is expected
