# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The speculative-decoding method a vLLM 0.30.0 engine runs for a speculative config.

vLLM infers an omitted ``method`` from the draft (``SpeculativeConfig.__post_init__``). Posttrain decides
from the same method which model runner a served engine needs and which checks a config must pass, so
every such decision reads `effective_speculative_method` instead of the configured ``method`` alone.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Speculators-format drafts (``speculators_model_type``) whose vLLM method differs from the type name
# (vLLM 0.30.0 ``SpeculatorsConfig.build_vllm_speculative_config``).
_SPECULATORS_METHODS = {"peagle": "eagle3", "dflash2": "dflash"}
# The architectures vLLM 0.30.0 runs as DSpark (``SpeculativeConfig.__post_init__``); a speculators-format
# DSpark draft is rebuilt as ``Qwen3DSparkModel`` (``speculators/algos.update_dspark``).
# ``Qwen3DSparkConvModel`` (a cosmos-specdec-train draft) is not vLLM's own: the engines' plugin has vLLM read it as
# ``Qwen3DSparkModel`` (``roles.rollout.serving.dspark_conv.hook``).
_DSPARK_ARCHITECTURES = frozenset(
    {"Qwen3DSparkModel", "Qwen3OmniDSparkModel", "Gemma4DSparkModel", "Qwen3DSparkConvModel"}
)
# vLLM 0.30.0 speculative methods whose proposer holds no draft weights (``SpeculativeConfig.__post_init__``).
# Any other method, including one a later vLLM adds, is treated as carrying draft weights.
WEIGHTLESS_SPECULATIVE_METHODS = frozenset({"ngram", "ngram_gpu", "suffix", "custom_class", "extract_hidden_states"})
# Explicit methods vLLM 0.30.0 never re-detects: the four it keeps as given, and the methods without draft
# weights, whose ``SpeculativeConfig.__post_init__`` branches skip detection.
_KEPT_METHODS = frozenset({"eagle", "eagle3", "dflash", "dspark", "[ngram]"}) | WEIGHTLESS_SPECULATIVE_METHODS


def _draft_config(draft: str) -> dict[str, Any]:
    """The draft checkpoint's ``config.json``, or {} when ``draft`` is not a local checkpoint directory."""
    path = Path(draft) / "config.json"
    if not path.is_file():
        return {}
    config = json.loads(path.read_text())
    return config if isinstance(config, dict) else {}


def normalize_speculative_config(speculative_config: Mapping[str, Any]) -> dict[str, Any]:
    """Match vLLM 0.30.0 EngineArgs.create_speculative_config: the last spelling of a key wins."""
    normalized = {key.replace("-", "_"): value for key, value in speculative_config.items()}
    value = normalized.get("enable_adaptive_verification", False)
    if not isinstance(value, bool):
        # Match SpeculativeConfig's bool parsing without importing Pydantic on the sim-side import path.
        from pydantic import TypeAdapter, ValidationError

        try:
            normalized["enable_adaptive_verification"] = TypeAdapter(bool).validate_python(value)
        except ValidationError:
            raise ValueError(
                f"speculative config enable_adaptive_verification must be a boolean, got {value!r}"
            ) from None
    return normalized


def uses_block_verification(speculative_config: Mapping[str, Any]) -> bool:
    """Whether a normalized recipe or service config requires the block verification patch."""
    return speculative_config.get("rejection_sample_method") == "block"


def effective_speculative_method(speculative_config: Mapping[str, Any]) -> str | None:
    """The method vLLM 0.30.0 runs for ``speculative_config``, or None without speculative decoding.

    vLLM keeps an explicit ``eagle``, ``eagle3``, ``dflash`` or ``dspark``, and a method without draft weights
    (``ngram``, ``suffix``, ...). Any other method with a draft ``model`` goes through the same detection as an
    omitted one, which vLLM turns into ``draft_model`` first: an explicit ``draft_model`` resolves exactly like an
    omitted method, and an explicit ``medusa``/``mlp_speculator``/``mtp`` is kept only when nothing is detected.
    Detection: ``ngram`` by model name (omitted method only); vLLM's draft-path name and architecture rules
    (``eagle-``, ``eagle3``, ``dflash``, ``dspark``; a speculators-format DSpark draft is rebuilt as
    ``Qwen3DSparkModel``); a speculators-format draft's ``speculators_model_type`` (falling back to
    ``speculators_config.algorithm``); vLLM's ``medusa``/``mlp_speculator``/MTP model types; finally
    ``draft_model``. The DSpark decision matches vLLM for local drafts; a draft that is not a local directory is
    judged by its name alone.
    """
    method = speculative_config.get("method")
    draft = speculative_config.get("model")
    if method and (str(method) in _KEPT_METHODS or not draft):
        return str(method)
    if not draft:
        return None
    draft = str(draft)
    if not method and draft in ("ngram", "[ngram]"):
        return "ngram"
    detected = _detect_draft_method(draft)
    if detected is not None:
        return detected
    return str(method) if method else "draft_model"


def _detect_draft_method(draft: str) -> str | None:
    """vLLM 0.30.0's detection chain for a draft model directory or name, or None when nothing matches."""
    config = _draft_config(draft)
    speculators = config.get("speculators_model_type")
    if not speculators and isinstance(config.get("speculators_config"), Mapping):
        speculators = config["speculators_config"].get("algorithm")
    architectures = set(config.get("architectures") or ())
    if speculators == "dspark":
        architectures.add("Qwen3DSparkModel")
    name = draft.lower()
    model_type = str(config.get("model_type") or "")
    if "eagle-" in name:
        return "eagle"
    if "eagle3" in name:
        return "eagle3"
    if "dflash" in name or "MuseGlimmerAssistantModel" in architectures:
        return "dflash"
    if (
        "dspark" in name
        or architectures & _DSPARK_ARCHITECTURES
        or ("DSparkDraftModel" in architectures and model_type == "qwen3")
    ):
        return "dspark"
    if speculators:
        return _SPECULATORS_METHODS.get(str(speculators), str(speculators))
    if model_type in ("medusa", "mlp_speculator"):
        return model_type
    if model_type == "mtp" or model_type.endswith("_mtp"):
        return "mtp"
    return None


def carries_draft_weights(speculative_config: Mapping[str, Any]) -> bool:
    """Whether the engine runs a speculative draft with its own weights, which a level-2 sleep discards."""
    method = effective_speculative_method(speculative_config)
    return method is not None and method not in WEIGHTLESS_SPECULATIVE_METHODS


def warn_block_verification(speculative_config: Mapping[str, Any], *, setting: str) -> None:
    """Explain the image requirement when an RL recipe opts into block verification."""
    if uses_block_verification(speculative_config):
        logger.warning(
            "%s: rejection_sample_method=block requires the patched vLLM 0.30.0 runtime. "
            "Check the image with patch_vllm --check --require-block-verification before launch.",
            setting,
        )
