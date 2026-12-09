# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Packing guards preserve existing padded training and validation entrypoints."""

from types import MethodType, SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

from cosmos_framework.runtime.manifests.reasoner import (
    _set_moe_token_mask,
    initialize_reasoner_window_policy,
)
from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor
from cosmos_framework.trainer.pipelines.reasoner.losses import cross_entropy_loss
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class PaddedDecoder(nn.Module):
    embedding: nn.Embedding

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        assert input_ids.shape == attention_mask.shape
        return self.embedding(input_ids)


@pytest.mark.parametrize("explicit_padded_flag", [False, True])
@pytest.mark.parametrize("phase", ["training", "validation"])
def test_padded_steps_without_loader_cp_metadata_reach_forward(explicit_padded_flag: bool, phase: str) -> None:
    # Exercise the actual CP1 step and loss on CPU. CP2/CP4 preflight behavior
    # is checked separately; their full steps require a replicating CP loader.
    model: Any = ReasonerPipeline.__new__(ReasonerPipeline)
    nn.Module.__init__(model)
    model._set_moe_token_mask = MethodType(_set_moe_token_mask, model)
    executor: Any = ReasonerExecutor.__new__(ReasonerExecutor)
    model.parallel_dims = SimpleNamespace(cp_size=1, cp_enabled=False)
    model.hf_config = SimpleNamespace(model_type="qwen3_vl")
    model.config = SimpleNamespace(policy=SimpleNamespace(use_weighted_ce=False, enable_fused_weighted_ce=False))
    executor.pipeline, executor.config = model, model.config
    model.model = PaddedDecoder()
    executor._loss_fn = cross_entropy_loss
    model._window_normalize_weighted_ce = False
    executor._weighted_ce_window_plan = None
    batch: dict[str, Any] = {
        "input_ids": torch.tensor([[1, 2, 3, 0], [2, 3, 4, 5]]),
        "labels": torch.tensor([[-100, 2, 3, -100], [-100, 3, 4, 5]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
    }
    if explicit_padded_flag:
        batch["true_packing"] = False
    expected = cross_entropy_loss(model.model(**batch), batch["labels"])
    step = executor.training_step if phase == "training" else executor.validation_step
    output, loss = step(batch, iteration=0)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(output["loss"], expected)
    if phase == "validation":
        assert output["val_n_valid_tokens"].item() == 5


@pytest.mark.parametrize("model_cp", [1, 2, 4])
@pytest.mark.parametrize("explicit_padded_flag", [False, True])
def test_padded_packing_preflight_requires_no_loader_cp_metadata(model_cp: int, explicit_padded_flag: bool) -> None:
    model = cast(ReasonerPipeline, SimpleNamespace(parallel_dims=SimpleNamespace(cp_size=model_cp)))
    batch: dict[str, Any] = {"input_ids": torch.tensor([[1, 2, 3]])}
    if explicit_padded_flag:
        batch["true_packing"] = False
    original = batch.copy()
    ReasonerPipeline._prepare_true_packing(model, batch)
    assert batch.keys() == original.keys()
    assert all(batch[key] is value for key, value in original.items())


@pytest.mark.parametrize("model_cp,loader_cp", [(1, 4), (4, 1), (2, 4)])
def test_packed_steps_still_reject_loader_model_cp_mismatch(model_cp: int, loader_cp: int) -> None:
    model = cast(ReasonerPipeline, SimpleNamespace(parallel_dims=SimpleNamespace(cp_size=model_cp)))
    with pytest.raises(ValueError, match=f"Loader CP={loader_cp} must match model CP={model_cp}"):
        ReasonerPipeline._prepare_true_packing(model, {"true_packing": True, "context_parallel_size": loader_cp})


@pytest.mark.parametrize("sound_und", [False, True])
@pytest.mark.parametrize("cp", [1, 2, 4])
def test_packed_moe_ordinary_ce_allows_cp1(sound_und: bool, cp: int) -> None:
    model = cast(
        ReasonerPipeline,
        SimpleNamespace(
            parallel_dims=SimpleNamespace(cp_size=cp),
            hf_config=SimpleNamespace(model_type="qwen3_vl_moe"),
            config=SimpleNamespace(
                sound_und=sound_und,
                policy=SimpleNamespace(
                    enable_fused_weighted_ce=False, attn_implementation="cosmos", use_weighted_ce=False
                ),
            ),
        ),
    )
    ordinary_ce_allowed = cp == 1 or sound_und
    expected = "CPU-precomputed position_ids" if ordinary_ce_allowed else "requires fused weighted CE"
    error = RuntimeError if ordinary_ce_allowed else ValueError
    with pytest.raises(error, match=expected):
        ReasonerPipeline._prepare_true_packing(model, {"true_packing": True, "context_parallel_size": cp})


def _packed_pipeline(
    model_type: str, cp: int, *, attn_implementation: str = "cosmos", use_weighted_ce: bool = False
) -> ReasonerPipeline:
    return cast(
        ReasonerPipeline,
        SimpleNamespace(
            parallel_dims=SimpleNamespace(cp_size=cp),
            hf_config=SimpleNamespace(model_type=model_type),
            config=SimpleNamespace(
                sound_und=False,
                policy=SimpleNamespace(
                    enable_fused_weighted_ce=False,
                    attn_implementation=attn_implementation,
                    use_weighted_ce=use_weighted_ce,
                    normalize_weighted_ce_over_accumulation_window=use_weighted_ce,
                ),
            ),
            _window_normalize_weighted_ce=False,
        ),
    )




def test_packed_qwen3_vl_still_requires_cosmos_attention() -> None:
    model = _packed_pipeline("qwen3_vl", 1, attn_implementation="flash_attention_2")
    with pytest.raises(NotImplementedError, match="policy.attn_implementation='cosmos'"):
        ReasonerPipeline._prepare_true_packing(model, {"true_packing": True, "context_parallel_size": 1})


@pytest.mark.parametrize(
    "model_type,expected",
    [
        ("qwen3_vl", True),
        ("qwen3_vl_moe", True),
        ("qwen3_5", True),
        ("nemotron_siglip2", False),
    ],
)
@pytest.mark.parametrize("use_weighted_ce,normalize_window", [(True, True), (True, False), (False, True)])
def test_window_normalized_weighted_ce_covers_true_packing_families(
    model_type: str, expected: bool, use_weighted_ce: bool, normalize_window: bool
) -> None:
    model: Any = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))
    config: Any = SimpleNamespace(
        policy=SimpleNamespace(
            use_weighted_ce=use_weighted_ce, normalize_weighted_ce_over_accumulation_window=normalize_window
        )
    )
    initialize_reasoner_window_policy(model, config)
    assert model._window_normalize_weighted_ce is (expected and use_weighted_ce and normalize_window)


