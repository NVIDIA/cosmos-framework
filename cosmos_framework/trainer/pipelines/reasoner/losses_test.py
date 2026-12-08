# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from cosmos_framework.contracts.training import IGNORE_INDEX
from cosmos_framework.trainer.pipelines.reasoner.losses import (
    cross_entropy_loss,
    weighted_cross_entropy_loss,
)


def _packed_ce(logits, labels):
    """Local CE helper mirroring the shift+ignore logic used in training_step."""
    shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
    shift_labels = labels[:, 1:].contiguous().view(-1)
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE_INDEX)


@pytest.mark.L0
@pytest.mark.CPU
def test_packed_ce_basic():
    V = 50
    sum_T = 10
    logits = torch.randn(1, sum_T, V)
    labels = torch.randint(0, V, (1, sum_T))

    loss = _packed_ce(logits, labels)

    assert loss.ndim == 0
    assert not torch.isnan(loss)
    assert loss.item() > 0


@pytest.mark.L0
@pytest.mark.CPU
def test_packed_ce_boundary_ignored():
    V = 50
    sum_T = 10
    logits = torch.randn(1, sum_T, V)
    labels = torch.randint(0, V, (1, sum_T))

    labels[0, 5] = IGNORE_INDEX  # boundary token

    loss_with_boundary = _packed_ce(logits, labels)

    labels_no_ignore = labels.clone()
    labels_no_ignore[0, 5] = torch.randint(0, V, (1,)).item()
    loss_no_ignore = _packed_ce(logits, labels_no_ignore)

    assert not torch.isclose(loss_with_boundary, loss_no_ignore)


@pytest.mark.L0
@pytest.mark.CPU
def test_packed_ce_mostly_ignored_finite():
    """All but one label is IGNORE_INDEX; CE should be finite (not NaN, not Inf)."""
    V = 50
    sum_T = 5
    logits = torch.randn(1, sum_T, V)
    # After shift: shift_labels = labels[:, 1:] = [valid, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
    labels = torch.full((1, sum_T), IGNORE_INDEX, dtype=torch.long)
    labels[0, 0] = 42  # real label at pos 0 predicts pos 1 (valid after shift)
    labels[0, 1] = 7  # one non-ignored shifted label

    loss = _packed_ce(logits, labels)
    assert torch.isfinite(loss)


def _manual_weighted_ce(logits: torch.Tensor, labels: torch.Tensor, exponent: float) -> torch.Tensor:
    """Reference weighted CE formula for the non-distributed CPU tests."""
    batch_size = labels.shape[0]
    shifted_logits = logits[:, :-1].contiguous().view(-1, logits.size(-1))  # [B*(T-1),V]
    shifted_labels = labels[:, 1:].contiguous().view(-1)  # [B*(T-1)]
    per_token_loss = F.cross_entropy(
        shifted_logits.float(),  # [B*(T-1),V]
        shifted_labels,  # [B*(T-1)]
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view(batch_size, -1)  # [B,T-1]
    valid_mask = (shifted_labels.view(batch_size, -1) != IGNORE_INDEX).float()  # [B,T-1]
    valid_counts = valid_mask.sum(dim=1)  # [B]
    has_valid = (valid_counts > 0).float()  # [B]
    sample_losses = (per_token_loss * valid_mask).sum(dim=1) / valid_counts.clamp(min=1).pow(exponent)  # [B]
    normalizer = (valid_counts.pow(1 - exponent) * has_valid).sum().clamp(min=1)  # []
    return (sample_losses * has_valid).sum() / normalizer  # []


def _no_collectives_expected(*args, **kwargs) -> None:
    """Stand-in for a collective that the loss must not reach."""
    del args, kwargs
    raise AssertionError("loss issued a collective with no process group up")


# Both CE variants share one reduction contract, so the tests below run over both.
_CE_LOSSES = [
    pytest.param(functools.partial(weighted_cross_entropy_loss, exponent=0.5), id="weighted"),
    pytest.param(cross_entropy_loss, id="plain"),
]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
def test_weighted_ce_matches_reference_formula(exponent: float):
    torch.manual_seed(1234)
    vocab_size = 17
    logits = torch.randn(2, 6, vocab_size)  # [B,T,V]
    labels = torch.randint(0, vocab_size, (2, 6))  # [B,T]
    labels[0, 4:] = IGNORE_INDEX  # [B,T]

    actual = weighted_cross_entropy_loss(logits, labels, exponent=exponent)  # []
    expected = _manual_weighted_ce(logits, labels, exponent)  # []

    assert torch.allclose(actual, expected)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("loss_fn", _CE_LOSSES)
def test_ce_normalizes_locally_without_a_process_group(loss_fn, monkeypatch: pytest.MonkeyPatch):
    """A single-process run normalizes over its own batch and issues no collective."""
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "all_reduce", _no_collectives_expected)
    torch.manual_seed(4321)
    vocab_size = 17
    logits = torch.randn(2, 6, vocab_size)  # [B,T,V]
    labels = torch.randint(0, vocab_size, (2, 6))  # [B,T]

    loss = loss_fn(logits, labels)  # []

    assert torch.isfinite(loss)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("loss_fn", _CE_LOSSES)
def test_ce_reduces_the_normalizer_over_the_whole_world(loss_fn, monkeypatch: pytest.MonkeyPatch):
    """The loss is unchanged when the same batch is replicated across the world.

    Stands in for a multi-rank run without one: with ``n`` ranks holding identical
    batches the summed normalizer and the worker count both scale by ``n`` and cancel,
    so a missing reduction — or one over a subset of the world — moves the loss.
    """
    n_ranks = 4
    reduced_over: list[object] = []

    def fake_all_reduce(tensor: torch.Tensor, op=None, group=None) -> None:
        del op
        reduced_over.append(group)
        tensor.mul_(n_ranks)  # every rank contributed the same normalizer

    torch.manual_seed(4321)
    vocab_size = 17
    logits = torch.randn(2, 6, vocab_size)  # [B,T,V]
    labels = torch.randint(0, vocab_size, (2, 6))  # [B,T]

    with monkeypatch.context() as single_process:
        single_process.setattr(dist, "is_initialized", lambda: False)
        expected = loss_fn(logits, labels)  # []

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: n_ranks)
    replicated = loss_fn(logits, labels)  # []

    # No group passed is the default group, i.e. every rank.
    assert reduced_over == [None]
    assert torch.allclose(replicated, expected)
