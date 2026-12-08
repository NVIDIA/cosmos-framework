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

"""Original sampling and local-termination tests from unified_mot.py."""

import torch

from cosmos_framework.inference.sampling.decoding_policy import _all_ranks_finished, _sample_next_token

# -----------------------------------------------------------------------------
# _sample_next_token
# -----------------------------------------------------------------------------


def test_sample_greedy_returns_argmax() -> None:
    logits = torch.tensor([[0.1, 5.0, -3.0, 2.0], [9.0, 0.0, 1.0, 0.5]])
    out = _sample_next_token(
        logits,
        do_sample=False,
        temperature=1.0,
        top_k=None,
        top_p=None,
    )
    assert out.shape == (2,)
    torch.testing.assert_close(out, torch.tensor([1, 0]))


def test_sample_top_k_then_argmax_keeps_top_token() -> None:
    # With do_sample but a degenerate distribution (one huge logit), the
    # multinomial draw should still land on the dominant token.
    logits = torch.tensor([[0.0, 0.0, 50.0, 0.0]])
    out = _sample_next_token(
        logits,
        do_sample=True,
        temperature=1.0,
        top_k=2,
        top_p=None,
    )
    assert out.item() == 2


def test_sample_top_p_keeps_at_least_one_token() -> None:
    # A very small top_p must still leave one selectable token (no all -inf).
    logits = torch.tensor([[0.0, 1.0, 2.0, 10.0]])
    out = _sample_next_token(
        logits,
        do_sample=True,
        temperature=1.0,
        top_k=None,
        top_p=0.01,
    )
    assert out.item() == 3


def test_sample_repetition_penalty_rescales_seen_logits() -> None:
    # CTRL/HF formula: positive seen logits are divided by the penalty,
    # negative seen logits are multiplied by it. Applied before argmax.
    logits = torch.tensor([[4.0, 3.0, -1.0, 0.0]])
    seen_mask = torch.tensor([[True, False, False, False]])
    # Without penalty, argmax is index 0.
    base = _sample_next_token(logits, do_sample=False, temperature=1.0, top_k=None, top_p=None)
    assert base.item() == 0
    # With a strong penalty on index 0, its logit (4.0/8.0=0.5) drops below
    # index 1 (3.0), shifting the greedy choice.
    penalized = _sample_next_token(
        logits.clone(),
        do_sample=False,
        temperature=1.0,
        top_k=None,
        top_p=None,
        repetition_penalty=8.0,
        seen_mask=seen_mask,
    )
    assert penalized.item() == 1


def test_sample_presence_penalty_shifts_seen_logits() -> None:
    # OpenAI semantics: subtract a constant from every output-seen logit.
    logits = torch.tensor([[2.0, 1.5, 0.0, 0.0]])
    output_seen_mask = torch.tensor([[True, False, False, False]])
    penalized = _sample_next_token(
        logits.clone(),
        do_sample=False,
        temperature=1.0,
        top_k=None,
        top_p=None,
        presence_penalty=1.0,
        output_seen_mask=output_seen_mask,
    )
    # index 0: 2.0 - 1.0 = 1.0 < index 1: 1.5 -> argmax flips to 1.
    assert penalized.item() == 1


def test_sample_generator_is_reproducible() -> None:
    logits = torch.randn(4, 32)
    gen_a = torch.Generator().manual_seed(1234)
    gen_b = torch.Generator().manual_seed(1234)
    out_a = _sample_next_token(logits, do_sample=True, temperature=1.0, top_k=None, top_p=None, generator=gen_a)
    out_b = _sample_next_token(logits, do_sample=True, temperature=1.0, top_k=None, top_p=None, generator=gen_b)
    torch.testing.assert_close(out_a, out_b)


# -----------------------------------------------------------------------------
# _all_ranks_finished (non-distributed branch)
# -----------------------------------------------------------------------------


def test_all_ranks_finished_local_all_true() -> None:
    assert _all_ranks_finished(torch.tensor([True, True, True])) is True


def test_all_ranks_finished_local_some_false() -> None:
    assert _all_ranks_finished(torch.tensor([True, False, True])) is False


# -----------------------------------------------------------------------------
# MLP padding mask
# -----------------------------------------------------------------------------
