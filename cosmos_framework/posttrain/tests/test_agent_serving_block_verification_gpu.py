# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check the target distribution across retries, masked vocabularies and invalid drafts."""

import math

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


def _fair_pairs(trials: int, steps: int, margin: float) -> torch.Tensor:
    """Return counts of the four possible first pairs in binary order."""
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    requests = torch.arange(trials, device="cuda", dtype=torch.int32)
    seeds = requests.long() + 4_200_000
    temperature = torch.ones(trials, device="cuda")
    width = steps + 1
    offsets = torch.arange(trials + 1, device="cuda", dtype=torch.int32) * width
    local = torch.arange(width, device="cuda", dtype=torch.int32).repeat(trials)
    target = torch.zeros((trials * width, 2), device="cuda")
    draft = torch.tensor([margin, 0.0], device="cuda").expand(trials, 2)
    cache = torch.empty((trials, steps, 2), device="cuda")
    history = torch.zeros((trials, width), device="cuda", dtype=torch.int64)

    def draw(start: int) -> tuple[torch.Tensor, torch.Tensor]:
        # dSpark samples each column separately and caches its logits for verification.
        for step in range(steps):
            history[:, step + 1] = gumbel_sample(
                draft,
                requests,
                temperature,
                seeds,
                torch.full_like(seeds, start + step),
                apply_temperature=True,
                is_drafting=True,
                logits_cache=cache,
                logits_cache_col=torch.tensor(step, device="cuda"),
            )
        return rejection_sample(
            target_logits=target,
            draft_logits=cache,
            draft_sampled=history.flatten(),
            cu_num_logits=offsets,
            pos=local.long() + start,
            idx_mapping=requests,
            expanded_idx_mapping=requests.repeat_interleave(width),
            expanded_local_pos=local,
            temperature=temperature,
            seed=seeds,
            num_speculative_steps=steps,
            use_block_verification=True,
        )

    first, counts = draw(37)
    assert (counts == 1).any() and (counts > 1).any()
    history[:, 0] = first[:, 0]
    retry, _ = draw(38)
    # Only requests emitting one token use the retry for their second token.
    second = torch.where(counts == 1, retry[:, 0], first[:, 1])
    return torch.bincount((2 * first[:, 0] + second).long(), minlength=4)


def test_block_verification_fair_pairs() -> None:
    """Catch both verifier and probabilistic proposal reuse with a known joint distribution."""
    pytest.importorskip("vllm")
    trials = 65_536
    expected = trials / 4
    # Fixed seeds and a six-sigma tolerance keep the test insensitive to harmless noise.
    tolerance = 6 * math.sqrt(expected * 0.75)
    failures = {}
    for steps, margin in ((2, 100.0), (8, math.log(4.0))):
        pairs = _fair_pairs(trials, steps, margin)
        if len(pairs) != 4 or (pairs - expected).abs().max() > tolerance:
            failures[steps] = pairs.tolist()
    assert not failures, failures


def _verify(
    target: torch.Tensor, draft: torch.Tensor, ids: list[int], position: int, *, block: bool, fp64: bool = False
) -> torch.Tensor:
    """Verify one draft block and check the processed target logprob of every emitted token."""
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    width = len(ids) + 1
    local = torch.arange(width, device="cuda", dtype=torch.int32)
    sampled, counts = rejection_sample(
        target_logits=target,
        draft_logits=draft.unsqueeze(0),
        draft_sampled=torch.tensor([0, *ids], device="cuda", dtype=torch.int32),
        cu_num_logits=torch.tensor([0, width], device="cuda", dtype=torch.int32),
        pos=local.long() + position,
        idx_mapping=torch.zeros(1, device="cuda", dtype=torch.int32),
        expanded_idx_mapping=torch.zeros_like(local),
        expanded_local_pos=local,
        temperature=torch.ones(1, device="cuda"),
        seed=torch.tensor([42], device="cuda"),
        num_speculative_steps=draft.shape[0],
        use_block_verification=block,
        use_fp64=fp64,
    )
    tokens = sampled[0, : int(counts[0])].long()
    assert torch.isfinite(target.log_softmax(-1)[local[: len(tokens)], tokens]).all(), tokens
    return tokens


def test_shortened_block_accepts_prefix_and_inserts_bonus() -> None:
    """Exercise the last-row lookahead under compute-sanitizer with a shortened verification budget."""
    pytest.importorskip("vllm")
    # The draft cache holds five steps but the runner verifies only three, followed by a bonus row.
    ids = [17, 1397, 2580]
    target = torch.full((4, 3072), -torch.inf, device="cuda")
    target[torch.arange(4, device="cuda"), [*ids, 73]] = 0
    draft = torch.full((5, 3072), -torch.inf, device="cuda")
    draft[:3] = target[:3]
    assert _verify(target, draft, ids, 37, block=True).tolist() == [*ids, 73]


def test_block_verification_keeps_certain_prefix() -> None:
    """Adding 1 before subtracting the prefix ratio rounds a tiny residual up and rejects a certain token."""
    pytest.importorskip("vllm")
    target = torch.full((3, 3072), -torch.inf, device="cuda")
    target[:, 1397] = 0
    draft = target[:2].clone()
    target[1, 2580] = -16.4
    draft[1, 19] = -20
    # Seed 42 at position 23384 gives u = 0.999982. The second proposal has zero target probability.
    assert _verify(target, draft, [1397, 19], 23384, block=True).tolist() == [1397, 2580]


@pytest.mark.parametrize("block", [False, True])
def test_invalid_draft_is_rejected(block: bool) -> None:
    """An invalid log ratio must never turn into acceptance, even with a partially padded NaN tile."""
    pytest.importorskip("vllm")
    target = torch.full((2, 9000), -torch.inf, device="cuda")
    target[:, 1397] = 0
    draft = target[:1].clone()
    for start in (0, 8192):
        draft[:, start:] = torch.nan
        assert _verify(target, draft, [1397], 19, block=block).tolist() == [1397]
        draft = target[:1].clone()


def test_all_nan_target_keeps_emitted_ids_in_range() -> None:
    """Invalid targets have no distribution. Padded argmax reductions must still produce safe indices."""
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    # 3 stats tiles and 20 resampling tiles, padded to 4 and 32 respectively.
    vocab = 20_000
    requests = torch.arange(2, dtype=torch.int32, device="cuda")
    local = requests.repeat(2)
    for block in (False, True):
        sampled, counts = rejection_sample(
            target_logits=torch.full((4, vocab), torch.nan, device="cuda"),
            draft_logits=torch.zeros((2, 1, vocab), device="cuda"),
            draft_sampled=torch.tensor([0, 7, 0, 19], dtype=torch.int32, device="cuda"),
            cu_num_logits=torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda"),
            pos=local.long() + 37,
            idx_mapping=requests,
            expanded_idx_mapping=requests.repeat_interleave(2),
            expanded_local_pos=local,
            temperature=torch.tensor([0.0, 1.0], device="cuda"),
            seed=requests.long() + 42,
            num_speculative_steps=1,
            use_block_verification=block,
        )
        assert ((counts >= 1) & (counts <= 2)).all()
        emitted = sampled[requests[None, :] < counts[:, None]]
        assert ((emitted >= 0) & (emitted < vocab)).all()


@pytest.mark.parametrize("block", [False, True])
def test_empty_residual_recovers_target_across_vocab_blocks(block: bool) -> None:
    """Fallback is global. An empty tile cannot override another tile's valid residual."""
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    target = torch.full((2, 3072), -torch.inf, device="cuda")
    target[:, [1397, 2580]] = 0
    # A constant shift leaves the distribution unchanged, but FP32 rounds both draft logprobs
    # slightly above the target's. These positions give u > 0.999999 with seed 42 and force rejection.
    draft = target[:1] + 64
    for fp64 in (False, True):
        for position in (1519860, 1568631, 5698476, 7082366):
            expected = gumbel_sample(
                target[:1],
                torch.zeros(1, device="cuda", dtype=torch.int32),
                torch.ones(1, device="cuda"),
                torch.tensor([42], device="cuda"),
                torch.tensor([position], device="cuda"),
                apply_temperature=False,
                is_drafting=False,
                use_fp64=fp64,
            )
            tokens = _verify(target, draft, [1397], position, block=block, fp64=fp64)
            assert tokens.tolist() == expected.tolist()
    draft[:, 2580] = -torch.inf
    assert _verify(target, draft, [1397], 1519860, block=block).tolist() == [2580]
