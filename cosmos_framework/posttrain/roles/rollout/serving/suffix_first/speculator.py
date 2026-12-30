# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Suffix-first DSpark speculator for the vLLM 0.30.0 V2 model runner.

DSpark drafts its block as usual (probabilistic drafting). Every request whose context ends in an n-gram
(n >= ``index.MIN_MATCH``) seen earlier in its own history or in a sibling rollout of the same prompt then
has its k drafts replaced by that n-gram's continuation, and its cached draft distribution replaced by a
point mass on each drafted token. Requests without a match keep DSpark's drafts and distribution.

Exactness: a suffix draft is a deterministic function of token histories that the engine has already
sampled, so it is independent of the randomness that verifies it, and its point-mass distribution is the
distribution it was drawn from. Probabilistic rejection sampling, token-wise or block, then emits tokens
distributed exactly as the target samples them, for any draft distribution; a point mass is one.

DSpark still runs every step, matched or not: its propose also writes the draft model's context KV for the
newly accepted tokens, which later drafts read, so skipping it on fully matched steps would leave gaps in
that cache.

The suffix work runs after DSpark's captured graph, in eager mode, on the engine thread; it adds no host
synchronisation. Counters are copied to pinned memory without blocking and logged at most once a minute.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from cosmos_framework.posttrain.roles.rollout.serving.suffix_first.index import (
    NUM_STATS,
    STAT_CLEARS,
    STAT_INSERT_FAIL,
    STAT_MATCHED,
    STAT_ROWS,
    STAT_TRUNCATED,
    STAT_VERIFIED,
    SuffixIndex,
    table_log2_for,
)

# vLLM configures handlers for its own "vllm" logger namespace only; a child name keeps these lines in the engine log.
logger = init_logger("vllm.posttrain.suffix_first")

_LOG_INTERVAL_SECONDS = 60.0


class _CounterLog:
    """Logs the index counters from the engine thread without a host sync or a helper thread.

    A helper thread issuing CUDA calls would invalidate the runner's CUDA-graph captures, so each live step
    starts a non-blocking copy into pinned memory and a later step logs it once the copy has finished.
    """

    def __init__(self, index: SuffixIndex) -> None:
        self.index = index
        self.host = torch.zeros(NUM_STATS, dtype=torch.int64, pin_memory=True)
        self.copied: torch.cuda.Event | None = None
        self.last = time.monotonic()

    def tick(self) -> None:
        now = time.monotonic()
        if self.copied is not None and self.copied.query():
            self.copied = None
            if now - self.last >= _LOG_INTERVAL_SECONDS:
                self.last = now
                s = self.host.tolist()
                suffix_rows, suffix_accepted = s[STAT_VERIFIED], s[STAT_VERIFIED + 1]
                dspark_rows, dspark_accepted = s[STAT_VERIFIED + 2], s[STAT_VERIFIED + 3]
                logger.info(
                    "suffix-first: %d of %d decode rows drafted from a suffix; accepted drafts per row: suffix %.2f, "
                    "DSpark %.2f; index clears %d, n-gram ends skipped by full steps %d, failed inserts %d",
                    s[STAT_MATCHED],
                    s[STAT_ROWS],
                    suffix_accepted / max(suffix_rows, 1),
                    dspark_accepted / max(dspark_rows, 1),
                    s[STAT_CLEARS],
                    s[STAT_TRUNCATED],
                    s[STAT_INSERT_FAIL],
                )
        if self.copied is None:
            self.host.copy_(self.index.stats, non_blocking=True)
            self.copied = torch.cuda.Event()
            self.copied.record()


class SuffixFirstDSparkSpeculator(DSparkSpeculator):
    _speculator_name = "SuffixFirstDSpark"

    def __init__(self, vllm_config: Any, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        if self.draft_logits is None:
            raise RuntimeError(
                "suffix-first speculation needs DSpark's probabilistic draft distribution "
                "(speculative_config.draft_sample_method=probabilistic)"
            )
        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.suffix_index = SuffixIndex(
            max_num_reqs,
            self.num_speculative_steps,
            device,
            table_log2=table_log2_for(max_num_reqs, vllm_config.model_config.max_model_len),
        )
        # Set by ``attach`` once the model runner has built its request state.
        self.request_states: Any = None
        self._counters = _CounterLog(self.suffix_index)
        logger.info(
            "suffix-first DSpark speculator: k=%d, %d table slots",
            self.num_speculative_steps,
            self.suffix_index.table_mask + 1,
        )

    def propose(
        self,
        input_batch: Any,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: Any,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: Any = None,
        is_profile: bool = False,
    ) -> torch.Tensor:
        out = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync=dp_sync,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
        )
        num_reqs = out.shape[0]
        if dummy_run or self.request_states is None or num_reqs == 0:
            return out
        states = self.request_states
        slots = input_batch.idx_mapping_np[:num_reqs]
        tokens = states.all_token_ids.gpu
        self.suffix_index.sync_requests(
            list(input_batch.req_ids[:num_reqs]),
            slots.tolist(),
            states.prompt_len.np[slots].tolist(),
            tokens,
        )
        idx_mapping = input_batch.idx_mapping[:num_reqs]
        self.suffix_index.propose(tokens, states.total_len.gpu, idx_mapping, num_sampled[:num_reqs], out)
        self.suffix_index.write_onehot(self.draft_logits, idx_mapping, out)
        self._counters.tick()
        return out


def attach(runner: Any) -> None:
    """Give a suffix-first speculator the runner's request state (token histories and lengths)."""
    speculator = getattr(runner, "speculator", None)
    if isinstance(speculator, SuffixFirstDSparkSpeculator):
        speculator.request_states = runner.req_states
