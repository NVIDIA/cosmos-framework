# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Batch-local vLLM scheduler statistics, collected on each rollout engine's TP leader."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EngineMetrics:
    generation_s: float = 0.0
    prepare_s: float = 0.0
    finalize_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    estimated_computed_tokens: int = 0
    iterations: int = 0
    running_sum: int = 0
    waiting_sum: int = 0
    kv_peak: float = 0.0
    preemptions: int = 0
    queue_s: float = 0.0
    finished: int = 0
    longest: int = 0
    # Speculative decoding: one draft is one request's verification in one target forward.
    spec_drafts: int = 0
    spec_draft_tokens: int = 0
    spec_accepted_tokens: int = 0
    spec_draft_tokens_per_pos: list[int] = field(default_factory=list)
    spec_accepted_tokens_per_pos: list[int] = field(default_factory=list)

    def record(
        self, scheduler_stats: Any, iteration_stats: Any, mm_cache_stats: Any = None, engine_idx: int = 0
    ) -> None:
        """vLLM stat-logger callback; runs on the engine thread without a device read or RPC."""
        if scheduler_stats is not None:
            self.iterations += 1
            self.running_sum += scheduler_stats.num_running_reqs
            self.waiting_sum += scheduler_stats.num_waiting_reqs + scheduler_stats.num_skipped_waiting_reqs
            self.kv_peak = max(self.kv_peak, scheduler_stats.kv_cache_usage)
            spec_decoding_stats = getattr(scheduler_stats, "spec_decoding_stats", None)
            if spec_decoding_stats is not None:
                self.spec_drafts += spec_decoding_stats.num_drafts
                self.spec_draft_tokens += spec_decoding_stats.num_draft_tokens
                self.spec_accepted_tokens += spec_decoding_stats.num_accepted_tokens
                self.spec_draft_tokens_per_pos = _add(
                    self.spec_draft_tokens_per_pos, spec_decoding_stats.num_draft_tokens_per_pos
                )
                self.spec_accepted_tokens_per_pos = _add(
                    self.spec_accepted_tokens_per_pos, spec_decoding_stats.num_accepted_tokens_per_pos
                )
        if iteration_stats is None:
            return
        self.prompt_tokens += iteration_stats.num_prompt_tokens
        self.output_tokens += iteration_stats.num_generation_tokens
        # vLLM records one first-token latency per prefill completion. That token is produced
        # by the final prompt position and needs no separate decode position.
        decode_tokens = iteration_stats.num_generation_tokens - len(iteration_stats.time_to_first_tokens_iter)
        self.estimated_computed_tokens += iteration_stats.prompt_token_stats.computed + decode_tokens
        self.preemptions += iteration_stats.num_preempted_reqs
        for request in iteration_stats.finished_requests:
            self.finished += 1
            self.queue_s += request.queued_time
            self.longest = max(self.longest, request.num_generation_tokens)

    def log(self) -> None:
        """The controller publishes the accumulated statistics once per training batch."""

    def metrics(self) -> dict[str, float]:
        # A scrape between batches can hold only tokens, preparation or finalization of requests that span it.
        if self == EngineMetrics():
            return {}
        result = {
            "generate_s": self.generation_s,
            "prepare_s": self.prepare_s,
            "finalize_s": self.finalize_s,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "longest_response_tokens": self.longest,
            "preemptions": self.preemptions,
        }
        if self.generation_s:
            result["output_tokens_per_s"] = self.output_tokens / self.generation_s
        if self.iterations:
            result.update(
                running_requests_mean=self.running_sum / self.iterations,
                waiting_requests_mean=self.waiting_sum / self.iterations,
                estimated_computed_tokens_per_iteration=self.estimated_computed_tokens / self.iterations,
                kv_cache_peak_fraction=self.kv_peak,
            )
        if self.finished:
            result["request_queue_mean_s"] = self.queue_s / self.finished
        if self.spec_drafts:
            # Tokens a request gains per target forward that verified a draft: the bonus or
            # correction token plus the accepted draft tokens (vLLM's "mean acceptance length").
            result["spec_decode_tokens_per_forward"] = 1 + self.spec_accepted_tokens / self.spec_drafts
            result["spec_decode_draft_tokens_per_forward"] = self.spec_draft_tokens / self.spec_drafts
            if self.spec_draft_tokens:
                result["spec_decode_acceptance_rate"] = self.spec_accepted_tokens / self.spec_draft_tokens
            for pos, (drafted, accepted) in enumerate(
                zip(self.spec_draft_tokens_per_pos, self.spec_accepted_tokens_per_pos, strict=False)
            ):
                if drafted:
                    result[f"spec_decode_acceptance_rate_pos_{pos}"] = accepted / drafted
        return result


def _add(total: list[int], counts: list[int]) -> list[int]:
    """Element-wise sum of per-position counters whose length is the configured draft length."""
    if not total:
        return list(counts)
    return [a + b for a, b in zip(total, counts, strict=True)]
