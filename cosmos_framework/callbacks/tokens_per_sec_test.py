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

"""Unit tests for the VLM throughput/packing telemetry callback (VLMTokensPerSec).

Covers code correctness (not the empirical overhead/sync-free claims, which are
environment-bound and live in the MR validation):
  A. Metric arithmetic in ``every_n_impl`` (useful_util, rho_sup,
     attention_quadratic_waste, sec_per_sample, comm/MFU/cost-model terms).
  B. ``on_training_step_batch_end`` accumulation reads every gradient-accumulation microbatch.
  C. ``COSMOS_VLM_TELEMETRY=0`` makes the callback a complete no-op.
  D. fwd+bwd FLOP coefficient resolves to 8 only under full activation checkpointing.

All CPU-only: no GPU, no distributed init (is_rank0() is True), no wandb backend
(``wandb.log`` is monkeypatched to capture the emitted dict). The wall-clock terms
are made deterministic by patching ``time.time``.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.callbacks import tokens_per_sec
from cosmos_framework.callbacks.tokens_per_sec import VLMTokensPerSec


class _FakeModel:
    """Minimal stand-in: a known global param count and an optional AC mode."""

    def __init__(self, num_params: int = 1000, ac_mode: str | None = None) -> None:
        self._param = torch.zeros(num_params)
        if ac_mode is not None:
            self.config = SimpleNamespace(activation_checkpointing=SimpleNamespace(mode=ac_mode))

    def parameters(self):  # noqa: ANN201 - matches nn.Module.parameters() duck-type
        return [self._param]


def _gloo_window_worker(rank: int, init_path: str, output_path: str) -> None:
    """Exercise the real collective when one rank contributes an empty telemetry window."""
    dist.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank, world_size=2)
    try:
        cb = VLMTokensPerSec(every_n=1, hit_thres=0)
        if rank == 1:
            cb._tokens_in_window = 20
            cb._useful_tokens_in_window = 10
            cb._samples_in_window = 1
            cb._steps_in_window = 1
            cb._optimizer_steps_in_window = 1
        elapsed, world_size, rank_min, rank_mean, rank_max, _, _, _ = cb._synchronize_window(float(rank * 2))
        pack_metrics: dict[str, float] = {}

        def capture_pack_metrics(payload: dict[str, float], step: int) -> None:
            pack_metrics.update(payload)

        cb._pack_lengths_in_window = [5, 17] if rank == 0 else [11]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tokens_per_sec.wandb, "run", object())
            patch.setattr(tokens_per_sec.wandb, "log", capture_pack_metrics)
            cb._log_pack_lengths(iteration=1)
        if rank == 0:
            with open(output_path, "w") as handle:
                json.dump(
                    {
                        "tokens": cb._tokens_in_window,
                        "steps": cb._steps_in_window,
                        "elapsed": elapsed,
                        "world_size": world_size,
                        "rank_min": rank_min,
                        "rank_mean": rank_mean,
                        "rank_max": rank_max,
                        "pack_metrics": pack_metrics,
                    },
                    handle,
                )
    finally:
        dist.destroy_process_group()


@pytest.fixture
def captured_wandb(monkeypatch):
    """Make ``wandb.run`` truthy and capture the dict passed to ``wandb.log``."""
    logged: dict[str, float] = {}

    def _fake_log(payload, step=None):  # noqa: ANN001, ANN202
        logged.update(payload)

    monkeypatch.setattr(tokens_per_sec.wandb, "run", object())
    monkeypatch.setattr(tokens_per_sec.wandb, "log", _fake_log)
    return logged


# =============================================================================
# A. Metric arithmetic (every_n_impl)
# =============================================================================


class TestMetricMath:
    @pytest.mark.L0
    def test_emitted_metrics_match_hand_computation(self, monkeypatch, captured_wandb):
        # Fix the window clock so the throughput/cost-model terms are deterministic:
        # window opens at t=0 and every_n_impl reads t=2.0 -> elapsed = 2.0s.
        monkeypatch.setattr(tokens_per_sec.time, "time", lambda: 2.0)

        cb = VLMTokensPerSec(every_n=1, hit_thres=0, peak_flops_per_gpu=1.0e6)
        # Seed the window accumulators directly (white-box) with round numbers.
        cb._window_start_time = 0.0
        cb._tokens_in_window = 1000  # padded tokens
        cb._useful_tokens_in_window = 800  # non-pad (content) tokens
        cb._samples_in_window = 6
        cb._singleton_steps_in_window = 1
        cb._steps_in_window = 4
        cb._supervised_tokens_in_window = 400  # U* (labels != ignore)
        cb._padded_attn_in_window = 200_000  # Σ k·padded_len²
        cb._content_attn_in_window = 150_000  # Σ Lᵢ²
        cb._seq_max_len_sum = 1200
        cb._seq_max_len_max = 400
        cb._seq_max_len_steps = 4
        cb._predicted_runtime_ms_in_window = 800.0
        cb._predicted_steps_in_window = 4

        cb.every_n_impl(
            trainer=None,
            model=_FakeModel(num_params=1000),  # no config -> flop coeff 6
            data_batch={},
            output_batch={},
            loss=torch.tensor(0.0),
            iteration=100,
        )

        m = captured_wandb
        # Ratio / density terms (independent of elapsed):
        assert m["packing/useful_util"] == pytest.approx(0.8)  # 800/1000
        assert m["packing/rho_sup"] == pytest.approx(0.5)  # 400/800
        assert m["packing/attention_quadratic_waste"] == pytest.approx(0.25)  # 1 - 150000/200000
        assert m["packing/seq_max_len_mean"] == pytest.approx(300.0)  # 1200/4
        assert m["packing/seq_max_len_max"] == 400
        assert m["throughput/tokens_per_step"] == pytest.approx(250.0)  # 1000/4
        assert m["throughput/samples_per_step"] == pytest.approx(1.5)  # 6/4
        assert m["throughput/tokens_per_rank_per_optimizer_step"] == pytest.approx(250.0)
        assert m["throughput/tokens_per_rank_per_microbatch"] == pytest.approx(250.0)
        assert m["throughput/singleton_rate"] == pytest.approx(0.25)  # 1/4
        # Wall-clock terms (elapsed = 2.0s):
        assert m["throughput/tokens_per_sec_per_gpu"] == pytest.approx(500.0)  # 1000/2
        assert m["throughput/useful_tokens_per_sec_per_gpu"] == pytest.approx(400.0)  # 800/2
        assert m["throughput/useful_supervised_tokens_per_sec_per_gpu"] == pytest.approx(200.0)  # 400/2
        assert m["throughput/sec_per_sample"] == pytest.approx(2.0 / 6)
        # Comm amortization: comm_factor(3)·N(1000)·dtype_bytes(2) / (useful/step = 200) = 30.
        assert m["comm/comm_bytes_per_useful_token"] == pytest.approx(30.0)
        # useful_mfu = coeff(6)·N(1000)·useful_tps(400) / peak(1e6) = 2.4 -> compute_bound.
        assert m["throughput/useful_mfu"] == pytest.approx(2.4)
        assert m["throughput/compute_bound"] == 1
        # Cost-model calibration: realized = elapsed·1000/steps = 500ms; predicted = 200ms.
        assert m["cost_model/realized_microbatch_ms"] == pytest.approx(500.0)
        assert m["cost_model/predicted_microbatch_ms_rank_max"] == pytest.approx(200.0)
        assert m["cost_model/realized_over_predicted"] == pytest.approx(2.5)

    @pytest.mark.L0
    def test_window_resets_after_report(self, monkeypatch, captured_wandb):
        monkeypatch.setattr(tokens_per_sec.time, "time", lambda: 5.0)
        cb = VLMTokensPerSec(every_n=1, hit_thres=0)
        cb._window_start_time = 0.0
        cb._tokens_in_window = 100
        cb._useful_tokens_in_window = 100
        cb._samples_in_window = 1
        cb._steps_in_window = 1
        cb.every_n_impl(None, _FakeModel(), {}, {}, torch.tensor(0.0), 10)
        # Window accumulators are cleared for the next interval.
        assert cb._tokens_in_window == 0
        assert cb._useful_tokens_in_window == 0
        assert cb._samples_in_window == 0
        assert cb._steps_in_window == 0
        assert cb._window_start_time == 5.0  # reset to "now"

    @pytest.mark.L0
    def test_no_report_on_empty_window(self, monkeypatch, captured_wandb):
        monkeypatch.setattr(tokens_per_sec.time, "time", lambda: 2.0)
        cb = VLMTokensPerSec(every_n=1, hit_thres=0)
        # Window never opened / no steps -> early return, nothing logged.
        cb.every_n_impl(None, _FakeModel(), {}, {}, torch.tensor(0.0), 10)
        assert captured_wandb == {}


# =============================================================================
# B. Accumulation (on_training_step_batch_end reads every GA microbatch)
# =============================================================================


class TestAccumulation:
    @pytest.mark.L0
    @pytest.mark.CPU
    def test_two_rank_gloo_reduction_accepts_zero_token_rank(self, tmp_path: Path) -> None:
        if not dist.is_available() or not dist.is_gloo_available():
            pytest.skip("Gloo is unavailable")
        init_path = tmp_path / "gloo-init"
        output_path = tmp_path / "gloo-output.json"
        mp.spawn(_gloo_window_worker, args=(str(init_path), str(output_path)), nprocs=2, join=True)
        payload = json.loads(output_path.read_text())
        assert payload == {
            "tokens": 20,
            "steps": 1,
            "elapsed": 2.0,
            "world_size": 2,
            "rank_min": 0.0,
            "rank_mean": 2.5,
            "rank_max": 5.0,
            "pack_metrics": {
                "packing/max_pack_length": 17.0,
                "packing/min_pack_length": 5.0,
                "packing/mean_pack_length": 11.0,
            },
        }

    @pytest.mark.L0
    def test_window_starts_before_compute_and_ga_units_are_explicit(
        self, monkeypatch: pytest.MonkeyPatch, captured_wandb: dict[str, float]
    ) -> None:
        clock = iter((1.0, 5.0, 5.0))
        monkeypatch.setattr(tokens_per_sec.time, "time", lambda: next(clock))
        cb = VLMTokensPerSec(every_n=1, hit_thres=0)
        cb.trainer = None
        model = _FakeModel()
        batch_a = {"input_ids": torch.zeros(1, 10, dtype=torch.long), "content_tokens": 8}  # [B,T]
        batch_b = {"input_ids": torch.zeros(1, 20, dtype=torch.long), "content_tokens": 16}  # [B,T]

        cb.on_training_step_batch_start(model, batch_a, iteration=0)
        cb.on_training_step_batch_end(model, batch_a, {}, torch.tensor(0.0), iteration=0)  # []
        cb.on_training_step_batch_start(model, batch_b, iteration=0)
        cb.on_training_step_batch_end(model, batch_b, {}, torch.tensor(0.0), iteration=0)  # []
        cb.on_training_step_end(model, batch_b, {}, torch.tensor(0.0), iteration=1)  # []

        assert captured_wandb["throughput/tokens_per_rank_per_optimizer_step"] == pytest.approx(30.0)
        assert captured_wandb["throughput/tokens_per_rank_per_microbatch"] == pytest.approx(15.0)
        assert captured_wandb["throughput/tokens_per_step"] == pytest.approx(15.0)
        assert captured_wandb["throughput/useful_tokens_per_sec_global"] == pytest.approx(6.0)
        assert captured_wandb["cost_model/realized_microbatch_ms"] == pytest.approx(2000.0)

    @pytest.mark.L0
    def test_accumulates_packing_signals(self, monkeypatch):
        # every_n huge so EveryN's cadence never fires every_n_impl mid-accumulation.
        cb = VLMTokensPerSec(every_n=1_000_000, hit_thres=0)
        cb.trainer = None
        model = _FakeModel()

        # Step A: two samples, padded to 96.
        cb.on_training_step_batch_end(
            model,
            {
                "input_ids": torch.zeros(2, 96, dtype=torch.long),
                "content_tokens": 150,
                "supervised_tokens": 80,
                "sum_len_sq": 12_000,
                "seq_max_len": 90,
                "predicted_runtime_ms": 50.0,
                "collate_ms": 5.0,
            },
            {},
            torch.tensor(0.0),
            iteration=1,
        )
        # Step B: singleton, padded to 128.
        cb.on_training_step_batch_end(
            model,
            {
                "input_ids": torch.zeros(1, 128, dtype=torch.long),
                "content_tokens": 110,
                "supervised_tokens": 60,
                "sum_len_sq": 12_100,
                "seq_max_len": 120,
                "predicted_runtime_ms": 60.0,
                "collate_ms": 7.0,
            },
            {},
            torch.tensor(0.0),
            iteration=2,
        )

        assert cb._tokens_in_window == 320  # 192 + 128
        assert cb._useful_tokens_in_window == 260  # 150 + 110
        assert cb._samples_in_window == 3  # 2 + 1 (n_rows fallback: no logical_batch_size key)
        assert cb._singleton_steps_in_window == 1  # step B
        assert cb._steps_in_window == 2
        assert cb._supervised_tokens_in_window == 140  # 80 + 60
        assert cb._content_attn_in_window == 24_100  # 12000 + 12100
        # Equivalent-padded quadratic reference from loader ints: k·round16(l_max)² (NOT the row shape).
        assert cb._padded_attn_in_window == 2 * 96 * 96 + 1 * 128 * 128  # 18432 + 16384 = 34816
        # Dense packed-row reference for block sparsity: Σ (Σ L_i)² = Σ content².
        assert cb._packed_dense_attn_in_window == 150 * 150 + 110 * 110  # 22500 + 12100 = 34600
        assert cb._seq_max_len_sum == 210  # 90 + 120
        assert cb._seq_max_len_max == 120
        assert cb._seq_max_len_steps == 2
        assert cb._predicted_runtime_ms_in_window == pytest.approx(110.0)
        assert cb._predicted_steps_in_window == 2
        # Packing-time (collate) accumulation.
        assert cb._collate_ms_in_window == pytest.approx(12.0)  # 5 + 7
        assert cb._collate_steps_in_window == 2
        cb.on_training_step_end(model, {}, {}, torch.tensor(0.0), iteration=1)
        assert cb._optimizer_steps_in_window == 1

    @pytest.mark.L0
    def test_true_packing_counts_logical_samples_not_the_packed_row(self, monkeypatch):
        """A true-packed B=1 row of S tokens holding k samples must count k LOGICAL samples (from
        the loader-emitted logical_batch_size), not 1 (the row) -- otherwise samples_per_step collapses to
        1 and singleton_rate falsely reads 1.0. With loader ints present, the quadratic reference is
        the EQUIVALENT padded batch k·round16(l_max)² (layout-consistent), NOT the row shape."""
        cb = VLMTokensPerSec(every_n=1_000_000, hit_thres=0)
        cb.trainer = None
        # k=4 samples concatenated into one [1, 512] varlen row, l_max=200.
        cb.on_training_step_batch_end(
            _FakeModel(),
            {
                "input_ids": torch.zeros(1, 512, dtype=torch.long),
                "content_tokens": 500,
                "logical_batch_size": 4,
                "seq_max_len": 200,
                "sum_len_sq": 70_000,
                "attended_token_pairs": 70_144,
            },
            {},
            torch.tensor(0.0),
            iteration=1,
        )
        assert cb._samples_in_window == 4  # logical samples, NOT the single packed row
        assert cb._singleton_steps_in_window == 0  # k>1 -> not a singleton
        # Actual paid block-diagonal work includes the isolated 12-token FP8 alignment tail.
        assert cb._padded_attn_in_window == 70_000 + 12 * 12
        # Dense packed-row reference for block sparsity: S² = content².
        assert cb._packed_dense_attn_in_window == 500 * 500
        assert cb._tokens_in_window == 512

    @pytest.mark.L0
    def test_attn_quadratic_metrics_distinguish_paid_and_reference_work(self, monkeypatch, captured_wandb):
        """Equivalent-padded waste is layout-independent; paid-work waste exposes the packed win."""
        monkeypatch.setattr(tokens_per_sec.time, "time", lambda: 1.0)
        # Two samples, lengths 100 and 60: Σ L_i² = 13600, Σ L_i = 160, l_max = 100.
        common = {
            "content_tokens": 160,
            "logical_batch_size": 2,
            "seq_max_len": 100,
            "sum_len_sq": 13_600,
        }

        def _waste(input_ids):  # noqa: ANN001, ANN202
            cb = VLMTokensPerSec(every_n=1_000_000, hit_thres=0)
            cb.trainer = None
            attended = 13_600 if input_ids.shape[0] == 1 else 2 * 112 * 112
            cb.on_training_step_batch_end(
                _FakeModel(),
                {"input_ids": input_ids, "attended_token_pairs": attended, **common},
                {},
                torch.tensor(0.0),
                1,
            )
            cb._window_start_time = 0.0
            cb.every_n_impl(None, _FakeModel(), {}, {}, torch.tensor(0.0), 1)
            return (
                captured_wandb["packing/attention_quadratic_waste"],
                captured_wandb["packing/equivalent_padded_attention_waste"],
                captured_wandb["packing/attn_block_sparsity"],
            )

        padded_waste, padded_equiv, padded_block = _waste(torch.zeros(2, 112, dtype=torch.long))
        packed_waste, packed_equiv, packed_block = _waste(torch.zeros(1, 160, dtype=torch.long))
        assert padded_waste == pytest.approx(1.0 - 13_600 / (2 * 112 * 112))  # 1 - 13600/25088
        assert packed_waste == pytest.approx(0.0)
        assert padded_equiv == pytest.approx(packed_equiv)
        # Block sparsity is also a data property (1 - Σ L_i² / S²), identical across layouts.
        assert padded_block == pytest.approx(packed_block)
        assert packed_block == pytest.approx(1.0 - 13_600 / (160 * 160))

    @pytest.mark.L0
    def test_collate_ms_reported_as_mean_and_fraction(self, monkeypatch, captured_wandb):
        """Packing-time metric: dataloader/collate_ms is the per-step mean assembly wall-time, and
        collate_ms_frac expresses it as a fraction of realized_microbatch_ms."""
        monkeypatch.setattr(tokens_per_sec.time, "time", lambda: 2.0)  # elapsed 2s -> realized 1000ms/step
        cb = VLMTokensPerSec(every_n=1_000_000, hit_thres=0)
        cb.trainer = None
        for cms in (4.0, 6.0):  # two steps -> mean 5.0 ms
            cb.on_training_step_batch_end(
                _FakeModel(),
                {"input_ids": torch.zeros(1, 100, dtype=torch.long), "content_tokens": 100, "collate_ms": cms},
                {},
                torch.tensor(0.0),
                iteration=1,
            )
        cb._window_start_time = 0.0
        cb.every_n_impl(None, _FakeModel(), {}, {}, torch.tensor(0.0), 100)
        assert captured_wandb["dataloader/collate_ms"] == pytest.approx(5.0)  # (4 + 6) / 2
        # realized_microbatch_ms = 2000ms / 2 microbatches = 1000ms -> frac = 5 / 1000.
        assert captured_wandb["dataloader/collate_ms_frac"] == pytest.approx(0.005)

    @pytest.mark.L0
    def test_sample_count_falls_back_to_row_count_without_logical_batch_size(self, monkeypatch):
        """Non-VLM collates omit logical_batch_size -> fall back to the tensor row count."""
        cb = VLMTokensPerSec(every_n=1_000_000, hit_thres=0)
        cb.trainer = None
        cb.on_training_step_batch_end(
            _FakeModel(),
            {"input_ids": torch.zeros(3, 40, dtype=torch.long), "content_tokens": 100},
            {},
            torch.tensor(0.0),
            iteration=1,
        )
        assert cb._samples_in_window == 3  # shape[0]
        assert cb._padded_attn_in_window == 3 * 40 * 40

    @pytest.mark.L0
    def test_warmup_steps_are_skipped(self, monkeypatch):
        cb = VLMTokensPerSec(every_n=1_000_000, hit_thres=2)
        cb.trainer = None
        batch = {"input_ids": torch.zeros(1, 10, dtype=torch.long), "content_tokens": 10}
        for it in (1, 2):
            cb.on_training_step_batch_end(_FakeModel(), batch, {}, torch.tensor(0.0), iteration=it)
            cb.on_training_step_end(_FakeModel(), batch, {}, torch.tensor(0.0), iteration=it)
        # Two warm-up steps consumed, nothing accumulated yet.
        assert cb._hit_counter == 2
        assert cb._tokens_in_window == 0
        # Third step is past warm-up -> accumulates.
        cb.on_training_step_batch_end(_FakeModel(), batch, {}, torch.tensor(0.0), iteration=3)
        cb.on_training_step_end(_FakeModel(), batch, {}, torch.tensor(0.0), iteration=3)
        assert cb._tokens_in_window == 10

    @pytest.mark.L0
    def test_useful_tokens_pad_fallback_without_content_tokens(self, monkeypatch):
        """Without content_tokens, useful tokens fall back to a (input_ids != pad_id) count."""
        cb = VLMTokensPerSec(every_n=1_000_000, hit_thres=0)
        cb.trainer = None
        ids = torch.tensor([[5, 5, 0, 0]])  # 2 non-pad, 2 pad
        cb.on_training_step_batch_end(
            _FakeModel(),
            {"input_ids": ids, "pad_token_id": torch.tensor([0])},
            {},
            torch.tensor(0.0),
            iteration=1,
        )
        assert cb._tokens_in_window == 4
        assert cb._useful_tokens_in_window == 2


# =============================================================================
# C. Disabled no-op gate (COSMOS_VLM_TELEMETRY=0)
# =============================================================================


class TestDisabledNoOp:
    @pytest.mark.L0
    def test_disabled_callback_does_not_accumulate(self, monkeypatch):
        monkeypatch.setenv("COSMOS_VLM_TELEMETRY", "0")
        cb = VLMTokensPerSec(every_n=1_000_000, hit_thres=0)
        cb.trainer = None
        assert cb._enabled is False
        cb.on_training_step_batch_end(
            _FakeModel(),
            {
                "input_ids": torch.zeros(2, 100, dtype=torch.long),
                "content_tokens": 150,
                "supervised_tokens": 80,
            },
            {},
            torch.tensor(0.0),
            iteration=1,
        )
        assert cb._tokens_in_window == 0
        assert cb._steps_in_window == 0
        assert cb._window_start_time is None


# =============================================================================
# D. FLOP coefficient resolution (8 only under full activation checkpointing)
# =============================================================================


class TestFlopCoeff:
    @pytest.mark.L0
    def test_full_ac_gives_eight(self):
        cb = VLMTokensPerSec(every_n=1)
        assert cb._resolve_flop_coeff(_FakeModel(ac_mode="full")) == 8.0

    @pytest.mark.L0
    @pytest.mark.parametrize("mode", ["selective", "none", None])
    def test_non_full_ac_gives_six(self, mode):
        cb = VLMTokensPerSec(every_n=1)
        assert cb._resolve_flop_coeff(_FakeModel(ac_mode=mode)) == 6.0

    @pytest.mark.L0
    def test_explicit_override_wins(self):
        cb = VLMTokensPerSec(every_n=1, fwd_bwd_flop_coeff=7.0)
        assert cb._resolve_flop_coeff(_FakeModel(ac_mode="full")) == 7.0


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("cp_size", [1, 2])
def test_modality_optimizer_step_metrics(
    monkeypatch: pytest.MonkeyPatch, captured_wandb: dict[str, float], cp_size: int
) -> None:
    monkeypatch.setattr(tokens_per_sec.time, "time", lambda: 2.0)
    cb = VLMTokensPerSec(every_n=1, hit_thres=0, peak_flops_per_gpu=1.0e6)
    cb._window_start_time = 0.0
    cb._context_parallel_size = cp_size
    cb._tokens_in_window = 1000
    cb._steps_in_window = 8
    cb._optimizer_steps_in_window = 2
    cb._samples_in_window = 20
    cb._audio_conversations_in_window = 4
    cb._audio_conversation_tokens_in_window = 100
    cb._vision_conversations_in_window = 8
    cb._vision_conversation_tokens_in_window = 200
    cb._text_only_conversations_in_window = 10
    cb._text_only_conversation_tokens_in_window = 300
    cb.every_n_impl(None, _FakeModel(), {}, {}, torch.tensor(0.0), 100)  # [] loss
    for modality, samples, tokens in [("audio", 2, 50), ("vision", 4, 100), ("text_only", 5, 150)]:
        assert captured_wandb[f"throughput/{modality}_conversations_per_optimizer_step"] == samples / cp_size
        assert captured_wandb[f"throughput/{modality}_conversation_tokens_per_optimizer_step"] == tokens / cp_size
    assert "throughput/global_audio_conv_ratio" not in captured_wandb
    assert cb._audio_conversation_tokens_in_window == 0
    assert cb._vision_conversation_tokens_in_window == 0
    assert cb._text_only_conversation_tokens_in_window == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_pack_lengths_share_throughput_cadence_and_window(monkeypatch: pytest.MonkeyPatch) -> None:
    records: list[tuple[int, dict[str, float]]] = []

    def capture(payload: dict[str, float], step: int) -> None:
        records.append((step, payload))

    monkeypatch.setattr(tokens_per_sec.wandb, "run", object())
    monkeypatch.setattr(tokens_per_sec.wandb, "log", capture)
    monkeypatch.setattr(tokens_per_sec.time, "time", lambda: 100.0)
    cb = VLMTokensPerSec(every_n=20, hit_thres=50, barrier_after_run=False)
    cb.trainer = None
    model = _FakeModel()
    loss = torch.tensor(0.0)  # []
    for step in range(1, 81):
        batch = {
            "pack_lengths": [step],
            "content_tokens": step,
            "input_ids": torch.zeros(1, step, dtype=torch.long),  # [1,S]
        }
        cb._window_start_time = 0.0
        cb.on_training_step_batch_end(model, batch, {}, loss, iteration=step)
        cb.on_training_step_end(model, batch, {}, loss, iteration=step)
    packing = [(step, row) for step, row in records if "packing/max_pack_length" in row]
    throughput_steps = [step for step, row in records if "throughput/tokens_per_sec_global" in row]
    assert [step for step, _ in packing] == throughput_steps == [60, 80]
    for (_, row), low, high in zip(packing, (51, 61), (60, 80), strict=True):
        assert row["packing/min_pack_length"] == low
        assert row["packing/max_pack_length"] == high
        assert row["packing/mean_pack_length"] == (low + high) / 2
    assert not cb._pack_lengths_in_window
