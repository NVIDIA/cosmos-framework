# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU tests for ``LoadPretrained`` callback gating on filtered adapter checkpoints."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.callbacks.load_pretrained import LoadPretrained
from cosmos_framework.checkpoint import dcp as dcp_module

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("model_save_key_filter", "probe_has_resumable", "expected_has_resumable"),
    [
        ([], False, False),
        ([], True, True),
        (["lora_", "expert_bias"], False, False),
        # Filtered checkpoints omit the frozen base and reasoner tower, so same-job resume must keep
        # the warm-start reasoner re-seeding gate identical to the initial start.
        (["lora_", "expert_bias"], True, False),
    ],
)
def test_load_pretrained_uses_warm_start_gate_for_filtered_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
    model_save_key_filter: list[str],
    probe_has_resumable: bool,
    expected_has_resumable: bool,
) -> None:
    calls: list[dict[str, bool]] = []

    class _FakeProbe:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.load_path = "s3://bucket/base/checkpoints/iter_000010000"

        def has_resumable_checkpoint(self) -> bool:
            return probe_has_resumable

    monkeypatch.setattr(dcp_module, "DistributedCheckpointer", _FakeProbe)

    callback = LoadPretrained()
    callback.config = SimpleNamespace(
        checkpoint=SimpleNamespace(model_save_key_filter=model_save_key_filter),
        job=SimpleNamespace(),
    )
    model = SimpleNamespace(load_pretrained_model_if_needed=lambda **kw: calls.append(kw))
    callback.on_train_start(model)

    assert calls == [{"has_resumable_checkpoint": expected_has_resumable, "has_load_path": True}]


def test_load_pretrained_preserves_resumed_filtered_reasoner_weights_while_reseeding_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On filtered same-job resume, HF re-seeding must keep reasoner tensors matched by
    ``model_save_key_filter`` (regular + EMA) while still re-seeding omitted frozen reasoner weights."""
    import torch

    class _ToyLM(torch.nn.Module):
        def __init__(self, trained_val: float, omitted_val: float) -> None:
            super().__init__()
            self.trained_proj = torch.nn.Linear(2, 2, bias=False)
            self.frozen_proj = torch.nn.Linear(2, 2, bias=False)
            # Non-persistent buffer (like RoPE inv_freq) must not falsely trigger an HF re-seed.
            self.register_buffer("inv_freq", torch.ones(2), persistent=False)
            with torch.no_grad():
                self.trained_proj.weight.fill_(trained_val)
                self.frozen_proj.weight.fill_(omitted_val)

    class _ToyPipeline:
        def __init__(self) -> None:
            self.net = SimpleNamespace(language_model=_ToyLM(trained_val=7.0, omitted_val=0.0))
            self.net_ema = SimpleNamespace(language_model=_ToyLM(trained_val=8.0, omitted_val=0.0))
            self.seen_calls: list[dict[str, bool]] = []

        def load_pretrained_model_if_needed(self, *, has_resumable_checkpoint: bool, has_load_path: bool) -> None:
            self.seen_calls.append(
                {"has_resumable_checkpoint": has_resumable_checkpoint, "has_load_path": has_load_path}
            )
            if has_resumable_checkpoint:
                return
            # Simulate HF safetensors loader writing pretrained value 2.0 into both regular and EMA language_model.
            with torch.no_grad():
                for lm in (self.net.language_model, self.net_ema.language_model):
                    lm.trained_proj.weight.fill_(2.0)
                    lm.frozen_proj.weight.fill_(2.0)

    def _run(probe_has_resumable: bool, key_filter: list[str]) -> _ToyPipeline:
        class _FakeProbe:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.load_path = "s3://bucket/base/checkpoints/iter_000010000"

            def has_resumable_checkpoint(self) -> bool:
                return probe_has_resumable

        monkeypatch.setattr(dcp_module, "DistributedCheckpointer", _FakeProbe)
        cb = LoadPretrained()
        cb.config = SimpleNamespace(checkpoint=SimpleNamespace(model_save_key_filter=key_filter), job=SimpleNamespace())
        pipe = _ToyPipeline()
        cb.on_train_start(pipe)
        return pipe

    # 1. Resume with partial reasoner filter: resumed trained_proj (7 / 8) preserved, omitted frozen_proj re-seeded (2).
    resumed_partial = _run(probe_has_resumable=True, key_filter=["language_model.trained_proj"])
    assert torch.allclose(resumed_partial.net.language_model.trained_proj.weight, torch.full((2, 2), 7.0))
    assert torch.allclose(resumed_partial.net_ema.language_model.trained_proj.weight, torch.full((2, 2), 8.0))
    assert torch.allclose(resumed_partial.net.language_model.frozen_proj.weight, torch.full((2, 2), 2.0))
    assert torch.allclose(resumed_partial.net_ema.language_model.frozen_proj.weight, torch.full((2, 2), 2.0))

    # 2. Resume with full language_model filter (even with non-persistent RoPE inv_freq buffer):
    #    skips redundant HF re-seed without cloning tensors and keeps all resumed weights (7 / 8).
    orig_clone = torch.Tensor.clone
    clone_calls: list[int] = []

    def _counting_clone(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        clone_calls.append(1)
        return orig_clone(self, *args, **kwargs)

    with monkeypatch.context() as mp_clone:
        mp_clone.setattr(torch.Tensor, "clone", _counting_clone)
        resumed_full = _run(probe_has_resumable=True, key_filter=["language_model"])
    assert clone_calls == []
    assert resumed_full.seen_calls == [{"has_resumable_checkpoint": True, "has_load_path": True}]
    assert torch.allclose(resumed_full.net.language_model.trained_proj.weight, torch.full((2, 2), 7.0))
    assert torch.allclose(resumed_full.net_ema.language_model.trained_proj.weight, torch.full((2, 2), 8.0))
    assert torch.allclose(resumed_full.net.language_model.frozen_proj.weight, torch.full((2, 2), 0.0))

    # 3. Initial warm start (no resumable checkpoint yet): HF seeds all reasoner tensors to 2.0.
    initial = _run(probe_has_resumable=False, key_filter=["language_model"])
    assert torch.allclose(initial.net.language_model.trained_proj.weight, torch.full((2, 2), 2.0))
    assert torch.allclose(initial.net_ema.language_model.trained_proj.weight, torch.full((2, 2), 2.0))

    # 4. exclude_reasoner_weights_from_checkpoint=True with a filter matching `language_model`:
    #    ModelWrapper(model).state_dict() saves/restores only generation keys (`gen_proj`) and omits
    #    reasoner keys (`reasoner_proj`). Callback must preserve restored `gen_proj` (7 / 8) while
    #    leaving intentionally excluded `reasoner_proj` freshly seeded from HF (2), not overwritten back to 0.
    class _ToyExcludedLM(torch.nn.Module):
        def __init__(self, gen_val: float, reasoner_val: float) -> None:
            super().__init__()
            self.gen_proj = torch.nn.Linear(2, 2, bias=False)
            self.reasoner_proj = torch.nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.gen_proj.weight.fill_(gen_val)
                self.reasoner_proj.weight.fill_(reasoner_val)

    class _ToyExcludedNet(torch.nn.Module):
        def __init__(self, gen_val: float, reasoner_val: float) -> None:
            super().__init__()
            self.language_model = _ToyExcludedLM(gen_val=gen_val, reasoner_val=reasoner_val)

    class _ToyExcludedPipeline(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(exclude_reasoner_weights_from_checkpoint=True)
            self.net = _ToyExcludedNet(gen_val=7.0, reasoner_val=0.0)
            self.net_ema = _ToyExcludedNet(gen_val=8.0, reasoner_val=0.0)

        def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            full = super().state_dict(*args, **kwargs)
            return {k: v for k, v in full.items() if "reasoner_proj" not in k}

        def load_pretrained_model_if_needed(self, *, has_resumable_checkpoint: bool, has_load_path: bool) -> None:
            assert has_load_path is True
            with torch.no_grad():
                for lm in (self.net.language_model, self.net_ema.language_model):
                    lm.gen_proj.weight.fill_(2.0)
                    lm.reasoner_proj.weight.fill_(2.0)

    class _FakeResumeProbe:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.load_path = "s3://bucket/base/checkpoints/iter_000010000"

        def has_resumable_checkpoint(self) -> bool:
            return True

    monkeypatch.setattr(dcp_module, "DistributedCheckpointer", _FakeResumeProbe)
    excluded_pipe = _ToyExcludedPipeline()
    cb_excl = LoadPretrained()
    cb_excl.config = SimpleNamespace(
        checkpoint=SimpleNamespace(model_save_key_filter=["language_model"]), job=SimpleNamespace()
    )
    cb_excl.on_train_start(excluded_pipe)
    assert torch.allclose(excluded_pipe.net.language_model.gen_proj.weight, torch.full((2, 2), 7.0))
    assert torch.allclose(excluded_pipe.net_ema.language_model.gen_proj.weight, torch.full((2, 2), 8.0))
    assert torch.allclose(excluded_pipe.net.language_model.reasoner_proj.weight, torch.full((2, 2), 2.0))
    assert torch.allclose(excluded_pipe.net_ema.language_model.reasoner_proj.weight, torch.full((2, 2), 2.0))
