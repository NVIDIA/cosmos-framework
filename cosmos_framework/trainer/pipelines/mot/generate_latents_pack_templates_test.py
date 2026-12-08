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

"""Request-local packed-sequence templates inside ``MoTPipelineExecutor.generate_latents`` on CPU (RF-033-2 C).

On the regression tests' deterministic denoiser: the latents with templates are bit-identical to the per-call pack's
(and to the recorded reference), each guidance branch runs on one template object (the fused forward on the doubled
one), an ineligible (editing) request packs per call, the scope is request-local, and the in-place refresh rewrites the
live template while cloned records keep their step (the recorders clone what they record). The two-rank gloo sessions of
``generate_latents_text_kv_test.py`` / ``generate_latents_regression_test.py`` pin the collective sequence; the template
build issues none, so they run unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot import pack_templates, text_kv_reuse
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.generate_latents_action_test import (
    _ActionTokenizer,
    _options,
    _sample_data,
    _TokenRecordingDenoiser,
)
from cosmos_framework.trainer.pipelines.mot.generate_latents_action_test import (
    _snapshot as _action_snapshot,
)
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    COMMON,
    REFERENCE_ATOL,
    REFERENCE_T2I_LATENT,
    T2I_REQUEST,
    _Denoiser,
    _snapshot,
    _TextTokenizer,
    _VideoTokenizer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

STEPS = COMMON["num_steps"]
TWO_PROMPTS: dict[str, Any] = dict(prompts=["a cat", "a dog running"], seed=[7, 11], num_frames=1)


def _build(path: Path) -> MoTPipelineExecutor:
    return build_mot_inference_executor(_Denoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(path))


def _run(executor: MoTPipelineExecutor, request: dict[str, Any] = T2I_REQUEST, **overrides: Any) -> list[torch.Tensor]:
    options = dict(COMMON) | dict(request) | overrides
    prompts = options.pop("prompts")
    return executor.generate_latents(prompts, **options)


def _count_packs(executor: MoTPipelineExecutor) -> list[int]:
    """Count the pipeline's ``pack_input_sequence`` calls (the per-call path and the template build both go through it)."""
    counts: list[int] = []
    real = executor.pipeline.pack_input_sequence

    def counting(*values: Any, **options: Any) -> PackedSequence:
        counts.append(1)
        return real(*values, **options)

    executor.pipeline.pack_input_sequence = counting  # type: ignore[method-assign]
    return counts


def _capture_templates(monkeypatch: pytest.MonkeyPatch) -> list[pack_templates.PackTemplates]:
    captured: list[pack_templates.PackTemplates] = []
    real = pack_templates.request_templates

    def capturing(*values: Any, **options: Any) -> pack_templates.PackTemplates:
        templates = real(*values, **options)
        captured.append(templates)
        return templates

    monkeypatch.setattr(pack_templates, "request_templates", capturing)
    return captured


def _spy_velocity(executor: MoTPipelineExecutor) -> list[dict[str, Any]]:
    """Record, per ``_velocity`` call, the installed template the call will use and a clone of its vision timesteps."""
    calls: list[dict[str, Any]] = []
    pipeline = executor.pipeline
    real = pipeline._velocity

    def spying(noise: Any, timestep: Any, text: Any, plans: Any, data: Any, *values: Any, **options: Any) -> Any:
        template = pack_templates.installed_template(pipeline, text)
        calls.append(
            {
                "text": text,
                "template": template,
                "items": len(noise),
                "timestep": float(timestep.flatten()[0]),
                "timesteps_before": None if template is None else template.vision.timesteps.clone(),
                "live_timesteps": None if template is None else template.vision.timesteps,
            }
        )
        return real(noise, timestep, text, plans, data, *values, **options)

    pipeline._velocity = spying  # type: ignore[method-assign]
    return calls


def _per_call_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    """Today's RF-030 behaviour as the oracle: the template predicate forced off where the build reads it (and where
    the text-K/V predicate reads it, as legacy ties the two)."""
    monkeypatch.setattr(pack_templates, "can_reuse_pack_templates", lambda *values, **options: False)
    monkeypatch.setattr(text_kv_reuse, "can_reuse_pack_templates", lambda *values, **options: False)


@pytest.mark.parametrize("request_", [T2I_REQUEST, TWO_PROMPTS], ids=["one-prompt", "two-prompts"])
def test_templates_reproduce_the_per_call_pack_bit_for_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request_: dict[str, Any]
) -> None:
    with_templates = _build(tmp_path / "templates")
    packs = _count_packs(with_templates)
    latents = _run(with_templates, request_)
    # generate_latents packs the request once for its geometry, then the conditional and the unconditional template.
    assert len(packs) == 1 + 2
    if request_ is T2I_REQUEST:
        torch.testing.assert_close(
            latents[0].flatten(), torch.tensor(REFERENCE_T2I_LATENT), rtol=0.0, atol=REFERENCE_ATOL
        )
    _per_call_pack(monkeypatch)
    per_call = _build(tmp_path / "per_call")
    per_call_packs = _count_packs(per_call)
    reference = _run(per_call, request_)
    assert len(per_call_packs) == 1 + 2 * STEPS  # the geometry pack, then one pack per velocity call, as before
    assert len(latents) == len(reference) == len(request_["prompts"])
    assert all(torch.equal(a, b) for a, b in zip(latents, reference, strict=True))


def test_each_branch_runs_on_one_template_and_the_fused_forward_on_the_doubled_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_templates(monkeypatch)
    executor = _build(tmp_path)
    calls = _spy_velocity(executor)
    _run(executor)
    (templates,) = captured
    assert templates.eligible and templates.uncond is not None and templates.batched is None
    assert len(calls) == 2 * STEPS
    assert [call["template"] for call in calls] == [templates.cond, templates.uncond] * STEPS
    assert all(
        isinstance(call["template"], PackedSequence) and len(call["template"].vision.tokens) == 1 for call in calls
    )
    # Batched CFG: every guided step is one fused forward over the executor's doubled token list and its template.
    captured.clear()
    fused = _build(tmp_path / "fused")
    fused_calls = _spy_velocity(fused)
    _run(fused, use_batched_cfg=True)
    (fused_templates,) = captured
    assert fused_templates.uncond is None and fused_templates.batched is not None
    assert [call["template"] for call in fused_calls] == [fused_templates.batched] * STEPS
    assert all(call["items"] == 2 and call["text"] is fused_templates.batched_tokens for call in fused_calls)
    assert len(fused_templates.batched.vision.tokens) == 2
    # Unguided: the conditional template only; the unconditional branch (a peer could force it) packs per call.
    captured.clear()
    unguided = _build(tmp_path / "unguided")
    _run(unguided, guidance=1.0)
    (unguided_templates,) = captured
    assert unguided_templates.cond is not None and unguided_templates.uncond is None
    assert unguided_templates.template_for(unguided_templates.uncond_tokens) is None


def test_an_editing_request_packs_per_call_and_installs_no_usable_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _capture_templates(monkeypatch)
    executor = _build(tmp_path)
    packs = _count_packs(executor)
    calls = _spy_velocity(executor)
    _run(executor, editing_sources=[torch.zeros(3, 1, COMMON["height"], COMMON["width"])])
    (templates,) = captured
    assert templates.eligible is False
    assert calls and all(call["template"] is None for call in calls)
    assert len(packs) == 1 + len(calls)  # the geometry pack + one per velocity call: the hook is inert here


def test_the_scope_is_request_local_and_restored_when_the_solver_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _build(tmp_path)
    pipeline = executor.pipeline
    assert getattr(pipeline, "_pack_templates", None) is None
    _run(executor)
    assert getattr(pipeline, "_pack_templates", None) is None
    captured = _capture_templates(monkeypatch)

    def failing_denoise(*values: Any, **options: Any) -> Any:
        assert getattr(pipeline, "_pack_templates", None) is captured[-1]  # installed for the solver run
        raise RuntimeError("injected")

    monkeypatch.setattr(pipeline, "denoise", failing_denoise)
    with pytest.raises(RuntimeError, match="injected"):
        _run(executor)
    assert getattr(pipeline, "_pack_templates", None) is None


def test_the_refresh_rewrites_the_live_template_while_cloned_records_keep_their_step(tmp_path: Path) -> None:
    """The recorders clone what they record (``recorder_tensors.cpu``); a reference to the template's tensors would
    be rewritten by the next step's refresh. Pinned here on the live template versus a per-call clone."""
    executor = _build(tmp_path)
    calls = _spy_velocity(executor)
    _run(executor)
    first, last = calls[0], calls[-2]  # the first and the last conditional call share one template
    assert first["template"] is last["template"]
    assert first["timestep"] != last["timestep"]
    # The clone taken before the first refresh holds the template's build value (zero timesteps) and stays so; the
    # live tensor holds the last step's timestep: the same storage, rewritten in place every call.
    assert torch.equal(first["timesteps_before"], torch.zeros_like(first["timesteps_before"]))
    assert torch.all(first["live_timesteps"] == last["timestep"])
    assert first["live_timesteps"].data_ptr() == last["live_timesteps"].data_ptr()
    assert torch.all(last["timesteps_before"] == calls[-4]["timestep"])  # the previous conditional step's value


def _spy_denoise(executor: MoTPipelineExecutor) -> list[dict[str, torch.Tensor | None]]:
    """Clone, per denoiser forward, the packed timesteps the network sees (vision, and action when packed)."""
    seen: list[dict[str, torch.Tensor | None]] = []
    pipeline = executor.pipeline
    real = pipeline.denoise

    def spying(*values: Any, data_batch_packed: PackedSequence, **options: Any) -> Any:
        seen.append(
            {
                "vision": data_batch_packed.vision.timesteps.clone(),
                "action": None if data_batch_packed.action is None else data_batch_packed.action.timesteps.clone(),
            }
        )
        return real(*values, data_batch_packed=data_batch_packed, **options)

    pipeline.denoise = spying  # type: ignore[method-assign]
    return seen


def _assert_same_timesteps(templates: list[dict[str, Any]], per_call: list[dict[str, Any]]) -> None:
    assert len(templates) == len(per_call) > 0
    for left, right in zip(templates, per_call, strict=True):
        assert torch.equal(left["vision"], right["vision"]) and left["vision"].dtype == right["vision"].dtype
        assert (left["action"] is None) == (right["action"] is None)
        if left["action"] is not None:
            assert torch.equal(left["action"], right["action"]) and left["action"].dtype == right["action"].dtype
    # The schedule moves on the modality that carries noisy tokens (vision; the action stream of an inverse-dynamics
    # request, whose vision tokens are all conditioning and whose vision timesteps are therefore empty): the values
    # differ between the first and the last forward -- a template left at its build value would not.
    moving = "vision" if templates[0]["vision"].numel() else "action"
    assert templates[0][moving] is not None and templates[0][moving].numel() > 0
    assert not torch.equal(templates[0][moving], templates[-1][moving])


def test_refreshed_vision_timesteps_equal_the_per_call_pack_tensor_for_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regression denoiser's prediction ignores the timesteps (review L3): the refreshed template's per-token
    timesteps are compared with the per-call pack's directly, forward by forward."""
    with_templates = _build(tmp_path / "templates")
    seen_templates = _spy_denoise(with_templates)
    _run(with_templates)
    _per_call_pack(monkeypatch)
    per_call = _build(tmp_path / "per_call")
    seen_per_call = _spy_denoise(per_call)
    _run(per_call)
    _assert_same_timesteps(seen_templates, seen_per_call)
    assert all(item["action"] is None for item in seen_templates)


@pytest.mark.parametrize("use_batched_cfg", [False, True], ids=["sequential", "batched"])
def test_refreshed_action_timesteps_equal_the_per_call_pack_for_a_guided_action_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_batched_cfg: bool
) -> None:
    """A guided inverse-dynamics request (denoised actions): the unconditional template and, under batched CFG, the
    doubled template carry action tokens; their vision and action timesteps equal the per-call pack's per forward."""
    idm = _sample_data("inverse_dynamics", seed=6)

    def run(path: Path) -> tuple[list[dict[str, Any]], _TokenRecordingDenoiser]:
        net = _TokenRecordingDenoiser()
        executor = build_mot_inference_executor(net, _ActionTokenizer(), _TextTokenizer(), _action_snapshot(path))
        seen = _spy_denoise(executor)
        executor.generate_latents(
            ["Push the box"], **_options(idm, guidance=2.0, use_batched_cfg=use_batched_cfg, action=[idm])
        )
        return seen, net

    seen_templates, net_templates = run(tmp_path / "templates")
    _per_call_pack(monkeypatch)
    seen_per_call, net_per_call = run(tmp_path / "per_call")
    _assert_same_timesteps(seen_templates, seen_per_call)
    assert all(item["action"] is not None and item["action"].numel() > 0 for item in seen_templates)
    # Same forwards (one doubled per step under batched CFG, two per step sequentially) and identical action tokens.
    assert len(net_templates.calls) == len(net_per_call.calls) == (2 if use_batched_cfg else 4)
    for left, right in zip(net_templates.action_tokens, net_per_call.action_tokens, strict=True):
        assert len(left) == len(right) == (2 if use_batched_cfg else 1)
        assert all(torch.equal(a, b) for a, b in zip(left, right, strict=True))
