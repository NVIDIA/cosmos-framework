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

"""Unit tests of the request-local packed-sequence templates (RF-033-2 C) on synthetic inputs.

Pins the build per guidance branch (``omni_mot_model.py:4218-4252``: zero timesteps, the executor's own plans / data
objects, the doubled triple for the fused call), the identity-keyed selection (:4346-4361), the request scope the
templates are installed in, the in-place timestep copy (:3410-3419) and the modalities the refresh touches
(:3421-3460). The route-level behaviour (bit-identical latents, one template object per branch, the per-call pack for
ineligible requests) is pinned by ``generate_latents_pack_templates_test.py``.
"""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.trainer.pipelines.mot import pack_templates, text_kv_reuse

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Packed:
    """A packed-sequence stand-in with the surface the build and the refresh touch."""

    def __init__(self, tokens: list[list[int]], *, action: bool = False) -> None:
        self.tokens = tokens
        self.text_indexes = torch.zeros(1, dtype=torch.long)
        self.vision = SimpleNamespace(timesteps=torch.zeros(6), tokens=[])
        self.action = SimpleNamespace(timesteps=torch.zeros(3), tokens=[]) if action else None
        self.prepared = 0

    def prepare_sequence_pack_metadata(self) -> None:
        self.prepared += 1


class _Pipeline:
    """Stands in for ``MoTPipeline``: records every ``pack_input_sequence`` call and returns a distinct template."""

    def __init__(self, **config: Any) -> None:
        self.config = SimpleNamespace(**(dict(video_temporal_causal=False, sound_gen=False) | config))
        self.device = torch.device("cpu")
        self.calls: list[dict[str, Any]] = []

    def pack_input_sequence(self, plans: Any, tokens: Any, data: Any, timesteps: torch.Tensor) -> _Packed:
        self.calls.append(dict(plans=plans, tokens=tokens, data=data, timesteps=timesteps))
        return _Packed(tokens)


def _data(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = dict(batch_size=1, num_vision_items_per_sample=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def _plans(count: int = 1, *, has_sound: bool = False) -> list[SimpleNamespace]:
    return [SimpleNamespace(has_sound=has_sound) for _ in range(count)]


def _request(
    pipeline: _Pipeline,
    *,
    guidance: float = 1.5,
    batched_cfg: bool = False,
    data: Any = None,
    plans: Any = None,
    doubled: Any = None,
) -> tuple[pack_templates.PackTemplates, list[list[int]], list[list[int]], Any, Any]:
    cond_tokens, uncond_tokens = [[5, 6, 7]], [[5, 2]]
    plans = plans if plans is not None else _plans()
    data = data if data is not None else _data()
    templates = pack_templates.request_templates(
        pipeline,
        plans,
        data,
        cond_tokens=cond_tokens,
        uncond_tokens=uncond_tokens,
        guidance=guidance,
        batched_cfg=batched_cfg,
        doubled=doubled,
    )
    return templates, cond_tokens, uncond_tokens, plans, data


# ---- eligibility -----------------------------------------------------------------------------------------------


def test_the_eligibility_predicate_is_the_shared_transcription() -> None:
    assert pack_templates.can_reuse_pack_templates is text_kv_reuse.can_reuse_pack_templates


@pytest.mark.parametrize("case", ["editing", "temporal_causal", "sound"])
def test_an_ineligible_request_builds_nothing_and_selects_nothing(case: str) -> None:
    if case == "editing":
        pipeline, data, plans = _Pipeline(), _data(num_vision_items_per_sample=[2]), _plans()
    elif case == "temporal_causal":
        pipeline, data, plans = _Pipeline(video_temporal_causal=True), _data(), _plans()
    else:
        pipeline, data, plans = _Pipeline(sound_gen=True), _data(), _plans(has_sound=True)
    tokens_doubled = [[5, 6, 7], [5, 2]]
    templates, cond_tokens, uncond_tokens, _, _ = _request(
        pipeline, data=data, plans=plans, batched_cfg=True, doubled=(plans, tokens_doubled, data)
    )
    assert templates.eligible is False
    assert (templates.cond, templates.uncond, templates.batched) == (None, None, None)
    for tokens in (cond_tokens, uncond_tokens, tokens_doubled):
        assert templates.template_for(tokens) is None
        with templates.installed(pipeline):
            assert pack_templates.installed_template(pipeline, tokens) is None
    assert pipeline.calls == []  # nothing packed: the per-call path runs exactly as before


# ---- the build -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("guidance", "batched_cfg", "expected"),
    [
        (1.0, False, ("cond",)),
        (1.5, False, ("cond", "uncond")),
        (1.5, True, ("cond", "batched")),
        (1.0, True, ("cond", "batched")),
    ],
    ids=["unguided", "guided-sequential", "guided-batched", "unguided-batched"],
)
def test_the_branches_built_follow_the_original(guidance: float, batched_cfg: bool, expected: tuple[str, ...]) -> None:
    pipeline = _Pipeline()
    plans_doubled, tokens_doubled, data_doubled = _plans(2), [[5, 6, 7], [5, 2]], _data(batch_size=2)
    templates, cond_tokens, uncond_tokens, plans, data = _request(
        pipeline, guidance=guidance, batched_cfg=batched_cfg, doubled=(plans_doubled, tokens_doubled, data_doubled)
    )
    built = tuple(name for name in ("cond", "uncond", "batched") if getattr(templates, name) is not None)
    assert built == expected and templates.eligible is True
    assert len(pipeline.calls) == len(expected)
    for call in pipeline.calls:
        # :4225 / :4246: zero timesteps, one per sample, float32, on the host like every per-call pack.
        assert call["timesteps"].dtype == torch.float32 and call["timesteps"].device.type == "cpu"
        assert torch.equal(call["timesteps"], torch.zeros(call["data"].batch_size))
    # The executor's own objects are packed (no copy, no second doubling): plans / data for the sequential templates,
    # the doubled triple for the fused one (its token list is the identity the fused forward passes).
    by_tokens = {tuple(map(tuple, call["tokens"])): call for call in pipeline.calls}
    cond_call = by_tokens[((5, 6, 7),)]
    assert cond_call["plans"] == list(plans) and cond_call["data"] is data and cond_call["tokens"] is cond_tokens
    if "uncond" in expected:
        uncond_call = by_tokens[((5, 2),)]
        assert uncond_call["plans"] == list(plans) and uncond_call["data"] is data
        assert uncond_call["tokens"] is uncond_tokens
    if "batched" in expected:
        batched_call = by_tokens[((5, 6, 7), (5, 2))]
        assert batched_call["plans"] == list(plans_doubled) and batched_call["data"] is data_doubled
        assert batched_call["tokens"] is tokens_doubled and templates.batched_tokens is tokens_doubled
    else:
        assert templates.batched_tokens is None
    # Each template's layout metadata is prepared once, at the build (the original's ``to_cuda()``), never per call.
    built_templates = [template for template in (templates.cond, templates.uncond, templates.batched) if template]
    assert [template.prepared for template in built_templates] == [1] * len(expected)


def test_batched_cfg_without_the_doubled_objects_is_refused() -> None:
    with pytest.raises(ValueError, match="doubled plans, tokens and data"):
        _request(_Pipeline(), batched_cfg=True)


# ---- the selection and the scope -------------------------------------------------------------------------------


def test_the_selection_is_keyed_by_token_list_identity() -> None:
    templates, cond_tokens, uncond_tokens, _, _ = _request(_Pipeline())
    assert templates.template_for(cond_tokens) is templates.cond
    assert templates.template_for(uncond_tokens) is templates.uncond
    # An equal but distinct list is not the branch's list (:4349 ``tokens is cond_tokens``): the call packs per call.
    assert templates.template_for(list(cond_tokens)) is None and templates.template_for([[5, 6, 7]]) is None
    # An unguided request has no unconditional template: a peer-forced unconditional forward packs per call (:4353).
    unguided, cond_tokens, uncond_tokens, _, _ = _request(_Pipeline(), guidance=1.0)
    assert unguided.template_for(cond_tokens) is unguided.cond and unguided.template_for(uncond_tokens) is None
    tokens_doubled = [[5, 6, 7], [5, 2]]
    fused, cond_tokens, uncond_tokens, _, _ = _request(
        _Pipeline(), batched_cfg=True, doubled=(_plans(2), tokens_doubled, _data(batch_size=2))
    )
    assert fused.template_for(tokens_doubled) is fused.batched and fused.batched is not None
    assert fused.template_for(uncond_tokens) is None and fused.template_for(list(tokens_doubled)) is None


def test_the_installed_scope_is_request_local_and_restored_on_exit_and_error() -> None:
    pipeline = _Pipeline()
    templates, cond_tokens, _, _, _ = _request(pipeline)
    assert pack_templates.installed_template(pipeline, cond_tokens) is None  # outside a request scope: per-call pack
    with templates.installed(pipeline):
        assert pack_templates.installed_template(pipeline, cond_tokens) is templates.cond
        inner, inner_cond, _, _, _ = _request(_Pipeline())
        with inner.installed(pipeline):  # a nested scope sees its own templates and restores the outer ones
            assert pack_templates.installed_template(pipeline, inner_cond) is inner.cond
            assert pack_templates.installed_template(pipeline, cond_tokens) is None
        assert pack_templates.installed_template(pipeline, cond_tokens) is templates.cond
    assert pack_templates.installed_template(pipeline, cond_tokens) is None
    assert not hasattr(pipeline, "_pack_templates")  # nothing stays on the pipeline after the request (L2)
    with pytest.raises(RuntimeError, match="solver"):
        with templates.installed(pipeline):
            assert pipeline._pack_templates is templates
            raise RuntimeError("solver")
    assert not hasattr(pipeline, "_pack_templates")
    # A pipeline that already carried the attribute gets its previous value back, not a deletion.
    pipeline._pack_templates = None
    with templates.installed(pipeline):
        pass
    assert hasattr(pipeline, "_pack_templates") and pipeline._pack_templates is None


# ---- the refresh -----------------------------------------------------------------------------------------------


def test_copy_timestep_writes_in_place_in_the_template_dtype_and_takes_the_first_value() -> None:
    timesteps = torch.zeros(6, dtype=torch.float32)
    storage = timesteps.data_ptr()
    pack_templates.copy_timestep(timesteps, torch.full((1, 1), 0.7, dtype=torch.float64))
    assert timesteps.dtype == torch.float32 and timesteps.data_ptr() == storage
    torch.testing.assert_close(timesteps, torch.full((6,), 0.7, dtype=torch.float32))
    # A per-sample timestep column ``[B, 1]`` broadcasts its first entry (:3417 ``timestep_values[0]``).
    pack_templates.copy_timestep(timesteps, torch.tensor([[0.25], [0.5]]))
    assert torch.equal(timesteps, torch.full((6,), 0.25))
    # No timesteps (a modality without noisy tokens) and an empty tensor are left alone (:3413).
    pack_templates.copy_timestep(None, torch.tensor([[0.1]]))
    empty = torch.zeros(0)
    pack_templates.copy_timestep(empty, torch.tensor([[0.1]]))
    assert empty.numel() == 0


def test_copy_timestep_issues_no_device_to_host_transfer() -> None:
    """:3410 "without a device-to-host round trip": the body reads no scalar back (no ``.cpu()`` / ``.item()`` /
    ``float()`` / ``.tolist()``); the copy is a device-side ``copy_`` of an expanded view."""
    tree = ast.parse(inspect.getsource(pack_templates.copy_timestep))
    names = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert names.isdisjoint({"cpu", "item", "tolist", "float", "numpy"}), names
    assert {"copy_", "expand_as", "reshape", "to"} <= names


def test_refresh_touches_the_vision_timesteps_always_and_the_action_ones_with_noisy_actions() -> None:
    packed = _Packed([[1]], action=True)
    timestep = torch.tensor([[0.4]])
    assert pack_templates.refresh_timesteps(packed, timestep, noisy_actions=False) is packed
    assert torch.equal(packed.vision.timesteps, torch.full((6,), 0.4))
    assert torch.equal(packed.action.timesteps, torch.zeros(3))  # conditioning actions keep the template's timesteps
    pack_templates.refresh_timesteps(packed, torch.tensor([[0.9]]), noisy_actions=True)
    assert torch.equal(packed.vision.timesteps, torch.full((6,), 0.9))
    assert torch.equal(packed.action.timesteps, torch.full((3,), 0.9))
    # The original asserted the action modality exists when action noise is present (:3444).
    with pytest.raises(AssertionError, match="packed_sequence.action must exist"):
        pack_templates.refresh_timesteps(_Packed([[1]]), timestep, noisy_actions=True)
    # A vision-less template (none on this route) is tolerated as the original's ``if packed_sequence.vision``.
    no_vision = _Packed([[1]])
    no_vision.vision = None
    assert pack_templates.refresh_timesteps(no_vision, timestep, noisy_actions=False) is no_vision
