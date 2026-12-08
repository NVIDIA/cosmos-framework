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

"""Control items of ``MoTPipelineExecutor.generate_latents`` (RF-032-4 T2, the ``control=`` hooks).

The original Transfer batch packs ``[ctrl_1, ..., ctrl_N, target]`` as clean items ahead of the generated target
(``build_transfer_batch``, transfer.py:842-925) and, at ``control_guidance != 1.0``, runs the original model's
postprocess path every step: the conditional forward, the no-control forward on the target items while the interval is
active and the mix, then the unconditional forward on the same rank (transfer.py:1157-1262; omni_mot_model.py:4455-4499).
These CPU tests pin, on the sibling tests' tiny composition (causal fake VAE with temporal stride 4, recording
denoiser, fake chat tokenizer):

* the items and the whole target are encoded once each, packed in order with the control weights and view counts, and
  only the target is returned; the target's conditioning and shared grid come from the request;
* the forward sequence per step (cond, no-control while active, uncond), the no-control pack's targets-only state, the
  interval gate, the cache branch declaration, and the velocity composition of the original;
* ``control_guidance == 1.0`` runs the ordinary paths with N+1 items; batched CFG is off for control batches;
* the text-guidance-0 refusal, the exclusivity guards, and the untouched vision-only call.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot import control_generation
from cosmos_framework.trainer.pipelines.mot import executor as executor_module
from cosmos_framework.trainer.pipelines.mot.editing_items_regression_test import (
    _encode_shapes,
    _forward_count,
    _record_packs,
    _record_velocities,
)
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    REFERENCE_ATOL,
    REFERENCE_T2V_LATENT,
)
from cosmos_framework.trainer.pipelines.mot.video_prefix_conditioning_regression_test import (
    COMMON,
    HEIGHT,
    T2V_REQUEST,
    WIDTH,
    _build_executor,
    _config,
    _Denoiser,
    _image,
    _snapshot,
    _TextTokenizer,
    _VideoTokenizer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# The sibling fake VAE already applies the temporal stride 4: 5 pixel frames encode to 1 + (5 - 1) // 4 == 2 latent
# frames, the generation's latent frame count, so a 5-frame control target passes the frame-count check.
REQUEST: dict[str, Any] = dict(T2V_REQUEST, num_frames=5)
TARGET_LATENT_SHAPE = (1, 2, 2, HEIGHT // 16, WIDTH // 16)


class _ContextDenoiser(_Denoiser):
    """The recording denoiser plus one term shared by every item of a pack (the summed means of its vision tokens), so
    a target's velocity depends on the control items packed with it, as through the real network's joint attention."""

    def forward(
        self,
        packed_seq: PackedSequence,
        *,
        memory: Any = None,
        video_temporal_causal: bool | None = None,
        **forward_options: Any,
    ) -> dict[str, Any]:
        # The mother's executor now hands the denoiser its CP options (correct_cp_gradients, bounded_cp_output_gather); the
        # recording base accepts them, this stand-in forwards them unchanged (test-only; T3 restack of T2).
        out = super().forward(packed_seq, memory=memory, video_temporal_causal=video_temporal_causal, **forward_options)
        assert packed_seq.vision is not None
        context = torch.stack([value.float().mean() for value in packed_seq.vision.tokens]).sum() * 0.01  # []
        out["preds_vision"] = [value + context for value in out["preds_vision"]]  # [C,T,h,w]
        return out


def _build_context_executor(path: Path) -> MoTPipelineExecutor:
    snapshot = _snapshot(path)
    return build_mot_inference_executor(
        _ContextDenoiser(), _VideoTokenizer(), _TextTokenizer(), snapshot, config=_config(snapshot, fixed_step=False)
    )


def _control(
    *,
    n_controls: int = 2,
    t: int = 5,
    h: int = HEIGHT,
    w: int = WIDTH,
    cg: float = 1.0,
    interval: tuple[float, float] | None = None,
    cond: int = 0,
) -> dict[str, Any]:
    """One control request: bf16 ``[3,T,H,W]`` items and target, as the request layer hands them over."""
    items = [torch.full((3, t, h, w), 0.25 * (i + 1), dtype=torch.bfloat16) for i in range(n_controls)]
    target = torch.zeros(3, t, h, w, dtype=torch.bfloat16)
    return {
        "items": items,
        "weights": [1.0 / n_controls] * n_controls,
        "target": target,
        "condition_frame_indexes": list(range(cond)),
        "share_vision_temporal_positions": True,
        "control_guidance": cg,
        "control_guidance_interval": interval,
    }


def _generate(executor: MoTPipelineExecutor, **overrides: Any) -> list[torch.Tensor]:
    """Run one single-prompt request and return its latents, one [1,C,T,h,w] per prompt."""
    options = COMMON | REQUEST | overrides
    prompts = options.pop("prompts")
    executor.pipeline.net.calls.clear()
    executor.pipeline.video_tokenizer.encode_shapes.clear()
    executor.pipeline.video_tokenizer.encode_inputs.clear()
    return executor.generate_latents(prompts, **options)


def _tracing_sampler(executor: MoTPipelineExecutor, outputs: list[list[torch.Tensor]]) -> Any:
    """The default solver with its velocity function observed: every returned per-sample stream is recorded."""
    solver = executor.sampler

    def run(velocity_fn: Any, noise: list[torch.Tensor], **options: Any) -> list[torch.Tensor]:
        def tracing(latent: list[torch.Tensor], timestep: torch.Tensor) -> list[torch.Tensor]:
            velocity = velocity_fn(latent, timestep)
            outputs.append([stream.clone() for stream in velocity])
            return velocity

        return solver(tracing, noise, **options)

    return run


def _uncond_tokens(executor: MoTPipelineExecutor) -> list[list[int]]:
    return [executor.pipeline.tokenize_caption("", system_prompt=None)]


def test_control_items_become_clean_items_before_the_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    velocities = _record_velocities(monkeypatch, executor)
    request = _control()

    latents = _generate(executor, guidance=1.0, control=[request])

    # Two controls and the whole target, each encoded once as a whole clip in float32; no prefix encode.
    assert _encode_shapes(executor) == [(1, 3, 5, HEIGHT, WIDTH)] * 3
    pixels = [*request["items"], request["target"]]
    inputs = executor.pipeline.video_tokenizer.encode_inputs
    assert all(value.dtype == torch.float32 for value in inputs)
    assert all(torch.equal(value, item.to(torch.float32)[None]) for value, item in zip(inputs, pixels, strict=True))
    # One forward per step (guidance 1.0, control_guidance 1.0).
    assert _forward_count(executor) == COMMON["num_steps"]

    mask_pack = packs[0]
    assert mask_pack.data.num_vision_items_per_sample == [3]
    assert mask_pack.packed.num_vision_items_per_sample == [3]
    assert mask_pack.data.control_weights == [[0.5, 0.5]]
    assert mask_pack.data.num_views_per_vision_item == [1, 1, 1]
    (plan,) = mask_pack.plans
    assert plan.condition_frame_indexes_vision == []
    assert plan.share_vision_temporal_positions is True
    # [ctrl_1, ctrl_2, target] as clean latents in packing order, the target encoded whole.
    reference = _VideoTokenizer()
    expected = [reference.encode(item.to(torch.float32)[None]) for item in pixels]
    assert len(mask_pack.data.x0_tokens_vision) == 3
    assert all(
        torch.equal(value, clean) for value, clean in zip(mask_pack.data.x0_tokens_vision, expected, strict=True)
    )
    assert mask_pack.packed.vision is not None
    masks = mask_pack.packed.vision.condition_mask
    assert torch.equal(masks[0], torch.ones_like(masks[0]))
    assert torch.equal(masks[1], torch.ones_like(masks[1]))
    assert torch.equal(masks[2], torch.zeros_like(masks[2]))
    # Every forward packs the three items; the clean control items carry zero velocity.
    assert all(call.data.num_vision_items_per_sample == [3] for call in packs[1:])
    assert all(len(step) == 3 for step in velocities)
    assert all(torch.equal(step[0], torch.zeros_like(step[0])) for step in velocities)
    assert all(torch.equal(step[1], torch.zeros_like(step[1])) for step in velocities)
    # Only the target is returned.
    (latent,) = latents
    assert tuple(latent.shape) == TARGET_LATENT_SHAPE
    assert torch.isfinite(latent).all()


def test_control_cfg_adds_the_no_control_forward_after_the_conditional_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    mixes: list[tuple[list[int], float]] = []
    real_mix = control_generation.mix_control_velocities

    def recording_mix(conditional: Any, no_control: Any, target_indexes: Any, effective: float) -> Any:
        mixes.append((list(target_indexes), effective))
        return real_mix(conditional, no_control, target_indexes, effective)

    monkeypatch.setattr(control_generation, "mix_control_velocities", recording_mix)

    # Unguided text: per step the conditional forward, then the no-control forward with the same tokens.
    _generate(executor, num_steps=3, guidance=1.0, control=[_control(cg=1.5)])
    assert _forward_count(executor) == 2 * 3
    cond_tokens = packs[0].text
    step_packs = packs[1:]
    assert len(step_packs) == 2 * 3
    for full, no_control in zip(step_packs[0::2], step_packs[1::2], strict=True):
        assert full.text == no_control.text == cond_tokens
        assert full.data.num_vision_items_per_sample == [3]
        assert full.data.control_weights == [[0.5, 0.5]]
        # The original's targets-only state (transfer.py:1071-1153): one item, no item counts, no weights.
        assert no_control.data.num_vision_items_per_sample is None
        assert no_control.data.control_weights is None
        assert len(no_control.data.x0_tokens_vision) == 1
        assert torch.equal(no_control.data.x0_tokens_vision[0], full.data.x0_tokens_vision[-1])
        assert no_control.data.num_views_per_vision_item == [1]
        (plan,) = no_control.plans
        assert plan.share_vision_temporal_positions is False
        assert plan.condition_frame_indexes_vision == []
        assert torch.equal(no_control.timesteps, full.timesteps)
    # The mix on the target item with the unguided step's effective scale 1 + (1.5 - 1) / 1.0.
    assert mixes == [([2], 1.5)] * 3

    # Guided text: cond, no-control, then the unconditional forward on this rank; the effective scale compensates
    # the text CFG (1 + (1.5 - 1) / 3.0).
    packs.clear()
    mixes.clear()
    _generate(executor, num_steps=2, guidance=3.0, control=[_control(cg=1.5)])
    assert _forward_count(executor) == 3 * 2
    uncond_tokens = _uncond_tokens(executor)
    assert uncond_tokens != cond_tokens
    assert [call.text for call in packs[1:]] == [cond_tokens, cond_tokens, uncond_tokens] * 2
    assert [call.data.num_vision_items_per_sample for call in packs[1:]] == [[3], None, [3]] * 2
    assert mixes == [([2], 1.0 + 0.5 / 3.0)] * 2

    # Text guidance outside its interval on every step: the step's text scale is 1.0 (omni_mot_model.py:4479), so the
    # mix keeps the full control increment and no unconditional forward runs.
    packs.clear()
    mixes.clear()
    _generate(executor, num_steps=2, guidance=3.0, guidance_interval=(2000.0, 3000.0), control=[_control(cg=1.5)])
    assert _forward_count(executor) == 2 * 2
    assert [call.text for call in packs[1:]] == [cond_tokens, cond_tokens] * 2
    assert mixes == [([2], 1.5)] * 2


def test_control_cfg_velocity_is_the_originals_composition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """omni_mot_model.py:4476-4499 with transfer.py:1228-1258: ``mixed = nc + eff * (full - nc)`` on the target item,
    then text CFG ``u + g * (mixed - u)`` over the sample stream; the clean control items stay at zero velocity."""
    executor = _build_context_executor(tmp_path)
    forwards = _record_velocities(monkeypatch, executor)
    returned: list[list[torch.Tensor]] = []
    guidance, control_scale = 3.0, 1.5
    _generate(
        executor,
        num_steps=2,
        guidance=guidance,
        control=[_control(cg=control_scale)],
        sampler=_tracing_sampler(executor, returned),
    )
    assert len(forwards) == 3 * 2 and len(returned) == 2
    effective = 1.0 + (control_scale - 1.0) / guidance
    for step, (stream,) in enumerate(returned):
        full, (no_control,), uncond = forwards[3 * step : 3 * step + 3]
        mixed = [full[0], full[1], no_control + effective * (full[2] - no_control)]
        conditional, unconditional = torch.cat(mixed), torch.cat(uncond)
        assert torch.equal(stream, unconditional + guidance * (conditional - unconditional))
        assert not torch.equal(stream, unconditional + guidance * (torch.cat(full) - unconditional))


def test_control_cfg_velocity_with_normalize_cfg_rescales_against_the_mixed_conditional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """omni_mot_model.py:4491-4499 after the control mix: ``v * (||c|| / (||v|| + 1e-8)).clamp(0, 1)`` with ``c`` the
    mixed conditional sample stream and ``v = u + g * (c - u)``."""
    executor = _build_context_executor(tmp_path)
    forwards = _record_velocities(monkeypatch, executor)
    returned: list[list[torch.Tensor]] = []
    guidance, control_scale = 3.0, 1.5
    _generate(
        executor,
        num_steps=2,
        guidance=guidance,
        normalize_cfg=True,
        control=[_control(cg=control_scale)],
        sampler=_tracing_sampler(executor, returned),
    )
    assert len(forwards) == 3 * 2 and len(returned) == 2
    effective = 1.0 + (control_scale - 1.0) / guidance
    for step, (stream,) in enumerate(returned):
        full, (no_control,), uncond = forwards[3 * step : 3 * step + 3]
        assert not torch.equal(no_control, full[2])
        mixed = [full[0], full[1], no_control + effective * (full[2] - no_control)]
        conditional, unconditional = torch.cat(mixed), torch.cat(uncond)
        guided = unconditional + guidance * (conditional - unconditional)
        expected = guided * (torch.norm(conditional) / (torch.norm(guided) + 1e-8)).clamp(min=0.0, max=1.0)
        assert torch.equal(stream, expected)
        assert not torch.equal(stream, guided)


def test_control_cfg_interval_gates_the_extra_forward(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    steps: list[tuple[int, bool, dict[str, Any]]] = []

    def begin_step(step_index: int, needs_guidance: bool, **kwargs: Any) -> None:
        steps.append((step_index, needs_guidance, kwargs))

    # The diffusion cache's step hook (diffusion_cache_setup.begin_cache_step bound to a cache).
    monkeypatch.setattr(executor.pipeline, "_diffusion_cache_begin_step", begin_step, raising=False)

    # Always active: the step timesteps of the three conditional forwards.
    _generate(executor, num_steps=3, guidance=1.0, control=[_control(cg=1.5)])
    timesteps = [float(call.timesteps[0, 0]) for call in packs[1::2]]
    assert len(timesteps) == 3 and timesteps[0] > timesteps[1] > timesteps[2]
    assert [kwargs["cfg_branches"] for _, _, kwargs in steps] == [("cond_no_control",)] * 3

    # Only the middle step lies strictly inside the interval: one no-control forward.
    lo, hi = (timesteps[1] + timesteps[2]) / 2, (timesteps[0] + timesteps[1]) / 2
    packs.clear()
    steps.clear()
    _generate(executor, num_steps=3, guidance=1.0, control=[_control(cg=1.5, interval=(lo, hi))])
    assert _forward_count(executor) == 3 + 1
    assert [call.data.num_vision_items_per_sample for call in packs[1:]] == [[3], [3], None, [3]]
    # The cache sees the branch only on the active step, no CFG-parallel rank and no batched pathway (D-T2-7).
    assert [index for index, _, _ in steps] == [0, 1, 2]
    assert [kwargs["cfg_branches"] for _, _, kwargs in steps] == [(), ("cond_no_control",), ()]
    assert all(kwargs["cfgp_rank"] is None and kwargs["batched_cfg"] is False for _, _, kwargs in steps)
    assert all(needs_guidance is False for _, needs_guidance, _ in steps)


def test_a_control_batch_with_unit_control_guidance_runs_the_ordinary_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    steps: list[dict[str, Any]] = []
    monkeypatch.setattr(
        executor.pipeline,
        "_diffusion_cache_begin_step",
        lambda step_index, needs_guidance, **kwargs: steps.append(kwargs),
        raising=False,
    )

    _generate(executor, num_steps=2, guidance=3.0, control=[_control(cg=1.0)])

    assert _forward_count(executor) == 2 * 2
    cond_tokens = packs[0].text
    assert [call.text for call in packs[1:]] == [cond_tokens, _uncond_tokens(executor)] * 2
    # Both guidance branches pack the N+1 items; no targets-only pack.
    assert all(call.data.num_vision_items_per_sample == [3] for call in packs)
    assert all(call.data.control_weights == [[0.5, 0.5]] for call in packs)
    assert [kwargs["cfg_branches"] for kwargs in steps] == [(), ()]


def test_batched_cfg_is_off_for_a_control_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _build_executor(tmp_path)
    doubled: list[int] = []
    real_doubled_context = executor_module.doubled_context

    def spy(plans: Any, data: Any) -> Any:
        doubled.append(len(plans))
        return real_doubled_context(plans, data)

    monkeypatch.setattr(executor_module, "doubled_context", spy)

    # The spy sees the vision-only batched request (the control of this test).
    _generate(executor, num_steps=2, guidance=3.0, use_batched_cfg=True)
    assert doubled == [1]
    assert _forward_count(executor) == 2

    doubled.clear()
    _generate(executor, num_steps=2, guidance=3.0, use_batched_cfg=True, control=[_control(cg=1.0)])
    assert doubled == []
    assert _forward_count(executor) == 2 * 2

    _generate(executor, num_steps=2, guidance=3.0, use_batched_cfg=True, control=[_control(cg=1.5)])
    assert doubled == []
    assert _forward_count(executor) == 3 * 2


def test_text_guidance_zero_with_control_cfg_is_refused(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    with pytest.raises(ValueError, match="text guidance scale 0.0"):
        _generate(executor, num_steps=2, guidance=0.0, control=[_control(cg=1.5)])
    # Refused on the first active step after its conditional forward, before the no-control one (transfer.py:1222).
    assert _forward_count(executor) == 1
    # Outside the interval the step returns the conditional velocity before the scale is read (transfer.py:1219-1226).
    (latent,) = _generate(executor, num_steps=2, guidance=0.0, control=[_control(cg=1.5, interval=(2000.0, 3000.0))])
    assert tuple(latent.shape) == TARGET_LATENT_SHAPE


def test_controls_are_exclusive_with_prefix_editing_action_and_sound(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    source = torch.zeros(3, 5, HEIGHT, WIDTH)
    conditioning = "^" + re.escape("Control requests are exclusive with conditioning images and editing sources.") + "$"
    generation = "^" + re.escape("Control requests are exclusive with action and sound generation.") + "$"
    sound = [{"audio": torch.zeros(2, 40), "condition_frame_indexes_sound": []}]
    refusals: list[tuple[str, dict[str, Any]]] = [
        (conditioning, {"control": [_control()], "conditioning_images": [_image()]}),
        (conditioning, {"control": [_control()], "editing_sources": [source]}),
        (generation, {"control": [_control()], "sound": sound}),
        (generation, {"control": [_control()], "action": [{}]}),
        ("matching lengths", {"control": [_control(), _control()]}),
    ]
    for message, options in refusals:
        with pytest.raises(ValueError, match=message):
            _generate(executor, **options)
        # Refused before any encode or forward (``_generate`` clears both spies per call).
        assert _encode_shapes(executor) == []
        assert _forward_count(executor) == 0


def test_control_item_and_target_errors(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    with pytest.raises(ValueError, match=r"^Control items must be normalized floating tensors shaped \[3,T,H,W\]"):
        _generate(executor, control=[_control(h=HEIGHT // 2)])
    # A 9-frame target encodes to 3 latent frames; the generation has 2.
    with pytest.raises(ValueError, match="^The control target must have the generation's frame count."):
        _generate(executor, control=[_control(t=9)])


def test_conditioned_target_uses_the_request_indexes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    request = _control(cond=1)
    request["target"][:, 0] = 0.5  # the conditioning frame of the target (latent frame 0 is pixel frame 0)

    (latent,) = _generate(executor, conditioning_images=[None], control=[request])

    (plan,) = packs[0].plans
    assert plan.condition_frame_indexes_vision == [0]
    assert packs[0].packed.vision is not None
    target_mask = packs[0].packed.vision.condition_mask[-1]  # [T,1,1], one entry per latent frame
    assert tuple(target_mask.shape) == (2, 1, 1)
    assert target_mask.flatten().tolist() == [1.0, 0.0]  # latent frame 0 clean, frame 1 generated
    clean = _VideoTokenizer().encode(request["target"].to(torch.float32)[None])  # [1,2,2,h,w]
    assert torch.equal(packs[0].data.x0_tokens_vision[-1], clean)
    # The conditioned latent frame stays on its clean value; the generated one moves.
    torch.testing.assert_close(latent[:, :, 0], clean[:, :, 0], rtol=0.0, atol=1e-6)
    assert (latent[:, :, 1] - clean[:, :, 1]).abs().max() > 1e-2


def test_vision_only_call_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    (plain,) = _generate(executor)
    forwards = _forward_count(executor)
    assert _encode_shapes(executor) == []
    assert packs[0].data.num_vision_items_per_sample is None
    assert packs[0].data.control_weights is None
    expected = torch.tensor(REFERENCE_T2V_LATENT, dtype=torch.float32).reshape(plain.shape)  # [1,C,T,h,w]
    torch.testing.assert_close(plain, expected, rtol=0.0, atol=REFERENCE_ATOL)
    for control in (None, [None]):
        packs.clear()
        (latent,) = _generate(executor, control=control)
        assert torch.equal(latent, plain)
        assert _forward_count(executor) == forwards
        assert _encode_shapes(executor) == []
        assert all(call.data.num_vision_items_per_sample is None for call in packs)
        assert all(call.data.control_weights is None for call in packs)
