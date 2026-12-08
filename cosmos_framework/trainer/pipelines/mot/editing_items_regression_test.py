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

"""Editing-source vision items of ``MoTPipelineExecutor.generate_latents`` (RF-032-2).

The original image and video editing paths pack TWO vision items per sample: the
source media as a fully clean item followed by the generated target
(``build_image_edit_batch`` / ``build_video_edit_batch``; the packer's
``resolve_item_condition_frames`` marks every frame of all but the last item
clean). The executor reproduces that layout through the additive keywords
``editing_sources`` and ``share_vision_temporal_positions``. These CPU tests pin:

* the default path (T2I, T2V, I2V, V2V prefix) is unchanged, byte for byte, with
  and without the new keywords, and still matches the recorded reference latents;
* an image source is encoded exactly once and packed as item 0 with
  ``num_vision_items_per_sample=[2]``; the generated item starts from zeros and is
  the only latent returned; the source stream carries zero velocity and ends on
  its clean latent (exact under the fixed-step solver, float32-close under UniPC);
* a video source shares the target's temporal mRoPE grid when requested and packs
  with equal latent frame counts;
* the sample seed is repeated per item for the initial noise, as the original did,
  timesteps stay per SAMPLE in every packer call, and the solver runs ONE stream
  per sample holding its items concatenated in packing order (the original
  ``initial_noise.append(torch.cat(parts))``), seeded once per sample; under the
  fixed-step SDE solver, which re-seeds and draws fresh noise over the whole
  stream, the generated item therefore receives the original ``randn(2N)[N:]``
  and the latent reproduces the original step arithmetic bitwise;
* a single-frame item's mRoPE positions do not depend on ``fps_vision``, which is
  why the per-sample fps is kept for image editing although the original batch
  carried none;
* the error surface.

The fixtures are those of the sibling prefix-conditioning test: a causal fake VAE
that records every ``encode`` input shape, a per-token deterministic denoiser and
a fake chat tokenizer, composed through the public factory.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
from cosmos_framework.inference.preprocessing.batching import distilled_sampling_options
from cosmos_framework.runtime.device import arch_invariant_rand
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    REFERENCE_ATOL,
    REFERENCE_T2I_LATENT,
    REFERENCE_T2V_LATENT,
)
from cosmos_framework.trainer.pipelines.mot.video_prefix_conditioning_regression_test import (
    COMMON,
    HEIGHT,
    SUPER_4STEP_T_LIST,
    T2I_REQUEST,
    T2V_REQUEST,
    V2V_REQUEST,
    WIDTH,
    _build_executor,
    _image,
    _prefix,
    _VideoTokenizer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

I2I_REQUEST: dict[str, Any] = dict(prompts=["make the ball blue"], seed=[7], num_frames=1)
VEDIT_REQUEST: dict[str, Any] = dict(prompts=["make the ball blue"], seed=[11], num_frames=9)  # 3 latent frames
I2I_LATENT_SHAPE = (1, 2, 1, 2, 2)
VEDIT_LATENT_SHAPE = (1, 2, 3, 2, 2)


@dataclasses.dataclass
class _PackCall:
    """One ``MoTPipeline._pack`` call as the executor issued it."""

    plans: list[SequencePlan]
    text: list[list[int]]
    data: GenerationDataClean
    timesteps: torch.Tensor  # [B] for the mask pack, [B,1] inside velocity_fn
    packed: PackedSequence


@dataclasses.dataclass
class _SamplerCall:
    """One solver call: the initial per-item streams, the options and the final streams."""

    noise: list[torch.Tensor]  # one flattened stream per sample, its items concatenated
    options: dict[str, Any]
    results: list[torch.Tensor]


def _record_packs(monkeypatch: pytest.MonkeyPatch, executor: MoTPipelineExecutor) -> list[_PackCall]:
    """Capture plans, data, timesteps and the packed sequence of every ``_pack`` call."""
    recorded: list[_PackCall] = []
    original = executor.pipeline._pack

    def recording(plans: list[SequencePlan], text: list[list[int]], data: GenerationDataClean, timesteps: Any) -> Any:
        packed = original(plans, text, data, timesteps)
        recorded.append(_PackCall(list(plans), [list(ids) for ids in text], data, timesteps.clone(), packed))
        return packed

    monkeypatch.setattr(executor.pipeline, "_pack", recording)
    return recorded


def _record_sampler(monkeypatch: pytest.MonkeyPatch, executor: MoTPipelineExecutor) -> list[_SamplerCall]:
    """Wrap the cached solver so the per-item initial noise, options and results are observable."""
    recorded: list[_SamplerCall] = []
    choice = distilled_sampling_options(executor)
    original = choice["sampler"] if "sampler" in choice else executor.sampler  # source-selected cached solver
    original_call = original.__call__

    def recording(velocity_fn: Any, noise: list[torch.Tensor], **options: Any) -> list[torch.Tensor]:
        initial = [stream.clone() for stream in noise]
        results = original_call(velocity_fn, noise, **options)
        recorded.append(_SamplerCall(initial, dict(options), [stream.clone() for stream in results]))
        return results

    if isinstance(original, FixedStepSampler):
        class_call = type(original).__call__

        def fixed_call(
            solver: FixedStepSampler, velocity_fn: Any, noise: list[torch.Tensor], **options: Any
        ) -> list[torch.Tensor]:
            if solver is original:
                return recording(velocity_fn, noise, **options)
            return class_call(solver, velocity_fn, noise, **options)

        monkeypatch.setattr(type(original), "__call__", fixed_call)
    else:
        monkeypatch.setattr(executor, "_sampler", recording)
    return recorded


def _record_velocities(monkeypatch: pytest.MonkeyPatch, executor: MoTPipelineExecutor) -> list[list[torch.Tensor]]:
    """Capture the per-item velocities ``MoTPipeline._velocity`` returns on every forward."""
    recorded: list[list[torch.Tensor]] = []
    original = executor.pipeline._velocity

    def recording(*args: Any, **kwargs: Any) -> list[torch.Tensor]:
        velocity = original(*args, **kwargs)
        recorded.append([stream.clone() for stream in velocity])
        return velocity

    monkeypatch.setattr(executor.pipeline, "_velocity", recording)
    return recorded


def _sample(executor: MoTPipelineExecutor, request: dict[str, Any], **overrides: Any) -> list[torch.Tensor]:
    """Run one request and return its latents, one [1,C,T,h,w] per prompt."""
    options = COMMON | request | overrides
    options.update(distilled_sampling_options(executor))
    prompts = options.pop("prompts")
    executor.pipeline.net.calls.clear()
    executor.pipeline.video_tokenizer.encode_shapes.clear()
    return executor.generate_latents(prompts, **options)


def _one(executor: MoTPipelineExecutor, request: dict[str, Any], **overrides: Any) -> torch.Tensor:
    (latent,) = _sample(executor, request, **overrides)  # [1,C,T,h,w]
    return latent


def _forward_count(executor: MoTPipelineExecutor) -> int:
    return len(executor.pipeline.net.calls)


def _encode_shapes(executor: MoTPipelineExecutor) -> list[tuple[int, ...]]:
    return list(executor.pipeline.video_tokenizer.encode_shapes)


def _source(frames: int, seed: int) -> torch.Tensor:
    """Deterministic source media [3,frames,H,W] in [-1,1] at the generation size."""
    return _prefix(frames, seed=seed)  # [3,T,H,W]


def _vision_positions(packed: PackedSequence) -> list[torch.Tensor]:
    """Per-item mRoPE position blocks ``[3, tokens]`` of the packed vision stream."""
    assert packed.vision is not None
    positions = packed.position_ids[:, packed.vision.sequence_indexes]  # [3,N_vision]
    blocks: list[torch.Tensor] = []
    cursor = 0
    for shape in packed.vision.token_shapes:
        count = 1
        for extent in shape:
            count *= extent
        blocks.append(positions[:, cursor : cursor + count])  # [3,tokens]
        cursor += count
    assert cursor == positions.shape[1]
    return blocks


@pytest.mark.parametrize("fixed_step", [False, True], ids=["unipc", "fixed_step"])
def test_default_path_is_unchanged_with_and_without_the_editing_keywords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_step: bool
) -> None:
    executor = _build_executor(tmp_path, fixed_step=fixed_step)
    packs = _record_packs(monkeypatch, executor)
    sampler_calls = _record_sampler(monkeypatch, executor)
    prefix = _source(5, seed=0)  # [3,5,H,W]
    requests: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (T2I_REQUEST, {}),
        (T2V_REQUEST, {}),
        (T2V_REQUEST, {"conditioning_images": [_image()]}),
        (V2V_REQUEST, {"conditioning_images": [prefix], "condition_frame_indexes_vision": [[0, 1]]}),
    ]
    latents: list[torch.Tensor] = []
    for request, conditioning in requests:
        plain = _one(executor, request, **conditioning)  # [1,C,T,h,w]
        latents.append(plain)
        plain_encodes = _encode_shapes(executor)
        plain_forwards = _forward_count(executor)
        plain_packs = [call for call in packs]
        packs.clear()
        # One solver stream per sample, seeded by the sample seed, and no item counts.
        assert sampler_calls[-1].options["seed"] == request["seed"]
        assert len(sampler_calls[-1].noise) == 1
        assert all(call.data.num_vision_items_per_sample is None for call in plain_packs)
        assert all(call.packed.num_vision_items_per_sample is None for call in plain_packs)
        assert all(not plan.share_vision_temporal_positions for call in plain_packs for plan in call.plans)
        # The mask pack and every velocity pack receive one timestep per sample.
        assert plain_packs[0].timesteps.shape == (1,)
        assert all(call.timesteps.shape == (1, 1) for call in plain_packs[1:])

        for keywords in (
            {"editing_sources": None, "share_vision_temporal_positions": False},
            {"editing_sources": [None], "share_vision_temporal_positions": True},
        ):
            explicit = _one(executor, request, **conditioning, **keywords)  # [1,C,T,h,w]
            assert torch.equal(explicit, plain), keywords
            assert _encode_shapes(executor) == plain_encodes
            assert _forward_count(executor) == plain_forwards
            assert all(call.data.num_vision_items_per_sample is None for call in packs)
            # Without a source the shared-grid request is a no-op on single-item samples, as in the packer.
            assert all(not plan.share_vision_temporal_positions for call in packs for plan in call.plans)
            packs.clear()

    if not fixed_step:
        for latent, reference in ((latents[0], REFERENCE_T2I_LATENT), (latents[1], REFERENCE_T2V_LATENT)):
            expected = torch.tensor(reference, dtype=torch.float32).reshape(latent.shape)  # [1,C,T,h,w]
            torch.testing.assert_close(latent, expected, rtol=0.0, atol=REFERENCE_ATOL)


def test_image_edit_source_is_a_clean_item_ahead_of_the_generated_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    sampler_calls = _record_sampler(monkeypatch, executor)
    velocities = _record_velocities(monkeypatch, executor)
    source = _source(1, seed=3)  # [3,1,H,W]
    clean = _VideoTokenizer().encode(source[None])  # [1,2,1,h,w]
    assert tuple(clean.shape) == I2I_LATENT_SHAPE

    generated = _one(executor, I2I_REQUEST, editing_sources=[source])  # [1,C,1,h,w]
    assert tuple(generated.shape) == I2I_LATENT_SHAPE
    assert generated.dtype == torch.float32
    assert torch.isfinite(generated).all()
    # The source is encoded exactly once, as a whole clip; the target is never encoded.
    assert _encode_shapes(executor) == [(1, 3, 1, HEIGHT, WIDTH)]
    assert _forward_count(executor) == 2 * COMMON["num_steps"]

    # Layout of the mask pack: [source, target] with explicit item counts, an empty
    # plan (the packer marks every frame of item 0 clean), no shared grid for images.
    mask_pack = packs[0]
    assert mask_pack.data.num_vision_items_per_sample == [2]
    assert mask_pack.packed.num_vision_items_per_sample == [2]
    assert mask_pack.data.is_image_batch
    assert len(mask_pack.data.x0_tokens_vision) == 2
    assert torch.equal(mask_pack.data.x0_tokens_vision[0], clean)
    assert tuple(mask_pack.data.x0_tokens_vision[1].shape) == I2I_LATENT_SHAPE
    assert torch.equal(mask_pack.data.x0_tokens_vision[1], torch.zeros(I2I_LATENT_SHAPE))
    assert [plan.condition_frame_indexes_vision for plan in mask_pack.plans] == [[]]
    assert [plan.share_vision_temporal_positions for plan in mask_pack.plans] == [False]
    assert mask_pack.packed.vision is not None
    condition_masks = mask_pack.packed.vision.condition_mask
    assert len(condition_masks) == 2
    assert torch.equal(condition_masks[0], torch.ones_like(condition_masks[0]))
    assert torch.equal(condition_masks[1], torch.zeros_like(condition_masks[1]))
    # Timesteps stay per SAMPLE: one entry for the two-item sample in every packer call.
    assert mask_pack.timesteps.shape == (1,)
    assert all(call.timesteps.shape == (1, 1) for call in packs[1:])
    assert all(len(call.data.x0_tokens_vision) == 2 for call in packs[1:])
    assert all(tuple(mask_pack.data.fps_vision.shape) == (1,) for _ in [0])

    # One solver stream per SAMPLE seeded once, holding [source | target] as the original
    # concatenated them: item 0 starts on its clean latent and item 1 on the seeded noise
    # of the SAME sample seed (original omni_mot_model seed_dict repeats it per item).
    size = clean.numel()
    (solver,) = sampler_calls
    assert solver.options["seed"] == [7]
    assert len(solver.noise) == 1
    assert solver.noise[0].shape == (2 * size,)
    assert torch.equal(solver.noise[0][:size], clean.reshape(-1))
    expected_noise = arch_invariant_rand(I2I_LATENT_SHAPE, torch.float32, executor.pipeline.device, 7)
    assert torch.equal(solver.noise[0][size:], expected_noise.reshape(-1))
    # The source item carries zero velocity at every forward; the target item does not.
    assert len(velocities) == 2 * COMMON["num_steps"]
    assert all(len(step) == 2 for step in velocities)
    assert all(torch.equal(step[0], torch.zeros_like(step[0])) for step in velocities)
    assert all(not torch.equal(step[1], torch.zeros_like(step[1])) for step in velocities)
    # Only the generated item is returned; the source part of the stream ends on its clean latent.
    assert torch.equal(generated, solver.results[0][size:].reshape(I2I_LATENT_SHAPE))
    torch.testing.assert_close(solver.results[0][:size].reshape(I2I_LATENT_SHAPE), clean, rtol=0.0, atol=1e-6)
    assert not torch.equal(generated, clean)
    assert (generated - clean).abs().max() > 1e-2

    # The same request is bit-reproducible; another seed moves the generated item only.
    assert torch.equal(_one(executor, I2I_REQUEST, editing_sources=[source]), generated)
    other = _one(executor, I2I_REQUEST, editing_sources=[source], seed=[8])  # [1,C,1,h,w]
    assert not torch.equal(other, generated)
    assert sampler_calls[-1].options["seed"] == [8]
    assert torch.equal(sampler_calls[-1].noise[0][:size], clean.reshape(-1))

    # The fixed-step solver re-imposes the clean entries after every step: exact, no CFG.
    fixed = _build_executor(tmp_path / "fixed", fixed_step=True)
    fixed_calls = _record_sampler(monkeypatch, fixed)
    exact = _one(fixed, I2I_REQUEST, editing_sources=[source])  # [1,C,1,h,w]
    assert _encode_shapes(fixed) == [(1, 3, 1, HEIGHT, WIDTH)]
    assert _forward_count(fixed) == len(SUPER_4STEP_T_LIST)
    assert tuple(exact.shape) == I2I_LATENT_SHAPE
    (fixed_solver,) = fixed_calls
    assert fixed_solver.options["seed"] == [7]
    assert len(fixed_solver.noise) == 1
    assert torch.equal(fixed_solver.results[0][:size].reshape(I2I_LATENT_SHAPE), clean)
    assert torch.equal(exact, fixed_solver.results[0][size:].reshape(I2I_LATENT_SHAPE))
    # The clean reference and its mask are concatenated per sample like the stream.
    (reference,) = fixed_solver.options["condition_reference"]
    (mask,) = fixed_solver.options["condition_mask"]
    assert torch.equal(reference, torch.cat([clean.reshape(-1), torch.zeros(size)]))
    assert torch.equal(mask, torch.cat([torch.ones(size), torch.zeros(size)]))


def test_video_edit_source_shares_the_temporal_grid_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    sampler_calls = _record_sampler(monkeypatch, executor)
    velocities = _record_velocities(monkeypatch, executor)
    source = _source(9, seed=5)  # [3,9,H,W]
    clean = _VideoTokenizer().encode(source[None])  # [1,2,3,h,w]
    assert tuple(clean.shape) == VEDIT_LATENT_SHAPE

    shared = _one(executor, VEDIT_REQUEST, editing_sources=[source], share_vision_temporal_positions=True)
    assert tuple(shared.shape) == VEDIT_LATENT_SHAPE
    assert torch.isfinite(shared).all()
    # The whole source clip is encoded once (no prefix path); both items have equal latent T.
    assert _encode_shapes(executor) == [(1, 3, 9, HEIGHT, WIDTH)]
    assert _forward_count(executor) == 2 * COMMON["num_steps"]
    mask_pack = packs[0]
    assert mask_pack.data.num_vision_items_per_sample == [2]
    assert not mask_pack.data.is_image_batch
    assert torch.equal(mask_pack.data.x0_tokens_vision[0], clean)
    assert torch.equal(mask_pack.data.x0_tokens_vision[1], torch.zeros(VEDIT_LATENT_SHAPE))
    assert [plan.condition_frame_indexes_vision for plan in mask_pack.plans] == [[]]
    assert [plan.share_vision_temporal_positions for plan in mask_pack.plans] == [True]
    assert mask_pack.timesteps.shape == (1,)
    assert all(call.timesteps.shape == (1, 1) for call in packs[1:])
    # Shared grid: the target item's mRoPE positions equal the source item's, token by token.
    source_positions, target_positions = _vision_positions(mask_pack.packed)
    assert source_positions.shape == target_positions.shape == (3, 3)
    assert torch.equal(source_positions, target_positions)

    size = clean.numel()
    (solver,) = sampler_calls
    assert solver.options["seed"] == [11]
    assert len(solver.noise) == 1
    assert torch.equal(solver.noise[0][:size], clean.reshape(-1))
    expected_noise = arch_invariant_rand(VEDIT_LATENT_SHAPE, torch.float32, executor.pipeline.device, 11)
    assert torch.equal(solver.noise[0][size:], expected_noise.reshape(-1))
    assert all(torch.equal(step[0], torch.zeros_like(step[0])) for step in velocities)
    assert all(not torch.equal(step[1], torch.zeros_like(step[1])) for step in velocities)
    assert torch.equal(shared, solver.results[0][size:].reshape(VEDIT_LATENT_SHAPE))
    torch.testing.assert_close(solver.results[0][:size].reshape(VEDIT_LATENT_SHAPE), clean, rtol=0.0, atol=1e-6)

    # Without the flag the items keep their own temporal grids: the target follows the source.
    packs.clear()
    _one(executor, VEDIT_REQUEST, editing_sources=[source])
    assert [plan.share_vision_temporal_positions for plan in packs[0].plans] == [False]
    source_positions, target_positions = _vision_positions(packs[0].packed)
    assert not torch.equal(source_positions, target_positions)
    assert torch.equal(source_positions[1:], target_positions[1:])  # spatial ids reset per item
    assert (target_positions[0] > source_positions[0]).all()


def test_image_edit_positions_do_not_depend_on_fps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The original image-edit batch carried no ``conditioning_fps`` (``fps_vision=None``).

    The executor keeps its per-sample fps for every layout because a single-frame
    item's mRoPE positions reduce to the running temporal offset whatever the fps,
    so both single-frame items pack identically; a multi-frame item is the control
    that shows fps does move positions when frames exist.
    """
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    fps = 12.0  # != base_fps so fps modulation is observable
    _one(executor, I2I_REQUEST, editing_sources=[_source(1, seed=3)], fps=fps)
    image_pack = packs[0]
    assert torch.equal(image_pack.data.fps_vision, torch.full((1,), fps))
    without_fps = executor.pipeline._pack(
        image_pack.plans,
        image_pack.text,
        dataclasses.replace(image_pack.data, fps_vision=None),
        image_pack.timesteps,
    )
    assert without_fps.sequence_length == image_pack.packed.sequence_length
    assert torch.equal(without_fps.text_ids, image_pack.packed.text_ids)
    assert torch.equal(without_fps.position_ids.to(torch.float32), image_pack.packed.position_ids.to(torch.float32))
    assert without_fps.vision is not None and image_pack.packed.vision is not None
    assert torch.equal(without_fps.vision.sequence_indexes, image_pack.packed.vision.sequence_indexes)
    assert all(
        torch.equal(a, b) for a, b in zip(without_fps.vision.condition_mask, image_pack.packed.vision.condition_mask)
    )

    packs.clear()
    _one(executor, VEDIT_REQUEST, editing_sources=[_source(9, seed=5)], share_vision_temporal_positions=True, fps=fps)
    video_pack = packs[0]
    video_without_fps = executor.pipeline._pack(
        video_pack.plans, video_pack.text, dataclasses.replace(video_pack.data, fps_vision=None), video_pack.timesteps
    )
    assert not torch.equal(video_without_fps.position_ids.to(torch.float32), video_pack.packed.position_ids.float())


def test_batch_mixes_editing_and_plain_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _build_executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    sampler_calls = _record_sampler(monkeypatch, executor)
    source = _source(1, seed=3)  # [3,1,H,W]
    clean = _VideoTokenizer().encode(source[None])  # [1,2,1,h,w]

    outputs = _sample(
        executor,
        dict(prompts=["make the ball blue", "a cat"], seed=[7, 11], num_frames=1),
        editing_sources=[source, None],
    )
    assert [tuple(latent.shape) for latent in outputs] == [I2I_LATENT_SHAPE, I2I_LATENT_SHAPE]
    assert _encode_shapes(executor) == [(1, 3, 1, HEIGHT, WIDTH)]
    mask_pack = packs[0]
    assert mask_pack.data.num_vision_items_per_sample == [2, 1]
    assert len(mask_pack.data.x0_tokens_vision) == 3
    assert torch.equal(mask_pack.data.x0_tokens_vision[0], clean)
    assert [plan.condition_frame_indexes_vision for plan in mask_pack.plans] == [[], []]
    assert mask_pack.data.fps_vision.shape == (2,)
    # Two samples, three items: timesteps, streams and seeds per sample; the editing
    # sample's stream holds both of its items, the plain sample's stream one.
    size = clean.numel()
    assert mask_pack.timesteps.shape == (2,)
    assert all(call.timesteps.shape == (2, 1) for call in packs[1:])
    (solver,) = sampler_calls
    assert solver.options["seed"] == [7, 11]
    assert [stream.shape for stream in solver.noise] == [(2 * size,), (size,)]
    assert torch.equal(solver.noise[0][:size], clean.reshape(-1))
    assert torch.equal(
        solver.noise[0][size:],
        arch_invariant_rand(I2I_LATENT_SHAPE, torch.float32, executor.pipeline.device, 7).reshape(-1),
    )
    assert torch.equal(
        solver.noise[1], arch_invariant_rand(I2I_LATENT_SHAPE, torch.float32, executor.pipeline.device, 11).reshape(-1)
    )
    # Returned in sample order: the generated item of the editing sample, then the plain sample.
    assert torch.equal(outputs[0], solver.results[0][size:].reshape(I2I_LATENT_SHAPE))
    assert torch.equal(outputs[1], solver.results[1].reshape(I2I_LATENT_SHAPE))


def test_fixed_step_editing_sample_draws_its_fresh_noise_over_the_original_per_sample_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A distilled model edits through the fixed-step SDE solver, whose step re-seeds the
    global RNG with ``seed + step`` and draws ``randn_like`` over the WHOLE stream. The
    original ran one stream per sample with [source | target] concatenated, so the target
    receives ``randn(2N)[N:]``; one stream per item would hand it a fresh ``randn(N)``
    instead. Replay the original step arithmetic over the recorded per-step velocities
    and require the executor's stream to match it bitwise.
    """
    executor = _build_executor(tmp_path, fixed_step=True)
    source = _source(1, seed=3)  # [3,1,H,W]
    clean = _VideoTokenizer().encode(source[None])  # [1,2,1,h,w]
    size = clean.numel()
    steps: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []  # (streams in, velocities out) per step
    recorded: list[_SamplerCall] = []
    original = executor.fixed_step_sampler
    original_call = original.__call__

    def recording(velocity_fn: Any, noise: list[torch.Tensor], **options: Any) -> list[torch.Tensor]:
        def tracing(latent: list[torch.Tensor], timestep: torch.Tensor) -> list[torch.Tensor]:
            velocity = velocity_fn(latent, timestep)
            steps.append(([stream.clone() for stream in latent], [stream.clone() for stream in velocity]))
            return velocity

        initial = [stream.clone() for stream in noise]
        results = original_call(tracing, noise, **options)
        recorded.append(_SamplerCall(initial, dict(options), [stream.clone() for stream in results]))
        return results

    class_call = type(original).__call__

    def fixed_call(
        solver: FixedStepSampler, velocity_fn: Any, noise: list[torch.Tensor], **options: Any
    ) -> list[torch.Tensor]:
        if solver is original:
            return recording(velocity_fn, noise, **options)
        return class_call(solver, velocity_fn, noise, **options)

    monkeypatch.setattr(type(original), "__call__", fixed_call)
    exact = _one(executor, I2I_REQUEST, editing_sources=[source])  # [1,C,1,h,w]
    (solver,) = recorded
    assert solver.options["seed"] == [7]
    assert len(solver.noise) == 1 and solver.noise[0].shape == (2 * size,)
    t_list = list(SUPER_4STEP_T_LIST) + [0.0]
    assert len(steps) == len(t_list) - 1

    # Original FixedStepSampler._sde_step over the sample stream (fixed_step.py:135-137).
    reference = torch.cat([clean.reshape(-1), torch.zeros(size)])
    mask = torch.cat([torch.ones(size), torch.zeros(size)])
    latent = solver.noise[0]
    for step_idx, (sigma_cur, sigma_next) in enumerate(zip(t_list[:-1], t_list[1:], strict=True)):
        (latent_in,), (v_pred,) = steps[step_idx]
        assert torch.equal(latent_in, latent)
        x0_pred = latent - sigma_cur * v_pred
        if sigma_next > 0:
            torch.manual_seed(7 + step_idx)
            eps_fresh = torch.randn_like(x0_pred)  # one 2N draw: the target gets randn(2N)[N:]
            latent_next = (1.0 - sigma_next) * x0_pred + sigma_next * eps_fresh
            # A per-item stream would re-seed identically and give the target a fresh N draw.
            torch.manual_seed(7 + step_idx)
            assert not torch.equal(eps_fresh[size:], torch.randn(size))
        else:
            latent_next = x0_pred
        latent = mask * reference + (1.0 - mask) * latent_next
    assert torch.equal(solver.results[0], latent)
    assert torch.equal(exact, latent[size:].reshape(I2I_LATENT_SHAPE))
    assert torch.equal(latent[:size].reshape(I2I_LATENT_SHAPE), clean)


def test_editing_source_one_ulp_outside_the_unit_range_is_encoded_as_is(tmp_path: Path) -> None:
    """The original packs the editing source exactly as its loader returns it (no range guard); an element one float
    ulp above 1.0 -- the kind of value an antialiased resize produces -- reaches the encoder unchanged, no clamp."""
    executor = _build_executor(tmp_path)
    source = _source(1, seed=5)  # [3,1,H,W]
    source[0, 0, 0, 0] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    assert source.max() > 1.0
    executor.pipeline.video_tokenizer.encode_inputs.clear()

    (latent,) = _sample(executor, I2I_REQUEST, editing_sources=[source])

    assert _encode_shapes(executor) == [(1, 3, 1, HEIGHT, WIDTH)]
    (encoded_input,) = executor.pipeline.video_tokenizer.encode_inputs
    assert torch.equal(encoded_input, source[None])
    assert encoded_input.max() > 1.0
    assert torch.isfinite(latent).all()


def test_editing_source_errors(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path)
    source = _source(1, seed=3)  # [3,1,H,W]
    clip = _source(9, seed=5)  # [3,9,H,W]

    with pytest.raises(ValueError, match="exclusive"):
        _sample(executor, I2I_REQUEST, editing_sources=[source], conditioning_images=[_image()])
    with pytest.raises(ValueError, match="exclusive"):
        _sample(executor, VEDIT_REQUEST, editing_sources=[clip], condition_frame_indexes_vision=[[0]])
    with pytest.raises(ValueError, match="matching lengths"):
        _sample(executor, I2I_REQUEST, editing_sources=[source, source])
    with pytest.raises(ValueError, match="matching lengths"):
        _sample(executor, I2I_REQUEST, editing_sources=[])
    with pytest.raises(ValueError, match=r"shaped \[3,T,H,W\]"):
        _sample(executor, I2I_REQUEST, editing_sources=[source[:, :, :16]])
    with pytest.raises(ValueError, match=r"shaped \[3,T,H,W\]"):
        _sample(executor, I2I_REQUEST, editing_sources=[source[0]])
    with pytest.raises(ValueError, match=r"shaped \[3,T,H,W\]"):
        _sample(executor, I2I_REQUEST, editing_sources=[source[:2]])
    with pytest.raises(ValueError, match=r"shaped \[3,T,H,W\]"):
        _sample(executor, I2I_REQUEST, editing_sources=[source[None]])
    with pytest.raises(ValueError, match=r"shaped \[3,T,H,W\]"):
        _sample(executor, I2I_REQUEST, editing_sources=[(source * 100).to(torch.int64)])
    with pytest.raises(ValueError, match="same latent frame count"):
        _sample(executor, VEDIT_REQUEST, editing_sources=[_source(5, seed=5)], share_vision_temporal_positions=True)
    assert _encode_shapes(executor) == []

    # Without the shared grid the packer admits items of different latent length.
    (unshared,) = _sample(executor, VEDIT_REQUEST, editing_sources=[_source(5, seed=5)])
    assert tuple(unshared.shape) == VEDIT_LATENT_SHAPE
    assert _encode_shapes(executor) == [(1, 3, 5, HEIGHT, WIDTH)]
