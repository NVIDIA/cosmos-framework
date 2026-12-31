# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Unit tests of ``sampling_batches`` and the batched-CFG equivalence of ``generate_latents``.

The helpers were lifted out of ``MoTPipelineExecutor.generate_latents`` (RF-031-b); their
behaviour is pinned here directly. The batched-CFG path is compared bit-exactly with the
sequential CFG path through the executor, using the per-sample fake denoiser of the
generate_latents regression module (the module-level fake couples the samples of a pack).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import (
    COMMON,
    GEOMETRY,
    GEOMETRY_PROMPTS,
    GEOMETRY_SEEDS,
    T2I_REQUEST,
    _forward_count,
    _PerSampleDenoiser,
    _sample,
    _snapshot,
    _TextTokenizer,
    _VideoTokenizer,
)
from cosmos_framework.trainer.pipelines.mot.sampling_batches import (
    BatchGeometry,
    SamplingAlignment,
    batch_geometry,
    doubled_context,
    per_sample,
    split_doubled,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SCALAR_GEOMETRY: dict[str, Any] = dict(height=32, width=32, num_frames=5, fps=24.0)


# ---- per-sample geometry ----


def test_batch_geometry_broadcasts_scalars_and_keeps_per_prompt_lists() -> None:
    assert batch_geometry(2, **SCALAR_GEOMETRY) == BatchGeometry([32, 32], [32, 32], [5, 5], [24.0, 24.0], False)
    listed = batch_geometry(2, **GEOMETRY)
    assert listed == BatchGeometry([32, 32], [32, 48], [5, 9], [24.0, 16.0], is_image_batch=False)
    assert batch_geometry(2, **(SCALAR_GEOMETRY | {"num_frames": [1, 1]})).is_image_batch is True
    assert batch_geometry(2, **(SCALAR_GEOMETRY | {"num_frames": 1})).is_image_batch is True
    # Tuples count as per-prompt sequences; strings never do.
    assert per_sample((3, 4), "height", 2) == [3, 4] and per_sample("x", "name", 2) == ["x", "x"]
    fps = listed.fps_tensor(device=torch.device("cpu"), dtype=torch.bfloat16)
    assert torch.equal(fps, torch.tensor([24.0, 16.0], dtype=torch.bfloat16)) and fps.device.type == "cpu"


def test_batch_geometry_rejects_wrong_lengths_and_mixed_batches() -> None:
    for name in ("height", "width", "num_frames", "fps"):
        for wrong in ([32], [32, 32, 32]):
            with pytest.raises(ValueError, match=rf"^{name} must be one value or one per prompt\.$"):
                batch_geometry(2, **(SCALAR_GEOMETRY | {name: wrong}))
    with pytest.raises(ValueError, match=r"^A batch must not mix single-frame \(image\) and video samples\.$"):
        batch_geometry(2, **(SCALAR_GEOMETRY | {"num_frames": [1, 5]}))
    # A one-prompt batch accepts the one-entry list form.
    assert batch_geometry(1, height=[32], width=[32], num_frames=[1], fps=[24.0]).frame_counts == [1]


# ---- sampling alignment ----


def _dims(*, ep: bool = False, shard: object | None = None, cfgp: object | None = None) -> Any:
    return SimpleNamespace(
        ep_enabled=ep,
        dp_enabled=shard is not None,
        dp_shard_enabled=shard is not None,
        dp_shard_mesh=SimpleNamespace(get_group=lambda: shard) if shard is not None else None,
        cfgp_enabled=cfgp is not None,
        cfgp_mesh=SimpleNamespace(get_group=lambda: cfgp) if cfgp is not None else None,
    )


def test_alignment_group_is_every_rank_that_shares_forward_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expert FSDP aligns every rank; else the shard group, which nests with the (cfgp, cp) blocks; else none."""
    world, shard, cfgp = object(), object(), object()
    cpu = torch.device("cpu")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    assert SamplingAlignment.of(_dims(ep=True, shard=shard), cpu).group is None
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=world))
    assert SamplingAlignment.of(None, cpu).group is None
    assert SamplingAlignment.of(_dims(), cpu).group is None
    assert SamplingAlignment.of(_dims(ep=True, shard=shard), cpu).group is world
    # Inference EP without expert FSDP stays inside one sample's CP group: independent replicas stay apart.
    assert SamplingAlignment.of(_dims(ep=True), cpu).group is None
    assert SamplingAlignment.of(_dims(ep=True, cfgp=cfgp), cpu).group is None
    assert SamplingAlignment.of(_dims(shard=shard, cfgp=cfgp), cpu).group is shard
    assert SamplingAlignment.of(_dims(shard=shard), cpu).group is shard
    # A (cfgp, cp) block holds one request: its ranks make the same choices without agreeing.
    assert SamplingAlignment.of(_dims(cfgp=cfgp), cpu).group is None


def test_alignment_without_a_group_is_local_and_issues_no_collective(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_collective(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("no collective expected without a group")

    monkeypatch.setattr(torch.distributed, "all_reduce", no_collective)
    monkeypatch.setattr(torch.distributed, "all_gather", no_collective)
    alignment = SamplingAlignment(None, torch.device("cpu"))
    assert alignment.all_allow(True, False) == (True, False)
    assert alignment.request(True, False, calls=3) == (True, False)
    assert alignment.step(True, 1) is True and alignment.step(False) is False
    alignment.pad(lambda: pytest.fail("no padding call expected without a group"))
    assert not alignment.finished


def test_all_allow_is_one_uint8_min_over_every_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    group = object()
    calls: list[tuple[str, Any, Any, list[int]]] = []

    def fake_all_reduce(tensor: torch.Tensor, op: Any = None, group: Any = None, async_op: bool = False) -> None:
        calls.append((str(tensor.dtype), op, group, tensor.tolist()))
        tensor[0] = 0  # a peer vetoes the first flag

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    assert SamplingAlignment(group, torch.device("cpu")).all_allow(True, True) == (False, True)
    assert calls == [("torch.uint8", torch.distributed.ReduceOp.MIN, group, [1, 1])]


class _Peers:
    """A fake ``all_gather``: this rank's row plus one scripted ``[guided, forwards, padding, refused]`` row per call."""

    def __init__(self, peer_rows: list[list[int]]) -> None:
        self.peer_rows = peer_rows
        self.sent: list[list[int]] = []

    def __call__(self, gathered: list[torch.Tensor], local: torch.Tensor, group: Any = None) -> None:
        self.sent.append(local.tolist())
        gathered[0].copy_(local)
        gathered[1].copy_(torch.tensor(self.peer_rows.pop(0), dtype=local.dtype))


def _two_rank_alignment(
    monkeypatch: pytest.MonkeyPatch, peer_rows: list[list[int]]
) -> tuple[SamplingAlignment, _Peers]:
    peers = _Peers(peer_rows)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "all_gather", peers)
    return SamplingAlignment(object(), torch.device("cpu")), peers


def test_step_runs_guidance_when_any_rank_needs_it(monkeypatch: pytest.MonkeyPatch) -> None:
    alignment, peers = _two_rank_alignment(monkeypatch, [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]])
    assert alignment.step(False) is True  # the peer is guided
    assert alignment.step(True) is True  # this rank is guided
    assert alignment.step(False) is False  # neither: the padding peer repeats an unguided call
    assert peers.sent == [[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
    assert not alignment.finished


def test_step_rejects_mismatched_postprocess_forward_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    alignment, _ = _two_rank_alignment(monkeypatch, [[0, 1, 0, 0]])
    with pytest.raises(ValueError, match=r"postprocess forward counts by rank are \[0, 1\]"):
        alignment.step(False, 0)


def test_step_refused_on_one_rank_stops_every_rank_before_the_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refusing rank reports it and raises its own error after the call; its peer raises in the same call."""
    alignment, peers = _two_rank_alignment(monkeypatch, [[1, 1, 0, 1]])
    with pytest.raises(ValueError, match=r"Group ranks \[1\] .* refused this sampling step"):
        alignment.step(True, 1)
    refusing, peers = _two_rank_alignment(monkeypatch, [[1, 1, 0, 0]])
    assert refusing.step(True, 1, refused=True) is True  # no peer error: the caller raises its own
    assert peers.sent == [[1, 1, 0, 1]]


def test_request_agrees_the_flags_and_rejects_different_call_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    group = object()
    peer = {"flags": [1, 0], "calls": 2}
    sent: list[tuple[Any, Any, list[int]]] = []

    def fake_all_reduce(tensor: torch.Tensor, op: Any = None, group: Any = None, async_op: bool = False) -> None:
        sent.append((op, group, tensor.tolist()))
        calls = peer["calls"]
        tensor.copy_(torch.minimum(tensor, torch.tensor([*peer["flags"], calls, -calls], dtype=tensor.dtype)))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    alignment = SamplingAlignment(group, torch.device("cpu"))
    assert alignment.request(True, True, calls=2) == (True, False)
    assert sent == [(torch.distributed.ReduceOp.MIN, group, [1, 1, 2, -2])]
    with pytest.raises(ValueError, match="between 1 and 2 remain"):
        alignment.request(True, True, calls=1)  # e.g. a one-chunk clip beside a two-chunk clip


def test_pad_repeats_the_call_until_every_rank_has_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    """This guided rank finished first: it pads while the peer takes unguided steps, then stops at the call both
    report done. The pad calls stay guided, so CFG ranks keep their branch (and its text K/V stack) throughout."""
    alignment, peers = _two_rank_alignment(monkeypatch, [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]])
    forwards: list[bool] = []

    def velocity_call() -> None:
        guided = alignment.step(True)  # the repeated call was guided
        if alignment.finished:
            return
        forwards.append(guided)

    alignment.pad(velocity_call)
    assert forwards == [True, True]  # two padding forwards, still guided
    assert peers.sent == [[1, 0, 1, 0]] * 3
    assert alignment.finished


# ---- batched CFG context ----


def _plan(frames: list[int]) -> SequencePlan:
    return SequencePlan(
        has_text=True, has_vision=True, condition_frame_indexes_vision=frames, share_vision_temporal_positions=False
    )


def test_doubled_context_puts_the_conditional_samples_first() -> None:
    plans = [_plan([]), _plan([0])]
    clean = [torch.zeros(1, 2, 1, 2, 2), torch.ones(1, 2, 2, 2, 3)]
    data = GenerationDataClean(
        batch_size=2, is_image_batch=False, x0_tokens_vision=clean, fps_vision=torch.tensor([24.0, 16.0])
    )
    plans_doubled, doubled = doubled_context(plans, data)
    assert [plan is source for plan, source in zip(plans_doubled, plans + plans, strict=True)] == [True] * 4
    assert doubled.batch_size == 4 and doubled.is_image_batch is False
    assert doubled.x0_tokens_vision is not None and doubled.fps_vision is not None
    assert [item is source for item, source in zip(doubled.x0_tokens_vision, clean + clean, strict=True)] == [True] * 4
    assert torch.equal(doubled.fps_vision, torch.tensor([24.0, 16.0, 24.0, 16.0]))
    assert doubled.num_vision_items_per_sample is None and doubled.num_views_per_vision_item is None
    editing = dataclasses.replace(data, num_vision_items_per_sample=[2, 1])
    assert doubled_context(plans, editing)[1].num_vision_items_per_sample == [2, 1, 2, 1]
    # The single-branch context is left untouched.
    assert data.batch_size == 2 and len(clean) == 2 and len(plans) == 2


def test_split_doubled_returns_the_conditional_then_the_unconditional_items() -> None:
    items = [torch.full((3,), float(index)) for index in range(6)]
    conditional, unconditional = split_doubled(items, 3)
    assert [item is source for item, source in zip(conditional, items[:3], strict=True)] == [True] * 3
    assert [item is source for item, source in zip(unconditional, items[3:], strict=True)] == [True] * 3


# ---- batched CFG equals sequential CFG through the executor (F6) ----


def _per_sample_executor(path: Path) -> MoTPipelineExecutor:
    return build_mot_inference_executor(_PerSampleDenoiser(), _VideoTokenizer(), _TextTokenizer(), _snapshot(path))


@pytest.mark.parametrize("geometry", [GEOMETRY, GEOMETRY | {"num_frames": [1, 1]}], ids=["video", "image"])
@pytest.mark.parametrize("option", ["guided", "normalize_cfg", "guidance_interval"])
def test_batched_cfg_equals_sequential_cfg_bit_exactly(tmp_path: Path, geometry: dict[str, Any], option: str) -> None:
    """``use_batched_cfg=True`` returns the bytes of the sequential two-forward CFG path for every sample."""
    executor = _per_sample_executor(tmp_path)
    steps = COMMON["num_steps"]
    options: dict[str, Any] = dict(num_steps=steps, guidance=COMMON["guidance"])
    guided_steps = steps
    if option == "normalize_cfg":
        options["normalize_cfg"] = True
    elif option == "guidance_interval":
        _sample(executor, T2I_REQUEST, guidance=1.0)  # one forward per step: the descending UniPC schedule
        timesteps = [timestep for _, timestep in executor.pipeline.net.calls]
        options["guidance_interval"] = (timesteps[2], timesteps[0] + 1.0)  # guides steps 0 and 1 only
        guided_steps = 2
    executor.pipeline.net.calls.clear()
    sequential = executor.generate_latents(GEOMETRY_PROMPTS, seed=GEOMETRY_SEEDS, **geometry, **options)
    assert _forward_count(executor) == steps + guided_steps
    executor.pipeline.net.calls.clear()
    batched = executor.generate_latents(
        GEOMETRY_PROMPTS, seed=GEOMETRY_SEEDS, **geometry, **options, use_batched_cfg=True
    )
    assert _forward_count(executor) == steps  # one doubled forward per guided step
    assert len(batched) == len(sequential) == len(GEOMETRY_PROMPTS)
    assert all(torch.equal(value, other) for value, other in zip(batched, sequential, strict=True))
