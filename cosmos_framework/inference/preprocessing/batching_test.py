# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Replica sharding, packing and batch validation as pure functions (RF-031-b closure round R).

The packing loop and the token estimate are pinned by ``runner_test.py`` (the RF-031-b nodes); this file pins
the batch attributes and their original read order (RB-1, F7, F20, F23), the conditioning families, the replica
layout, the padding batches, the set rules of several replicas (the native prompt upsampler needs one replica)
and the sharding, with ``runner_test.py``'s pipeline stand-in for the requests the runner rejects before loading.
"""

from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pydantic
import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.preprocessing import batching
from cosmos_framework.inference.preprocessing.batching import BATCH_ATTRIBUTES
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, TransferHintKey
from cosmos_framework.inference.runner_test import (  # noqa: F401  # fixture reuse
    RecordingPipeline,
    _BatchPipeline,
    _ExecutorWithMesh,
    _request,
    _requests,
    _snapshot,
    pipeline,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# A built vision sample as the validator reads it (the request defaults of a 256 image), and one other value per
# batch attribute.
_BASE: dict[str, Any] = {
    "name": "sample",
    "model_mode": ModelMode.TEXT2IMAGE,
    "editing_instruction": None,
    "num_outputs": 1,
    "num_frames": 1,
    "vision_path": None,
    "condition_frame_indexes_vision": [],
    "system_prompt": None,
    "max_new_tokens": 1024,
    "guidance": 4.0,
    "shift": 3.0,
    "shift_radar": None,
    "native_prompt_upsampling": False,
    "guidance_interval": (0.0, 1.0),
    "num_steps": 50,
    "sigma_max": 80.0,
    "normalize_cfg": False,
    "prompt_upsampler_max_tokens": 20000,
    "prompt_upsampler_temperature": 0.7,
    "prompt_upsampler_top_k": 20,
    "prompt_upsampler_top_p": 0.8,
    "prompt_upsampler_repetition_penalty": 1.0,
    "prompt_upsampler_presence_penalty": 1.5,
    "prompt_upsampler_seed": 3407,
}
_OTHER: dict[str, Any] = {
    "guidance": 6.0,
    "shift": 5.0,
    "shift_radar": 2.0,
    "native_prompt_upsampling": True,
    "guidance_interval": (0.0, 0.5),
    "num_steps": 20,
    "sigma_max": 70.0,
    "normalize_cfg": True,
    "prompt_upsampler_max_tokens": 100,
    "prompt_upsampler_temperature": 0.5,
    "prompt_upsampler_top_k": 5,
    "prompt_upsampler_top_p": 0.9,
    "prompt_upsampler_repetition_penalty": 1.2,
    "prompt_upsampler_presence_penalty": 0.0,
    "prompt_upsampler_seed": 7,
}
_PROMPT_PORT = SimpleNamespace(input_caption_key="ai_caption")
_ONE_REPLICA = (
    "Native prompt upsampling needs one replica (num_replicas={replicas}; opted in: {names}): the native upsampler "
    "decodes each opted-in prompt through the reasoner, whose decode loop votes 'finished' over every rank at each "
    "step (decoding_policy._all_ranks_finished), so replicas holding different numbers of upsampled prompts cannot "
    "stay in lockstep; run one replica (--parallelism-preset latency, cp_size * cfgp_size == WORLD_SIZE) or drop "
    "prompt_upsampling."
)


def _sample(**fields: Any) -> SimpleNamespace:
    return SimpleNamespace(**{**_BASE, **fields})


def _written(output_dir: Path) -> list[str]:
    return [str(file.relative_to(output_dir)) for file in sorted(output_dir.rglob("*"))]


def test_batch_attributes_follow_the_original_read_order() -> None:
    # packages/cosmos3/cosmos3/inference.py at 86d727361b5 (main T f29a23915ed): guidance at generate_batch :2755
    # (:4086) and with shift at the start of _generate :2382-2383 (:3711-3712); the upsample tasks resolved and a
    # mixed batch rejected :2409-2418 (:3738-3746); then the generate_samples_from_batch keywords in call order,
    # guidance_interval :2438 (:3767), num_steps :2440 (:3769), sigma_max :2442 (:3771), normalize_cfg :2445
    # (:3774), and the seven upsampler knobs :2448-2458 (:3777-3787).
    assert BATCH_ATTRIBUTES == (
        "guidance",
        "shift",
        "shift_radar",  # not in the original: radar's own sampling shift, one value per batch like shift
        "native_prompt_upsampling",
        "guidance_interval",
        "num_steps",
        "sigma_max",
        "normalize_cfg",
        "prompt_upsampler_max_tokens",
        "prompt_upsampler_temperature",
        "prompt_upsampler_top_k",
        "prompt_upsampler_top_p",
        "prompt_upsampler_repetition_penalty",
        "prompt_upsampler_presence_penalty",
        "prompt_upsampler_seed",
    )
    assert tuple(_OTHER) == BATCH_ATTRIBUTES


@pytest.mark.parametrize("distilled", [False, True], ids=["unipc", "distilled"])
@pytest.mark.parametrize("index", [0, 1, 2, 14], ids=["guidance", "shift", "shift_radar", "prompt_upsampler_seed"])
def test_validate_batch_names_the_first_mismatch_in_the_original_order(index: int, distilled: bool) -> None:
    attribute = BATCH_ATTRIBUTES[index]
    # The second sample differs in this attribute and in every attribute the original read after it: the
    # first-named mismatch is the original's. A distilled model forces guidance and shift and never reads them.
    second = _sample(**{name: _OTHER[name] for name in BATCH_ATTRIBUTES[index:]})
    settings = OmegaConf.create({"fixed_step_sampler_config": {"t_list": [1.0]}} if distilled else {})
    # A distilled model skips guidance and shift, so the next attribute in order (shift_radar) is named.
    named = "shift_radar" if distilled and attribute in ("guidance", "shift") else attribute
    with pytest.raises(ValueError) as rejected:
        batching.validate_batch([_sample(), second], settings, _PROMPT_PORT)
    assert (
        str(rejected.value) == f"Attribute '{named}' is not the same for all samples: {[_BASE[named], _OTHER[named]]}"
    )


def test_a_distilled_model_skips_guidance_and_shift_only() -> None:
    settings = OmegaConf.create({"fixed_step_sampler_config": {"t_list": [1.0]}})
    guided = _sample(guidance=_OTHER["guidance"], shift=_OTHER["shift"])
    # guidance and shift alone pass the attribute reads (the probe of the negative prompt is the next check and
    # reads the request's prompt fields, so a built sample stands in for it below).
    with pytest.raises(AttributeError):
        batching.validate_batch([_sample(), guided], settings, _PROMPT_PORT)
    with pytest.raises(ValueError, match=re.escape("Attribute 'num_steps' is not the same for all samples: [50, 20]")):
        batching.validate_batch([_sample(), _sample(guidance=6.0, num_steps=20)], settings, _PROMPT_PORT)


@pytest.mark.parametrize(
    "fields,family",
    [
        ({"model_mode": ModelMode.REASONER}, "reasoner"),
        ({"model_mode": ModelMode.IMAGE2IMAGE, "vision_path": "cube.png", "editing_instruction": "Blue."}, "editing"),
        ({"model_mode": ModelMode.VIDEO2VIDEO, "vision_path": "a.mp4", "editing_instruction": "Blue."}, "editing"),
        (
            {"model_mode": ModelMode.VIDEO2VIDEO, "vision_path": "a.mp4", "condition_frame_indexes_vision": [0, 1]},
            "conditioned",
        ),
        ({}, "unconditioned"),
    ],
    ids=["reasoner", "i2i", "video-editing", "v2v", "t2i"],
)
def test_conditioning_family_follows_the_original_data_keys(fields: dict[str, Any], family: str) -> None:
    assert batching.conditioning_family(_sample(**fields)) == family


def _hint_sample(name: str, **fields: Any) -> SimpleNamespace:
    """A Transfer sample as the packer reads it: a non-empty ``transfer_hints`` (the stand-ins carry no other hint field)."""
    return _sample(name=name, transfer_hints={TransferHintKey.EDGE: object()}, **fields)


def _packed(items: list[SimpleNamespace], max_num_seqs: int) -> list[list[str]]:
    batches = batching.iter_packed_batches(
        items, max_model_len=None, max_num_seqs=max_num_seqs, num_tokens=lambda sample: 1
    )
    return [[sample.name for sample in batch] for batch in batches]


def test_a_hint_sample_is_a_batch_of_its_own() -> None:
    # legacy: inference.py:3477-3486 transfer_batch_key -> None, :4047 (D-T2-2): a Transfer sample never shares a batch.
    assert _packed([_hint_sample("h1"), _hint_sample("h2")], max_num_seqs=2) == [["h1"], ["h2"]]
    plain = [_sample(name=name) for name in ("a", "b", "c")]
    assert _packed([plain[0], _hint_sample("h"), plain[1], plain[2]], max_num_seqs=2) == [["a"], ["h"], ["b", "c"]]
    # Plain samples keep packing as before (the same stand-ins without a hint).
    assert _packed(plain, max_num_seqs=2) == [["a", "b"], ["c"]]


@pytest.mark.parametrize("token_budget", (False, True))
@pytest.mark.parametrize("incompatible_samples", (False, True))
def test_a_batch_key_lets_compatible_hint_samples_share_a_batch(token_budget: bool, incompatible_samples: bool) -> None:
    # legacy: inference_test.py:1151-1222 test_create_batches_reuses_existing_budgets_for_transfer: under
    # condition_stream_encode the existing budgets pack Transfer samples whose keys match, one key lookup per sample.
    items = [_hint_sample(f"sample-{i}") for i in range(5)]
    budget: dict[str, Any] = (
        {"max_model_len": 6, "max_num_seqs": None} if token_budget else {"max_model_len": None, "max_num_seqs": 2}
    )
    keys: list[str] = []

    def batch_key(sample: SimpleNamespace) -> tuple[bool, str]:
        keys.append(sample.name)
        return (True, "b" if incompatible_samples and sample.name == "sample-2" else "a")

    def packed(**options: Any) -> list[list[str]]:
        batches = batching.iter_packed_batches(items, num_tokens=lambda sample: 3, **budget, **options)
        return [[sample.name for sample in batch] for batch in batches]

    assert packed() == [[f"sample-{i}"] for i in range(5)]  # without the key every Transfer sample stays alone
    expected_positions = [[0, 1], [2], [3, 4]] if incompatible_samples else [[0, 1], [2, 3], [4]]
    assert packed(batch_key=batch_key) == [[f"sample-{i}" for i in positions] for positions in expected_positions]
    assert keys == [f"sample-{i}" for i in range(5)]


def test_a_batch_key_of_none_keeps_a_hint_sample_alone_and_plain_samples_pack_under_their_own_key() -> None:
    # legacy: inference.py:3821-3828 transfer_batch_key: None for a multiview sample, (False, None) for a plain one.
    plain = [_sample(name=name) for name in ("a", "b", "c")]
    hints = [_hint_sample(name) for name in ("h1", "h2", "h3")]

    def packed(items: list[SimpleNamespace], batch_key: Any) -> list[list[str]]:
        batches = batching.iter_packed_batches(
            items, max_model_len=None, max_num_seqs=2, num_tokens=lambda sample: 1, batch_key=batch_key
        )
        return [[sample.name for sample in batch] for batch in batches]

    assert packed(hints, lambda sample: None) == [["h1"], ["h2"], ["h3"]]
    assert packed(plain, lambda sample: (False, None)) == [["a", "b"], ["c"]]
    # a key change closes the open batch, so a plain sample never joins a Transfer batch

    def by_kind(sample: SimpleNamespace) -> tuple[bool, None]:
        return (bool(getattr(sample, "transfer_hints", None)), None)

    assert packed([plain[0], hints[0], hints[1], plain[1]], by_kind) == [["a"], ["h1", "h2"], ["b"]]
    assert packed([hints[0], plain[0], plain[1], hints[1], hints[2]], by_kind) == [["h1"], ["a", "b"], ["h2", "h3"]]


def test_plan_replica_batches_leaves_a_keyed_hint_batch_to_the_streaming_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # legacy: inference.py:4387-4397 dispatched a streaming Transfer batch before any _get_same_sample_attr check
    judged: list[list[str]] = []
    monkeypatch.setattr(
        batching, "validate_batch", lambda batch, settings, port: judged.append([sample.name for sample in batch])
    )
    hints = [_hint_sample(name, guidance=guidance) for name, guidance in (("h1", 4.0), ("h2", 6.0))]
    plain = [_sample(name=name) for name in ("a", "b")]

    def plan(samples: list[SimpleNamespace], **options: Any) -> list[list[str]]:
        batches = batching.plan_replica_batches(
            samples,
            replica_id=0,
            num_replicas=1,
            max_model_len=None,
            max_num_seqs=2,
            settings=OmegaConf.create({}),
            prompt_port=_PROMPT_PORT,
            **options,
        )
        return [[sample.name for sample in batch] for batch in batches]

    assert plan(hints, batch_key=lambda sample: (True, "key")) == [["h1", "h2"]]
    assert judged == []
    assert plan(plain, batch_key=lambda sample: (False, None)) == [["a", "b"]]
    assert judged == [["a", "b"]]
    # a multiview Transfer sample (key None) and every batch planned without a key keep the generic judgement
    views = [_hint_sample("v", multiview=object())]
    assert plan(views, batch_key=lambda sample: None) == [["v"]]
    assert plan(hints) == [["h1"], ["h2"]]
    assert judged == [["a", "b"], ["v"], ["h1"], ["h2"]]


def test_validate_batch_refuses_a_hint_sample_next_to_a_plain_one() -> None:
    # legacy: inference.py:2387-2440 (the Transfer sample's dict carries the control items); the stand-ins carry the fields
    # validate_batch reads ahead of this check.
    hint, plain = (
        _hint_sample("h", enable_sound=False, multiview=None),
        _sample(name="p", enable_sound=False, multiview=None),
    )
    with pytest.raises(
        ValueError, match=re.escape("Attribute 'transfer' is not the same for all samples: [True, False]")
    ):
        batching.validate_batch([hint, plain], OmegaConf.create({}), _PROMPT_PORT)
    with pytest.raises(
        ValueError, match=re.escape("Attribute 'transfer' is not the same for all samples: [False, True]")
    ):
        batching.validate_batch([plain, hint], OmegaConf.create({}), _PROMPT_PORT)


def test_is_video_editing_is_video2video_with_an_instruction() -> None:
    assert batching.is_video_editing(ModelMode.VIDEO2VIDEO, "Blue.") is True
    assert batching.is_video_editing(ModelMode.VIDEO2VIDEO, None) is False
    assert batching.is_video_editing(ModelMode.IMAGE2IMAGE, "Blue.") is False


@pytest.mark.parametrize(
    "rank,world_size,replica_size,expected",
    [
        (0, 0, 1, (0, 1, True)),  # no world named: one replica
        (0, 2, 2, (0, 1, True)),  # latency on two ranks: the replica is the world
        (1, 2, 2, (0, 1, False)),
        (1, 2, 1, (1, 2, True)),  # throughput: one-rank replicas, every rank a writer
        (3, 8, 2, (1, 4, False)),
    ],
)
def test_replica_layout(rank: int, world_size: int, replica_size: int, expected: tuple[int, int, bool]) -> None:
    layout = batching.replica_layout(rank, world_size, replica_size)
    assert (layout.replica_id, layout.num_replicas, layout.writer) == expected
    assert tuple(layout) == expected


class _Sample(pydantic.BaseModel):
    name: str
    output_dir: Path | None
    seed: int


def test_padding_batches_copy_the_sample_written_nowhere() -> None:
    sample = _Sample(name="sample", output_dir=Path("out/sample"), seed=4)
    batches = batching.padding_batches(sample, 2)
    assert [[(item.name, item.output_dir, item.seed) for item in batch] for batch in batches] == [
        [("padding", None, 4)],
        [("padding", None, 4)],
    ]
    # One padding sample serves every padding batch (the original's dummy_sa); the source is untouched.
    assert batches[0][0] is batches[1][0] and sample.name == "sample" and sample.output_dir == Path("out/sample")
    assert batching.padding_batches(sample, 0) == []


def test_validate_replica_sample_set_rules() -> None:
    vision = _sample(name="a")
    opted_in = _sample(name="up", native_prompt_upsampling=True)
    reasoner = _sample(name="r", model_mode=ModelMode.REASONER, max_new_tokens=2)
    # One replica generates any set.
    batching.validate_replica_sample_set([vision, opted_in, reasoner], 1)
    # Several replicas: all reasoner or none (B-4).
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Reasoner and vision samples cannot share a run over several replicas (num_replicas=2): the reasoner "
            "decode is a collective of every rank."
        ),
    ):
        batching.validate_replica_sample_set([vision, reasoner], 2)
    # An all-reasoner set shares one decode limit (FIX 1).
    batching.validate_replica_sample_set(
        [reasoner, _sample(name="s", model_mode=ModelMode.REASONER, max_new_tokens=2)], 2
    )
    with pytest.raises(ValueError) as limits:
        batching.validate_replica_sample_set(
            [reasoner, _sample(name="s", model_mode=ModelMode.REASONER, max_new_tokens=100)], 3
        )
    assert str(limits.value).startswith(
        "Attribute 'max_new_tokens' is not the same for all samples: [2, 100] (num_replicas=3)"
    )
    # The native prompt upsampler needs one replica; every opted-in vision sample is named.
    with pytest.raises(ValueError) as rejected:
        batching.validate_replica_sample_set([vision, opted_in, _sample(name="up2", native_prompt_upsampling=True)], 2)
    assert str(rejected.value) == _ONE_REPLICA.format(replicas=2, names=["up", "up2"])
    # A reasoner request's opt-in is inert (the reasoner path never calls the upsampler, as in the original).
    batching.validate_replica_sample_set(
        [_sample(name="r", model_mode=ModelMode.REASONER, max_new_tokens=2, native_prompt_upsampling=True)], 2
    )


@pytest.mark.parametrize(
    "first,second,message",
    [
        (
            {"prompt_upsampling": True},
            {},
            "Attribute 'native_prompt_upsampling' is not the same for all samples: [True, False]",
        ),
        (
            {"prompt_upsampler_seed": 4},
            {"prompt_upsampler_seed": 5},
            "Attribute 'prompt_upsampler_seed' is not the same for all samples: [4, 5]",
        ),
        (
            {"prompt_upsampler_temperature": 0.7},
            {"prompt_upsampler_temperature": 0.5},
            "Attribute 'prompt_upsampler_temperature' is not the same for all samples: [0.7, 0.5]",
        ),
        (
            {"prompt_upsampler_top_k": 20},
            {"prompt_upsampler_top_k": 5},
            "Attribute 'prompt_upsampler_top_k' is not the same for all samples: [20, 5]",
        ),
        (
            {"sigma_max": 80.0},
            {"sigma_max": 70.0},
            "Attribute 'sigma_max' is not the same for all samples: [80.0, 70.0]",
        ),
        ({"shift": 3.0}, {"shift": 5.0}, "Attribute 'shift' is not the same for all samples: [3.0, 5.0]"),
        (
            {"guidance_interval": [0.0, 1.0]},
            {"guidance_interval": [0.0, 0.5]},
            "Attribute 'guidance_interval' is not the same for all samples: [(0.0, 1.0), (0.0, 0.5)]",
        ),
        (
            {"normalize_cfg": True},
            {"normalize_cfg": False},
            "Attribute 'normalize_cfg' is not the same for all samples: [True, False]",
        ),
        # The original read guidance (generate_batch) before num_steps: the first-named mismatch is guidance.
        (
            {"num_steps": 50, "guidance": 4.0},
            {"num_steps": 20, "guidance": 6.0},
            "Attribute 'guidance' is not the same for all samples: [4.0, 6.0]",
        ),
    ],
    ids=[
        "native-prompt-upsampling",
        "upsampler-seed",
        "upsampler-temperature",
        "upsampler-top-k",
        "sigma-max",
        "shift",
        "guidance-interval",
        "normalize-cfg",
        "guidance-before-num-steps",
    ],
)
def test_requests_differing_in_a_per_batch_attribute_are_rejected_before_loading(
    tmp_path: Path,
    pipeline: RecordingPipeline,
    monkeypatch: pytest.MonkeyPatch,
    first: dict[str, Any],
    second: dict[str, Any],
    message: str,
) -> None:
    # Without an endpoint ``prompt_upsampling: true`` selects the native upsampler (native_prompt_upsampling True).
    monkeypatch.delenv("PROMPT_UPSAMPLER_ENDPOINT_URL", raising=False)
    base = {"prompt": "A red cube.", "num_frames": 1}
    path = _requests(
        tmp_path, {"name": "first", **base, **first, "seed": 4}, {"name": "second", **base, **second, "seed": 5}
    )
    with pytest.raises(ValueError) as rejected:
        runner.run_inference([path], tmp_path / "out", pipeline=pipeline, max_num_seqs=2)
    # Reject the batch before publishing setup, samples or receipts.
    assert str(rejected.value) == message
    assert pipeline.calls == []
    assert _written(tmp_path / "out") == []
    if "prompt_upsampling" not in first:
        # One sample per batch (the default budget) generates both requests.
        results = runner.run_inference([path], tmp_path / "ok", pipeline=pipeline)
        assert [result.status for result in results] == ["success", "success"] and len(pipeline.calls) == 2


def test_a_distilled_model_packs_requests_with_different_guidance_and_shift(tmp_path: Path) -> None:
    # The original forced guidance 1.0 / shift None per batch for a distilled model and never read them. The
    # two-sample batch needs the per-sample geometry stand-in of runner_test.py.
    pipeline = _BatchPipeline(_snapshot(tmp_path))
    pipeline.snapshot.config["model"]["config"]["fixed_step_sampler_config"] = {"t_list": [1.0, 0.5]}
    base = {"prompt": "A red cube.", "num_frames": 1}
    path = _requests(
        tmp_path,
        {"name": "g4", **base, "guidance": 4.0, "shift": 3.0, "seed": 4},
        {"name": "g6", **base, "guidance": 6.0, "shift": 5.0, "seed": 5},
    )
    results = runner.run_inference([path], tmp_path / "out", pipeline=pipeline, max_num_seqs=2)
    assert [result.status for result in results] == ["success", "success"]
    assert len(pipeline.calls) == 1 and pipeline.calls[0]["seed"] == [4, 5]
    # The other attributes are still read per batch.
    path = _requests(
        tmp_path,
        {"name": "s50", **base, "num_steps": 50, "seed": 4},
        {"name": "s20", **base, "num_steps": 20, "seed": 5},
    )
    with pytest.raises(ValueError, match=re.escape("Attribute 'num_steps' is not the same for all samples: [50, 20]")):
        runner.run_inference([path], tmp_path / "steps", pipeline=pipeline, max_num_seqs=2)


def _built_samples(directory: Path, pipeline: RecordingPipeline, *requests: dict[str, Any]) -> tuple[list[Any], Any]:
    """The runner's own build of ``requests`` (no model work): the samples and the settings the planner reads."""
    directory.mkdir(parents=True, exist_ok=True)
    view = inferencer._request_view(pipeline.snapshot, None)
    prepared = inferencer._prepare_requests([_requests(directory, *requests)], directory / "out", view, None)
    samples, skipped = inferencer._build_samples(prepared, view, write_receipts=False)
    assert not skipped
    return samples, OmegaConf.create(view["model"]["config"])


def test_plan_replica_batches_shards_in_request_order_then_packs_and_judges(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    base = {"prompt": "A red cube.", "num_frames": 1}
    samples, settings = _built_samples(tmp_path, pipeline, *[{"name": f"s{i}", **base, "seed": i} for i in range(5)])
    port = SimpleNamespace(input_caption_key=settings.input_caption_key)

    def plan(replica_id: int, num_replicas: int, **budget: Any) -> list[list[str]]:
        batches = batching.plan_replica_batches(
            samples, replica_id=replica_id, num_replicas=num_replicas, settings=settings, prompt_port=port, **budget
        )
        return [[sample.name for sample in batch] for batch in batches]

    # Replica k takes samples k, k + R, ... in request order, then packs them under the budget.
    assert plan(0, 3, max_model_len=None, max_num_seqs=2) == [["s0", "s3"]]
    assert plan(1, 3, max_model_len=None, max_num_seqs=2) == [["s1", "s4"]]
    assert plan(2, 3, max_model_len=None, max_num_seqs=2) == [["s2"]]
    assert plan(0, 1, max_model_len=None, max_num_seqs=2) == [["s0", "s1"], ["s2", "s3"], ["s4"]]
    assert plan(0, 1, max_model_len=None, max_num_seqs=1) == [["s0"], ["s1"], ["s2"], ["s3"], ["s4"]]
    # A mismatch is judged inside this replica's own batches only: replica 0 of 2 never packs a with b.
    samples, settings = _built_samples(
        tmp_path / "mixed",
        pipeline,
        {"name": "a", **base, "seed": 4},
        {"name": "b", **base, "seed": 5, "guidance": 6.0},
        {"name": "c", **base, "seed": 6},
    )
    assert plan(0, 2, max_model_len=None, max_num_seqs=2) == [["a", "c"]]
    with pytest.raises(ValueError, match=re.escape("Attribute 'guidance' is not the same for all samples: [4.0, 6.0]")):
        plan(0, 1, max_model_len=None, max_num_seqs=2)


def test_two_replicas_reject_native_prompt_upsampling_before_loading_and_shard_the_rest(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A world of two one-rank replicas (WORLD_SIZE 2, a supplied executor with cp = cfgp = 1; rank 0 stands in with
    a one-rank group): an opted-in request is rejected in the build vote with the one-replica rule; without the
    opt-in this replica generates outputs 0 and 2 of three (the original mod-sharding)."""
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("PROMPT_UPSAMPLER_ENDPOINT_URL", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        inferencer, "_init_distributed", lambda: pytest.fail("an initialized group is adopted, not re-created")
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'gloo-init'}", rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        supplied = _ExecutorWithMesh(pipeline, cp_size=1, cfgp_size=1)
        base = {"prompt": "A red cube.", "num_frames": 1}
        path = _requests(
            tmp_path, {"name": "a", **base, "seed": 4, "prompt_upsampling": True}, {"name": "b", **base, "seed": 5}
        )
        with pytest.raises(ValueError) as rejected:
            runner.run_inference([path], tmp_path / "out", pipeline=supplied, device="cpu")
        assert str(rejected.value) == _ONE_REPLICA.format(replicas=2, names=["a"])
        assert pipeline.calls == []
        assert _written(tmp_path / "out") == []

        results = runner.run_inference(
            [_request(tmp_path, seed=4, num_outputs=3)], tmp_path / "ok", pipeline=supplied, device="cpu"
        )
        assert [call["seed"] for call in pipeline.calls] == [[4], [6]]
        assert [(result.status, result.args["seed"]) for result in results] == [("success", 4), ("success", 6)]
        assert dist.is_initialized()
    finally:
        dist.destroy_process_group()


# legacy: packages/cosmos3/cosmos3/inference_test.py (a51298a600c) -- the explicit-route (HR/SR) token estimate and
# packing preflight; the framework plans from the published settings before the pipeline loads.
def _hr_settings(max_num_tokens: int = 13_312, routes: dict[str, int] | None = None) -> Any:
    return OmegaConf.create(
        {
            "tokenizer": {
                "spatial_compression_factor": 16,
                "temporal_compression_factor": 4,
                "encode_chunk_frames": {"1080": 8} if routes is None else routes,
            },
            "diffusion_expert_config": {"patch_spatial": 2},
            "max_num_tokens_after_packing": max_num_tokens,
        }
    )


def _hr_sample(name: str = "hr", **fields: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        **_BASE,
        "name": name,
        "model_mode": ModelMode.TEXT2VIDEO,
        "num_frames": 17,
        "vision_size": (1920, 1088),
        "vision_tokenizer_resolution": "1080",
        "lr_vision_size": None,
        "multiview": None,
    }
    values.update(fields)
    return SimpleNamespace(**values)


def _hr_packed(
    items: list[SimpleNamespace], settings: Any, *, max_model_len: int | None, max_num_seqs: int | None
) -> list[list[str]]:
    return [
        [sample.name for sample in batch]
        for batch in batching.iter_packed_batches(
            items,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            num_tokens=lambda sample: batching.vision_token_estimate(sample, settings),
            high_resolution_limits=lambda sample: batching.high_resolution_packing_limits(sample, settings),
        )
    ]


def test_lr_to_hr_token_estimate_counts_the_lr_item() -> None:
    settings = _hr_settings()
    hr_tokens = batching.vision_token_estimate(_hr_sample(), settings)
    lr_to_hr_tokens = batching.vision_token_estimate(_hr_sample(lr_vision_size=(960, 544)), settings)

    # 1920x1088 and 960x544 over 16x16 VAE and 2x2 patches, at 5 latent frames for 17 pixel frames.
    assert hr_tokens == 60 * 34 * 5
    assert lr_to_hr_tokens == hr_tokens + 30 * 17 * 5


def test_explicit_route_batching_keeps_resolution_metadata_uniform() -> None:
    samples = [
        _hr_sample("hr-0", model_mode=ModelMode.TEXT2IMAGE, num_frames=1),
        _hr_sample("hr-1", model_mode=ModelMode.TEXT2IMAGE, num_frames=1),
        _hr_sample("legacy", model_mode=ModelMode.TEXT2IMAGE, num_frames=1, vision_tokenizer_resolution=None),
    ]

    assert _hr_packed(samples, _hr_settings(), max_model_len=None, max_num_seqs=3) == [["hr-0", "hr-1"], ["legacy"]]


def test_explicit_route_batching_resets_packed_tokens_at_compatibility_boundaries() -> None:
    # A legacy sample between explicit samples closes the batch and resets the packed-token sum.
    samples = [
        _hr_sample("a-0"),
        _hr_sample("a-1"),
        _hr_sample("legacy", vision_tokenizer_resolution=None),
        _hr_sample("b-0"),
        _hr_sample("b-1"),
    ]

    assert _hr_packed(samples, _hr_settings(max_num_tokens=20_404), max_model_len=None, max_num_seqs=4) == [
        ["a-0", "a-1"],
        ["legacy"],
        ["b-0", "b-1"],
    ]


def test_explicit_route_batching_resets_packed_tokens_at_a_singleton_boundary() -> None:
    # legacy: inference_test.py::test_explicit_route_batching_resets_packed_tokens_at_compatibility_boundaries closes a
    # batch at a ``get_batch_key`` change. The framework packer has no batch keys; its compatibility boundaries are the
    # samples that are always a batch of their own (reasoner, multiview, Transfer). An explicit-route sample at such a
    # boundary must reset the packed-token sum, or the next group (exactly the limit) would split.
    multiview = SimpleNamespace(views=["front"], has_control=False)
    samples = [
        _hr_sample("a-0"),
        _hr_sample("a-1"),
        _hr_sample("boundary", multiview=multiview),
        _hr_sample("b-0"),
        _hr_sample("b-1"),
    ]

    assert _hr_packed(samples, _hr_settings(max_num_tokens=20_404), max_model_len=None, max_num_seqs=4) == [
        ["a-0", "a-1"],
        ["boundary"],
        ["b-0", "b-1"],
    ]


def test_explicit_route_batching_rejects_an_unconfigured_tokenizer_route_before_data_loading() -> None:
    # The planner sees only the published settings, so it can check the route but not the loaded tokenizer's class;
    # the inferencer refuses a non-Wan loaded tokenizer before data loading
    # (runner_super_resolution_test.py::test_runtime_tokenizer_failures_are_refused_before_data_loading[tokenizer]).

    loaded: list[str] = []

    def load_after_preflight() -> Any:
        yield _hr_sample()
        loaded.append("loaded")

    with pytest.raises(ValueError, match="not available at runtime"):
        list(
            batching.iter_packed_batches(
                load_after_preflight(),
                max_model_len=None,
                max_num_seqs=1,
                num_tokens=lambda sample: 1,
                high_resolution_limits=lambda sample: batching.high_resolution_packing_limits(
                    sample, _hr_settings(routes={"480": 24})
                ),
            )
        )
    assert loaded == []


@pytest.mark.parametrize(("max_model_len", "max_num_seqs"), [(None, 1), (20_000, None)])
def test_explicit_route_batching_rejects_minimum_packed_token_overflow(
    max_model_len: int | None, max_num_seqs: int | None
) -> None:
    with pytest.raises(ValueError, match="requires at least 10202 packed tokens"):
        _hr_packed(
            [_hr_sample()], _hr_settings(max_num_tokens=10_201), max_model_len=max_model_len, max_num_seqs=max_num_seqs
        )


@pytest.mark.parametrize(("max_model_len", "max_num_seqs"), [(None, 2), (30_000, None)])
def test_explicit_route_batching_splits_on_model_packed_token_limit(
    max_model_len: int | None, max_num_seqs: int | None
) -> None:
    samples = [_hr_sample("a"), _hr_sample("b")]

    assert _hr_packed(samples, _hr_settings(), max_model_len=max_model_len, max_num_seqs=max_num_seqs) == [
        ["a"],
        ["b"],
    ]


@pytest.mark.parametrize("max_num_tokens", [10_202, -1])
def test_explicit_route_batching_accepts_exact_or_unlimited_model_limit(max_num_tokens: int) -> None:
    assert _hr_packed(
        [_hr_sample()], _hr_settings(max_num_tokens=max_num_tokens), max_model_len=None, max_num_seqs=1
    ) == [["hr"]]


def test_validate_batch_refuses_mixing_lr_to_hr_and_other_requests() -> None:
    # The stand-ins carry the fields validate_batch reads ahead of this check.
    settings = OmegaConf.create({"high_resolution": {"sr_workflow": "sequence_lr_conditioning"}})
    common = {"enable_sound": False, "multiview": None}
    batch = [_sample(name="sr", lr_resolution="544", **common), _sample(name="plain", lr_resolution=None, **common)]

    with pytest.raises(ValueError, match="Cannot mix LR-to-HR and non-SR requests in one batch"):
        batching.validate_batch(batch, settings, _PROMPT_PORT)


def _dataset_model(*, spatial: int = 16, temporal: int = 4, patch: int = 2) -> Any:
    return SimpleNamespace(
        tokenizer_vision_gen=SimpleNamespace(spatial_compression_factor=spatial, temporal_compression_factor=temporal),
        config=SimpleNamespace(diffusion_expert_config=SimpleNamespace(patch_spatial=patch)),
    )


def _dataset_sample(tmp_path: Path, name: str, *, num_outputs: int = 1, seed: int | None = 7) -> Any:
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides

    return OmniSampleOverrides(
        name=name,
        model_mode="text2video",
        prompt="p",
        num_frames=9,
        resolution="480",
        aspect_ratio="16,9",
        seed=seed,
        num_outputs=num_outputs,
        output_dir=tmp_path / name,
    ).build_sample(
        model_config=SimpleNamespace(
            action_gen=False,
            sound_gen=False,
            resolution="480",
            tokenizer=SimpleNamespace(temporal_compression_factor=4),
            vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
            video_temporal_causal=False,
            fixed_step_sampler_config=None,
            rectified_flow_inference_config=SimpleNamespace(shift=5.0),
        )
    )


def test_create_batches_from_dataset_expands_outputs_and_wraps_variable_shape_keys(tmp_path: Path) -> None:
    # legacy: inference.py:2792 -- every writing sample is output-indexed and seed-expanded; video/action/action_raw/
    # domain_id travel as per-sample lists so variable sizes merge by list extension.
    a = _dataset_sample(tmp_path, "a", num_outputs=2)
    b = _dataset_sample(tmp_path, "b")
    data_a = {"video": torch.zeros(1, 3, 9, 8, 8), "domain_id": torch.tensor(3), "fps": torch.tensor([16.0])}
    data_b = {"video": torch.zeros(1, 3, 9, 4, 4), "domain_id": torch.tensor(5), "fps": torch.tensor([16.0])}
    batches = list(batching.create_batches_from_dataset([(a, data_a), (b, data_b)], _dataset_model(), max_num_seqs=3))
    assert len(batches) == 1
    chunk_args, merged = batches[0]
    # The two-output sample expands into index directories; the single-output sample keeps its own directory.
    assert [sa.output_dir.name for sa in chunk_args] == ["0", "1", "b"]
    assert [sa.seed for sa in chunk_args] == [7, 8, 7]
    assert all(sa.num_outputs == 1 for sa in chunk_args)
    assert [v.shape for v in merged["video"]] == [(3, 9, 8, 8), (3, 9, 8, 8), (3, 9, 4, 4)]
    assert [int(d) for d in merged["domain_id"]] == [3, 3, 5]
    assert merged["fps"].tolist() == [16.0, 16.0, 16.0]
    # Siblings own their top-level dict: a caller-side reassignment on one merged batch does not leak.
    single = list(batching.create_batches_from_dataset([(a, data_a)], _dataset_model(), max_num_seqs=1))
    single[0][1]["domain_id"] = ["changed"]
    assert isinstance(single[1][1]["domain_id"][0], torch.Tensor)


def test_create_batches_from_dataset_packs_by_tokens_of_the_loaded_model(tmp_path: Path) -> None:
    samples = [(_dataset_sample(tmp_path, n, seed=None), {"video": torch.zeros(1, 3, 9, 8, 8)}) for n in "abc"]
    model = _dataset_model()
    per_sample = batching.vision_token_count(
        samples[0][0], spatial_compression_factor=16, temporal_compression_factor=4, patch_spatial=2
    )
    two = list(batching.create_batches_from_dataset(samples, model, max_model_len=2 * per_sample))
    assert [len(chunk) for chunk, _ in two] == [2, 1]
    with pytest.raises(ValueError, match="requires a vision tokenizer"):
        list(batching.create_batches_from_dataset(samples, SimpleNamespace(tokenizer_vision_gen=None), max_model_len=1))
    with pytest.raises(ValueError, match="Expected video to be a tensor"):
        list(batching.create_batches_from_dataset([(samples[0][0], {"video": [1]})], model, max_num_seqs=1))


@pytest.mark.parametrize("modes", [(ModelMode.POLICY, ModelMode.WAM), (ModelMode.WAM, ModelMode.POLICY)])
def test_standalone_policy_and_wam_use_separate_batches(
    tmp_path: Path, pipeline: RecordingPipeline, modes: tuple[ModelMode, ModelMode]
) -> None:
    samples, settings = _built_samples(
        tmp_path, pipeline, *[{"name": mode.value, "prompt": "Reach", "num_frames": 5, "seed": 1} for mode in modes]
    )
    for sample, mode in zip(samples, modes, strict=True):
        sample.model_mode = mode
    batches = batching.plan_replica_batches(
        samples,
        replica_id=0,
        num_replicas=1,
        settings=settings,
        prompt_port=SimpleNamespace(input_caption_key=settings.input_caption_key),
        max_model_len=None,
        max_num_seqs=2,
    )
    assert [[sample.model_mode for sample in batch] for batch in batches] == [[modes[0]], [modes[1]]]
