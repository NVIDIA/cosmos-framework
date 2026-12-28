# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Episode isolation, reconnect replay and fencing at the session boundary."""

import asyncio
from uuid import uuid4

import msgpack
import pytest

from cosmos_framework.posttrain.model.vpp2.serving.history import History, decompress_frame
from cosmos_framework.posttrain.model.vpp2.serving.sessions import SessionError, Sessions

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_reconnect_replays_once_and_fences_missing_history():
    async def run():
        store = Sessions(
            dict(
                protocol="vpp2-history-v1",
                history_frames=8,
                history_stride=25,
                seed=1,
                video_seed_offset=10,
                replan_steps=24,
            ),
            capacity=1,
        )
        name = uuid4().hex
        binding = store.open(name)
        request = dict(
            binding,
            session_id=name,
            operation="observe",
            observation={
                "vision": {name: {"color": b"rgb"} for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                "state": {},
                "instruction": "pick",
            },
        )
        first = await store.call(request, None)
        assert await store.call(request, None) == first
        assert store.sessions[name].history.step == 0
        assert store.open(name)["generation"] == binding["generation"]
        with pytest.raises(SessionError, match="Out-of-order"):
            await store.call(dict(request, observation={}), None)
        with pytest.raises(SessionError, match="incarnation"):
            await store.call(dict(request, incarnation=uuid4().hex), None)
        with pytest.raises(SessionError, match="capacity"):
            store.open(uuid4().hex)
        store.sessions[name].touched -= store.ttl + 1
        with pytest.raises(SessionError, match="expired"):
            await store.call(dict(request, sequence=1), None)
        del store.sessions[name]
        replacement = store.open(name)
        assert replacement["generation"] != binding["generation"]
        with pytest.raises(SessionError, match="missing"):
            await store.call(request, None)

    asyncio.run(run())


def test_batched_observations_preserve_native_history_and_replay():
    async def run():
        metadata = dict(
            protocol="vpp2-history-v1",
            history_frames=8,
            history_stride=25,
            replan_steps=24,
            seed=1,
            video_seed_offset=10,
        )
        store, reference = Sessions(metadata), History(metadata)
        name = uuid4().hex
        binding = store.open(name)
        observations = []
        for step in range(201):
            observation = dict(
                vision={camera: {"color": step} for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                state={"step": step},
                instruction="pick",
            )
            reference.observe(observation)
            observations.append(dict(step=step, observation=observation))
        for sequence, start in enumerate(range(0, len(observations), 24)):
            request = dict(
                binding,
                session_id=name,
                sequence=sequence,
                operation="observe",
                observations=observations[start : start + 24],
            )
            first, retry = await asyncio.gather(store.call(request, None), store.call(request, None))
            assert first == retry
            assert store.sessions[name].history.step == min(start + 24, len(observations)) - 1
        request = store.sessions[name].history.request()
        assert request == reference.request()
        selected = [
            msgpack.unpackb(decompress_frame(request["frames"][i]), raw=False)["vision"]["cam_head"]["color"]
            for i in request["indices"]
        ]
        assert selected == [0, 25, 50, 75, 100, 125, 150, 175, 200]
        assert len(reference.frames) == 176
        reference.committed()
        assert reference.request()["action_seed"] == request["action_seed"] + 1
        reset = History(metadata)
        reset.observe(observations[0]["observation"])
        assert reset.request()["indices"] == [0] * 9
        assert reset.request()["action_seed"] == metadata["seed"]
        assert store.sessions[name].sequence == (len(observations) + 23) // 24

    asyncio.run(run())


@pytest.mark.parametrize("steps", [[0, 0], [1, 2], [True], [], list(range(33))])
def test_invalid_observation_batch_does_not_append_and_fails_closed(steps):
    async def run():
        store = Sessions(
            dict(
                protocol="vpp2-history-v1",
                history_frames=8,
                history_stride=25,
                seed=1,
                video_seed_offset=10,
                replan_steps=24,
            )
        )
        name = uuid4().hex
        binding = store.open(name)
        request = dict(
            binding,
            session_id=name,
            operation="observe",
            observations=[dict(step=step, observation={}) for step in steps],
        )
        with pytest.raises(ValueError):
            await store.call(request, None)
        assert store.sessions[name].history.step == -1
        with pytest.raises(SessionError, match="failed"):
            await store.call(request, None)

    asyncio.run(run())


def test_lossless_frame_payload_preserves_numpy_bytes():
    import zlib

    import msgpack_numpy
    import numpy as np

    original = np.random.default_rng(2).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    encoded = msgpack.unpackb(
        msgpack.packb(
            {
                "vision": {name: {"color": original} for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                "state": {},
                "instruction": "pick",
            },
            default=msgpack_numpy.encode,
            use_bin_type=True,
        ),
        raw=False,
        strict_map_key=False,
    )
    history = History(
        dict(
            protocol="vpp2-history-v1",
            history_frames=8,
            history_stride=25,
            seed=1,
            video_seed_offset=1000003,
            replan_steps=24,
        )
    )
    history.observe(encoded)
    frames = history.request()["frames"]
    decoded = msgpack.unpackb(decompress_frame(frames[0]), raw=False, object_hook=msgpack_numpy.decode)
    for camera in decoded["vision"].values():
        np.testing.assert_array_equal(camera["color"], original)
    with pytest.raises(ValueError, match="oversized"):
        decompress_frame(zlib.compress(b"a" * ((16 << 20) + 1)))
    with pytest.raises(ValueError, match="Invalid"):
        decompress_frame(frames[0] + b"trailing")


@pytest.mark.parametrize("replan_steps", [24, 25])
def test_sampled_history_matches_dense_boundaries_and_rejects_inexact_inputs(replan_steps):
    metadata = dict(
        protocol="vpp2-history-v1",
        history_frames=8,
        history_stride=25,
        replan_steps=replan_steps,
        seed=1,
        video_seed_offset=10,
    )
    dense, sampled = History(metadata), History(metadata)
    with pytest.raises(ValueError, match="replan_steps"):
        History(dict(metadata, replan_steps=33))
    # The replan cadence is the server's parameter: metadata without it is refused, never assumed.
    with pytest.raises(ValueError, match="replan_steps"):
        History({key: value for key, value in metadata.items() if key != "replan_steps"})
    with pytest.raises(ValueError, match="Unsupported"):
        History(dict(metadata, history_stride=24))
    from types import SimpleNamespace

    from cosmos_framework.posttrain.model.vpp2.serving.server import VPP2Serving

    with pytest.raises(ValueError, match="replan_steps"):
        VPP2Serving(SimpleNamespace(describe=lambda: dict(metadata, replan_steps=33)), omni=True)
    targets = range(0, 251, replan_steps)
    needed = {0} | {max(0, target - offset * 25) for target in targets for offset in range(8)}
    for step in range(max(targets) + 1):
        observation = dict(
            vision={camera: {"color": step} for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
            state={"step": step},
            instruction="pick",
        )
        dense.observe(observation)
        if step in needed:
            sampled.observe_batch([dict(step=step, observation=observation)])
        if step not in targets:
            continue
        context = dict(step=step, instruction="place" if step >= 175 else "pick")
        # Identical config, compressed RGB, frame indices, latest state, instruction and seeds.
        assert sampled.request(context) == dense.request(context)
        assert sampled.request()["instruction"] == "pick"
        for history in (dense, sampled):
            history.committed()
    assert len(dense.frames) == 176 and len(sampled.frames) <= 176
    if replan_steps == 25:
        assert len(sampled.frames) == 8  # The episode anchor is retained separately.
    for bad_step in (sampled.step, sampled.step - 1, -1):
        with pytest.raises(ValueError, match="physical steps"):
            sampled.observe_batch([dict(step=bad_step, observation=observation)])
    for context in (
        dict(step=sampled.step - 1, instruction="pick"),
        dict(step=sampled.step, instruction="pick", state={}),
    ):
        with pytest.raises(ValueError):
            sampled.request(context)
    # Missing history is rejected at inference, not at upload, even for a matched cadence.
    sampled.observe_batch([dict(step=300, observation=observation)])
    with pytest.raises(ValueError, match="Missing required physical history frames"):
        sampled.request()
    sampled.observe(observation)  # Implicit observations always mean the next physical step.
    assert sampled.step == 301
    reset = History(metadata)
    with pytest.raises(ValueError, match="physical steps"):
        reset.observe_batch([dict(step=25, observation=observation)])
    reset.observe_batch([dict(step=0, observation=observation)])
    assert reset.request()["action_seed"] == metadata["seed"]
    assert reset.request()["indices"] == [0] * 9
