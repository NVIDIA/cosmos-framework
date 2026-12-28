# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The episode-package sink: layout, publish protocol, duplicates, and schema checks."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied.sink import make_frame, package_files, sha256_file
from cosmos_framework.posttrain.embodied.sinks.package import EpisodeVideoEncoder, PackageSink
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, Outcome

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

KEY = EpisodeKey(suite="demo", task="pick", instance=3, seed=7, attempt=0)


class _CountingEncoder:
    """Writes the number of frames it received; stands in for HEVC so tests need no pyav."""

    def __init__(self, path: str, **_: object) -> None:
        self.path, self.frames = path, 0

    def add_frame(self, frame: np.ndarray) -> None:
        assert frame.ndim == 3
        self.frames += 1

    def finish(self) -> None:
        with open(self.path, "w") as f:
            f.write(str(self.frames))

    def abort(self) -> None:
        if os.path.exists(self.path):
            os.remove(self.path)


def _sink(root, **kw) -> PackageSink:
    return PackageSink(str(root), encoder_factory=_CountingEncoder, **kw)


def _view(cameras=("head", "wrist"), extrinsics=False, hw=(4, 6)) -> dict:
    view = {c: np.zeros((*hw, 3), np.uint8) for c in cameras}
    view["state61"] = np.arange(3, dtype=np.float32)
    view["raw_proprio"] = np.arange(5, dtype=np.float32)
    if extrinsics:
        view["robot2cam"] = np.ones((len(cameras), 7), np.float32)
    return view


def _frame(t: int, *, last: bool = False, view: dict | None = None, info: dict | None = None):
    return make_frame(
        step_idx=t,
        view=view if view is not None else _view(),
        action=np.full(2, t, np.float32),
        reward=float(t),
        terminated=last,
        truncated=False,
        info=info or {},
        policy_info={},
    )


def _write(sink: PackageSink, n: int = 3, key: EpisodeKey = KEY, **frame_kw) -> str:
    writer = sink.open_episode(key, {"unit_id": "u1", "lane": 0})
    for t in range(n):
        writer.append(_frame(t, last=t == n - 1, **frame_kw))
    return writer.commit(Outcome.SUCCESS, {"steps": n, "score": np.float32(0.5), "bad": float("nan")})


def test_a_committed_package_has_exactly_the_contract_files_and_verifiable_hashes(tmp_path):
    uri = _write(_sink(tmp_path, static_meta={"code_ref": "abc"}))
    pkg = tmp_path / "pick" / "pick_i0003_s7_a0"
    assert uri == f"file://{pkg}"
    assert sorted(os.listdir(pkg)) == sorted((*package_files(("head", "wrist")), "READY"))
    meta = json.loads((pkg / "episode.json").read_text())
    assert meta["package_id"] == pkg.name
    assert meta["cameras"] == ["head", "wrist"]
    assert meta["camera_shapes"] == {"head": [4, 6], "wrist": [4, 6]}
    assert (meta["length"], meta["success"], meta["ended_terminated"]) == (3, True, True)
    assert (meta["code_ref"], meta["unit_id"], meta["lane"]) == ("abc", "u1", 0)
    assert meta["metrics"] == {"steps": 3, "score": 0.5, "bad": "nan"}
    for name, digest in meta["payload_sha256"].items():
        assert sha256_file(str(pkg / name)) == digest
    assert (pkg / "head.mp4").read_text() == "3"
    assert os.listdir(tmp_path / "_tmp") == []


def test_frames_npz_holds_one_row_per_executed_action(tmp_path):
    _write(_sink(tmp_path), n=4)
    frames = np.load(tmp_path / "pick" / "pick_i0003_s7_a0" / "frames.npz")
    assert sorted(frames.files) == ["action", "raw_proprio", "reward", "state61", "terminated", "truncated"]
    assert frames["action"].shape == (4, 2) and frames["state61"].shape == (4, 3)
    assert frames["terminated"].tolist() == [False, False, False, True]
    assert frames["reward"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_extrinsics_and_goal_counts_are_recorded_when_the_session_reports_them(tmp_path):
    _write(_sink(tmp_path), view=_view(extrinsics=True), info={"goal_satisfied": 1, "goal_total": 4})
    pkg = tmp_path / "pick" / "pick_i0003_s7_a0"
    frames = np.load(pkg / "frames.npz")
    assert frames["robot2cam"].shape == (3, 2, 7)
    assert frames["goal_satisfied"].tolist() == [1, 1, 1] and int(frames["goal_total"]) == 4
    assert json.loads((pkg / "episode.json").read_text())["goal_total"] == 4


def test_a_second_writer_of_one_identity_returns_the_incumbent_and_discards_its_copy(tmp_path):
    sink = _sink(tmp_path)
    first = _write(sink)
    second = _write(sink)
    assert second == first
    assert (sink.published, sink.duplicates_discarded) == (1, 1)
    assert os.listdir(tmp_path / "_tmp") == []
    assert sink.already_landed(KEY) == first


def test_a_remnant_without_ready_is_never_published_over(tmp_path):
    sink = _sink(tmp_path)
    os.makedirs(tmp_path / "pick" / "pick_i0003_s7_a0")
    with pytest.raises(FileExistsError, match="without READY"):
        _write(sink)
    assert sink.already_landed(KEY) is None


@pytest.mark.parametrize(
    ("frames", "last", "message"),
    [(0, False, "no frames"), (2, False, "neither terminated nor truncated")],
)
def test_an_unpublishable_episode_leaves_nothing_behind(tmp_path, frames, last, message):
    sink = _sink(tmp_path)
    writer = sink.open_episode(KEY, {})
    for t in range(frames):
        writer.append(_frame(t, last=last))
    with pytest.raises(ValueError, match=message):
        writer.commit(Outcome.FAILURE, {})
    assert sink.already_landed(KEY) is None
    assert os.listdir(tmp_path / "_tmp") == []


def test_abort_leaves_no_marker_and_no_files(tmp_path):
    sink = _sink(tmp_path)
    writer = sink.open_episode(KEY, {})
    writer.append(_frame(0))
    writer.abort("lane fault")
    assert os.listdir(tmp_path / "_tmp") == []
    assert sink.already_landed(KEY) is None


@pytest.mark.parametrize(
    ("second_view", "message"),
    [(_view(cameras=("head",)), "cameras"), (_view(extrinsics=False), "robot2cam")],
)
def test_a_frame_that_changes_the_episode_schema_is_refused(tmp_path, second_view, message):
    writer = _sink(tmp_path).open_episode(KEY, {})
    writer.append(_frame(0, view=_view(extrinsics=True)))
    if message == "cameras":
        second_view["robot2cam"] = np.ones((2, 7), np.float32)
    with pytest.raises(ValueError, match=message):
        writer.append(_frame(1, view=second_view))
    writer.abort("test")


def test_the_default_encoder_writes_a_decodable_hevc_stream(tmp_path):
    import av

    _write(PackageSink(str(tmp_path)), n=5, view=_view(hw=(64, 64)))
    with av.open(str(tmp_path / "pick" / "pick_i0003_s7_a0" / "head.mp4")) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "hevc"
        assert sum(1 for _ in container.decode(stream)) == 5


def test_parallel_video_encoders_keep_native_thread_count_bounded(tmp_path: Path) -> None:
    import av

    task_dir = Path("/proc/self/task")
    if not task_dir.is_dir():
        pytest.skip("native thread accounting requires Linux /proc")
    baseline = len(list(task_dir.iterdir()))
    threads = 2
    encoders = [
        EpisodeVideoEncoder(
            str(tmp_path / f"camera-{i}.mp4"), fps=15, crf=30, gop=8, encoder_threads=threads, queue_size=1
        )
        for i in range(4)
    ]
    try:
        # A one-frame queue forces the first frame through each real codec before
        # the third put returns, leaving all native encoder pools alive to count.
        for i in range(3):
            for encoder in encoders:
                encoder.add_frame(np.full((64, 64, 3), i * 80, dtype=np.uint8))
        native_threads = len(list(task_dir.iterdir()))
        assert native_threads <= baseline + len(encoders) * (threads + 6)
    finally:
        for encoder in encoders:
            encoder.finish()
    for encoder in encoders:
        with av.open(encoder.video_path) as container:
            stream = container.streams.video[0]
            assert stream.codec_context.name == "hevc"
            frames = list(container.decode(stream))
            assert len(frames) == 3
            assert all(frame.width == 64 and frame.height == 64 for frame in frames)
            assert [frame.pts for frame in frames] == sorted(frame.pts for frame in frames)


@pytest.mark.parametrize(
    "task",
    ["../escape", "/abs", "a/b", "_tmp", ".hidden", ""],
    ids=["parent", "absolute", "separator", "reserved", "hidden", "empty"],
)
def test_a_task_name_that_is_not_one_path_component_is_refused(tmp_path, task):
    with pytest.raises(ValueError, match="not a safe path component"):
        _sink(tmp_path).open_episode(EpisodeKey(suite="demo", task=task, instance=0, seed=0), {})
    assert os.listdir(tmp_path) == ["_tmp"] and os.listdir(tmp_path / "_tmp") == []


def test_a_camera_name_that_is_not_one_path_component_is_refused(tmp_path):
    sink = _sink(tmp_path)
    writer = sink.open_episode(KEY, {})
    with pytest.raises(ValueError, match="not a safe path component"):
        writer.append(_frame(0, view=_view(cameras=("../head",))))
    writer.abort("test")
    assert os.listdir(tmp_path / "_tmp") == []


def test_a_racer_that_lands_between_the_checks_is_returned_not_raised(tmp_path, monkeypatch):
    sink = _sink(tmp_path)
    winner = _write(sink)
    landed = sink.already_landed
    calls = []

    def late(key):
        calls.append(key)
        return None if len(calls) == 1 else landed(key)

    monkeypatch.setattr(sink, "already_landed", late)
    assert _write(sink) == winner
    assert (sink.published, sink.duplicates_discarded) == (1, 1)
    assert os.listdir(tmp_path / "_tmp") == []


class _FailingFinish(_CountingEncoder):
    aborted: list[str] = []

    def finish(self) -> None:
        if self.path.endswith("wrist.mp4"):
            raise RuntimeError("disk full")
        super().finish()

    def abort(self) -> None:
        self.aborted.append(os.path.basename(self.path))
        super().abort()


def test_a_commit_that_fails_stops_every_encoder_and_leaves_nothing_behind(tmp_path):
    sink = PackageSink(str(tmp_path), encoder_factory=_FailingFinish)
    writer = sink.open_episode(KEY, {})
    writer.append(_frame(0, last=True))
    with pytest.raises(RuntimeError, match="disk full"):
        writer.commit(Outcome.SUCCESS, {})
    assert sorted(_FailingFinish.aborted) == ["head.mp4", "wrist.mp4"]
    assert os.listdir(tmp_path / "_tmp") == [] and sink.already_landed(KEY) is None


class _DeadEncoder(EpisodeVideoEncoder):
    def _run(self) -> None:
        self._error = RuntimeError("encode failed")


@pytest.mark.parametrize("call", ["add_frame", "finish"])
def test_a_failed_encoder_raises_instead_of_blocking_on_its_full_queue(tmp_path, call):
    enc = _DeadEncoder(str(tmp_path / "head.mp4"), fps=30, crf=30, gop=8, encoder_threads=1, queue_size=1)
    enc._thread.join()
    enc._queue.put(np.zeros((2, 2, 3), np.uint8))  # full: an unbounded put would block forever
    with pytest.raises(RuntimeError, match="failed"):
        enc.add_frame(np.zeros((2, 2, 3), np.uint8)) if call == "add_frame" else enc.finish()


def test_a_missing_pyav_fails_the_encoder_through_its_error_path(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)
    enc = EpisodeVideoEncoder(str(tmp_path / "head.mp4"), fps=30, crf=30, gop=8, encoder_threads=1, queue_size=1)
    enc._thread.join()
    with pytest.raises(RuntimeError, match="failed") as raised:
        enc.add_frame(np.zeros((2, 2, 3), np.uint8))
    assert isinstance(raised.value.__cause__, ImportError)
    # The driver sends only repr(exc) across the worker boundary.
    error = json.loads(json.dumps({"error": repr(raised.value)}))["error"]
    cause = raised.value.__cause__
    assert type(cause).__name__ in error
    assert str(cause) in error
