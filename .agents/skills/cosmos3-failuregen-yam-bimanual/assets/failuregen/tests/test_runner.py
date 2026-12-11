# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Who takes which run. Getting this wrong cost a night of cluster time twice over.

Both failures were silent in the sense that matters: nothing raised where the mistake was made.
A rank-local skip surfaced later as an NCCL abort in a different part of the stack, and a stranded
claim surfaced as a batch that simply stopped finishing.
"""

from __future__ import annotations

import os
import runpy
import sys
import time
from pathlib import Path

import av
import numpy as np
import pytest
from failuregen.runner import agree, all_ok, decide, is_complete, run_manifest, video_decodes


def write_video(mp4, frames=3):
    """A small real clip, encoded the way the stitched output is: tests of completion need one."""
    with av.open(str(mp4), "w") as container:
        stream = container.add_stream("h264", rate=5)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for index in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 40 * index, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_a_free_run_is_taken_and_claimed(tmp_path):
    run = tmp_path / "run"
    assert decide(run, claim_timeout_s=900) == "take"
    assert (run / ".claim").is_file()


def test_a_finished_run_is_skipped_as_done(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write_video(run / "synth.mp4")
    (run / ".complete").touch()
    assert decide(run, claim_timeout_s=900) == "done"
    assert not (run / ".claim").exists()  # no need to claim what is already rendered


@pytest.mark.parametrize("damage", ["empty", "truncated", "not a video"])
def test_a_marked_run_whose_video_does_not_decode_is_taken_again(tmp_path, damage):
    """The marker says rendering finished; it says nothing about what is in the file today. A copy
    that stopped halfway leaves markers next to empty or cut-off videos, and skipping those as done
    hands the next stage clips nobody can open."""
    run = tmp_path / "run"
    run.mkdir()
    video = run / "synth.mp4"
    write_video(video)
    assert video_decodes(video)
    if damage == "empty":
        video.write_bytes(b"")
    elif damage == "truncated":
        video.write_bytes(video.read_bytes()[:64])
    else:
        video.write_bytes(b"finished video")
    (run / ".complete").touch()

    assert not is_complete(run)
    assert decide(run, claim_timeout_s=900) == "take"
    assert (run / ".claim").is_file()
    assert (run / ".complete").is_file() and video.is_file()  # the decision leaves both in place


def test_a_marker_without_a_video_is_not_done(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / ".complete").touch()
    assert decide(run, claim_timeout_s=900) == "take"


def test_a_video_cut_off_after_its_index_is_not_done(tmp_path):
    """A file can open and still be cut short: with the index written first, the container and the
    first frames read fine and only decoding to the end finds the missing data."""
    run = tmp_path / "run"
    run.mkdir()
    video = run / "synth.mp4"
    rng = np.random.default_rng(0)
    with av.open(str(video), "w", options={"movflags": "faststart"}) as container:
        stream = container.add_stream("h264", rate=5)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for _ in range(12):
            frame = av.VideoFrame.from_ndarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    assert video_decodes(video)
    whole = video.read_bytes()
    assert whole.index(b"moov") < whole.index(b"mdat")  # the index really is in front
    video.write_bytes(whole[: len(whole) * 3 // 4])
    (run / ".complete").touch()

    with av.open(str(video)) as container:  # it still opens, and its first frame still decodes
        assert next(container.decode(container.streams.video[0])) is not None
    assert not video_decodes(video)
    assert decide(run, claim_timeout_s=900) == "take"


def test_the_smoke_fixture_gets_the_documented_decisions(tmp_path, monkeypatch):
    """The CPU resume check under assets/smoke/resume promises these three answers."""
    fixture = Path(__file__).resolve().parents[2] / "smoke" / "resume" / "make_fixture.py"
    if not fixture.is_file():
        pytest.skip("needs assets/smoke/resume beside the package; this copy of the package has none")
    root = tmp_path / "resume"
    monkeypatch.setattr(sys, "argv", [str(fixture), str(root)])
    runpy.run_path(str(fixture), run_name="__main__")

    decisions = {name: decide(root / name, claim_timeout_s=900) for name in ("valid", "empty", "truncated")}
    assert decisions == {"valid": "done", "empty": "take", "truncated": "take"}


def test_a_live_claim_is_left_to_its_owner(tmp_path):
    run = tmp_path / "run"
    assert decide(run, claim_timeout_s=900) == "take"
    assert decide(run, claim_timeout_s=900) == "claimed"


def test_a_claim_from_a_dead_worker_is_stolen(tmp_path):
    """A worker that dies mid-run leaves a claim with no output. Without an expiry that run is
    stranded for the rest of the batch, and the batch never finishes."""
    run = tmp_path / "run"
    assert decide(run, claim_timeout_s=900) == "take"
    claim = run / ".claim"
    stale = time.time() - 3600
    os.utime(claim, (stale, stale))

    assert decide(run, claim_timeout_s=900) == "take"
    assert claim.stat().st_mtime > stale  # stealing resets the clock for the next worker
    assert decide(run, claim_timeout_s=900) == "claimed"


def test_a_stale_claim_on_a_finished_run_is_still_done(tmp_path):
    run = tmp_path / "run"
    decide(run, claim_timeout_s=900)
    write_video(run / "synth.mp4")
    (run / ".complete").touch()
    stale = time.time() - 3600
    os.utime(run / ".claim", (stale, stale))
    assert decide(run, claim_timeout_s=900) == "done"  # output wins over an expired claim


def test_a_damaged_finished_run_is_not_held_by_the_claim_of_its_own_render(tmp_path):
    """A finished run keeps the claim of the render that published it. That claim is older than the
    marker, so it must not make a damaged run wait out the timeout as if a worker still held it."""
    run = tmp_path / "run"
    assert decide(run, claim_timeout_s=900) == "take"
    started = time.time() - 60  # the render took a minute: far inside the timeout
    os.utime(run / ".claim", (started, started))
    write_video(run / "synth.mp4")
    (run / ".complete").touch()
    assert decide(run, claim_timeout_s=900) == "done"
    (run / "synth.mp4").write_bytes(b"")

    assert decide(run, claim_timeout_s=900) == "take"
    assert decide(run, claim_timeout_s=900) == "claimed"  # the claim just taken is a live one


def test_the_agreement_helpers_pass_through_without_a_process_group():
    """Single-process runs must behave exactly as if every rank agreed, so the same code path
    works on a laptop and on four ranks."""
    assert agree("take") == "take"
    assert agree(None) is None
    assert all_ok(True) is True
    assert all_ok(False) is False


def test_interrupted_video_is_retried_then_skipped_after_success(tmp_path, monkeypatch):
    from failuregen import rollout

    run = tmp_path / "interrupted"
    run.mkdir()
    (run / "synth.mp4").write_bytes(b"partial video")
    (run / ".claim").touch()
    stale = time.time() - 3600
    os.utime(run / ".claim", (stale, stale))
    calls = []

    def render(profile, model, entry, run_dir, donor, **kwargs):
        calls.append(entry["name"])
        write_video(run_dir / "synth.mp4")

    monkeypatch.setattr(rollout, "render", render)
    runs = [{"name": "interrupted"}]
    result = run_manifest(None, None, runs, {}, tmp_path)
    assert result["rendered"] == 1 and result["failed"] == []
    assert calls == ["interrupted"]
    assert (run / ".complete").is_file()
    assert decide(run, 900) == "done"
    assert run_manifest(None, None, runs, {}, tmp_path)["attempted"] == 0


def test_failed_video_write_is_not_marked_complete(tmp_path, monkeypatch):
    from failuregen import rollout

    def render(profile, model, entry, run_dir, donor, **kwargs):
        (run_dir / "synth.mp4").touch()
        raise RuntimeError("interrupted encode")

    monkeypatch.setattr(rollout, "render", render)
    result = run_manifest(None, None, [{"name": "interrupted"}], {}, tmp_path)
    assert result["failed"] == ["interrupted"]
    assert not (tmp_path / "interrupted" / ".complete").exists()
    assert decide(tmp_path / "interrupted", 900) == "take"


def test_a_render_that_leaves_an_unreadable_video_is_not_marked_complete(tmp_path, monkeypatch):
    """Publishing uses the same test as resuming. Otherwise a run could be marked complete, fail the
    check on the next start, and be rendered again on every resume without ever being reported."""
    from failuregen import rollout

    def render(profile, model, entry, run_dir, donor, **kwargs):
        (run_dir / "synth.mp4").write_bytes(b"finished video")

    monkeypatch.setattr(rollout, "render", render)
    result = run_manifest(None, None, [{"name": "unreadable"}], {}, tmp_path)
    assert result["rendered"] == 0 and result["failed"] == ["unreadable"]
    assert not (tmp_path / "unreadable" / ".complete").exists()
    assert not (tmp_path / "unreadable" / ".claim").exists()  # released for another attempt


def test_a_damaged_finished_run_is_rendered_again_on_resume(tmp_path, monkeypatch):
    from failuregen import rollout

    for name in ("kept", "damaged"):
        (tmp_path / name).mkdir()
        write_video(tmp_path / name / "synth.mp4")
        (tmp_path / name / ".complete").touch()
    (tmp_path / "damaged" / "synth.mp4").write_bytes((tmp_path / "damaged" / "synth.mp4").read_bytes()[:64])
    calls = []

    def render(profile, model, entry, run_dir, donor, **kwargs):
        calls.append(entry["name"])
        write_video(run_dir / "synth.mp4")

    monkeypatch.setattr(rollout, "render", render)
    runs = [{"name": "kept"}, {"name": "damaged"}]
    result = run_manifest(None, None, runs, {}, tmp_path)
    assert calls == ["damaged"] and result["rendered"] == 1 and result["attempted"] == 1
    assert run_manifest(None, None, runs, {}, tmp_path)["attempted"] == 0


def test_other_ranks_walk_the_list_rank_zero_built(tmp_path, monkeypatch):
    """Every rank runs the loop, and only rank 0 looks at the outputs. A rank that built its own list
    while another worker was publishing a run would be one run out of step with rank 0, and would meet
    nobody in the model's collectives."""
    from failuregen import rollout, runner

    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        write_video(tmp_path / name / "synth.mp4")
        (tmp_path / name / ".complete").touch()  # this rank would call both finished
    calls = []
    answers = iter([["b"], "take"])  # what rank 0 sends: its list, then its verdict for b
    monkeypatch.setattr(runner, "agree", lambda value: next(answers))
    monkeypatch.setattr(
        rollout, "render", lambda profile, model, entry, run_dir, donor, **kw: calls.append(entry["name"])
    )
    result = run_manifest(None, None, [{"name": "a"}, {"name": "b"}], {}, tmp_path, is_rank0=lambda: False)
    assert calls == ["b"] and result["attempted"] == 1
