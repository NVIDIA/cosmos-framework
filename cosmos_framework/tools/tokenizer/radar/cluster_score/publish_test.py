# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import errno
import fcntl
import os
import threading
import time
from pathlib import Path

import pytest

from cosmos_framework.tools.tokenizer.radar.cluster_score import publish

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _run(out: Path, text: str, run_id: str | None = None) -> Path:
    run_dir = publish.create_run_dir(out, run_id or publish.new_run_id())
    (run_dir / "summary.json").write_text(text)
    return run_dir


def test_the_first_run_is_renamed_into_place_with_nothing_to_keep(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run_dir = _run(out, "one")
    assert publish.publish(run_dir, out) is False
    assert (out / "summary.json").read_text() == "one" and not run_dir.exists() and not (out / publish.ARCHIVE).exists()


def test_the_replaced_results_are_kept_and_an_older_copy_is_dropped(tmp_path: Path) -> None:
    out = tmp_path / "out"
    for text in ("one", "two", "three"):
        assert publish.publish(_run(out, text), out) is (text != "one")
    assert (out / "summary.json").read_text() == "three"
    assert (out / publish.ARCHIVE / "summary.json").read_text() == "two"
    assert not (out / publish.ARCHIVE / publish.ARCHIVE).exists()


def test_a_run_that_started_before_the_published_one_is_not_published(tmp_path: Path) -> None:
    out = tmp_path / "out"
    older, newer = _run(out, "old"), _run(out, "new")  # started in this order
    publish.publish(newer, out)
    with pytest.raises(SystemExit, match="newer run"):
        publish.publish(older, out)
    assert (out / "summary.json").read_text() == "new" and (older / "summary.json").read_text() == "old"
    assert not (out / publish.ARCHIVE).exists()


def test_a_failed_swap_puts_the_old_results_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    publish.publish(_run(out, "one"), out)
    run_dir = _run(out, "two")
    real_rename = os.rename

    def failing(src: str | Path, dst: str | Path) -> None:
        if Path(src) == run_dir:  # the second rename, the one that puts the new directory in place
            raise OSError("disk went away")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", failing)
    with pytest.raises(OSError, match="went away"):
        publish.publish(run_dir, out)
    assert (out / "summary.json").read_text() == "one" and (out / publish.SENTINEL).is_file()
    assert (run_dir / "summary.json").read_text() == "two" and sorted(p.name for p in run_dir.iterdir()) == sorted(
        ["summary.json", publish.SENTINEL]
    )


def test_two_publishers_of_one_out_root_take_turns(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run_dir = _run(out, "one")
    done = threading.Event()

    def publisher() -> None:
        publish.publish(run_dir, out)
        done.set()

    with publish._one_publisher_at_a_time(out):  # another run is in the middle of its check and swap
        thread = threading.Thread(target=publisher)
        thread.start()
        assert not done.wait(0.3)
    thread.join(timeout=10)
    assert done.is_set() and (out / "summary.json").read_text() == "one"


def test_a_directory_this_tool_did_not_make_is_never_moved(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "theirs.txt").write_text("keep")
    with pytest.raises(SystemExit, match="did not create"):
        publish.publish(_run(out, "one"), out)
    assert (out / "theirs.txt").read_text() == "keep"
    (out / publish.SENTINEL).symlink_to(out / "theirs.txt")  # a link is not the marker of a directory this tool made
    with pytest.raises(SystemExit, match="did not create"):
        publish.publish(_run(out, "one"), out)
    (out / publish.SENTINEL).unlink()
    (out / "theirs.txt").unlink()
    publish.publish(_run(out, "two"), out)  # an empty directory holds nothing to lose
    assert (out / "summary.json").read_text() == "two" and not (out / publish.ARCHIVE).exists()


def test_run_ids_sort_by_the_real_start_time_whatever_the_time_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    start = 1_796_000_000 * 10**9  # one instant; the second reading is half an hour later
    ids = []
    for tz, delay in (("UTC", 0), ("America/Los_Angeles", 1_800 * 10**9), ("Asia/Tokyo", 3_600 * 10**9)):
        monkeypatch.setenv("TZ", tz)
        time.tzset()
        monkeypatch.setattr(time, "time_ns", lambda delay=delay: start + delay + 123)
        ids.append(publish.new_run_id())
    time.tzset()
    assert ids == sorted(ids) and len({i[:24] for i in ids}) == 3
    assert ids[0].startswith(time.strftime("%Y%m%dT%H%M%S", time.gmtime(start // 10**9)) + "000000123")


def test_ids_across_a_daylight_saving_change_still_sort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        fall_back = 1_793_523_600  # 2026-11-01 09:00 UTC: Los Angeles goes back one hour, so local times repeat
        ids = []
        for seconds in (fall_back - 1_800, fall_back + 1_800, fall_back + 5_400):
            monkeypatch.setattr(time, "time_ns", lambda s=seconds: s * 10**9)
            ids.append(publish.new_run_id())
        assert ids == sorted(ids)
    finally:
        monkeypatch.undo()
        time.tzset()


def test_nothing_is_published_when_the_lock_cannot_be_taken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    publish.publish(_run(out, "one"), out)
    run_dir = _run(out, "two")

    def no_locks(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_locks)
    with pytest.raises(SystemExit, match="cannot lock"):
        publish.publish(run_dir, out)
    assert (out / "summary.json").read_text() == "one" and not (out / publish.ARCHIVE).exists()
    assert (run_dir / "summary.json").read_text() == "two"  # the run stays where it is
