# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``ObjIndexSink``: upload, then one create-only index record per episode."""

from __future__ import annotations

import os

import numpy as np
import pytest

from cosmos_framework.posttrain.embodied.sink import make_frame
from cosmos_framework.posttrain.embodied.sinks.objindex import IndexEntry, ObjIndexSink, PublishError, index_key
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, Outcome
from cosmos_framework.posttrain.tests.helpers.campaign_store_fake import FakeCampaignStore

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

KEY = EpisodeKey(suite="demo", task="pick", instance=3, seed=7, attempt=0)


class _Encoder:
    def __init__(self, path: str, **_: object) -> None:
        self.path, self.frames = path, 0

    def add_frame(self, frame: np.ndarray) -> None:
        self.frames += 1

    def finish(self) -> None:
        with open(self.path, "w") as f:
            f.write(str(self.frames))

    def abort(self) -> None:
        pass


def _sink(tmp_path, store) -> ObjIndexSink:
    return ObjIndexSink(str(tmp_path / "scratch"), store=store, encoder_factory=_Encoder)


def _record(sink: ObjIndexSink, outcome: Outcome = Outcome.SUCCESS, n: int = 3) -> str:
    view = {
        "head": np.zeros((4, 6, 3), np.uint8),
        "state61": np.zeros(3, np.float32),
        "raw_proprio": np.zeros(5, np.float32),
    }
    writer = sink.open_episode(KEY, {"unit_id": "u1"})
    for t in range(n):
        writer.append(
            make_frame(
                step_idx=t,
                view=view,
                action=np.zeros(2),
                reward=0.0,
                terminated=t == n - 1,
                truncated=False,
                info={},
                policy_info={},
            )
        )
    return writer.commit(outcome, {})


def test_commit_uploads_the_package_then_indexes_it_with_the_outcome_as_a_field(tmp_path):
    store = FakeCampaignStore()
    sink = _sink(tmp_path, store)
    uri = _record(sink)
    entry = IndexEntry.from_bytes(store.read(index_key(KEY)))
    assert uri == store.uri(index_key(KEY)) == sink.already_landed(KEY)
    assert (entry.outcome, entry.success, entry.length, entry.unit_id) == ("success", True, 3, "u1")
    uploaded = sorted(k.rsplit("/", 1)[1] for k in store.keys(entry.blob_prefix))
    assert uploaded == sorted(entry.files) == ["READY", "episode.json", "frames.npz", "head.mp4"]
    assert not os.path.exists(os.path.join(sink.root, "pick", "pick_i0003_s7_a0")), "the local copy is released"


def test_two_workers_that_ran_one_episode_publish_it_once(tmp_path):
    store = FakeCampaignStore()
    first, second = _sink(tmp_path / "a", store), _sink(tmp_path / "b", store)
    winner = _record(first, Outcome.SUCCESS)
    assert _record(second, Outcome.FAILURE) == winner
    assert IndexEntry.from_bytes(store.read(index_key(KEY))).outcome == "success"
    assert (first.published, second.published, second.lost) == (1, 0, 1)
    assert store.keys("_index/") == [index_key(KEY)]


def test_a_failed_upload_raises_and_publishes_nothing(tmp_path):
    store = FakeCampaignStore()
    store.fail_uploads = True
    sink = _sink(tmp_path, store)
    with pytest.raises(PublishError, match="injected upload failure"):
        _record(sink)
    assert store.keys("_index/") == []
    assert sink.already_landed(KEY) is None


def test_already_landed_sees_another_workers_episode_and_never_raises(tmp_path):
    store = FakeCampaignStore()
    _record(_sink(tmp_path / "a", store))
    assert _sink(tmp_path / "b", store).already_landed(KEY) == store.uri(index_key(KEY))

    class _Broken(FakeCampaignStore):
        def read(self, key: str) -> bytes | None:
            raise OSError("transient 403")

    assert _sink(tmp_path / "c", _Broken()).already_landed(KEY) is None
