# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from types import SimpleNamespace

import pytest

from cosmos_framework.callbacks import dataloader_state as ds

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def callback(monkeypatch):
    monkeypatch.setattr(ds, "os", SimpleNamespace(environ={}))
    return ds.DataLoaderStateCallback(distributor_type="no_replace")


def lance(worker=0):
    current = {
        "format": ds.LANCE_VLM_RESUME_FORMAT,
        "worker_id": worker,
        "draw_count": 2,
        "source_cursors": {"train/en.v2": 2},
        "source_drops": {},
        "fingerprint": "dataset:v2",
        "pool": [],
    }
    return {"format": ds.LANCE_VLM_RESUME_FORMAT, "workers": {str(worker): {"current": current, "previous": None}}}


def test_resume_accepts_integer_and_serialized_worker_ids(callback, monkeypatch):
    monkeypatch.setattr(callback, "_tracks_validation", lambda: True)
    callback.load_state_dict({0: {"epoch": 1, "index": 0}, "val": {"2": {"epoch": 0, "index": 3}}})
    assert callback.val_state[2].index == 3
    assert ds.os.environ["NSL_STATE_WORKER_0_EPOCH"] == "1"
    assert ds.os.environ["NSL_STATE_VAL_WORKER_2_INDEX"] == "3"


@pytest.mark.parametrize("bad", [True, -1, 1.5, "3.5", "1\n", 2**64])
@pytest.mark.parametrize("field", ["worker_id", "epoch", "index"])
def test_bad_cursor_does_not_partially_publish(callback, bad, field):
    cursor = {"epoch": 0, "index": 1}
    if field != "worker_id":
        cursor[field] = bad
    state = {0: {"epoch": 1, "index": 2}, bad if field == "worker_id" else 1: cursor}
    with pytest.raises(ValueError):
        callback.load_state_dict(state)
    assert not ds.os.environ
    assert callback.state == {}


def test_validation_state_not_published_if_training_cursor_is_invalid(callback, monkeypatch):
    monkeypatch.setattr(callback, "_tracks_validation", lambda: True)
    with pytest.raises(ValueError):
        callback.load_state_dict({"val": {**lance(), "batch_count": 3}, 1: {"epoch": 0, "index": -1}})
    assert not ds.os.environ
    assert callback.val_lance_state == {}


def test_lance_roundtrip_and_worker_alias_rejection(callback):
    state = lance(2)
    callback.load_state_dict(state)
    assert json.loads(ds.os.environ[ds.LANCE_VLM_RESUME_WORKER_ENV_PREFIX + "2"]) == state["workers"]["2"]
    state["workers"][2] = state["workers"]["2"]
    with pytest.raises(ValueError):
        callback.load_state_dict(state)


@pytest.mark.parametrize(
    "change",
    [
        {"worker_id": 2},
        {"draw_count": True},
        {"fingerprint": "x" * 131072},
        {"source_cursors": {"a": -1}},
        {"pool": [["source", -1, 0, 0, 1]]},
    ],
)
def test_lance_rejects_invalid_or_oversize_state(callback, change):
    state = lance()
    state["workers"]["0"]["current"].update(change)
    with pytest.raises(ValueError):
        callback.load_state_dict(state)
    assert not ds.os.environ


def test_lance_previous_cursor_and_validation_state(callback, monkeypatch):
    monkeypatch.setattr(callback, "_tracks_validation", lambda: True)
    callback.trainer = SimpleNamespace(last_validation_iteration=None)
    state = lance()
    pair = state["workers"]["0"]
    pair["previous"] = dict(pair["current"], draw_count=1)
    validation = {**lance(1), "batch_count": 4, "last_validation_iteration": 7}
    callback.load_state_dict({**state, "val": validation})
    assert ds.os.environ[ds.LANCE_VLM_VAL_RESUME_BATCH_COUNT_ENV] == "4"
    assert callback.trainer.last_validation_iteration == 7
    assert callback.state_dict()["workers"][0] == pair
    assert callback.state_dict()["val"]["workers"][1] == validation["workers"]["1"]


def test_invalid_previous_worker_is_not_exported(callback):
    state = lance()
    pair = state["workers"]["0"]
    pair["previous"] = dict(pair["current"], worker_id=1)
    with pytest.raises(ValueError):
        callback.load_state_dict(state)
    assert not ds.os.environ


def test_restore_legacy_offline_cursors_without_pool(callback):
    from cosmos_framework.datasets.generator.lance.offline_pack_resume import restore_pack_worker_cursor

    state = lance()
    pair = state["workers"]["0"]
    del pair["current"]["pool"]
    pair["previous"] = dict(pair["current"], draw_count=1)
    callback.load_state_dict(state)
    assert restore_pack_worker_cursor(
        ds.os.environ, pack_offset=2, worker_id=0, num_workers=1, fingerprint="dataset:v2", source="train/en.v2"
    ) == (2, 2, False)
    with pytest.raises(ValueError, match="pool"):
        callback._update_lance_state(pair["current"])


@pytest.mark.parametrize("name", ["current", "previous"])
def test_restore_rejects_explicit_invalid_pool(callback, name):
    state = lance()
    pair = state["workers"]["0"]
    pair["previous"] = dict(pair["current"], draw_count=1)
    pair[name]["pool"] = None
    with pytest.raises(ValueError, match="pool"):
        callback.load_state_dict(state)
    assert not ds.os.environ


def test_missing_pool_is_not_valid_for_multiple_sources(callback):
    state = lance()
    current = state["workers"]["0"]["current"]
    current["source_cursors"]["other"] = 1
    del current["pool"]
    with pytest.raises(ValueError, match="pool"):
        callback.load_state_dict(state)
    assert not ds.os.environ
