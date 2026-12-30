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
    # A single-source dynamic checkpoint can look the same. Only the loader
    # can decide if the missing pool is valid, even after saving again.
    assert "pool" not in pair["current"] and "pool" not in pair["previous"]
    assert callback.state_dict()["workers"][0] == pair
    assert json.loads(ds.os.environ[f"{ds.LANCE_VLM_RESUME_WORKER_ENV_PREFIX}0"]) == pair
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


@pytest.mark.parametrize("bad", [[], [(0, {"epoch": 1, "index": 1})], 5, {"val": []}, {"01": {"epoch": 0, "index": 0}}])
def test_reject_noncanonical_checkpoint_containers(callback, bad):
    with pytest.raises((TypeError, ValueError)):
        callback.load_state_dict(bad)
    assert not ds.os.environ


def test_restore_without_config_does_not_publish_validation_cursors(callback):
    callback.load_state_dict({0: {"epoch": 1, "index": 0}, "val": {1: {"epoch": 1, "index": 3}}})
    assert callback.state[0].epoch == 1
    assert not callback.val_state
    assert not any("VAL" in key for key in ds.os.environ)


def test_validation_failure_keeps_last_good_restore_and_logs(callback, monkeypatch):
    monkeypatch.setattr(callback, "_tracks_validation", lambda: True)
    callback.trainer = SimpleNamespace(last_validation_iteration=None)
    messages = []
    monkeypatch.setattr(ds.log, "info", messages.append)
    callback.load_state_dict({**lance(), "val": {**lance(1), "batch_count": 3, "last_validation_iteration": 7}})
    assert any("Lance" in msg for msg in messages)
    before = callback.state_dict()
    exported = dict(ds.os.environ)
    messages.clear()
    with pytest.raises(ValueError):
        callback.load_state_dict({0: {"epoch": 0, "index": 1}, "val": {1: {"epoch": 0, "index": -1}}})
    assert not any("Loaded" in msg for msg in messages)
    assert ds.os.environ == exported
    assert callback.trainer.last_validation_iteration == 7
    assert callback.state_dict() == before

    callback.load_state_dict({0: {"epoch": 1, "index": 2}, "val": {1: {"epoch": 0, "index": 2}}})
    assert not callback.val_lance_state
    assert callback.val_lance_batches == 0
    assert ds.LANCE_VLM_VAL_RESUME_BATCH_COUNT_ENV not in ds.os.environ
    assert ds.LANCE_VLM_RESUME_WORKER_ENV_PREFIX + "0" not in ds.os.environ
    callback.load_state_dict(lance())
    assert not callback.val_state
    assert callback.trainer.last_validation_iteration is None
    assert "NSL_STATE_VAL_WORKER_1_INDEX" not in ds.os.environ


def test_lance_exports_only_validated_fields(callback):
    original = lance()
    state = lance()
    pair = state["workers"]["0"]
    pair["extra"] = object()
    pair["current"]["extra"] = object()
    callback.load_state_dict(state)
    assert callback.lance_state[0] == original["workers"]["0"]
    assert json.loads(ds.os.environ[ds.LANCE_VLM_RESUME_WORKER_ENV_PREFIX + "0"]) == original["workers"]["0"]
    assert "extra" in pair


def test_joint_restore_validates_all_loaders_before_commit(monkeypatch):
    from cosmos_framework.callbacks import cosmos_dataloader_state as cosmos

    monkeypatch.setattr(cosmos, "os", SimpleNamespace(environ={}))
    outer = SimpleNamespace(_names=["a", "b"], _global_id=11)
    outer.set_start_iteration = lambda n: setattr(outer, "_global_id", n)
    joint = cosmos.JointCosmosDataLoaderStateCallback(outer)
    valid = {"0": {"epoch": 3, "index": 2}}
    for bad in (True, -1, 1.5, "3"):
        with pytest.raises(ValueError):
            joint.load_state_dict({"global_id": bad, "a": valid})
    with pytest.raises(ValueError):
        joint.load_state_dict({"global_id": 4, "a": valid, "b": {1: {"epoch": 1, "index": -1}}})
    assert not cosmos.os.environ
    assert outer._global_id == 11
    assert not joint._inner["a"].state
    joint.load_state_dict({"global_id": 4, "a": valid, "b": valid})
    assert outer._global_id == 4
    assert cosmos.os.environ["COSMOS_DL_STATE_a_WORKER_0_EPOCH"] == "3"
    assert cosmos.os.environ["COSMOS_DL_STATE_b_WORKER_0_INDEX"] == "2"


def test_environment_write_failure_preserves_state_and_logs(callback, monkeypatch):
    class FailingEnvironment(dict):
        def update(self, values):
            key = next(iter(values))
            self[key] = values[key]
            raise OSError("environment write failed")

    monkeypatch.setattr(callback, "_tracks_validation", lambda: True)
    callback.trainer = SimpleNamespace(last_validation_iteration=3)
    before = {"NSL_STATE_WORKER_0_EPOCH": "42"}
    monkeypatch.setattr(ds.os, "environ", FailingEnvironment(before))
    messages = []
    monkeypatch.setattr(ds.log, "info", messages.append)
    with pytest.raises(OSError, match="environment write failed"):
        callback.load_state_dict(
            {0: {"epoch": 1, "index": 0}, "val": {**lance(), "batch_count": 8, "last_validation_iteration": 11}}
        )
    assert ds.os.environ == before
    assert callback.trainer.last_validation_iteration == 3
    assert not callback.val_lance_state and not callback.state
    assert not messages


@pytest.mark.parametrize("bad", [-1, True, 1.25, "01"])
def test_single_loader_validates_before_publishing(monkeypatch, bad):
    from cosmos_framework.callbacks import cosmos_dataloader_state as cosmos

    monkeypatch.setattr(cosmos, "os", SimpleNamespace(environ={}))
    loader = cosmos.CosmosDataLoaderStateCallback()
    with pytest.raises(ValueError):
        loader.load_state_dict({0: {"epoch": 3, "index": 2}, bad: {"epoch": 1, "index": 4}})
    assert not loader.state and not cosmos.os.environ
