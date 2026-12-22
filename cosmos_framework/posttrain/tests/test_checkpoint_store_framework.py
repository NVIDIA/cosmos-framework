# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The framework-backed local checkpoint store: selected by the trainer backend, writing DCP components through the
cosmos_framework checkpointer underneath posttrain's unchanged transaction (control files, pointer, formats)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.checkpoint.dcp import COMPLETION_MARKER, SAVING_MARKER
from cosmos_framework.posttrain.checkpoint import CheckpointManager, component_kind, load_component
from cosmos_framework.posttrain.checkpoint.io import is_complete_iter_dir
from cosmos_framework.posttrain.checkpoint.store import LocalCheckpointStore, build_checkpoint_store
from cosmos_framework.posttrain.checkpoint.store_framework import FrameworkCheckpointStore
from cosmos_framework.posttrain.control.checkpointing import _checkpoint_store_spec
from cosmos_framework.posttrain.tests.helpers.background_checkpointer import (
    BackgroundCheckpointer as _BackgroundCheckpointer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _rl(
    trainer_backend: str,
    store_backend: str = "local",
    save_async: bool = False,
    *,
    dcp_load_dedup: bool = False,
) -> SimpleNamespace:
    store = SimpleNamespace(
        backend=store_backend,
        bucket="b",
        prefix="p/q",
        credentials="cred.json",
        dcp_load_dedup=dcp_load_dedup,
    )
    return SimpleNamespace(trainer_backend=trainer_backend, checkpoint_store=store, save_async=save_async)


_CONFIG = SimpleNamespace(job=SimpleNamespace(project="proj", group="grp", name="run"))


def test_the_store_follows_the_trainer_backend_not_a_knob() -> None:
    assert _checkpoint_store_spec(_CONFIG, _rl("posttrain")) == {"backend": "local"}
    assert _checkpoint_store_spec(_CONFIG, _rl("framework")) == {
        "backend": "framework",
        "project": "proj",
        "group": "grp",
        "name": "run",
        "save_async": False,
    }
    # `rl.save_async` selects the framework's background writer on this store; the local store ignores it here.
    assert _checkpoint_store_spec(_CONFIG, _rl("framework", save_async=True))["save_async"] is True
    assert _checkpoint_store_spec(_CONFIG, _rl("posttrain", save_async=True)) == {"backend": "local"}
    # The object-store primary already writes through the framework's S3 layer: same spec on either backend.
    assert _checkpoint_store_spec(_CONFIG, _rl("posttrain", "object_store")) == _checkpoint_store_spec(
        _CONFIG, _rl("framework", "object_store")
    )
    object_spec = _checkpoint_store_spec(_CONFIG, _rl("framework", "object_store"))
    assert object_spec["backend"] == "object_store"
    assert object_spec["dcp_load_dedup"] is False
    dedup_spec = _checkpoint_store_spec(_CONFIG, _rl("posttrain", "object_store", dcp_load_dedup=True))
    assert dedup_spec["dcp_load_dedup"] is True
    assert build_checkpoint_store(dedup_spec).dcp_load_dedup is True


def test_the_builder_validates_the_framework_backend_like_the_others() -> None:
    store = build_checkpoint_store({"backend": "framework", "project": "p", "group": "g", "name": "n"})
    assert isinstance(store, FrameworkCheckpointStore) and isinstance(store, LocalCheckpointStore)
    assert store.backend == "framework" and not store.is_object_store
    with pytest.raises(ValueError, match="unsupported fields"):
        build_checkpoint_store({"backend": "framework", "bucket": "b"})
    with pytest.raises(TypeError, match="must be a string"):
        build_checkpoint_store({"backend": "framework", "project": 3})
    with pytest.raises(TypeError, match="save_async must be a bool"):
        build_checkpoint_store({"backend": "framework", "save_async": "yes"})
    # Without a process group the framework writes synchronously even when asked for the background writer.
    assert not build_checkpoint_store({"backend": "framework", "save_async": True}).async_enabled
    assert isinstance(build_checkpoint_store({"backend": "local"}), LocalCheckpointStore)
    assert not isinstance(build_checkpoint_store({"backend": "local"}), FrameworkCheckpointStore)


def _components() -> tuple[dict, dict]:
    torch.manual_seed(0)
    model = {"net": {"w": torch.randn(3, 2), "b": torch.randn(3)}}  # w: [3,2], b: [3]
    optim = {"state": {"w": {"moment": torch.randn(3, 2), "step": torch.tensor(2.0)}}, "param_groups": [{"lr": 0.1}]}
    return model, optim


def test_store_writes_the_framework_markers_and_reads_back_through_the_shared_reader(tmp_path: Path) -> None:
    store = FrameworkCheckpointStore(project="p", group="g", name="n")
    iter_dir = tmp_path / "run" / "checkpoints" / "iter_000002"
    model, optim = _components()

    store.save_dcp_components(str(iter_dir), {"model": model, "optim": optim})

    assert (iter_dir / "model" / ".metadata").is_file() and (iter_dir / "optim" / ".metadata").is_file()
    marker = json.loads((iter_dir / COMPLETION_MARKER).read_text())
    assert marker["components"] == ["model", "optim"] and marker["world_size"] == 1
    assert not (iter_dir / SAVING_MARKER).exists()
    assert store.completed_dcp_components(str(iter_dir)) == ["model", "optim"]
    # No pointer anywhere: posttrain's manager owns latest_checkpoint.txt.
    assert not list(tmp_path.rglob("latest_checkpoint.txt"))
    assert store.has_dcp_component(str(iter_dir), "model") and component_kind(str(iter_dir), "optim") == "dcp"
    assert set(store.dcp_tensor_inventory(str(iter_dir), "model")) == {"net.w", "net.b"}

    target = {"net": {"w": torch.zeros(3, 2), "b": torch.zeros(3)}}
    assert store.load_dcp_component(str(iter_dir), "model", target)
    assert torch.equal(target["net"]["w"], model["net"]["w"]) and torch.equal(target["net"]["b"], model["net"]["b"])
    assert not store.load_dcp_component(str(iter_dir), "absent", {})
    # A single-component write (the per-component path the manager keeps for other stores) commits a marker too.
    other = tmp_path / "run" / "checkpoints" / "iter_000004"
    store.save_dcp_component(str(other), "model", model)
    assert store.completed_dcp_components(str(other)) == ["model"]


def test_manager_dcp_save_through_the_framework_store_keeps_posttrain_commit_order(tmp_path: Path) -> None:
    """Shards (framework) first, then posttrain's control file and pointer: the directory is complete for resume by
    posttrain's rule and carries the framework's completion marker."""
    store = FrameworkCheckpointStore(project="p", group="g", name="n")
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    iter_dir = root / "iter_000002"
    model, optim = _components()

    location = manager.save_dcp(
        str(iter_dir),
        {"model": model, "optim": optim},
        {"trainer": {"iter": 2, "optimizer_step": 2}},
        async_safe_snapshot=False,
    )
    manager.finalize()

    assert location == str(iter_dir)
    assert {path.name for path in iter_dir.iterdir()} == {"model", "optim", "trainer.pt", COMPLETION_MARKER}
    assert is_complete_iter_dir(str(iter_dir))
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert manager.resolve_resume("auto", str(root)) == str(iter_dir)
    assert load_component(str(iter_dir), "trainer") == {"iter": 2, "optimizer_step": 2}
    assert json.loads((iter_dir / COMPLETION_MARKER).read_text())["components"] == ["model", "optim"]
    target = {"state": {"w": {"moment": torch.zeros(3, 2), "step": torch.tensor(0.0)}}, "param_groups": [{"lr": 0.0}]}
    assert manager.load_dcp_component(str(iter_dir), "optim", target)
    assert torch.equal(target["state"]["w"]["moment"], optim["state"]["w"]["moment"])


def test_manager_consolidated_save_routes_its_dcp_components_through_the_framework_store(tmp_path: Path) -> None:
    """The consolidated layout is untouched (rank-0 model.pt, trainer.pt, pointer); only the sharded optimizer goes
    through the framework writer, whose marker records exactly that component."""
    store = FrameworkCheckpointStore(project="p", group="g", name="n")
    manager = CheckpointManager(checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    iter_dir = root / "iter_000002"
    model, optim = _components()

    manager.save_consolidated(
        str(iter_dir),
        {"model": model, "optim": None, "trainer": {"iter": 2}},
        async_safe_snapshot=False,
        dcp_components={"optim": optim},
    )
    manager.finalize()

    assert {path.name for path in iter_dir.iterdir()} == {"model.pt", "optim", "trainer.pt", COMPLETION_MARKER}
    assert json.loads((iter_dir / COMPLETION_MARKER).read_text())["components"] == ["optim"]
    assert component_kind(str(iter_dir), "model") == "pt" and component_kind(str(iter_dir), "optim") == "dcp"
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert torch.equal(load_component(str(iter_dir), "model")["net"]["w"], model["net"]["w"])


# ------------------------------------------------------------------ background writes -------------------------------
# The framework's background writer needs a process group and a writer process per rank; its hand-over contract is
# small enough to stand in for here: `save_components` returns once staged, `poll_async_save` delivers the receipt
# through `on_save_complete` when the write is done, `wait_for_async_save` blocks for it and raises on failure.


def test_async_store_defers_posttrain_commit_until_the_background_write_reports(tmp_path: Path) -> None:
    """With the background writer holding the shards, no `trainer.pt` and no pointer exist until every rank's receipt
    is in; the trainer's per-step poll then commits the control tail where all ranks are converged."""
    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    assert store.async_enabled
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    iter_dir = root / "iter_000002"
    model, optim = _components()

    manager.save_dcp(
        str(iter_dir), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=False
    )

    assert store.write_in_flight() == str(iter_dir)
    assert not (iter_dir / "trainer.pt").exists() and not (root / "latest_checkpoint.txt").exists()
    assert manager.poll_async() is False  # still writing: nothing committed, nothing blocked
    assert not (iter_dir / "trainer.pt").exists()

    backend.complete()
    assert manager.poll_async() is True
    assert store.write_in_flight() is None
    assert is_complete_iter_dir(str(iter_dir))
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert store.completed_dcp_components(str(iter_dir)) == ["model", "optim"]
    assert manager.poll_async() is False  # nothing left to commit

    manager.finalize()
    assert backend.finalized


def test_async_store_next_save_and_finalize_commit_the_previous_tail(tmp_path: Path) -> None:
    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    model, optim = _components()

    manager.save_dcp(
        str(root / "iter_000002"), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=False
    )
    # The next save waits for the previous write (the framework does too) and commits its tail before writing.
    manager.save_dcp(
        str(root / "iter_000004"), {"model": model, "optim": optim}, {"trainer": {"iter": 4}}, async_safe_snapshot=False
    )
    assert is_complete_iter_dir(str(root / "iter_000002"))
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert store.write_in_flight() == str(root / "iter_000004")
    assert not (root / "iter_000004" / "trainer.pt").exists()

    # A graceful exit commits the last tail before stopping the writer.
    manager.finalize()
    assert is_complete_iter_dir(str(root / "iter_000004"))
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000004"
    assert manager.resolve_resume("auto", str(root)) == str(root / "iter_000004")
    assert backend.finalized


def test_async_store_failed_background_write_never_commits_and_raises_where_ranks_meet(tmp_path: Path) -> None:
    backend = _BackgroundCheckpointer(tmp_path, fail=True)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    model, optim = _components()

    manager.save_dcp(
        str(root / "iter_000002"), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=True
    )
    assert manager.poll_async() is False  # still writing
    backend.complete()
    # The writer's verdict is in (a failure parked by the framework); the poll agrees on it across ranks and raises
    # on every rank before any rank could enter the control-file commit.
    with pytest.raises(RuntimeError, match="save failed"):
        manager.poll_async()
    assert not (root / "iter_000002" / "trainer.pt").exists() and not (root / "latest_checkpoint.txt").exists()
    assert store.write_in_flight() is None
    # A failure that surfaces only at the next save is raised there too.
    backend2 = _BackgroundCheckpointer(tmp_path, fail=True)
    manager2 = CheckpointManager(
        checkpoint_format="dcp", checkpoint_store=FrameworkCheckpointStore(checkpointer=backend2)
    )
    manager2.save_dcp(
        str(root / "iter_000006"), {"model": model, "optim": optim}, {"trainer": {"iter": 6}}, async_safe_snapshot=True
    )
    backend2.complete()
    with pytest.raises(RuntimeError, match="save failed"):
        manager2.save_dcp(
            str(root / "iter_000008"),
            {"model": model, "optim": optim},
            {"trainer": {"iter": 8}},
            async_safe_snapshot=True,
        )


def test_async_store_consolidated_save_defers_the_tail_too(tmp_path: Path) -> None:
    """A consolidated save whose rank-0 payload is an immutable snapshot defers its tail like a DCP save."""
    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    iter_dir = root / "iter_000002"
    model, optim = _components()

    manager.save_consolidated(
        str(iter_dir),
        {"model": model, "optim": None, "trainer": {"iter": 2}},
        async_safe_snapshot=True,  # an immutable rank-0 snapshot may be deferred
        dcp_components={"optim": optim},
    )
    assert not (iter_dir / "model.pt").exists() and not (iter_dir / "trainer.pt").exists()
    backend.complete()
    assert manager.poll_async() is True
    assert {path.name for path in iter_dir.iterdir()} == {"model.pt", "optim", "trainer.pt", COMPLETION_MARKER}
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    manager.finalize()


def test_async_store_consumers_of_the_checkpoint_commit_it_first(tmp_path: Path) -> None:
    """Validation publication reads the checkpoint's provenance and replaces `trainer.pt` right after the save; on
    the async store those must wait for the shards and commit the tail, not see a half-written directory."""
    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    iter_dir = root / "iter_000002"
    model, optim = _components()

    manager.save_dcp(
        str(iter_dir), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=False
    )
    assert not (iter_dir / "trainer.pt").exists()
    backend.complete()
    identity = manager.publication_identity(str(iter_dir))
    assert identity["destination"] == {"kind": "local"} and identity["checkpoint_generation"]
    assert is_complete_iter_dir(str(iter_dir)) and (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert store.write_in_flight() is None

    manager.save_dcp(
        str(root / "iter_000004"), {"model": model, "optim": optim}, {"trainer": {"iter": 4}}, async_safe_snapshot=False
    )
    backend.complete()
    manager.replace_component(str(root / "iter_000004"), "trainer", {"iter": 4, "validated": True})
    assert load_component(str(root / "iter_000004"), "trainer") == {"iter": 4, "validated": True}
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000004"
    manager.finalize()


def test_store_builds_its_checkpointer_only_when_it_writes() -> None:
    """A controller's lifecycle manager and readers resolve paths and markers without spawning a writer process."""
    store = FrameworkCheckpointStore(project="p", group="g", name="n", save_async=True)
    assert store._checkpointer is None
    assert store.completed_dcp_components("/nonexistent/iter_000002") is None
    assert store._checkpointer is None
    store.finalize()  # nothing to drain or stop
    assert store._checkpointer is None


def test_store_accepts_staging_names_and_normalizes_relative_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """posttrain stages an external copy under `.iter_N.external-copy-<uuid>.staging` and may resolve its output root
    relative to the process; the framework must write exactly there (no `save_dirname` prefix) and label the receipt
    with the wrapped iteration."""
    store = FrameworkCheckpointStore(project="p", group="g", name="n")
    model, optim = _components()
    staging = tmp_path / "run" / "checkpoints" / ".iter_000004.external-copy-0123abcd.staging"
    store.save_dcp_components(str(staging), {"model": model, "optim": optim})
    assert store.completed_dcp_components(str(staging)) == ["model", "optim"]
    assert (staging / "model" / ".metadata").is_file()

    monkeypatch.chdir(tmp_path)
    relative = Path("rel-root") / "checkpoints" / "iter_000002"
    store.save_dcp_components(str(relative), {"model": model})
    assert (tmp_path / relative / "model" / ".metadata").is_file()
    assert store.completed_dcp_components(str(relative)) == ["model"]
    assert not list((tmp_path / "rel-root").rglob("latest_checkpoint.txt"))
    # Nothing landed under a framework-chosen directory.
    assert {p.name for p in tmp_path.iterdir()} == {"run", "rel-root"}


def test_async_store_deferral_honours_the_snapshot_stability_verdict(tmp_path: Path) -> None:
    """A control payload that still aliases live training state (`async_safe_snapshot=False`) is copied at the save
    boundary before its tail is deferred, so training advancing before the commit cannot leak into `trainer.pt`;
    on the consolidated path, whose payload is too large to copy, the tail is completed before returning."""
    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    model, optim = _components()
    live_control = {"iter": 2, "cursor": [0, 1]}

    manager.save_dcp(
        str(root / "iter_000002"),
        {"model": model, "optim": optim},
        {"trainer": live_control},
        async_safe_snapshot=False,
    )
    assert store.write_in_flight() is not None and not (root / "iter_000002" / "trainer.pt").exists()
    live_control["iter"] = 3  # training advanced while the shards are still in the background writer
    live_control["cursor"].append(2)
    backend.complete()
    assert manager.poll_async() is True
    assert load_component(str(root / "iter_000002"), "trainer") == {"iter": 2, "cursor": [0, 1]}

    consolidated = CheckpointManager(
        checkpoint_store=FrameworkCheckpointStore(checkpointer=_BackgroundCheckpointer(tmp_path))
    )
    consolidated.save_consolidated(
        str(root / "iter_000004"),
        {"model": model, "optim": None, "trainer": {"iter": 4}},
        async_safe_snapshot=False,
        dcp_components={"optim": optim},
    )
    # Completed before returning: the shards were drained and the tail committed synchronously.
    assert is_complete_iter_dir(str(root / "iter_000004"))
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000004"
    consolidated.finalize()
    manager.finalize()


def test_async_store_save_success_credit_waits_for_the_commit(tmp_path: Path) -> None:
    """The coordinator credits a save (`on_checkpoint_save_success`) through `on_committed`: immediately for a
    synchronous store, at the deferred tail's commit when the shards are still in the background writer."""
    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    model, optim = _components()
    credited: list[str] = []

    location = manager.save_dcp(
        str(root / "iter_000002"), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=True
    )
    assert manager.pending_commit_location() == location
    manager.on_committed(location, credited.append)
    assert credited == []
    manager.poll_async()
    assert credited == []  # still writing
    backend.complete()
    assert manager.poll_async() is True
    assert credited == [location]
    # With a stable snapshot the control files go through posttrain's background thread; the commit joins that
    # write before crediting, so the checkpoint is complete the moment the credit is given.
    assert is_complete_iter_dir(location)
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    # A location that is not pending is credited at once.
    manager.on_committed(str(root / "iter_000001"), credited.append)
    assert credited[-1] == str(root / "iter_000001")
    manager.finalize()


def test_async_store_failed_drain_discards_the_tail_and_a_later_finalize_keeps_the_previous_checkpoint(
    tmp_path: Path,
) -> None:
    """A failed receipt is terminal for that save: its control tail and success callbacks are dropped when the failure
    surfaces (poll, next save or finalize), so the drain the SFT entry runs in its own `finally` afterwards finds
    nothing to commit -- no `trainer.pt` appears, `latest` keeps naming the previous good checkpoint, the success
    callback never fires -- and the writer process is still stopped (review of 1cd37fd95c7)."""
    from cosmos_framework.posttrain.checkpoint.worker import wait_for_pending

    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    model, optim = _components()
    credited: list[str] = []

    good = manager.save_dcp(
        str(root / "iter_000002"), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=True
    )
    backend.complete()
    assert manager.poll_async() is True
    wait_for_pending()
    assert is_complete_iter_dir(good) and (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert manager.commit_status(good) == "committed"

    backend.fail = True
    failed = manager.save_dcp(
        str(root / "iter_000004"), {"model": model, "optim": optim}, {"trainer": {"iter": 4}}, async_safe_snapshot=True
    )
    manager.on_committed(failed, credited.append)
    assert manager.commit_status(failed) == "pending"
    backend.complete()
    with pytest.raises(RuntimeError, match="save failed"):
        manager.poll_async()  # the failure surfaces where the ranks meet
    assert manager.commit_status(failed) == "failed" and manager.pending_commit_location() is None
    assert store.write_in_flight() is None

    # The entry's `finally` drains the trainer once more: the discarded tail must not run now.
    manager.finalize()
    assert not (root / "iter_000004" / "trainer.pt").exists() and not is_complete_iter_dir(failed)
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert manager.resolve_resume("auto", str(root)) == good
    assert credited == []
    assert backend.finalized

    # The same failure surfacing only in finalize itself: it propagates, the tail stays discarded and the writer
    # is still stopped.
    backend2 = _BackgroundCheckpointer(tmp_path, fail=True)
    manager2 = CheckpointManager(
        checkpoint_format="dcp", checkpoint_store=FrameworkCheckpointStore(checkpointer=backend2)
    )
    manager2.save_dcp(
        str(root / "iter_000006"), {"model": model, "optim": optim}, {"trainer": {"iter": 6}}, async_safe_snapshot=True
    )
    with pytest.raises(RuntimeError, match="save failed"):
        manager2.finalize()
    assert not (root / "iter_000006" / "trainer.pt").exists()
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert backend2.finalized
    manager2.finalize()  # idempotent after the failure


def test_coordinator_commits_and_credits_through_the_trainer_ranks_that_performed_the_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SFT entry builds one lifecycle for the trainer and another for the loop: the trainer's manager holds a
    deferred tail, the coordinator's never writes. The coordinator therefore credits a save when the TRAINER ranks
    report its tail committed (their per-step poll), and before promoting an external-copy staging directory it makes
    those ranks commit -- its own idle manager's `commit_pending` would return at once with `trainer.pt` unwritten
    (review of 1cd37fd95c7)."""
    from cosmos_framework.posttrain.checkpoint import external_copy, provenance
    from cosmos_framework.posttrain.checkpoint.worker import join_pending_rank0, wait_for_pending
    from cosmos_framework.posttrain.control.checkpointing import CheckpointCoordinator
    from cosmos_framework.posttrain.control.lifecycle import ControllerLifecycleObserver

    backend = _BackgroundCheckpointer(tmp_path)
    trainer_manager = CheckpointManager(
        checkpoint_format="dcp", checkpoint_store=FrameworkCheckpointStore(checkpointer=backend)
    )
    model, optim = _components()

    class _Trainer:
        """The policy: writes through ITS manager (as `LLMTrainer`/`FrameworkTrainer` do) and polls it per step."""

        @staticmethod
        def save(path: str, *, publish: bool = True, update_latest: bool = True, **_kwargs: object) -> None:
            trainer_manager.save_dcp(
                path,
                {"model": model, "optim": optim},
                {"trainer": {"iter": _iteration_of(path)}},
                async_safe_snapshot=True,
                publish=publish,
                update_latest=update_latest,
            )

        @staticmethod
        def commit_pending_checkpoint() -> None:
            trainer_manager.commit_pending()

        @staticmethod
        def checkpoint_commit_status(location: str) -> str:
            return trainer_manager.commit_status(location)

        @staticmethod
        def loaded_checkpoint_provenance() -> dict[str, str]:
            return {"source": "old"}

        @staticmethod
        def train() -> None:
            trainer_manager.poll_async()  # `BaseTrainer._poll_checkpoint_writes` at the top of every `train`

    def _iteration_of(path: str) -> int:
        from cosmos_framework.posttrain.checkpoint.store_framework import _iteration_label

        return _iteration_label(path)

    class _Observer(ControllerLifecycleObserver):
        def __init__(self) -> None:
            self.credited: list[tuple[int, str]] = []

        def on_checkpoint_committed(self, model_step: int, *, location: str) -> None:
            self.credited.append((model_step, location))

    # The loop's lifecycle manager: built from the same config (framework store, `save_async`), never writes.
    loop_manager = CheckpointManager(
        checkpoint_format="dcp",
        checkpoint_store=FrameworkCheckpointStore(project="p", group="g", name="n", save_async=True),
    )
    assert loop_manager.store.may_defer_writes and loop_manager.store._checkpointer is None  # type: ignore[attr-defined]
    observer = _Observer()
    trainer = _Trainer()
    coordinator = CheckpointCoordinator(
        out_dir=str(tmp_path / "run"), policy=trainer, manager=loop_manager, observer=observer
    )
    root = tmp_path / "run" / "checkpoints"

    coordinator.save(2)
    location = coordinator.path(2)
    assert observer.credited == [] and not (root / "iter_000002" / "trainer.pt").exists()
    assert coordinator.poll_commits() is False
    backend.complete()
    assert coordinator.poll_commits() is False  # the writer is done, but the trainer ranks have not committed yet
    trainer.train()
    assert coordinator.poll_commits() is True and observer.credited == [(2, location)]
    wait_for_pending()
    assert is_complete_iter_dir(location) and (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert coordinator.poll_commits() is False  # settled once
    assert loop_manager.store._checkpointer is None  # type: ignore[attr-defined]  # the coordinator never wrote

    # External pending copy: the staging write goes through the trainer; promotion needs its `trainer.pt`.
    source = tmp_path / "old" / "checkpoints" / "iter_000004"
    staging = root / ".iter_000004.external-copy-0123abcd.staging"
    monkeypatch.setattr(provenance, "checkpoint_provenance", lambda _target: None)
    monkeypatch.setattr(
        external_copy,
        "prepare_external_checkpoint_copy",
        lambda _source, _target, *, expected_provenance: SimpleNamespace(staging_dir=str(staging)),
    )
    promoted: list[str] = []

    def promote(plan: SimpleNamespace) -> None:
        join_pending_rank0()  # as the real promotion does before it inspects the staging directory
        assert backend.pending is None, "the shards must be out of the background writer before promotion"
        assert is_complete_iter_dir(plan.staging_dir), "trainer.pt must be written before promotion"
        promoted.append(plan.staging_dir)

    monkeypatch.setattr(external_copy, "promote_external_checkpoint_copy", promote)
    coordinator.resume_checkpoint = str(source)
    coordinator.copy_external_pending(4)
    assert promoted == [str(staging)]
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"  # staging never moves the pointer
    assert observer.credited == [(2, location)]  # a staging copy is not a save of this run

    # A run leaving the loop with a save in flight makes it durable and credits it before the reporters close.
    coordinator.save(6)
    assert observer.credited == [(2, location)]
    backend.complete()
    coordinator.commit_pending()
    assert observer.credited == [(2, location), (6, coordinator.path(6))]
    wait_for_pending()
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000006"
    trainer_manager.finalize()
    loop_manager.finalize()


def test_async_store_deferred_commit_does_not_wait_for_retention_or_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At a deferred commit (`poll_async` at the top of a training step) the control files and the pointer are
    written synchronously -- the credit needs them -- while retention and upload run in the background slot, so a
    save never stalls training for the length of an upload. `finalize` joins the slot."""
    import threading
    import time

    from cosmos_framework.posttrain.checkpoint import manager as manager_module

    started = threading.Event()
    release = threading.Event()
    done: list[float] = []

    def blocking_policy(iter_dir, keep_optim_last, keep_model_last, upload, *rest):
        started.set()
        release.wait(10.0)  # held until the test releases it; a commit that waited on it would be seen below
        done.append(time.monotonic())

    monkeypatch.setattr(manager_module, "_apply_local_archive_retention", blocking_policy)
    threading.Timer(5.0, release.set).start()  # watchdog: a blocked commit returns late instead of hanging
    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store, keep_optim_last=1)
    root = tmp_path / "run" / "checkpoints"
    model, optim = _components()
    location = manager.save_dcp(
        str(root / "iter_000002"), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=True
    )
    backend.complete()
    before = time.monotonic()
    assert manager.poll_async() is True
    committed_after = time.monotonic() - before
    assert committed_after < 4.0, f"the commit waited for retention/upload ({committed_after:.2f}s)"
    assert manager.commit_status(location) == "committed" and is_complete_iter_dir(location)
    assert (root / "latest_checkpoint.txt").read_text().strip() == "iter_000002"
    assert started.wait(5.0) and not done, "retention/upload runs in the background slot, after the credit"
    release.set()
    manager.finalize()
    assert done, "finalize joins the slot"


def test_async_store_credit_waits_for_the_control_tail_write_and_reports_its_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At a deferred commit the control files are written synchronously, so a failing control-file write surfaces
    from the commit (`poll_async` here), the save is `"failed"`, nothing is credited, and `latest` stays put."""
    from cosmos_framework.posttrain.checkpoint import manager as manager_module

    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    model, optim = _components()
    credited: list[str] = []

    def failing_write(*args: object, **kwargs: object) -> None:
        raise OSError("disk full while writing trainer.pt")

    monkeypatch.setattr(manager_module, "_write_control_files", failing_write)
    location = manager.save_dcp(
        str(root / "iter_000002"), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=True
    )
    manager.on_committed(location, credited.append)
    backend.complete()
    with pytest.raises(OSError, match="disk full"):
        manager.poll_async()  # the control files are written synchronously at the commit: the failure is direct
    assert manager.commit_status(location) == "failed" and manager.pending_commit_location() is None
    assert credited == [] and not (root / "iter_000002" / "trainer.pt").exists()
    assert not (root / "latest_checkpoint.txt").exists()
    manager.finalize()


def test_is_complete_iter_dir_rejects_a_directory_still_marked_saving(tmp_path: Path) -> None:
    """The framework writer's in-progress mark means the shards are still landing: not resumable, whatever else is
    there (a rewrite of a complete directory keeps the old `trainer.pt` until its tail commits)."""
    from cosmos_framework.checkpoint.dcp import SAVING_MARKER
    from cosmos_framework.posttrain.checkpoint.io import FRAMEWORK_SAVING_MARKER

    assert FRAMEWORK_SAVING_MARKER == SAVING_MARKER, "io.py spells the framework's saving mark without importing dcp"
    directory = tmp_path / "iter_000007"
    (directory / "model").mkdir(parents=True)
    (directory / "trainer.pt").write_bytes(b"t")
    assert is_complete_iter_dir(str(directory))
    (directory / SAVING_MARKER).write_text("{}")
    assert not is_complete_iter_dir(str(directory))


def test_a_rewrite_into_a_complete_directory_is_not_resumable_until_its_control_tail_commits(tmp_path: Path) -> None:
    """A fallback resume re-saves the same iteration: while the new shards are being written in the background and
    the control tail is still deferred, the old `trainer.pt` must not make the directory look complete (resume would
    pair new shards with old trainer state), so the writer retires it before the shards land."""
    backend = _BackgroundCheckpointer(tmp_path)
    store = FrameworkCheckpointStore(checkpointer=backend)
    manager = CheckpointManager(checkpoint_format="dcp", checkpoint_store=store)
    root = tmp_path / "run" / "checkpoints"
    model, optim = _components()
    location = manager.save_dcp(
        str(root / "iter_000002"), {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=True
    )
    backend.complete()
    assert manager.poll_async() is True and is_complete_iter_dir(location)

    manager.save_dcp(location, {"model": model, "optim": optim}, {"trainer": {"iter": 2}}, async_safe_snapshot=True)
    assert not is_complete_iter_dir(location), "the rewrite's shards are in flight: the old witness is gone"
    assert not (Path(location) / "trainer.pt").exists()
    backend.complete()
    assert manager.poll_async() is True and is_complete_iter_dir(location)
    manager.finalize()
