# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for keep-N retention on a local checkpoint root: newest-N selection, the pointer and protected names,
the archive gate, and the optimizer-only policy leaving the model in place."""

from __future__ import annotations

from pathlib import Path

import pytest

from cosmos_framework.checkpoint import retention

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _checkpoint(root: Path, iteration: int, *, optimizer_file: bool = False) -> Path:
    directory = root / f"iter_{iteration:09}"
    (directory / "model").mkdir(parents=True)
    (directory / "model" / ".metadata").write_bytes(b"m")
    if optimizer_file:
        (directory / "optim.pt").write_bytes(b"o" * 8)
    else:
        (directory / "optim").mkdir()
        (directory / "optim" / "__0_0.distcp").write_bytes(b"o" * 8)
    return directory


def _has_optimizer(directory: Path) -> bool:
    return (directory / "optim").exists() or (directory / "optim.pt").exists()


def test_iterations_are_listed_oldest_first_and_only_iteration_dirs(tmp_path: Path) -> None:
    for iteration in (3, 1, 2):
        _checkpoint(tmp_path, iteration)
    (tmp_path / "latest_checkpoint.txt").write_text("iter_000000003")
    (tmp_path / "not_an_iteration").mkdir()
    assert retention.list_iterations(str(tmp_path)) == ["iter_000000001", "iter_000000002", "iter_000000003"]
    assert retention.list_iterations(str(tmp_path / "absent")) == []


def test_optimizer_state_is_removed_outside_the_newest_n_but_never_from_latest_or_protected(tmp_path: Path) -> None:
    dirs = {i: _checkpoint(tmp_path, i, optimizer_file=(i == 2)) for i in range(1, 6)}
    touched = retention.prune_optimizer_state(str(tmp_path), 2, latest="iter_000000001", protected=["iter_000000003"])
    assert touched == ["iter_000000002"]
    assert not _has_optimizer(dirs[2]) and (dirs[2] / "model" / ".metadata").exists()  # model stays
    assert all(_has_optimizer(dirs[i]) for i in (1, 3, 4, 5))  # latest, protected, newest two
    assert retention.prune_optimizer_state(str(tmp_path), 0, latest=None) == []  # 0 keeps all


def test_whole_iterations_are_removed_outside_the_newest_n(tmp_path: Path) -> None:
    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 6)}
    removed = retention.prune_iterations(str(tmp_path), 2, latest="iter_000000002")
    assert removed == ["iter_000000001", "iter_000000003"]
    assert not dirs[1].exists() and not dirs[3].exists()
    assert dirs[2].exists() and dirs[4].exists() and dirs[5].exists()
    assert retention.prune_iterations(str(tmp_path), 0, latest=None) == []


def test_the_archive_gate_keeps_the_only_copy(tmp_path: Path) -> None:
    dirs = {i: _checkpoint(tmp_path, i) for i in range(1, 5)}
    archived = {str(dirs[1])}
    removed = retention.prune_iterations(str(tmp_path), 1, latest=None, archived=lambda d: d in archived)
    assert removed == ["iter_000000001"]
    assert dirs[2].exists() and dirs[3].exists()
    touched = retention.prune_optimizer_state(str(tmp_path), 1, latest=None, archived=lambda d: False)
    assert touched == [] and all(_has_optimizer(dirs[i]) for i in (2, 3, 4))


def test_multi_role_optimizer_subdirs_are_pruned_together(tmp_path: Path) -> None:
    for iteration in (1, 2):
        directory = tmp_path / f"iter_{iteration:09}"
        for role in ("actor", "critic"):
            (directory / role / "optim").mkdir(parents=True)
            (directory / role / "optim" / "__0_0.distcp").write_bytes(b"o")
            (directory / role / "model").mkdir()
    touched = retention.prune_optimizer_state(str(tmp_path), 1, latest=None, subdirs=("actor", "critic"))
    assert touched == ["iter_000000001"]
    assert not (tmp_path / "iter_000000001" / "actor" / "optim").exists()
    assert not (tmp_path / "iter_000000001" / "critic" / "optim").exists()
    assert (tmp_path / "iter_000000002" / "actor" / "optim").exists()


def test_epoch_directories_are_listed_as_their_own_family_by_number(tmp_path: Path) -> None:
    for name in ("epoch_10", "epoch_9", "epoch_2", "iter_000000005", "other"):
        (tmp_path / name).mkdir()
    assert retention.list_iterations(str(tmp_path)) == ["iter_000000005"]
    assert retention.list_iterations(str(tmp_path), prefix=retention.EPOCH_PREFIX) == ["epoch_2", "epoch_9", "epoch_10"]
    assert retention.checkpoint_number("epoch_10", retention.EPOCH_PREFIX) == 10


def test_directories_past_the_current_iteration_are_pruned_first_and_never_counted_as_newest(tmp_path: Path) -> None:
    dirs = {i: _checkpoint(tmp_path, i) for i in (1, 2, 3, 7, 8)}
    removed = retention.prune_iterations(str(tmp_path), 2, latest=None, current=3)
    assert removed == ["iter_000000007", "iter_000000008", "iter_000000001"]
    assert dirs[2].exists() and dirs[3].exists()
    touched = retention.prune_optimizer_state(str(tmp_path), 1, latest=None, current=3)
    assert touched == ["iter_000000002"] and _has_optimizer(dirs[3])


def test_a_multi_optimizer_writers_per_role_components_are_pruned_too(tmp_path: Path) -> None:
    """The distillation checkpointer saves ``optim_<role>/`` next to ``model_<role>/``; ``keep_optimizer_last`` prunes
    those like the single ``optim/``, and leaves the model components alone."""
    for i in (1, 2, 3):
        directory = tmp_path / f"iter_{i:09}"
        for role in ("net", "fake_score"):
            (directory / f"model_{role}").mkdir(parents=True)
            (directory / f"model_{role}" / ".metadata").write_bytes(b"m")
            (directory / f"optim_{role}").mkdir()
            (directory / f"optim_{role}" / "__0_0.distcp").write_bytes(b"o")
        (directory / "trainer").mkdir()
    touched = retention.prune_optimizer_state(str(tmp_path), 1, latest=None)
    assert touched == ["iter_000000001", "iter_000000002"]
    for i in (1, 2):
        assert not (tmp_path / f"iter_{i:09}" / "optim_net").exists()
        assert not (tmp_path / f"iter_{i:09}" / "optim_fake_score").exists()
        assert (tmp_path / f"iter_{i:09}" / "model_net" / ".metadata").exists()
    assert (tmp_path / "iter_000000003" / "optim_net").exists()
