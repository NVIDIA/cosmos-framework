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

"""CPU tests for the termination watch: the Slurm sentinel path (one or several files), the direct-signal path, the
quiet default, and the SIGTERM contract (opt-in; when opted in, a flag-only handler that replaces an exiting one).
The watch installs process-global handlers, so every test restores the previous ones."""

from __future__ import annotations

import os
import signal
import sys

import pytest

from cosmos_framework.runtime.termination import (
    SENTINEL_DIR_ENV_VAR,
    SENTINEL_NAME,
    TerminationWatch,
    any_rank,
    default_sentinel_path,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture()
def restore_signal_handlers():
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGUSR1, signal.SIGTERM)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def test_no_trigger_is_quiet(tmp_path, restore_signal_handlers) -> None:
    watch = TerminationWatch(sentinel=str(tmp_path / SENTINEL_NAME))
    assert watch.handlers_installed
    assert watch.local_reason() is None and watch.should_stop() is None


def test_sentinel_file_triggers_and_is_sticky(tmp_path, restore_signal_handlers) -> None:
    sentinel = tmp_path / SENTINEL_NAME
    watch = TerminationWatch(sentinel=str(sentinel))
    sentinel.write_text("")
    assert watch.should_stop() == f"sentinel {sentinel}"
    assert watch.should_stop() == f"sentinel {sentinel}"


def test_direct_signal_triggers_without_terminating(tmp_path, restore_signal_handlers) -> None:
    watch = TerminationWatch(sentinel=str(tmp_path / SENTINEL_NAME), signals=("SIGUSR1", "SIGTERM"))
    os.kill(os.getpid(), signal.SIGUSR1)
    assert watch.should_stop() == "signal SIGUSR1"
    os.kill(os.getpid(), signal.SIGTERM)  # the flag-only handler keeps the process alive
    assert watch.local_reason() == "signal SIGTERM"


def test_sigterm_is_opt_in_and_the_default_leaves_its_handler_alone(tmp_path, restore_signal_handlers) -> None:
    """A framework run does not expect `scancel` (SIGTERM) to become "finish the step and save": the default traps
    SIGUSR1 only, so whatever handled SIGTERM before (torchrun's, Ray's, the default exit) still does."""
    seen: list[int] = []
    signal.signal(signal.SIGTERM, lambda signum, frame: seen.append(signum))
    watch = TerminationWatch(sentinel=str(tmp_path / SENTINEL_NAME))
    assert watch.signals == (signal.SIGUSR1,)
    os.kill(os.getpid(), signal.SIGTERM)
    assert seen == [signal.SIGTERM] and watch.local_reason() is None
    os.kill(os.getpid(), signal.SIGUSR1)
    assert watch.local_reason() == "signal SIGUSR1"
    assert TerminationWatch(sentinel="", signals=()).signals == () and TerminationWatch(sentinel="").sentinel == ""


def test_several_sentinels_are_watched_and_any_one_triggers(tmp_path, restore_signal_handlers) -> None:
    """A trainer with a stop-request file of its own watches it beside the Slurm sentinel (the MTV tokenizer)."""
    own, slurm = tmp_path / "STOP_REQUEST", tmp_path / SENTINEL_NAME
    watch = TerminationWatch(sentinel=[str(own), str(slurm)], signals=())
    assert watch.sentinels == (str(own), str(slurm)) and watch.sentinel == str(own)
    assert watch.local_reason() is None
    slurm.write_text("")
    assert watch.should_stop() == f"sentinel {slurm}"


def test_sentinel_defaults_to_the_slurm_log_dir(tmp_path, monkeypatch, restore_signal_handlers) -> None:
    monkeypatch.setenv(SENTINEL_DIR_ENV_VAR, str(tmp_path))
    assert default_sentinel_path() == str(tmp_path / SENTINEL_NAME)
    watch = TerminationWatch()
    (tmp_path / SENTINEL_NAME).write_text("")
    assert watch.should_stop() == f"sentinel {tmp_path / SENTINEL_NAME}"
    monkeypatch.delenv(SENTINEL_DIR_ENV_VAR)
    assert default_sentinel_path() == ""
    assert TerminationWatch().local_reason() is None


def test_watch_replaces_an_earlier_exiting_sigterm_handler_when_asked(tmp_path, restore_signal_handlers) -> None:
    """What `ray.init` installs on a driver would end the process; a watch that opted into SIGTERM (posttrain's)
    replaces it, and SIGTERM then only sets the flag."""
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(signum))
    watch = TerminationWatch(sentinel=str(tmp_path / SENTINEL_NAME), signals=(signal.SIGUSR1, signal.SIGTERM))
    os.kill(os.getpid(), signal.SIGTERM)
    assert watch.local_reason() == "signal SIGTERM"


def test_sentinel_names_the_reason_over_a_direct_signal(tmp_path, restore_signal_handlers) -> None:
    sentinel = tmp_path / SENTINEL_NAME
    watch = TerminationWatch(sentinel=str(sentinel))
    os.kill(os.getpid(), signal.SIGUSR1)
    sentinel.write_text("")
    assert watch.local_reason() == f"sentinel {sentinel}"


def test_any_rank_is_the_local_verdict_outside_a_process_group() -> None:
    assert any_rank(True) is True and any_rank(False) is False
