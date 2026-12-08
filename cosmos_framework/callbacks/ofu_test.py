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


from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    pass
from cosmos_framework.callbacks.base import Callback


class EveryN(Callback):
    def __init__(
        self,
        every_n: Optional[int] = None,
        step_size: int = 1,
        barrier_after_run: bool = True,
        run_at_start: bool = False,
    ) -> None:
        """OFU names and normalizes GB300 as itself and skips intervals without a new dmon sample quietly."""


from unittest import mock

import pytest

from cosmos_framework.callbacks import ofu

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("arch_tag", "name", "max_pclk_mhz"), [(103, "GB300", 2070.0), (100, "GB200", 2062.0), (90, "H100", 1980.0)]
)
def test_hardware_target_follows_the_compute_capability(arch_tag: int, name: str, max_pclk_mhz: float) -> None:
    target = ofu.hardware_target(arch_tag)
    assert (target.name, target.max_pclk_mhz) == (name, max_pclk_mhz)


def _report(callback: ofu.OFUCallback, iteration: int) -> None:
    callback.every_n_impl(mock.Mock(), mock.Mock(), {}, {}, mock.Mock(), iteration)


def test_an_interval_without_a_new_sample_logs_nothing_until_one_arrives(monkeypatch: pytest.MonkeyPatch) -> None:
    callback = ofu.OFUCallback(every_n=1)
    callback._process = mock.Mock(poll=mock.Mock(return_value=None))  # dmon still running
    warnings, logged = mock.Mock(), mock.Mock()
    monkeypatch.setattr(ofu.log, "warning", warnings)
    monkeypatch.setattr(ofu.wandb, "run", object())
    monkeypatch.setattr(ofu.wandb, "log", logged)
    _report(callback, 1)
    assert not warnings.called and not logged.called
    callback._samples.append((0, 50.0, callback.hardware_target.max_pclk_mhz))
    _report(callback, 2)
    assert logged.call_count == 1 and logged.call_args.kwargs["step"] == 2
    assert logged.call_args.args[0][f"ofu/{callback.hardware_target.name}"] == pytest.approx(50.0)
    _report(callback, 3)
    assert logged.call_count == 1, "a sample is reported once"


def test_an_exited_dmon_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    callback = ofu.OFUCallback(every_n=1)
    callback._process = mock.Mock(poll=mock.Mock(return_value=1), returncode=1)
    warnings = mock.Mock()
    monkeypatch.setattr(ofu.log, "warning", warnings)
    _report(callback, 1)
    assert warnings.call_count == 1 and "exited" in warnings.call_args.args[0]


def test_a_sustained_stall_while_dmon_runs_warns_once_until_samples_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dmon that runs but whose rows never parse (for example "-" values) must not make OFU vanish silently."""
    callback = ofu.OFUCallback(every_n=1)
    callback._process = mock.Mock(poll=mock.Mock(return_value=None))
    now = [1000.0]
    monkeypatch.setattr(ofu.time, "monotonic", lambda: now[0])
    callback._last_sample_time = now[0]
    warnings = mock.Mock()
    monkeypatch.setattr(ofu.log, "warning", warnings)
    monkeypatch.setattr(ofu.wandb, "run", None)
    now[0] += 30.0
    _report(callback, 1)
    assert not warnings.called, "a short gap between samples is normal"
    now[0] += 60.0
    _report(callback, 2)
    _report(callback, 3)
    assert warnings.call_count == 1 and "no valid nvidia-smi dmon sample" in warnings.call_args.args[0]
    callback._samples.append((0, 50.0, callback.hardware_target.max_pclk_mhz))
    _report(callback, 4)  # samples resumed: the next stall is reported again
    now[0] += 120.0
    _report(callback, 5)
    assert warnings.call_count == 2


def test_the_reader_drops_unparseable_rows_and_records_valid_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    callback = ofu.OFUCallback(every_n=1)
    rows = ["# gpu   mmaact  pclk", "# Idx   %       MHz", "0  -  -", "1  42.0  1900"]
    callback._process = mock.Mock(stdout=iter(line + "\n" for line in rows))
    monkeypatch.setattr(ofu.time, "monotonic", lambda: 123.0)
    callback._reader_loop()
    assert callback._samples == [(1, 42.0, 1900.0)]
    assert callback._last_sample_time == 123.0
