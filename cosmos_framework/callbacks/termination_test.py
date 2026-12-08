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

"""CPU tests for StopOnTermination: a trigger lowers the trainer's horizon to the current step so the train-end save
is the emergency checkpoint, the reason is recorded, nothing happens without a trigger or once the loop is ending
anyway, SIGTERM is opt-in, the rank agreement is throttled by steps and by wall time, a run with
``save_on_train_end=False`` still gets its checkpoint, and the whole contract holds through the real ``Trainer.train``
loop on CPU."""

from __future__ import annotations

import json
import os
import signal
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.callbacks import termination as termination_module
from cosmos_framework.callbacks.termination import TERMINATION_RECORD, StopOnTermination
from cosmos_framework.checkpoint.dcp import DummyCheckpointer
from cosmos_framework.trainer.executor import Executor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


# Module level, not inside the test: the config refers to these classes by import path (the released package spells
# lazy targets as strings), and a class local to a test function has no importable path.
class _ToyExecutor(Executor):
    def __init__(self, pipeline: torch.nn.Module) -> None:
        super().__init__(pipeline, config=None)

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        del iteration
        prediction = self.pipeline(data_batch["x"])  # [B,1]
        return {"prediction": prediction}, prediction.square().mean()  # []


class _RecordingCheckpointer(DummyCheckpointer):
    """Saves nothing, but reports the save the way the real checkpointer does (start + success callbacks)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.saves: list[int] = []

    def save(self, model, optimizer, scheduler, grad_scaler, iteration, epoch=None) -> None:
        del model, optimizer, scheduler, grad_scaler, epoch
        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint_start(None, iteration)
        self.saves.append(iteration)
        if self.callbacks is not None:
            self.callbacks.on_save_checkpoint_success(iteration=iteration, elapsed_time=0.0)


@pytest.fixture()
def restore_signal_handlers():
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGUSR1, signal.SIGTERM)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _callback(tmp_path, max_iterations: int = 100, **kwargs) -> tuple[StopOnTermination, SimpleNamespace]:
    kwargs.setdefault("check_every_n", 1)
    callback = StopOnTermination(sentinel=str(tmp_path / "SIGUSR1_RECEIVED"), **kwargs)
    saves: list[int] = []
    trainer = SimpleNamespace(
        max_iterations=max_iterations,
        optimizer=object(),
        scheduler=object(),
        grad_scaler=object(),
        checkpointer=SimpleNamespace(
            save=lambda model, optimizer, scheduler, grad_scaler, iteration: saves.append(iteration)
        ),
        saves=saves,
    )
    callback.trainer = trainer
    callback.config = SimpleNamespace(job=SimpleNamespace(path_local=str(tmp_path / "job")))
    callback.on_train_start(model=None, iteration=0)
    return callback, trainer


def _step(callback: StopOnTermination, iteration: int) -> None:
    callback.on_training_step_end(None, {}, {}, torch.zeros(()), iteration=iteration)


def test_no_trigger_leaves_the_horizon_alone(tmp_path, restore_signal_handlers) -> None:
    callback, trainer = _callback(tmp_path)
    for iteration in (1, 2, 3):
        _step(callback, iteration)
    assert trainer.max_iterations == 100 and callback.stop_reason is None
    assert not (tmp_path / "job" / TERMINATION_RECORD).exists()


def test_sentinel_stops_at_the_current_step_and_records_the_reason(tmp_path, restore_signal_handlers) -> None:
    callback, trainer = _callback(tmp_path)
    _step(callback, 5)
    (tmp_path / "SIGUSR1_RECEIVED").write_text("")
    _step(callback, 7)
    assert trainer.max_iterations == 7 and callback.stop_iteration == 7
    assert callback.stop_reason == f"sentinel {tmp_path / 'SIGUSR1_RECEIVED'}"
    record = json.loads((tmp_path / "job" / TERMINATION_RECORD).read_text())
    assert record["status"] == "preempted" and record["iteration"] == 7 and record["reason"] == callback.stop_reason
    _step(callback, 8)  # sticky: a later poll changes nothing
    assert trainer.max_iterations == 7
    # The train-end save at the stop iteration was observed: nothing to force at train end.
    callback.on_save_checkpoint_start(None, iteration=7)
    callback.on_train_end(None, iteration=7)
    assert trainer.saves == []


def test_a_trigger_on_the_last_step_changes_nothing(tmp_path, restore_signal_handlers) -> None:
    callback, trainer = _callback(tmp_path, max_iterations=7)
    (tmp_path / "SIGUSR1_RECEIVED").write_text("")
    _step(callback, 7)
    assert trainer.max_iterations == 7 and callback.stop_reason is None


def test_sigterm_is_opt_in(tmp_path, restore_signal_handlers) -> None:
    """The `job_monitor` default must not change what SIGTERM means for an existing framework run."""
    seen: list[int] = []
    signal.signal(signal.SIGTERM, lambda signum, frame: seen.append(signum))
    callback, trainer = _callback(tmp_path)
    assert callback.watch is not None and callback.watch.signals == (signal.SIGUSR1,)
    os.kill(os.getpid(), signal.SIGTERM)
    _step(callback, 1)
    assert seen == [signal.SIGTERM] and trainer.max_iterations == 100 and callback.stop_reason is None
    opted, opted_trainer = _callback(tmp_path, signals=("SIGUSR1", "SIGTERM"))
    os.kill(os.getpid(), signal.SIGTERM)
    _step(opted, 1)
    assert opted_trainer.max_iterations == 1 and opted.stop_reason == "signal SIGTERM"


def test_the_rank_agreement_is_throttled_by_steps(tmp_path, restore_signal_handlers) -> None:
    """With fast steps the stride reaches `check_every_n`: a trigger written between two agreements is seen at the
    next one, never later than `check_every_n` steps after the previous agreement."""
    callback, trainer = _callback(tmp_path, check_every_n=5)
    _step(callback, 1)  # first step: no step time yet, agreement every step
    _step(callback, 2)  # a step time is known now: next agreement at 2 + 5
    (tmp_path / "SIGUSR1_RECEIVED").write_text("")
    for iteration in (3, 4, 5, 6):
        _step(callback, iteration)
    assert trainer.max_iterations == 100 and callback.stop_reason is None
    _step(callback, 7)
    assert trainer.max_iterations == 7 and callback.stop_iteration == 7


def test_the_rank_agreement_is_bounded_in_wall_time_for_slow_steps(
    tmp_path, monkeypatch, restore_signal_handlers
) -> None:
    """At 30 s per step and `max_check_interval_s=60`, the stride shrinks to 2 regardless of `check_every_n`."""
    clock = {"now": 1000.0}
    monkeypatch.setattr(termination_module.time, "monotonic", lambda: clock["now"])
    callback, trainer = _callback(tmp_path, check_every_n=10, max_check_interval_s=60.0)

    def slow_step(iteration: int) -> None:
        clock["now"] += 30.0
        _step(callback, iteration)

    slow_step(1)
    slow_step(2)  # step time measured: 30 s -> stride min(10, 60 / 30) = 2 -> next agreement at 4
    (tmp_path / "SIGUSR1_RECEIVED").write_text("")
    slow_step(3)
    assert callback.stop_reason is None
    slow_step(4)
    assert trainer.max_iterations == 4 and callback.stop_iteration == 4


def test_a_trigger_saves_at_train_end_when_no_checkpoint_was_saved_for_the_stop_iteration(
    tmp_path, restore_signal_handlers
) -> None:
    """`checkpoint.save_on_train_end=False` would otherwise end the run without the emergency checkpoint."""
    callback, trainer = _callback(tmp_path)
    (tmp_path / "SIGUSR1_RECEIVED").write_text("")
    _step(callback, 3)
    assert trainer.max_iterations == 3
    callback.on_train_end(None, iteration=3)  # no on_save_checkpoint_start was observed for iteration 3
    assert trainer.saves == [3]
    record = json.loads((tmp_path / "job" / TERMINATION_RECORD).read_text())
    assert record["iteration"] == 3 and record["status"] == "preempted"


def test_a_trigger_inside_a_context_parallel_data_window_waits_for_the_window_boundary(
    tmp_path, restore_signal_handlers
) -> None:
    """Mid-window (the trainer's `_cp_data_window` active or offset) a stop would resume inside a half-consumed CP
    batch: the trigger is looked at again at the next step and acted on once the window is closed."""
    callback, trainer = _callback(tmp_path)
    trainer._cp_data_window = SimpleNamespace(active=True, offset=1)
    (tmp_path / "SIGUSR1_RECEIVED").write_text("")
    _step(callback, 5)
    assert callback.stop_reason is None and trainer.max_iterations == 100
    trainer._cp_data_window = SimpleNamespace(active=False, offset=2)  # still mid-window
    _step(callback, 6)
    assert callback.stop_reason is None and trainer.max_iterations == 100
    trainer._cp_data_window = SimpleNamespace(active=False, offset=0)
    _step(callback, 7)
    assert callback.stop_iteration == 7 and trainer.max_iterations == 7


def test_a_trigger_ends_the_process_with_the_resubmit_status_at_app_end(tmp_path, restore_signal_handlers) -> None:
    callback, trainer = _callback(tmp_path)
    callback.on_app_end()  # no trigger: a completed run exits 0
    (tmp_path / "SIGUSR1_RECEIVED").write_text("")
    _step(callback, 5)
    callback.on_train_end(None, iteration=5)
    assert trainer.saves == [5]
    with pytest.raises(SystemExit) as exit_info:
        callback.on_app_end()
    assert exit_info.value.code == 75

    quiet, _ = _callback(tmp_path, exit_code=None)
    _step(quiet, 5)
    quiet.on_app_end()  # opted out: exit 0 as before

    custom, _ = _callback(tmp_path, exit_code=3)
    _step(custom, 5)
    with pytest.raises(SystemExit) as custom_exit:
        custom.on_app_end()
    assert custom_exit.value.code == 3


def test_the_exit_request_does_not_skip_the_app_end_of_callbacks_listed_after_it(
    tmp_path, restore_signal_handlers
) -> None:
    """`CallBackGroup.on_app_end` runs every callback (an archive drain listed after the job monitors included) and
    raises the exit request after the last one."""
    from cosmos_framework.callbacks.base import Callback, CallBackGroup

    ran: list[str] = []

    class _Later(Callback):
        def on_app_end(self) -> None:
            ran.append("later")

    stop, _ = _callback(tmp_path)
    (tmp_path / "SIGUSR1_RECEIVED").write_text("")
    _step(stop, 5)
    group = CallBackGroup.__new__(CallBackGroup)
    group._callbacks = [stop, _Later()]
    with pytest.raises(SystemExit) as exit_info:
        group.on_app_end()
    assert exit_info.value.code == 75 and ran == ["later"]


# ------------------------------------------------------------------ the real Trainer.train loop -------------------


def test_a_trigger_stops_the_real_trainer_loop_and_saves_even_with_save_on_train_end_false(
    tmp_path, monkeypatch, restore_signal_handlers
) -> None:
    """End to end through `Trainer.train` on CPU: the sentinel appears while the loop fetches its fourth batch, the
    callback stops the loop at iteration 4 (of a 50-iteration horizon), `save_on_train_end=False` saves nothing on
    its own, the callback saves the emergency checkpoint at train end, and `termination.json` records the stop."""
    from cosmos_framework.configs.base.config import TrainingConfig
    from cosmos_framework.configs.core import LazyCall as L
    from cosmos_framework.configs.core import LazyDict
    from cosmos_framework.trainer import trainer as trainer_module
    from cosmos_framework.trainer.trainer import Trainer

    class _CpuTrainer(Trainer):
        def initialize(self, pipeline, **kwargs):  # the loop asks for "cuda"; this test has none
            kwargs["device"] = "cpu"
            return super().initialize(pipeline, **kwargs)

    sentinel = tmp_path / "SIGUSR1_RECEIVED"

    class _Batches:
        """Fifty identical batches; the sentinel appears while the fourth is fetched (seen at the end of step 4)."""

        def __init__(self) -> None:
            self.fetched = 0

        def __iter__(self):
            return self

        def __next__(self) -> dict[str, torch.Tensor]:
            self.fetched += 1
            if self.fetched == 4:
                sentinel.write_text("")
            if self.fetched > 50:
                raise StopIteration
            return {"x": torch.ones(1, 1)}  # [1,1]

    config = TrainingConfig(
        model=LazyDict({}),
        optimizer=L(torch.optim.SGD)(lr=0.1),
        scheduler=L(torch.optim.lr_scheduler.LambdaLR)(lr_lambda=lambda _step: 1.0),
        executor=L(_ToyExecutor)(),
        dataloader_train=None,
        dataloader_val=None,
    )
    config.trainer.callbacks = LazyDict({"stop": L(StopOnTermination)(sentinel=str(sentinel), check_every_n=1)})
    config.trainer.distributed_parallelism = "fsdp"
    config.trainer.grad_scaler_args = {"enabled": False}
    config.trainer.straggler_detection.enabled = False
    config.trainer.run_validation = False
    config.trainer.timeout_period = 0
    config.trainer.max_iter = 50
    config.checkpoint.type = {"_target_": _RecordingCheckpointer}
    config.checkpoint.save_iter = 1000  # no cadence save inside the horizon
    config.checkpoint.save_on_train_end = False
    config.checkpoint.load_from_object_store.enabled = False
    config.checkpoint.save_to_object_store.enabled = False
    config.job.project, config.job.group, config.job.name = "proj", "group", "stop-test"
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setattr(trainer_module.device, "to", lambda batch, device: batch)  # keep the batch on the CPU

    trainer = _CpuTrainer(config)
    pipeline = torch.nn.Linear(1, 1, bias=False)
    # After the stop the run exits 75 (EX_TEMPFAIL) from on_app_end, once the emergency save is confirmed, so the
    # launcher resubmits instead of reading a completed run.
    with pytest.raises(SystemExit) as exit_info:
        trainer.train(pipeline, _Batches(), [])
    assert exit_info.value.code == StopOnTermination.DEFAULT_EXIT_CODE == 75
    assert trainer._finalized, "the exit request does not cut the trainer's own finalize short"

    assert trainer.iteration == 4 and trainer.max_iterations == 4
    checkpointer = trainer.checkpointer
    assert isinstance(checkpointer, _RecordingCheckpointer) and checkpointer.saves == [4]
    record = json.loads((tmp_path / "out" / "proj" / "group" / "stop-test" / TERMINATION_RECORD).read_text())
    assert record["status"] == "preempted" and record["iteration"] == 4 and record["reason"] == f"sentinel {sentinel}"
