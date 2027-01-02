# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint as dcp
from omegaconf import OmegaConf, open_dict

from cosmos_framework.callbacks import offline_kd_metrics
from cosmos_framework.callbacks.offline_kd_metrics import (
    OfflineKDMetrics,
    add_offline_kd_callback,
    check_kd_loader,
)
from cosmos_framework.checkpoint import dcp as dcp_checkpointer
from cosmos_framework.contracts.offline_kd import METRIC_SUMS, OfflineKDConfig, resume_changes
from cosmos_framework.datasets.reasoner.pack_plan_teacher import build_pack_plan_kd_dataloader
from cosmos_framework.runtime.device import get_rand_state_dict

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _policy(**kwargs: object) -> SimpleNamespace:
    """The policy's KD fields at the recipe's defaults (``PolicyConfig``), overridden by ``kwargs``."""
    names = ("alpha", "top_k", "temperature", "tail", "tail_samples", "exact_y", "verify_tokens", "max_token_mismatch",
             "min_coverage")  # fmt: skip
    fields = {f"kd_{name}": getattr(OfflineKDConfig(), name) for name in names}
    extra = {"offline_kd": True, "kd_data_draw_calib": None, "kd_off_recipe": None, "kd_change_at_resume": None}
    return SimpleNamespace(**(fields | extra | kwargs))


def _callback(**policy: object) -> OfflineKDMetrics:
    callback = OfflineKDMetrics()
    callback.config = SimpleNamespace(
        trainer=SimpleNamespace(logging_iter=2), model=SimpleNamespace(config=SimpleNamespace(policy=_policy(**policy)))
    )
    return callback


def _sums(ce: float, valid: float) -> dict[str, torch.Tensor]:
    sums = torch.zeros(len(METRIC_SUMS), dtype=torch.float64)
    sums[METRIC_SUMS.index("ce")], sums[METRIC_SUMS.index("valid")] = ce, valid
    return {"offline_kd_metric_sums": sums}


def test_a_log_line_averages_the_per_step_report_values(monkeypatch: pytest.MonkeyPatch) -> None:
    lines: list[str] = []
    monkeypatch.setattr(offline_kd_metrics.log, "info", lines.append)
    monkeypatch.setattr(offline_kd_metrics.distributed, "is_rank0", lambda: True)
    callback = _callback()
    for iteration, microbatches in ((1, [(1.0, 1.0), (1.0, 1.0)]), (2, [(9.0, 3.0)])):
        for ce, valid in microbatches:
            callback.on_training_step_batch_end(None, {}, _sums(ce, valid), torch.zeros(()), iteration)
        callback.on_training_step_end(None, {}, {}, torch.zeros(()), iteration)
    # Steps: lm loss 2/2 = 1 and 9/3 = 3 -> 2 (Megatron's training_log), not the pooled 11/5.
    (line,) = lines
    assert "lm loss: 2.000000E+00" in line and "tokens per step 2" in line


def _save(directory: Path, *callbacks: Any) -> None:
    """A checkpoint's ``model`` and ``trainer`` components, the trainer state as ``DistributedCheckpointer.save``."""
    state = {
        "model": {"w": torch.ones(2)},
        "trainer": {"grad_scaler": {}, "iteration": 7, "rng_state_0": get_rand_state_dict()},
    }
    for callback in callbacks:
        if callback is not None:
            callback.on_save_checkpoint(None, state)
    for key, value in state.items():
        dcp.save(value, checkpoint_id=directory / key, no_dist=True)


def _load(directory: Path, callback: Any, keys: set[str], monkeypatch: pytest.MonkeyPatch) -> int:
    """``DistributedCheckpointer.load`` of ``keys`` (same-job resume: all; warm start without training state: model)
    with ``callback``'s ``on_load_checkpoint``."""
    checkpointer = object.__new__(dcp_checkpointer.DistributedCheckpointer)
    checkpointer.callbacks = SimpleNamespace(
        on_load_checkpoint_start=lambda model: None,
        on_load_checkpoint=callback.on_load_checkpoint,
        on_load_checkpoint_end=lambda *args, **kwargs: None,
    )
    checkpointer.config_checkpoint = SimpleNamespace(
        strict_resume=True, keys_to_skip_loading=[], dcp_load_dedup=False, load_ema_to_reg=False, kv_init=None
    )
    source = dcp_checkpointer.CheckpointLoadSource(str(directory), None, None, warm_start=keys == {"model"})
    monkeypatch.setattr(checkpointer, "keys_to_resume_during_load", lambda: (keys, source))
    monkeypatch.setattr(checkpointer, "_check_checkpoint_exists", lambda source: None)
    monkeypatch.setattr(dcp_checkpointer.dist, "barrier", lambda: None)
    monkeypatch.setattr(dcp_checkpointer.dist, "get_rank", lambda: 0)
    model = torch.nn.Module()
    model.register_buffer("w", torch.zeros(2))
    monkeypatch.setattr(dcp_checkpointer, "ModelWrapper", lambda module: module)
    return checkpointer.load(model, None, None, torch.amp.GradScaler("cpu", enabled=False))


def test_the_trainer_state_restores_every_string_leaf_a_callback_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exposure = SimpleNamespace(on_save_checkpoint=lambda model, state: state["trainer"].update(dataset_exposure="{}"))
    _save(tmp_path / "both", _callback(), exposure)
    _save(tmp_path / "none", None)
    seen: list[dict[str, Any]] = []
    recorder = SimpleNamespace(on_load_checkpoint=lambda model, state_dict: seen.append(dict(state_dict)))
    assert _load(tmp_path / "both", recorder, {"model", "trainer"}, monkeypatch) == 7
    assert seen[-1]["dataset_exposure"] == "{}"
    assert json.loads(seen[-1]["offline_kd"]) == OfflineKDConfig().settings() | {"teacher": None}
    assert _load(tmp_path / "none", recorder, {"model", "trainer"}, monkeypatch) == 7
    assert set(seen[-1]) == {"grad_scaler", "iteration", "rng_state_0"}  # as before


def test_a_resume_with_other_kd_settings_stops_unless_a_reason_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save(tmp_path / "kd", _callback())
    _save(tmp_path / "ce", None)  # a run without KD
    assert _load(tmp_path / "kd", _callback(), {"model", "trainer"}, monkeypatch) == 7  # same settings
    with pytest.raises(RuntimeError, match="kd_change_at_resume"):
        _load(tmp_path / "kd", _callback(kd_alpha=0.5, kd_off_recipe="ablation"), {"trainer"}, monkeypatch)
    with pytest.raises(RuntimeError, match="KD off in the checkpoint's run"):
        _load(tmp_path / "ce", _callback(), {"model", "trainer"}, monkeypatch)
    reason = {"kd_alpha": 0.5, "kd_off_recipe": "ablation", "kd_change_at_resume": "alpha sweep"}
    assert _load(tmp_path / "kd", _callback(**reason), {"trainer"}, monkeypatch) == 7
    # A warm start from the weights of a run without KD (load_training_state=False) restores no trainer state.
    assert _load(tmp_path / "ce", _callback(), {"model"}, monkeypatch) == 0


def test_a_resume_stops_when_the_data_draw_calibration_changes_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The calibration is compared by the table the loss reads, not its path: an edit in place stops, a moved copy
    resumes."""
    table, moved = tmp_path / "calib.json", tmp_path / "moved.json"
    table.write_text(json.dumps({"edges": [0.05], "c": [0.4, 0.4]}))
    moved.write_text(table.read_text())
    draw = {"kd_tail": "data_draw", "kd_off_recipe": "data draw"}
    _save(tmp_path / "kd", _callback(**draw, kd_data_draw_calib=str(table)))
    assert _load(tmp_path / "kd", _callback(**draw, kd_data_draw_calib=str(moved)), {"trainer"}, monkeypatch) == 7
    table.write_text(json.dumps({"edges": [0.05], "c": [0.8, 0.8]}))  # the same path, other values
    with pytest.raises(RuntimeError, match="data_draw_calibration"):
        _load(tmp_path / "kd", _callback(**draw, kd_data_draw_calib=str(table)), {"trainer"}, monkeypatch)


def test_a_resume_stops_when_the_teacher_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review of tracked change (Rohit): the teacher's content identifier rides with the settings. A moved copy resumes,
    another teacher of the plan stops, and a checkpoint or cache without an identifier is not compared."""
    identities = {"/a": "1" * 64, "/moved": "1" * 64, "/other": "2" * 64, "/old": None}
    monkeypatch.setattr(offline_kd_metrics, "teacher_identity", lambda plan_dir, root: identities[root])

    def on(root: str) -> OfflineKDMetrics:
        callback = _callback()
        callback.config.dataloader_train = {"_target_": build_pack_plan_kd_dataloader, "plan_dir": "/plan",
                                            "teacher_root": root}  # fmt: skip
        return callback

    _save(tmp_path / "kd", on("/a"))
    assert _load(tmp_path / "kd", on("/moved"), {"trainer"}, monkeypatch) == 7
    assert _load(tmp_path / "kd", on("/old"), {"trainer"}, monkeypatch) == 7
    with pytest.raises(RuntimeError, match=r"teacher 1{64} -> 2{64} \(now reading /other\)"):
        _load(tmp_path / "kd", on("/other"), {"trainer"}, monkeypatch)
    _save(tmp_path / "before", _callback())  # a checkpoint written before the identifier was saved
    assert _load(tmp_path / "before", on("/other"), {"trainer"}, monkeypatch) == 7


def test_the_teacher_identity_is_read_and_logged_at_train_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review of tracked change (George): a fresh run reads the teacher metadata at start-up on every rank, not first at a
    checkpoint save hours later (a rank that fails there would leave the others in the save collectives), and says
    whether the resume check is active."""
    reads: list[str] = []
    messages: list[tuple[str, str]] = []
    identities = {"/a": "1" * 64, "/none": None}
    monkeypatch.setattr(
        offline_kd_metrics, "teacher_identity", lambda plan_dir, root: reads.append(root) or identities[root]
    )
    monkeypatch.setattr(offline_kd_metrics.log, "info", lambda msg, *a, **k: messages.append(("info", msg)))
    monkeypatch.setattr(offline_kd_metrics.log, "warning", lambda msg, *a, **k: messages.append(("warning", msg)))
    for root in ("/a", "/none"):
        callback = _callback()
        callback.config.dataloader_train = {"_target_": build_pack_plan_kd_dataloader, "plan_dir": "/plan",
                                            "teacher_root": root}  # fmt: skip
        callback.on_train_start(None, iteration=0)
        assert reads[-1] == root
        callback.on_save_checkpoint(None, {"trainer": {}})  # cached: no second read
        assert reads.count(root) == 1
    assert ("info", f"[offline-kd] teacher identity {'1' * 64} (/a)") in messages
    assert any(kind == "warning" and "records no row-file digests" in msg for kind, msg in messages)
    callback = _callback(offline_kd=False)  # without KD nothing is read
    callback.on_train_start(None, iteration=0)
    assert len(reads) == 2


@pytest.mark.parametrize(
    ("saved", "now", "changed"),
    [({}, {}, False), ({"alpha": 0.8 + 1e-13}, {}, False), ({"alpha": 0.81}, {}, True),
     ({"tail": "bucket", "tail_samples": 2}, {"tail": "bucket"}, False), ({"tail_samples": 2}, {}, True),
     ({"exact_y": None}, {"exact_y": True}, False)],
)  # fmt: skip
def test_the_resume_compares_the_kd_settings_as_megatron(saved: dict, now: dict, changed: bool) -> None:
    """Megatron ``kd_recipe.resume_changes``: tail samples only between sampled tails, floats within 1e-12, and a field
    the checkpoint lacks (None) not compared."""
    settings = OfflineKDConfig().settings()
    assert bool(resume_changes(settings | saved, settings | now)) == changed


def test_a_run_without_kd_resuming_a_kd_checkpoint_stops_unless_a_reason_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save(tmp_path / "kd", _callback())
    _save(tmp_path / "ce", _callback(offline_kd=False))  # writes nothing
    with pytest.raises(RuntimeError, match="KD on in the checkpoint's run"):
        _load(tmp_path / "kd", _callback(offline_kd=False), {"model", "trainer"}, monkeypatch)
    assert (
        _load(tmp_path / "kd", _callback(offline_kd=False, kd_change_at_resume="KD off"), {"trainer"}, monkeypatch) == 7
    )
    assert _load(tmp_path / "ce", _callback(offline_kd=False), {"model", "trainer"}, monkeypatch) == 7
    warnings: list[str] = []  # a stale reason, nothing changed: only a warning, as Megatron
    monkeypatch.setattr(offline_kd_metrics.log, "warning", warnings.append)
    stale = _callback(offline_kd=False, kd_change_at_resume="stale")
    assert _load(tmp_path / "ce", stale, {"model", "trainer"}, monkeypatch) == 7 and "drop it" in warnings[-1]


def test_without_kd_the_callback_is_inert(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("called without KD")

    for name in ("info", "warning"):
        monkeypatch.setattr(offline_kd_metrics.log, name, fail)
    monkeypatch.setattr(offline_kd_metrics.dist, "all_reduce", fail)
    callback, state = _callback(offline_kd=False), {"trainer": {"iteration": 2}}
    for iteration in (1, 2):
        callback.on_training_step_batch_end(None, {}, {}, torch.zeros(()), iteration)
        callback.on_training_step_end(None, {}, {}, torch.zeros(()), iteration)
    callback.on_save_checkpoint(None, state)
    callback.on_load_checkpoint(None, state["trainer"])
    assert state == {"trainer": {"iteration": 2}}


@pytest.mark.parametrize("style", ["dict", "list", "string target"])
def test_every_run_with_the_kd_fields_gets_the_callback_once(style: str) -> None:
    def config(offline_kd: bool) -> SimpleNamespace:
        policy = vars(_policy(offline_kd=offline_kd))
        model = OmegaConf.create({"config": {"policy": policy}})
        callbacks = OmegaConf.create([] if style == "list" else {}, flags={"allow_objects": True})
        OmegaConf.set_struct(callbacks, True)  # as a composed config
        return SimpleNamespace(model=model, trainer=SimpleNamespace(callbacks=callbacks))

    for offline_kd in (False, True):
        cfg = config(offline_kd)
        if style == "string target":  # an experiment that lists it by its import path
            with open_dict(cfg.trainer.callbacks):
                cfg.trainer.callbacks["kd"] = {"_target_": f"{OfflineKDMetrics.__module__}.OfflineKDMetrics"}
        add_offline_kd_callback(cfg)
        add_offline_kd_callback(cfg)  # once
        entries = list(cfg.trainer.callbacks) if style == "list" else list(cfg.trainer.callbacks.values())
        assert len(entries) == 1
        assert entries[0]["_target_"] in (OfflineKDMetrics, f"{OfflineKDMetrics.__module__}.OfflineKDMetrics")
    no_kd_fields = SimpleNamespace(
        model=OmegaConf.create({"config": {"policy": {}}}), trainer=SimpleNamespace(callbacks=None)
    )
    add_offline_kd_callback(no_kd_fields)
    assert no_kd_fields.trainer.callbacks is None


def test_a_kd_loader_override_that_disagrees_with_the_policy_stops_the_run() -> None:
    """Review of tracked change (Rohit): ``dataloader_train.max_token_mismatch=-1`` replaced the interpolation of the policy
    field, so the reader dropped rows while the policy reported the recipe; the loss then trained CE only. The loader
    must take its settings from the policy; an off-recipe value goes through the policy field."""
    from cosmos_framework.datasets.reasoner.pack_plan_teacher import build_pack_plan_kd_dataloader

    def loader(**fields: object) -> Any:
        settings = {"offline_kd": True, "top_k": 64, "temperature": 1.0, "verify_tokens": True, "max_token_mismatch": 0}
        node = {"_target_": build_pack_plan_kd_dataloader, "plan_dir": "/plan", "pad_id": 0, **settings, **fields}
        return OmegaConf.create(node, flags={"allow_objects": True})

    policy = OmegaConf.create(vars(_policy(offline_kd=True)))
    check_kd_loader(loader(), policy)
    for field, value in (("max_token_mismatch", -1), ("top_k", 32), ("verify_tokens", False), ("temperature", 2.0)):
        with pytest.raises(ValueError, match=f"dataloader_train.{field}="):
            check_kd_loader(loader(**{field: value}), policy)
    off_recipe = OmegaConf.create(vars(_policy(kd_max_token_mismatch=-1, kd_off_recipe="test")))
    check_kd_loader(loader(max_token_mismatch=-1), off_recipe)  # through the policy: accepted
    minimal = OmegaConf.create({"_target_": build_pack_plan_kd_dataloader, "plan_dir": "/plan", "pad_id": 0,
                                "offline_kd": True}, flags={"allow_objects": True})  # fmt: skip
    with pytest.raises(ValueError, match="dataloader_train.top_k=64"):  # builder defaults count as set
        check_kd_loader(minimal, OmegaConf.create(vars(_policy(kd_top_k=32, kd_off_recipe="test"))))
    check_kd_loader(OmegaConf.create({"_target_": "some.other.loader", "top_k": 1}), policy)  # other loaders: no check
    composed = SimpleNamespace(  # Config.validate's call site
        model=OmegaConf.create({"config": {"policy": vars(_policy(offline_kd=True))}}),
        trainer=SimpleNamespace(callbacks=None),
        dataloader_train=loader(max_token_mismatch=-1),
    )
    with pytest.raises(ValueError, match="dataloader_train.max_token_mismatch=-1"):
        add_offline_kd_callback(composed)
