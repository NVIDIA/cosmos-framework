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

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy import sample, train
from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.testing import write_cache

TINY = ["--width", "32", "--depth", "1", "--heads", "2", "--num-workers", "0", "--no-compile"]
DIST_ENV = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")


@pytest.fixture(autouse=True)
def _single_process_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """``train.main`` runs distributed whenever ``RANK`` is set; tests must not inherit the CI job's launcher env."""
    for name in DIST_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.L0
@pytest.mark.CPU
def test_train_then_sample_end_to_end(tmp_path: Path) -> None:
    cache = write_cache(tmp_path / "cache", ["train", "train", "test"], scans=16, shape=(4, 8, 8))
    run = tmp_path / "run"
    train.main(
        [
            "--cache",
            str(cache),
            "--out",
            str(run),
            "--steps",
            "4",
            "--eval-every",
            "2",
            "--global-batch",
            "2",
            "--warmup",
            "2",
            "--eval-windows-per-clip",
            "2",
            *TINY,
        ]
    )
    config = json.loads((run / "config.json").read_text())
    assert config["tokens_per_sample"] == 12 * 16 and config["train_windows"] == 2 * 5
    log = [json.loads(line) for line in (run / "train-log.jsonl").read_text().splitlines()]
    assert log[0]["step"] == 1 and all(np.isfinite(row["loss"]) for row in log)
    val = json.loads((run / "val-4.json").read_text())
    assert val["windows"] == 2 and set(val["loss_by_t"]) == {f"{t:g}" for t in train.VAL_TIMES}
    assert (run / "ema_2.pt").is_file() and (run / "ema_4.pt").is_file() and (run / "DONE").read_text() == "4\n"
    with pytest.raises(FileExistsError):
        train.main(["--cache", str(cache), "--out", str(run), "--steps", "2", "--eval-every", "2", *TINY])
    # resume continues from last.pt (step 4) to step 6
    train.main(
        [
            "--cache",
            str(cache),
            "--out",
            str(run),
            "--resume",
            "--steps",
            "6",
            "--eval-every",
            "2",
            "--global-batch",
            "2",
            "--warmup",
            "2",
            "--eval-windows-per-clip",
            "2",
            *TINY,
        ]
    )
    assert (run / "ema_6.pt").is_file() and (run / "DONE").read_text() == "6\n"

    out = tmp_path / "samples"
    sample.main(
        [
            "--cache",
            str(cache),
            "--checkpoint",
            str(run / "ema_6.pt"),
            "--out",
            str(out),
            "--per-clip",
            "2",
            "--samples",
            "2",
            "--uncond",
            "1",
            "--steps",
            "3",
        ]
    )
    index = json.loads((out / "index.json").read_text())
    assert len(index["windows"]) == 2 and index["checkpoint_step"] == 6
    generated = np.load(out / "windows" / "0.npy")
    assert generated.shape == (2, 4, 8, 8, 8) and generated.dtype == np.float16 and np.isfinite(generated).all()
    assert not np.array_equal(generated[0], generated[1])  # distinct noise per sample
    assert np.load(out / "uncond" / "0.npy").shape == (4, 12, 8, 8)
    # deterministic given (seed, clip, start, sample)
    again = tmp_path / "samples-again"
    sample.main(
        [
            "--cache",
            str(cache),
            "--checkpoint",
            str(run / "ema_6.pt"),
            "--out",
            str(again),
            "--per-clip",
            "2",
            "--samples",
            "2",
            "--uncond",
            "0",
            "--steps",
            "3",
        ]
    )
    assert np.array_equal(np.load(again / "windows" / "1.npy"), np.load(out / "windows" / "1.npy"))
    torch.manual_seed(0)


@pytest.mark.L0
@pytest.mark.CPU
def test_infill_train_then_sample(tmp_path: Path) -> None:
    cache = write_cache(tmp_path / "cache", ["train", "train", "test"], scans=16, shape=(4, 8, 8))
    run = tmp_path / "run"
    common = ["--cache", str(cache), "--window", "9", "--task", "infill"]
    train.main(
        [
            *common,
            "--out",
            str(run),
            "--steps",
            "4",
            "--eval-every",
            "2",
            "--global-batch",
            "4",
            "--warmup",
            "2",
            "--eval-windows-per-clip",
            "2",
            *TINY,
        ]
    )
    assert json.loads((run / "val-4.json").read_text())["windows"] == 2
    masks = train.infill_masks(256, 9, train.parse_args([*common, "--out", "x"]), torch.Generator().manual_seed(0))
    n_known = masks.sum(1)
    assert ((n_known >= 1) | (n_known == 0)).all() and (n_known < 9).all()
    assert (masks == train.alternate_mask(9)).all(1).float().mean() > 0.5 and (n_known == 0).any()
    out = tmp_path / "samples"
    sample.main(
        [
            *common[:2],
            "--window",
            "9",
            "--task",
            "infill",
            "--checkpoint",
            str(run / "ema_4.pt"),
            "--out",
            str(out),
            "--per-clip",
            "2",
            "--samples",
            "2",
            "--uncond",
            "1",
            "--steps",
            "2",
        ]
    )
    index = json.loads((out / "index.json").read_text())
    assert index["task"] == "infill" and index["generated_frames"] == [1, 3, 5, 7]
    assert np.load(out / "windows" / "0.npy").shape == (2, 4, 4, 8, 8)


@pytest.mark.L0
@pytest.mark.CPU
def test_mapgen_train_then_sample(tmp_path: Path) -> None:
    import shutil

    cache = write_cache(tmp_path / "cache", ["train", "train", "test"], scans=16, shape=(4, 8, 8))
    ctrl = write_cache(tmp_path / "ctrl", ["train", "train", "test"], scans=16, shape=(4, 8, 8), seed=7)
    shutil.copytree(ctrl / "latents", cache / "map")
    run = tmp_path / "run"
    common = ["--cache", str(cache), "--window", "9", "--task", "mapgen"]
    train.main(
        [
            *common,
            "--out",
            str(run),
            "--steps",
            "4",
            "--eval-every",
            "2",
            "--global-batch",
            "4",
            "--warmup",
            "2",
            "--eval-windows-per-clip",
            "2",
            *TINY,
        ]
    )
    config = json.loads((run / "config.json").read_text())
    assert config["model"]["cond_channels"] == 4 and json.loads((run / "val-4.json").read_text())["windows"] == 2
    out = tmp_path / "samples"
    sample.main(
        [
            *common,
            "--checkpoint",
            str(run / "ema_4.pt"),
            "--out",
            str(out),
            "--per-clip",
            "2",
            "--samples",
            "1",
            "--steps",
            "2",
        ]
    )
    index = json.loads((out / "index.json").read_text())
    assert index["task"] == "mapgen" and index["generated_frames"] == list(range(9))
    # the default unconditional draws run with the dropped (zero) control
    assert index["uncond"] == 64 and len(list((out / "uncond").glob("*.npy"))) == 64
    assert np.isfinite(np.load(out / "uncond" / "0.npy")).all()
    assert np.load(out / "windows" / "0.npy").shape == (1, 4, 9, 8, 8)
    # the control changes the output (the model reads it); without --task mapgen the model refuses a control
    from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.model import TinyDiTConfig, TinyRadarDiT

    m = TinyRadarDiT(TinyDiTConfig(latent_channels=4, width=32, depth=1, heads=2, cond_channels=4))
    torch.nn.init.normal_(m.head.weight)
    x, c = torch.randn(1, 4, 3, 8, 8), torch.randn(1, 4, 3, 8, 8)
    t = torch.full((1, 3), 0.5)
    assert not torch.allclose(m(x, t, c), m(x, t, torch.zeros_like(c)))
    with pytest.raises(ValueError):
        TinyRadarDiT(TinyDiTConfig(latent_channels=4, width=32, depth=1, heads=2))(x, t, c)


def _train_args(cache: Path, run: Path, *extra: str) -> list[str]:
    return [
        "--cache",
        str(cache),
        "--out",
        str(run),
        "--steps",
        "6",
        "--eval-every",
        "2",
        "--global-batch",
        "4",
        "--warmup",
        "2",
        "--eval-windows-per-clip",
        "2",
        *TINY,
        *extra,
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_resume_after_preemption_matches_an_uninterrupted_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preempted after the step-4 checkpoint and resumed, the run ends bitwise where an uninterrupted one does:
    same data position (10 windows / batch 4 = 2 batches per epoch, so step 4 starts epoch 2) and the same
    noise / mask draws."""
    cache = write_cache(tmp_path / "cache", ["train", "train", "test"], scans=16, shape=(4, 8, 8))
    whole = tmp_path / "whole"
    train.main(_train_args(cache, whole))

    preempted = tmp_path / "preempted"
    real_update_ema = train.update_ema
    calls = {"n": 0}

    def preempt_after_step_4(*args: object, **kwargs: object) -> None:
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt("preempted")
        real_update_ema(*args, **kwargs)

    monkeypatch.setattr(train, "update_ema", preempt_after_step_4)
    with pytest.raises(KeyboardInterrupt):
        train.main(_train_args(cache, preempted))
    monkeypatch.setattr(train, "update_ema", real_update_ema)
    assert torch.load(preempted / "last.pt", weights_only=True)["step"] == 4
    train.main(_train_args(cache, preempted, "--resume"))

    a = torch.load(whole / "last.pt", weights_only=True)
    b = torch.load(preempted / "last.pt", weights_only=True)
    assert a["step"] == b["step"] == 6
    for key in ("model", "ema"):
        for name, tensor in a[key].items():
            assert torch.equal(tensor, b[key][name]), (key, name)
    assert all(torch.equal(x, y) for x, y in zip(a["rng"], b["rng"], strict=True))

    # a checkpoint written under other settings is refused rather than silently continued
    with pytest.raises(ValueError, match="same settings"):
        train.main([*_train_args(cache, preempted, "--resume"), "--seed", "1"])
    for changed in (["--prefix", "3"], ["--shift", "3.0"], ["--ema", "0.99"], ["--heads", "4"]):
        with pytest.raises(ValueError, match="same settings"):
            train.main([*_train_args(cache, preempted, "--resume"), *changed])
    # another latent cache with the same number of windows (here: another tokenizer candidate)
    other = write_cache(tmp_path / "other", ["train", "train", "test"], scans=16, shape=(4, 8, 8))
    manifest = json.loads((other / "manifest.json").read_text())
    (other / "manifest.json").write_text(json.dumps(manifest | {"candidate": {"name": "other"}}))
    with pytest.raises(ValueError, match="same settings"):
        train.main(_train_args(other, preempted, "--resume"))


@pytest.mark.L0
@pytest.mark.CPU
def test_too_few_windows_for_one_batch_is_an_error(tmp_path: Path) -> None:
    """10 train windows and a global batch of 64 (the default) give no full batch: refuse instead of looping."""
    cache = write_cache(tmp_path / "cache", ["train", "train", "test"], scans=16, shape=(4, 8, 8))
    with pytest.raises(ValueError, match="no full batch"):
        train.main(["--cache", str(cache), "--out", str(tmp_path / "run"), "--steps", "2", "--eval-every", "2", *TINY])


@pytest.mark.L0
@pytest.mark.CPU
def test_distributed_run_without_a_gpu_uses_gloo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: with ``RANK`` set the run always initialised NCCL, which fails on a machine without a GPU."""
    import socket

    import torch.distributed as dist

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    backends = []
    real_init = dist.init_process_group

    def recording_init(backend: str, *args: object, **kwargs: object) -> None:
        backends.append(backend)
        real_init(backend, *args, **kwargs)

    monkeypatch.setattr(dist, "init_process_group", recording_init)
    cache = write_cache(tmp_path / "cache", ["train", "train", "test"], scans=16, shape=(4, 8, 8))
    run = tmp_path / "run"
    train.main(_train_args(cache, run))
    assert backends == ["gloo"] and not dist.is_initialized()  # destroyed at the end of the run
    assert torch.load(run / "last.pt", weights_only=True)["step"] == 6 and (run / "DONE").read_text() == "6\n"
