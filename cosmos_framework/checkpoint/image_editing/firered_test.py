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

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_checkpoint_failure_is_not_published(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.parallelism import context as distributed  # noqa: I001
    from cosmos_framework.runtime.io import easy_io
    from cosmos_framework.checkpoint.image_editing.firered import FireRedLoRACheckpointer

    writer = FireRedLoRACheckpointer.__new__(FireRedLoRACheckpointer)
    writer.callbacks = Mock()
    writer.save_s3_backend_key = None
    writer.generate_save_state_dict = Mock(return_value={})
    writer._map_state_dict_path_during_save = Mock(
        return_value={"model": SimpleNamespace(state_dict={}, save_path="unused")}
    )
    writer._write_latest_checkpoint_file = Mock()
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(easy_io, "dump", Mock(side_effect=IOError("upload failed")))
    with pytest.raises(RuntimeError, match="upload failed"):
        writer.save(None, None, None, None, 500)
    writer._write_latest_checkpoint_file.assert_not_called()


def test_truncated_cache_receipt_is_replaced_atomically(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.checkpoint.image_editing import firered_assets

    uri = "gs://fire-red-test/model"
    digest = "pinned"
    inventory = dict(
        uri=uri,
        digest=digest,
        bucket="fire-red-test",
        prefix="model/",
        files=[dict(name="weight.bin", size=3, etag="test-etag")],
    )
    client = Mock()
    client.get_object.side_effect = lambda **_: {"Body": io.BytesIO(b"abc")}
    monkeypatch.setattr(firered_assets, "checkpoint_inventory", lambda *_: inventory)
    monkeypatch.setattr(firered_assets, "storage_client", lambda *args, **kwargs: client)

    # CI puts pytest's temporary directory and TMPDIR on Lustre. The cache requires node-local storage.
    with TemporaryDirectory(prefix="firered-cache-", dir="/tmp") as cache_root:
        destination = Path(cache_root).resolve() / digest
        destination.mkdir()
        receipt = destination / "mirror_receipt.json"
        truncated = '{"files": ['
        receipt.write_text(truncated)

        replace = Path.replace
        receipt_swaps: list[Path] = []

        def check_replacement(source: Path, target: Path) -> Path:
            if target == receipt:
                assert source.parent == receipt.parent
                assert receipt.read_text() == truncated
                assert json.loads(source.read_text()) == inventory
                receipt_swaps.append(source)
            return replace(source, target)

        monkeypatch.setattr(Path, "replace", check_replacement)
        assert firered_assets.stage_checkpoint(uri, "unused", cache_root, workers=1) == (destination, digest)
        assert (destination / "weight.bin").read_bytes() == b"abc"
        assert json.loads(receipt.read_text()) == inventory
        assert firered_assets.stage_checkpoint(uri, "unused", cache_root, workers=1) == (destination, digest)
        assert len(receipt_swaps) == 1
        client.get_object.assert_called_once_with(Bucket="fire-red-test", Key="model/weight.bin", IfMatch="test-etag")


@pytest.mark.parametrize(
    ("iteration", "step_optimizer"),
    [
        pytest.param(0, False, id="unstepped"),
        pytest.param(1, True, id="zero_moments"),
        pytest.param(1, False, id="missing_moments"),
    ],
)
def test_full_resume_adamw_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iteration: int, step_optimizer: bool
) -> None:
    import torch

    from cosmos_framework.checkpoint.image_editing.firered_full_resume import (
        FireRedFullResumeCheckpointer,
    )
    from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig
    from cosmos_framework.contracts.state import ModelStatePort

    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = CheckpointConfig()
    job_config = JobConfig(name="firered-adamw-resume")
    checkpointer = FireRedFullResumeCheckpointer(config, job_config)
    model = torch.nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    if step_optimizer:
        model.weight.grad = torch.zeros_like(model.weight)  # [2,2]
        optimizer.step()
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    # The single-process DCP model wrapper uses only the standard module state API.
    checkpointer.save(cast(ModelStatePort, model), optimizer, scheduler, scaler, iteration=iteration)

    checkpointer = FireRedFullResumeCheckpointer(config, job_config)
    restored = torch.nn.Linear(2, 2, bias=False)
    resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.01)
    resumed_scheduler = torch.optim.lr_scheduler.ConstantLR(resumed_optimizer)
    if iteration > 0 and not step_optimizer:
        with pytest.raises(ValueError, match="Empty AdamW state requires an iteration-0 checkpoint"):
            checkpointer.load(cast(ModelStatePort, restored), resumed_optimizer, resumed_scheduler, scaler)
        return

    assert checkpointer.load(cast(ModelStatePort, restored), resumed_optimizer, resumed_scheduler, scaler) == iteration
    assert resumed_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    torch.testing.assert_close(restored.weight, model.weight, rtol=0, atol=0)
    if step_optimizer:
        state = resumed_optimizer.state[restored.weight]
        assert state["step"].item() == 1
        assert state["exp_avg"].count_nonzero().item() == 0
        assert state["exp_avg_sq"].count_nonzero().item() == 0
    else:
        assert not resumed_optimizer.state
