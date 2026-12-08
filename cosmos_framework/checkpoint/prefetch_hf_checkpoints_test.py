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

import itertools

import pytest

from cosmos_framework.checkpoint import prefetch_hf_checkpoints
from cosmos_framework.checkpoint.loading import CheckpointDirHf, CheckpointHf

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_prefetch_reports_all_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoints = [
        CheckpointDirHf(repository="example/first", revision="first-revision"),
        CheckpointDirHf(repository="example/second", revision="second-revision"),
    ]

    def fail_download(checkpoint: CheckpointHf) -> str:
        raise RuntimeError(f"{checkpoint.repository} failed")

    monkeypatch.setattr(prefetch_hf_checkpoints, "_download", fail_download)
    with pytest.raises(RuntimeError) as error:
        prefetch_hf_checkpoints._prefetch(checkpoints)

    assert "Failed to prefetch 2 Hugging Face checkpoints" in str(error.value)
    for checkpoint in checkpoints:
        assert checkpoint.repository in str(error.value)


def test_main_downloads_every_registry_entry_once(monkeypatch: pytest.MonkeyPatch) -> None:
    downloaded: list[CheckpointHf] = []
    monkeypatch.setattr(prefetch_hf_checkpoints, "_download", lambda checkpoint: downloaded.append(checkpoint) or "")

    prefetch_hf_checkpoints.main()

    from cosmos_framework.checkpoint.loading import _CHECKPOINTS as registered
    from cosmos_framework.checkpoint.registrations import CHECKPOINTS, DATASETS
    from cosmos_framework.inference.preprocessing.omni_requests import _CHECKPOINTS as released

    def key(checkpoint: CheckpointHf) -> tuple[str, str]:
        return type(checkpoint).__name__, checkpoint.model_dump_json(exclude={"metadata"})

    keys = [key(checkpoint) for checkpoint in downloaded]
    assert len(keys) == len(set(keys))
    registries = (released, CHECKPOINTS, DATASETS, registered)
    assert all(registries)
    expected = {key(config.hf) for config in itertools.chain.from_iterable(r.values() for r in registries)}
    assert expected < set(keys)
    assert {checkpoint.repository for checkpoint in downloaded if key(checkpoint) not in expected} == {
        "meta-llama/Llama-Guard-3-8B",
        "Qwen/Qwen3Guard-Gen-0.6B",
        "google/siglip-so400m-patch14-384",
    }
