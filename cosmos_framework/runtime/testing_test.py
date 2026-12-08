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

from pathlib import Path

import huggingface_hub
import pynvml
import pytest

from cosmos_framework.runtime import device
from cosmos_framework.runtime.testing import RunIf, run_command

pytestmark = pytest.mark.L0


def test_run_if_skips_when_hf_model_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing Hugging Face snapshot must skip tests without accessing the network."""
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *_args: None)

    marker = RunIf(requires_hf_model="org/model")

    assert marker.mark.kwargs["condition"] is True
    assert marker.mark.kwargs["reason"] == "Requires: [HF models cached=org/model]"


def test_run_if_runs_when_hf_model_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached model config is sufficient to allow the dependent test to run."""
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *_args: str(Path("config.json")))

    marker = RunIf(requires_hf_model="org/model")

    assert marker.mark.kwargs["condition"] is False


def test_gpu_architecture_probe_does_not_shutdown_uninitialized_nvml(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU-only runner must treat an unavailable NVML library as an unsupported GPU."""

    def _raise_uninitialized() -> None:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_UNINITIALIZED)

    monkeypatch.setattr(device.pynvml, "nvmlInit", _raise_uninitialized)
    monkeypatch.setattr(
        device.pynvml,
        "nvmlShutdown",
        lambda: pytest.fail("nvmlShutdown must not run when nvmlInit failed"),
    )

    assert device.get_gpu_architecture() == "Other"


@pytest.mark.L0
@pytest.mark.CPU
def test_run_command_returns_the_completed_process_and_retries_failures() -> None:
    assert run_command("echo ok").stdout.strip() == "ok"
    failed = run_command("exit 3", max_retry_counter=2, is_raise=False)
    assert failed.returncode == 3
    with pytest.raises(RuntimeError, match="failed after 2 retries"):
        run_command("exit 3", max_retry_counter=2)
