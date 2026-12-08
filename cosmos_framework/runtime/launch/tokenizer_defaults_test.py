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

import pytest

from cosmos_framework.runtime.launch.tokenizer_defaults import get_tokenizer_wandb_project

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("config_project", "expected_project"),
    [
        ("uniae", "cosmos3_tokenizer"),
        ("cosmos3_vfm", "cosmos3_generator"),
        ("cosmos3_tokenizer", "cosmos3_tokenizer"),
    ],
)
def test_tokenizer_wandb_project_resolves_to_approved_destination(
    monkeypatch: pytest.MonkeyPatch,
    config_project: str,
    expected_project: str,
) -> None:
    monkeypatch.delenv("TOKENIZER_WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)

    assert get_tokenizer_wandb_project(config_project) == expected_project


def test_tokenizer_wandb_project_preserves_runtime_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOKENIZER_WANDB_PROJECT", "cosmos3_adaln")

    assert get_tokenizer_wandb_project("uniae") == "cosmos3_adaln"


def test_tokenizer_wandb_project_preserves_existing_runtime_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TOKENIZER_WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)

    assert get_tokenizer_wandb_project("cosmos3_experiments") == "cosmos3_experiments"
