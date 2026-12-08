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

"""Public artifact selection must not evaluate training configuration targets."""

import json
from pathlib import Path

import pytest

from cosmos_framework.inference.loading.catalog import (
    PUBLIC_MODELS,
    flat_export_base,
    resolve_public_model,
)

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


@pytest.mark.parametrize("name", tuple(PUBLIC_MODELS))
def test_public_alias_selects_its_published_repository(name: str) -> None:
    assert resolve_public_model(name) == "nvidia/" + name


def test_local_directory_named_like_a_model_has_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Cosmos3-Nano").mkdir()
    assert resolve_public_model("Cosmos3-Nano") == "Cosmos3-Nano"
    assert resolve_public_model(Path("Cosmos3-Edge")) == Path("Cosmos3-Edge")


def test_explicit_hub_ids_and_unknown_paths_are_not_rewritten() -> None:
    assert resolve_public_model("organization/private-publication") == "organization/private-publication"
    assert resolve_public_model("./Cosmos3-Nano") == "./Cosmos3-Nano"


@pytest.mark.parametrize(
    ("reasoner", "published"),
    [
        ("nvidia/Cosmos3-Nano-Reasoner", "nvidia/Cosmos3-Nano"),
        ("Qwen/Qwen3-VL-8B-Instruct", "nvidia/Cosmos3-Nano"),
        ("Qwen/Qwen3-VL-32B-Instruct", "nvidia/Cosmos3-Super"),
        ("Qwen/Qwen3-VL-2B-Instruct", "nvidia/Cosmos3-Edge"),
        ("nvidia/Cosmos3-Edge", "nvidia/Cosmos3-Edge"),
    ],
)
def test_flat_export_is_completed_from_the_snapshot_of_the_reasoner_its_document_names(
    tmp_path: Path, reasoner: str, published: str
) -> None:
    document = {"model": {"config": {"vlm_config": {"model_name": reasoner}}}}
    (tmp_path / "config.json").write_text(json.dumps(document))

    assert flat_export_base(tmp_path) == published


@pytest.mark.parametrize(
    "root_config",
    [
        None,
        {},
        {"model": None},
        {"model": {"config": {"vlm_config": None}}},
        {"model": {"config": {"vlm_config": {"model_name": "Qwen/Qwen3-VL-4B-Instruct"}}}},
    ],
)
def test_flat_export_without_a_published_reasoner_has_no_base(tmp_path: Path, root_config: dict | None) -> None:
    if root_config is not None:
        (tmp_path / "config.json").write_text(json.dumps(root_config))

    assert flat_export_base(tmp_path) is None
