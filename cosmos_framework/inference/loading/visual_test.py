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

"""Which publications carry the reasoner's visual tower, and the multimodal processor loaded from their own files."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.data.reasoner.processors import factory
from cosmos_framework.data.sequence_packing.common import modality
from cosmos_framework.inference.loading import visual

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_TOWER = {"visual.patch_embed.proj.weight": "vision_encoder/model.safetensors"}
_TRANSFORMER = {"proj_in.weight": "transformer/diffusion_pytorch_model.safetensors"}


def _snapshot(root: Path, model_type: str, weight_map: dict[str, str]) -> DiffusersSnapshot:
    return DiffusersSnapshot(root, {}, {"model_type": model_type}, {}, weight_map)


@pytest.mark.parametrize(
    ("model_type", "weight_map", "expected"),
    [
        ("qwen3_vl_text", {**_TRANSFORMER, **_TOWER}, True),  # Cosmos3-Nano / Cosmos3-Super
        ("qwen3_vl", {**_TRANSFORMER, **_TOWER}, True),
        ("qwen3_vl_text", _TRANSFORMER, False),  # a Qwen3-VL publication without the tower's shards
        ("cosmos3_edge_text", {**_TRANSFORMER, **_TOWER}, False),  # Edge never conditioned its reasoner on a medium
        ("nemotron_3_dense_vl_text", _TRANSFORMER, False),
    ],
)
def test_only_a_qwen3_vl_publication_with_vision_encoder_shards_bundles_the_tower(
    tmp_path: Path, model_type: str, weight_map: dict[str, str], expected: bool
) -> None:
    assert visual.bundles_visual_tower(_snapshot(tmp_path, model_type, weight_map)) is expected


def test_processor_is_built_from_the_snapshot_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[Any] = []
    processor = SimpleNamespace(tokenizer=object())
    special: list[Any] = []
    monkeypatch.setattr(factory, "build_processor", lambda source: built.append(source) or processor)
    monkeypatch.setattr(modality, "add_special_tokens", lambda tokenizer: special.append(tokenizer))
    snapshot = _snapshot(tmp_path, "qwen3_vl_text", {**_TRANSFORMER, **_TOWER})
    assert visual.load_snapshot_vlm_processor(snapshot) is processor
    assert built == [str(tmp_path)]
    # The original's set_up_tokenizers: the processor's tokenizer carries the pipeline's vision special tokens.
    assert special == [processor.tokenizer]


@pytest.mark.parametrize(
    ("model_type", "weight_map"),
    [("qwen3_vl_text", _TRANSFORMER), ("cosmos3_edge_text", {**_TRANSFORMER, **_TOWER})],
)
def test_processor_is_refused_for_a_publication_without_the_tower(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_type: str, weight_map: dict[str, str]
) -> None:
    monkeypatch.setattr(factory, "build_processor", lambda source: pytest.fail("no processor may be built"))
    with pytest.raises(ValueError) as refused:
        visual.load_snapshot_vlm_processor(_snapshot(tmp_path, model_type, weight_map))
    assert str(refused.value) == (
        "The reasoner's visual tower requires a Qwen3-VL publication that bundles vision_encoder/ "
        f"(Cosmos3-Nano, Cosmos3-Super); '{tmp_path}' has none."
    )
