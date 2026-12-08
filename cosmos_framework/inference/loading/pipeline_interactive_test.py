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

"""The shared loader's composer selection (RF-032-4 T4 block 1 S3): a noncausal snapshot keeps the canonical composer; a causal one
reaches the Interactive leaf by name only (SPEC T-5, the D-T4-10 discovery pattern), and an installation without the leaf (the released
package) refuses with one message. Mock-only: the leaf itself is exercised by runtime/manifests/interactive/mot_inference_test.py."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cosmos_framework.inference.loading import pipeline as loading
from cosmos_framework.runtime.manifests.mot_inference import build_mot_executor_from_hf

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_noncausal_snapshots_keep_the_canonical_composer() -> None:
    assert loading._executor_builder(SimpleNamespace(video_temporal_causal=False)) is build_mot_executor_from_hf
    assert loading._executor_builder(SimpleNamespace()) is build_mot_executor_from_hf


def test_causal_snapshots_reach_the_interactive_leaf_by_name() -> None:
    leaf = SimpleNamespace(build_interactive_executor_from_hf=object())
    with patch.object(loading.importlib, "import_module", return_value=leaf) as import_module:
        builder = loading._executor_builder(SimpleNamespace(video_temporal_causal=True))
    import_module.assert_called_once_with(
        "cosmos_framework.runtime.manifests.interactive.mot_inference"
    )
    assert builder is leaf.build_interactive_executor_from_hf
    assert (
        loading.INTERACTIVE_INFERENCE_MANIFEST
        == "cosmos_framework.runtime.manifests.interactive.mot_inference"
    )


def test_a_causal_snapshot_without_the_leaf_is_refused_with_one_message() -> None:
    with (
        patch.object(loading.importlib, "import_module", side_effect=ModuleNotFoundError("no leaf")),
        pytest.raises(ValueError, match="Interactive inference manifest"),
    ):
        loading._executor_builder(SimpleNamespace(video_temporal_causal=True))
