# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The shared loader's composer selection (RF-032-4 T4 block 1 S3): a noncausal snapshot keeps the canonical composer; a causal one
reaches the Interactive leaf by name only (SPEC T-5, the D-T4-10 discovery pattern), and an installation without the leaf (the released
package) refuses with one message. Mock-only: the leaf itself is exercised by runtime/manifests/interactive/mot_inference_test.py."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from cosmos_framework.inference.loading import pipeline as loading
from cosmos_framework.runtime.manifests.mot_inference import build_mot_executor_from_hf

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_noncausal_snapshots_keep_the_canonical_composer() -> None:
    assert loading._executor_builder(SimpleNamespace(video_temporal_causal=False)) is build_mot_executor_from_hf
    assert loading._executor_builder(SimpleNamespace()) is build_mot_executor_from_hf


def test_causal_snapshots_reach_the_interactive_leaf_by_name() -> None:
    leaf = SimpleNamespace(build_interactive_executor_from_hf=Mock())
    with patch.object(loading.importlib, "import_module", return_value=leaf) as import_module:
        builder = loading._executor_builder(SimpleNamespace(video_temporal_causal=True), device="cuda:1")
    import_module.assert_called_once_with(
        "cosmos_framework.runtime.manifests.interactive.mot_inference"
    )
    builder()
    leaf.build_interactive_executor_from_hf.assert_called_once_with(device="cuda:1")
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
