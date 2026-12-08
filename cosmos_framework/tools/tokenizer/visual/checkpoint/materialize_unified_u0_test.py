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

from argparse import Namespace
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0]


@pytest.mark.parametrize(
    "container_identity",
    (
        "nvcr.io/example:latest",
        "sha256:x",
        "sha256:" + "a" * 63,
        "sha256:" + "a" * 65,
        "sha256:" + "g" * 64,
        "nvcr.io/example:tag-sha256:" + "a" * 64,
    ),
)
def test_materializer_requires_immutable_container_identity(container_identity: str) -> None:
    """Mutable, truncated, non-hexadecimal, and malformed OCI identities must fail."""
    from cosmos_framework.tools.tokenizer.visual.checkpoint.materialize_unified_u0 import materialize

    with pytest.raises(ValueError, match="sha256"):
        materialize(Namespace(container_identity=container_identity))


def test_materializer_rejects_repository_wide_tracked_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracked changes in imported dependencies invalidate clean-commit provenance."""
    from cosmos_framework.tools.tokenizer.visual.checkpoint import (
        materialize_unified_u0 as materializer,
    )

    def _fake_git_output(*args: str) -> str:
        assert args == ("status", "--porcelain", "--untracked-files=no")
        return " M imaginaire/model.py"

    monkeypatch.setattr(materializer, "_git_output", _fake_git_output)
    with pytest.raises(RuntimeError, match="repository-wide tracked modifications"):
        materializer._require_clean_repository_provenance()


def test_materializer_ignores_untracked_files_outside_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unrelated untracked local settings file must not contaminate Git provenance."""
    from cosmos_framework.tools.tokenizer.visual.checkpoint import (
        materialize_unified_u0 as materializer,
    )

    calls: list[tuple[str, ...]] = []

    def _fake_git_output(*args: str) -> str:
        calls.append(args)
        if args == ("rev-parse", "HEAD"):
            return "f" * 40
        return ""

    monkeypatch.setattr(materializer, "_git_output", _fake_git_output)
    commit = materializer._require_clean_repository_provenance()

    assert commit == "f" * 40
    assert calls == [
        ("status", "--porcelain", "--untracked-files=no"),
        (
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            *(
                str(
                    Path(materializer.__file__).resolve().parents[4].relative_to(materializer._TOKENIZER_REPO_ROOT)
                    / owner
                )
                for owner in (
                    "callbacks/tokenizer/uniae",
                    "checkpoint/tokenizer_uniae.py",
                    "checkpoint/uniae",
                    "compatibility/diffusers/uniae.py",
                    "compatibility/legacy/uniae_datasets.py",
                    "compatibility/legacy/uniae_models.py",
                    "configs/base/experiment/tokenizer/imaginaire_config.py",
                    "configs/base/experiment/tokenizer/imaginaire_config_test.py",
                    "configs/base/experiment/tokenizer/visual",
                    "data/tokenizer/visual",
                    "evaluation/tokenizer/model_runners_test.py",
                    "evaluation/tokenizer/visual",
                    "generation/autoregressive/tokenizer_text.py",
                    "generation/diffusion/noise.py",
                    "generation/diffusion/noise_test.py",
                    "inference/optimization/tokenizer/dense_runtime.py",
                    "inference/optimization/tokenizer/dense_runtime_test.py",
                    "inference/pipelines/tokenizer/__init__.py",
                    "inference/pipelines/tokenizer/text.py",
                    "inference/pipelines/tokenizer/visual.py",
                    "inference/pipelines/tokenizer/visual_test.py",
                    "inference/pipelines/tokenizer/visual_text_test.py",
                    "model/tokenizer/visual/dc_ae/dc_ae_v_test.py",
                    "model/tokenizer/visual/uniae",
                    "parallelism/strategies/activation_checkpointing.py",
                    "runtime/backends/precision.py",
                    "runtime/io/tokenizer/uniae_media.py",
                    "runtime/io/tokenizer/uniae_paths.py",
                    "runtime/io/tokenizer/uniae_paths_offline_test.py",
                    "runtime/io/tokenizer/uniae_paths_test.py",
                    "runtime/io/tokenizer_hf.py",
                    "runtime/io/tokenizer_hf_test.py",
                    "runtime/launch/tokenizer_defaults.py",
                    "runtime/launch/tokenizer_defaults_test.py",
                    "runtime/manifests/tokenizer_uniae.py",
                    "runtime/manifests/tokenizer_uniae_rms_norm_test.py",
                    "runtime/manifests/tokenizer_uniae_text.py",
                    "runtime/manifests/tokenizer_uniae_text_checkpoint_scope_gpu_test.py",
                    "runtime/manifests/tokenizer_uniae_text_test.py",
                    "runtime/manifests/tokenizer_visual_inference.py",
                    "scripts/training/tokenizer/visual",
                    "tools/tokenizer/visual",
                    "trainer/optimization/ema.py",
                    "trainer/optimization/tokenizer/uniae.py",
                    "trainer/optimization/tokenizer/uniae_batched_muon_with_aux_adamw.py",
                    "trainer/optimization/tokenizer/uniae_batched_muon_with_aux_adamw_test.py",
                    "trainer/optimization/tokenizer/uniae_dion2_with_aux_adamw.py",
                    "trainer/optimization/tokenizer/uniae_dion2_with_aux_adamw_test.py",
                    "trainer/optimization/tokenizer/uniae_ema_test.py",
                    "trainer/optimization/tokenizer/uniae_test.py",
                    "trainer/pipelines/tokenizer/visual",
                )
            ),
        ),
        ("rev-parse", "HEAD"),
    ]
