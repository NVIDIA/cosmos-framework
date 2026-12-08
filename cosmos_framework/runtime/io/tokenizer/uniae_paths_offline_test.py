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

import os
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_evaluate_setup_environment_sets_new_cache_and_fid_weights(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cosmos_framework.evaluation.tokenizer.visual import offline as evaluate
    from cosmos_framework.runtime.io.tokenizer import uniae_paths as paths

    user_root = tmp_path / "haotzhang"
    cache_root = user_root / "cosmos-framework-cache"
    shared_hf_cache = tmp_path / "shared" / "huggingface_cache"
    monkeypatch.setattr(paths, "SHARED_HF_CACHE", shared_hf_cache)
    fid_weights_path = cache_root / "hub" / "checkpoints" / evaluate.FID_WEIGHTS_FILENAME
    fid_weights_path.parent.mkdir(parents=True)
    fid_weights_path.write_bytes(b"fid-weights")

    monkeypatch.setenv("TOKENIZER_USER_ROOT", str(user_root))
    monkeypatch.delenv("IMAGINAIRE_CACHE_DIR", raising=False)
    monkeypatch.delenv("TOKENIZER_HF_CACHE_DIR", raising=False)
    monkeypatch.delenv("TOKENIZER_HF_CACHE_ROOT", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_CACHE", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.delenv("TOKENIZER_FID_WEIGHTS_PATH", raising=False)
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str((cache_root / "hub").resolve()))

    evaluate.setup_environment("haotzhang")

    # HF cache points at the team-shared default; TORCH_HOME/FID stay on the per-user cache root.
    assert os.environ["TOKENIZER_HF_CACHE_DIR"] == str(shared_hf_cache)
    assert os.environ["HF_HOME"] == str(shared_hf_cache)
    assert os.environ["TORCH_HOME"] == str(cache_root.resolve())
    assert os.environ["TOKENIZER_FID_WEIGHTS_PATH"] == str(fid_weights_path.resolve())
