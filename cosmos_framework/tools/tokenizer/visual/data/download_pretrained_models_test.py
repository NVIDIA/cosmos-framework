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

from pathlib import Path

import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_semantic_snapshot_prefetch_downloads_only_pinned_required_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Launcher prefetch must avoid instantiating the full SigLIP2 model in the parent process."""
    import huggingface_hub  # noqa: I001

    from cosmos_framework.evaluation.tokenizer.visual.protocol import SEMANTIC_SIGLIP2_REQUIRED_FILES
    from cosmos_framework.tools.tokenizer.visual.data.download_pretrained_models import (
        download_model_snapshot,
    )

    observed: dict[str, object] = {}

    def fake_snapshot_download(**kwargs: object) -> str:
        observed.update(kwargs)
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    assert download_model_snapshot("example/test", str(tmp_path), "a" * 40, SEMANTIC_SIGLIP2_REQUIRED_FILES)
    assert observed == {
        "repo_id": "example/test",
        "cache_dir": str(tmp_path),
        "revision": "a" * 40,
        "allow_patterns": list(SEMANTIC_SIGLIP2_REQUIRED_FILES),
    }


def test_download_pretrained_models_default_cache_dir_ignores_legacy_hf_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cosmos_framework.tools.tokenizer.visual.data import download_pretrained_models  # noqa: I001
    from cosmos_framework.runtime.io.tokenizer.uniae_paths import SHARED_HF_CACHE

    user_root = tmp_path / "haotzhang"
    monkeypatch.setenv("TOKENIZER_USER_ROOT", str(user_root))
    monkeypatch.delenv("IMAGINAIRE_CACHE_DIR", raising=False)
    monkeypatch.delenv("TOKENIZER_HF_CACHE_DIR", raising=False)
    monkeypatch.delenv("TOKENIZER_HF_CACHE_ROOT", raising=False)
    monkeypatch.setenv("HF_HOME", "/nfs/dir/dir_cosmos_base/users/haotzhang/cosmos-framework-cache/huggingface")

    cache_dir = download_pretrained_models.get_default_cache_dir()

    assert cache_dir == str(SHARED_HF_CACHE)
