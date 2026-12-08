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
"""G2a: the declared narrowing of the route copy of export_model (no model construction) is refused with a message before any
output is written; the legacy defaults (streamed weights) and legacy's S3 inputs (``--download-reasoner-checkpoint``; an ``s3://``
DCP is not this check's concern, see ``export_model_execution_test.py``) pass; the import-time script initialization leaves an
already-initialized process (``imaginaire`` imported) alone."""

import os
import sys
import types
from pathlib import Path

import pytest

from cosmos_framework.tools.export import export_model
from cosmos_framework.tools.export.export_model import Args, _refuse_route_narrowings

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _args(tmp_path: Path, **overrides: object) -> Args:
    return Args(output_dir=tmp_path / "out", **overrides)


def test_the_legacy_defaults_pass(tmp_path: Path) -> None:
    _refuse_route_narrowings(_args(tmp_path))
    _refuse_route_narrowings(_args(tmp_path, config_only=True))


def test_the_reasoner_download_is_not_narrowed(tmp_path: Path) -> None:
    _refuse_route_narrowings(
        _args(tmp_path, download_reasoner_checkpoint=True, reasoner_checkpoint_cache_root=tmp_path / "cache")
    )


def test_stream_weights_off_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="streams weights only"):
        _refuse_route_narrowings(_args(tmp_path, stream_weights=False))


def test_an_initialized_process_imports_export_model_without_re_initializing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "imaginaire", types.ModuleType("imaginaire"))
    monkeypatch.setattr(
        export_model, "init_script", lambda **kwargs: pytest.fail("init_script re-run in an initialized process")
    )
    before = dict(os.environ)
    export_model._init_export_script()
    assert dict(os.environ) == before
