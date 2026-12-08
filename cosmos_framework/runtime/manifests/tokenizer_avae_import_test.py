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

"""Cold-import and annotation-mode regressions for the RF-021 AVAE receivers.

The shared ``runtime/manifests/tokenizer.py`` and ``checkpoint/tokenizer.py`` serve the
SD/Flux/TAEHV/DC-AE/Wan consumers and must not load the AVAE construction, generator, export facade,
checkpoint or audio model modules. The AVAE receivers keep the eager annotations of their AA sources
(``tokenizers/audio/avae.py`` and ``avae_utils/models.py`` do not postpone annotations).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SHADOW_ROOT = Path(__file__).resolve().parents[3]


def _fresh(code: str) -> object:
    """Run ``code`` in a fresh interpreter that sees only the shadow package; return its JSON output."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_SHADOW_ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=_SHADOW_ROOT, env=env
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "shared",
    [
        "cosmos_framework.runtime.manifests.tokenizer",
        "cosmos_framework.checkpoint.tokenizer",
    ],
)
def test_shared_tokenizer_modules_do_not_import_avae(shared: str) -> None:
    loaded = _fresh(
        "import json, sys\n"
        "before = set(sys.modules)\n"
        f"import {shared}\n"
        "print(json.dumps(sorted(set(sys.modules) - before)))\n"
    )
    assert isinstance(loaded, list)
    assert shared in loaded
    assert not [name for name in loaded if "avae" in name], shared
    assert not [
        name for name in loaded if name.startswith("cosmos_framework.model.tokenizer.audio")
    ], shared


def test_avae_receivers_keep_eager_source_annotations() -> None:
    observed = _fresh(
        "import json\n"
        "from cosmos_framework.checkpoint import tokenizer_avae as checkpoint\n"
        "from cosmos_framework.model.tokenizer.audio import adapters, codec\n"
        "from cosmos_framework.runtime.manifests import tokenizer_avae as runtime\n"
        "from cosmos_framework.runtime.manifests import tokenizer_avae_generator as generator\n"
        "from cosmos_framework.runtime.manifests import tokenizer_avae_utils as facade\n"
        "def kinds(function):\n"
        "    return sorted({type(value).__name__ for value in function.__annotations__.values()})\n"
        "modules = (checkpoint, adapters, codec, runtime, generator, facade)\n"
        "print(json.dumps({\n"
        "    'future': [hasattr(module, 'annotations') for module in modules],\n"
        "    'load_generator': kinds(generator.load_generator),\n"
        "    '_load_avae_model': kinds(runtime._load_avae_model),\n"
        "    'AVAEModel.__init__': kinds(runtime.AVAEModel.__init__),\n"
        "    'AVAEInterface.__init__': kinds(runtime.AVAEInterface.__init__),\n"
        "    'load_avae_checkpoint': kinds(checkpoint.load_avae_checkpoint),\n"
        "    'AVAECodec.encode': kinds(codec.AVAECodec.encode),\n"
        "    'AVAECodec.decode': kinds(codec.AVAECodec.decode),\n"
        "    'AVAEAdapter.encode': kinds(adapters.AVAEAdapter.encode),\n"
        "    'AVAEAdapter.get_latent_num_samples': kinds(adapters.AVAEAdapter.get_latent_num_samples),\n"
        "}))\n"
    )
    assert isinstance(observed, dict)
    assert observed.pop("future") == [False] * 6
    for name, kinds in observed.items():
        assert kinds and "str" not in kinds, (name, kinds)
