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

"""Published inference artifact aliases, independent of training recipes."""

import json
from pathlib import Path

PUBLIC_MODELS = {
    name: f"nvidia/{name}"
    for name in (
        "Cosmos3-Nano",
        "Cosmos3-Nano-Transfer-Auto",
        "Cosmos3-Edge",
        "Cosmos3-Super",
        "Cosmos3-Super-Image2Video",
        "Cosmos3-Super-Text2Image",
        "Cosmos3-Super-Image2Video-4Step",
        "Cosmos3-Super-Text2Image-4Step",
    )
}


# The reasoner a model document names decides the published snapshot whose frozen components (``vae/``, tokenizers,
# ``vision_encoder/``, ``sound_tokenizer/``, preprocessor files) complete a flat export of that model. The public
# training recipes name the reasoner by its architecture (``Qwen/Qwen3-VL-8B-Instruct`` for Cosmos3-Nano); one
# published model exists per reasoner size.
_FLAT_EXPORT_BASES = {
    "Qwen/Qwen3-VL-2B-Instruct": PUBLIC_MODELS["Cosmos3-Edge"],
    "nvidia/Cosmos3-Edge": PUBLIC_MODELS["Cosmos3-Edge"],
    "Qwen/Qwen3-VL-8B-Instruct": PUBLIC_MODELS["Cosmos3-Nano"],
    "nvidia/Cosmos3-Nano-Reasoner": PUBLIC_MODELS["Cosmos3-Nano"],
    "Qwen/Qwen3-VL-32B-Instruct": PUBLIC_MODELS["Cosmos3-Super"],
}


def flat_export_base(export: Path) -> str | None:
    """The published snapshot that completes the flat export at ``export``, read from the reasoner its document names.

    ``export_model`` writes the trained model document as ``config.json["model"]``; its ``vlm_config.model_name`` is
    the reasoner the run was built on. None when the export has no document or names a reasoner without a published
    snapshot, in which case the caller has to name the base.
    """
    config_path = export / "config.json"
    if not config_path.is_file():
        return None
    document = json.loads(config_path.read_text()).get("model")
    if not isinstance(document, dict):
        return None
    vlm_config = (document.get("config") or {}).get("vlm_config") or {}
    return _FLAT_EXPORT_BASES.get(str(vlm_config.get("model_name")))


def resolve_public_model(source: str | Path) -> str | Path:
    """Resolve a public alias; existing paths and explicit Hub ids pass through unchanged."""
    if isinstance(source, Path) or Path(source).expanduser().exists():
        return source
    return PUBLIC_MODELS.get(source, source)
