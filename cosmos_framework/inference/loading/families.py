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

"""Inference-owned selection of published tokenizers and native processors."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from cosmos_framework.runtime.manifests.mot_hf import published_model_family

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def tokenize_snapshot_caption(
    caption: str,
    tokenizer: PreTrainedTokenizerBase,
    is_video: bool = False,
    use_system_prompt: bool = False,
    system_prompt: str | None = None,
    *,
    family: Literal["qwen3_vl", "nemotron"],
) -> list[int]:
    """Apply the snapshot's own chat template; both published families accept text content as is."""
    from cosmos_framework.data.reasoner.processors.qwen3_vl import tokenize_caption

    return tokenize_caption(caption, tokenizer, is_video, use_system_prompt, system_prompt)


@dataclass(frozen=True)
class SnapshotProcessor:
    """Locally resolved text tokenizer and optional multimodal processor."""

    tokenizer: PreTrainedTokenizerBase
    processor: Any | None
    family: Literal["qwen3_vl", "nemotron"]

    def tokenize_caption(
        self,
        caption: str,
        is_video: bool = False,
        use_system_prompt: bool = False,
        system_prompt: str | None = None,
    ) -> list[int]:
        return tokenize_snapshot_caption(
            caption, self.tokenizer, is_video, use_system_prompt, system_prompt, family=self.family
        )


def load_snapshot_processor(
    path: str | Path,
    source_config: Mapping[str, Any],
    architecture: Mapping[str, Any],
    *,
    include_visual: bool = False,
    local_files_only: bool = True,
) -> SnapshotProcessor:
    """Load a resolved local snapshot's text tokenizer, plus its native processor when ``include_visual``."""
    family = published_model_family(source_config, architecture)
    path = Path(path)
    if include_visual:
        if family == "nemotron":
            from cosmos_framework.data.reasoner.processors.cosmos3_edge_processing import (
                build_cosmos3_edge_processor,
            )

            processor = build_cosmos3_edge_processor(str(path))
        else:
            from transformers import Qwen3VLProcessor

            processor = Qwen3VLProcessor.from_pretrained(
                path, local_files_only=local_files_only, trust_remote_code=False
            )
        return SnapshotProcessor(processor.tokenizer, processor, family)
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tokenizer_path = path / "text_tokenizer"
    if not tokenizer_path.is_dir():
        tokenizer_path = path
    tokenizer_class = AutoTokenizer
    tokenizer_config = tokenizer_path / "tokenizer_config.json"
    if tokenizer_config.is_file():
        metadata = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        if metadata.get("tokenizer_class") == "TokenizersBackend":
            tokenizer_class = PreTrainedTokenizerFast
    tokenizer = tokenizer_class.from_pretrained(
        tokenizer_path, local_files_only=local_files_only, trust_remote_code=False
    )
    return SnapshotProcessor(tokenizer, None, family)
