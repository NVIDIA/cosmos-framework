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

"""Select resolved inference settings shipped with a published architecture."""

from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from cosmos_framework.contracts.inference import InferenceConfigView
from cosmos_framework.inference.config.document import (
    project_inference_config_document,
    read_config_document,
)

if TYPE_CHECKING:
    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot


def published_inference_config(snapshot: "DiffusersSnapshot") -> InferenceConfigView:
    """Project the embedded settings (or the packaged Edge document); use the published runtime defaults for omitted settings."""
    if "model" in snapshot.config:
        document = snapshot.config
    elif snapshot.config.get("model_type") == "cosmos3_edge":
        document = read_config_document(
            Path(str(files("cosmos_framework.configs").joinpath("model/Cosmos3-Edge.yaml")))
        )
    else:
        raise ValueError("The checkpoint must include resolved inference settings for its model family.")
    if document.get("format") is None:
        import torch

        document = dict(document)
        trainer = document.get("trainer", {})
        cudnn = trainer.get("cudnn", {}) if isinstance(trainer, Mapping) else {}
        benchmark = torch.backends.cudnn.benchmark
        # The released Bimanual runner enables benchmarking for the Wan first-frame encode.
        if "cosmos3_nano_sim_bimanual" in snapshot.config:
            benchmark = True
        for name, default in (("deterministic", torch.backends.cudnn.deterministic), ("benchmark", benchmark)):
            key = f"cudnn_{name}"
            if key not in document and not (isinstance(cudnn, Mapping) and name in cudnn):
                document[key] = default
    return project_inference_config_document(document)


# The original Wan interface's table for a tokenizer config whose ``encode_chunk_frames`` is absent (its default
# ``4`` is replaced by this mapping, tokenizers/wan2pt2_vae_4x16x16.py:1663-1668); ``encode_exact_durations``
# defaults to None there (:1644).
WAN_DEFAULT_ENCODE_CHUNK_FRAMES: dict[str, int] = {"256": 68, "480": 24, "720": 8}


def published_codec_policy(snapshot: "DiffusersSnapshot") -> tuple[Mapping[str, int] | int, list[int] | None]:
    """The Wan codec's temporal bucketing policy as the published settings resolve it.

    Same precedence as :func:`published_inference_config`: the snapshot root's embedded ``model.config.tokenizer``
    block, else the packaged Edge document; a block without the keys takes the original interface's defaults.
    Edge's root carries no model block, so a codec reading only the root ran its own 4-frame window there
    (RF-030 loading follow-up, 2026-10-23); the original ran the document's ``{256: 68, 480: 24}`` and
    ``[17, 61, 73]``.
    """
    config = published_inference_config(snapshot)["model"].get("config") or {}
    tokenizer = config.get("tokenizer") or {}
    encode_chunk_frames = tokenizer.get("encode_chunk_frames", dict(WAN_DEFAULT_ENCODE_CHUNK_FRAMES))
    return encode_chunk_frames, tokenizer.get("encode_exact_durations")


def published_codec_object_store(snapshot: "DiffusersSnapshot") -> tuple[str, str | None]:
    """The Wan tokenizer's object-store bucket and credential path as the published settings resolve them.

    Same source as :func:`published_codec_policy`; the values the original interface kept as ``bucket_name`` and
    ``object_store_credential_path_pretrained``, as published (Nano's credential is null) and ``""`` when the block
    omits them (tokenizers/wan2pt2_vae_4x16x16.py:1655-1656).
    """
    config = published_inference_config(snapshot)["model"].get("config") or {}
    tokenizer = config.get("tokenizer") or {}
    return tokenizer.get("bucket_name", ""), tokenizer.get("object_store_credential_path_pretrained", "")
