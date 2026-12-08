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

"""Shared VLM value schemas, without presets, registries or model imports."""

from typing import Any

import attrs


@attrs.define(slots=False)
class PretrainedWeightsConfig:
    # Master switch. When False, the trainer skips the pretrained-weights load
    # path entirely.
    enabled: bool = True

    # Path to the pretrained-weights snapshot for the backbone. Accepts s3://,
    # gs://, hf://, or a local filesystem path. Empty means no overlay; the
    # trainer falls back to whatever the AutoModel constructor produces.
    backbone_path: str = ""

    # Path to the credentials .secret used to fetch backbone_path from object
    # storage. Empty means anonymous (works for hf:// and public buckets).
    credentials_path: str = ""

    # Apply the boto3 GCS-compatibility patch when loading DCP shards from a
    # gs:// URI. Required for DCP loads from GCS; harmless otherwise.
    enable_gcs_patch_in_boto3: bool = False

    # Force a specific safetensors weight remapping (e.g. "qwen3" vs
    # "nemotron_3_dense_vl" / "nemotron_3_llm"). None lets the loader auto-detect.
    checkpoint_format: str | None = None


@attrs.define(slots=False)
class VLMConfig:
    """VLM backbone identity shared by OmniMoTModelConfig.vlm_config and VLMModelConfig.policy.backbone.

    model_instance and tokenizer are typed Any | None instead of LazyDict | None
    because OmegaConf 2.3 rejects LazyDict as a structured-config annotation; the
    runtime value is still a LazyDict.
    """

    # HuggingFace model identifier or local path. Drives AutoConfig + AutoModel selection.
    model_name: str = ""

    # Safetensor path for model for load a safetensor from different folder
    safetensors_path: str = ""

    # Optional pretrained-weights overlay (separate from the AutoModel structural
    # init driven by model_name).
    pretrained_weights: PretrainedWeightsConfig = PretrainedWeightsConfig()

    # Optional LazyCall override for the language-model class to instantiate.
    # When set, the trainer routes construction through lazy_instantiate(model_instance)
    # instead of the AutoModelForCausalLM / AutoModelForVision2Seq from_pretrained path.
    model_instance: Any | None = None

    # Optional LazyCall override for the tokenizer/processor (a BaseVLMProcessor
    # subclass). When None, callers may auto-derive via AutoTokenizer.from_pretrained.
    tokenizer: Any | None = None

    # Override class name for the decoder layer (e.g. "Qwen2MoTDecoderLayer"); the
    # substring "Mo" gates MoE detection in cosmos3_vfm_network. None means no swap.
    layer_module: str | None = None

    # Apply QK normalization in the language-model decoder.
    qk_norm: bool = False

    # Whether input and output word-embedding matrices are tied. Affects the
    # safetensors loader (lm_head load is skipped when tied) and the FSDP wrapper.
    tie_word_embeddings: bool = False

    # Prepend a system prompt during text tokenization. Checkpoints trained with
    # system prompt enabled require this set true at inference time.
    use_system_prompt: bool = False


# Keep the existing serialization/pickle identity; the preset module reexports
# these same classes without changing their fields or constructor defaults.
PretrainedWeightsConfig.__module__ = "cosmos_framework.configs.base.defaults.reasoner"
VLMConfig.__module__ = "cosmos_framework.configs.base.defaults.reasoner"
