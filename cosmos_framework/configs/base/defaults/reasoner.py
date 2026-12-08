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

# Configs for VLM / LLM models

import os
from pathlib import Path

import torch.distributed as dist
from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.defaults.reasoner_schema import PretrainedWeightsConfig, VLMConfig
from cosmos_framework.configs.base.defaults.sound_understanding import SoundUnderstandingConfig
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.configs.core import instantiate as lazy_instantiate
from cosmos_framework.configs.core.flags import INTERNAL
from cosmos_framework.data.reasoner.processors.factory import (
    LLMTokenizerProcessor,
    build_processor_lazy,
)
from cosmos_framework.data.reasoner.processors.tokenization_qwen2 import Qwen2Tokenizer
from cosmos_framework.model.mot.nemotron import Nemotron3DenseVLTextForCausalLM
from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM
from cosmos_framework.model.mot.unified_mot import (
    Nemotron3DenseVLMoTConfig,
    Qwen3MoTConfig,
    Qwen3VLMoeMoTConfig,
    Qwen3VLMoTConfig,
)
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log

SUPER_REASONER_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl_moe/configs/Qwen3-VL-30B-A3B-Instruct.json"
)


def create_vlm_config(base_config: LazyDict, **overrides):
    vlm_config = lazy_instantiate(base_config)
    for key, value in overrides.items():
        setattr(vlm_config, key, value)
    return vlm_config


def get_rank_safe() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0  # default to rank 0 when not in distributed mode


################################################################################
# Download tokenizer files from s3
# Download to ~/.cache/the internal repository/tokenizer_files/{model_name} and then load from there.
def download_tokenizer_files(model_name: str, config_variant: str) -> str:
    if config_variant == "hf":
        return model_name

    if config_variant == "s3":
        ckpt_bucket = "bucket"
        credentials = "credentials/s3_checkpoint.secret"
    elif config_variant == "s3_east2":
        ckpt_bucket = os.environ.get("COSMOS_TOKENIZER_S3_BUCKET", "")
        if INTERNAL and not ckpt_bucket:
            raise ValueError("Set COSMOS_TOKENIZER_S3_BUCKET for this tokenizer storage variant")
        # OSS lookup uses a bucket-independent registry alias, never an internal bucket default.
        ckpt_bucket = ckpt_bucket or "bucket"
        credentials = "credentials/s3_east2_checkpoint.secret"
    elif config_variant == "gcp":
        ckpt_bucket = "bucket"
        credentials = "credentials/gcp_checkpoint.secret"
    else:
        raise ValueError(f"Invalid config variant: {config_variant}")

    model_path = f"s3://{ckpt_bucket}/cosmos3/pretrained/huggingface/{model_name}"
    if not INTERNAL:
        from cosmos_framework.checkpoint.loading import download_checkpoint_v2

        model_path = download_checkpoint_v2(model_path)
        if "://" not in model_path:
            return model_path

    imaginaire_cache_dir = os.environ.get("IMAGINAIRE_CACHE_DIR", os.path.expanduser("~/.cache/cosmos-framework"))
    destination_dir = os.path.join(imaginaire_cache_dir, f"tokenizer_files/{model_name}/rank_{get_rank_safe()}")
    s3_backend_args = {
        "backend": "s3",
        "s3_credential_path": credentials,
    }

    extensions = ["json", "txt", "jinja"]
    for extension in extensions:
        for file_path in easy_io.list_dir_or_file(
            model_path,
            list_dir=False,
            list_file=True,
            suffix=extension,
            recursive=False,
            backend_args=s3_backend_args,
        ):
            full_path = easy_io.join_path(model_path, file_path, backend_args=s3_backend_args)
            local_path = f"{destination_dir}/{file_path}"
            if os.path.exists(local_path):
                log.debug(f"Skipping already downloaded tokenizer file: {local_path}")
                continue
            log.info(f"Downloading tokenizer file: {full_path} to {local_path}, cwd: {os.getcwd()}")
            # Download the file
            file_data = easy_io.get(full_path, backend_args=s3_backend_args)
            easy_io.put(file_data, local_path)
    return destination_dir


def create_qwen2_tokenizer_with_download(pretrained_model_name: str, config_variant: str):
    destination_dir = download_tokenizer_files(pretrained_model_name, config_variant)
    return LLMTokenizerProcessor(Qwen2Tokenizer.from_pretrained(destination_dir))


# Configs for LLM models
# Release policy (sync flow, 2026-11-12): configurations that point at private checkpoints (Cosmos3*-Private,
# Cosmos3.5 Reasoner, internal Nemotron-3 and Edge-Reasoner snapshots) are fenced out of the public tree together with
# their registrations; the public tree keeps the published and the plain upstream (Qwen3-VL, Cosmos3-Nano) entries.

Qwen3MoT_LLM_0p6b_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-0.6B",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3MoTConfig.from_json_file)(
                json_file=str(Path(__file__).resolve().parents[3] / "model/reasoner/llm/qwen3/configs/Qwen3-0.6B.json")
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-0.6B",
        config_variant="hf",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-0.6B/",
        credentials_path="credentials/s3_training.secret",
    ),
)

Qwen3MoT_LLM_0p6b_GCP_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-0.6B",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3MoTConfig.from_json_file)(
                json_file=str(Path(__file__).resolve().parents[3] / "model/reasoner/llm/qwen3/configs/Qwen3-0.6B.json")
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-0.6B",
        config_variant="gcp",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-0.6B/",
        credentials_path="credentials/gcp_checkpoint.secret",
    ),
)


# Configs for VL instruct models

# Config for Qwen3VL 30B A3B Instruct model
# Qwen3VLMoE uses Qwen2Tokenizer
Qwen3VLMoT_VLM_30b_a3b_Instruct_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-30B-A3B-Instruct",
    model_instance=L(Qwen3VLMoeTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoeMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3]
                    / "model/reasoner/qwen3_vl_moe/configs/Qwen3-VL-30B-A3B-Instruct.json"
                )
            ),
            layer_module="Qwen3VLMoeTextMoTDecoderLayer",
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-30B-A3B-Instruct",
        config_variant="s3",
    ),
    layer_module="Qwen3VLMoeTextMoTDecoderLayer",
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-30B-A3B-Instruct/",
        credentials_path="credentials/s3_training.secret",
    ),
)


Qwen3VLMoT_VLM_30b_a3b_Instruct_GCP_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-30B-A3B-Instruct",
    model_instance=L(Qwen3VLMoeTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoeMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3]
                    / "model/reasoner/qwen3_vl_moe/configs/Qwen3-VL-30B-A3B-Instruct.json"
                )
            ),
            layer_module="Qwen3VLMoeTextMoTDecoderLayer",
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-30B-A3B-Instruct",
        config_variant="gcp",
    ),
    layer_module="Qwen3VLMoeTextMoTDecoderLayer",
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-30B-A3B-Instruct/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)

# Config for Qwen3VL 235B A22B Instruct model
# Qwen3VLMoE uses Qwen2Tokenizer
Qwen3VLMoT_VLM_235b_a22b_Instruct_GCP_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-235B-A22B-Instruct",
    model_instance=L(Qwen3VLMoeTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoeMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3]
                    / "model/reasoner/qwen3_vl_moe/configs/Qwen3-VL-235B-A22B-Instruct.json"
                )
            ),
            layer_module="Qwen3VLMoeTextMoTDecoderLayer",
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-235B-A22B-Instruct",
        config_variant="gcp",
    ),
    layer_module="Qwen3VLMoeTextMoTDecoderLayer",
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-235B-A22B-Instruct/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)








# Config for Qwen3VL 2B Instruct model
# Qwen3VL uses Qwen2Tokenizer
Qwen3VLMoT_VLM_2b_Instruct_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-2B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-2B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-2B-Instruct",
        config_variant="s3",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-2B-Instruct/",
        credentials_path="credentials/s3_training.secret",
    ),
)

Qwen3VLMoT_VLM_2b_Instruct_GCP_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-2B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-2B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-2B-Instruct",
        config_variant="gcp",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-2B-Instruct/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)

Qwen3VLMoT_VLM_2b_Instruct_HF_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-2B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-2B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-2B-Instruct",
        config_variant="hf",
    ),
)



CosmosReason2_VLM_2b_GCP_Config: VLMConfig = VLMConfig(
    model_name="nvidia/Cosmos-Reason2-2B",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-2B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-2B-Instruct",
        config_variant="gcp",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Cosmos-Reason/Cosmos-Reason2-2B/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)

# Config for Qwen3VL 4B Instruct model
# Qwen3VL uses Qwen2Tokenizer
Qwen3VLMoT_VLM_4b_Instruct_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-4B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-4B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-4B-Instruct",
        config_variant="s3",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-4B-Instruct/",
        credentials_path="credentials/s3_training.secret",
    ),
)

Qwen3VLMoT_VLM_4b_Instruct_GCP_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-4B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-4B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-4B-Instruct",
        config_variant="gcp",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-4B-Instruct/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)

# Config for Qwen3VL 8B Instruct model
# Qwen3VL uses Qwen2Tokenizer
Qwen3VLMoT_VLM_8b_Instruct_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-8B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-8B-Instruct",
        config_variant="s3",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-8B-Instruct/",
        credentials_path="credentials/s3_training.secret",
    ),
)

Qwen3VLMoT_VLM_8b_Instruct_GCP_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-8B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-8B-Instruct",
        config_variant="gcp",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-8B-Instruct/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)


Cosmos3NanoReasoner_VLM_GCP_Config: VLMConfig = VLMConfig(
    model_name="nvidia/Cosmos3-Nano-Reasoner",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(create_qwen2_tokenizer_with_download)(
        pretrained_model_name="Qwen/Qwen3-VL-8B-Instruct",
        config_variant="gcp",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Cosmos-Reason/Cosmos3-Nano-Reasoner/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)

Cosmos3NanoReasoner_VLM_GCP_Config_0517: VLMConfig = VLMConfig(
    model_name="nvidia/Cosmos3-Nano-Reasoner",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(create_qwen2_tokenizer_with_download)(
        pretrained_model_name="Qwen/Qwen3-VL-8B-Instruct",
        config_variant="gcp",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Cosmos-Reason/Cosmos3-Nano-Reasoner-bb9c6f5/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)

Cosmos3NanoReasoner_VLM_S3_EAST2_Config_0517: VLMConfig = VLMConfig(
    model_name="nvidia/Cosmos3-Nano-Reasoner",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(create_qwen2_tokenizer_with_download)(
        pretrained_model_name="Qwen/Qwen3-VL-8B-Instruct",
        config_variant="s3_east2",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="???",
        credentials_path="credentials/s3_east2_checkpoint.secret",
    ),
)

# Config for Qwen3VL 32B Instruct model
# Qwen3VL uses Qwen2Tokenizer
Qwen3VLMoT_VLM_32b_Instruct_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-32B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-32B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-32B-Instruct",
        config_variant="s3",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-32B-Instruct/",
        credentials_path="credentials/s3_training.secret",
    ),
)

Qwen3VLMoT_VLM_32b_Instruct_GCP_Config: VLMConfig = VLMConfig(
    model_name="Qwen/Qwen3-VL-32B-Instruct",
    model_instance=L(Qwen3VLTextForCausalLM)(
        config=L(create_vlm_config)(
            base_config=L(Qwen3VLMoTConfig.from_json_file)(
                json_file=str(
                    Path(__file__).resolve().parents[3] / "model/reasoner/qwen3_vl/configs/Qwen3-VL-32B-Instruct.json"
                )
            ),
            qk_norm_for_text=True,
        ),
    ),
    tokenizer=L(build_processor_lazy)(
        tokenizer_type="Qwen/Qwen3-VL-32B-Instruct",
        config_variant="gcp",
    ),
    pretrained_weights=PretrainedWeightsConfig(
        backbone_path="s3://bucket/cosmos3/pretrained/huggingface/Qwen/Qwen3-VL-32B-Instruct/",
        credentials_path="credentials/gcp_checkpoint.secret",
        enable_gcs_patch_in_boto3=True,
    ),
)










def register_vlm():
    cs = ConfigStore.instance()
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_mot_0p6b",
        node=Qwen3MoT_LLM_0p6b_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_mot_0p6b_gcp",
        node=Qwen3MoT_LLM_0p6b_GCP_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_30b_a3b_instruct",
        node=Qwen3VLMoT_VLM_30b_a3b_Instruct_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_30b_a3b_instruct_gcp",
        node=Qwen3VLMoT_VLM_30b_a3b_Instruct_GCP_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_235b_a22b_instruct_gcp",
        node=Qwen3VLMoT_VLM_235b_a22b_Instruct_GCP_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_2b_instruct",
        node=Qwen3VLMoT_VLM_2b_Instruct_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_2b_instruct_gcp",
        node=Qwen3VLMoT_VLM_2b_Instruct_GCP_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_2b_instruct_hf",
        node=Qwen3VLMoT_VLM_2b_Instruct_HF_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="cosmos_reason2_vlm_2b_gcp",
        node=CosmosReason2_VLM_2b_GCP_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="cosmos3_nano_reasoner_vlm_gcp",
        node=Cosmos3NanoReasoner_VLM_GCP_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="cosmos3_nano_reasoner_vlm_gcp_0517",
        node=Cosmos3NanoReasoner_VLM_GCP_Config_0517,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="cosmos3_nano_reasoner_vlm_s3_east2_0517",
        node=Cosmos3NanoReasoner_VLM_S3_EAST2_Config_0517,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_4b_instruct",
        node=Qwen3VLMoT_VLM_4b_Instruct_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_4b_instruct_gcp",
        node=Qwen3VLMoT_VLM_4b_Instruct_GCP_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_8b_instruct",
        node=Qwen3VLMoT_VLM_8b_Instruct_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_8b_instruct_gcp",
        node=Qwen3VLMoT_VLM_8b_Instruct_GCP_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_32b_instruct",
        node=Qwen3VLMoT_VLM_32b_Instruct_Config,
    )
    cs.store(
        group="vlm_config",
        package="model.config.vlm_config",
        name="qwen3_vl_mot_vlm_32b_instruct_gcp",
        node=Qwen3VLMoT_VLM_32b_Instruct_GCP_Config,
    )


def register_sound_understanding() -> None:
    """Register opt-in sound-understanding presets for standalone Reasoner models."""
    ConfigStore.instance().store(
        group="sound_und_config",
        package="model.config.sound_und_config",
        name="nemotron_3_nano_omni_parakeet_encoder_gcp",
        node=SoundUnderstandingConfig(
            encoder_checkpoint_enabled=True,
            encoder_checkpoint_path=(
                "s3://bucket/cosmos3/pretrained/huggingface/"
                "Nemotron/Nemotron-3-Nano-Omni-Parakeet-Encoder-BF16/"
            ),
            encoder_checkpoint_credentials_path="credentials/gcp_checkpoint.secret",
        ),
    )
    ConfigStore.instance().store(
        group="sound_und_config",
        package="model.config.sound_und_config",
        name="qwen3_omni_30b_a3b_thinking_audio_encoder_gcp",
        node=SoundUnderstandingConfig(
            audio_encoder_type="qwen3_omni_thinking",
            encoder_checkpoint_enabled=True,
            encoder_checkpoint_path=(
                "s3://bucket/cosmos3/pretrained/huggingface/"
                "Qwen/Qwen3-Omni-30B-A3B-Thinking-Audio-Encoder-BF16/"
            ),
            encoder_checkpoint_credentials_path="credentials/gcp_checkpoint.secret",
        ),
    )
