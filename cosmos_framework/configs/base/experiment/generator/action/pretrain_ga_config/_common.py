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
# isort: skip_file

"""GA-pretrain action config helpers.

These builders keep a standalone GA action-training recipe under
``pretrain_ga_config``. The recipe sets the packing budget, action dataloading,
optimizer, callbacks, and runtime knobs for initializing from GA pretrained VFM
checkpoints with fresh action heads.
"""

import copy
from enum import Enum

from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.callbacks.dataloading_monitor import DetailedDataLoadingSpeedMonitor
from cosmos_framework.callbacks.per_stream_timing import PerStreamTiming
from cosmos_framework.callbacks.training_stats import TrainingStatsCallback
from cosmos_framework.datasets.generator.action.dataloaders import InfiniteDataLoader
from cosmos_framework.datasets.generator.action.unified_dataset import wrap_dataset
from cosmos_framework.datasets.generator.joint_dataloader import IterativeJointDataLoader

PRETRAIN_ACTION_KEYS_TO_SKIP_LOADING = [
    "action2llm",
    "llm2action",
    "action_modality_embed",
]


class ActionOptimizerName(str, Enum):
    """Supported GA-pretrain Action optimizer config names."""

    FUSED_ADAMW = "fusedadamw"
    DION2_WITH_AUX_ADAMW = "dion2withauxadamw"


def configure_action_optimizer(exp: dict, optimizer_name: ActionOptimizerName) -> dict:
    """Select an Action optimizer and apply its experiment-level overrides."""
    for default in exp["defaults"]:
        if isinstance(default, dict) and "override /optimizer" in default:
            default["override /optimizer"] = optimizer_name.value
            break

    if optimizer_name is ActionOptimizerName.DION2_WITH_AUX_ADAMW:
        optimizer = exp["optimizer"]
        optimizer["adam_betas"] = optimizer.pop("betas")
        optimizer.update(
            # Match the Cosmos 3.5 MoE training recipe. Dense models do not
            # have stacked expert tensors, so expert_param_keywords is a no-op.
            expert_param_keywords=["gate_up_proj", "down_proj"],
            muon_lr_scale=0.5,
            orthogonalize_skip_patterns=[r"\.gate\.weight$"],
            weight_decay_skip_patterns=[
                r"action2llm\.bias\.weight$",
                r"llm2action\.bias\.weight$",
            ],
            disable_weight_decay_for_1d_params=True,
        )
    return exp


def build_action_dataloaders(
    datasets: list[dict],
    *,
    batch_size: int,
    num_workers: int,
    use_deterministic_seed: bool,
    action_schema: str = "native",
    append_duration_fps_timestamps: bool = True,
    format_prompt_as_json: bool = True,
    enable_mode_specific_prompt: bool = False,
) -> dict[str, dict]:
    """Build action dataloaders with the GA action stream settings."""
    dataloaders: dict[str, dict] = {}
    dataloaders["action_data"] = dict(
        dataloader=L(InfiniteDataLoader)(
            dataset=L(wrap_dataset)(
                list_of_datasets=copy.deepcopy(datasets),
                tokenizer_config="${model.config.vlm_config.tokenizer}",
                cfg_dropout_rate=0.1,
                max_action_dim="${model.config.max_action_dim}",
                action_schema=action_schema,
                shard_across_workers=True,
                append_duration_fps_timestamps=append_duration_fps_timestamps,
                append_resolution_info=True,
                append_idle_frames=True,
                idle_frames_dropout=0.05,
                format_prompt_as_json=format_prompt_as_json,
                enable_mode_specific_prompt=enable_mode_specific_prompt,
            ),
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=2,
            persistent_workers=True,
            pin_memory=False,
            use_deterministic_seed=use_deterministic_seed,
            in_order=False,
            multiprocessing_context="spawn",
        ),
        ratio=1,
    )
    return dataloaders


def get_action_family_names(datasets: list[dict]) -> list[str]:
    """Return dataset family names used by action-only dataloading metrics."""
    return [dataset["name"] for dataset in datasets if "name" in dataset]


def make_ga_pretrain_action_experiment(
    exp_name: str,
    datasets: list[dict],
    *,
    vlm_config_name: str,
    checkpoint_load_path: str,
    batch_size: int,
    num_workers: int,
    action_param_lr_multipliers: float,
    data_parallel_shard_degree: int,
    max_action_dim: int = 64,
    training_iterations: int = 100_000,
    activation_checkpointing_mode: str = "full",
    checkpoint_save_iter: int = 250,
    use_deterministic_seed: bool = False,
    max_samples_per_batch: int | None = None,
    keys_to_skip_loading: list[str] | None = None,
    action_schema: str = "native",
) -> dict:
    """Build an action config initialized from a GA pretrained VFM checkpoint."""
    if max_samples_per_batch is not None and max_samples_per_batch <= 0:
        raise ValueError("max_samples_per_batch must be positive when set.")

    max_sequence_length = None if max_samples_per_batch is not None else "${model.config.max_num_tokens_after_packing}"
    keys_to_skip_loading = (
        PRETRAIN_ACTION_KEYS_TO_SKIP_LOADING if keys_to_skip_loading is None else keys_to_skip_loading
    )

    return dict(
        defaults=[
            {"override /data_train": None},
            {"override /data_val": None},
            {"override /model": "mot_fsdp"},
            {"override /optimizer": "fusedadamw"},
            {"override /scheduler": "lambdalinear"},
            {"override /tokenizer": "wan2pt2_tokenizer"},
            {"override /vlm_config": vlm_config_name},
            {"override /checkpoint": "gcp"},
            {"override /sound_tokenizer": "avae_48k_25hz"},
            {"override /cluster": "gcp_iad_gb200"},
            {
                "override /callbacks": [
                    "basic",
                    "optimization",
                    "job_monitor",
                    "training_stats",
                ]
            },
            "_self_",
        ],
        job=dict(
            project="cosmos3_action",
            group="pretrained_config",
            name=exp_name,
        ),
        model=dict(
            config=dict(
                action_gen=True,
                max_action_dim=max_action_dim,
                joint_attn_implementation="two_way",
                resolution="720",
                max_num_tokens_after_packing=74000,
                sound_gen=True,
                sound_dim=64,
                sound_latent_fps=25,
                sound_tokenizer=dict(
                    bucket_name="${job.cluster.object_store_bucket_pretrained}",
                    object_store_credential_path_pretrained="${job.cluster.object_store_credential_pretrained}",
                    normalize_latents=False,
                    normalization_type="none",
                ),
                rectified_flow_training_config=dict(
                    train_time_weight="uniform",
                    train_time_video_distribution="waver",
                    loss_scale=10.0,
                    use_discrete_rf=False,
                    shift={"256": 3, "480": 5, "720": 10},
                    sound_loss_scale=2.0,
                ),
                tokenizer=dict(
                    bucket_name="${job.cluster.object_store_bucket_pretrained}",
                    object_store_credential_path_pretrained="${job.cluster.object_store_credential_pretrained}",
                    encode_chunk_frames={"256": 68, "480": 24, "720": 8},
                    encode_exact_durations=[17, 61, 73],
                ),
                diffusion_expert_config=dict(
                    patch_spatial=2,
                    load_weights_from_pretrained=False,
                    unified_3d_mrope_temporal_modality_margin=15000,
                    unified_3d_mrope_reset_spatial_ids=True,
                    enable_fps_modulation=True,
                    base_fps=24,
                ),
                activation_checkpointing=dict(
                    mode=activation_checkpointing_mode,
                ),
                parallelism=dict(
                    data_parallel_shard_degree=data_parallel_shard_degree,
                ),
                compile=dict(
                    enabled=True,
                ),
                state_ch=48,
                state_t=300,
                latent_downsample_factor=16,
            ),
        ),
        optimizer=dict(
            lr=1e-4,
            betas=[0.9, 0.99],
            weight_decay=0.05,
            keys_to_select=[
                "moe_gen",
                "time_embedder",
                "vae2llm",
                "llm2vae",
                "sound2llm",
                "llm2sound",
                "sound_modality_embed",
                "action2llm",
                "llm2action",
                "action_modality_embed",
            ],
            lr_multipliers={
                "action2llm": action_param_lr_multipliers,
                "llm2action": action_param_lr_multipliers,
                "action_modality_embed": action_param_lr_multipliers,
            },
        ),
        scheduler=dict(
            f_max=[0.4],
            f_min=[0.0],
            warm_up_steps=[0],
            cycle_lengths=[training_iterations],
        ),
        trainer=dict(
            max_iter=training_iterations,
            logging_iter=50,
            callbacks=dict(
                grad_clip=dict(clip_norm=1.0),
                manual_gc=dict(every_n=200),
                compile_tokenizer=dict(enabled=True, warmup_resolutions=["256", "480", "720"]),
                straggler_detection=dict(enabled=True, report_freq=50),
                norm_monitor=dict(every_n=100),
                sigma_loss_analysis=dict(every_n=500, every_n_viz=500),
                training_stats=L(TrainingStatsCallback)(log_freq=100),
                per_stream_timing=L(PerStreamTiming)(log_freq=100),
                dataloader_speed=L(DetailedDataLoadingSpeedMonitor)(
                    every_n=100,
                    save_s3="${upload_reproducible_setup}",
                    action_family_names=get_action_family_names(datasets),
                ),
            ),
            compile_config=dict(recompile_limit=100, use_duck_shape=False),
        ),
        checkpoint=dict(
            save_iter=checkpoint_save_iter,
            load_path=checkpoint_load_path,
            load_training_state=False,
            strict_resume=True,
            dcp_async_mode_enabled=True,
            keys_to_skip_loading=keys_to_skip_loading,
        ),
        dataloader_train=L(IterativeJointDataLoader)(
            dataloaders=build_action_dataloaders(
                datasets,
                batch_size=batch_size,
                num_workers=num_workers,
                use_deterministic_seed=use_deterministic_seed,
                action_schema=action_schema,
            ),
            tokenizer_spatial_compression_factor="${model.config.tokenizer.spatial_compression_factor}",
            tokenizer_temporal_compression_factor="${model.config.tokenizer.temporal_compression_factor}",
            patch_spatial="${model.config.diffusion_expert_config.patch_spatial}",
            max_sequence_length=max_sequence_length,
            max_samples_per_batch=max_samples_per_batch,
            sound_latent_fps="${model.config.sound_latent_fps}",
            audio_sample_rate=48000,
        ),
    )
