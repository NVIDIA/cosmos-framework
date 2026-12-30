# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Published artifacts to the common MoT execution surface."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.contracts.inference import LoadedPipelineComponents
from cosmos_framework.inference.loading.catalog import resolve_public_model
from cosmos_framework.inference.loading.compile import apply_triton_ptxas_compile_fallback
from cosmos_framework.inference.loading.families import load_snapshot_processor
from cosmos_framework.inference.loading.mot import DiffusersSnapshot, load_mot_network
from cosmos_framework.inference.loading.settings import (
    published_codec_object_store,
    published_codec_policy,
)
from cosmos_framework.inference.loading.visual import (
    bundles_edge_visual_tower,
    load_snapshot_vlm_processor,
)
from cosmos_framework.inference.optimization.vae_compile import (
    ENCODE_COMPILE_RESOLUTION_MESSAGE,
    VisionCodecOptions,
    configure_vision_codec,
)
from cosmos_framework.inference.optimization.vae_placement import (
    check_spare_vision_gpu,
    place_vision_codec_on_spare_gpu,
)
from cosmos_framework.runtime.manifests.mot_inference import build_mot_executor_from_hf

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig


def load_mot_inference(
    source: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
    dp_shard_size: int = 1,
    cp_size: int = 1,
    cfgp_size: int = 1,
    ep_size: int = 1,
    fsdp_separate_reasoner_mlp: bool = False,
    cpu_offload: bool = False,
    include_visual: bool = False,
    vision_codec: VisionCodecOptions | None = None,
    output_dir: Path | None = None,
    sample_resolution: str | None = None,
    sample_aspect_ratio: str | None = None,
    model_resolution: str | None = None,
    compile_config: CompileConfig | None = None,
    attention_io_layout: str | None = None,
    moe_backend: str | None = None,
) -> Any:
    """Load a published snapshot in the original order and bind it to the common pipeline executor."""
    from cosmos_framework.inference.config.hf import pipeline_config_from_hf

    if vision_codec is not None:
        if vision_codec.use_vae_encode_compile and sample_resolution is None and model_resolution is None:
            raise ValueError(ENCODE_COMPILE_RESOLUTION_MESSAGE)
        if vision_codec.use_separate_pipeline_vision_decode_gpu:
            check_spare_vision_gpu(cp_size, cfgp_size)
    snapshot = DiffusersSnapshot.from_pretrained(
        resolve_public_model(source), revision=revision, local_files_only=local_files_only
    )
    scheduler = json.loads((snapshot.path / "scheduler/scheduler_config.json").read_text(encoding="utf-8"))
    # legacy: packages/cosmos3/cosmos3/inference.py:OmniInference._get_parallelism_config -- the VAE work-sharing group is
    # one inference replica, the cp x cfgp ranks that generate one sample together; the separate-VAE-GPU mode runs the
    # VAE on the replica's first rank only, so its ranks would not run the same VAE: no sharing.
    separate_vae_gpu = vision_codec is not None and vision_codec.use_separate_pipeline_vision_decode_gpu
    config = pipeline_config_from_hf(
        snapshot.config,
        snapshot.transformer,
        snapshot.vae,
        scheduler,
        precision=str(dtype).removeprefix("torch.") if dtype is not None else None,
        include_visual=include_visual,
        vae_load_balance_group_size=1 if separate_vae_gpu else cp_size * cfgp_size,
    )
    config.parallelism.expert_parallel_shard_degree = ep_size
    if cpu_offload:
        config.parallelism.inference_cpu_initialization = True
    codec_options = {}
    if fsdp_separate_reasoner_mlp:
        config.parallelism.fsdp_separate_reasoner_mlp = True
    if vision_codec is not None and vision_codec.active:
        codec_options = {
            "vision_codec": vision_codec,
            "output_dir": output_dir,
            "sample_resolution": sample_resolution,
            "sample_aspect_ratio": sample_aspect_ratio,
            "model_resolution": model_resolution,
        }
    if moe_backend is not None:
        codec_options["moe_backend"] = moe_backend
    if compile_config is not None:
        config.compile = apply_triton_ptxas_compile_fallback(compile_config, device=device)
    if attention_io_layout is not None:
        # legacy: packages/cosmos3/cosmos3/model.py:Cosmos3OmniModel.from_pretrained_dcp -- the setup's layout, on the
        # config (the published metadata resolves to the config default otherwise).
        config.attention_io_layout = attention_io_layout
    executor = _executor_builder(config, device=device)(
        snapshot,
        component_loader=partial(
            _load_components,
            snapshot,
            device=device,
            dp_shard_size=dp_shard_size,
            cp_size=cp_size,
            cfgp_size=cfgp_size,
            ep_size=ep_size,
            **codec_options,
        ),
        config=config,
    )
    if include_visual or bundles_edge_visual_tower(snapshot):
        # legacy: omni_mot_model.py:set_up_tokenizers -- the processor of a model built with its visual tower (the
        # resolved config's include_visual built and loaded the tower). The shared constructor binds none on this
        # route (trainer/pipelines/mot/pipeline_scope_test.py), so the route binds it to the pipeline it built.
        executor.pipeline.vlm_processor = load_snapshot_vlm_processor(snapshot)
    return executor


LEGACY_LOADER_SEED = (
    0  # common/init.py:225 ``set_seed(0)`` on every rank; model_loader.py:330 ``seed: int = 0`` (DCP branch)
)


def _load_components(
    snapshot: DiffusersSnapshot,
    pipeline_config: MoTPipelineConfig,
    *,
    device: str | torch.device,
    dp_shard_size: int = 1,
    cp_size: int = 1,
    cfgp_size: int = 1,
    ep_size: int = 1,
    vision_codec: VisionCodecOptions | None = None,
    output_dir: Path | None = None,
    sample_resolution: str | None = None,
    sample_aspect_ratio: str | None = None,
    model_resolution: str | None = None,
    moe_backend: str | None = None,
) -> LoadedPipelineComponents:
    from transformers import AutoTokenizer

    from cosmos_framework.inference.codecs.wan import WanVideoCodec
    from cosmos_framework.runtime.launch import set_random_seed

    # legacy: on an HF snapshot the original entry takes inference.py:2951's else-branch (``Cosmos3OmniModel.from_pretrained_dcp``,
    # :2958) and never reaches ``model_loader.py:468`` (``set_random_seed(seed=0, by_rank=True)``: the DCP + module-config branch,
    # :2907). The process state every rank carries into construction is ``common/init.py:225`` ``set_seed(0)`` in ``_init_script``
    # (random, numpy, torch on every device; the SAME seed 0 on every rank, no rank offset), so every construction-time draw and
    # the AVAE bottleneck's ``randn_like`` on a sound encode (the V2VS prefix latents) are identical across the ranks of a mesh
    # (S6 2-rank rows: legacy rank 0 == rank 1 prefix latents). The route seeds that state right before the network is built;
    # ``by_rank=False`` is the legacy-faithful choice (S7; S4's ``by_rank=True`` showed only on rank >= 1). The sampler's noise
    # is unaffected: it draws from the per-sample explicit generators.
    set_random_seed(seed=LEGACY_LOADER_SEED, by_rank=False)
    network = load_mot_network(
        snapshot,
        device=device,
        dp_shard_size=dp_shard_size,
        cp_size=cp_size,
        cfgp_size=cfgp_size,
        ep_size=ep_size,
        pipeline_config=pipeline_config,
        moe_backend=moe_backend,
    )
    # legacy: projects/cosmos3/cosmos3/tokenizers/wan2pt2_vae_4x16x16.py:Wan2pt2VAEInterface
    # The temporal bucketing policy comes from the published settings (the root's embedded block, else the
    # packaged Edge document) -- the source the original's interface read; Edge's root has no block for the
    # codec's own lookup.
    encode_chunk_frames, encode_exact_durations = published_codec_policy(snapshot)
    codec = WanVideoCodec.from_pretrained(
        snapshot.path / "vae",
        device=device,
        dtype=torch.bfloat16,
        encode_chunk_frames=encode_chunk_frames,
        encode_exact_durations=encode_exact_durations,
    )
    if vision_codec is not None:
        if vision_codec.active:
            object_store: dict[str, str | None] = {}
            if vision_codec.use_taehv_super_decoder:
                # legacy: packages/cosmos3/cosmos3/inference.py:OmniInference._create -- the tokenizer's own store
                bucket_name, credential = published_codec_object_store(snapshot)
                object_store = {"bucket_name": bucket_name, "object_store_credential_path_pretrained": credential}
            configure_vision_codec(
                codec,
                options=vision_codec,
                output_dir=output_dir,
                sample_resolution=sample_resolution,
                sample_aspect_ratio=sample_aspect_ratio,
                model_resolution=model_resolution,
                **object_store,
            )
        if vision_codec.use_separate_pipeline_vision_decode_gpu:
            place_vision_codec_on_spare_gpu(
                codec,
                rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
                cp_size=cp_size,
                cfgp_size=cfgp_size,
                inference_device=device,
            )
    if (
        snapshot.config.get("model_type")
        or snapshot.transformer.get("model_type")
        or snapshot.transformer.get("backbone_type")
    ):
        tokenizer = load_snapshot_processor(snapshot.path, snapshot.config, snapshot.transformer).tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot.path / "text_tokenizer", local_files_only=True, trust_remote_code=False
        )
    # legacy: projects/cosmos3/cosmos3/models/omni_mot_model.py:set_up_tokenizers (sound_gen -> the sound tokenizer is built
    # with the model, whether or not a request asks for sound). The weights come from the snapshot's own sound_tokenizer/
    # directory (RF-032-7 D5: HF only, no registry / S3 fallback); a family that enables sound without the directory is an error.
    sound_codec = None
    if getattr(pipeline_config, "sound_gen", False):
        from cosmos_framework.inference.codecs.avae import (
            AVAEAudioCodec,
            published_sound_tokenizer_settings,
        )

        sound_settings = published_sound_tokenizer_settings(snapshot)
        sound_directory = snapshot.path / "sound_tokenizer"
        if sound_settings is None or not (sound_directory / "config.json").is_file():
            raise FileNotFoundError(
                "The checkpoint enables sound (sound_gen) but ships no sound tokenizer: expected the published "
                "sound_tokenizer settings block and sound_tokenizer/config.json in the snapshot."
            )
        sound_codec = AVAEAudioCodec.from_pretrained(
            sound_directory, settings=sound_settings, device=device, dtype=torch.bfloat16
        )
    lidar_codec = None
    if getattr(pipeline_config, "lidar_state_ch", None) is not None:
        from cosmos_framework.inference.loading.lidar import (
            load_snapshot_lidar_tokenizer,
            published_lidar_tokenizer_settings,
        )

        settings = published_lidar_tokenizer_settings(snapshot)
        if settings.latent_channels != pipeline_config.lidar_state_ch or settings.fps != pipeline_config.lidar_fps:
            raise ValueError("Published LiDAR channels/clock disagree with the owned pipeline config.")
        lidar_codec = load_snapshot_lidar_tokenizer(snapshot, device=device)
    radar_codec = None
    if getattr(pipeline_config, "radar_state_ch", None) is not None:
        # retirement row 14: the radar twin of the LiDAR binding above (loading/radar.py mirrors loading/lidar.py); a checkpoint
        # that declares radar_state_ch without the bundled codec fails there by name
        from cosmos_framework.inference.loading.radar import (
            load_snapshot_radar_tokenizer,
            published_radar_tokenizer_settings,
        )

        radar_settings = published_radar_tokenizer_settings(snapshot)
        if radar_settings.latent_channels != pipeline_config.radar_state_ch or (
            getattr(pipeline_config, "radar_fps", None) is not None and radar_settings.fps != pipeline_config.radar_fps
        ):
            raise ValueError("Published radar channels/clock disagree with the owned pipeline config.")
        radar_codec = load_snapshot_radar_tokenizer(snapshot, device=device)
    return LoadedPipelineComponents(
        network,
        codec,
        tokenizer,
        snapshot,
        sound_tokenizer=sound_codec,
        lidar_tokenizer=lidar_codec,
        radar_tokenizer=radar_codec,
    )


#: The Interactive (causal) composer's module, imported by name only when the resolved config is causal (SPEC T-5: shared code
#: never imports an Interactive leaf eagerly; the D-T4-10 discovery pattern of the AR driver).
INTERACTIVE_INFERENCE_MANIFEST = "cosmos_framework.runtime.manifests.interactive.mot_inference"
INTERACTIVE_MANIFEST_ABSENT = (
    "This snapshot is a causal (Interactive) student, and the Interactive inference manifest "
    f"({INTERACTIVE_INFERENCE_MANIFEST}) is not part of this installation."
)


def _executor_builder(config: Any, *, device: str | torch.device | None = None) -> Callable[..., Any]:
    """The canonical composer, or the Interactive leaf's for a causal snapshot (RF-032-4 T4 block 1 S3)."""
    if not getattr(config, "video_temporal_causal", False):
        return build_mot_executor_from_hf
    try:
        manifest = importlib.import_module(INTERACTIVE_INFERENCE_MANIFEST)
    except ModuleNotFoundError as exc:  # the released package ships no Interactive leaf
        raise ValueError(INTERACTIVE_MANIFEST_ABSENT) from exc
    return partial(manifest.build_interactive_executor_from_hf, device=device)


def install_loaded_post_saturation_mode(executor: Any) -> None:
    """Reuse the published route's discovered installer for a loaded causal executor."""
    if getattr(executor.pipeline.config, "video_temporal_causal", False):
        manifest = importlib.import_module(INTERACTIVE_INFERENCE_MANIFEST)
        manifest.install_ar_post_saturation_mode(executor)
