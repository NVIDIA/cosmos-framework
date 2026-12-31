# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Convert transformers checkpoint to diffusers checkpoint."""

import os

from cosmos_framework.runtime.launch.script_init import init_script


def _init_conversion_script() -> None:
    """Initialize common script state without its GPU-oriented distributed setup."""
    torchrun_world_size = os.environ.get("WORLD_SIZE")
    os.environ["WORLD_SIZE"] = "1"
    try:
        init_script(env={"COSMOS_DEVICE": "cpu"}, cli=__name__ == "__main__")
    finally:
        if torchrun_world_size is None:
            os.environ.pop("WORLD_SIZE", None)
        else:
            os.environ["WORLD_SIZE"] = torchrun_world_size


_init_conversion_script()

import json
import shutil
import struct
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal

import pydantic
import torch.distributed as dist
import tyro

from cosmos_framework.checkpoint.formats.diffusers_export import (
    REASONER_AUDIO_SUBFOLDER,
    export_reasoner_audio,
)
from cosmos_framework.checkpoint.loading import (
    CheckpointConfig,
    CheckpointDirHf,
    _download_hf_checkpoint,
    sanitize_uri,
)
from cosmos_framework.checkpoint.registrations import register_checkpoints
from cosmos_framework.checkpoint.tokenizer_lidar import resolve_artifact_path
from cosmos_framework.configs.core.flags import INTERNAL
from cosmos_framework.configs.core.serialization import (
    deserialize_config_dict,
    serialize_config_dict,
    unstructure_config,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
from cosmos_framework.inference.preprocessing.requests import (
    CheckpointOverrides,
    ConfigFileType,
    ResolvedPath,
    _normalize_dotlist_overrides,
)
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.launch.script_init import get_rank, get_world_size
from cosmos_framework.runtime.logging import log
from cosmos_framework.tools.export.cosmos3_nano_sim_auto_export import (
    apply_sim_auto_manifest,
    find_sim_auto_manifest,
    load_sim_auto_manifest,
)
from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_action_contract import (
    copy_action_contract_sources,
)
from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_export import (
    action_schema_from_manifest,
    apply_causal_manifest,
    find_causal_manifest,
    load_causal_manifest,
)
from cosmos_framework.tools.export.export_config_utils import (
    load_config_with_experiment_discovery,
    load_json_object,
    resolve_reasoner_cache_path,
)
from cosmos_framework.tools.export.lidar_vae_export import (
    LIDAR_VAE_SUBFOLDER,
    LIDAR_VAE_WEIGHTS,
    export_lidar_vae,
    validate_lidar_vae,
    validate_lidar_vae_destination,
)
from cosmos_framework.tools.export.multiview_export import (
    COSMOS3_MULTIVIEW_BACKBONE_TYPE,
    carry_exported_caption_metadata,
    validate_multiview_attention_metadata,
    write_multiview_diffusers_metadata,
)
from cosmos_framework.tools.export.public_model_config import (
    build_public_export_model_config,
    load_model_config_from_hf_config,
)
from cosmos_framework.tools.export.radar_vae_export import RADAR_VAE_SUBFOLDER, RADAR_VAE_WEIGHTS


class Args(pydantic.BaseModel):
    checkpoint: CheckpointOverrides
    """Transformers checkpoint."""
    output_path: Annotated[ResolvedPath, tyro.conf.arg(aliases=("-o",))]
    """Output diffusers checkpoint directory."""

    config_only: bool = False
    """If True, only save config."""

    skip_vision_encoder: bool = False
    """Do not save the vision encoder sidecar in the Diffusers checkpoint."""

    carry_lidar_vae: bool = False
    """Copy a bundled LiDAR VAE and record its checkpoint-relative location."""

    vlm_checkpoint_path: Path | None = None
    """Optional local VLM/Reasoner directory used for top-level tokenizer and processor metadata."""

    reasoner_checkpoint_cache_root: Path | None = None
    """Cache root containing the configured reasoner URI path downloaded during stage 1."""

    distilled_scheduler: Literal["auto", "on", "off"] = "auto"
    """Scheduler export mode for distilled (few-step) checkpoints.

    * auto: export the distilled FlowMatchEuler scheduler when the checkpoint
      defines `fixed_step_sampler_config`, else UniPC.
    * on: require and always export the distilled scheduler.
    * off: always export the UniPC scheduler.
    """

    repo_id: str | None = None
    """HF repo id embedded in modular_model_index.json component specs.

    Defaults to the output directory name (matches diffusers' own default). Set
    this to the target Hub id (e.g. 'nvidia/Cosmos3-Super-Image2Video-4Step')
    when preparing a release so the modular pipeline resolves its components.
    """

    edge_include_reasoner: bool = True
    """Keep the pinned Edge metadata and vision sidecar in the final repository."""

    edge_reasoner_repo_id: str = "nvidia/Cosmos3-Edge"
    """Hugging Face repository containing the Cosmos3 Edge reasoner checkpoint."""

    edge_reasoner_revision: str = "be935d6931e4e176d7353abad41ca529d7b33b12"
    """Pinned revision of the Cosmos3 Edge reasoner checkpoint."""

    edge_reasoner_path: Path | None = None
    """Optional local Cosmos3 Edge reasoner snapshot, used instead of downloading it."""

    edge_action_chunk_size: pydantic.PositiveInt | None = None
    """Optional action chunk size override for a Cosmos3 Edge policy manifest."""

    max_shard_size_gib: pydantic.PositiveFloat = 5_000_000_000 / 1024**3
    """Maximum transformer safetensors shard size in GiB."""

    max_load_size_gib: pydantic.PositiveFloat = 480.0
    """Aggregate staging budget in GiB for whole tensors. Fragment streaming ignores this setting."""


class EdgePolicyMetadata(pydantic.BaseModel):
    """Policy metadata resolved from the Stage 1 Edge export."""

    action_chunk_size: pydantic.PositiveInt
    conditioning_fps: pydantic.PositiveFloat
    domain_name: str = pydantic.Field(min_length=1)


class SafetensorsIndexMetadata(pydantic.BaseModel):
    total_size: int = 0


class SafetensorsIndex(pydantic.BaseModel):
    metadata: SafetensorsIndexMetadata = pydantic.Field(default_factory=SafetensorsIndexMetadata)
    weight_map: dict[str, str] = pydantic.Field(default_factory=dict)

    def update(self, safetensors_path: Path, rel_path: str, exclude_key_prefixes: tuple[str, ...] = ()) -> None:
        with safetensors_path.open("rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_size).decode("utf-8"))

        for name, info in header.items():
            if name == "__metadata__":
                continue
            if name.startswith(exclude_key_prefixes):
                continue
            self.metadata.total_size += info["data_offsets"][1] - info["data_offsets"][0]
            if name in self.weight_map:
                raise ValueError(f"Key {name} already in weight map")
            self.weight_map[name] = rel_path

    def update_dir(self, safetensors_dir: Path, rel_path: str):
        for safetensors_path in safetensors_dir.glob("*.safetensors"):
            self.update(safetensors_path, f"{rel_path}/{safetensors_path.name}")


def _load_training_config_with_experiment_discovery(checkpoint_config: Any) -> Any:
    """Load the training config using automatic focused experiment discovery."""
    if checkpoint_config.config_file_type is not ConfigFileType.MODULE:
        return checkpoint_config.load_config()
    experiment_overrides = _normalize_dotlist_overrides(checkpoint_config.experiment_overrides)
    return load_config_with_experiment_discovery(
        checkpoint_config.config_file,
        checkpoint_config.experiment,
        overrides=experiment_overrides,
    )


def _local_tokenizer_file(path: str, config: dict[str, Any], directory: str) -> Path | None:
    """Resolve a configured tokenizer file, or return None to use its Hugging Face mirror."""
    uri = (
        path if Path(path).expanduser().is_absolute() else resolve_artifact_path(path, config.get("bucket_name") or "")
    )
    if uri.startswith("hf://"):
        uri = _download_hf_checkpoint(uri)
    elif uri.startswith("s3://"):
        credential = config.get("object_store_credential_path_pretrained")
        if not INTERNAL or not credential:
            return None
        try:
            uri = easy_io.copyfile_to_local(
                uri, directory, dst_type="dir", backend_args={"backend": "s3", "s3_credential_path": credential}
            )
        except (OSError, ValueError, RuntimeError):
            log.warning(f"Could not download tokenizer {uri} from S3. Using the Hugging Face mirror.")
            return None
    local_path = Path(uri).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {local_path}")
    return local_path


def _prepare_tokenizers(
    tokenizer_sources: Any, model_config: dict[str, Any], directory: str
) -> tuple[Path | None, Path | None, Path | None]:
    video_path = None
    video = tokenizer_sources.get("tokenizer") or {}
    video_weights = video.get("vae_path")
    if isinstance(video_weights, str) and Path(video_weights).name == "Wan2.2_VAE.pth":
        video_path = _local_tokenizer_file(video_weights, video, directory)

    if not model_config["sound_gen"]:
        return video_path, None, None

    sound = tokenizer_sources.get("sound_tokenizer")
    if sound is not None:
        weights = sound["avae_path"]
        config = sound.get("avae_config_path") or os.path.splitext(weights)[0] + ".json"
        sound_path = _local_tokenizer_file(weights, sound, directory)
        if sound_path is not None:
            sound_config_path = _local_tokenizer_file(config, sound, directory)
            if sound_config_path is not None:
                return video_path, sound_path, sound_config_path

    sound_tokenizer_dir, sound_tokenizer_name = model_config["sound_tokenizer"]["avae_path"].rsplit("/", 1)
    sound_tokenizer_uri = sanitize_uri(resolve_artifact_path(sound_tokenizer_dir, "bucket"))
    sound_tokenizer_checkpoint = CheckpointConfig.maybe_from_uri(sound_tokenizer_uri)
    assert sound_tokenizer_checkpoint is not None
    sound_tokenizer_local = Path(sound_tokenizer_checkpoint.hf.download())
    # HF-published checkpoints ship sound_tokenizer/ in the diffusers layout
    # (config.json + diffusion_pytorch_model.safetensors), which the converter
    # consumes directly; fall back to the legacy AVAE file pair named by the
    # model config's avae_path.
    sound_path = sound_tokenizer_local / "diffusion_pytorch_model.safetensors"
    sound_config_path = sound_tokenizer_local / "config.json"
    if not sound_path.is_file():
        sound_path = sound_tokenizer_local / sound_tokenizer_name
        sound_config_path = sound_path.with_suffix(".json")
    return video_path, sound_path, sound_config_path


def _initialize_distributed_conversion(args: Args) -> tuple[int, int]:
    """Initialize the CPU process group used to partition transformer shards."""
    rank = get_rank()
    world_size = get_world_size()
    if world_size > 1 and args.config_only:
        raise ValueError("Distributed conversion does not support --config-only.")
    if world_size == 1:
        return rank, world_size

    if not dist.is_available():
        raise RuntimeError("PyTorch distributed support is required for multi-process conversion.")
    if not dist.is_initialized():
        timeout_seconds = int(os.environ.get("COSMOS_EXPORT_TIMEOUT_SEC", "7200"))
        dist.init_process_group(
            backend="gloo",
            init_method="env://",
            timeout=timedelta(seconds=timeout_seconds),
        )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    log.info(
        f"Distributed Diffusers conversion initialized with {world_size} CPU workers",
        rank0_only=False,
    )
    return rank, world_size


def _write_diffusers_weight_index(output_path: Path) -> None:
    """Write the root index over Diffusers component shards."""
    index = SafetensorsIndex()
    index.update_dir(output_path / "transformer", "transformer")
    vision_encoder_path = output_path / "vision_encoder/model.safetensors"
    if vision_encoder_path.is_file():
        index.update(vision_encoder_path, "vision_encoder/model.safetensors")
    index.update_dir(output_path / REASONER_AUDIO_SUBFOLDER, REASONER_AUDIO_SUBFOLDER)
    (output_path / "model.safetensors.index.json").write_text(index.model_dump_json(indent=2))


def _is_edge_model_config(model_dict: dict[str, Any]) -> bool:
    """Return whether a model config uses the Nemotron Cosmos3 Edge backbone."""
    config = model_dict.get("config", {})
    vlm_config = config.get("vlm_config", {})
    pretrained_weights = vlm_config.get("pretrained_weights", {})
    model_instance = vlm_config.get("model_instance", {})
    return bool(
        pretrained_weights.get("checkpoint_format") == "nemotron_3_dense_vl"
        or "Nemotron3" in str(model_instance.get("_target_", ""))
    )


def _require_multiview_export_metadata(source_config: dict[str, Any]) -> None:
    """Reject models whose rig embeddings or attention need metadata the plain export cannot carry."""
    is_multiview_attention = source_config.get("joint_attn_implementation") == "multiview"
    if (source_config.get("diffusion_expert_config") or {}).get("num_view_embeddings") and not is_multiview_attention:
        # Without the sensor-row mapping and LiDAR VAE metadata, deployment cannot use the rig embeddings.
        raise ValueError(
            "Models with rig view embeddings and joint_attn_implementation="
            f"{source_config.get('joint_attn_implementation')!r} need sensor-embedding and LiDAR deployment metadata, "
            "which the current multiview export cannot produce: --backbone-type cosmos3_multiview supports only "
            "joint_attn_implementation='multiview'."
        )
    if is_multiview_attention:
        raise ValueError(
            "Complete HF multiview export metadata is required. Run export_model.py first to generate "
            "multiview deployment metadata, then convert the resulting HF directory."
        )


def _load_edge_policy_metadata(checkpoint_path: Path) -> EdgePolicyMetadata:
    """Load policy metadata emitted by the config-driven Stage 1 export."""
    metadata_path = checkpoint_path / "checkpoint.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "Cosmos3 Edge conversion requires the Stage 1 export checkpoint.json; "
            f"no metadata file was found at {metadata_path}."
        )

    checkpoint_metadata = deserialize_config_dict(metadata_path)
    policy_metadata = checkpoint_metadata.get("policy")
    if not isinstance(policy_metadata, dict):
        raise ValueError(
            "Cosmos3 Edge checkpoint.json is missing `policy` metadata. Re-export the DCP checkpoint with "
            "export_model.py so action_chunk_size, conditioning_fps, and domain_name come from the experiment config."
        )
    try:
        return EdgePolicyMetadata.model_validate(policy_metadata)
    except pydantic.ValidationError as exc:
        raise ValueError("Invalid Cosmos3 Edge policy metadata in checkpoint.json.") from exc


# Modular pipeline / blocks classes keyed by whether the export is distilled.
# The distilled variant samples on a fixed schedule with guidance baked into the
# weights; the base variant uses the standard Cosmos3 omni blocks.
MODULAR_PIPELINE_CLASSES = {
    False: ("Cosmos3OmniModularPipeline", "Cosmos3OmniBlocks"),
    True: ("Cosmos3DistilledModularPipeline", "Cosmos3DistilledBlocks"),
}


def _write_modular_model_index(output_path: Path, repo_id: str) -> None:
    """Write modular_model_index.json next to the task-based model_index.json.

    Component classes (tokenizer, scheduler, vae, transformer) are derived from
    the already-written model_index.json rather than hardcoded, so the modular
    index always matches whatever the pipeline save produced (e.g. UniPC vs.
    FlowMatchEuler scheduler, slow vs. fast tokenizer). The distilled vs. base
    pipeline/blocks classes are selected from the exported scheduler config.

    Note: the distilled modular pipeline classes are not yet in a released
    diffusers version (they ship via the modular Cosmos3 PR), so `_diffusers_version`
    is copied from the pipeline save rather than asserted, and the classes are only
    referenced by name here — loading the result requires a diffusers build that
    provides them.
    """
    model_index = json.loads((output_path / "model_index.json").read_text())

    # Distilled checkpoints register `fixed_step_sampler_config` on the scheduler.
    scheduler_config_path = output_path / "scheduler" / "scheduler_config.json"
    is_distilled = False
    distilled_sigmas = None
    if scheduler_config_path.is_file():
        scheduler_config = json.loads(scheduler_config_path.read_text())
        fixed_step_cfg = scheduler_config.get("fixed_step_sampler_config")
        is_distilled = fixed_step_cfg is not None
        if fixed_step_cfg and fixed_step_cfg.get("t_list"):
            distilled_sigmas = [float(s) for s in fixed_step_cfg["t_list"]]

    pipeline_class, blocks_class = MODULAR_PIPELINE_CLASSES[is_distilled]

    modular_index: dict[str, Any] = {
        "_blocks_class_name": blocks_class,
        "_class_name": pipeline_class,
        "_diffusers_version": model_index.get("_diffusers_version"),
        "is_distilled": is_distilled,
    }
    if is_distilled:
        # diffusers distilled modular pipeline reads its fixed sampling schedule from this pipeline config rather
        # than off the scheduler; `scheduler_config.json` keeps `fixed_step_sampler_config` for non-modular
        # consumers (e.g. vllm-omni).
        modular_index["distilled_sigmas"] = distilled_sigmas

    for name, value in model_index.items():
        # Keep only saved components: [library, class] pairs with non-null entries.
        # Skips meta keys (_class_name, ...) and unset components ([null, null]).
        if name.startswith("_"):
            continue
        if not (isinstance(value, list) and len(value) == 2):
            continue
        library, class_name = value
        if library is None or class_name is None:
            continue
        modular_index[name] = [
            library,
            class_name,
            {
                "pretrained_model_name_or_path": repo_id,
                "subfolder": name,
                "type_hint": [library, class_name],
                "variant": None,
            },
        ]

    (output_path / "modular_model_index.json").write_text(json.dumps(modular_index, indent=2) + "\n")
    log.info(f"Wrote modular_model_index.json ({pipeline_class}, is_distilled={is_distilled}).")


def _refuse_existing_weights(output_path: Path) -> None:
    if next(output_path.rglob("*.safetensors*"), None) is not None:
        raise FileExistsError(f"Checkpoint weights already exist in {output_path}; use a new output directory.")


def _copy_bundled_lidar_vae(checkpoint_path: Path, output_path: Path) -> bool:
    bundle = checkpoint_path / LIDAR_VAE_SUBFOLDER
    if not bundle.is_dir():
        return False
    shutil.copytree(bundle, output_path / LIDAR_VAE_SUBFOLDER, dirs_exist_ok=True)
    return True


def _write_bimanual_transformer_metadata(source_config: dict[str, Any], output_path: Path) -> None:
    key = "cosmos3_nano_sim_bimanual"
    metadata = source_config.get(key)
    if metadata is None:
        return
    if not isinstance(metadata, dict) or not isinstance(metadata.get("conditioning"), dict):
        raise ValueError("Invalid Bimanual action metadata in the source checkpoint config.")
    target = output_path / "transformer" / "config.json"
    config = deserialize_config_dict(target)
    if config.get(key) is not None and config[key] != metadata:
        raise ValueError("The generated transformer config contains conflicting Bimanual action metadata.")
    config[key] = metadata
    serialize_config_dict(config, target)


def convert_model_to_diffusers(args: Args) -> None:
    _refuse_existing_weights(args.output_path)
    rank, world_size = _initialize_distributed_conversion(args)
    register_checkpoints()
    checkpoint_config = args.checkpoint.build_checkpoint(checkpoints=OmniSetupOverrides.CHECKPOINTS)

    weights_path = checkpoint_config.download_checkpoint()
    checkpoint_path = weights_path
    is_raw_dcp = (weights_path / ".metadata").is_file()
    deployment_source = None
    use_ema_weights = True
    manifest_path = find_causal_manifest(Path(checkpoint_path))
    causal_manifest = load_causal_manifest(manifest_path) if manifest_path is not None else None
    sim_auto_manifest_path = find_sim_auto_manifest(Path(checkpoint_path))
    sim_auto_manifest = load_sim_auto_manifest(sim_auto_manifest_path) if sim_auto_manifest_path is not None else None
    if causal_manifest is not None and sim_auto_manifest is not None:
        raise ValueError(
            "A checkpoint cannot carry both Cosmos3-Nano-Sim-Bimanual and Cosmos3-Nano-Sim-Auto manifests."
        )
    hf_config_path = Path(checkpoint_path) / "config.json"
    exported_config = deserialize_config_dict(hf_config_path) if hf_config_path.is_file() else None
    training_config = None
    if exported_config is None or (is_raw_dcp and deployment_source is None):
        if checkpoint_config.config_file_type is ConfigFileType.MODULE:
            training_config = _load_training_config_with_experiment_discovery(checkpoint_config)
            model_dict = unstructure_config(training_config.model)
        else:
            model_dict = checkpoint_config.load_model_config_dict()
        backbone_type = ""
        multiview_config = None
    else:
        backbone_type = exported_config.get("backbone_type", "")
        if not isinstance(backbone_type, str):
            raise ValueError(f"Exported backbone_type must be a string, got {type(backbone_type).__name__}.")
        model_dict = load_model_config_from_hf_config(exported_config)
        multiview_config = None
        if backbone_type == COSMOS3_MULTIVIEW_BACKBONE_TYPE and sim_auto_manifest is not None:
            # The causal Sim-Auto student shares the multiview backbone but not the
            # bidirectional attention contract; its manifest replaces the multiview block.
            if exported_config.get("per_view_captions") is not True:
                raise ValueError("Cosmos3-Nano-Sim-Auto requires root per_view_captions=true.")
        elif backbone_type == COSMOS3_MULTIVIEW_BACKBONE_TYPE:
            if not isinstance(exported_config.get("per_view_captions"), bool):
                raise ValueError("Root config.per_view_captions must be boolean; re-export the checkpoint.")
            multiview_config = exported_config.get("multiview")
            if multiview_config is None:
                raise ValueError(
                    "Incomplete HF multiview export: multiview metadata is required. Re-export through DCP -> HF -> Diffusers."
                )
            if exported_config["per_view_captions"] is not True:
                raise ValueError("Cosmos3-Nano-Transfer-Auto requires root per_view_captions=true.")
            validate_multiview_attention_metadata(multiview_config, model_dict)
    public_model_config = build_public_export_model_config(model_dict)
    if multiview_config is None and sim_auto_manifest is None:
        _require_multiview_export_metadata(model_dict["config"])
    sensor_sources = deployment_source.get("sensor_tokenizer_sources") if deployment_source is not None else None
    lidar_config = (sim_auto_manifest or multiview_config or {}).get("lidar")
    lidar_vae_source = None
    if lidar_config is not None and not args.config_only and sensor_sources is None:
        validate_lidar_vae_destination(args.output_path)
        lidar_vae_source = validate_lidar_vae(Path(checkpoint_path), lidar_config)
    radar_config = (multiview_config or {}).get("radar")
    if model_dict["config"].get("radar_state_ch") is not None and radar_config is None:
        raise ValueError("Missing radar deployment metadata. Re-export the source checkpoint with export_model.py.")
    radar_vae_source = None
    if radar_config is not None and not args.config_only and sensor_sources is None:
        radar_vae_source = Path(checkpoint_path) / RADAR_VAE_SUBFOLDER
        radar_config_path = radar_vae_source / "config.json"
        if not radar_config_path.is_file() or not (radar_vae_source / RADAR_VAE_WEIGHTS).is_file():
            raise ValueError("Incomplete radar VAE bundle. Re-export the source checkpoint with export_model.py.")
        codec_config = load_json_object(radar_config_path)
        codec_config.pop("source_checkpoint", None)
        if codec_config != radar_config:
            raise ValueError("Radar VAE bundle disagrees with the exported multiview metadata.")

    sensor_vae_exports = []
    if sensor_sources is not None:
        # Each tokenizer is exported by a single rank and must load its weights locally.
        from unittest.mock import patch

        def save_lidar_vae() -> None:
            from importlib import import_module

            from cosmos_framework.configs.core.registry import locate

            assert sensor_sources is not None and lidar_config is not None
            tokenizer_class = locate(sensor_sources["lidar_tokenizer"]["_target_"])
            tokenizer_module = import_module(tokenizer_class.__module__)
            with patch.object(tokenizer_module, "TRAINING", False):
                export_lidar_vae(sensor_sources, args.output_path, lidar_config)

        def save_radar_vae() -> None:
            from cosmos_framework.runtime.manifests import radar_tokenizer
            from cosmos_framework.tools.export.radar_vae_export import export_configured_radar_vae

            assert sensor_sources is not None and radar_config is not None
            with patch.object(radar_tokenizer, "TRAINING", False):
                export_configured_radar_vae(sensor_sources["radar_tokenizer"], args.output_path, radar_config)

        if lidar_config is not None:
            sensor_vae_exports.append(save_lidar_vae)
        if radar_config is not None:
            sensor_vae_exports.append(save_radar_vae)

    is_edge_model = _is_edge_model_config(model_dict)
    if is_edge_model and world_size > 1:
        raise ValueError("Distributed conversion does not support Cosmos3 Edge conversion.")

    from cosmos_framework.tools.export import _convert_model_to_diffusers

    if is_edge_model and is_raw_dcp:
        raise ValueError(
            "Raw Cosmos3 Edge DCP cannot be converted directly. Run export_model.py first with the experiment "
            "config, then pass the resulting HF directory to convert_model_to_diffusers.py."
        )

    if is_edge_model:
        if args.config_only:
            raise ValueError("Cosmos3 Edge conversion does not support --config-only.")
        if args.skip_vision_encoder:
            raise ValueError("Cosmos3 Edge conversion cannot skip the reasoner vision assets.")
        if not args.edge_include_reasoner:
            raise ValueError("Cosmos3 Edge conversion requires the pinned reasoner metadata and vision assets.")
        if not model_dict["config"]["action_gen"]:
            raise ValueError(
                f"Experiment {checkpoint_config.experiment!r} does not define an action-generation model recipe."
            )
        edge_policy_metadata = _load_edge_policy_metadata(Path(checkpoint_path))

        args.output_path.mkdir(parents=True, exist_ok=True)
        _convert_model_to_diffusers.convert_model_to_diffusers(
            _convert_model_to_diffusers.Args(
                checkpoint_path=Path(checkpoint_path),
                output=str(args.output_path),
                save_pipeline=True,
                dtype="bf16",
                include_reasoner=True,
                reasoner_repo_id=args.edge_reasoner_repo_id,
                reasoner_revision=args.edge_reasoner_revision,
                reasoner_path=args.edge_reasoner_path,
                max_shard_size_gib=args.max_shard_size_gib,
                max_load_size_gib=args.max_load_size_gib,
            )
        )
        # The published Edge repository follows the existing Diffusers layout:
        # its root index points at component shards, rather than at an
        # intermediate native Transformers `model.safetensors` file.
        _convert_model_to_diffusers._write_diffusers_safetensors_index(args.output_path)
        (args.output_path / "model.safetensors").unlink(missing_ok=True)
        _write_modular_model_index(args.output_path, repo_id=args.repo_id or args.output_path.name)

        serialize_config_dict(
            {
                "config_file": None,
                "experiment": None,
                "experiment_overrides": None,
                "policy": {
                    "action_chunk_size": (
                        args.edge_action_chunk_size
                        if args.edge_action_chunk_size is not None
                        else edge_policy_metadata.action_chunk_size
                    ),
                    "conditioning_fps": edge_policy_metadata.conditioning_fps,
                    "domain_name": edge_policy_metadata.domain_name,
                },
            },
            args.output_path / "checkpoint.json",
        )
        print(f"Saved diffusers checkpoint to {args.output_path}")
        return

    if rank == 0:
        args.output_path.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    supports_action = model_dict["config"]["action_gen"]
    supports_sound = model_dict["config"]["sound_gen"]
    if not supports_action:
        log.warning(
            "The checkpoint does not support action generation. For some checkpoints, like "
            "'Cosmos3-Super-Image2Video' it's fine, but make sure it's expected."
        )
    if not supports_sound:
        log.warning(
            "The checkpoint does not support sound generation. For some checkpoints, like "
            "'Cosmos3-Nano-Policy-DROID' it's fine, but make sure it's expected."
        )

    vlm_repository = model_dict["config"]["vlm_config"]["model_name"]
    vlm_include = ("*.jinja", "*.json", "*.txt")
    if args.vlm_checkpoint_path is not None and args.reasoner_checkpoint_cache_root is not None:
        raise ValueError("--vlm-checkpoint-path and --reasoner-checkpoint-cache-root are mutually exclusive.")
    # The Nano release bundles the tokenizer and trained vision tower under its public model ID.
    # Standalone reasoner checkpoints supplied by the caller retain their Qwen layout.
    bundled_nano = (
        vlm_repository == "nvidia/Cosmos3-Nano-Reasoner"
        and deployment_source is None
        and args.vlm_checkpoint_path is None
        and args.reasoner_checkpoint_cache_root is None
        and not model_dict["config"].get("exclude_reasoner_weights_from_checkpoint", False)
    )
    if bundled_nano:
        vlm_repository = "nvidia/Cosmos3-Nano"
        vlm_include = (
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "chat_template.*",
            "tokenizer.json",
            "tokenizer_config.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "merges.txt",
            "vocab.json",
        )
    resolved_vlm_checkpoint_path: Path | None = None
    if rank == 0:
        if args.vlm_checkpoint_path is not None:
            resolved_vlm_checkpoint_path = args.vlm_checkpoint_path.expanduser().absolute()
            if not resolved_vlm_checkpoint_path.is_dir():
                raise FileNotFoundError(
                    f"Local VLM checkpoint directory does not exist: {resolved_vlm_checkpoint_path}"
                )
        elif args.reasoner_checkpoint_cache_root is not None:
            if training_config is None:
                training_config = _load_training_config_with_experiment_discovery(checkpoint_config)
            training_model_dict = unstructure_config(training_config.model)
            reasoner_uri = training_model_dict["config"]["vlm_config"]["pretrained_weights"]["backbone_path"]
            resolved_vlm_checkpoint_path = resolve_reasoner_cache_path(
                reasoner_uri,
                args.reasoner_checkpoint_cache_root.expanduser().absolute(),
            )
            if not resolved_vlm_checkpoint_path.is_dir():
                raise FileNotFoundError(
                    f"Configured reasoner checkpoint is not present in the cache: {resolved_vlm_checkpoint_path}"
                )
        elif deployment_source is not None:
            resolved_vlm_checkpoint_path = Path(deployment_source["reasoner_checkpoint_path"])
            if not resolved_vlm_checkpoint_path.is_dir():
                raise FileNotFoundError(
                    f"Reasoner checkpoint directory from deployment metadata does not exist: "
                    f"{resolved_vlm_checkpoint_path}"
                )
        else:
            download_include = (*vlm_include, "*.safetensors") if is_raw_dcp and not args.config_only else vlm_include
            if bundled_nano and is_raw_dcp and not args.config_only:
                download_include = (*vlm_include, "model.safetensors.index.json", "vision_encoder/*")
            vlm_checkpoint = CheckpointDirHf(
                repository=vlm_repository,
                revision="main",
                include=download_include,
            )
            resolved_vlm_checkpoint_path = Path(vlm_checkpoint.download())
    if world_size > 1:
        resolved_vlm_paths = [str(resolved_vlm_checkpoint_path) if resolved_vlm_checkpoint_path is not None else None]
        dist.broadcast_object_list(resolved_vlm_paths, src=0)
        resolved_vlm_checkpoint_path = Path(resolved_vlm_paths[0]) if resolved_vlm_paths[0] is not None else None
    assert resolved_vlm_checkpoint_path is not None
    if deployment_source is not None:
        if Path(deployment_source["reasoner_checkpoint_path"]).resolve() != resolved_vlm_checkpoint_path.resolve():
            raise ValueError("The reasoner checkpoint differs from the deployment-only export's reasoner.")
    audio_source = (
        Path(checkpoint_path)
        if exported_config and exported_config.get("cosmos_audio")
        else resolved_vlm_checkpoint_path
    )
    audio_config = json.loads((audio_source / "config.json").read_text()).get("cosmos_audio")
    if not args.config_only:
        max_load_size_gib_per_worker = args.max_load_size_gib / world_size
        if world_size > 1 and rank == 0:
            plan = (
                "one pass per worker for streamed fragments"
                if deployment_source is not None
                else f"{max_load_size_gib_per_worker:.2f} GiB staging per worker"
            )
            log.info(f"Partitioning Diffusers transformer shards across {world_size} CPU workers with {plan}")
        with TemporaryDirectory(prefix="cosmos3-tokenizers-") if rank == 0 else nullcontext() as directory:
            prepare_tokenizers = None
            tokenizer_paths: list[Path | None] = [None, None, None]
            if directory is not None:
                tokenizer_sources = (
                    deployment_source.get("tokenizer_sources") if deployment_source is not None else None
                )
                if tokenizer_sources is None:
                    # Flat-HF exports resolve tokenizer assets through their Hugging Face mirrors.
                    tokenizer_sources = {}
                    if (
                        is_raw_dcp
                        and checkpoint_config.config_file_type is ConfigFileType.MODULE
                        and checkpoint_config.experiment
                    ):
                        if training_config is None:
                            training_config = _load_training_config_with_experiment_discovery(checkpoint_config)
                        tokenizer_sources = training_config.model.config

                def resolve_tokenizers() -> tuple[Path | None, Path | None, Path | None]:
                    return _prepare_tokenizers(tokenizer_sources, model_dict["config"], directory)

                if deployment_source is not None:
                    # Only rank 0 consumes these local paths. Download while UND shards are copied.
                    prepare_tokenizers = resolve_tokenizers
                else:
                    tokenizer_paths = list(resolve_tokenizers())
            if deployment_source is None and supports_sound and world_size > 1:
                dist.broadcast_object_list(tokenizer_paths, src=0)
            video_vae_path, sound_tokenizer_path, sound_tokenizer_config_path = tokenizer_paths
            _args = _convert_model_to_diffusers.Args(
                checkpoint_path=str(weights_path),
                output=str(args.output_path),
                save_pipeline=True,
                dtype="bf16",
                sound_tokenizer_path=str(sound_tokenizer_path) if sound_tokenizer_path else None,
                sound_tokenizer_config_path=str(sound_tokenizer_config_path) if sound_tokenizer_config_path else None,
                include_sound_tokenizer=supports_sound,
                vision_encoder_model=(
                    str(resolved_vlm_checkpoint_path) if is_raw_dcp and deployment_source is None else None
                ),
                skip_vision_encoder=args.skip_vision_encoder,
                distilled_scheduler=args.distilled_scheduler,
                reasoner_path=resolved_vlm_checkpoint_path if is_raw_dcp else None,
                max_shard_size_gib=args.max_shard_size_gib,
                max_load_size_gib=max_load_size_gib_per_worker,
                backbone_type=backbone_type,
            )
            _convert_model_to_diffusers.convert_model_to_diffusers(
                _args,
                model_dict=model_dict if is_raw_dcp else None,
                rank=rank,
                world_size=world_size,
                use_ema_weights=use_ema_weights,
                video_vae_path=video_vae_path,
                prepare_tokenizers=prepare_tokenizers,
                sensor_vae_exports=sensor_vae_exports,
                exclude_reasoner_weights_from_checkpoint=(
                    deployment_source["exclude_reasoner_weights_from_checkpoint"]
                    if deployment_source is not None
                    else None
                ),
            )
        audio_config = export_reasoner_audio(audio_source, args.output_path, rank=rank)
        if rank == 0 and lidar_vae_source is not None:
            shutil.copytree(lidar_vae_source, args.output_path / LIDAR_VAE_SUBFOLDER, dirs_exist_ok=True)
        elif rank == 0 and args.carry_lidar_vae and sensor_sources is None:
            _copy_bundled_lidar_vae(Path(checkpoint_path), args.output_path)
        if rank == 0 and radar_vae_source is not None:
            shutil.copytree(radar_vae_source, args.output_path / RADAR_VAE_SUBFOLDER, dirs_exist_ok=True)
        if multiview_config is not None and rank == 0:
            assert exported_config is not None
            assert exported_config.get("per_view_captions") is True
            write_multiview_diffusers_metadata(args.output_path, multiview_config, per_view_captions=True)
    if rank == 0:
        # Add vlm files
        for pattern in vlm_include:
            for p in resolved_vlm_checkpoint_path.glob(pattern):
                if p.name == "model.safetensors.index.json":
                    continue
                shutil.copy(p, args.output_path / p.name)

        # Add top-level config
        config_dict = deserialize_config_dict(args.output_path / "config.json")
        is_moe_reasoner = config_dict.get("text_config", {}).get("model_type") == "qwen3_vl_moe_text"
        config_dict["architectures"] = [
            "Cosmos3_5MoeForConditionalGeneration" if is_moe_reasoner else "Cosmos3ForConditionalGeneration"
        ]
        config_dict["model_type"] = "cosmos3_5" if is_moe_reasoner else "cosmos3_omni"
        if audio_config is not None:
            config_dict["cosmos_audio"] = audio_config
            config_dict.pop("auto_map", None)
        vision_config = config_dict.get("vision_config", {})
        if vision_config.get("model_type") == "qwen3_vl_moe":
            vision_config["model_type"] = "qwen3_vl_moe_vision"
        # vLLM's `_prepare_weights` breaks after the first pattern with any match, so
        # collapse to a single glob spanning both component subdirs. The unified
        # `model.safetensors.index.json` written below dedupes the consolidated shard.
        config_dict["allow_patterns_overrides"] = ["*/*.safetensors"]
        config_dict["model"] = public_model_config
        if args.carry_lidar_vae:
            relative_weights = Path(LIDAR_VAE_SUBFOLDER) / LIDAR_VAE_WEIGHTS
            tokenizer = (public_model_config.get("config") or {}).get("lidar_tokenizer")
            if isinstance(tokenizer, dict) and (args.output_path / relative_weights).is_file():
                tokenizer.update(
                    vae_path=str(relative_weights), bucket_name="", object_store_credential_path_pretrained=None
                )
        # This file is the VLM's config, copied in above; only the keys set here survive. Anything
        # else the export recorded at the top level is dropped, the caption layout included.
        if exported_config is not None:
            carry_exported_caption_metadata(config_dict, exported_config)
            if causal_manifest is None and "cosmos3_nano_sim_bimanual" in exported_config:
                config_dict["cosmos3_nano_sim_bimanual"] = exported_config["cosmos3_nano_sim_bimanual"]
                if not args.config_only:
                    _write_bimanual_transformer_metadata(exported_config, args.output_path)
        serialize_config_dict(config_dict, args.output_path / "config.json")

        if not args.config_only:
            # Add top-level index
            _write_diffusers_weight_index(args.output_path)

            # Modular pipeline index (for diffusers ModularPipeline.from_pretrained).
            # Written alongside the task-based model_index.json produced by the save.
            _write_modular_model_index(args.output_path, repo_id=args.repo_id or args.output_path.name)

        if causal_manifest is not None and not args.config_only:
            action_schema = action_schema_from_manifest(causal_manifest)
            if action_schema is not None:
                copy_action_contract_sources(
                    Path(checkpoint_path),
                    args.output_path,
                    action_schema,
                )
            apply_causal_manifest(args.output_path, causal_manifest)
        if sim_auto_manifest is not None and not args.config_only:
            apply_sim_auto_manifest(args.output_path, sim_auto_manifest)

        # Write checkpoint.json last so consumers can continue to use it as the
        # completion marker for the fully assembled Diffusers artifact.
        checkpoint_metadata_path = checkpoint_path / "checkpoint.json"
        if not checkpoint_metadata_path.is_file():
            checkpoint_metadata_path = checkpoint_path.parent / "checkpoint.json"
        shutil.copy(checkpoint_metadata_path, args.output_path / "checkpoint.json")
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        print(f"Saved diffusers checkpoint to {args.output_path}")


def main():
    args = tyro.cli(Args, description=__doc__, config=(tyro.conf.OmitArgPrefixes,))
    convert_model_to_diffusers(args)


if __name__ == "__main__":
    main()
