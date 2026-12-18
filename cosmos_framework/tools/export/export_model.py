# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Convert DCP checkpoint to Hugging Face model.

G2a route copy (2026-10-31, re-copied 2026-11-02 from legacy main packages/cosmos3/cosmos3/scripts/export_model.py @ 1e411d46cb9): import rewrites only,
except the declared adaptations marked "G2a": (1) weights are streamed from the DCP only -- the non-stream model-build branch,
``_complete_reasoner_weights_for_export`` (model-class only; the stream path covers an omitted reasoner via ``include_reasoner``;
the causal-manifest inventory check runs on the streamed shards) is dropped, while the pure config helpers of that branch
(``_ExportVideoTokenizer``, ``_build_export_model_dict``, ``_build_runtime_model_dict``, ``_normalize_tied_weight_keys_for_save``,
``_LEGACY_TIED_WEIGHT_SOURCE_CANDIDATES``) stay identical to legacy (unreached on the route, pinned by legacy's own tests); (2) the HF
config file is written by ``_write_hf_config_json`` instead of the retained ``Cosmos3OmniConfig``; (3) the base config ``_type``
strings come from ``distillation_export.legacy_target_string`` (route config homes differ); (4) ``_REPOSITORY_ROOT`` climbs six
levels from the route home instead of legacy's four; (5) ``_init_export_script`` returns early in an already-initialized process.
S3 input is legacy's: an ``s3://`` DCP is read through the checkpoint layer's ``S3StorageReader`` and
``--download-reasoner-checkpoint`` syncs the configured reasoner URI into the local export cache.
"""

import os
import shlex
import subprocess
import sys
import tempfile

from cosmos_framework.runtime.launch.script_init import init_script


def _init_export_script() -> None:
    """Initialize common script state without its GPU-oriented distributed setup.

    G2a route copy, declared adaptation: a process that already imported ``imaginaire`` (a shared test process on the assembled
    tree) keeps its state instead of hitting ``init_script``'s "must be called first" guard -- the CLI entry is always the first
    importer, so the script run initializes exactly as the original does.
    """
    if "imaginaire" in sys.modules:
        return
    torchrun_world_size = os.environ.get("WORLD_SIZE")
    os.environ["WORLD_SIZE"] = "1"
    try:
        init_script(
            env={"COSMOS_TRAINING": "1"},
            default_env={"COSMOS_DEVICE": "cpu"},
            cli=__name__ == "__main__",
        )
    finally:
        if torchrun_world_size is None:
            os.environ.pop("WORLD_SIZE", None)
        else:
            os.environ["WORLD_SIZE"] = torchrun_world_size


_init_export_script()

import copy
import inspect
import json
import shutil
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Callable, Literal

import attrs
import pydantic
import safetensors.torch
import torch
import torch.distributed as dist
import tyro
from torch.distributed.checkpoint.filesystem import FileSystemReader

from cosmos_framework.checkpoint.formats.checkpoint_readers import (
    DcpCheckpoint,
    MappedCheckpointSource,
    SafetensorsCheckpoint,
    build_mapped_tensor_sources,
    key_mapping,
    stream_safetensors_checkpoint,
)
from cosmos_framework.checkpoint.formats.diffusers_export import export_reasoner_audio
from cosmos_framework.checkpoint.formats.huggingface import (
    convert_weight_from_nemotron_vl_hf,
    convert_weight_from_qwen3_hf,
)
from cosmos_framework.checkpoint.loading import CheckpointConfig, CheckpointDirHf, sanitize_uri
from cosmos_framework.checkpoint.registrations import register_checkpoints
from cosmos_framework.checkpoint.storage.s3_filesystem import S3StorageReader
from cosmos_framework.configs.core.registry import convert_target_to_string
from cosmos_framework.configs.core.serialization import serialize_config_dict, unstructure_config
from cosmos_framework.inference.config.caption_layout import (
    PER_VIEW_CAPTION_TASK_KEY,
    PER_VIEW_CAPTIONS_KEY,
    per_view_caption_tasks,
    separate_view_text_caption_streams,
)
from cosmos_framework.inference.output_layout import single_output_dir
from cosmos_framework.inference.preprocessing.dataset_download import _download_with_s5cmd
from cosmos_framework.inference.preprocessing.requests import (
    CheckpointOverrides,
    CheckpointType,
    ConfigArgs,
    ConfigFileType,
    ParallelismOverrides,
    ResolvedPath,
    _normalize_dotlist_overrides,
    tyro_cli,
)
from cosmos_framework.runtime.launch.script_init import get_rank, get_world_size
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface
from cosmos_framework.tools.export.cosmos3_nano_sim_auto_export import (
    SIM_AUTO_ARTIFACT_KEY,
    SIM_AUTO_MANIFEST_FILENAME,
    build_sim_auto_manifest,
    write_sim_auto_manifest,
)
from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_action_contract import (
    derive_action_schema,
    write_action_contract_sources,
)
from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_export import (
    action_schema_from_manifest,
    assert_source_interactive_weights,
    build_causal_manifest,
    runtime_manifest,
    write_causal_manifest,
    write_expected_source_inventory,
)
from cosmos_framework.tools.export.distillation_export import (
    OmniMoTModel,
    build_student_checkpoint_metadata,
    legacy_target_string,
    resolve_student_base_model,
    resolve_vision_checkpoint_path,
    sanitize_student_model_config,
    sanitize_student_public_model_config,
)
from cosmos_framework.tools.export.export_config_utils import (
    load_config_with_experiment_discovery,
    resolve_reasoner_cache_path,
)
from cosmos_framework.tools.export.lidar_vae_export import (
    export_lidar_vae,
    validate_lidar_vae_destination,
)
from cosmos_framework.tools.export.multiview_export import (
    build_multiview_export_config,
    shared_slot_action_export_config,
)
from cosmos_framework.tools.export.public_model_config import (
    build_public_model_config,
    check_exported_model_config_is_current,
    model_config_uses_public_aliases,
    restore_model_config_from_public_model_config,
)
from cosmos_framework.tools.export.radar_vae_export import (
    export_configured_radar_vae,
    radar_model_declarations,
)

if TYPE_CHECKING:
    from cosmos_framework.configs.base.config import Config

_INTERNAL_VISUAL_PREFIX = "model.net.language_model.visual."
_EXPORTED_VISUAL_PREFIXES = ("model.visual.", "visual.")

_EDGE_REASONER_METADATA_FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
)
_EDGE_REASONER_INDEX_FILE = "model.safetensors.index.json"
_EDGE_REASONER_ASSET_DIR = "edge_reasoner"
# G2a (declared): the repository root from this file's route home (cosmos_framework/tools/export/, five levels
# down; legacy's scripts/ sits four levels down). The causal-manifest contract reads repository-relative sources under it.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_MAX_SHARD_SIZE = 5_000_000_000


def _is_edge_model_config(model_dict: dict[str, Any]) -> bool:
    """Return whether an experiment uses the Nemotron Cosmos3 Edge backbone."""
    config = model_dict.get("config", {})
    vlm_config = config.get("vlm_config", {})
    pretrained_weights = vlm_config.get("pretrained_weights", {})
    model_instance = vlm_config.get("model_instance", {})
    return bool(
        pretrained_weights.get("checkpoint_format") == "nemotron_3_dense_vl"
        or "Nemotron3" in str(model_instance.get("_target_", ""))
    )


def _excludes_reasoner_weights(model_dict: dict[str, Any]) -> bool:
    """Return whether the training DCP intentionally omits the reasoner tower."""
    return bool(model_dict.get("config", {}).get("exclude_reasoner_weights_from_checkpoint", False))


_LEGACY_TIED_WEIGHT_SOURCE_CANDIDATES = {
    "lm_head.weight": ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"),
}


def _normalize_tied_weight_keys_for_save(model: Any) -> None:
    """Convert legacy Transformers 4 tied-weight lists to the Transformers 5 mapping format."""
    for module in model.modules():
        tied_weight_keys = getattr(module, "_tied_weights_keys", None)
        if not isinstance(tied_weight_keys, list):
            continue

        normalized_keys = {}
        for target_name in tied_weight_keys:
            source_candidates = _LEGACY_TIED_WEIGHT_SOURCE_CANDIDATES.get(target_name)
            if source_candidates is None:
                raise RuntimeError(
                    f"Cannot convert legacy _tied_weights_keys entry {target_name!r} on "
                    f"{type(module).__name__} to the Transformers 5 mapping format."
                )
            for source_name in source_candidates:
                try:
                    module.get_parameter(source_name)
                except AttributeError:
                    continue
                normalized_keys[target_name] = source_name
                break
            else:
                raise RuntimeError(
                    f"Cannot find a source parameter for tied weight {target_name!r} on {type(module).__name__}; "
                    f"checked {source_candidates}."
                )

        # Transformers 4 iterates this collection and therefore also accepts a
        # mapping, while Transformers 5 requires `.keys()` and mapping values.
        setattr(module, "_tied_weights_keys", normalized_keys)


class _ExportVideoTokenizer(VideoTokenizerInterface):
    """Metadata-only video tokenizer used while exporting model weights.

    Stage 1 needs the tokenizer compression metadata to construct the network,
    but it never encodes or decodes media. Instantiating the configured VAE at
    this point would unnecessarily require the private VAE checkpoint and its
    object-store credentials.
    """

    def __init__(
        self,
        latent_ch: int,
        spatial_compression_factor: int,
        temporal_compression_factor: int,
        chunk_duration: int,
        causal: bool,
    ) -> None:
        self._latent_ch = latent_ch
        self._spatial_compression_factor = spatial_compression_factor
        self._temporal_compression_factor = temporal_compression_factor
        self._chunk_duration = chunk_duration
        self._causal = causal

    def reset_dtype(self) -> None:
        pass

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("The metadata-only export tokenizer cannot encode media.")

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("The metadata-only export tokenizer cannot decode media.")

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return 1 + (num_pixel_frames - 1) // self._temporal_compression_factor

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs: Any) -> int:
        del kwargs
        return (num_latent_frames - 1) * self._temporal_compression_factor + 1

    @property
    def spatial_compression_factor(self) -> int:
        return self._spatial_compression_factor

    @property
    def temporal_compression_factor(self) -> int:
        return self._temporal_compression_factor

    @property
    def spatial_resolution(self) -> int:
        return self._spatial_compression_factor

    @property
    def pixel_chunk_duration(self) -> int:
        return self._chunk_duration

    @property
    def latent_chunk_duration(self) -> int:
        return self.get_latent_num_frames(self._chunk_duration)

    @property
    def latent_ch(self) -> int:
        return self._latent_ch


def _build_export_model_dict(model_dict: dict[str, Any], *, skip_source_video_tokenizer: bool) -> dict[str, Any]:
    """Build the single-process runtime config used to materialize export weights."""
    export_model_dict = copy.deepcopy(model_dict)
    model_config = export_model_dict["config"]
    parallelism_config = model_config["parallelism"]
    parallelism_config.update(
        {
            "data_parallel_shard_degree": 1,
            "data_parallel_replicate_degree": 1,
            "context_parallel_shard_degree": 1,
            "cfg_parallel_shard_degree": 1,
        }
    )

    if not skip_source_video_tokenizer:
        return export_model_dict

    tokenizer_config = model_config["tokenizer"]
    model_config["tokenizer"] = {
        "_target_": convert_target_to_string(_ExportVideoTokenizer),
        "latent_ch": int(model_config["state_ch"]),
        "spatial_compression_factor": int(tokenizer_config.get("spatial_compression_factor", 16)),
        "temporal_compression_factor": int(tokenizer_config.get("temporal_compression_factor", 4)),
        "chunk_duration": int(tokenizer_config.get("chunk_duration", 93)),
        "causal": bool(tokenizer_config.get("causal", True)),
    }
    if model_config.get("lidar_tokenizer") is not None:
        model_config["lidar_tokenizer"] = {
            "_target_": convert_target_to_string(_ExportVideoTokenizer),
            "latent_ch": int(model_config["lidar_state_ch"]),
            "spatial_compression_factor": 16,
            "temporal_compression_factor": 1,
            "chunk_duration": 9,
            "causal": True,
        }
    return export_model_dict


def _build_runtime_model_dict(
    model_dict: dict[str, Any],
    *,
    skip_source_video_tokenizer: bool,
    reasoner_checkpoint_path: str | None,
) -> dict[str, Any]:
    """Build the model config used only while materializing export weights.

    This deep copy retains the configured reasoner long enough to redirect the
    runtime model to the already-resolved local snapshot. The separately
    serialized Hugging Face config is sanitized after this copy is built.
    """
    runtime_model_dict = (
        _build_export_model_dict(model_dict) if skip_source_video_tokenizer else copy.deepcopy(model_dict)
    )
    if reasoner_checkpoint_path is not None:
        pretrained_weights = runtime_model_dict["config"]["vlm_config"]["pretrained_weights"]
        pretrained_weights["enabled"] = True
        pretrained_weights["backbone_path"] = reasoner_checkpoint_path
        pretrained_weights["credentials_path"] = ""
        pretrained_weights["enable_gcs_patch_in_boto3"] = False
    return runtime_model_dict


def _sanitize_exported_reasoner_config(model_dict: dict[str, Any]) -> None:
    """Remove the pretrained reasoner source from a self-contained HF config."""
    config = model_dict["config"]
    config["exclude_reasoner_weights_from_checkpoint"] = False
    vlm_config = config["vlm_config"]
    pretrained_weights = vlm_config.get("pretrained_weights")
    if not isinstance(pretrained_weights, dict):
        return
    type_metadata = {key: pretrained_weights[key] for key in ("_type", "_target_") if key in pretrained_weights}
    vlm_config["pretrained_weights"] = {**type_metadata, "enabled": False}


def _config_value(config: Any, key: str) -> Any:
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def _dataset_config_value(dataset_config: Any, key: str) -> Any:
    value = _config_value(dataset_config, key)
    if value is not None:
        return value

    target = _config_value(dataset_config, "_target_") or _config_value(dataset_config, "_target")
    if target is None:
        return None
    try:
        parameter = inspect.signature(target).parameters.get(key)
    except (TypeError, ValueError):
        return None
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return None
    return parameter.default


def _build_edge_policy_metadata(training_config: Any) -> dict[str, Any]:
    """Resolve policy manifest fields from the action experiment config."""
    try:
        dataset_config = training_config.dataloader_train.dataloaders.action_data.dataloader.dataset
    except AttributeError as exc:
        raise ValueError(
            "Cosmos3 Edge export requires an action dataset config at "
            "dataloader_train.dataloaders.action_data.dataloader.dataset."
        ) from exc

    dataset_entries = _config_value(dataset_config, "list_of_datasets")
    if not dataset_entries:
        raise ValueError("Cosmos3 Edge export requires at least one action dataset entry.")

    metadata_by_dataset: list[dict[str, Any]] = []
    for entry in dataset_entries:
        action_dataset_config = _config_value(entry, "dataset")
        if action_dataset_config is None:
            raise ValueError("Cosmos3 Edge action dataset entries must define a dataset config.")

        target = _config_value(action_dataset_config, "_target_") or _config_value(action_dataset_config, "_target")
        action_chunk_size = _dataset_config_value(action_dataset_config, "chunk_length")
        conditioning_fps = _dataset_config_value(action_dataset_config, "fps")
        domain_name = _config_value(action_dataset_config, "embodiment_type")
        if domain_name is None and target is not None:
            domain_name = getattr(target, "EMBODIMENT_TYPE", None)

        if not isinstance(action_chunk_size, int) or isinstance(action_chunk_size, bool) or action_chunk_size <= 0:
            raise ValueError(
                "Cosmos3 Edge action dataset config must define a positive integer `chunk_length`, "
                f"got {action_chunk_size!r}."
            )
        if (
            not isinstance(conditioning_fps, (int, float))
            or isinstance(conditioning_fps, bool)
            or conditioning_fps <= 0
        ):
            raise ValueError(
                f"Cosmos3 Edge action dataset config must define a positive numeric `fps`, got {conditioning_fps!r}."
            )
        if not isinstance(domain_name, str) or not domain_name.strip():
            target_name = getattr(target, "__name__", repr(target))
            raise ValueError(
                "Cosmos3 Edge action dataset config must define `embodiment_type` or expose "
                f"`EMBODIMENT_TYPE`; dataset target is {target_name}."
            )

        metadata_by_dataset.append(
            {
                "action_chunk_size": action_chunk_size,
                "conditioning_fps": float(conditioning_fps),
                "domain_name": domain_name.strip(),
            }
        )

    metadata = metadata_by_dataset[0]
    for field in metadata:
        if any(dataset_metadata[field] != metadata[field] for dataset_metadata in metadata_by_dataset[1:]):
            raise ValueError(
                "Cosmos3 Edge checkpoint.json can represent only one action policy metadata value per field; "
                f"the configured datasets disagree on `{field}`."
            )
    return metadata


def _build_edge_processor_config(reasoner_path: Path) -> dict[str, Any]:
    """Build current Edge processor metadata from an older reasoner export."""
    image_config = _normalize_edge_preprocessor_config(
        json.loads((reasoner_path / "preprocessor_config.json").read_text()),
        processor_type_key="image_processor_type",
        processor_type="Cosmos3EdgeImageProcessor",
    )
    video_config = _normalize_edge_preprocessor_config(
        json.loads((reasoner_path / "video_preprocessor_config.json").read_text()),
        processor_type_key="video_processor_type",
        processor_type="Cosmos3EdgeVideoProcessor",
    )
    video_config["return_metadata"] = True
    return {"processor_class": "Cosmos3EdgeProcessor", "image_processor": image_config, "video_processor": video_config}


def _normalize_edge_preprocessor_config(
    config: dict[str, Any],
    processor_type_key: str,
    processor_type: str,
) -> dict[str, Any]:
    """Map legacy reasoner preprocessing metadata to the native Edge processor."""
    normalized_config = copy.deepcopy(config)
    normalized_config.pop("auto_map", None)
    normalized_config["processor_class"] = "Cosmos3EdgeProcessor"
    normalized_config[processor_type_key] = processor_type
    return normalized_config


def _copy_edge_reasoner_assets(reasoner_path: Path, output_dir: Path) -> None:
    """Embed the Edge reasoner metadata and vision assets in the exported model."""
    index_path = reasoner_path / _EDGE_REASONER_INDEX_FILE
    if not index_path.is_file():
        raise FileNotFoundError(f"Edge reasoner index not found: {index_path}")
    reasoner_index = json.loads(index_path.read_text())
    source_weight_map = reasoner_index.get("weight_map", {})
    vision_keys = {key for key in source_weight_map if key.startswith(("model.visual.", "model.projector."))}
    if not vision_keys:
        raise ValueError(f"Edge reasoner contains no visual/projector tensors: {index_path}")
    vision_shards = {source_weight_map[key] for key in vision_keys}
    if len(vision_shards) != 1:
        raise ValueError(f"Edge reasoner visual/projector tensors span multiple shards: {sorted(vision_shards)}")
    reasoner_shards = {str(shard) for shard in source_weight_map.values()}

    output_reasoner_path = output_dir / _EDGE_REASONER_ASSET_DIR
    output_reasoner_path.mkdir(parents=True, exist_ok=True)
    required_files = tuple(
        filename
        for filename in _EDGE_REASONER_METADATA_FILES + (_EDGE_REASONER_INDEX_FILE,)
        if filename != "processor_config.json"
    )
    missing_files = [filename for filename in required_files if not (reasoner_path / filename).is_file()]
    if missing_files:
        raise FileNotFoundError(f"Edge reasoner is missing required self-contained export files: {missing_files}")
    for filename in required_files:
        source_path = reasoner_path / filename
        shutil.copy2(source_path, output_reasoner_path / filename)
    _save_json(
        _normalize_edge_preprocessor_config(
            json.loads((reasoner_path / "preprocessor_config.json").read_text()),
            processor_type_key="image_processor_type",
            processor_type="Cosmos3EdgeImageProcessor",
        ),
        output_reasoner_path / "preprocessor_config.json",
    )
    _save_json(
        _normalize_edge_preprocessor_config(
            json.loads((reasoner_path / "video_preprocessor_config.json").read_text()),
            processor_type_key="video_processor_type",
            processor_type="Cosmos3EdgeVideoProcessor",
        )
        | {"return_metadata": True},
        output_reasoner_path / "video_preprocessor_config.json",
    )
    processor_config_path = reasoner_path / "processor_config.json"
    if processor_config_path.is_file():
        shutil.copy2(processor_config_path, output_reasoner_path / processor_config_path.name)
    else:
        _save_json(_build_edge_processor_config(reasoner_path), output_reasoner_path / "processor_config.json")
    missing_shards = [shard for shard in reasoner_shards if not (reasoner_path / shard).is_file()]
    if missing_shards:
        raise FileNotFoundError(f"Edge reasoner weight shards not found: {missing_shards}")
    for shard in sorted(reasoner_shards):
        source_shard_path = reasoner_path / shard
        destination_shard_path = output_reasoner_path / shard
        destination_shard_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_shard_path, destination_shard_path)
    vision_shard = next(iter(vision_shards))

    _save_json(
        {
            "format": "cosmos3_edge_two_stage",
            "reasoner_dir": _EDGE_REASONER_ASSET_DIR,
            "reasoner_index": _EDGE_REASONER_INDEX_FILE,
            "reasoner_shards": sorted(reasoner_shards),
            "vision_shard": vision_shard,
        },
        output_dir / "edge_export.json",
    )


def _save_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_hf_config_json(model_dict: dict[str, Any], output_dir: Path) -> None:
    """G2a route copy, declared adaptation: what ``Cosmos3OmniConfig(model=model_dict).save_pretrained(output_dir)`` wrote.

    The legacy HF config class (``Cosmos3OmniConfig`` in the retained legacy ``model.py``) restores public aliases on construction and re-publishes them in
    ``to_dict``; ``PretrainedConfig.save_pretrained`` then writes the diff dict (``auto_map`` / ``model`` / ``model_type`` /
    ``transformers_version``) as ``json.dumps(indent=2, sort_keys=True) + "\n"``. ``export_model`` rewrites this file afterwards
    through ``serialize_config_dict``; the byte-identity of the final ``config.json`` against the legacy tool is the proof.
    """
    import transformers

    check_exported_model_config_is_current(model_dict)
    public = model_config_uses_public_aliases(model_dict)
    stored = restore_model_config_from_public_model_config(model_dict) if public else model_dict
    payload = {
        # The exported snapshot's public auto_map names the released ``cosmos3`` package (what legacy's
        # ``Cosmos3OmniConfig.save_pretrained`` writes), not a path inside this repository.
        "auto_map": {
            "AutoConfig": "cosmos3.model.Cosmos3OmniConfig",  # rw13-n: legacy-name -- exported document contract
            "AutoModel": "cosmos3.model.Cosmos3OmniModel",  # rw13-n: legacy-name -- exported document contract
        },
        "model": build_public_model_config(stored) if public else stored,
        "model_type": "cosmos3_omni",
        "transformers_version": transformers.__version__,
    }
    (output_dir / "config.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _coerce_to_base_model(model_dict: dict[str, Any]) -> None:
    """For distillation training configs, rewrite the target to the matching base
    model so the exported checkpoint only contains the student network.

    Temporally-causal students (Self-Forcing / teacher-forcing recipes) project
    onto the causal base instead of OmniMoTModel; see
    ``resolve_student_base_model``. The class lookup lives on the projects side
    because this package must not import the internal interactive tree.
    """
    base_model, base_config = resolve_student_base_model(model_dict, default_base_model=OmniMoTModel)

    target = model_dict.get("_target_", "")
    base_model_target = legacy_target_string(base_model)  # a stand-in: its legacy path is not to be located
    if target != base_model_target:
        log.info(f"Overriding model target from {target} to {base_model.__name__} for export")

    config = model_dict["config"]
    typed_action_source = None
    if shared_slot_action_export_config(config) is not None:
        streams = config["network_config_kwargs"]["cam_uva_action_streams"]
        # The base model sanitizer removes the CAM UVA node. Keep only the plain values Stage 2 needs
        # to identify these weights; the original training class is not a dependency of the artifact.
        typed_action_source = {
            "projector_layout": streams["projector_layout"],
            "stream_input_widths": dict(streams["stream_input_widths"]),
            "type_id_aliases": {str(key): name for key, name in streams.get("type_id_aliases", {}).items()},
        }
    sanitize_student_model_config(
        model_dict,
        base_model_target=base_model_target,
        base_config_type=legacy_target_string(base_config),  # G2a: the legacy _type string (route home differs)
        base_config_field_names={field.name for field in attrs.fields(base_config)},
    )
    if typed_action_source is not None:
        config["network_config_kwargs"] = {"cam_uva_action_streams": typed_action_source}


class Args(ParallelismOverrides):
    checkpoint: CheckpointOverrides = CheckpointOverrides.model_construct()
    output_dir: Annotated[ResolvedPath, tyro.conf.arg(aliases=("-o",))]
    """Output model directory."""
    config_only: bool = False
    """If True, only export config."""
    student_only_checkpoint_metadata: bool = False
    """If True, emit portable public model aliases and omit source paths and credentials."""
    vit: bool = True
    """If True, export ViT weights."""
    vit_checkpoint_path: ResolvedPath | None = None
    """Optional local Hugging Face checkpoint directory containing ViT weights."""
    download_reasoner_checkpoint: bool = False
    """Download the reasoner URI declared by the model config into the local export cache."""
    reasoner_checkpoint_cache_root: ResolvedPath | None = None
    """Cache root under which the configured reasoner URI path is stored."""
    edge_reasoner_path: ResolvedPath | None = None
    """Optional local pinned Cosmos3 Edge reasoner snapshot to embed in the export."""
    backbone_type: str = ""
    """Optional deployment backbone type included in the exported config when non-empty."""
    stream_weights: bool = True
    """Stream weights without constructing the full model. Disable only for compatibility testing."""
    max_load_size_gib: float = 480.0
    """Maximum aggregate tensor payload per load window across export workers."""
    skip_source_video_tokenizer: bool = True
    """For model-backed export, build from tokenizer metadata without loading the private source VAE."""
    cosmos3_nano_sim_bimanual: bool = False
    """Export Cosmos3-Nano-Sim-Bimanual or Cosmos3-Nano-Sim-Transfer, selected by checkpoint conditioning."""
    cosmos3_nano_sim_bimanual_window_frames: pydantic.PositiveInt | None = None
    """Explicit sliding KV window override; unbounded experiments otherwise export full-history intent."""
    cosmos3_nano_sim_bimanual_add_embodiments: list[Literal["agibotworld", "camera_pose"]] = pydantic.Field(
        default_factory=list
    )
    """Embodiments to add to the exported action contract when absent from the experiment."""
    cosmos3_nano_sim_bimanual_camera_translation_scale: pydantic.PositiveFloat = 10.0
    """Translation scale for an export-added camera_pose embodiment."""
    cosmos3_nano_sim_bimanual_camera_rotation_scale: pydantic.PositiveFloat = 1.0
    """Rotation scale for an export-added camera_pose embodiment."""
    cosmos3_nano_sim_bimanual_camera_inference_profile: Literal["cookbook"] | None = None
    """Explicit anchored/global-asinh inference override, recorded separately from training provenance."""
    cosmos3_nano_sim_auto: bool = False
    """Export Cosmos3-Nano-Sim-Auto (rolling causal multiview student) from a Stage 3 student selector.

    Pass the reference rolling inference overrides with ``--experiment-overrides``
    (``model.config.rolling_kv_cache_chunks``, ``rolling_kv_sink_chunks`` and ``rolling_prompt_policy``).
    """
    cosmos3_nano_sim_auto_text_cache_max_len: pydantic.PositiveInt = 16384
    """UND token capacity reserved per session for every camera's sink and caption documents.

    vLLM-Omni rejects requests whose framed per-camera captions exceed it; the reference has no such limit.
    """
    bundle_lidar_vae: bool = True
    """A LiDAR model's export always carries its VAE under 'lidar_vae/'; the switch exists so the published
    '--bundle-lidar-vae' command runs unchanged, and '--no-bundle-lidar-vae' is rejected for such a model."""
    per_view_captions: Literal["auto", "on", "off"] = "auto"
    """How the per-view caption layout is recorded in the exported config.json: 'auto' derives it from the training
    dataloaders (a config without dataloaders, e.g. a prepared student config, records 'per_view_captions: false');
    'on' / 'off' record it explicitly."""
    per_view_caption_task: str | None = None
    """Explicit per-view tokenizer task to record (e.g. 'av_joint_camera_lidar_transfer'); requires per-view captions."""
    verify: bool = False
    verify_base: str | None = None
    """The published snapshot (Hub repository or local directory) the training started from; ``--verify`` passes it to
    the inference subprocess as ``--flat-export-base`` so the flat export is completed with that snapshot's frozen
    components. Without it the inference entry takes the published snapshot of the reasoner the exported document
    names, and the verification fails when the document names none."""
    """Smoke-test the finished export on this node's GPU through 'scripts.inference' (one tiny generation sample, plus a
    reasoner-image sample when the exported reasoner can see). A failure exits non-zero and keeps the export."""


def _load_saved_training_config(checkpoint_args: ConfigArgs) -> "Config":
    """Structure the ``config.yaml`` a training run writes next to its checkpoints back into the training ``Config``.

    The export reads the training config as an object (``.model`` for the exported weights, the dataloaders for the
    caption layout and the Edge policy metadata), so the saved document is structured whole rather than projected onto
    the inference view. The dotlist overrides are merged first, as the MODULE route applies them.
    """
    from omegaconf import OmegaConf

    from cosmos_framework.configs.base.config import Cosmos3Config
    from cosmos_framework.configs.core.serialization import deserialize_config_dict, structure_config
    from cosmos_framework.inference.config.document import INFERENCE_CONFIG_FORMAT

    config_file = Path(checkpoint_args.config_file)
    document = deserialize_config_dict(config_file)
    if document.get("format") == INFERENCE_CONFIG_FORMAT or not isinstance(document.get("model"), dict):
        raise ValueError(
            f"{config_file} is not a training configuration. Pass the config.yaml a training run wrote next to its "
            "checkpoints, or a config module with --experiment."
        )
    overrides = _normalize_dotlist_overrides(checkpoint_args.experiment_overrides)
    if overrides:
        merged = OmegaConf.merge(OmegaConf.create(document), OmegaConf.from_dotlist(overrides))
        document = OmegaConf.to_container(merged, resolve=False)
    # `scripts.train` saves the composed root without a type tag; `scripts.training.train_yaml` tags it. Both compose
    # the Cosmos3 root, which is therefore the default.
    return structure_config(document, document.get("_type", Cosmos3Config), invalid="warn")


def _load_export_config(checkpoint_args: ConfigArgs) -> "Config":
    """Load the selected export recipe without registering unrelated training recipes."""
    if checkpoint_args.config_file_type is not ConfigFileType.MODULE:
        return _load_saved_training_config(checkpoint_args)
    experiment_overrides = _normalize_dotlist_overrides(checkpoint_args.experiment_overrides)
    return load_config_with_experiment_discovery(
        checkpoint_args.config_file,
        checkpoint_args.experiment,
        overrides=experiment_overrides,
    )


def _download_s3_reasoner_checkpoint(
    uri: str,
    model_dict: dict[str, Any],
    cache_dir: Path | None,
) -> Path:
    """Download an S3 reasoner checkpoint into the standard local export cache."""
    pretrained_weights = model_dict["config"]["vlm_config"]["pretrained_weights"]
    credentials_path = Path(pretrained_weights["credentials_path"])
    if not credentials_path.is_absolute() and not credentials_path.is_file():
        credentials_path = _REPOSITORY_ROOT / credentials_path

    local_dir = resolve_reasoner_cache_path(uri, cache_dir)
    log.info(f"Downloading reasoner checkpoint from {uri} to {local_dir}")
    _download_with_s5cmd(uri, local_dir, credentials_path)
    return local_dir


def _initialize_export_process_group(args: Args) -> tuple[int, int]:
    """Initialize a CPU-only process group for torchrun export workers."""
    rank = get_rank()
    world_size = get_world_size()
    if world_size > 1 and (args.config_only or not args.stream_weights):
        raise ValueError("Distributed export supports streamed weight export only.")
    if world_size == 1:
        return rank, world_size

    if not dist.is_available():
        raise RuntimeError("PyTorch distributed support is required for multi-process export.")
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
        f"Distributed CPU export initialized with {world_size} workers; GPUs are not used",
        rank0_only=False,
    )
    return rank, world_size


def _load_safetensor_weights(model_dir: Path, predicate: Callable[[str], bool]) -> dict[str, Any]:
    """Load weights from a safetensors file."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        shards = {v for k, v in weight_map.items() if predicate(k)}
        vision_weights = {}
        for shard in shards:
            tensors = safetensors.torch.load_file(model_dir / shard)
            vision_weights.update({k: v for k, v in tensors.items() if predicate(k)})
    else:
        tensors = safetensors.torch.load_file(model_dir / "model.safetensors")
        vision_weights = {k: v for k, v in tensors.items() if predicate(k)}
    return vision_weights


def _select_visual_checkpoint_tensors(tensor_names: list[str]) -> tuple[str, list[str]]:
    """Select one supported visual prefix without mixing duplicate keyspaces."""
    matches = {
        prefix: [name for name in tensor_names if name.startswith(prefix)] for prefix in _EXPORTED_VISUAL_PREFIXES
    }
    populated = [(prefix, names) for prefix, names in matches.items() if names]
    if len(populated) > 1:
        raise ValueError(
            "Vision checkpoint mixes both supported key prefixes; provide one unambiguous visual tensor keyspace."
        )
    if not populated:
        return "", []
    return populated[0]


def _rewrite_visual_fqns_for_vfm(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Map HF visual tower FQNs to OmniMoTModel's internal visual tower FQNs."""
    source_prefix, vision_names = _select_visual_checkpoint_tensors(list(state_dict))
    if not vision_names:
        return state_dict
    remapped_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith(source_prefix):
            key = _INTERNAL_VISUAL_PREFIX + key[len(source_prefix) :]
        remapped_state_dict[key] = value
    return remapped_state_dict


def _stream_model_weights(
    *,
    storage_reader: FileSystemReader | S3StorageReader,
    output_dir: Path,
    use_ema_weights: bool,
    reasoner_path: Path | None,
    checkpoint_format: str | None,
    include_reasoner: bool,
    include_vision: bool,
    max_load_size: int,
    rank: int,
    world_size: int,
) -> None:
    """Stream a DCP and optional HF reasoner into standard HF Safetensors shards."""
    if rank == 0:
        existing_weights = sorted(output_dir.glob("model*.safetensors"))
        existing_index = output_dir / "model.safetensors.index.json"
        # Match save_pretrained overwrite semantics and remove stale shards from a
        # previous export whose shard count may differ from the new checkpoint.
        for path in existing_weights:
            path.unlink()
        existing_index.unlink(missing_ok=True)
    if world_size > 1:
        dist.barrier()

    checkpoint_sources: list[MappedCheckpointSource] = []
    checkpoint = DcpCheckpoint(
        storage_reader,
        use_ema_weights=use_ema_weights,
    )
    log.info(f"Streaming DCP weights from {checkpoint.prefix}")
    checkpoint_sources.append(
        MappedCheckpointSource(
            checkpoint.tensor_names,
            checkpoint.metadata,
            checkpoint.load,
            key_mapping(lambda source_name: "model.net." + checkpoint.core_name(source_name)),
            checkpoint.load_many,
        )
    )

    reasoner = SafetensorsCheckpoint(reasoner_path) if reasoner_path is not None else None
    if include_reasoner:
        assert reasoner is not None
        converter = (
            convert_weight_from_nemotron_vl_hf
            if checkpoint_format == "nemotron_3_dense_vl"
            else convert_weight_from_qwen3_hf
        )

        def map_reasoner_tensor(source_name: str, tensor: torch.Tensor) -> tuple[str | None, torch.Tensor | None]:
            reasoner_name, tensor = converter(tensor, source_name, None)
            return (
                "model.net.language_model." + reasoner_name if reasoner_name is not None else None,
                tensor,
            )

        log.info(f"Streaming reasoner weights from {reasoner_path}")
        reasoner_targets: set[str] = {
            target_name
            for source_name in reasoner.tensor_names
            for target_name, metadata in [map_reasoner_tensor(source_name, reasoner.metadata(source_name))]
            if target_name is not None and metadata is not None
        }
        checkpoint_sources.append(
            MappedCheckpointSource(
                reasoner.tensor_names,
                reasoner.metadata,
                reasoner.load,
                map_reasoner_tensor,
                reasoner.load_many,
                overwrite=True,
            )
        )

        lm_head_name = "model.net.language_model.lm_head.weight"
        embed_name = next(
            (
                name
                for name in (
                    "model.language_model.embed_tokens.weight",
                    "model.language_model.model.embed_tokens.weight",
                    "model.embed_tokens.weight",
                )
                if name in reasoner.weight_map
            ),
            None,
        )
        if lm_head_name not in reasoner_targets and embed_name is not None:
            checkpoint_sources.append(
                MappedCheckpointSource(
                    [embed_name],
                    reasoner.metadata,
                    reasoner.load,
                    key_mapping(lambda _source_name: lm_head_name),
                    reasoner.load_many,
                    overwrite=True,
                )
            )

    if include_vision:
        assert reasoner is not None
        log.info(f"Streaming vision weights from {reasoner_path}")
        vision_prefix, vision_names = _select_visual_checkpoint_tensors(list(reasoner.tensor_names))
        if not vision_names:
            raise ValueError(f"No vision weights found in {reasoner_path}.")
        checkpoint_sources.append(
            MappedCheckpointSource(
                vision_names,
                reasoner.metadata,
                reasoner.load,
                key_mapping(lambda source_name: _INTERNAL_VISUAL_PREFIX + source_name.removeprefix(vision_prefix)),
                reasoner.load_many,
                overwrite=True,
            )
        )

    sources = build_mapped_tensor_sources(checkpoint_sources)
    if not sources:
        raise RuntimeError("No model tensors were selected for export.")

    stream_safetensors_checkpoint(
        sources,
        output_dir=output_dir,
        filename_pattern="model{suffix}.safetensors",
        index_filename="model.safetensors.index.json",
        max_shard_size=_MAX_SHARD_SIZE,
        max_load_size=max_load_size,
        rank=rank,
        world_size=world_size,
        shard_written=lambda filename, count: log.info(
            f"Wrote {filename} with {count} tensors",
            rank0_only=world_size == 1,
        ),
    )


def _refuse_route_narrowings(args: Args) -> None:
    """G2a route copy, declared narrowing (no model construction), refused before any output is written: the weights are
    streamed from the DCP only."""
    if not args.stream_weights:
        raise ValueError("The route copy streams weights only (no model construction); keep --stream-weights enabled.")


_VERIFY_ENV_EXCLUDE = (
    "COSMOS_DEVICE",
    "COSMOS_TRAINING",
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
)
_CONSTANT_IMAGE_STD_THRESHOLD = 1.0


def resolve_per_view_caption_overrides(mode: str, task: str | None, recorded: dict[str, Any]) -> dict[str, Any]:
    """Apply the explicit ``--per-view-captions`` / ``--per-view-caption-task`` choices to the derived caption fields.

    ``recorded`` holds what the training config derivation wrote (``PER_VIEW_CAPTIONS_KEY`` and, when known,
    ``PER_VIEW_CAPTION_TASK_KEY``). 'auto' keeps the derivation; 'off' records a merged layout; 'on' records a
    per-view layout, keeping a derived task unless ``task`` names one. Ported from the public export tool.
    """
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"per-view caption mode must be 'auto', 'on' or 'off', got {mode!r}")
    if task is not None and mode == "off":
        raise ValueError("--per-view-caption-task cannot be combined with --per-view-captions off")
    if mode == "off":
        return {PER_VIEW_CAPTIONS_KEY: False}
    fields = dict(recorded)
    if mode == "on":
        fields[PER_VIEW_CAPTIONS_KEY] = True
    if task is not None:
        if not fields.get(PER_VIEW_CAPTIONS_KEY):
            raise ValueError(
                "--per-view-caption-task was set, but the training dataloaders do not tokenize per-view captions."
            )
        fields[PER_VIEW_CAPTION_TASK_KEY] = task
    return fields


def reasoner_vision_capable(model_dict: dict[str, Any]) -> bool:
    """Whether the checkpoint being exported can serve reasoner image/video prompts.

    Edge is always capable (lazy tower); Qwen-family (Nano/Super) needs a truthy 'include_visual'. Unknown families
    are treated as capable (never block).
    """
    vlm_config = (model_dict.get("config") or {}).get("vlm_config") or {}
    model_instance = vlm_config.get("model_instance") or {}
    target = str(model_instance.get("_target_", "") if isinstance(model_instance, dict) else "")
    model_name = vlm_config.get("model_name") or ""
    if "Nemotron3DenseVLTextForCausalLM" in target or "Cosmos3-Edge" in model_name:
        return True
    if "Qwen" not in target and not model_name.startswith("Qwen/"):
        return True
    config = model_instance.get("config") if isinstance(model_instance, dict) else None
    include_visual = config.get("include_visual") if isinstance(config, dict) else None
    return bool(include_visual)


def constant_image_failure(pixels: Any) -> str | None:
    """Heuristic '--verify' check for NaN/undecodable latents; None when the image passes.

    NaN latents decode into a valid, uniform (typically all-black) JPEG with status 'success', invisible to
    existence/size checks; a (near-)zero pixel std flags that class. Not a general image-quality gate.
    """
    import numpy as np

    array = np.asarray(pixels, dtype=np.float32)
    if array.size == 0:
        return "decoded to an empty pixel array"
    std = float(array.std())
    if std < _CONSTANT_IMAGE_STD_THRESHOLD:
        return (
            f"is (nearly) constant (pixel std {std:.4f} < {_CONSTANT_IMAGE_STD_THRESHOLD}); "
            "this is how NaN/undecodable latents decode (uniform/black frame)"
        )
    return None


def _verify_sample_output_dir(sample_dir: Path) -> Path:
    """Where the inference entry wrote a verification sample: the sample directory, or its ``0/`` output directory
    when the entry wrote the earlier per-output layout (``inference/output_layout.single_output_dir``)."""
    return single_output_dir(sample_dir)


def _verify_exported_checkpoint(output_dir: Path, *, run_reasoner_check: bool, flat_export_base: str | None) -> None:
    """Smoke-test the exported checkpoint via the single-GPU public inference entry.

    Runs a minimal generation sample (plus a reasoner-image sample when 'run_reasoner_check') and asserts each
    succeeded with non-empty outputs. Skips when no CUDA device is available.
    """
    import torch

    if not torch.cuda.is_available():
        log.warning("Skipping --verify: no CUDA device is available on this node.")
        return

    verify_dir = Path(tempfile.mkdtemp(prefix="export_model_verify_"))
    inputs_dir = verify_dir / "inputs"
    outputs_dir = verify_dir / "outputs"
    inputs_dir.mkdir(parents=True)

    # (sample name, output files that must exist and be non-empty)
    checks: list[tuple[str, list[str]]] = []
    if run_reasoner_check:
        from PIL import Image

        image_path = inputs_dir / "verify_image.jpg"
        Image.new("RGB", (256, 256), color=(90, 90, 90)).save(image_path)
        (inputs_dir / "verify_reasoner_image.json").write_text(
            json.dumps(
                {
                    "model_mode": "reasoner",
                    "prompt": "Describe this image in one short sentence.",
                    "vision_path": str(image_path),
                    "seed": 0,
                }
            )
        )
        checks.append(("verify_reasoner_image", ["reasoner_text.txt"]))
    # Smallest generation the sample schema allows: one 256px square frame.
    (inputs_dir / "verify_t2i.json").write_text(
        json.dumps(
            {
                "model_mode": "text2image",
                "prompt": "A gray robotic arm on a white table.",
                "resolution": "256",
                "aspect_ratio": "1,1",
                "num_frames": 1,
                "seed": 0,
            }
        )
    )
    checks.append(("verify_t2i", ["vision.jpg"]))

    cmd = [
        sys.executable,
        "-m",
        "cosmos_framework.scripts.inference",
        "--parallelism-preset=latency",
        # Guardrails pull their own HF models (nvidia/Cosmos-Guardrail1), an orthogonal hub dependency that would
        # break an offline/cache-only verify.
        "--no-guardrails",
        "--checkpoint-path",
        str(output_dir),
        *(("--flat-export-base", flat_export_base) if flat_export_base is not None else ()),
        # A fresh conversion cache: the flat export is converted for this verification alone, never read from a
        # conversion of an earlier export that lived at the same path.
        "--checkpoint-cache-dir",
        str(verify_dir / "cache"),
        "-o",
        str(outputs_dir),
        "-i",
        *(str(inputs_dir / f"{name}.json") for name, _ in checks),
    ]
    env = {k: v for k, v in os.environ.items() if k not in _VERIFY_ENV_EXCLUDE and not k.startswith("TORCHELASTIC_")}
    log.info(f"Verifying exported checkpoint: {shlex.join(cmd)}")
    result = subprocess.run(cmd, env=env)

    failures: list[str] = []
    if result.returncode != 0:
        failures.append(f"inference subprocess exited with code {result.returncode}")
    for name, output_files in checks:
        # The inference entry writes a single result under <output>/<name>/ (older exports used <name>/0/); several under <name>/<i>/
        # (preprocessing/samples.py); the receipt and media are read where it writes them.
        sample_dir = _verify_sample_output_dir(outputs_dir / name)
        sample_outputs_file = sample_dir / "sample_outputs.json"
        if sample_outputs_file.is_file():
            try:
                sample_outputs = json.loads(sample_outputs_file.read_text())
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                sample_outputs = None
                failures.append(f"sample '{name}' wrote a corrupt sample_outputs.json ({e})")
            if sample_outputs is not None:
                status = sample_outputs.get("status") if isinstance(sample_outputs, dict) else None
                if status != "success":
                    failures.append(f"sample '{name}' finished with status '{status}'")
        else:
            failures.append(f"sample '{name}' wrote no sample_outputs.json")
        for output_file in output_files:
            output_path = sample_dir / output_file
            if not output_path.is_file() or output_path.stat().st_size == 0:
                failures.append(f"sample '{name}' output '{output_file}' is missing or empty")
            elif output_path.suffix == ".txt" and not output_path.read_text().strip():
                failures.append(f"sample '{name}' output '{output_file}' is blank")
            elif output_path.suffix == ".jpg":
                import numpy as np
                from PIL import Image

                try:
                    with Image.open(output_path) as image:
                        pixels = np.asarray(image.convert("RGB"))
                except Exception as e:
                    failures.append(f"sample '{name}' output '{output_file}' is not a readable image ({e})")
                else:
                    image_failure = constant_image_failure(pixels)
                    if image_failure is not None:
                        failures.append(f"sample '{name}' output '{output_file}' {image_failure}")
    if failures:
        raise RuntimeError(
            f"--verify failed for '{output_dir}' (the export artifacts were still written): "
            + "; ".join(failures)
            + f". Inspect '{verify_dir}'."
        )
    log.success(f"Verified exported checkpoint '{output_dir}'")
    shutil.rmtree(verify_dir, ignore_errors=True)


def export_model(args: Args) -> None:
    if args.max_load_size_gib <= 0:
        raise ValueError(f"max_load_size_gib must be positive, got {args.max_load_size_gib}.")
    rank, world_size = _initialize_export_process_group(args)

    register_checkpoints()
    checkpoint_args = args.checkpoint.build_checkpoint(checkpoints={})
    _refuse_route_narrowings(args)
    if args.cosmos3_nano_sim_bimanual_add_embodiments and not args.cosmos3_nano_sim_bimanual:
        raise ValueError("--cosmos3-nano-sim-bimanual-add-embodiments requires --cosmos3-nano-sim-bimanual.")
    if args.cosmos3_nano_sim_bimanual_window_frames is not None and not args.cosmos3_nano_sim_bimanual:
        raise ValueError("--cosmos3-nano-sim-bimanual-window-frames requires --cosmos3-nano-sim-bimanual.")
    if args.cosmos3_nano_sim_bimanual_camera_inference_profile and not args.cosmos3_nano_sim_bimanual:
        raise ValueError("--cosmos3-nano-sim-bimanual-camera-inference-profile requires --cosmos3-nano-sim-bimanual.")
    if args.cosmos3_nano_sim_auto and args.cosmos3_nano_sim_bimanual:
        raise ValueError("--cosmos3-nano-sim-auto and --cosmos3-nano-sim-bimanual are mutually exclusive.")
    if args.cosmos3_nano_sim_auto and args.backbone_type != "cosmos3_multiview":
        raise ValueError("--cosmos3-nano-sim-auto requires --backbone-type cosmos3_multiview.")
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if not args.config_only:
            # This completion marker is rewritten only after every output shard succeeds.
            (args.output_dir / "checkpoint.json").unlink(missing_ok=True)
    if world_size > 1:
        dist.barrier()

    # Load config
    log.info("Loading config...")
    resolved_config = _load_export_config(checkpoint_args)
    model_dict = unstructure_config(resolved_config.model)
    supports_action = bool(model_dict["config"]["action_gen"])
    causal_manifest = None
    if args.cosmos3_nano_sim_bimanual:
        if checkpoint_args.checkpoint_path.startswith("s3://"):
            raise ValueError(
                "Cosmos3-Nano-Sim-Bimanual causal export requires a local materialized checkpoint so the complete "
                "DCP tree can be hashed and verified."
            )
        action_schema = None
        if supports_action:
            resolved_training_config = unstructure_config(resolved_config, invalid="ignore")
            action_schema = derive_action_schema(
                resolved_training_config,
                repository_root=_REPOSITORY_ROOT,
                experiment=checkpoint_args.experiment,
                additional_embodiments=args.cosmos3_nano_sim_bimanual_add_embodiments,
                camera_translation_scale=args.cosmos3_nano_sim_bimanual_camera_translation_scale,
                camera_rotation_scale=args.cosmos3_nano_sim_bimanual_camera_rotation_scale,
                camera_inference_profile=args.cosmos3_nano_sim_bimanual_camera_inference_profile,
            )
        elif args.cosmos3_nano_sim_bimanual_add_embodiments:
            raise ValueError(
                "--cosmos3-nano-sim-bimanual-add-embodiments requires a model configuration with action_gen enabled."
            )
        elif args.cosmos3_nano_sim_bimanual_camera_inference_profile:
            raise ValueError(
                "--cosmos3-nano-sim-bimanual-camera-inference-profile requires a model configuration with action_gen enabled."
            )
        causal_manifest = build_causal_manifest(
            model_dict["config"],
            action_schema=action_schema,
            checkpoint_path=Path(checkpoint_args.checkpoint_path),
            experiment=checkpoint_args.experiment,
            window_frames=args.cosmos3_nano_sim_bimanual_window_frames,
        )

    sim_auto_manifest = None
    if args.cosmos3_nano_sim_auto:
        if checkpoint_args.checkpoint_path.startswith("s3://"):
            raise ValueError(
                "Cosmos3-Nano-Sim-Auto export requires a local materialized checkpoint so the complete DCP tree "
                "can be hashed and verified."
            )
        sim_auto_manifest = build_sim_auto_manifest(
            model_dict["config"],
            checkpoint_path=Path(checkpoint_args.checkpoint_path),
            experiment=checkpoint_args.experiment,
            text_cache_max_len=args.cosmos3_nano_sim_auto_text_cache_max_len,
        )
    backbone_type = args.backbone_type
    multiview_config = None
    if backbone_type == "cosmos3_multiview" and not args.cosmos3_nano_sim_auto:
        # The bidirectional multiview contract rejects causal students; Sim-Auto carries its own manifest.
        multiview_config = build_multiview_export_config(resolved_config)
    lidar_config = (sim_auto_manifest or multiview_config or {}).get("lidar")
    if lidar_config is not None and not args.bundle_lidar_vae:
        raise ValueError("--no-bundle-lidar-vae: the export of a LiDAR model always bundles its VAE under 'lidar_vae/'")
    if lidar_config is not None and not args.config_only:
        validate_lidar_vae_destination(args.output_dir)
    if not model_dict["config"]["ema"]["enabled"]:
        checkpoint_args.use_ema_weights = False
    model_dict["config"]["ema"]["enabled"] = False

    # Export workers do not construct a distributed model. Override the
    # experiment's training dimensions regardless of how it was trained.
    parallelism_dict = model_dict["config"]["parallelism"]
    parallelism_dict["data_parallel_shard_degree"] = 1
    parallelism_dict["data_parallel_replicate_degree"] = 1
    parallelism_dict["context_parallel_shard_degree"] = 1
    parallelism_dict["cfg_parallel_shard_degree"] = 1

    # Download VLM checkpoint
    is_edge_model = _is_edge_model_config(model_dict)
    excludes_reasoner_weights = _excludes_reasoner_weights(model_dict)
    has_local_reasoner = args.vit_checkpoint_path is not None or args.edge_reasoner_path is not None
    if (
        checkpoint_args.checkpoint_type is CheckpointType.DCP
        and excludes_reasoner_weights
        and not args.config_only
        and not args.download_reasoner_checkpoint
        and not has_local_reasoner
    ):
        raise ValueError(
            "The DCP model config excludes reasoner weights. Enable --download-reasoner-checkpoint "
            "or provide a local reasoner with --vit-checkpoint-path or --edge-reasoner-path."
        )
    # The policy block (action_chunk_size / conditioning_fps / domain_name) exists only for action Edge models; a
    # vision-only Edge recipe (vision_sft_edge: action_gen=False) has no action dataloader to read it from.
    edge_policy_metadata = (
        _build_edge_policy_metadata(resolved_config or checkpoint_args.load_config())
        if is_edge_model and model_dict["config"].get("action_gen")
        else None
    )
    if is_edge_model and not args.vit and not args.config_only:
        raise ValueError("Cosmos3 Edge export requires `vit=True` to embed the pinned reasoner vision assets.")
    if args.download_reasoner_checkpoint and (
        args.vit_checkpoint_path is not None or args.edge_reasoner_path is not None
    ):
        raise ValueError(
            "--download-reasoner-checkpoint cannot be combined with --vit-checkpoint-path or --edge-reasoner-path."
        )
    if args.reasoner_checkpoint_cache_root is not None and not args.download_reasoner_checkpoint:
        raise ValueError("--reasoner-checkpoint-cache-root requires --download-reasoner-checkpoint.")
    needs_vlm_checkpoint = not args.config_only and (args.vit or excludes_reasoner_weights)
    if needs_vlm_checkpoint and (world_size == 1 or rank == 0):
        configured_vlm_checkpoint = model_dict["config"]["vlm_config"]["pretrained_weights"]["backbone_path"]

        def download_vlm_checkpoint(configured_uri: str) -> str:
            sanitized_uri = sanitize_uri(configured_uri)
            checkpoint: CheckpointConfig | None = CheckpointConfig.maybe_from_uri(sanitized_uri)
            if checkpoint is None:
                raise ValueError(f"Invalid checkpoint path: {configured_uri}")
            hf = checkpoint.hf
            # Both the checkpoint reader and the Edge bundle copier consume every shard in the root index.
            # Limit this download to the indexed components and metadata without changing the training registry.
            if is_edge_model and not excludes_reasoner_weights and hf.repository == "nvidia/Cosmos3-Edge":
                include = (
                    "vision_encoder/*",
                    "transformer/*.safetensors",
                    "*.json",
                    "*.jinja",
                    "merges.txt",
                    "vocab.json",
                )
                return CheckpointDirHf(**(hf.model_dump() | {"include": include})).download()
            if not is_edge_model and isinstance(hf, CheckpointDirHf) and hf.include:
                # Inference may have registered only tokenizer files before export initialized training.
                # Use a fresh request so a cached tokenizer-only path cannot bypass the weight download.
                include = tuple(dict.fromkeys((*hf.include, "*.json", "*.safetensors")))
                return CheckpointDirHf(**(hf.model_dump() | {"include": include})).download()
            return hf.download()

        if args.download_reasoner_checkpoint:
            vlm_checkpoint_path = str(
                _download_s3_reasoner_checkpoint(
                    configured_vlm_checkpoint,
                    model_dict,
                    args.reasoner_checkpoint_cache_root,
                )
            )
        else:
            vlm_checkpoint_path = resolve_vision_checkpoint_path(
                local_path=(
                    str(args.edge_reasoner_path)
                    if args.edge_reasoner_path is not None
                    else str(args.vit_checkpoint_path)
                    if args.vit_checkpoint_path is not None
                    else None
                ),
                configured_uri=configured_vlm_checkpoint,
                download_checkpoint=download_vlm_checkpoint,
            )
    else:
        vlm_checkpoint_path = None
    if needs_vlm_checkpoint and world_size > 1:
        resolved_path: list[str | None] = [vlm_checkpoint_path]
        dist.broadcast_object_list(resolved_path, src=0)
        vlm_checkpoint_path = resolved_path[0]
        if vlm_checkpoint_path is None:
            raise RuntimeError("Rank 0 did not resolve the VLM checkpoint path.")

    # Load model
    log.info("Preparing export...")
    _coerce_to_base_model(model_dict)
    checkpoint_format = model_dict["config"]["vlm_config"].get("pretrained_weights", {}).get("checkpoint_format")
    if excludes_reasoner_weights:
        _sanitize_exported_reasoner_config(model_dict)
    if rank == 0:
        _write_hf_config_json(model_dict, args.output_dir)
    if world_size > 1:
        dist.barrier()
    if not args.config_only:
        if checkpoint_args.checkpoint_path.startswith("s3://"):
            storage_reader = S3StorageReader(
                credential_path=checkpoint_args.credential_path,
                path=checkpoint_args.checkpoint_path,
            )
        else:
            storage_reader = FileSystemReader(checkpoint_args.checkpoint_path)

        # G2a route copy: the streaming path only (legacy's non-stream model-build branch is dropped, declared).
        log.info("Streaming model weights...")
        max_load_size = int(args.max_load_size_gib * 1024**3) // world_size
        if world_size > 1:
            log.info(
                f"Partitioning output shards across {world_size} CPU workers with "
                f"{max_load_size / 1024**3:.2f} GiB staging per worker"
            )
        _stream_model_weights(
            storage_reader=storage_reader,
            output_dir=args.output_dir,
            use_ema_weights=checkpoint_args.use_ema_weights,
            reasoner_path=Path(vlm_checkpoint_path) if vlm_checkpoint_path is not None else None,
            checkpoint_format=checkpoint_format,
            include_reasoner=excludes_reasoner_weights,
            include_vision=args.vit,
            max_load_size=max_load_size,
            rank=rank,
            world_size=world_size,
        )
        if causal_manifest is not None and rank == 0:
            exported_checkpoint = SafetensorsCheckpoint(args.output_dir)
            exported_state = {name: exported_checkpoint.metadata(name) for name in exported_checkpoint.tensor_names}
            assert_source_interactive_weights(exported_state, supports_action=supports_action)
            write_expected_source_inventory(args.output_dir, exported_state)

        if vlm_checkpoint_path is not None:
            export_reasoner_audio(Path(vlm_checkpoint_path), args.output_dir, rank=rank)

        if is_edge_model and rank == 0:
            assert vlm_checkpoint_path is not None
            _copy_edge_reasoner_assets(Path(vlm_checkpoint_path), args.output_dir)
    if world_size > 1:
        dist.barrier()
        # Sensor tokenizers load locally during rank-zero finalization.
        dist.destroy_process_group()
    if rank != 0:
        return

    # Re-write 'config.json' to apply replacements.
    hf_config_file = args.output_dir / "config.json"
    hf_config_json = json.loads(hf_config_file.read_text())
    if vlm_checkpoint_path is not None:
        reasoner_config = json.loads((Path(vlm_checkpoint_path) / "config.json").read_text())
        if "cosmos_audio" in reasoner_config:
            hf_config_json["cosmos_audio"] = reasoner_config["cosmos_audio"]
    # The training dataloaders do not travel with an exported checkpoint, and the caption
    # layout is only discoverable from them. Record it so inference does not have to guess:
    # without this a per-view checkpoint silently falls back to one merged prompt, and after
    # the rig-aware caption header landed it also picks the wrong system prompt.
    training_config = resolved_config
    per_view_caption_streams = separate_view_text_caption_streams(training_config)
    hf_config_json[PER_VIEW_CAPTIONS_KEY] = bool(per_view_caption_streams)
    if per_view_caption_streams:
        # The layout alone does not say which system prompt the captions carried. Record the
        # tokenizer task too, so serving does not have to infer the prompt from the experiment
        # name. Streams disagreeing is recorded as-is rather than resolved here.
        caption_tasks = per_view_caption_tasks(training_config)
        if len(caption_tasks) == 1:
            hf_config_json[PER_VIEW_CAPTION_TASK_KEY] = caption_tasks[0]
        elif caption_tasks:
            log.warning(
                f"Per-view caption streams disagree on the tokenizer task {caption_tasks}; "
                f"not recording {PER_VIEW_CAPTION_TASK_KEY}. Serving will have to choose."
            )
        log.info(
            f"Recording per-view caption layout in the export (from {per_view_caption_streams}), "
            f"task={caption_tasks or 'unset'}"
        )
    recorded_caption_fields = {
        key: hf_config_json[key] for key in (PER_VIEW_CAPTIONS_KEY, PER_VIEW_CAPTION_TASK_KEY) if key in hf_config_json
    }
    hf_config_json.pop(PER_VIEW_CAPTION_TASK_KEY, None)
    hf_config_json.update(
        resolve_per_view_caption_overrides(args.per_view_captions, args.per_view_caption_task, recorded_caption_fields)
    )
    if args.student_only_checkpoint_metadata:
        sanitize_student_public_model_config(hf_config_json["model"])
        # A student-only artifact is meant to be loaded by the public package, which
        # has no 'projects.*' modules. Rewrite every target/type to its public alias
        # so 'load_model_config_from_hf_config' resolves them against whichever
        # runtime opens the checkpoint. This raises if a target has no alias, which
        # is the intended failure: an unaliased path would only fail later, at
        # instantiate() time, inside the public runtime.
        hf_config_json["model"] = build_public_model_config(hf_config_json["model"])
    if backbone_type:
        hf_config_json["backbone_type"] = backbone_type
    if multiview_config is not None:
        hf_config_json["multiview"] = multiview_config
    if sim_auto_manifest is not None:
        hf_config_json[SIM_AUTO_ARTIFACT_KEY] = sim_auto_manifest
    if lidar_config is not None and not args.config_only:
        export_lidar_vae(model_dict["config"], args.output_dir, lidar_config)
    radar_config = (multiview_config or {}).get("radar")
    if radar_config is not None:
        if not args.config_only:
            export_configured_radar_vae(model_dict["config"]["radar_tokenizer"], args.output_dir, radar_config)
        hf_config_json["model"]["config"].update(radar_model_declarations(radar_config))
    hf_config_json["model_type"] = "cosmos3_omni"
    if causal_manifest is not None:
        causal_runtime = runtime_manifest(causal_manifest)
        hf_config_json["cosmos3_nano_sim_bimanual"] = causal_runtime
        hf_config_json["model"]["config"]["cosmos3_nano_sim_bimanual"] = causal_runtime
        hf_config_json["model"]["config"]["fixed_step_sampler_config"]["t_list"] = causal_runtime[
            "fixed_step_sampler_config"
        ]["t_list"]
    serialize_config_dict(hf_config_json, hf_config_file)
    if causal_manifest is not None:
        # Generic config serialization applies release-name substitutions to
        # every string. Restore the canonical, hashed action contract after
        # those substitutions so provenance and runtime validation stay exact.
        serialized_hf_config = json.loads(hf_config_file.read_text())
        serialized_hf_config["cosmos3_nano_sim_bimanual"] = causal_runtime
        serialized_hf_config["model"]["config"]["cosmos3_nano_sim_bimanual"] = causal_runtime
        _save_json(serialized_hf_config, hf_config_file)

    exported_action_schema = action_schema_from_manifest(causal_manifest) if causal_manifest is not None else None
    if exported_action_schema is not None:
        write_action_contract_sources(
            args.output_dir,
            exported_action_schema,
            repository_root=_REPOSITORY_ROOT,
        )

    # Write 'checkpoint.json' last to indicate that the model is complete.
    checkpoint_metadata = (
        build_student_checkpoint_metadata(use_ema_weights=checkpoint_args.use_ema_weights)
        if args.student_only_checkpoint_metadata
        else checkpoint_args.model_dump(mode="json")
    )
    if edge_policy_metadata is not None:
        checkpoint_metadata["policy"] = edge_policy_metadata
    if causal_manifest is not None:
        checkpoint_metadata["cosmos3_nano_sim_bimanual"] = causal_manifest
        write_causal_manifest(causal_manifest, args.output_dir / "cosmos3_nano_sim_bimanual_manifest.json")
    if sim_auto_manifest is not None:
        checkpoint_metadata[SIM_AUTO_ARTIFACT_KEY] = sim_auto_manifest
        write_sim_auto_manifest(sim_auto_manifest, args.output_dir / SIM_AUTO_MANIFEST_FILENAME)
    checkpoint_metadata_path = args.output_dir / "checkpoint.json"
    serialize_config_dict(checkpoint_metadata, checkpoint_metadata_path)
    if causal_manifest is not None:
        serialized_checkpoint_metadata = json.loads(checkpoint_metadata_path.read_text())
        serialized_checkpoint_metadata["cosmos3_nano_sim_bimanual"] = causal_manifest
        _save_json(serialized_checkpoint_metadata, checkpoint_metadata_path)
    print(f"Saved model to {args.output_dir}")

    if args.verify:
        if args.config_only:
            log.warning("--verify skipped: --config-only exports nothing to verify")
            return
        # The reasoner-image check needs a checkpoint whose reasoner can encode vision prompts: Edge always can
        # (lazy tower); Qwen-family (Nano/Super) only with include_visual truthy.
        run_reasoner_check = args.vit and reasoner_vision_capable(model_dict)
        if args.vit and not run_reasoner_check:
            log.info(
                "--verify: skipping the reasoner-image check: the exported reasoner LM has no visual tower "
                "(model config 'include_visual' is falsy); the generation check still runs."
            )
        # Runs only after every export artifact is written: verify is a check, not a gate, and a failure exits
        # non-zero without touching the export.
        _verify_exported_checkpoint(
            args.output_dir, run_reasoner_check=run_reasoner_check, flat_export_base=args.verify_base
        )


def main() -> None:
    args = tyro_cli(Args, description=__doc__, config=(tyro.conf.OmitArgPrefixes,))
    export_model(args)


if __name__ == "__main__":
    main()
