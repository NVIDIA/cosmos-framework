# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Export a training DCP checkpoint as the published diffusers snapshot the inference route loads.

    python -m cosmos_framework.tools.export.hf_snapshot \\
        --checkpoint /tmp/run/checkpoints/iter_000002000 \\
        --base-snapshot /tmp/snapshots/Cosmos3-Nano \\
        --output /tmp/exports/my-finetune

The weights path is the legacy conversion's (``packages/cosmos3/cosmos3/scripts/_convert_model_to_diffusers.py``
``_stream_transformer_weights`` at main bff8f757088): the DCP ``net_ema.`` namespace when present (``--no-ema`` selects
``net.``), the forward name map of ``checkpoint/formats/diffusers_export.py``, floating tensors cast to ``--dtype``
(bf16), shards split and indexed by ``checkpoint/formats/checkpoint_readers.stream_safetensors_checkpoint`` with the
legacy file names and 5 GiB default. The vision tower (``language_model.visual.*``) and the positional cache
(``latent_pos_embed.*``) are not transformer tensors and are not written.

Two inputs are accepted: a DCP checkpoint directory (``.metadata``; the trainer's ``net.`` / ``net_ema.`` keys) and
the flat stage-1 export of the legacy ``export_model.py`` (root ``config.json`` + ``checkpoint.json`` +
``model-*.safetensors`` + ``model.safetensors.index.json``; ``model.net.`` keys, the legacy
``_hf_export_to_diffusers_key``). A flat export carries its own model document (``config.json["model"]``, already
sanitised by the legacy exporter); ``--model-config`` supplies one for a DCP checkpoint.

What this tool does *not* do (declared, plan ``rf030_docs/export_plan.md`` D-EX-1/3/4): it does not compose the
training experiment configuration, and it needs a published base snapshot of the same reasoner. Without a document
the checkpoint must be the base snapshot's architecture: every exported tensor name must exist in the base
``transformer/`` index with the same shape and floating/integer category (non-floating dtypes stay exact), and the
base index must have no tensor the checkpoint lacks. Floating storage precision is selected by ``--dtype``.
With a document, the expected tensor set and the ``transformer/config.json`` are derived from the document by the
legacy conversion's rules (``checkpoint/formats/diffusers_export.py``: action / sound / LiDAR / rig-view toggles,
model-derived metadata over the base's reasoner-derived metadata), the root ``config.json`` carries the document as
its ``model`` block, and a distilled document (``fixed_step_sampler_config``) gets the legacy
``FlowMatchEulerDiscreteScheduler`` ``scheduler/`` and ``model_index.json`` entry. Frozen components (``vae/``,
tokenizers, ``vision_encoder/``, ``sound_tokenizer/``, preprocessor files) are copied from the base snapshot. The
root alias index and ``modular_model_index.json`` are regenerated with the legacy writers.

Radar (``--radar-tokenizer-checkpoint``): no published base ships radar heads or a radar codec, so a camera + radar
fine-tune of a published base (the GTC Berlin Nano + front radar run on ``Cosmos3-Nano-Transfer-Auto``) adds three things
to the base's layout: the ``radar_proj_in`` / ``radar_proj_out`` heads (named and sized by
``diffusers_export.radar_tensor_shapes``, plus the ``radar_sensor_embed`` rows when the document declares surround
radar sensor slots, every other tensor still checked against the base), the bundled codec
``radar_vae/`` (``radar_vae_export``: the local tokenizer checkpoint read through its strict loader and read back with the
inference loader), and the root ``model.config`` declarations ``radar_state_ch`` / ``radar_fps`` / ``radar_tokenizer``
that ``inference/loading/radar.py`` binds the codec from. The codec dtype must be the one the DiT was trained with.

    python -m cosmos_framework.tools.export.hf_snapshot \\
        --checkpoint /tmp/run/checkpoints/iter_000036000 --no-ema \\
        --base-snapshot /tmp/snapshots/Cosmos3-Nano-Transfer-Auto \\
        --radar-tokenizer-checkpoint /tmp/radar/iter_000040000_raw.pt --radar-tokenizer-config radar_tokenizer_v8 \\
        --radar-fps 20 --radar-codec-dtype bfloat16 \\
        --output /tmp/exports/nano-auto-front-radar

Copy large checkpoints and snapshots to the compute node's local disk (``/tmp``) first; reading them from Lustre is
the slow part of an export.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch.distributed.checkpoint import FileSystemReader

from cosmos_framework.checkpoint.formats.checkpoint_readers import (
    GEN_EXPERT_BIAS_SUFFIX,
    DcpCheckpoint,
    MappedCheckpointSource,
    SafetensorsCheckpoint,
    build_mapped_tensor_sources,
    key_mapping,
    stream_safetensors_checkpoint,
)
from cosmos_framework.checkpoint.formats.diffusers_export import (
    _hf_export_to_diffusers_key,
    _network_to_diffusers_key,
    _write_diffusers_weight_index,
    _write_modular_model_index,
    derive_transformer_metadata,
    distilled_scheduler,
    document_generation_flags,
    document_includes_visual,
    document_tensor_names,
    radar_tensor_shapes,
)
from cosmos_framework.inference.config.caption_layout import (
    CAPTION_METADATA_KEYS,
    GENERATION_GEOMETRY_CAPTIONS_KEY,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.expert_layout import (
    is_transposed_expert_weight,
    match_expert_layout,
)
from cosmos_framework.tools.export.radar_vae_export import (
    RADAR_CODEC_DTYPES,
    export_radar_vae,
    radar_model_declarations,
    radar_vae_config,
    registered_radar_tokenizer_config,
)

TRANSFORMER_DIR = "transformer"
TRANSFORMER_INDEX = "diffusion_pytorch_model.safetensors.index.json"
TRANSFORMER_SHARD_PATTERN = "diffusion_pytorch_model{suffix}.safetensors"
ROOT_INDEX = "model.safetensors.index.json"
MODULAR_INDEX = "modular_model_index.json"
VISION_TOWER_PREFIX = "language_model.visual."
_GIB = 1024**3
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class ExportError(RuntimeError):
    """The export cannot be written as requested. Checks run before anything is written; a failure after the first
    write removes what this run created (the output directory itself when it did not exist)."""


@dataclass(frozen=True)
class RadarExport:
    """The radar codec to bundle and declare: a local tokenizer checkpoint, its registered constructor settings, the scan
    rate the DiT was trained on and the codec compute dtype it was trained with."""

    checkpoint: Path
    tokenizer_config: str = "radar_tokenizer_v8"
    fps: float = 20.0
    codec_dtype: str = "float32"
    # MoTPipelineConfig.radar_independent_inference_noise of the training recipe: how its radar sampling seeded the
    # radar noise (off: the legacy shared seed stream). Declared so the route samples radar as the recipe did.
    independent_inference_noise: bool = False


_ABSENT = object()
# The radar settings a training document must carry, as paths below the document's ``config``. The first three are
# declared again by the bundled codec; the others are read by the inference route from the document alone, so a
# document that lacks them would silently sample with the base's (or the code's) defaults instead of the recipe's.
RADAR_RECIPE_KEYS: tuple[tuple[str, ...], ...] = (
    ("radar_state_ch",),
    ("radar_fps",),
    ("radar_tokenizer",),
    ("radar_independent_inference_noise",),
    ("diffusion_expert_config", "radar_patch_spatial_hw"),
    ("multiview_attention", "mask", "radar_attends_captions"),
)
# Of these, a null value is legitimate (radar_patch_spatial_hw: null = the camera's patch size).
_RADAR_RECIPE_MAY_BE_NULL = frozenset({("diffusion_expert_config", "radar_patch_spatial_hw")})


def missing_radar_recipe_keys(document: dict[str, Any] | None) -> list[str]:
    """The radar settings of ``RADAR_RECIPE_KEYS`` that ``document`` (a ``model`` block) does not declare, as dotted
    ``config.`` paths. A key counts as declared when present (and, except where null is meaningful, not null)."""
    config = document.get("config") if isinstance(document, dict) else None
    missing: list[str] = []
    for path in RADAR_RECIPE_KEYS:
        node: Any = config
        for part in path:
            node = node.get(part, _ABSENT) if isinstance(node, dict) else _ABSENT
        if node is _ABSENT or (node is None and path not in _RADAR_RECIPE_MAY_BE_NULL):
            missing.append("config." + ".".join(path))
    return missing


def radar_document(
    base_snapshot: Path, model_config: dict[str, Any] | None, declarations: dict[str, Any]
) -> dict[str, Any]:
    """The model document in force (``--model-config`` / flat export / the base's root block) with the radar
    declarations set. A document that already declares radar must agree with the bundled codec."""
    document = (
        copy.deepcopy(model_config)
        if model_config is not None
        else json.loads((base_snapshot / "config.json").read_text())["model"]
    )
    config = document.get("config")
    if not isinstance(config, dict):
        raise ExportError("The model document has no `config` mapping to declare the radar codec in.")
    for key in ("radar_state_ch", "radar_fps", "radar_independent_inference_noise"):
        if config.get(key) is not None and key in declarations and config[key] != declarations[key]:
            raise ExportError(
                f"The model document declares {key}={config[key]!r}, the bundled radar codec {declarations[key]!r}."
            )
    # A training document's own tokenizer block (e.g. composed by export_model.py) must describe the codec bundled
    # here: every setting both carry must agree, so a bfloat16 or per-role recipe is not silently replaced.
    declared = config.get("radar_tokenizer")
    if isinstance(declared, dict):
        bundled = declarations["radar_tokenizer"]
        for key, value in declared.items():
            if key in bundled and not key.startswith("_") and _plain_json(value) != _plain_json(bundled[key]):
                raise ExportError(
                    f"The model document's radar_tokenizer.{key}={value!r} disagrees with the bundled radar codec "
                    f"({bundled[key]!r}); bundle the codec with the settings the DiT was trained with."
                )
        if declared.get("latent_stats_mode", "payload") != "payload":
            raise ExportError(
                "The model document's radar tokenizer uses per-role latent statistics, which the bundle does not carry."
            )
    config.update(declarations)
    return document


def _plain_json(value: Any) -> Any:
    """Tuples and lists compare equal, as they do once written to JSON."""
    return json.loads(json.dumps(value))


class CheckpointInput:
    """One of the two accepted inputs with its tensor reader and the legacy name map for its keys."""

    def __init__(self, path: Path, *, use_ema_weights: bool, dtype: torch.dtype) -> None:
        self.path = path
        if (path / ".metadata").is_file():
            self.kind = "dcp"
            self.reader: Any = DcpCheckpoint(
                FileSystemReader(str(path)),
                use_ema_weights=use_ema_weights,
                output_dtype=dtype,
                preserve_dtype_for_suffixes=(GEN_EXPERT_BIAS_SUFFIX,),
            )
            self.namespace = self.reader.prefix
            self.document: dict[str, Any] | None = None
            self.root_config: dict[str, Any] | None = None
        elif (path / "model.safetensors.index.json").is_file() or (path / "model.safetensors").is_file():
            self.kind = "flat"
            self.reader = SafetensorsCheckpoint(path)
            self.namespace = "model.net."
            config_path = path / "config.json"
            if not config_path.is_file():
                raise ExportError(f"{path} is a flat export without its config.json; the model document is required.")
            self.root_config = json.loads(config_path.read_text())
            self.document = self.root_config.get("model") if isinstance(self.root_config, dict) else None
            if not isinstance(self.document, dict):
                raise ExportError(f"{config_path} has no `model` block; a flat export must carry its model document.")
        else:
            raise ExportError(f"{path} is neither a DCP checkpoint (.metadata) nor a flat safetensors export (index).")

    @property
    def tensor_names(self) -> list[str]:
        return list(self.reader.tensor_names)

    def published_name(self, source_name: str) -> str | None:
        if self.kind == "dcp":
            return _network_to_diffusers_key(self.reader.core_name(source_name))
        return _hf_export_to_diffusers_key(source_name)

    def core_name(self, source_name: str) -> str:
        if self.kind == "dcp":
            return self.reader.core_name(source_name)
        for prefix in ("model.net.", "net."):
            if source_name.startswith(prefix):
                return source_name.removeprefix(prefix)
        return source_name

    def metadata(self, source_name: str) -> torch.Tensor:
        return self.reader.metadata(source_name)


def published_transformer_metadata(snapshot: Path) -> dict[str, torch.Tensor]:
    """Meta tensors (shape, dtype) of every tensor in the snapshot's ``transformer/`` shards, by published name."""
    transformer = snapshot / TRANSFORMER_DIR
    index_path = transformer / TRANSFORMER_INDEX
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        single = transformer / "diffusion_pytorch_model.safetensors"
        if not single.is_file():
            raise ExportError(f"{transformer} has neither {TRANSFORMER_INDEX} nor diffusion_pytorch_model.safetensors.")
        shards = [single.name]
    metadata: dict[str, torch.Tensor] = {}
    for shard in shards:
        with safe_open(str(transformer / shard), framework="pt", device="cpu") as file:
            for name in file.keys():
                tensor_slice = file.get_slice(name)
                metadata[name] = torch.empty(
                    tensor_slice.get_shape(), dtype=_SAFETENSORS_DTYPES[tensor_slice.get_dtype()], device="meta"
                )
    return metadata


def plan_transformer_export(
    checkpoint: CheckpointInput,
    base_metadata: dict[str, torch.Tensor],
    dtype: torch.dtype,
    expected_names: frozenset[str] | None = None,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Map every net tensor to its published name and prove the tensor set is the expected one.

    ``expected_names`` is the set a model document implies (``document_tensor_names``); without a document it is the
    base snapshot's whole transformer index. Shapes and non-floating dtypes are checked against the base snapshot;
    floating storage dtypes on both sides are projected to the requested output precision.
    Returns ``(published_name -> source_name, dropped_source_names, vision_tower_source_names)``.
    """
    expected = frozenset(base_metadata) if expected_names is None else expected_names
    mapping: dict[str, str] = {}
    dropped: list[str] = []
    vision_tower: list[str] = []
    problems: list[str] = []
    for source_name in checkpoint.tensor_names:
        core = checkpoint.core_name(source_name)
        target = checkpoint.published_name(source_name)
        if target is None:
            (vision_tower if core.startswith(VISION_TOWER_PREFIX) else dropped).append(source_name)
            continue
        if target in mapping:
            problems.append(f"{source_name!r} and {mapping[target]!r} both map to {target!r}")
            continue
        mapping[target] = source_name
        if target not in expected:
            where = (
                "the base snapshot's transformer index" if target not in base_metadata else "the document's tensor set"
            )
            problems.append(f"{source_name!r} -> {target!r}: not in {where}")
            continue
        reference = base_metadata[target]
        actual = checkpoint.metadata(source_name)
        actual_dtype = dtype if actual.is_floating_point() else actual.dtype
        reference_dtype = dtype if reference.is_floating_point() else reference.dtype
        # Output-first MoE expert weights match their published [E,D,2I] / [E,I,D] shape transposed;
        # write_transformer_shards transposes them.
        shape_matches = tuple(actual.shape) == tuple(reference.shape) or is_transposed_expert_weight(
            target, actual.shape, reference.shape
        )
        if not shape_matches or actual_dtype != reference_dtype:
            problems.append(
                f"{source_name!r} -> {target!r}: checkpoint {tuple(actual.shape)} {actual_dtype} vs base "
                f"{tuple(reference.shape)} {reference.dtype}"
            )
    missing = sorted(expected - set(mapping))
    if missing:
        problems.append(f"{len(missing)} expected tensors are absent from the checkpoint, starting with {missing[:8]}")
    if problems:
        raise ExportError(
            "The checkpoint's tensors are not the expected architecture (export_plan.md D-EX-1):\n  "
            + "\n  ".join(problems[:16])
        )
    return mapping, dropped, vision_tower


def changed_vision_tower(checkpoint: CheckpointInput, source_names: list[str], base_snapshot: Path) -> list[str]:
    """The checkpoint's vision-tower tensors that are absent from, or not equal to, the base ``vision_encoder/``."""
    try:
        base = SafetensorsCheckpoint(base_snapshot / "vision_encoder")
    except FileNotFoundError:
        return list(source_names)
    available = set(base.tensor_names)
    names = {source: checkpoint.core_name(source).removeprefix(VISION_TOWER_PREFIX) for source in source_names}
    changed = [source for source, name in names.items() if name not in available]
    present = [source for source in source_names if source not in changed]
    ours = checkpoint.reader.load_many(present)
    theirs = base.load_many([names[source] for source in present])
    for source in present:
        a, b = ours[source], theirs[names[source]]
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            changed.append(source)
    return changed


def write_transformer_shards(
    checkpoint: CheckpointInput,
    mapping: dict[str, str],
    base_metadata: dict[str, torch.Tensor],
    output_dir: Path,
    *,
    dtype: torch.dtype,
    max_shard_size: int,
    max_load_size: int,
    log: Any = print,
) -> None:
    """Stream the mapped tensors into legacy-named shards (``_stream_transformer_weights`` without the reasoner leg)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if next(output_dir.glob("diffusion_pytorch_model*.safetensors*"), None) is not None:
        raise FileExistsError(f"Transformer weights already exist in {output_dir}; use a new output directory.")
    source = MappedCheckpointSource(
        [mapping[name] for name in mapping],
        checkpoint.reader.metadata,
        checkpoint.reader.load,
        key_mapping(checkpoint.published_name),
        checkpoint.reader.load_many,
    )
    target_state_dict = {name: base_metadata[name] for name in mapping}
    output_metadata = {
        name: tensor.to(dtype=dtype) if tensor.is_floating_point() else tensor
        for name, tensor in target_state_dict.items()
    }
    sources = build_mapped_tensor_sources(
        [source], target_metadata=output_metadata, preserve_dtype_for_suffixes=(GEN_EXPERT_BIAS_SUFFIX,)
    )
    missing = sorted(set(target_state_dict) - sources.keys())
    if missing:
        raise RuntimeError(
            f"Transformer conversion is missing {len(missing)} configured tensors, starting with {missing[:16]}."
        )

    def prepare_tensor(source_name: str, target_name: str, tensor: torch.Tensor) -> torch.Tensor:
        target = target_state_dict[target_name]
        tensor = match_expert_layout(target_name, tensor, target)  # output-first experts -> [E,D,2I] / [E,I,D]
        if tensor.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {source_name!r} -> {target_name!r}: "
                f"source={tuple(tensor.shape)}, target={tuple(target.shape)}."
            )
        return tensor.to(dtype=sources[target_name].metadata.dtype) if tensor.is_floating_point() else tensor

    stream_safetensors_checkpoint(
        sources,
        output_dir=output_dir,
        filename_pattern=TRANSFORMER_SHARD_PATTERN,
        index_filename=TRANSFORMER_INDEX,
        max_shard_size=max_shard_size,
        max_load_size=max_load_size,
        prepare_tensor=prepare_tensor,
        shard_written=lambda filename, count: log(f"Wrote transformer shard {filename} with {count} tensors."),
    )


def copy_base_components(base: Path, output: Path, *, exported: tuple[str, ...] = ()) -> list[str]:
    """Copy the base snapshot except the transformer weights, the files this export regenerates and the ``exported``
    components it wrote itself (the bundled ``radar_vae/``)."""
    copied: list[str] = []
    for path in sorted(base.rglob("*")):
        if path.is_dir() or path.name.startswith("."):
            continue
        relative = path.relative_to(base)
        parts = relative.parts
        if parts[0] in exported:
            continue
        if parts[0] == TRANSFORMER_DIR and (
            relative.suffix == ".safetensors" or relative.name in (TRANSFORMER_INDEX, "config.json")
        ):
            continue
        if len(parts) == 1 and relative.name in (ROOT_INDEX, MODULAR_INDEX, "config.json"):
            continue
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        copied.append(str(relative))
    return copied


def write_root_config(
    base: Path,
    output: Path,
    model_config: dict[str, Any] | None,
    input_root: dict[str, Any] | None = None,
    radar_declarations: dict[str, Any] | None = None,
) -> None:
    """The base root config.json (the reasoner's text/vision metadata), with the ``model`` block replaced by the
    document when one is given, the multiview root keys carried from the flat export or DCP model document, and the radar
    codec declared in ``model.config`` when one is bundled."""
    config = json.loads((base / "config.json").read_text())
    if model_config is not None:
        if "config" not in model_config:
            raise ExportError("--model-config must be the exported `model` block: a mapping with a `config` member.")
        config["model"] = copy.deepcopy(model_config)
    if radar_declarations is not None:
        config["model"]["config"].update(radar_declarations)
    # A DCP has no flat root. Only inherit the base's geometry headers when keeping its model document.
    caption_source = input_root if input_root is not None else model_config
    if caption_source is not None:
        config.pop(GENERATION_GEOMETRY_CAPTIONS_KEY, None)
        for key in CAPTION_METADATA_KEYS:
            if key in caption_source:
                config[key] = caption_source[key]
    (output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def write_transformer_config(
    base: Path, output: Path, model_config: dict[str, Any] | None, *, action_gen: bool, sound_gen: bool
) -> dict[str, Any]:
    """transformer/config.json: the base copy, or the document-derived metadata over it."""
    base_transformer = json.loads((base / TRANSFORMER_DIR / "config.json").read_text())
    transformer = (
        derive_transformer_metadata(base_transformer, model_config, action_gen=action_gen, sound_gen=sound_gen)
        if model_config is not None
        else dict(base_transformer)
    )
    (output / TRANSFORMER_DIR).mkdir(parents=True, exist_ok=True)
    (output / TRANSFORMER_DIR / "config.json").write_text(json.dumps(transformer, indent=2, sort_keys=True) + "\n")
    return {key: transformer[key] for key in transformer if base_transformer.get(key) != transformer[key]}


def write_scheduler(output: Path, model_config: dict[str, Any] | None) -> str | None:
    """A distilled document replaces the copied scheduler with the legacy FlowMatchEulerDiscreteScheduler and names it
    in model_index.json; returns the scheduler class written, or None when the base scheduler stays."""
    scheduler = distilled_scheduler(model_config) if model_config is not None else None
    if scheduler is None:
        return None
    scheduler_dir = output / "scheduler"
    if scheduler_dir.exists():
        shutil.rmtree(scheduler_dir)
    scheduler.save_pretrained(str(scheduler_dir))
    class_name = type(scheduler).__name__
    model_index_path = output / "model_index.json"
    if model_index_path.is_file():
        model_index = json.loads(model_index_path.read_text())
        model_index["scheduler"] = ["diffusers", class_name]
        model_index_path.write_text(json.dumps(model_index, indent=2) + "\n")
    return class_name


def _remove_partial_output(output: Path, *, created: bool) -> None:
    """Undo a failed export: the output directory when this run created it, else its contents (it was empty)."""
    if created:
        shutil.rmtree(output, ignore_errors=True)
        return
    for entry in output.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)


def export_snapshot(
    *,
    checkpoint_path: Path,
    base_snapshot: Path,
    output: Path,
    model_config: dict[str, Any] | None = None,
    use_ema_weights: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    max_shard_size: int = 5 * _GIB,
    max_load_size: int = 480 * _GIB,
    repo_id: str | None = None,
    radar: RadarExport | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """Run the export; returns a summary dict (also written as ``export_summary.json`` next to the snapshot)."""
    if dtype not in _DTYPES.values():
        raise ExportError(f"Unsupported floating export dtype: {dtype}.")
    if max_shard_size <= 0 or max_load_size <= 0:
        raise ExportError("Shard and load-window sizes must be positive.")
    if not checkpoint_path.is_dir():
        raise ExportError(f"{checkpoint_path} is not a directory.")
    if not (base_snapshot / "config.json").is_file() or not (base_snapshot / TRANSFORMER_DIR / "config.json").is_file():
        raise ExportError(
            f"{base_snapshot} is not a diffusers snapshot (config.json + transformer/config.json required)."
        )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} exists and is not empty; use a new output directory.")
    checkpoint = CheckpointInput(checkpoint_path, use_ema_weights=use_ema_weights, dtype=dtype)
    document_source = "base snapshot"
    if model_config is not None:
        document_source = "--model-config"
    elif checkpoint.document is not None:
        model_config, document_source = checkpoint.document, "the flat export's config.json"
    base_metadata = published_transformer_metadata(base_snapshot)
    # The legacy conversion resolves action_gen / sound_gen from the config flag OR the presence of the weights.
    published_present = {name for name in (checkpoint.published_name(n) for n in checkpoint.tensor_names) if name}
    flags: dict[str, bool | None] = {"action_gen": None, "sound_gen": None}
    expected_names: frozenset[str] | None = None
    if model_config is not None:
        try:
            flags = dict(document_generation_flags(model_config, published_present))
            expected_names = document_tensor_names(
                frozenset(base_metadata),
                model_config,
                action_gen=bool(flags["action_gen"]),
                sound_gen=bool(flags["sound_gen"]),
            )
            # These pure metadata constructors otherwise run only after the
            # expensive weights have been written. Reject invalid documents
            # before creating any part of a snapshot, using the same legacy rules.
            base_transformer = json.loads((base_snapshot / TRANSFORMER_DIR / "config.json").read_text())
            derive_transformer_metadata(
                base_transformer, model_config, action_gen=bool(flags["action_gen"]), sound_gen=bool(flags["sound_gen"])
            )
            distilled_scheduler(model_config)
        except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
            raise ExportError(f"The model document cannot be realised from the base snapshot: {exc}") from exc
    # Radar heads are added to the base's layout by the bundled codec's declarations; without a bundle a radar document
    # is refused here, before any weights are written, rather than by the inference loader later.
    radar_declarations: dict[str, Any] | None = None
    radar_bundle: dict[str, Any] | None = None
    reference_metadata = base_metadata
    in_force = (
        model_config if model_config is not None else json.loads((base_snapshot / "config.json").read_text())["model"]
    )
    if radar is not None:
        if not radar.checkpoint.is_file():
            raise ExportError(
                f"--radar-tokenizer-checkpoint {radar.checkpoint} is not a local file (no S3 on the route)."
            )
        if radar.codec_dtype not in RADAR_CODEC_DTYPES:
            raise ExportError(f"--radar-codec-dtype must be one of {RADAR_CODEC_DTYPES}, got {radar.codec_dtype!r}.")
        # The radar settings the route reads from the document (radar_attends_captions, radar_patch_spatial_hw,
        # radar_independent_inference_noise, ...) must be the recipe's, not the base's or the code's defaults: only the
        # head shapes are cross-checked against the weights, so a document without them would export silently.
        missing_keys = missing_radar_recipe_keys(model_config)
        if missing_keys:
            raise ExportError(
                f"A radar export needs the training recipe's model document ({document_source} is not one that "
                f"declares the radar settings); missing {', '.join(missing_keys)}. Pass --model-config with the model "
                "block scripts/export_model.py composes from the radar experiment (or export from its flat stage-1 "
                "export), so the snapshot samples with the radar settings it was trained with."
            )
        try:
            radar_bundle = radar_vae_config(
                registered_radar_tokenizer_config(radar.tokenizer_config), fps=radar.fps, dtype=radar.codec_dtype
            )
            radar_declarations = radar_model_declarations(radar_bundle)
            radar_declarations["radar_independent_inference_noise"] = radar.independent_inference_noise
            shapes = radar_tensor_shapes(
                radar_document(base_snapshot, model_config, radar_declarations),
                {name: tuple(tensor.shape) for name, tensor in base_metadata.items()},
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise ExportError(f"The radar codec cannot be declared on this snapshot: {exc}") from exc
        reference_metadata = dict(base_metadata)
        reference_metadata.update(
            {name: torch.empty(shape, dtype=torch.float32, device="meta") for name, shape in shapes.items()}
        )
        expected_names = (expected_names if expected_names is not None else frozenset(base_metadata)) | frozenset(
            shapes
        )
    elif isinstance(in_force.get("config"), dict) and in_force["config"].get("radar_state_ch") is not None:
        raise ExportError(
            "The model document declares radar_state_ch but no radar codec is bundled; pass "
            "--radar-tokenizer-checkpoint (and the codec's settings) so the snapshot ships radar_vae/."
        )
    mapping, dropped, vision_tower = plan_transformer_export(checkpoint, reference_metadata, dtype, expected_names)
    if vision_tower and model_config is not None and not document_includes_visual(model_config):
        # export_model.py bundles the reasoner checkpoint's ViT by default (``--vit``) even when the model builds no
        # vision tower. Without include_visual these tensors belong to no module of the documented model, so they are
        # neither compared with nor substituted for anything; the base's vision_encoder/ is copied as usual.
        log(
            f"Ignoring the checkpoint's {len(vision_tower)} vision-tower tensors: the model document does not enable "
            "include_visual, so the model has no vision tower."
        )
    elif vision_tower:
        # A flat export of an include_visual model carries the frozen reasoner ViT; the copied vision_encoder/ is it
        # exactly when every tensor is equal. Only a changed (trained) vision tower is refused.
        changed = changed_vision_tower(checkpoint, vision_tower, base_snapshot)
        if changed:
            raise ExportError(
                f"{len(changed)} of the checkpoint's {len(vision_tower)} vision-tower tensors ({changed[0]!r}, ...) "
                "differ from the base snapshot's vision_encoder/; exporting a trained vision tower is not supported "
                "here (the base snapshot's vision_encoder/ is copied)."
            )
        log(f"The checkpoint's {len(vision_tower)} vision-tower tensors equal the base snapshot's vision_encoder/.")
    log(
        f"Streaming {len(mapping)} transformer tensors from {checkpoint_path} ({checkpoint.kind}, {checkpoint.namespace!r}) ..."
    )
    created = not output.exists()
    output.mkdir(parents=True, exist_ok=True)
    try:
        if radar is not None:
            assert radar_bundle is not None
            try:
                export_radar_vae(
                    radar.checkpoint,
                    output,
                    tokenizer_config=registered_radar_tokenizer_config(radar.tokenizer_config),
                    fps=radar.fps,
                    dtype=radar.codec_dtype,
                    log=log,
                )
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                # nothing but the bundle was written yet: leave the output as it was found
                shutil.rmtree(output / "radar_vae", ignore_errors=True)
                if created:
                    shutil.rmtree(output, ignore_errors=True)
                raise ExportError(f"The radar tokenizer could not be bundled: {exc}") from exc
        write_transformer_shards(
            checkpoint,
            mapping,
            reference_metadata,
            output / TRANSFORMER_DIR,
            dtype=dtype,
            max_shard_size=max_shard_size,
            max_load_size=max_load_size,
            log=log,
        )
        copied = copy_base_components(base_snapshot, output, exported=("radar_vae",) if radar is not None else ())
        write_root_config(base_snapshot, output, model_config, checkpoint.root_config, radar_declarations)
        transformer_changes = write_transformer_config(
            base_snapshot,
            output,
            model_config,
            action_gen=bool(flags["action_gen"]),
            sound_gen=bool(flags["sound_gen"]),
        )
        scheduler_class = write_scheduler(output, model_config)
        _write_diffusers_weight_index(output)
        if (output / "model_index.json").is_file():
            _write_modular_model_index(output, repo_id=repo_id or output.name)
        summary = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_kind": checkpoint.kind,
            "base_snapshot": str(base_snapshot),
            "source_namespace": checkpoint.namespace,
            "dtype": str(dtype).removeprefix("torch."),
            "transformer_tensors": len(mapping),
            "dropped_source_tensors": sorted(dropped),
            "copied_from_base": copied,
            "model_config_source": document_source,
            "generation_flags": flags,
            "transformer_config_changes": transformer_changes,
            "scheduler": scheduler_class or "base snapshot",
            "radar": (
                None
                if radar is None
                else {
                    "tokenizer_checkpoint": str(radar.checkpoint),
                    "tokenizer_config": radar.tokenizer_config,
                    "fps": radar.fps,
                    "codec_dtype": radar.codec_dtype,
                    "independent_inference_noise": radar.independent_inference_noise,
                    "heads": sorted(name for name in mapping if name.startswith(("radar_proj_in.", "radar_proj_out."))),
                    # Surround radar: the per-sensor embedding rows (absent for a front-radar document).
                    "sensor_embedding": "radar_sensor_embed.weight" in mapping,
                }
            ),
        }
        (output / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        log(
            f"Exported {output}: {len(mapping)} transformer tensors, {len(copied)} files copied from the base snapshot."
        )
        return summary
    except BaseException:
        # Anything after the first write (the radar bundle, a shard, the base copy, the config files, an interrupt)
        # leaves a snapshot that would load as a different model: remove what this run created.
        _remove_partial_output(output, created=created)
        raise


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="DCP checkpoint directory (.metadata) or flat stage-1 export directory",
    )
    parser.add_argument("--base-snapshot", type=Path, required=True, help="published diffusers snapshot directory")
    parser.add_argument("--output", type=Path, required=True, help="new, empty output directory")
    parser.add_argument(
        "--model-config",
        type=Path,
        help="JSON document: the exported `model` block (default: a flat export's own, else the base's)",
    )
    parser.add_argument("--no-ema", action="store_true", help="export the `net.` weights even when `net_ema.` exists")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bf16")
    parser.add_argument("--max-shard-size-gib", type=float, default=5.0)
    parser.add_argument("--max-load-size-gib", type=float, default=480.0)
    parser.add_argument(
        "--repo-id", help="name written into modular_model_index.json (default: the output directory name)"
    )
    parser.add_argument(
        "--radar-tokenizer-checkpoint",
        type=Path,
        help="local radar tokenizer checkpoint (.pt) to bundle as radar_vae/; required for a radar checkpoint",
    )
    parser.add_argument(
        "--radar-tokenizer-config",
        default="radar_tokenizer_v8",
        help="registered radar_tokenizer config whose constructor settings the checkpoint was trained with",
    )
    parser.add_argument("--radar-fps", type=float, default=20.0, help="radar scan rate the DiT was trained on (Hz)")
    parser.add_argument(
        "--radar-independent-inference-noise",
        action="store_true",
        help="declare the recipe's radar_independent_inference_noise=True (radar noise from its own seed stream)",
    )
    parser.add_argument(
        "--radar-codec-dtype",
        choices=RADAR_CODEC_DTYPES,
        default="float32",
        help="radar codec compute dtype; must be the one the DiT was trained with",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    model_config = json.loads(args.model_config.read_text()) if args.model_config else None
    try:
        export_snapshot(
            checkpoint_path=args.checkpoint,
            base_snapshot=args.base_snapshot,
            output=args.output,
            model_config=model_config,
            use_ema_weights=not args.no_ema,
            dtype=_DTYPES[args.dtype],
            max_shard_size=int(args.max_shard_size_gib * _GIB),
            max_load_size=int(args.max_load_size_gib * _GIB),
            repo_id=args.repo_id,
            radar=(
                RadarExport(
                    checkpoint=args.radar_tokenizer_checkpoint,
                    tokenizer_config=args.radar_tokenizer_config,
                    fps=args.radar_fps,
                    codec_dtype=args.radar_codec_dtype,
                    independent_inference_noise=args.radar_independent_inference_noise,
                )
                if args.radar_tokenizer_checkpoint is not None
                else None
            ),
        )
    except (ExportError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
