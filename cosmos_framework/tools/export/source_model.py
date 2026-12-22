# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The converters' view of the source model after the legacy HF wrapper's retirement (RF-032-4 section 41.4).

Legacy ``packages/cosmos3/cosmos3/model.py`` wrapped the training model in a ``transformers.PreTrainedModel``
(``Cosmos3OmniConfig`` / ``Cosmos3OmniModel``). The mother split that wrapper -- ``Cosmos3OmniModel.from_pretrained_dcp``
into ``inference/loading/mot.py:load_mot_network`` and ``_load_model`` into
``checkpoint/formats/diffusers.py:load_diffusers_weights`` -- and retired the classes. A DCP's training document names
legacy ``_target_`` paths, which the route never instantiates (``configs.core.serialization.structure_config`` would import
them: probe job 2803351). The two copied converters used the wrapper at four sites; this module gives them the same facts
through the route's own loading and the route's own document derivation (QA ruling 2026-10-31, option (2)):

* :func:`source_model_dict` -- the ``model`` block of an export directory's ``config.json`` as the wrapper's ``__init__``
  left it (currency check, public aliases restored): legacy ``Cosmos3OmniConfig.from_pretrained(path).model``;
* :func:`write_source_config` -- that ``config.json`` as ``Cosmos3OmniModel.from_pretrained_dcp`` + ``save_pretrained``
  wrote it (the inference parallelism / compile / quantization blocks and the attention IO layout set, aliases rebuilt);
* :func:`load_source_state_dict` -- the trainer-namespaced (``net.``) state dict of a published snapshot: legacy
  ``get_model_state_dict(Cosmos3OmniModel.from_pretrained_dcp(path, config=...).model)``;
* :func:`source_architecture` -- the facts the converter reads from the meta-device source architecture (``_tmp.net.*``,
  ``_tmp.net.config``, ``_tmp.net.language_model.config``, ``_tmp.config``), derived from the document; every rule cites
  the constructor line it mirrors (``model/mot/network.py``) and nothing is instantiated. The language model's
  configuration is built the way the training recipes build it (``configs/base/defaults/reasoner.py``:
  ``create_vlm_config(base_config=<MoTConfig>.from_json_file(...), **overrides)``) from the shipped resource the document's
  ``cosmos3://vfm/`` URI names.
"""

from __future__ import annotations

import copy
import importlib.resources
import json
import shutil
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import attrs
import torch
import transformers
from torch import nn

from cosmos_framework.checkpoint.formats.diffusers_export import (
    _document_parts,
    _get_config_value,
    radar_tensor_shapes,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.configs.core.lazy_call import LazyCall
from cosmos_framework.configs.core.serialization import unstructure_config
from cosmos_framework.data.sequence_packing.common.spatial_patch import normalize_spatial_patch_hw
from cosmos_framework.inference.config.document import structure_inference_model
from cosmos_framework.tools.export.public_model_config import (
    build_public_model_config,
    check_exported_model_config_is_current,
    model_config_uses_public_aliases,
    restore_model_config_from_public_model_config,
    strip_internal_context_parallel,
)
from cosmos_framework.tools.export.source_config_view import LegacyDefaultsView
from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig

if TYPE_CHECKING:
    import torch

# legacy model.py:477-480 -- kept as data in the written config.json; nothing resolves it on the route.
AUTO_MAP = {
    "AutoConfig": "cosmos3.model.Cosmos3OmniConfig",  # rw13-n: legacy-name -- exported document contract
    "AutoModel": "cosmos3.model.Cosmos3OmniModel",  # rw13-n: legacy-name -- exported document contract
}
MODEL_TYPE = "cosmos3_omni"  # legacy model.py:467
ATTENTION_IO_LAYOUT = "sequence_sharded"  # legacy model.py:563 (from_pretrained_dcp default)

_PUBLIC_VFM_URI_PREFIX = "cosmos3://vfm/"  # public_model_config._PUBLIC_VFM_URI_PREFIX
# The document's language-model base configuration: public alias (public_model_config._TARGET_ALIASES) or the legacy
# path it restores to -> the shadow MoT config class (manifest rows models/mot/unified_mot.py -> model/mot/unified_mot.py).
_MOT_CONFIG_CLASSES = {
    "qwen3_vl_mot_config_from_json_file": "Qwen3VLMoTConfig",
    "qwen3_vl_moe_mot_config_from_json_file": "Qwen3VLMoeMoTConfig",
    "nemotron3_dense_vl_mot_config_from_json_file": "Nemotron3DenseVLMoTConfig",
}
_CREATE_VLM_CONFIG = "create_vlm_config"  # manifest row configs/base/defaults/reasoner.py:create_vlm_config
# Legacy file prefixes of the shipped reasoner resources (public_model_config._public_string_from_i4_file_prefix and
# _replace_i4_file_prefix) -> the shadow package (manifest rows models/reasoner/<family>/configs/*.json ->
# model/reasoner/<family>/configs/, M-1.20).
_REASONER_RESOURCE_PREFIXES = (
    "models/vlm/",
    "models/reasoner/",
    "projects/cosmos3/cosmos3/models/vlm/",
    "projects/cosmos3/cosmos3/models/reasoner/",
    "cosmos_framework/model/reasoner/",  # the shadow tree (public_model_config._replace_shadow_file_prefix)
)
_REASONER_PACKAGE = "cosmos_framework.model.reasoner"


def _wrapper_model(model: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
    """legacy model.py:469-476 (``Cosmos3OmniConfig.__init__``): currency check, public aliases restored."""
    check_exported_model_config_is_current(model)
    if model is not None and model_config_uses_public_aliases(model):
        return restore_model_config_from_public_model_config(model), True
    return dict(model or {}), False


def source_model_dict(checkpoint_path: Path) -> dict[str, Any]:
    """The ``model`` block of ``<checkpoint_path>/config.json``: legacy ``Cosmos3OmniConfig.from_pretrained(path).model``."""
    document = json.loads((Path(checkpoint_path) / "config.json").read_text(encoding="utf-8"))
    model, _ = _wrapper_model(document.get("model"))
    return model


def write_source_config(output_dir: Path, model: Mapping[str, Any]) -> Path:
    """Write ``config.json`` as the legacy DCP converter did (``convert_model_to_dcp.py:52-53`` + ``:66``).

    ``Cosmos3OmniConfig(model=...)`` restored the aliases, ``from_pretrained_dcp`` wrote the inference parallelism /
    attention IO layout / compile / quantization blocks into ``model["config"]`` (model.py:563-566 through the setters
    :494-519, unstructured ``LazyCall``s), and ``save_pretrained`` serialized ``to_dict()`` -- the aliases rebuilt when the
    input used them (:482-487) -- with ``PretrainedConfig.to_json_string(use_diff=True)``: ``auto_map``, ``model``,
    ``model_type`` and ``transformers_version``, sorted, indented by two, newline-terminated.
    """
    restored, public = _wrapper_model(copy.deepcopy(dict(model)))
    config = restored.setdefault("config", {})
    config["parallelism"] = unstructure_config(LazyCall(ParallelismConfig)(**attrs.asdict(ParallelismConfig())))
    if public:
        strip_internal_context_parallel(config)
    config["attention_io_layout"] = ATTENTION_IO_LAYOUT
    config["compile"] = unstructure_config(LazyCall(CompileConfig)(**attrs.asdict(CompileConfig())))
    config["quantization"] = unstructure_config(LazyCall(QuantizationConfig)(**attrs.asdict(QuantizationConfig())))
    document = {
        "auto_map": dict(AUTO_MAP),
        "model": build_public_model_config(restored) if public else restored,
        "model_type": MODEL_TYPE,
        "transformers_version": transformers.__version__,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "config.json"
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def copy_source_checkpoint_json(source_dir: Path, output_dir: Path) -> bool:
    """Carry the source's ``checkpoint.json`` when it has one.

    Only DCP-format source repositories (e.g. Cosmos3-Nano) publish it; Diffusers-layout ones (e.g. Cosmos3-Edge) do not.
    """
    source = source_dir / "checkpoint.json"
    if not source.is_file():
        return False
    shutil.copy(source, output_dir / "checkpoint.json")
    return True


def _is_diffusers_snapshot(path: Path) -> bool:
    """Whether ``path`` is a diffusers-format release rather than a flat Hugging Face export -- legacy's acceptance set.

    Legacy ``_is_diffusers_checkpoint`` (main ``model.py:257-263``) requires the root ``model.safetensors.index.json``; with it, the
    snapshot is diffusers when ``model_index.json`` exists or when the index lists a diffusers model weight path (every path not
    dropped by ``_should_drop_diffusers_weight_path``, i.e. ``transformer/`` or ``vision_encoder/`` shards). Without the root index
    legacy's ``_diffusers_weight_map`` raises ``FileNotFoundError``, so a snapshot that carries only ``model_index.json`` or the
    transformer component (``transformer/config.json`` or its own index) was never loadable there; such a layout is refused here
    with an explicit error (Maosheng, tracked change) instead of falling into the flat-export reader. A flat export has none of the markers."""
    index_path = path / "model.safetensors.index.json"
    if not index_path.is_file():
        markers = [
            name
            for name in (
                "model_index.json",
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors.index.json",
            )
            if (path / name).is_file()
        ]
        if markers:
            raise FileNotFoundError(
                f"{path} looks like a diffusers snapshot ({', '.join(markers)} present) but has no root model.safetensors.index.json; "
                "legacy's loader requires the root index (model.py _diffusers_weight_map) and this reader follows it -- re-export the "
                "snapshot with its root index (or convert from the flat export instead)."
            )
        return False
    if (path / "model_index.json").is_file():
        return True
    weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{index_path} does not contain a safetensors weight_map.")
    return any(
        isinstance(shard, str) and shard.startswith(("transformer/", "vision_encoder/"))
        for shard in weight_map.values()
    )


def _load_flat_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """The trainer-namespaced state dict of a flat Hugging Face export (``export_model.py``'s output).

    Legacy ``_load_model`` (``CheckpointType.HF``, not diffusers) read the root ``model*.safetensors`` into
    ``get_model_state_dict(Cosmos3OmniModel)``, whose network parameters are ``model.net.<name>``; the converter then took
    ``get_model_state_dict(hf_model.model)``, which names the same parameters ``net.<name>``. The tensors are returned as
    stored (the export's dtype); tensors outside ``model.net.`` are not network parameters and are not returned."""
    import safetensors.torch

    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index_path} does not contain a safetensors weight_map.")
        shards = sorted(set(weight_map.values()))
    else:
        shards = ["model.safetensors"]
    prefix = "model.net."
    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        for name, tensor in safetensors.torch.load_file(str(path / shard), device="cpu").items():
            if name.startswith(prefix):
                state["net." + name[len(prefix) :]] = tensor
    if not state:
        raise ValueError(f"{path} has no 'model.net.*' tensors; it is not a Cosmos3 flat export or diffusers snapshot.")
    return state


def load_source_state_dict(snapshot_path: Path) -> dict[str, torch.Tensor]:
    """The trainer-namespaced state dict of a published snapshot or a flat export (``convert_model_to_dcp.py:52-54``).

    Legacy built ``Cosmos3OmniModel.from_pretrained_dcp(hf_path, config=...)`` -- the training model instantiated on
    ``COSMOS_DEVICE=cpu`` in the configuration's precision with the checkpoint's weights loaded onto its network
    (model.py:557-640) -- and took ``get_model_state_dict(hf_model.model)``, whose parameters are the network's under
    ``net.``. A diffusers snapshot loads the same network through ``load_mot_network`` (the mother's split target of
    ``from_pretrained_dcp``) on the CPU in the snapshot's precision and prefixes the trainer namespace; a flat export (the
    ``export_model`` output, legacy's ``CheckpointType.HF`` non-diffusers branch) is read from its ``model*.safetensors``
    (:func:`_load_flat_state_dict`).
    """
    path = Path(snapshot_path)
    if not _is_diffusers_snapshot(path):
        return _load_flat_state_dict(path)

    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
    from cosmos_framework.inference.loading.mot import load_mot_network

    snapshot = DiffusersSnapshot.from_pretrained(path)
    construction, network_class = _source_network_construction(snapshot)
    # A Qwen3-VL publication that bundles vision_encoder/ converts with its visual tower (legacy built the tower with
    # every Nano / Super load and the public converter carried the vision_encoder/ shards): the DCP then holds
    # ``net.language_model.visual.*`` for the recipes that build the tower (the public DPO recipe, reasoner-vision SFT).
    include_visual = _snapshot_bundles_visual_tower(snapshot)
    with network_class:
        # a bidirectional snapshot takes the loader's own published-config resolution, as before (P1b touches causal students only)
        network = (
            load_mot_network(snapshot, device="cpu", include_visual=include_visual)
            if construction is None
            else load_mot_network(snapshot, device="cpu", include_visual=include_visual, pipeline_config=construction)
        )
    return {f"net.{name}": tensor for name, tensor in network.state_dict().items()}


def _snapshot_bundles_visual_tower(snapshot: Any) -> bool:
    """``inference.loading.visual.bundles_visual_tower`` for a published snapshot; a source without a weight map
    (a construction stand-in) bundles nothing."""
    if getattr(snapshot, "weight_map", None) is None:
        return False
    from cosmos_framework.inference.loading.visual import bundles_visual_tower

    return bool(bundles_visual_tower(snapshot))


def _source_network_construction(snapshot: Any) -> tuple[Any | None, AbstractContextManager[Any]]:
    """The configuration and network class the published network is built from, as the original and the route's inference
    loader build it.

    Legacy ``Cosmos3OmniModel`` instantiated the published ``model`` block: for a causal student that is ``OmniMoTCausalModel``,
    whose ``build_net`` constructs ``InteractiveCosmos3VFMNetwork`` from the construction config (multiview replay students are
    built as a non-causal multiview network, ``joint_attn_implementation="multiview"`` with ``video_temporal_causal=False``, the
    causal facts bound afterwards; omni_mot_causal_model.py:654-686). The route's inference loader does the same through the
    Interactive manifest (``runtime/manifests/interactive/mot_inference.build_interactive_executor_from_hf``); the base
    ``Cosmos3VFMNetwork`` refuses the published ``multiview`` + causal combination outright (``model/mot/network.py``). Returns
    ``(None, nullcontext())`` for a bidirectional snapshot so :func:`load_mot_network` resolves the published config itself.

    No ``require_replay_cudnn`` here: that check guards cuDNN replay at RUN time (the inference loader calls it before
    constructing a cuDNN replay network, on the CUDA construction device); a conversion loads weights and runs no attention,
    so the exporter -- which constructs on the CPU like legacy's -- takes the architecture-only construction, whose
    device-independent geometry builds the same modules, and converts the replay students that legacy's CPU-forced exporter
    cannot build (P1 acceptance finding F7, run_2950581_v2).
    """
    # the published causal flag as inference/config/hf.py reads it (the transformer metadata keeps precedence over model.config)
    published = getattr(snapshot, "config", None)
    model_block = published.get("model", {}) if isinstance(published, Mapping) else {}
    settings = model_block.get("config", {}) if isinstance(model_block, Mapping) else {}
    transformer = getattr(snapshot, "transformer", None)
    causal = (
        transformer.get("video_temporal_causal")
        if isinstance(transformer, Mapping) and "video_temporal_causal" in transformer
        else settings.get("video_temporal_causal", False)
        if isinstance(settings, Mapping)
        else False
    )
    if not causal:
        return None, nullcontext()
    from cosmos_framework.inference.loading.mot import _pipeline_config_from_snapshot

    config = _pipeline_config_from_snapshot(snapshot)
    try:
        from cosmos_framework.model.mot.causal.network import InteractiveCosmos3VFMNetwork
        from cosmos_framework.runtime.manifests import mot as mot_manifest
        from cosmos_framework.runtime.manifests.interactive import causal_selectors
        from cosmos_framework.runtime.manifests.interactive.mot_inference import causal_pipeline_config
    except ModuleNotFoundError as exc:  # the released package ships no Interactive leaf
        raise ValueError(
            "Exporting a causal (video_temporal_causal) student needs the Interactive manifest, which is not part of this "
            "installation."
        ) from exc
    causal = causal_pipeline_config(config, snapshot.config)
    # Export runs no attention: build the device-independent replay geometry.
    replay = causal_selectors.resolve_construction(causal, device=None)
    if (
        replay is None
    ):  # single-view causal students build the base network from the causal config (three_way attention)
        return causal, nullcontext()
    return (
        replay.construction_config(causal),
        patch.object(mot_manifest, "Cosmos3VFMNetwork", InteractiveCosmos3VFMNetwork),
    )


def _reasoner_resource(value: str) -> Path:
    """The shipped file a document's language-model ``json_file`` names (``cosmos3://vfm/models/vlm/...``, or the legacy
    repository path the alias restore produced); a path that names no shipped resource and exists is taken as is.

    The shipped-resource prefixes are matched before the existing-path case: the legacy repository path also exists
    relative to an i4 checkout's root (the legacy package's own copy), so taking an existing path first made the result
    depend on the working directory (the framework CI runs pytest from the clone root since main 5f9c2eed886).
    """
    text = value.removeprefix(_PUBLIC_VFM_URI_PREFIX)
    # Published snapshots can contain repository-relative resources underneath
    # a project-specific VFM root. Only translate its model-family JSON layout.
    parts = Path(value).parts
    if (
        len(parts) == 8
        and parts[0] == "projects"
        and parts[2:5] == ("vfm", "models", "vlm")
        and parts[6] == "configs"
        and parts[7].endswith(".json")
        and ".." not in parts
    ):
        text = "/".join(parts[3:])
    for prefix in _REASONER_RESOURCE_PREFIXES:
        if text.startswith(prefix):
            relative = text[len(prefix) :]
            if relative.startswith("nemotron_3_dense_vl/"):
                relative = "nemotron/" + relative.removeprefix("nemotron_3_dense_vl/")
            resource = importlib.resources.files(_REASONER_PACKAGE).joinpath(relative)
            with importlib.resources.as_file(resource) as path:
                if path.is_file():
                    return path
            raise FileNotFoundError(
                f"The language-model configuration {value!r} is not a shipped reasoner resource ({path})."
            )
    candidate = Path(value)
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"The language-model configuration {value!r} names no shipped reasoner resource.")


def _target_name(block: Mapping[str, Any]) -> str:
    target = block.get("_target_", block.get("_target"))
    if not isinstance(target, str) or not target:
        raise ValueError(f"The document block {sorted(block)} names no target.")
    return target


def _mot_config_class(target: str) -> type:
    """The shadow MoT config class a ``base_config`` target names (alias or ``<module>.<Class>.from_json_file``)."""
    name = _MOT_CONFIG_CLASSES.get(target)
    if name is None:
        head, _, method = target.rpartition(".")
        if method == "from_json_file" and head.rpartition(".")[2] in _MOT_CONFIG_CLASSES.values():
            name = head.rpartition(".")[2]
    if name is None:
        raise ValueError(f"Unsupported language-model base configuration target {target!r}.")
    from cosmos_framework.model.mot import unified_mot

    return getattr(unified_mot, name)


def language_model_config(model: Mapping[str, Any]) -> Any:
    """``language_model.config`` of the source network, built as the training recipes build it.

    ``Cosmos3VFMNetwork.from_config`` instantiates ``config.vlm_config.model_instance`` (network.py:323) and stores
    ``language_model.config`` as the network's ``vlm_config`` (:327); the documents carry that instance as
    ``create_vlm_config(base_config=<MoTConfig>.from_json_file(json_file), **overrides)`` (configs/base/defaults/
    reasoner.py:47-51, :126-248). Only the configuration is built here, from the shipped resource; no model.
    """
    from cosmos_framework.configs.base.defaults.reasoner import create_vlm_config

    _, _, _, vlm_instance_cfg = _document_parts(model)
    if _target_name(vlm_instance_cfg).rpartition(".")[2] != _CREATE_VLM_CONFIG:
        raise ValueError(f"Unsupported language-model configuration target {_target_name(vlm_instance_cfg)!r}.")
    base = _get_config_value(vlm_instance_cfg, name="base_config")
    if not isinstance(base, Mapping):
        raise ValueError("The language-model configuration has no base_config block.")
    config_class = _mot_config_class(_target_name(base))
    json_file = _reasoner_resource(str(_get_config_value(base, name="json_file")))
    overrides = {
        key: value for key, value in vlm_instance_cfg.items() if key not in ("_target_", "_target", "base_config")
    }
    return create_vlm_config(base_config=LazyCall(config_class.from_json_file)(json_file=str(json_file)), **overrides)


def source_architecture(model: Mapping[str, Any]) -> SimpleNamespace:
    """The source architecture's facts (``_convert_model_to_diffusers.py:1436-1444``, read at :1449-1520).

    Legacy instantiated ``Cosmos3OmniModel(source_config).model`` on the meta device and read ``_tmp.net.*``,
    ``_tmp.net.config``, ``_tmp.net.language_model.config`` and ``_tmp.config``. The same facts come from the document:
    ``config`` is the model configuration as data (``_tmp.config``); ``net`` carries the constructor's derivations --
    network.py ``__init__`` :389-393 (``hidden_size`` .. ``num_hidden_layers`` from the text config), :507 / :511 / :516
    (``latent_patch_size`` = ``diffusion_expert_config.patch_spatial``, ``timestep_scale``, ``latent_channel`` =
    ``state_ch``), :517 (``patch_latent_dim = latent_patch_size**2 * latent_channel``), ``from_config`` :325 / :356
    (``timestep_scale = timestep_range / num_train_timesteps``), the projector modules the constructor creates
    (:559-577: ``action2llm`` / ``llm2action`` and the action embedding under ``action_gen``, ``sound2llm`` /
    ``llm2sound`` and the sound embedding under ``sound_gen``; ``sound2llm.in_features = sound_dim``, :574) -- and
    ``net.config`` the ``Cosmos3VFMNetworkConfig`` fields ``from_config`` fills from the document (:328-370).
    """
    restored, _ = _wrapper_model(copy.deepcopy(dict(model)))
    model_cfg, dec, _, _ = _document_parts(restored)
    view = structure_inference_model(restored)
    vlm_config = language_model_config(restored)
    # network.py:388 on ``config.vlm_config`` (= language_model.config = full_config); the MoT config's text_config is that object
    text_config = vlm_config.text_config
    rf_inference_cfg = _get_config_value(model_cfg, name="rectified_flow_inference_config", default=None)
    num_train_timesteps = int(_get_config_value(rf_inference_cfg, name="num_train_timesteps", default=1000))
    latent_patch_size = int(_get_config_value(dec, name="patch_spatial"))
    latent_channel = int(_get_config_value(model_cfg, name="state_ch"))
    action_gen = bool(_get_config_value(model_cfg, name="action_gen", default=False))
    sound_gen = bool(_get_config_value(model_cfg, name="sound_gen", default=False))
    sound_dim = _get_config_value(model_cfg, name="sound_dim", default=None)
    # network.py:540-569 -- the sensor-side modules the converter attaches to the target transformer
    # (_convert_model_to_diffusers.py:1463-1470, :1775-1784) and then reads through ``transformer.state_dict()``:
    # unlike the action/sound facts (dimensions only), these must be real modules with legacy's shapes.
    num_view_embeddings = int(_get_config_value(dec, name="num_view_embeddings", default=0) or 0)
    lidar_state_ch = _get_config_value(model_cfg, name="lidar_state_ch", default=None)
    lidar_patch_spatial_hw = _get_config_value(dec, name="lidar_patch_spatial_hw", default=None)
    enable_input_bias = bool(_get_config_value(model_cfg, name="enable_input_bias", default=True))
    net_config = SimpleNamespace(  # from_config :328-370
        vlm_config=vlm_config,
        base_fps=_get_config_value(dec, name="base_fps"),
        enable_fps_modulation=_get_config_value(dec, name="enable_fps_modulation"),
        vision_gen=_get_config_value(model_cfg, name="vision_gen"),
        action_gen=action_gen,
        sound_gen=sound_gen,
        action_dim=_get_config_value(model_cfg, name="max_action_dim"),
        num_embodiment_domains=_get_config_value(model_cfg, name="num_embodiment_domains"),
        action_io_projector_type=_get_config_value(model_cfg, name="action_io_projector_type"),
        sound_dim=sound_dim,
        sound_latent_fps=_get_config_value(model_cfg, name="sound_latent_fps"),
        enable_input_bias=_get_config_value(model_cfg, name="enable_input_bias"),
        enable_action_modality_embedding=_get_config_value(dec, name="enable_action_modality_embedding"),
        enable_sound_modality_embedding=_get_config_value(dec, name="enable_sound_modality_embedding"),
        joint_attn_implementation=_get_config_value(model_cfg, name="joint_attn_implementation"),
        video_temporal_causal=_get_config_value(model_cfg, name="video_temporal_causal"),
        temporal_compression_factor_vision=_get_config_value(
            model_cfg, name="temporal_compression_factor_vision", default=4
        ),
        temporal_compression_factor_sound=_get_config_value(
            model_cfg, name="temporal_compression_factor_sound", default=1
        ),
        latent_patch_size=latent_patch_size,
        latent_channel_size=latent_channel,
        timestep_range=_get_config_value(dec, name="timestep_range"),
    )
    net = SimpleNamespace(
        config=net_config,
        # model/mot/qwen3_vl.py:84 (legacy unified_mot.py): the language model's ``config`` is the MoT config's ``full_config``
        language_model=SimpleNamespace(config=vlm_config.full_config),
        hidden_size=text_config.hidden_size,
        num_heads=text_config.num_attention_heads,
        # network.py:402 after main acbbe3f83c2 (sync 3): the understanding tower's KV head count carries the name the
        # converter reads (legacy _convert_model_to_diffusers.py:1490 at T'').
        num_und_kv_heads=text_config.num_key_value_heads,
        head_dim=text_config.head_dim,
        num_hidden_layers=text_config.num_hidden_layers,
        latent_patch_size=latent_patch_size,
        latent_channel=latent_channel,
        patch_latent_dim=latent_patch_size**2 * latent_channel,
        timestep_scale=1.0 / float(num_train_timesteps) * float(_get_config_value(dec, name="timestep_range")),
    )
    if action_gen:  # network.py:559-570
        net.action2llm = SimpleNamespace(kind="action_io_projector")
        net.llm2action = SimpleNamespace(kind="action_io_projector")
        if bool(_get_config_value(dec, name="enable_action_modality_embedding", default=True)):
            net.action_modality_embed = SimpleNamespace(kind="parameter")
    if sound_gen:  # network.py:572-577
        net.sound2llm = SimpleNamespace(in_features=sound_dim, out_features=text_config.hidden_size)
        net.llm2sound = SimpleNamespace(in_features=text_config.hidden_size, out_features=sound_dim)
        if bool(_get_config_value(dec, name="enable_sound_modality_embedding", default=True)):
            net.sound_modality_embed = SimpleNamespace(kind="parameter")
    # network.py:556 and :563-569: rig view embedding (``diffusion_expert_config.num_view_embeddings > 0``) and the LiDAR
    # input/output projections (``lidar_state_ch`` not None). Legacy built them on the meta device through
    # ``architecture_only_model_construction``; the converter attaches the modules themselves to the target transformer
    # (``transformer.rig_view_embed`` / ``lidar_proj_in`` / ``lidar_proj_out``) and takes names, shapes and dtypes from
    # ``transformer.state_dict()`` -- so an omission here silently drops ``rig_view_embed.weight`` from the export and refuses
    # every joint camera/LiDAR checkpoint (tracked change review, note 82803364). Built weight-free on the meta device, like legacy.
    with torch.device("meta"):
        if num_view_embeddings:
            net.rig_view_embed = nn.Embedding(num_view_embeddings, text_config.hidden_size)
        if lidar_state_ch is not None:
            # network.py:159-160 (``lidar_patch_spatial_hw`` defaults to the camera patch) and :563-566
            lidar_patch_hw = normalize_spatial_patch_hw(
                latent_patch_size if lidar_patch_spatial_hw is None else lidar_patch_spatial_hw
            )
            lidar_patch_latent_dim = lidar_patch_hw[0] * lidar_patch_hw[1] * int(lidar_state_ch)
            net.lidar_patch_latent_dim = lidar_patch_latent_dim
            net.lidar2llm = nn.Linear(lidar_patch_latent_dim, text_config.hidden_size, bias=enable_input_bias)
            net.llm2lidar = nn.Linear(text_config.hidden_size, lidar_patch_latent_dim)
        camera_projection_shapes: dict[str, tuple[int, ...]] = {
            "proj_in.weight": (net.hidden_size, net.patch_latent_dim)
        }
        if enable_input_bias:
            camera_projection_shapes["proj_in.bias"] = (net.hidden_size,)
        radar_shapes = radar_tensor_shapes(restored, camera_projection_shapes)
        if radar_shapes:
            hidden_size, radar_patch_latent_dim = radar_shapes["radar_proj_in.weight"]
            net.radar2llm = nn.Linear(radar_patch_latent_dim, hidden_size, bias=enable_input_bias)
            net.llm2radar = nn.Linear(hidden_size, radar_patch_latent_dim)
            if embedding_shape := radar_shapes.get("radar_sensor_embed.weight"):
                sensor_slots, embedding_dim = embedding_shape
                net.radar_sensor_embed = nn.Embedding(sensor_slots, embedding_dim)
    # legacy ``_tmp.config``: the instantiated OmniMoTModelConfig -- absent document fields read as the class defaults
    return SimpleNamespace(net=net, config=LegacyDefaultsView(view.config, MoTPipelineConfig))
