# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.

"""Reading a checkpoint's multiview caption layout off its training config.

Shared by inference, which needs the layout to pack prompts the way the weights were
trained to read them, and by ``export_model``, which needs to record it in the exported
artifact because the training config does not travel with the weights.
"""

from collections.abc import Generator, Mapping
from typing import Any

from cosmos_framework.runtime.logging import log

__all__ = [
    "CAPTION_METADATA_KEYS",
    "GENERATION_GEOMETRY_CAPTIONS_KEY",
    "PER_VIEW_CAPTIONS_KEY",
    "PER_VIEW_CAPTION_TASK_KEY",
    "JOINT_CAM_LIDAR_TASK",
    "JOINT_CAM_LIDAR_TRANSFER_KEY",
    "SEPARATE_VIEW_TEXT_KEY",
    "find_bool_flags",
    "per_view_caption_tasks",
    "separate_view_text_caption_streams",
    "uses_generation_geometry_captions",
]

SEPARATE_VIEW_TEXT_KEY = "separate_view_text_tokenization"
PER_VIEW_CAPTIONS_KEY = "per_view_captions"

# Top-level key in an exported checkpoint's config.json. The training dataloaders are not
# part of an exported artifact, so a checkpoint that packs one caption per camera has to
# say so here or inference cannot tell and silently falls back to one merged prompt.
# Inference also carries this derived value when projecting a training configuration.

# Set on the same dataset node as SEPARATE_VIEW_TEXT_KEY. The tokenizer `task` itself is NOT in
# the config -- the text-tokenizer augmentor derives it when the dataset is built, so it never
# reaches a serialized config -- but this input to that decision is, which is what makes the task
# recoverable at export time. See datasets/multiview/multiview_dataset.py, where joint_cam_lidar
# selects "av_joint_camera_lidar_transfer".
JOINT_CAM_LIDAR_TRANSFER_KEY = "joint_cam_lidar_transfer"

JOINT_CAM_LIDAR_TASK = "av_joint_camera_lidar_transfer"

# Top-level key in an exported checkpoint's config.json, beside PER_VIEW_CAPTIONS_KEY. Knowing
# that a checkpoint packs one caption per camera does not say which system prompt those captions
# carried: a camera+LiDAR experiment trains its multiview stream under
# "av_joint_camera_lidar_transfer", and serving it as plain multiview swaps the opening turn of
# every caption with no error anywhere.
PER_VIEW_CAPTION_TASK_KEY = "per_view_caption_task"
GENERATION_GEOMETRY_CAPTIONS_KEY = "generation_geometry_captions"
CAPTION_METADATA_KEYS = (PER_VIEW_CAPTIONS_KEY, PER_VIEW_CAPTION_TASK_KEY, GENERATION_GEOMETRY_CAPTIONS_KEY)


def _as_plain_container(node: Any) -> Any:
    """An OmegaConf node as plain dicts and lists; anything else unchanged.

    Unresolved on purpose: the dataloader nodes carry interpolations into the model config
    (``tokenizer_config="${model.config.vlm_config.tokenizer}"``), so resolving them would make
    reading one boolean depend on the whole config still being resolvable.
    """
    try:
        from omegaconf import OmegaConf
    except ImportError:
        return node
    if not OmegaConf.is_config(node):
        return node
    try:
        return OmegaConf.to_container(node, resolve=False, throw_on_missing=False)
    except Exception as e:  # A config node this cannot read cannot answer the question either.
        log.debug(f"Could not read a config node while detecting the caption layout: {e}")
        return None


def find_bool_flags(node: Any, key: str, path: str = "") -> Generator[tuple[str, bool], None, None]:
    """Every boolean stored under *key* anywhere inside *node*, with the path that reached it."""
    node = _as_plain_container(node)
    if isinstance(node, Mapping):
        for node_key, value in node.items():
            child_path = f"{path}.{node_key}" if path else str(node_key)
            if node_key == key and isinstance(value, bool):
                yield path, value
            else:
                yield from find_bool_flags(value, key, child_path)
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            yield from find_bool_flags(value, key, f"{path}[{index}]")


def _find_mappings_with_flag(node: Any, key: str) -> Generator[Mapping[str, Any], None, None]:
    """Every mapping inside *node* that sets *key* to True."""
    node = _as_plain_container(node)
    if isinstance(node, Mapping):
        if node.get(key) is True:
            yield node
        for value in node.values():
            yield from _find_mappings_with_flag(value, key)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _find_mappings_with_flag(value, key)


def uses_generation_geometry_captions(config: Any) -> bool:
    """Require all caption flags on the same RGB generation stream, never across a mixture."""
    train = config.get("dataloader_train") if isinstance(config, Mapping) else getattr(config, "dataloader_train", None)
    for node in _find_mappings_with_flag(train, "add_camera_pose_info_to_caption"):
        if node.get("unified_camera_geometry") is not True or node.get("append_camera_role_to_caption") is not True:
            continue
        target = node.get("_target_")
        factory = target.rsplit(".", 1)[-1] if isinstance(target, str) else getattr(target, "__name__", None)
        if factory == "get_wrist_camera_multiview_generation_dataset":
            return True
        if factory in {"get_multiview_lance_generation_dataset", "get_multiview_lance_video_dataset"} and (
            node.get(SEPARATE_VIEW_TEXT_KEY) is True
        ):
            return True
    return False


def per_view_caption_tasks(config: Any) -> list[str]:
    """The tokenizer tasks of the streams that pack one caption per camera.

    The task names the system prompt those captions were trained under, and getting it wrong is
    silent: the captions stay well formed and only their opening turn differs from training.

    It is derived rather than read. The augmentor builds the task when the dataset is
    constructed, so a serialized config never contains it -- but the input the decision turns on
    does sit on the dataset node, beside the per-view flag itself, so the two are read together.

    Only the joint camera+LiDAR task is derived. The plain multiview task additionally depends on
    ``use_transfer_text``, which is not serialized, so a stream that is not joint yields nothing
    here rather than a guess: an absent task tells the caller to decide, a wrong one does not.

    Sorted and de-duplicated. More than one entry means the streams disagree, which is worth
    surfacing rather than resolving: a checkpoint trained under two prompts has no single right
    answer at inference.
    """
    dataloader_train = getattr(config, "dataloader_train", None)
    if dataloader_train is None and isinstance(config, Mapping):
        dataloader_train = config.get("dataloader_train")
    if dataloader_train is None:
        return []

    tasks = {
        JOINT_CAM_LIDAR_TASK
        for node in _find_mappings_with_flag(dataloader_train, SEPARATE_VIEW_TEXT_KEY)
        if node.get(JOINT_CAM_LIDAR_TRANSFER_KEY) is True
    }
    return sorted(tasks)


def separate_view_text_caption_streams(config: Any) -> list[str]:
    """The training streams behind this checkpoint that tokenized one caption per camera.

    Searched rather than read from a fixed path: the flag rides as a keyword on whichever
    multiview dataset node an experiment builds (under
    ``dataloader_train.dataloaders.<name>.dataloader.dataset``), and experiments differ in how
    many streams they declare and what they name them.

    One stream is enough to answer for the checkpoint, and the streams disagreeing is the normal
    case rather than a contradiction: an AV mixture packs image, video, action and single-camera
    driving streams alongside the MADS multiview one, and only the multiview builder is given the
    flag, so the rest keep the ``False`` default. A camera whose caption was tokenized on its own
    during training is what the weights learned to read, and the returned paths name the streams
    that did it, so a mixture that really is unintended is visible in the startup log.

    Empty for anything this cannot read: no config at all, no training dataloaders (an
    inference-only config carries just a model), or no such flag anywhere in them. An exported
    checkpoint is the notable case with no dataloaders at all -- for those the answer is recorded
    at export time under :data:`PER_VIEW_CAPTIONS_KEY` instead, so do not read the empty list here
    as "this checkpoint used merged captions".
    """
    dataloader_train = getattr(config, "dataloader_train", None)
    if dataloader_train is None and isinstance(config, Mapping):
        dataloader_train = config.get("dataloader_train")
    if dataloader_train is None:
        return []

    return [path for path, enabled in find_bool_flags(dataloader_train, SEPARATE_VIEW_TEXT_KEY) if enabled]
