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

"""Canonical packed-stream and optimizer activity for model modalities."""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn

from cosmos_framework.configs.core.flags import StrEnum
from cosmos_framework.data.sequence_packing.common.modality import MODALITIES
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence
from cosmos_framework.model.common.modeling_utils import has_noisy_tokens

_VISION_MODALITIES = frozenset(("image", "video"))


class ParameterActivityRequirement(StrEnum):
    """Batch activity that permits an optimizer update for a parameter."""

    INPUT_PRESENT = "input_present"
    TARGET_PRESENT = "target_present"


class _RegistrationKind(StrEnum):
    MODULE = "module"
    PARAMETER = "parameter"


@dataclass(frozen=True)
class ModalityParameterActivity:
    """Modalities whose batch activity permits a parameter update."""

    modalities: tuple[str, ...]
    requirement: ParameterActivityRequirement


@dataclass(frozen=True)
class _ActivityRegistration:
    kind: _RegistrationKind
    activity: ModalityParameterActivity


_REGISTRY_ATTRIBUTE = "_cosmos3_modality_parameter_activity_registry"


def _split_vision_presence(
    vision_present: bool,
    vision_is_image: list[bool] | None,
    is_image_batch: bool,
) -> tuple[bool, bool]:
    """Return logical image and video presence for one packed vision stream."""
    if vision_present and vision_is_image:
        return any(vision_is_image), any(not flag for flag in vision_is_image)
    return vision_present and is_image_batch, vision_present and not is_image_batch


def packed_modality_activity(
    packed: PackedSequence,
    vision_is_image: list[bool] | None,
    is_image_batch: bool,
) -> tuple[dict[str, bool], dict[str, bool]]:
    """Return input and loss-target presence for every canonical modality.

    Canonical modalities drive the packed-field traversal. Parameter activity
    registrations are deliberately not used as the stream inventory because
    they vary with model configuration and optimizer selection.
    Missing optional fields on lightweight packed test doubles count as absent.
    """
    input_presence: dict[str, bool] = {}
    target_presence: dict[str, bool] = {}

    image_present, video_present = _split_vision_presence(
        packed.vision is not None,
        vision_is_image,
        is_image_batch,
    )
    image_target_present, video_target_present = _split_vision_presence(
        has_noisy_tokens(packed.vision),
        vision_is_image,
        is_image_batch,
    )
    input_presence.update(image=image_present, video=video_present)
    target_presence.update(image=image_target_present, video=video_target_present)

    for modality in MODALITIES:
        if modality in _VISION_MODALITIES:
            continue
        modality_data = getattr(packed, modality, None)
        input_presence[modality] = modality_data is not None
        target_presence[modality] = has_noisy_tokens(modality_data)

    return input_presence, target_presence


def _activity_registry(owner: nn.Module) -> dict[str, _ActivityRegistration]:
    """Return the registration map owned by one module."""
    registry = owner.__dict__.get(_REGISTRY_ATTRIBUTE)
    if registry is None:
        registry = {}
        setattr(owner, _REGISTRY_ATTRIBUTE, registry)
    return registry


def _register_activity(
    owner: nn.Module,
    attribute_name: str,
    *,
    kind: _RegistrationKind,
    modality: str | tuple[str, ...],
    requirement: ParameterActivityRequirement,
) -> None:
    """Register an existing direct child module or parameter attribute."""
    if not attribute_name or "." in attribute_name:
        raise ValueError(f"Activity registration requires a direct attribute name, got {attribute_name!r}.")
    value = getattr(owner, attribute_name)
    expected_type = nn.Module if kind is _RegistrationKind.MODULE else nn.Parameter
    if not isinstance(value, expected_type):
        raise TypeError(
            f"Cannot register {attribute_name!r} as a modality {kind}: "
            f"expected {expected_type.__name__}, got {type(value).__name__}."
        )
    registry = _activity_registry(owner)
    if attribute_name in registry:
        raise ValueError(f"Modality activity is already registered for {attribute_name!r}.")
    modalities = (modality,) if isinstance(modality, str) else modality
    if not modalities or any(not name for name in modalities) or len(set(modalities)) != len(modalities):
        raise ValueError(f"Modality activity requires unique nonempty modality names, got {modalities!r}.")
    registry[attribute_name] = _ActivityRegistration(
        kind=kind,
        activity=ModalityParameterActivity(modalities=modalities, requirement=requirement),
    )


def register_modality_module_activity(
    owner: nn.Module,
    module_name: str,
    *,
    modality: str | tuple[str, ...],
    requirement: ParameterActivityRequirement,
) -> None:
    """Register every parameter below a child for any listed modality."""
    _register_activity(
        owner,
        module_name,
        kind=_RegistrationKind.MODULE,
        modality=modality,
        requirement=requirement,
    )


def register_modality_parameter_activity(
    owner: nn.Module,
    parameter_name: str,
    *,
    modality: str | tuple[str, ...],
    requirement: ParameterActivityRequirement,
) -> None:
    """Register one direct parameter for any listed modality."""
    _register_activity(
        owner,
        parameter_name,
        kind=_RegistrationKind.PARAMETER,
        modality=modality,
        requirement=requirement,
    )


def _looks_like_modality_boundary(parameter_name: str) -> bool:
    """Return whether a parameter follows a modality-boundary naming convention."""
    for component in parameter_name.split("."):
        if (
            component.endswith("2llm")
            or component.startswith("llm2")
            or component.endswith("_modality_embed")
            or component == "rig_view_embed"
        ):
            return True
    return False


def collect_modality_parameter_activity(model: nn.Module) -> dict[int, ModalityParameterActivity]:
    """Resolve registrations to the model's current parameter identities.

    Registrations store owner-relative attribute names rather than parameter
    objects. Collection therefore follows replacements performed by LoRA,
    quantization, or FSDP before optimizer construction.
    """
    activity_by_parameter_id: dict[int, ModalityParameterActivity] = {}
    source_by_parameter_id: dict[int, str] = {}

    for owner_name, owner in model.named_modules():
        registry: dict[str, _ActivityRegistration] = owner.__dict__.get(_REGISTRY_ATTRIBUTE, {})
        for attribute_name, registration in registry.items():
            source_name = ".".join(part for part in (owner_name, attribute_name) if part)
            value = getattr(owner, attribute_name)
            if registration.kind is _RegistrationKind.MODULE:
                if not isinstance(value, nn.Module):
                    raise TypeError(
                        f"Registered modality module {source_name!r} was replaced by {type(value).__name__}."
                    )
                named_parameters = list(value.named_parameters())
            else:
                if not isinstance(value, nn.Parameter):
                    raise TypeError(
                        f"Registered modality parameter {source_name!r} was replaced by {type(value).__name__}."
                    )
                named_parameters = [("", value)]
            if not named_parameters:
                raise ValueError(f"Registered modality component {source_name!r} owns no parameters.")

            for relative_name, parameter in named_parameters:
                parameter_name = ".".join(part for part in (source_name, relative_name) if part)
                parameter_id = id(parameter)
                if parameter_id in activity_by_parameter_id:
                    raise ValueError(
                        f"Parameter {parameter_name!r} has multiple modality-activity registrations: "
                        f"{source_by_parameter_id[parameter_id]!r} and {source_name!r}."
                    )
                activity_by_parameter_id[parameter_id] = registration.activity
                source_by_parameter_id[parameter_id] = source_name

    unregistered = [
        name
        for name, parameter in model.named_parameters()
        if _looks_like_modality_boundary(name) and id(parameter) not in activity_by_parameter_id
    ]
    if unregistered:
        raise ValueError(
            f"Modality-boundary parameters are missing explicit optimizer-activity metadata: {unregistered}."
        )
    return activity_by_parameter_id
