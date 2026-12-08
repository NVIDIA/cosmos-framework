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

"""Strict tokenizer-local DCP optimizer-state restoration.

Legacy raw optimizer state uses positional integer IDs rather than parameter
FQNs. Named groups and ``param_names`` are checked when available, and all
group sizes, IDs, state fields, shapes, and dtypes are validated. However, an
old checkpoint cannot reveal an equal-shaped within-group parameter reorder
when it contains no parameter names; that ambiguity is inherent to its format.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch.distributed.checkpoint.metadata import BytesStorageMetadata, Metadata, TensorStorageMetadata


class _UnloadedOptimizerBytes:
    """Pickle-stable marker for a DCP bytes leaf that has not been loaded."""


_UNLOADED_OPTIMIZER_BYTES = _UnloadedOptimizerBytes()
_LEGACY_MUON_RUNTIME_STATE_FIELD = "logged_shapes"
_ORTHOGONAL_AUX_OPTIMIZER_FAMILIES = frozenset({"muon_with_aux_adamw", "dion2_with_aux_adamw"})


def _strict_nonnegative_int(value: Any, *, context: str) -> int:
    """Return a strict non-boolean nonnegative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context} must be a non-boolean nonnegative integer, got {value!r}.")
    return value


def _canonical_optimizer_checkpoint_path(path: Sequence[Any], *, fqn: str) -> tuple[Any, ...]:
    """Normalize DCP planner paths into raw ``Optimizer.state_dict`` keys."""
    if len(path) < 3:
        raise ValueError(f"Optimizer DCP metadata path {path!r} for {fqn!r} is too short.")

    component = path[0]
    if component == "state":
        raw_param_id = path[1]
        if isinstance(raw_param_id, str):
            if not raw_param_id.isdecimal():
                raise ValueError(f"Optimizer DCP state path {path!r} for {fqn!r} has a non-numeric parameter ID.")
            param_id = int(raw_param_id)
        else:
            param_id = _strict_nonnegative_int(raw_param_id, context=f"optimizer state ID in {path!r}")
        return ("state", param_id, *path[2:])

    if component == "param_groups":
        group_index = _strict_nonnegative_int(path[1], context=f"optimizer group index in {path!r}")
        return ("param_groups", group_index, *path[2:])

    raise ValueError(
        f"Optimizer DCP metadata leaf {fqn!r} has unsupported top-level component {component!r}; "
        "expected 'state' or 'param_groups'."
    )


def _optimizer_parameter_map(
    optimizer: torch.optim.Optimizer,
    current_state_dict: dict[str, Any],
) -> tuple[dict[int, torch.nn.Parameter], dict[int, int]]:
    """Map serialized optimizer IDs to live parameters and groups without mutation."""
    serialized_groups = current_state_dict.get("param_groups")
    if not isinstance(serialized_groups, list) or len(serialized_groups) != len(optimizer.param_groups):
        raise ValueError("Current optimizer state has an invalid parameter-group structure.")

    parameter_map: dict[int, torch.nn.Parameter] = {}
    group_index_map: dict[int, int] = {}
    for group_index, (serialized_group, live_group) in enumerate(zip(serialized_groups, optimizer.param_groups)):
        serialized_params = serialized_group.get("params") if isinstance(serialized_group, dict) else None
        live_params = live_group.get("params")
        if not isinstance(serialized_params, list) or not isinstance(live_params, list):
            raise ValueError(f"Optimizer parameter group {group_index} does not contain parameter lists.")
        if len(serialized_params) != len(live_params):
            raise ValueError(
                f"Optimizer parameter group {group_index} changed size while constructing its DCP load template: "
                f"serialized={len(serialized_params)}, live={len(live_params)}."
            )
        for raw_param_id, parameter in zip(serialized_params, live_params):
            param_id = _strict_nonnegative_int(
                raw_param_id,
                context=f"current optimizer parameter ID in group {group_index}",
            )
            if param_id in parameter_map:
                raise ValueError(f"Current optimizer parameter ID {param_id} appears in more than one group.")
            if not isinstance(parameter, torch.nn.Parameter):
                raise ValueError(
                    f"Optimizer parameter group {group_index} contains {type(parameter).__name__}, not Parameter."
                )
            parameter_map[param_id] = parameter
            group_index_map[param_id] = group_index
    return parameter_map, group_index_map


def _optimizer_tensor_device(
    path: tuple[Any, ...],
    *,
    parameter_map: Mapping[int, torch.nn.Parameter],
    group_index_map: Mapping[int, int],
    optimizer: torch.optim.Optimizer,
    dedup_transport: bool,
) -> torch.device:
    """Choose the runtime device expected for one optimizer tensor leaf."""
    if path[0] == "state":
        parameter = parameter_map[path[1]]  # [*parameter_shape]
        field_name = path[-1]
        if field_name == "step":
            group = optimizer.param_groups[group_index_map[path[1]]]
            if not bool(group.get("capturable", False)) and not bool(group.get("fused", False)):
                if dedup_transport and parameter.device.type == "cuda":
                    # The shared dedup path broadcasts plain tensors through
                    # NCCL. Transport the scalar on CUDA and restore its CPU
                    # runtime placement after the collective completes.
                    return parameter.device
                return torch.device("cpu")
        return parameter.device

    group_index = path[1]
    group = optimizer.param_groups[group_index]
    current_value = group.get(path[-1])
    if torch.is_tensor(current_value):
        return current_value.device
    parameters = group.get("params", [])
    if parameters:
        return parameters[0].device
    return torch.device("cpu")


def _allocate_optimizer_tensor(
    metadata: TensorStorageMetadata,
    *,
    path: tuple[Any, ...],
    parameter_map: Mapping[int, torch.nn.Parameter],
    group_index_map: Mapping[int, int],
    optimizer: torch.optim.Optimizer,
    dedup_transport: bool,
) -> torch.Tensor:
    """Allocate an independent destination tensor on its expected runtime device."""
    properties = metadata.properties
    if properties.layout != torch.strided:
        raise ValueError(f"Optimizer DCP tensor at {path!r} uses unsupported layout {properties.layout}.")
    device = _optimizer_tensor_device(
        path,
        parameter_map=parameter_map,
        group_index_map=group_index_map,
        optimizer=optimizer,
        dedup_transport=dedup_transport,
    )
    tensor = torch.empty(  # [*state_shape]
        tuple(metadata.size),
        dtype=properties.dtype,
        layout=properties.layout,
        device=device,
        requires_grad=properties.requires_grad,
    )
    return tensor


def _set_optimizer_template_leaf(root: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    """Insert one validated Adam/FusedAdam metadata leaf into a load template."""
    component, index, *field_path = path
    if any(not isinstance(field, str) or not field for field in field_path):
        raise ValueError(f"Optimizer DCP metadata path {path!r} contains an unsupported nested key.")

    if component == "state":
        state = root.setdefault("state", {})
        if not isinstance(state, dict):
            raise ValueError("Optimizer DCP template state container is invalid.")
        container = state.setdefault(index, {})
    else:
        param_groups = root.setdefault("param_groups", [])
        if not isinstance(param_groups, list):
            raise ValueError("Optimizer DCP template parameter-group container is invalid.")
        while len(param_groups) <= index:
            param_groups.append({})
        container = param_groups[index]

    if not isinstance(container, dict):
        raise ValueError(f"Optimizer DCP metadata path {path!r} collides with a non-dictionary container.")
    for field in field_path[:-1]:
        next_container = container.setdefault(field, {})
        if not isinstance(next_container, dict):
            raise ValueError(f"Optimizer DCP metadata path {path!r} collides at nested field {field!r}.")
        container = next_container
    leaf_name = field_path[-1]
    if leaf_name in container:
        raise ValueError(f"Optimizer DCP metadata defines duplicate path {path!r}.")
    container[leaf_name] = value


def _get_optimizer_template_leaf(root: Mapping[str, Any], path: tuple[Any, ...]) -> Any:
    """Resolve one canonical optimizer path from a loaded template."""
    value: Any = root
    for element in path:
        if isinstance(value, Mapping):
            if element not in value:
                raise ValueError(f"Loaded optimizer DCP state is missing path {path!r}.")
            value = value[element]
        elif isinstance(value, list):
            if not isinstance(element, int) or element >= len(value):
                raise ValueError(f"Loaded optimizer DCP state is missing path {path!r}.")
            value = value[element]
        else:
            raise ValueError(f"Loaded optimizer DCP path {path!r} crosses {type(value).__name__}.")
    return value


def _canonicalize_loaded_optimizer_state_ids(state_dict: dict[str, Any]) -> None:
    """Merge DCP bytes leaves written under string parameter IDs into canonical integer IDs."""
    state = state_dict.get("state")
    if not isinstance(state, dict):
        raise ValueError("Loaded optimizer DCP state container is not a dictionary.")

    for raw_param_id in list(state):
        if isinstance(raw_param_id, int) and not isinstance(raw_param_id, bool):
            continue
        if not isinstance(raw_param_id, str) or not raw_param_id.isdecimal():
            raise ValueError(f"Loaded optimizer DCP state has invalid parameter ID {raw_param_id!r}.")
        param_id = int(raw_param_id)
        source_fields = state[raw_param_id]
        target_fields = state.get(param_id)
        if not isinstance(source_fields, dict) or not isinstance(target_fields, dict):
            raise ValueError(
                f"Loaded optimizer DCP state for string parameter ID {raw_param_id!r} cannot bind its "
                "canonical integer container."
            )
        for field_name, value in source_fields.items():
            if field_name not in target_fields:
                raise ValueError(
                    f"Loaded optimizer DCP state.{raw_param_id}.{field_name} has no metadata-derived target."
                )
            placeholder = target_fields[field_name]
            if placeholder is not None and not isinstance(placeholder, _UnloadedOptimizerBytes):
                raise ValueError(
                    f"Loaded optimizer DCP state.{raw_param_id}.{field_name} collides with a materialized leaf."
                )
            if value is None or isinstance(value, _UnloadedOptimizerBytes):
                raise ValueError(f"Optimizer DCP state.{raw_param_id}.{field_name} was not materialized.")
            target_fields[field_name] = value
        del state[raw_param_id]


def _optimizer_family(optimizer: torch.optim.Optimizer) -> str:
    """Return the explicitly supported tokenizer optimizer family."""
    if isinstance(optimizer, torch.optim.AdamW):
        return "adamw"
    if isinstance(optimizer, torch.optim.Adam):
        return "adam"
    optimizer_type = type(optimizer)
    if (
        optimizer_type.__module__ == "cosmos_framework.trainer.optimization.tokenizer.fused_adam"
        and optimizer_type.__name__ == "FusedAdam"
    ):
        return "fused_adam"
    if (
        optimizer_type.__module__ == "cosmos_framework.trainer.optimization.muon_with_aux_adamw"
        and optimizer_type.__name__ == "MuonWithAuxAdamW"
    ):
        return "muon_with_aux_adamw"
    if (
        optimizer_type.__module__
        == "cosmos_framework.trainer.optimization.tokenizer.uniae_batched_muon_with_aux_adamw"
        and optimizer_type.__name__ == "BatchedMuonWithAuxAdamW"
    ):
        return "muon_with_aux_adamw"
    if (
        optimizer_type.__module__
        == "cosmos_framework.trainer.optimization.tokenizer.uniae_dion2_with_aux_adamw"
        and optimizer_type.__name__ == "Dion2WithAuxAdamW"
    ):
        return "dion2_with_aux_adamw"
    raise ValueError(
        f"Tokenizer DCP optimizer resume does not support {optimizer_type.__module__}.{optimizer_type.__name__}."
    )


def _orthogonal_parameter_families(
    optimizer: torch.optim.Optimizer,
    *,
    family: str,
) -> dict[int, str]:
    """Validate a mixed orthogonal/AdamW optimizer's parameter categorization."""
    if family == "muon_with_aux_adamw":
        optimizer_label = "Muon"
        orthogonal_attributes = ("muon_params", "stacked_muon_params")
    elif family == "dion2_with_aux_adamw":
        optimizer_label = "Dion2"
        orthogonal_attributes = ("dion2_params", "stacked_dion2_params")
    else:
        raise ValueError(f"Unsupported orthogonal optimizer family {family!r}.")

    optimizer_parameter_ids = {
        id(parameter) for group in optimizer.param_groups for parameter in group.get("params", [])
    }
    categorized_ids: dict[int, str] = {}
    category_attributes = (
        *((attribute_name, "orthogonal") for attribute_name in orthogonal_attributes),
        ("adamw_params", "adamw"),
    )
    for attribute_name, parameter_family in category_attributes:
        parameters = getattr(optimizer, attribute_name, None)
        if not isinstance(parameters, list):
            raise ValueError(
                f"Tokenizer DCP resume requires {optimizer_label} optimizer attribute {attribute_name!r} to be a list."
            )
        for parameter in parameters:
            if not isinstance(parameter, torch.nn.Parameter):
                raise ValueError(
                    f"Tokenizer DCP resume found {type(parameter).__name__} in {optimizer_label} optimizer "
                    f"attribute {attribute_name!r}."
                )
            parameter_id = id(parameter)
            if parameter_id not in optimizer_parameter_ids:
                raise ValueError(
                    f"Tokenizer DCP resume found a parameter in {optimizer_label} optimizer attribute "
                    f"{attribute_name!r} "
                    "that is absent from its parameter groups."
                )
            if parameter_id in categorized_ids:
                raise ValueError(f"Tokenizer DCP resume found a parameter in more than one {optimizer_label} category.")
            categorized_ids[parameter_id] = parameter_family

    missing_parameter_ids = optimizer_parameter_ids.difference(categorized_ids)
    if missing_parameter_ids:
        raise ValueError(
            f"Tokenizer DCP resume requires every {optimizer_label} optimizer parameter to be categorized; "
            f"found {len(missing_parameter_ids)} uncategorized parameter(s)."
        )
    return categorized_ids


def _validate_supported_optimizer_runtime(optimizer: torch.optim.Optimizer, *, family: str) -> None:
    """Reject optimizer modes whose checkpoint placement has not been qualified."""
    if family == "fused_adam":
        if bool(getattr(optimizer, "capturable", False)):
            raise ValueError("Tokenizer DCP resume does not support capturable FusedAdam.")
        if bool(getattr(optimizer, "master_weights", False)):
            raise ValueError("Tokenizer DCP resume does not support FusedAdam master weights.")
        if getattr(optimizer, "adam_w_mode", None) != 1:
            raise ValueError("Tokenizer DCP resume requires FusedAdam adam_w_mode == 1.")
        return
    if family in _ORTHOGONAL_AUX_OPTIMIZER_FAMILIES:
        optimizer_label = "MuonWithAuxAdamW" if family == "muon_with_aux_adamw" else "Dion2WithAuxAdamW"
        if bool(getattr(optimizer, "capturable", False)):
            raise ValueError(f"Tokenizer DCP resume does not support capturable {optimizer_label}.")
        if bool(getattr(optimizer, "master_weights", False)):
            raise ValueError(f"Tokenizer DCP resume does not support {optimizer_label} master weights.")
        _orthogonal_parameter_families(optimizer, family=family)
        return

    for group_index, group in enumerate(optimizer.param_groups):
        unsupported_modes = [name for name in ("capturable", "differentiable", "fused") if bool(group.get(name, False))]
        if unsupported_modes:
            raise ValueError(
                f"Tokenizer DCP resume does not support {family} parameter group {group_index} mode(s): "
                f"{unsupported_modes}."
            )


def _validate_optimizer_checkpoint_schema(
    optimizer: torch.optim.Optimizer,
    metadata_by_path: Mapping[tuple[Any, ...], TensorStorageMetadata | BytesStorageMetadata],
    *,
    parameter_map: Mapping[int, torch.nn.Parameter],
) -> None:
    """Validate Adam-family state shapes, dtypes, and ownership before allocating."""
    family = _optimizer_family(optimizer)
    _validate_supported_optimizer_runtime(optimizer, family=family)
    state_fields: dict[int, dict[str, TensorStorageMetadata | BytesStorageMetadata]] = {}
    group_fields: dict[int, dict[str, TensorStorageMetadata | BytesStorageMetadata]] = {}
    for path, leaf_metadata in metadata_by_path.items():
        if len(path) != 3:
            raise ValueError(f"Optimizer DCP metadata path {path!r} is not a supported Adam-family leaf.")
        if path[0] == "state":
            state_fields.setdefault(path[1], {})[path[2]] = leaf_metadata
        else:
            group_index = path[1]
            if group_index >= len(optimizer.param_groups):
                raise ValueError(
                    f"Optimizer DCP metadata references parameter group {group_index}, but the current "
                    f"{family} optimizer has only {len(optimizer.param_groups)} group(s)."
                )
            group_fields.setdefault(group_index, {})[path[2]] = leaf_metadata

    required_group_fields = {"params", "lr", "betas", "eps", "weight_decay"}
    if family == "fused_adam":
        required_group_fields.add("bias_correction")
        allowed_group_fields = required_group_fields | {"initial_lr", "name", "param_names", "step"}
    elif family in _ORTHOGONAL_AUX_OPTIMIZER_FAMILIES:
        allowed_group_fields = required_group_fields | {"initial_lr", "name", "param_names", "step"}
    else:
        allowed_group_fields = required_group_fields | {
            "amsgrad",
            "capturable",
            "decoupled_weight_decay",
            "differentiable",
            "foreach",
            "fused",
            "initial_lr",
            "maximize",
            "name",
            "param_names",
        }
    for group_index, current_group in enumerate(optimizer.param_groups):
        checkpoint_fields = group_fields.get(group_index, {})
        missing_group_fields = required_group_fields.difference(checkpoint_fields)
        if missing_group_fields:
            raise ValueError(
                f"Optimizer DCP parameter group {group_index} is missing required {family} field(s): "
                f"{sorted(missing_group_fields)}."
            )
        unexpected_group_fields = set(checkpoint_fields).difference(allowed_group_fields)
        if unexpected_group_fields:
            raise ValueError(
                f"Optimizer DCP parameter group {group_index} has unsupported {family} field(s): "
                f"{sorted(unexpected_group_fields)}."
            )
        non_bytes_fields = sorted(
            name
            for name, leaf_metadata in checkpoint_fields.items()
            if not isinstance(leaf_metadata, BytesStorageMetadata)
        )
        if non_bytes_fields:
            raise ValueError(
                f"Optimizer DCP parameter group {group_index} has unsupported tensor field(s) for "
                f"non-capturable {family}: {non_bytes_fields}."
            )
        if family == "fused_adam" and state_fields and current_group.get("params"):
            if "step" not in checkpoint_fields:
                raise ValueError(
                    f"Optimizer DCP parameter group {group_index} is missing the FusedAdam group-level step."
                )

    orthogonal_parameter_families = (
        _orthogonal_parameter_families(optimizer, family=family) if family in _ORTHOGONAL_AUX_OPTIMIZER_FAMILIES else {}
    )
    adamw_state_group_indices: set[int] = set()
    parameter_group_indices = {
        id(parameter): group_index
        for group_index, group in enumerate(optimizer.param_groups)
        for parameter in group.get("params", [])
    }
    for param_id, fields in state_fields.items():
        parameter = parameter_map[param_id]  # [*parameter_shape]
        if family == "fused_adam":
            expected_fields = {"exp_avg", "exp_avg_sq"}
            if set(fields) != expected_fields:
                raise ValueError(
                    f"Optimizer DCP state fields for parameter {param_id} do not match {family}: "
                    f"checkpoint={sorted(fields)}, expected={sorted(expected_fields)}."
                )
        elif family in _ORTHOGONAL_AUX_OPTIMIZER_FAMILIES:
            parameter_family = orthogonal_parameter_families[id(parameter)]
            expected_fields = {"momentum_buffer"} if parameter_family == "orthogonal" else {"exp_avg", "exp_avg_sq"}
            checkpoint_fields = set(fields)
            allowed_fields = (
                expected_fields | {_LEGACY_MUON_RUNTIME_STATE_FIELD}
                if family == "muon_with_aux_adamw" and parameter_family == "orthogonal"
                else expected_fields
            )
            if checkpoint_fields not in (expected_fields, allowed_fields):
                raise ValueError(
                    f"Optimizer DCP state fields for {parameter_family} parameter {param_id} do not match "
                    f"{family}: checkpoint={sorted(fields)}, expected={sorted(expected_fields)}"
                    f" with optional legacy {_LEGACY_MUON_RUNTIME_STATE_FIELD!r}."
                )
            if _LEGACY_MUON_RUNTIME_STATE_FIELD in fields and not isinstance(
                fields[_LEGACY_MUON_RUNTIME_STATE_FIELD], BytesStorageMetadata
            ):
                raise ValueError(
                    f"Optimizer DCP legacy runtime marker state.{param_id}."
                    f"{_LEGACY_MUON_RUNTIME_STATE_FIELD} must use bytes metadata."
                )
            if parameter_family == "adamw":
                adamw_state_group_indices.add(parameter_group_indices[id(parameter)])
        else:
            expected_fields = {"step", "exp_avg", "exp_avg_sq"}
            checkpoint_field_names = set(fields)
            if checkpoint_field_names not in (expected_fields, expected_fields | {"max_exp_avg_sq"}):
                raise ValueError(
                    f"Optimizer DCP state fields for parameter {param_id} do not match {family}: "
                    f"checkpoint={sorted(fields)}, expected={sorted(expected_fields)} with optional "
                    "'max_exp_avg_sq'."
                )

        for field_name, leaf_metadata in fields.items():
            if not isinstance(leaf_metadata, TensorStorageMetadata):
                if (
                    family == "muon_with_aux_adamw"
                    and field_name == _LEGACY_MUON_RUNTIME_STATE_FIELD
                    and isinstance(leaf_metadata, BytesStorageMetadata)
                ):
                    continue
                if field_name == "step" and family not in {"fused_adam", *_ORTHOGONAL_AUX_OPTIMIZER_FAMILIES}:
                    continue
                raise ValueError(
                    f"Optimizer DCP state leaf state.{param_id}.{field_name} must be a tensor, got "
                    f"{type(leaf_metadata).__name__}."
                )
            if field_name == "step":
                if leaf_metadata.size.numel() != 1:
                    raise ValueError(
                        f"Optimizer DCP state.{param_id}.step must be scalar, got shape {tuple(leaf_metadata.size)}."
                    )
                if leaf_metadata.properties.dtype != torch.float32:
                    raise ValueError(
                        f"Optimizer DCP state.{param_id}.step must use float32, got {leaf_metadata.properties.dtype}."
                    )
                if leaf_metadata.properties.requires_grad:
                    raise ValueError(f"Optimizer DCP state.{param_id}.step must not require gradients.")
                continue
            if tuple(leaf_metadata.size) != tuple(parameter.shape):
                raise ValueError(
                    f"Optimizer DCP state.{param_id}.{field_name} shape mismatch: "
                    f"checkpoint={tuple(leaf_metadata.size)}, parameter={tuple(parameter.shape)}."
                )
            expected_dtype = (
                torch.float32 if family in {"fused_adam", *_ORTHOGONAL_AUX_OPTIMIZER_FAMILIES} else parameter.dtype
            )
            if leaf_metadata.properties.dtype != expected_dtype:
                raise ValueError(
                    f"Optimizer DCP state.{param_id}.{field_name} dtype mismatch for {family}: "
                    f"checkpoint={leaf_metadata.properties.dtype}, expected={expected_dtype}."
                )
            if leaf_metadata.properties.requires_grad:
                raise ValueError(f"Optimizer DCP state.{param_id}.{field_name} must not require gradients.")

    if family in _ORTHOGONAL_AUX_OPTIMIZER_FAMILIES:
        for group_index in sorted(adamw_state_group_indices):
            if "step" not in group_fields.get(group_index, {}):
                raise ValueError(
                    f"Optimizer DCP parameter group {group_index} has AdamW moments but is missing the "
                    f"{family} group-level step."
                )


def _strict_finite_number(value: Any, *, context: str, nonnegative: bool) -> float:
    """Validate a non-boolean finite optimizer scalar and return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be a finite numeric scalar, got {value!r}.")
    normalized = float(value)
    if not math.isfinite(normalized) or (nonnegative and normalized < 0.0):
        qualifier = "nonnegative finite" if nonnegative else "finite"
        raise ValueError(f"{context} must be {qualifier}, got {value!r}.")
    return normalized


def _strict_nonnegative_integral_step(value: Any, *, context: str) -> float:
    """Validate a finite nonnegative Adam step with no fractional component."""
    normalized = _strict_finite_number(value, context=context, nonnegative=True)
    if not normalized.is_integer():
        raise ValueError(f"{context} must be an integer-valued step, got {value!r}.")
    return normalized


def _validate_checkpoint_group_values(
    group: Mapping[str, Any],
    *,
    family: str,
    group_index: int,
) -> None:
    """Validate loaded Adam-family group values before mutating the optimizer."""
    context = f"Optimizer DCP parameter group {group_index}"
    _strict_finite_number(group.get("lr"), context=f"{context} lr", nonnegative=True)
    _strict_finite_number(group.get("eps"), context=f"{context} eps", nonnegative=True)
    _strict_finite_number(group.get("weight_decay"), context=f"{context} weight_decay", nonnegative=True)
    if "initial_lr" in group:
        _strict_finite_number(group["initial_lr"], context=f"{context} initial_lr", nonnegative=True)

    betas = group.get("betas")
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError(f"{context} betas must contain exactly two numeric scalars, got {betas!r}.")
    for beta_index, beta in enumerate(betas):
        normalized_beta = _strict_finite_number(
            beta,
            context=f"{context} beta {beta_index}",
            nonnegative=True,
        )
        if normalized_beta >= 1.0:
            raise ValueError(f"{context} beta {beta_index} must be less than 1.0, got {beta!r}.")

    boolean_fields = {
        "amsgrad",
        "bias_correction",
        "capturable",
        "decoupled_weight_decay",
        "differentiable",
        "maximize",
    }
    optional_boolean_fields = {"foreach", "fused"}
    for field_name in boolean_fields.intersection(group):
        if not isinstance(group[field_name], bool):
            raise ValueError(f"{context} {field_name} must be boolean, got {group[field_name]!r}.")
    for field_name in optional_boolean_fields.intersection(group):
        if group[field_name] is not None and not isinstance(group[field_name], bool):
            raise ValueError(f"{context} {field_name} must be boolean or None, got {group[field_name]!r}.")

    if (
        bool(group.get("capturable", False))
        or bool(group.get("differentiable", False))
        or bool(group.get("fused", False))
    ):
        raise ValueError(f"{context} uses an unqualified capturable, differentiable, or fused mode.")
    if family == "adam" and group.get("decoupled_weight_decay", False):
        raise ValueError(f"{context} is Adam but enables decoupled weight decay.")
    if family == "adamw" and "decoupled_weight_decay" in group and not group["decoupled_weight_decay"]:
        raise ValueError(f"{context} is AdamW but disables decoupled weight decay.")
    if "name" in group and not isinstance(group["name"], str):
        raise ValueError(f"{context} name must be a string, got {group['name']!r}.")
    if "param_names" in group:
        param_names = group["param_names"]
        params = group["params"]
        if (
            not isinstance(param_names, list)
            or len(param_names) != len(params)
            or any(not isinstance(name, str) for name in param_names)
        ):
            raise ValueError(f"{context} param_names must be a string list aligned with params.")
    if family in {"fused_adam", *_ORTHOGONAL_AUX_OPTIMIZER_FAMILIES} and "step" in group:
        _strict_nonnegative_int(group["step"], context=f"{context} step")


def _normalize_checkpoint_optimizer_state(
    loaded_state_dict: Mapping[str, Any],
    current_state_dict: Mapping[str, Any],
    *,
    optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    """Validate positional binding and merge historical group defaults.

    Equal-shaped within-group reordering remains unknowable for a legacy
    checkpoint without ``param_names`` because raw optimizer IDs are purely
    positional. Current named groups are compared, and every representable
    structural and tensor invariant is otherwise checked before mutation.
    """
    loaded_groups = loaded_state_dict.get("param_groups")
    current_groups = current_state_dict.get("param_groups")
    if not isinstance(loaded_groups, list) or not isinstance(current_groups, list):
        raise ValueError("Optimizer DCP state must contain a parameter-group list.")
    if len(loaded_groups) != len(current_groups):
        raise ValueError(
            "Optimizer DCP parameter-group count mismatch: "
            f"checkpoint={len(loaded_groups)}, current={len(current_groups)}."
        )

    checkpoint_param_ids: set[int] = set()
    current_param_ids: set[int] = set()
    param_to_group: dict[int, int] = {}
    normalized_groups: list[dict[str, Any]] = []
    family = _optimizer_family(optimizer)
    for group_index, (loaded_group, current_group) in enumerate(zip(loaded_groups, current_groups)):
        if not isinstance(loaded_group, dict) or not isinstance(current_group, dict):
            raise ValueError(f"Optimizer parameter group {group_index} is not a dictionary.")
        loaded_params = loaded_group.get("params")
        current_params = current_group.get("params")
        if not isinstance(loaded_params, list) or not isinstance(current_params, list):
            raise ValueError(f"Optimizer parameter group {group_index} does not contain serialized IDs.")
        if len(loaded_params) != len(current_params):
            raise ValueError(
                f"Optimizer DCP parameter-group {group_index} size mismatch: "
                f"checkpoint={len(loaded_params)}, current={len(current_params)}."
            )
        if "name" in loaded_group and "name" in current_group and loaded_group["name"] != current_group["name"]:
            raise ValueError(
                f"Optimizer DCP parameter-group {group_index} name mismatch: "
                f"checkpoint={loaded_group['name']!r}, current={current_group['name']!r}."
            )
        if (
            "param_names" in loaded_group
            and "param_names" in current_group
            and loaded_group["param_names"] != current_group["param_names"]
        ):
            raise ValueError(f"Optimizer DCP parameter-group {group_index} param_names do not match current order.")
        for raw_loaded_id, raw_current_id in zip(loaded_params, current_params):
            loaded_id = _strict_nonnegative_int(
                raw_loaded_id,
                context=f"checkpoint optimizer parameter ID in group {group_index}",
            )
            current_id = _strict_nonnegative_int(
                raw_current_id,
                context=f"current optimizer parameter ID in group {group_index}",
            )
            if loaded_id != current_id:
                raise ValueError(
                    f"Optimizer DCP parameter ID mismatch in group {group_index}: "
                    f"checkpoint={loaded_id}, current={current_id}."
                )
            if loaded_id in checkpoint_param_ids or current_id in current_param_ids:
                raise ValueError(f"Optimizer parameter ID {loaded_id} appears in more than one group.")
            checkpoint_param_ids.add(loaded_id)
            current_param_ids.add(current_id)
            param_to_group[loaded_id] = group_index

        normalized_group = dict(current_group)
        normalized_group.update(loaded_group)
        normalized_group["params"] = list(current_params)
        _validate_checkpoint_group_values(
            normalized_group,
            family=family,
            group_index=group_index,
        )
        normalized_groups.append(normalized_group)

    loaded_state = loaded_state_dict.get("state")
    if not isinstance(loaded_state, Mapping):
        raise ValueError("Optimizer DCP state must contain a state dictionary.")
    unbound_state_ids = sorted(set(loaded_state).difference(checkpoint_param_ids), key=repr)
    if unbound_state_ids:
        raise ValueError(
            f"Optimizer DCP state contains {len(unbound_state_ids)} unbound parameter ID(s): {unbound_state_ids[:10]}."
        )

    if family in {"adam", "adamw"}:
        for param_id, state in loaded_state.items():
            if not isinstance(state, Mapping):
                raise ValueError(f"Optimizer DCP state for parameter {param_id} is not a mapping.")
            group_index = param_to_group[param_id]
            amsgrad = bool(normalized_groups[group_index].get("amsgrad", False))
            if ("max_exp_avg_sq" in state) != amsgrad:
                raise ValueError(
                    f"Optimizer DCP AMSGrad state mismatch for parameter {param_id}: "
                    f"amsgrad={amsgrad}, fields={sorted(state)}."
                )
            step = state.get("step")
            if torch.is_tensor(step):
                if step.numel() != 1 or step.dtype != torch.float32 or step.requires_grad:
                    raise ValueError(f"Optimizer DCP state.{param_id}.step must be one non-grad float32 scalar tensor.")
                step_value = float(step.item())
                _strict_nonnegative_integral_step(
                    step_value,
                    context=f"Optimizer DCP state.{param_id}.step",
                )
            else:
                _strict_nonnegative_integral_step(
                    step,
                    context=f"Optimizer DCP state.{param_id}.step",
                )
    elif family in _ORTHOGONAL_AUX_OPTIMIZER_FAMILIES:
        parameter_map, _ = _optimizer_parameter_map(optimizer, dict(current_state_dict))
        orthogonal_parameter_families = _orthogonal_parameter_families(optimizer, family=family)
        normalized_orthogonal_state: dict[Any, dict[str, torch.Tensor]] = {}
        for param_id, state in loaded_state.items():
            if not isinstance(state, Mapping):
                raise ValueError(f"Optimizer DCP state for parameter {param_id} is not a mapping.")
            parameter_family = orthogonal_parameter_families[id(parameter_map[param_id])]
            expected_fields = {"momentum_buffer"} if parameter_family == "orthogonal" else {"exp_avg", "exp_avg_sq"}
            if (
                family == "muon_with_aux_adamw"
                and _LEGACY_MUON_RUNTIME_STATE_FIELD in state
                and state[_LEGACY_MUON_RUNTIME_STATE_FIELD] is not True
            ):
                raise ValueError(
                    f"Optimizer DCP legacy runtime marker state.{param_id}."
                    f"{_LEGACY_MUON_RUNTIME_STATE_FIELD} must be true."
                )
            training_state = {
                field_name: value
                for field_name, value in state.items()
                if family != "muon_with_aux_adamw" or field_name != _LEGACY_MUON_RUNTIME_STATE_FIELD
            }
            if set(training_state) != expected_fields or any(
                not torch.is_tensor(value) for value in training_state.values()
            ):
                raise ValueError(
                    f"Optimizer DCP state for {parameter_family} parameter {param_id} must contain tensor "
                    f"fields {sorted(expected_fields)}, got {sorted(state)}."
                )
            normalized_orthogonal_state[param_id] = training_state
            if parameter_family == "adamw":
                group_index = param_to_group[param_id]
                if "step" not in normalized_groups[group_index]:
                    raise ValueError(
                        f"Optimizer DCP parameter group {group_index} has AdamW moments but no group-level step."
                    )
        loaded_state = normalized_orthogonal_state

    return {"state": loaded_state, "param_groups": normalized_groups}


def _load_exact_optimizer_state(
    optimizer: torch.optim.Optimizer,
    loaded_state_dict: Mapping[str, Any],
) -> None:
    """Load groups through the optimizer API, then bind validated moments without recasting."""
    loaded_groups = loaded_state_dict["param_groups"]
    loaded_state = loaded_state_dict["state"]
    family = _optimizer_family(optimizer)
    if family in {"adam", "adamw"}:
        runtime_state: dict[Any, dict[Any, Any]] = {}
        for param_id, checkpoint_state in loaded_state.items():
            runtime_state[param_id] = dict(checkpoint_state)
            step = runtime_state[param_id]["step"]
            if torch.is_tensor(step) and step.device.type != "cpu":
                runtime_state[param_id]["step"] = step.cpu()  # [1] or []
        optimizer.load_state_dict({"state": runtime_state, "param_groups": loaded_groups})
        return

    optimizer.load_state_dict({"state": {}, "param_groups": loaded_groups})
    # The fused auxiliary optimizers' load overrides touch every ``self.state[p]``
    # even when the provided state is empty. Remove those artificial entries so
    # parameters that had never received a gradient remain lazy after exact resume.
    optimizer.state.clear()

    if family in _ORTHOGONAL_AUX_OPTIMIZER_FAMILIES:
        # Optimizer.load_state_dict replaces the parameter-group dictionaries.
        # The orthogonal optimizer's per-parameter lookup must point at the
        # restored dictionaries so resumed learning rates and weight decay values
        # take effect.
        setattr(
            optimizer,
            "_param_group_map",
            {id(parameter): group for group in optimizer.param_groups for parameter in group.get("params", [])},
        )

    saved_to_live: dict[int, torch.nn.Parameter] = {}
    for loaded_group, live_group in zip(loaded_groups, optimizer.param_groups):
        for param_id, parameter in zip(loaded_group["params"], live_group["params"]):
            saved_to_live[param_id] = parameter

    for param_id, checkpoint_state in loaded_state.items():
        parameter = saved_to_live[param_id]  # [*parameter_shape]
        if not isinstance(checkpoint_state, Mapping):
            raise ValueError(f"Optimizer DCP state for parameter {param_id} is not a mapping.")
        runtime_state: dict[Any, Any] = {}
        for field_name, checkpoint_value in checkpoint_state.items():
            if not torch.is_tensor(checkpoint_value):
                raise ValueError(
                    f"{family} DCP state.{param_id}.{field_name} must materialize as a tensor, got "
                    f"{type(checkpoint_value).__name__}."
                )
            if checkpoint_value.device != parameter.device:
                checkpoint_value = checkpoint_value.to(parameter.device)  # [*state_shape]
            runtime_state[field_name] = checkpoint_value
        optimizer.state[parameter] = runtime_state


class _OptimizerDcpLoadProxy:
    """Supply a complete metadata-derived template to the shared DCP loader."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        metadata_loader: Callable[[], Metadata],
        *,
        dedup_transport: bool = False,
    ) -> None:
        self._optimizer = optimizer
        self._metadata_loader = metadata_loader
        self._dedup_transport = dedup_transport
        self._current_state_dict: dict[str, Any] | None = None
        self._template: dict[str, Any] | None = None
        self._paths: dict[str, tuple[Any, ...]] = {}
        self._tensor_targets: dict[str, torch.Tensor] = {}

    def state_dict(self) -> dict[str, Any]:
        """Construct a complete destination without touching lazy optimizer state."""
        if self._template is not None:
            raise RuntimeError("Optimizer DCP load template was requested more than once.")
        current_state_dict = self._optimizer.state_dict()
        if set(current_state_dict) != {"state", "param_groups"}:
            raise ValueError(
                "Optimizer state_dict must contain exactly 'state' and 'param_groups' for DCP resume, got "
                f"{sorted(current_state_dict, key=repr)}."
            )
        parameter_map, group_index_map = _optimizer_parameter_map(self._optimizer, current_state_dict)
        metadata = self._metadata_loader()
        planner_data = metadata.planner_data
        if not isinstance(planner_data, Mapping):
            raise ValueError("Optimizer DCP checkpoint is missing planner path metadata.")
        metadata_keys = set(metadata.state_dict_metadata)
        planner_keys = set(planner_data)
        if metadata_keys != planner_keys:
            raise ValueError(
                "Optimizer DCP metadata/planner key mismatch: "
                f"metadata-only={sorted(metadata_keys - planner_keys)[:10]}, "
                f"planner-only={sorted(planner_keys - metadata_keys)[:10]}."
            )

        canonical_paths: dict[str, tuple[Any, ...]] = {}
        metadata_by_path: dict[tuple[Any, ...], TensorStorageMetadata | BytesStorageMetadata] = {}
        for fqn in sorted(metadata_keys):
            raw_path = planner_data[fqn]
            if not isinstance(raw_path, Sequence) or isinstance(raw_path, (str, bytes)):
                raise ValueError(f"Optimizer DCP planner path for {fqn!r} is invalid: {raw_path!r}.")
            if fqn != ".".join(str(part) for part in raw_path):
                raise ValueError(f"Optimizer DCP planner path {raw_path!r} does not match leaf name {fqn!r}.")
            path = _canonical_optimizer_checkpoint_path(raw_path, fqn=fqn)
            if path[0] == "state" and path[1] not in parameter_map:
                raise ValueError(f"Optimizer DCP state leaf {fqn!r} cannot bind parameter ID {path[1]}.")
            leaf_metadata = metadata.state_dict_metadata[fqn]
            if not isinstance(leaf_metadata, (TensorStorageMetadata, BytesStorageMetadata)):
                raise ValueError(f"Optimizer DCP leaf {fqn!r} has unsupported metadata {type(leaf_metadata).__name__}.")
            if path in metadata_by_path:
                raise ValueError(f"Optimizer DCP metadata paths {canonical_paths!r} collide at {path!r}.")
            canonical_paths[fqn] = path
            metadata_by_path[path] = leaf_metadata

        _validate_optimizer_checkpoint_schema(
            self._optimizer,
            metadata_by_path,
            parameter_map=parameter_map,
        )

        template: dict[str, Any] = {"state": {}, "param_groups": []}
        tensor_targets: dict[str, torch.Tensor] = {}
        for fqn in sorted(metadata_keys):
            path = canonical_paths[fqn]
            leaf_metadata = metadata_by_path[path]
            if isinstance(leaf_metadata, TensorStorageMetadata):
                value = _allocate_optimizer_tensor(  # [*state_shape]
                    leaf_metadata,
                    path=path,
                    parameter_map=parameter_map,
                    group_index_map=group_index_map,
                    optimizer=self._optimizer,
                    dedup_transport=self._dedup_transport,
                )
                tensor_targets[fqn] = value
            else:
                value = _UNLOADED_OPTIMIZER_BYTES
            _set_optimizer_template_leaf(template, path, value)

        if len(template["param_groups"]) != len(current_state_dict["param_groups"]):
            raise ValueError(
                "Optimizer DCP parameter-group count mismatch before load: "
                f"checkpoint={len(template['param_groups'])}, current={len(current_state_dict['param_groups'])}."
            )
        for group_index, group in enumerate(template["param_groups"]):
            if "params" not in group:
                raise ValueError(f"Optimizer DCP parameter group {group_index} is missing its 'params' binding.")

        self._current_state_dict = current_state_dict
        self._template = template
        self._paths = canonical_paths
        self._tensor_targets = tensor_targets
        return template

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Validate complete DCP materialization, then restore the real optimizer."""
        if self._template is None or self._current_state_dict is None or state_dict is not self._template:
            raise RuntimeError("Optimizer DCP loader returned an unexpected state-dict object.")
        _canonicalize_loaded_optimizer_state_ids(state_dict)

        for fqn, path in self._paths.items():
            value = _get_optimizer_template_leaf(state_dict, path)
            tensor_target = self._tensor_targets.get(fqn)
            if tensor_target is None:
                if isinstance(value, _UnloadedOptimizerBytes):
                    raise ValueError(f"Optimizer DCP leaf {fqn!r} was bound but not loaded.")
                continue
            if value is not tensor_target:
                raise ValueError(f"Optimizer DCP tensor leaf {fqn!r} was replaced instead of materialized in place.")
            if value.shape != tensor_target.shape or value.dtype != tensor_target.dtype:
                raise ValueError(
                    f"Optimizer DCP tensor leaf {fqn!r} changed metadata while loading: "
                    f"shape={tuple(value.shape)}, dtype={value.dtype}."
                )

        normalized_state_dict = _normalize_checkpoint_optimizer_state(
            state_dict,
            self._current_state_dict,
            optimizer=self._optimizer,
        )
        _load_exact_optimizer_state(self._optimizer, normalized_state_dict)
