# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Canonical finite-JSON identities used by validation and exact resume."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import attrs
from omegaconf import DictConfig, ListConfig, OmegaConf

_TYPED_MAPPING_TAG = "__typed_mapping__"
# Both layouts keep the top-level import package directly below the checkout.
_POSTTRAIN_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = str(_POSTTRAIN_ROOT.parents[2 if _POSTTRAIN_ROOT.parent.name == "cosmos3" else 1])


def _qualified_symbol(value: Any) -> str:
    module = getattr(value, "__module__", None)
    qualname = getattr(value, "__qualname__", None)
    if not isinstance(module, str) or not isinstance(qualname, str):
        raise TypeError(f"cannot identify callable config value {value!r}")
    return f"{module}.{qualname}"


def canonical_config_value(value: Any) -> Any:
    """Project typed construction config into deterministic JSON-compatible data.

    All-string-keyed mappings project to key-sorted dicts. Mappings with any other key type, such as
    integer frame-index weight tables, project under ``__typed_mapping__`` with type-tagged keys, so
    ``{0: w}`` and ``{"0": w}`` stay distinct and existing string-keyed identities do not change. That
    tag is reserved: a string-keyed mapping that uses it as a key is rejected, since its projection
    could otherwise equal a typed mapping's.
    """
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"config contains non-finite float {value!r}")
        return value
    if isinstance(value, enum.Enum):
        return {
            "__enum__": _qualified_symbol(type(value)),
            "value": canonical_config_value(value.value),
        }
    # Only training-config projection needs Torch; finite-JSON identities stay lightweight.
    import torch

    if isinstance(value, (torch.dtype, torch.device)):
        return {"__torch_value__": str(value)}
    if isinstance(value, os.PathLike):
        return {"__path__": os.fspath(value)}
    if isinstance(value, bytes):
        return {"__bytes_hex__": value.hex()}
    if isinstance(value, (DictConfig, ListConfig)):
        return canonical_config_value(OmegaConf.to_container(value, resolve=True))
    if attrs.has(type(value)):
        return {
            "__attrs_type__": _qualified_symbol(type(value)),
            "fields": {
                field.name: canonical_config_value(getattr(value, field.name)) for field in attrs.fields(type(value))
            },
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__dataclass_type__": _qualified_symbol(type(value)),
            "fields": {
                field.name: canonical_config_value(getattr(value, field.name)) for field in dataclasses.fields(value)
            },
        }
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            if _TYPED_MAPPING_TAG in value:
                raise TypeError(f"config mapping key {_TYPED_MAPPING_TAG!r} is reserved for non-string-keyed mappings")
            return {key: canonical_config_value(value[key]) for key in sorted(value)}
        typed = {
            _canonical_mapping_key(key, context="config mapping"): canonical_config_value(item)
            for key, item in value.items()
        }
        return {_TYPED_MAPPING_TAG: {key: typed[key] for key in sorted(typed)}}
    if isinstance(value, (list, tuple)):
        return [canonical_config_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [canonical_config_value(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    if isinstance(value, type) or callable(value):
        return {"__callable__": _qualified_symbol(value)}
    raise TypeError(f"config contains unsupported value of type {type(value).__module__}.{type(value).__qualname__}")


def repo_relative_paths(value: Any) -> Any:
    """Rewrite absolute paths inside this checkout to repository-relative paths, recursively.

    Framework configs spell some packaged resources as absolute paths derived from the module
    location (e.g. the Qwen3-VL JSON). An identity built from them must not depend on where the
    checkout lives, or the same run could not resume from another copy of the code.

    Args:
        value: A canonical JSON-compatible value (as produced by `canonical_config_value`).

    Returns:
        The same structure with every string under the checkout root made repository-relative.
    """
    if isinstance(value, str):
        prefix = _REPO_ROOT + os.sep
        return value[len(prefix) :] if value.startswith(prefix) else value
    if isinstance(value, dict):
        return {key: repo_relative_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [repo_relative_paths(item) for item in value]
    return value


def qualified_type(value: Any) -> str:
    """Return the import-qualified concrete type of ``value``."""
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _canonical_mapping_key(key: Any, *, context: str) -> str:
    """Encode supported mapping keys without cross-type aliases."""
    if isinstance(key, str):
        tagged_key: tuple[str, Any] = ("str", key)
    elif isinstance(key, bool):
        tagged_key = ("bool", key)
    elif isinstance(key, int):
        tagged_key = ("int", key)
    elif isinstance(key, float):
        if not math.isfinite(key):
            raise TypeError(f"{context} contains non-finite float mapping key {key!r}")
        tagged_key = ("float", key.hex())
    elif key is None:
        tagged_key = ("none", None)
    else:
        raise TypeError(f"{context} contains unsupported mapping key type {qualified_type(key)}")
    return json.dumps(tagged_key, separators=(",", ":"), allow_nan=False)


def project_typed_json_value(value: Any, *, context: str, active: set[int] | None = None) -> Any:
    """Project supported typed runtime metadata into finite JSON."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"{context} contains non-finite float {value!r}")
        return value
    if isinstance(value, bytes):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest(), "length": len(value)}

    active = set() if active is None else active
    object_id = id(value)
    if object_id in active:
        raise TypeError(f"{context} contains a recursive value")
    active.add(object_id)
    try:
        if isinstance(value, dict):
            projected: dict[str, Any] = {}
            for key, item in value.items():
                canonical_key = _canonical_mapping_key(key, context=context)
                if canonical_key in projected:
                    raise TypeError(f"{context} contains a canonical mapping-key collision at {canonical_key!r}")
                projected[canonical_key] = project_typed_json_value(
                    item,
                    context=f"{context}[{canonical_key}]",
                    active=active,
                )
            return {key: projected[key] for key in sorted(projected)}
        if isinstance(value, (list, tuple)):
            return [
                project_typed_json_value(item, context=f"{context}[{index}]", active=active)
                for index, item in enumerate(value)
            ]
        # Hugging Face and tokenizers AddedToken objects share this stable surface.
        if hasattr(value, "content") and all(
            hasattr(value, field) for field in ("single_word", "lstrip", "rstrip", "normalized", "special")
        ):
            return {
                "type": qualified_type(value),
                "content": str(value.content),
                "single_word": bool(value.single_word),
                "lstrip": bool(value.lstrip),
                "rstrip": bool(value.rstrip),
                "normalized": bool(value.normalized),
                "special": bool(value.special),
            }
    finally:
        active.remove(object_id)
    raise TypeError(f"{context} contains unsupported value type {qualified_type(value)}")


def normalize_typed_json_dict(value: Any, *, context: str) -> dict[str, Any]:
    """Project a typed runtime mapping into a canonical finite-JSON dictionary."""
    projected = project_typed_json_value(value, context=context)
    if not isinstance(projected, dict):
        raise TypeError(f"{context} must project to a dictionary, got {type(projected).__name__}")
    return normalize_json_dict(projected, context=context)


def canonical_json_bytes(value: Any, *, context: str) -> bytes:
    """Encode finite JSON without Python's bool/number equality coercions."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise TypeError(f"{context} must contain only finite JSON-compatible values") from error


def canonical_json_sha256(value: Any, *, context: str) -> str:
    """Hash one finite JSON value using its canonical encoding."""
    return hashlib.sha256(canonical_json_bytes(value, context=context)).hexdigest()


def normalize_json_dict(identity: Any, *, context: str) -> dict[str, Any]:
    """Validate and canonicalize a finite JSON dictionary."""
    if not isinstance(identity, dict):
        raise TypeError(f"{context} must return a JSON-compatible dict, got {type(identity).__name__}")

    def require_string_keys(value: Any, value_context: str, active: set[int]) -> None:
        if not isinstance(value, (dict, list, tuple)):
            return
        object_id = id(value)
        if object_id in active:
            raise TypeError(f"{value_context} contains a recursive value")
        active.add(object_id)
        try:
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for key, item in items:
                if isinstance(value, dict) and not isinstance(key, str):
                    raise TypeError(
                        f"{value_context} contains non-string mapping key {key!r} of type {qualified_type(key)}"
                    )
                require_string_keys(item, f"{value_context}.{key}", active)
        finally:
            active.remove(object_id)

    require_string_keys(identity, context, set())
    normalized = json.loads(canonical_json_bytes(identity, context=context))
    if not isinstance(normalized, dict):
        raise RuntimeError(f"JSON normalization changed {context} away from a dict")
    return normalized


def json_identity_equal(first: Any, second: Any, *, context: str) -> bool:
    """Compare finite JSON values by canonical bytes."""
    return canonical_json_bytes(first, context=context) == canonical_json_bytes(second, context=context)


def json_identity_differences(saved: Any, configured: Any, *, context: str, path: str = "") -> list[dict[str, Any]]:
    """List the dotted leaf paths where two finite-JSON values differ, with each side's value.

    Objects are compared key by key; any other value, including a list, is one leaf compared by
    canonical bytes. A key present on only one side omits the other side's value.
    """
    if isinstance(saved, dict) and isinstance(configured, dict):
        differences: list[dict[str, Any]] = []
        for key in sorted(set(saved) | set(configured)):
            child = f"{path}.{key}" if path else key
            if key not in saved:
                differences.append({"path": child, "configured": configured[key]})
            elif key not in configured:
                differences.append({"path": child, "saved": saved[key]})
            else:
                differences.extend(json_identity_differences(saved[key], configured[key], context=context, path=child))
        return differences
    if json_identity_equal(saved, configured, context=context):
        return []
    return [{"path": path or "$", "saved": saved, "configured": configured}]


def json_identity_drift(saved: Any, configured: Any, *, context: str, path: str = "") -> list[dict[str, Any]]:
    """Differences between two finite-JSON objects over the keys they share, at every nesting level.

    The tolerant companion of :func:`json_identity_differences` for identities that grow over time: a
    checkpoint written before a field existed, or after a field was retired, still continues -- whether
    the field is top-level or inside a nested object -- while a shared field that changed value is
    reported with its dotted path and both values. A list is one leaf, as in the strict comparison.
    """
    if isinstance(saved, dict) and isinstance(configured, dict):
        drift: list[dict[str, Any]] = []
        for key in sorted(set(saved) & set(configured)):
            child = f"{path}.{key}" if path else key
            drift.extend(json_identity_drift(saved[key], configured[key], context=context, path=child))
        return drift
    return json_identity_differences(saved, configured, context=context, path=path)
