# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
the internal repository Attention Subpackage:
Unified implementation for all Attention implementations.

Environment-related utilities.
"""

import os
from collections.abc import Sequence

import torch

from cosmos_framework.runtime.logging import log


# Controls all regions guarded against torch compile
# Logs, and certain assertions cause graph breaks.
def is_torch_compiling() -> bool:
    try:
        return torch.compiler.is_compiling()
    except Exception as e:
        log.exception(f"Exception occurred checking whether in torch compiled region: {e}")
        # Assume too old to support torch compile
        return False


# Controls regions guarded for torch.export or legacy torch.onnx export.
def is_torch_exporting() -> bool:
    try:
        # Read the flag behind torch.compiler.is_exporting(): Torch 2.10's Dynamo replaces that
        # call with True whenever it traces, including under torch.compile.
        exporting = getattr(torch.compiler, "_is_exporting_flag", None)
        if exporting is None:
            exporting = torch.compiler.is_exporting()
        return bool(exporting) or torch.onnx.is_in_onnx_export()
    except Exception as e:
        log.exception(f"Exception occurred checking whether in torch export region: {e}")
        # Assume too old to support torch.export
        return False


def _split_backend_filter(env_var_value: str | None) -> tuple[list[str], list[str]]:
    """
    Split a backend filter environment variable value into (bans, allows).

    Ban items keep their "-" prefix. Returns ([], []) for a None or empty value.
    Mixing bans and allows raises a ValueError.
    """
    if not env_var_value:
        return [], []

    items = [item.strip() for item in env_var_value.split(",") if item.strip()]
    bans = [item for item in items if item.startswith("-")]
    allows = [item for item in items if not item.startswith("-")]

    # Validate: cannot mix bans and allows
    if bans and allows:
        raise ValueError(
            f"Cannot mix ban-list (items starting with '-') and allow-list (items without '-') in backend filter. "
            f"Got bans: {bans}, allows: {allows}. "
            f"Either specify all bans (e.g., '-flash2,-cudnn') or all allows (e.g., 'natten,flash2')."
        )

    return bans, allows


def parse_backend_filter(
    env_var_value: str | None,
    default_backends: list[str],
    opt_in_backends: Sequence[str] = (),
    unavailable_backends: Sequence[str] = (),
) -> list[str]:
    """
    Parse backend filter from environment variable value.

    Logic:
    - If env_var_value is None or empty: return default_backends (no filtering)
    - If all items start with "-": start with default_backends and remove specified backends (ban-list)
    - Otherwise: only include specified backends (allow-list)
    - Mixing bans and allows raises a ValueError
    - For ban-list: invalid backend names only issue a warning (may not be available on this GPU)
    - For allow-list: invalid backend names raise a ValueError (explicit request for unavailable backend)
    - `opt_in_backends` are backends that the filter accepts by name but that are only ever
      included when allow-listed: they are valid allow-list names (appended after the defaults),
      banning one is a silent no-op, and no filter never adds them.
    - `unavailable_backends` are known backends that cannot run on this device: they are valid
      allow-list names but never appear in the result, and banning one is a silent no-op.

    Parameters:
        env_var_value (str | None): The environment variable value (comma-separated list)
        default_backends (list[str]): The default list of backends
        opt_in_backends (Sequence[str]): Backends valid for the filter but never included by
            default (e.g. backends reserved for explicit opt-in use cases).
        unavailable_backends (Sequence[str]): Known backend names that are unavailable on this
            device and should be accepted by filters without being returned.

    Returns:
        list[str]: Filtered list of backends

    Raises:
        ValueError: If the list mixes bans and allows, or if any backend name in allow-list is invalid
    """
    bans, allows = _split_backend_filter(env_var_value)
    if not bans and not allows:
        return default_backends

    default_backends_set = set(default_backends)
    opt_in_backends_set = set(opt_in_backends)
    unavailable_backends_set = set(unavailable_backends)

    if bans:
        # Ban-list mode: start with defaults and remove specified backends
        ban_backends = {item[1:] for item in bans}  # Remove "-" prefix

        # Warn about banned backends that exist in neither list
        # (they may not be available on this GPU, which is fine)
        invalid_bans = ban_backends - default_backends_set - opt_in_backends_set - unavailable_backends_set
        if invalid_bans:
            log.warning(
                f"Attempting to ban backend(s) that are not in the available list: {sorted(invalid_bans)}. "
                f"Available backends are: {default_backends}. "
                f"This may be expected if these backends are not supported on this GPU."
            )

        filtered = [b for b in default_backends if b not in ban_backends]
        log.debug(f"Backend filter (ban-list): removing {ban_backends} from {default_backends}, result: {filtered}")
        return filtered
    else:
        # Allow-list mode: only include specified backends
        allow_backends = set(allows)

        # Validate: allowed backends must be available, opt-in, or known but unavailable here.
        valid_backends = default_backends_set | opt_in_backends_set | unavailable_backends_set
        invalid_allows = allow_backends - valid_backends
        if invalid_allows:
            raise ValueError(
                f"Invalid backend(s) in allow-list: {sorted(invalid_allows)}. "
                f"Available backends are: {[*default_backends, *opt_in_backends]}. "
                f"Check for typos in the backend names."
            )

        # Preserve order from default_backends, with opt-in backends appended after them
        filtered = [
            b
            for b in [*default_backends, *opt_in_backends]
            if b in allow_backends and b not in unavailable_backends_set
        ]
        log.debug(f"Backend filter (allow-list): allowing {allow_backends} from {default_backends}, result: {filtered}")
        return filtered


def filter_attention_backends(
    default_backends: list[str],
    opt_in_backends: Sequence[str] = (),
    unavailable_backends: Sequence[str] = (),
) -> list[str]:
    env_var_value = os.environ.get("COSMOS_ATTN_BACKENDS")
    return parse_backend_filter(
        env_var_value,
        default_backends,
        opt_in_backends=opt_in_backends,
        unavailable_backends=unavailable_backends,
    )


def filter_multi_dim_attention_backends(default_backends: list[str]) -> list[str]:
    env_var_value = os.environ.get("COSMOS_ATTN_BACKENDS_MULTIDIM")
    return parse_backend_filter(env_var_value, default_backends)


def filter_attention_merge_backends(default_backends: list[str]) -> list[str]:
    env_var_value = os.environ.get("COSMOS_ATTN_BACKENDS_MERGE")
    return parse_backend_filter(env_var_value, default_backends)
