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

"""UniAE inference checkpoint validation and source-preserving restoration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger as logging

from cosmos_framework.checkpoint.uniae.checkpoint_io import validate_rq_checkpoint_depth


def _load_tokenizer_state_dict(
    model: nn.Module,
    state_dict: dict[str, Any],
    checkpoint_path: str,
    *,
    strict_checkpoint: bool = True,
) -> None:
    """Load tokenizer weights while rejecting suspiciously incomplete matches."""
    validate_rq_checkpoint_depth(
        model,
        state_dict,
        checkpoint_path=checkpoint_path,
    )
    current_state = model.state_dict()
    current_tensor_keys = {key for key, value in current_state.items() if isinstance(value, torch.Tensor)}
    matched_keys: list[str] = []
    shape_mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    unexpected_keys: list[str] = []

    for key, value in state_dict.items():
        if key not in current_state:
            unexpected_keys.append(key)
            continue
        current_value = current_state[key]
        if not isinstance(value, torch.Tensor) or not isinstance(current_value, torch.Tensor):
            continue
        if tuple(value.shape) != tuple(current_value.shape):
            shape_mismatches.append((key, tuple(value.shape), tuple(current_value.shape)))
            continue
        matched_keys.append(key)

    matched_key_set = set(matched_keys)
    missing_keys = sorted(current_tensor_keys - matched_key_set)
    matched_fraction = len(matched_key_set) / max(1, len(current_tensor_keys))

    if not matched_key_set or (strict_checkpoint and matched_fraction < 0.5):
        raise ValueError(
            "Tokenizer checkpoint load is suspiciously incomplete for "
            f"{checkpoint_path}: matched {len(matched_key_set)}/{len(current_tensor_keys)} tensor keys. "
            f"Missing sample: {missing_keys[:5]}; unexpected sample: {unexpected_keys[:5]}; "
            f"shape mismatch sample: {shape_mismatches[:3]}."
        )

    if shape_mismatches:
        raise ValueError(
            f"Tokenizer checkpoint {checkpoint_path} has {len(shape_mismatches)} shape mismatches "
            f"(sample: {shape_mismatches[:5]})."
        )
    if strict_checkpoint and missing_keys:
        raise ValueError(
            f"Tokenizer checkpoint {checkpoint_path} is missing {len(missing_keys)} model tensor keys "
            f"(sample: {missing_keys[:10]}). Pass strict_checkpoint=False only for an intentional partial load."
        )

    if missing_keys:
        logging.warning(
            f"Tokenizer checkpoint {checkpoint_path} is missing {len(missing_keys)} tensor keys "
            f"(sample: {missing_keys[:10]})."
        )
    if unexpected_keys:
        logging.warning(
            f"Tokenizer checkpoint {checkpoint_path} has {len(unexpected_keys)} unexpected keys "
            f"(sample: {unexpected_keys[:10]})."
        )
    result = model.load_state_dict(state_dict, strict=False)
    if result is not None:
        missing, unexpected = result
        if missing:
            logging.warning(
                f"load_state_dict missing keys: {missing[:10]}..."
                if len(missing) > 10
                else f"load_state_dict missing keys: {missing}"
            )
        if unexpected:
            logging.warning(
                f"load_state_dict unexpected keys: {unexpected[:10]}..."
                if len(unexpected) > 10
                else f"load_state_dict unexpected keys: {unexpected}"
            )


def _resolve_tokenizer_checkpoint(checkpoint_path: str | Path) -> tuple[str, Path, bool]:
    checkpoint_path_str = str(checkpoint_path)
    checkpoint_path_obj = Path(checkpoint_path_str)
    is_remote_checkpoint = checkpoint_path_str.startswith("s3://")

    if not is_remote_checkpoint and not checkpoint_path_obj.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path_obj}")
    return checkpoint_path_str, checkpoint_path_obj, is_remote_checkpoint


def _restore_tokenizer_checkpoint(
    model: nn.Module,
    checkpoint_path_str: str,
    checkpoint_path_obj: Path,
    is_remote_checkpoint: bool,
    strict_checkpoint: bool,
    s3_credential: str | None,
    load_dcp_model_checkpoint: Callable[..., dict[str, Any]],
    load_torch_checkpoint: Callable[..., dict[str, Any]],
) -> None:
    # Load checkpoint only after the architecture exists because DCP requires a
    # correctly shaped model-state template.
    logging.info(f"Loading tokenizer from {checkpoint_path_str}")
    is_dcp_checkpoint = (
        checkpoint_path_obj.is_dir()
        if not is_remote_checkpoint
        else not checkpoint_path_str.endswith((".pt", ".pth", ".ckpt"))
    )
    if is_dcp_checkpoint:
        checkpoint = load_dcp_model_checkpoint(
            model,
            checkpoint_path_str,
            allow_partial=not strict_checkpoint,
            s3_credential=s3_credential,
        )
    else:
        checkpoint = load_torch_checkpoint(
            checkpoint_path_str,
            map_location="cpu",
            s3_credential=s3_credential,
        )

    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Load weights
    if hasattr(model, "load_state_dict"):
        _load_tokenizer_state_dict(
            model,
            state_dict,
            checkpoint_path_str,
            strict_checkpoint=strict_checkpoint,
        )
