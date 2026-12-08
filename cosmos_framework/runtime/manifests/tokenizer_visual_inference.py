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

"""Source-preserving UniAE inference network and configuration assembly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger as logging


class _InferenceTokenizerModel(nn.Module):
    """Minimal checkpoint-compatible wrapper around an inference network."""

    network: nn.Module

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network


def _instantiate_inference_model(config: Any) -> nn.Module:
    """Instantiate only the tokenizer network when a training wrapper config is available."""
    from cosmos_framework.configs.core import instantiate

    model_config = getattr(config, "model", None)
    if model_config is None:
        raise ValueError("Config does not have 'model' attribute")

    tokenizer_model_config = getattr(model_config, "config", None)
    network_config = getattr(tokenizer_model_config, "network", None)
    if network_config is not None:
        network = instantiate(network_config)
        if not isinstance(network, nn.Module):
            raise TypeError(f"Tokenizer network config instantiated {type(network).__name__}, expected nn.Module.")
        return _InferenceTokenizerModel(network)

    model = instantiate(model_config)
    if not isinstance(model, nn.Module):
        raise TypeError(f"Tokenizer model config instantiated {type(model).__name__}, expected nn.Module.")
    return model


def _infer_model_from_state_dict(state_dict: dict[str, torch.Tensor]) -> nn.Module:
    """Attempt to infer model architecture from state dict keys.

    This is a fallback when no config is available.
    """
    del state_dict
    raise ValueError(
        "Cannot safely infer tokenizer architecture from checkpoint weights alone. "
        "Pass config_path explicitly so the correct tokenizer network is instantiated."
    )


def _build_tokenizer_inference_model(
    config_path: str | Path | None,
    is_remote_checkpoint: bool,
    checkpoint_path_obj: Path,
) -> nn.Module:
    if config_path is None:
        if is_remote_checkpoint:
            raise ValueError("config_path is required when loading a tokenizer checkpoint from S3.")
        # Trainer DCP paths may name either iter_x or its model component, while
        # the persisted config lives at the run root above checkpoints/.
        config_search_dirs = [checkpoint_path_obj.parent]
        config_search_dirs.extend(config_search_dirs[-1].parents[:2])
        config_candidates = [
            search_dir / config_name
            for search_dir in config_search_dirs
            for config_name in ("config.py", "config.yaml", "config.yml")
        ]
        for candidate in config_candidates:
            if candidate.exists():
                config_path = candidate
                break

    # Load config and create model
    if config_path is not None:
        config_path = Path(config_path)
        logging.info(f"Loading config from {config_path}")

        if config_path.suffix in {".py", ".yaml", ".yml"}:
            from cosmos_framework.configs.core.lazy import LazyConfig

            cfg = LazyConfig.load(str(config_path))

            # Inference only needs the network. Instantiating the training
            # wrapper also constructs its loss and optional evaluation stacks.
            model = _instantiate_inference_model(cfg)
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")
    else:
        # Fail fast when the architecture config is unavailable.
        logging.warning("No config found; refusing to guess tokenizer architecture from checkpoint weights")
        model = _infer_model_from_state_dict({})
    return model
