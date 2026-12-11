# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import logging
from pathlib import Path

from cosmos3_serving.configs.core import validate_core
from cosmos3_serving.configs.generator import GeneratorConfig
from cosmos3_serving.configs.reasoner import ReasonerConfig
from cosmos3_serving.configs.sources import ModelSelection
from cosmos3_serving.model.profile_contract import MODEL_WORKSPACE

__all__ = ["GeneratorConfig", "ReasonerConfig", "parse_config"]

logger = logging.getLogger(__name__)


def _prepare_checkpoints(config: ReasonerConfig | GeneratorConfig) -> None:
    model, core = config.model, config.core
    if model.model_path is not None:
        if not model.model_path.is_dir():
            raise FileNotFoundError(f"COSMOS3_MODEL__MODEL_PATH is not a directory: {model.model_path}")
        return
    checkpoint = model.workspace / MODEL_WORKSPACE
    manifest = "config.json" if config.model_type == "reasoner" else "transformer/config.json"
    if (checkpoint / manifest).is_file():
        return  # A prepared workspace can be mounted read-only.

    from cosmos3_serving.model.checkpoints import prepare_workspace

    if isinstance(config, ReasonerConfig):
        config.core.resolve()  # The default Reasoner precision depends on the GPU.
    validate_core(config.model_type, core)
    root = (
        model.workspace if "workspace" in model.model_fields_set
        else Path.home() / ".cache" / "cosmos3"
    )
    logger.info("Preparing %s %s %s checkpoints in %s", config.model_type, core.model_variant, core.precision, root)
    try:
        model.workspace = prepare_workspace(root, config.model_type, core.model_variant, core.precision)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot prepare checkpoints in {root}: {exc}. Mount a writable volume and "
            "set COSMOS3_MODEL__WORKSPACE to its path inside the container."
        ) from exc


def parse_config(*, prepare_checkpoints: bool = False) -> ReasonerConfig | GeneratorConfig:
    cls = (
        GeneratorConfig
        if ModelSelection().model_type == "generator"
        else ReasonerConfig
    )
    config = cls()
    if prepare_checkpoints:
        _prepare_checkpoints(config)
    config.resolve(validate_checkpoint=prepare_checkpoints)
    lines = [f"Resolved {config.model_type} config:"]
    logged = config.model_dump(mode="json", exclude={"model_type": True, "prompt_upsampling": {"endpoint_url"}})
    for group, values in logged.items():
        fields = " ".join(
            f"{name}={value if value and isinstance(value, str) else json.dumps(value)}"
            for name, value in values.items()
        )
        lines.append(f"  {group}: {fields}")
    logger.info("\n".join(lines))
    return config
