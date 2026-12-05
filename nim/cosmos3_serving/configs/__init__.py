# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import logging

from .generator import GeneratorConfig
from .reasoner import ReasonerConfig
from .sources import ModelSelection

__all__ = ["GeneratorConfig", "ReasonerConfig", "parse_config"]

logger = logging.getLogger(__name__)


def parse_config() -> ReasonerConfig | GeneratorConfig:
    cls = (
        GeneratorConfig
        if ModelSelection().model_type == "generator"
        else ReasonerConfig
    )
    config = cls().resolve()
    lines = [f"Resolved {config.model_type} config:"]
    for group, values in config.model_dump(mode="json", exclude={"model_type"}).items():
        fields = " ".join(
            f"{name}={value if value and isinstance(value, str) else json.dumps(value)}"
            for name, value in values.items()
        )
        lines.append(f"  {group}: {fields}")
    logger.info("\n".join(lines))
    return config
