# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from ..model.profile_contract import MODEL_WORKSPACE

logger = logging.getLogger(__name__)

Port = Annotated[int, Field(ge=1, le=65535)]


def normalized(transform) -> BeforeValidator:
    return BeforeValidator(
        lambda value: transform(value.strip()) if isinstance(value, str) else value
    )


def override(model: BaseModel, name: str, value: Any, reason: str) -> None:
    current = getattr(model, name)
    if name in model.model_fields_set and current != value:
        logger.warning("Overriding %s=%s with %s: %s", name, current, value, reason)
    setattr(model, name, value)


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    http_api_port: Port = 8000


class ModelSourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace: Path = Path("/opt/cosmos3/workspace")
    model_path: Path | None = None
    checkpoint_label: str = "default"

    def resolve(self) -> None:
        if self.model_path is None:
            self.model_path = self.workspace / MODEL_WORKSPACE
            # Keep an inferred default distinct from an explicit checkpoint override.
            self.model_fields_set.discard("model_path")
        elif (
            "model_path" in self.model_fields_set
            and "checkpoint_label" not in self.model_fields_set
        ):
            self.checkpoint_label = str(self.model_path)
