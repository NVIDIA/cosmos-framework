# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cosmos3_serving.model import hardware
from cosmos3_serving.model.profile_contract import (
    MODEL_VARIANTS,
    PERFORMANCE_PROFILES,
    PRECISION_MIN_CC,
    PRECISIONS,
    REASONER_MODEL_VARIANTS,
    SUPPORTED_CORES,
)


class ReasonerCore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_variant: Literal[*REASONER_MODEL_VARIANTS] = "nano"
    precision: Literal[*PRECISIONS] | None = None
    num_gpus: int = Field(1, ge=1)

    def resolve(self) -> None:
        if self.precision is None:
            capability = hardware.current_host().capability
            supported = [
                name
                for name, minimum in PRECISION_MIN_CC.items()
                if capability >= minimum
            ]
            self.precision = supported[-1] if supported else "bf16"


class GeneratorCore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_variant: Literal[*MODEL_VARIANTS] = "nano"
    precision: Literal[*PRECISIONS] = "bf16"
    num_gpus: int = Field(1, ge=1)
    performance_profile: Literal[*PERFORMANCE_PROFILES] = "latency"


def validate_core(
    model_type: Literal["reasoner", "generator"], core: ReasonerCore | GeneratorCore
) -> None:
    key = (
        model_type,
        core.model_variant,
        core.precision,
        core.num_gpus,
        core.performance_profile if model_type == "generator" else None,
    )
    if key not in SUPPORTED_CORES:
        raise ValueError(
            f"unsupported {model_type} core {core.model_dump()}; "
            "see cosmos3_serving/model/profile_contract.py"
        )


def derive_parallelism(
    num_gpus: int, profile: str, distilled: bool = False
) -> dict[str, int]:
    if profile == "throughput":
        return {"cfg_size": 1, "tp_size": 1, "ulysses_size": 1, "dp_replicas": num_gpus}
    # Distilled checkpoints run without classifier-free guidance.
    cfg_size = 2 if num_gpus >= 2 and not distilled else 1
    return {
        "cfg_size": cfg_size,
        "tp_size": 1,
        "ulysses_size": num_gpus // cfg_size,
        "dp_replicas": 1,
    }
