# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
from cosmos3_serving.configs.core import (
    GeneratorCore,
    ReasonerCore,
    derive_parallelism,
    validate_core,
)
from cosmos3_serving.model.profile_contract import SUPPORTED_CORES
from pydantic import ValidationError

from conftest import host, use_host


def test_reasoner_core_match():
    validate_core(
        "reasoner", ReasonerCore(model_variant="super", precision="bf16", num_gpus=2)
    )


def test_reasoner_core_mismatch():
    core = ReasonerCore(model_variant="nano", precision="bf16", num_gpus=2)
    with pytest.raises(ValueError, match="unsupported reasoner core"):
        validate_core("reasoner", core)


def test_generator_derived_variant_is_listed():
    core = GeneratorCore(
        model_variant="super-t2i-4step",
        precision="fp8",
        num_gpus=4,
        performance_profile="latency",
    )
    validate_core("generator", core)


def test_generator_core_mismatch():
    core = GeneratorCore(
        model_variant="edge-droid",
        precision="fp8",
        num_gpus=1,
        performance_profile="latency",
    )
    with pytest.raises(ValueError):
        validate_core("generator", core)


def test_core_defaults():
    use_host(host(sm="sm_80"))
    core = ReasonerCore()
    core.resolve()
    assert core.model_dump() == {
        "model_variant": "nano",
        "precision": "bf16",
        "num_gpus": 1,
    }
    assert GeneratorCore().model_dump() == {
        "model_variant": "nano",
        "precision": "bf16",
        "num_gpus": 1,
        "performance_profile": "latency",
    }


@pytest.mark.parametrize(
    "sm,precision",
    [
        ("sm_75", "bf16"),
        ("sm_80", "bf16"),
        ("sm_86", "bf16"),
        ("sm_89", "fp8"),
        ("sm_90", "fp8"),
        ("sm_100", "nvfp4"),
        ("sm_121", "nvfp4"),
    ],
)
def test_reasoner_precision_defaults_to_lowest_supported(sm, precision):
    core = ReasonerCore()
    explicit = ReasonerCore(precision="bf16")
    use_host(host(sm=sm))
    core.resolve()
    explicit.resolve()
    assert core.precision == precision
    assert explicit.precision == "bf16"


def test_unknown_core_key_rejected():
    with pytest.raises(ValidationError):
        ReasonerCore.model_validate({"model_variant": "nano", "tp": 2})


@pytest.mark.parametrize(
    ("num_gpus", "profile", "expected"),
    [
        (1, "latency", (1, 1, 1, 1)),
        (4, "latency", (2, 1, 2, 1)),
        (8, "latency", (2, 1, 4, 1)),
        (2, "throughput", (1, 1, 1, 2)),
        (8, "throughput", (1, 1, 1, 8)),
    ],
)
def test_derive_parallelism(num_gpus, profile, expected):
    sizes = derive_parallelism(num_gpus, profile)
    assert (
        sizes["cfg_size"],
        sizes["tp_size"],
        sizes["ulysses_size"],
        sizes["dp_replicas"],
    ) == expected


@pytest.mark.parametrize(
    ("num_gpus", "profile", "expected"),
    [
        (2, "latency", (1, 1, 2, 1)),
        (8, "latency", (1, 1, 8, 1)),
        (8, "throughput", (1, 1, 1, 8)),
    ],
)
def test_distilled_models_derive_no_cfg_parallelism(num_gpus, profile, expected):
    sizes = derive_parallelism(num_gpus, profile, distilled=True)
    assert (
        sizes["cfg_size"],
        sizes["tp_size"],
        sizes["ulysses_size"],
        sizes["dp_replicas"],
    ) == expected


def test_every_supported_generator_core_uses_all_its_gpus():
    from cosmos3_serving.configs import GeneratorConfig

    for model_type, variant, precision, num_gpus, profile in SUPPORTED_CORES:
        if model_type != "generator":
            continue
        core = GeneratorCore(
            model_variant=variant,
            precision=precision,
            num_gpus=num_gpus,
            performance_profile=profile,
        )
        config = GeneratorConfig(core=core).resolve()
        assert config.parallelism.world_size * config.parallelism.dp_replicas == num_gpus
