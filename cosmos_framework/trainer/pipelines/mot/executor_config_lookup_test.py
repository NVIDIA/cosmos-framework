# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Per-step config reads of the MoT executor must not pin the caller's frames until garbage collection.

``getattr(config, key, default)`` on an OmegaConf config that does not declare ``key`` raises and catches an OmegaConf
error whose traceback keeps the calling frames (and the step's batch) alive until a cyclic collection.
"""

import gc
import weakref
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.core.ownership import optional_config_value
from cosmos_framework.trainer.pipelines.interactive.config import OmniMoTCausalModelConfig
from cosmos_framework.trainer.pipelines.mot.config import MoTExecutorConfig, MoTPipelineConfig
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor


class _Batch:
    pass


def _frees_the_callers_batch(read: Callable[[], Any]) -> bool:
    """Call ``read`` from a frame holding a batch; return whether the batch is freed by reference counting alone."""

    def step(batch: _Batch) -> None:
        held = batch  # noqa: F841 -- like training_step, this frame holds the step's batch
        read()

    gc.collect()
    gc.disable()
    try:
        batch = _Batch()
        released = weakref.ref(batch)
        step(batch)
        del batch
        return released() is None
    finally:
        gc.enable()


def _structured(config: Any) -> Any:
    return OmegaConf.structured(config, flags={"allow_objects": True})


def _executor(pipeline_config: Any) -> MoTPipelineExecutor:
    # Only the config reads are under test; the constructor (tokenizers, samplers) is not needed.
    executor = object.__new__(MoTPipelineExecutor)
    executor.config = _structured(MoTExecutorConfig())
    executor.pipeline = SimpleNamespace(config=pipeline_config)
    return executor


@pytest.mark.L0
@pytest.mark.CPU
def test_getattr_default_on_an_undeclared_key_pins_the_callers_frame() -> None:
    """The failure mode the executor avoids: if this stops holding, the guarded reads are no longer needed."""
    config = _structured(MoTExecutorConfig())
    assert not _frees_the_callers_batch(lambda: getattr(config, "enable_inference_mode", False))


@pytest.mark.L0
@pytest.mark.CPU
def test_inference_mode_reads_a_training_executor_config_without_pinning() -> None:
    executor = _executor(_structured(MoTPipelineConfig()))
    assert executor.inference_mode is False
    assert _frees_the_callers_batch(lambda: executor.inference_mode)


@pytest.mark.L0
@pytest.mark.CPU
def test_inference_mode_still_follows_the_pipeline_parallelism_flag() -> None:
    pipeline_config = _structured(MoTPipelineConfig())
    pipeline_config.parallelism.enable_inference_mode = True
    assert _executor(pipeline_config).inference_mode is True


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("config", "expected"), [(MoTPipelineConfig(), False), (OmniMoTCausalModelConfig(), False)])
def test_enable_moba_reads_generator_and_causal_configs_without_pinning(config: Any, expected: bool) -> None:
    structured = _structured(config)
    assert optional_config_value(structured, "enable_moba", False) is expected
    assert _frees_the_callers_batch(lambda: optional_config_value(structured, "enable_moba", False))


@pytest.mark.L0
@pytest.mark.CPU
def test_enable_moba_is_read_when_a_causal_config_sets_it() -> None:
    structured = _structured(OmniMoTCausalModelConfig())
    structured.enable_moba = True
    assert optional_config_value(structured, "enable_moba", False) is True


@pytest.mark.L0
@pytest.mark.CPU
def testoptional_config_value_keeps_getattr_for_plain_objects() -> None:
    assert optional_config_value(SimpleNamespace(enable_moba=True), "enable_moba", False) is True
    assert optional_config_value(SimpleNamespace(), "enable_moba", False) is False
    assert optional_config_value(None, "parallelism", None) is None
