# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock, create_autospec

import pytest
from omegaconf import OmegaConf

from cosmos_framework.callbacks.compile_tokenizer import CompileTokenizer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_explicit_shapes_are_normalized_and_forwarded_once_after_delay(tmp_path: Path) -> None:
    shapes = OmegaConf.create([[352, 640], [480, 640]])
    callback = CompileTokenizer(
        enabled=True,
        compile_after_iterations=1,
        warmup_resolutions=["256", "480", "720"],
        backend="inductor",
        mode="max-autotune",
        fullgraph=True,
        dynamic=True,
        warmup_shapes_hw=shapes,
    )
    callback.config = Mock(job=Mock(path_local=str(tmp_path)))
    compile_encode = Mock()
    model = Mock(tokenizer_vision_gen=Mock(compile_encode=compile_encode))

    # The callback owns ordinary tuple pairs even if the source config changes.
    shapes[0][0] = 320
    callback.on_training_step_start(model, {})
    compile_encode.assert_not_called()
    callback.on_training_step_start(model, {})
    callback.on_training_step_start(model, {})

    compile_encode.assert_called_once_with(
        ["256", "480", "720"],
        output_dir=str(tmp_path),
        backend="inductor",
        mode="max-autotune",
        fullgraph=True,
        dynamic=True,
        warmup_shapes_hw=[(352, 640), (480, 640)],
    )


def _legacy_compile_encode(
    warmup_resolutions: Sequence[str],
    output_dir: str,
    backend: str,
    mode: str | None,
    fullgraph: bool,
    dynamic: bool,
) -> None:
    """Signature of tokenizers that do not support explicit warmup shapes."""


def test_unconfigured_shapes_preserve_legacy_tokenizer_signature(tmp_path: Path) -> None:
    callback = CompileTokenizer(enabled=True, compile_after_iterations=0, warmup_resolutions=["480"])
    callback.config = Mock(job=Mock(path_local=str(tmp_path)))
    compile_encode = create_autospec(_legacy_compile_encode)
    model = Mock(tokenizer_vision_gen=Mock(compile_encode=compile_encode))

    callback.on_training_step_start(model, {})

    compile_encode.assert_called_once_with(
        ["480"],
        output_dir=str(tmp_path),
        backend="inductor",
        mode="reduce-overhead",
        fullgraph=False,
        dynamic=False,
    )


def test_image_only_is_forwarded_only_when_enabled(tmp_path: Path) -> None:
    for image_only in (False, True):
        callback = CompileTokenizer(
            enabled=True, compile_after_iterations=0, warmup_resolutions=["720"], image_only=image_only
        )
        callback.config = Mock(job=Mock(path_local=str(tmp_path)))
        compile_encode = Mock()
        model = Mock(tokenizer_vision_gen=Mock(compile_encode=compile_encode))

        callback.on_training_step_start(model, {})

        expected_kwargs = {"image_only": True} if image_only else {}
        compile_encode.assert_called_once_with(
            ["720"],
            output_dir=str(tmp_path),
            backend="inductor",
            mode="reduce-overhead",
            fullgraph=False,
            dynamic=False,
            **expected_kwargs,
        )
