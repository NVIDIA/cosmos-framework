# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Verify the opt-in Diffusers path and the pre-existing CLI dispatch separately."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

from cosmos_framework.inference import __main__ as entry
from cosmos_framework.inference import diffusers

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_native_dispatch_keeps_all_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    native = Mock()
    argv = ["cf", "--prompt", "--backend=diffusers"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setitem(sys.modules, "cosmos_framework.inference.runner", SimpleNamespace(main=native))
    entry.main()
    native.assert_called_once_with()
    assert sys.argv == argv


@pytest.mark.parametrize("selector", [["--backend", "diffusers"], ["--backend=diffusers"]])
@pytest.mark.parametrize("editing", [False, True])
def test_diffusers_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: list[str], editing: bool) -> None:
    first, second = tmp_path / "one.png", tmp_path / "two.png"
    Image.new("RGB", (32, 32), "red").save(first)
    Image.new("RGB", (32, 32), "blue").save(second)
    output = tmp_path / "result" / "boat.png"
    runtime = Mock()
    runtime.prepare_inputs.side_effect = dict
    runtime.predict.return_value = [Image.new("RGB", (640, 384), "green")]
    build = Mock(return_value=runtime)
    monkeypatch.setitem(
        sys.modules,
        "cosmos_framework.runtime.backends.diffusers.backend",
        SimpleNamespace(build_diffusers=build),
    )
    args = [
        "cf",
        *selector,
        "--checkpoint-path",
        "./local/snapshot",
        "--local-files-only",
        "--prompt",
        "boat",
        "--width",
        "640",
        "--height",
        "384",
        "--seed",
        "7",
        *(["--image", str(second), "--image", str(first)] if editing else []),
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", args)
    entry.main()
    build.assert_called_once_with(
        backend="diffusers",
        adapter="klein",
        pretrained_model_name_or_path="./local/snapshot",
        task="image-to-image" if editing else "text-to-image",
        mode="inference",
        device="cuda",
        dtype="bfloat16",
        revision=None,
        local_files_only=True,
    )
    runtime.prepare_inputs.assert_called_once()
    runtime.predict.assert_called_once()
    batch = runtime.predict.call_args.args[0]
    assert batch["prompt"] == "boat"
    if editing:
        assert [image.getpixel((0, 0)) for image in batch["image"]] == [
            (0, 0, 255),
            (255, 0, 0),
        ]
    else:
        assert batch == {"prompt": "boat"}
    assert runtime.predict.call_args.kwargs == {
        "width": 640,
        "height": 384,
        "seed": 7,
        "num_inference_steps": 50,
        "guidance_scale": 4.0,
    }
    with Image.open(output) as saved:
        assert saved.format == "PNG"
        assert saved.size == (640, 384)
        assert saved.getpixel((0, 0)) == (0, 128, 0)
    with pytest.raises(SystemExit):
        entry.main()
    assert build.call_count == 1


def test_generate_without_references_forwards_hook() -> None:
    runtime: Any = Mock()
    callback = Mock()
    result = diffusers.generate(runtime, "boat", seed=20261222, callback_on_step_end=callback)
    runtime.prepare_inputs.assert_called_once_with({"prompt": "boat"})
    runtime.predict.assert_called_once_with(
        runtime.prepare_inputs.return_value, seed=20261222, callback_on_step_end=callback
    )
    assert result is runtime.predict.return_value
