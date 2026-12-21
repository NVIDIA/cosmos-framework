# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Compatibility of the public inference CLI with legacy batched-CFG switches."""

import sys
from pathlib import Path

import pytest

from cosmos_framework.inference import runner
from cosmos_framework.scripts import inference

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], "auto"),
        (["--use-batched-cfg"], "on"),
        (["--no-use-batched-cfg"], "off"),
        (["--use_batched_cfg"], "on"),
        (["--no_use_batched_cfg"], "off"),
        (["--use-batched-cfg", "--resume"], "on"),
        (["--use-batched-cfg", "auto"], "auto"),
        (["--use-batched-cfg", "off"], "off"),
        (["--use-batched-cfg=on"], "on"),
    ],
)
def test_cli_forwards_batched_cfg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: str
) -> None:
    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(runner, "init_cli_logging", lambda directory: None)
    monkeypatch.setattr(
        runner,
        "run_inference",
        lambda *args, **kwargs: calls.append((kwargs["use_batched_cfg"], kwargs["resume"])) or [],
    )
    monkeypatch.setattr(sys, "argv", ["inference", "-i", "input.json", "-o", str(tmp_path), *flags])
    inference.main()
    assert calls == [(expected, "--resume" in flags)]


@pytest.mark.parametrize("flags", [["--use-batched-cfg", "invalid"], ["--no-use-batched-cfg=on"]])
def test_cli_rejects_invalid_batched_cfg(monkeypatch: pytest.MonkeyPatch, flags: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["inference", "-i", "input.json", "-o", "out", *flags])
    monkeypatch.setattr(runner, "run_inference", lambda *a, **kw: pytest.fail("invalid arguments reached inference"))
    with pytest.raises(SystemExit) as exc:
        inference.main()
    assert exc.value.code == 2


def test_batched_cfg_only_rewrites_standalone_options() -> None:
    argv = ["--output=--use-batched-cfg", "--", "--use-batched-cfg", "--no-use-batched-cfg"]
    assert runner._normalize_batched_cfg_flags(argv) == argv
    assert runner._normalize_batched_cfg_flags(["--use-batched-cfg", "sample:none"]) == [
        "--use-batched-cfg=on",
        "sample:none",
    ]
