# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Direct CLI retries must invalidate the previous case before reading local media."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(("client", "selector", "case_dir", "input_name", "response_files"), [
    ("reasoner", "image_caption", "reasoner_image_caption", "robot_153.jpg", ("response.txt", "response.json")),
    ("reasoner", "responses_image_caption", "reasoner_responses_image_caption", "robot_153.jpg",
     ("response.txt", "response.json")),
    ("generator", "i2v", "i2v", "car_driving.jpg", ("vision.mp4",)),
    ("generator", "examples/i2v.py", "i2v", "car_driving.jpg", ("vision.mp4",)),
    ("generator", "all", "i2v", "car_driving.jpg", ("vision.mp4",)),
])
def test_local_input_failure_replaces_previous_success(
    tmp_path, client, selector, case_dir, input_name, response_files,
):
    examples = tmp_path / "examples"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples", examples,
                    ignore=shutil.ignore_patterns("outputs", "__pycache__"))
    (examples / "assets" / input_name).write_text("version https://git-lfs.github.com/spec/v1\n")

    root = tmp_path / "outputs"
    case = root / case_dir
    case.mkdir(parents=True)
    (case / "result.json").write_text('{"http_status": 200}')
    for name in ("request.json", *response_files):
        (case / name).write_text("old output")
    (case / "notes.txt").write_text("operator notes")

    run = subprocess.run(
        [sys.executable, "-m", f"examples.run_{client}", selector,
         "--output-root", str(root), "--url", "http://127.0.0.1:1"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert run.returncode != 0 and "Git LFS pointer" in run.stderr
    result = json.loads((case / "result.json").read_text())
    assert result["stage"] == "preparation" and input_name in result["error"]
    assert 'git lfs pull' in result["error"] and "http_status" not in result
    assert {p.name for p in case.iterdir()} == {"result.json", "notes.txt"}
    assert (case / "notes.txt").read_text() == "operator notes"
