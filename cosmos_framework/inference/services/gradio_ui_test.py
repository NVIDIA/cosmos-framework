# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json
import threading
import typing
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("gradio", reason="the Gradio frontend needs the serve dependencies (gradio)")
pytest.importorskip("httpx", reason="the Gradio frontend needs the serve dependencies (httpx)")

import gradio as gr  # noqa: E402

from cosmos_framework.inference.preprocessing.omni_requests import (  # noqa: E402
    AspectRatio,
    OmniSampleOverrides,
)
from cosmos_framework.inference.services import gradio_ui  # noqa: E402
from cosmos_framework.inference.services.gradio_ui import (  # noqa: E402
    COMPONENTS,
    EXAMPLE_DIRS,
    EXCLUDE_FIELDS,
    INPUTS_DIR,
    Args,
    build_components,
    find_inputs_dir,
    generate,
    load_input,
    ui_builder,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_EXAMPLE_FILES = sorted(p for example_dir in EXAMPLE_DIRS for p in (INPUTS_DIR / example_dir).rglob("*.json"))
_ENVIRONMENT = {"cosmos3_version": "1.2.3", "commit_sha": "0123abcd"}


class _Server(ThreadingHTTPServer):
    """An online inference server stand-in speaking the ``/info`` + ``/generate`` contract over real HTTP."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.generate_requests: list[dict] = []
        self.models = ["", "other"]
        self.status = "success"

    @property
    def port(self) -> int:
        return self.server_address[1]


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format, *args):
        pass

    def _send(self, status: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/info":
            self._send(404, {})
            return
        self._send(200, {"environment": _ENVIRONMENT, "models": self.server.models})

    def do_POST(self):
        if self.path != "/generate":
            self._send(404, {})
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.generate_requests.append(request)
        if request.get("model") and request["model"] not in self.server.models:
            self._send(404, {"detail": f"Model '{request['model']}' not found."})
            return
        if self.server.status == "success":
            run_dir = "generate_20260101_000000_abcd"
            files = [f"{run_dir}/vision.mp4", f"{run_dir}/vision.json", f"{run_dir}/image.PNG"]
            self._send(200, {"args": request, "status": "success", "outputs": [{"content": {}, "files": files}]})
        else:
            self._send(200, {"args": request, "status": "error", "message": "Out of memory"})


@pytest.fixture
def server() -> Iterator[_Server]:
    httpd = _Server()
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def _args(server: _Server, tmp_path: Path) -> Args:
    return Args(server_host="127.0.0.1", server_port=server.port, server_output_dir=tmp_path / "server_outputs")


def _choice_values(dropdown: gr.Dropdown) -> list:
    return [value for _, value in dropdown.choices]


def test_build_components():
    components = build_components(OmniSampleOverrides, COMPONENTS)

    assert list(components) == list(COMPONENTS)
    assert [component.label for component in components.values()] == [
        "Prompt",
        "Resolution",
        "Aspect Ratio",
        "Fps",
        "Num Frames",
        "Seed",
    ]
    prompt = components["prompt"]
    assert isinstance(prompt, gr.Textbox)
    assert prompt.lines == 3
    # Optional literal fields become dropdowns that can also be left unset.
    aspect_ratio = components["aspect_ratio"]
    assert isinstance(aspect_ratio, gr.Dropdown)
    assert _choice_values(aspect_ratio) == [None, *typing.get_args(AspectRatio)]
    resolution = components["resolution"]
    assert isinstance(resolution, gr.Dropdown)
    assert _choice_values(resolution)[0] is None
    assert len(_choice_values(resolution)) > 1


def test_find_inputs_dir_reads_the_package_or_the_checkout_root(tmp_path: Path):
    package_root = tmp_path / "checkout" / "cosmos_framework"
    package_root.mkdir(parents=True)
    # no example directory anywhere (an installed distribution): the package location, which then lists nothing
    assert find_inputs_dir(package_root) == package_root / "inputs"
    (package_root.parent / "inputs" / "omni").mkdir(parents=True)
    assert find_inputs_dir(package_root) == package_root.parent / "inputs"
    (package_root / "inputs" / "reasoner").mkdir(parents=True)
    assert find_inputs_dir(package_root) == package_root / "inputs"


def test_example_files_cover_the_default_example():
    assert "t2i" in {p.stem for p in _EXAMPLE_FILES}
    # The dropdown is keyed by file stem.
    assert len({p.stem for p in _EXAMPLE_FILES}) == len(_EXAMPLE_FILES)


@pytest.mark.parametrize("example_file", _EXAMPLE_FILES, ids=lambda p: p.stem)
def test_load_input(example_file: Path):
    request = json.loads(example_file.read_text())

    model, *values, extra_json = load_input(example_file.stem, {example_file.stem: example_file})

    assert len(values) == len(COMPONENTS)
    updates = dict(zip(COMPONENTS, values, strict=True))
    for name in COMPONENTS:
        expected = request.get(name)
        # The public action requests spell the resolution and the frame count image_size / action_chunk_size.
        if name == "resolution" and expected is None and "image_size" in request:
            expected = str(request["image_size"])
        if name == "num_frames" and expected is None and "action_chunk_size" in request:
            expected = request["action_chunk_size"] + 1
        assert updates[name] == expected
    if "model" in request:
        assert model == request["model"]
    # Everything that has no dedicated component goes to the extra-arguments editor.
    extra = json.loads(extra_json)
    assert not set(extra) & {*COMPONENTS, *EXCLUDE_FIELDS}
    for name, value in request.items():
        if name not in COMPONENTS and name not in EXCLUDE_FIELDS:
            assert name in extra, name
            if not isinstance(value, (dict, list)) and not name.endswith("_path"):
                assert extra[name] == value, name


def test_load_input_without_an_example():
    _, *values, extra_json = load_input("", {})

    assert values == [None] * len(COMPONENTS)
    assert json.loads(extra_json) == json.loads(
        OmniSampleOverrides(name="").model_dump_json(exclude={*COMPONENTS, *EXCLUDE_FIELDS})
    )


def test_generate_posts_the_request_and_lists_the_media_outputs(tmp_path: Path, server: _Server):
    args = _args(server, tmp_path)
    extra_json = json.dumps({"model_mode": "text2image"})

    # One value per component, in order: prompt, resolution, aspect_ratio, fps, num_frames, seed.
    media_output, request_dict, response_dict = asyncio.run(
        generate("", "A city at night", None, "16,9", None, None, 7, extra_json, args=args)
    )

    # Unset components are left to the server defaults.
    assert set(request_dict) == {"prompt", "aspect_ratio", "seed", "model_mode", "model", "name"}
    assert request_dict["prompt"] == "A city at night"
    assert request_dict["aspect_ratio"] == "16,9"
    assert request_dict["seed"] == 7
    assert request_dict["model_mode"] == "text2image"
    assert request_dict["name"].isdigit()
    (posted,) = server.generate_requests
    assert posted == OmniSampleOverrides.model_validate(request_dict).model_dump(mode="json")
    assert response_dict["status"] == "success"
    assert response_dict["args"] == posted
    # Only media files are shown, read from the server output directory.
    run_dir = "generate_20260101_000000_abcd"
    assert media_output == [
        (f"{args.server_output_dir}/{run_dir}/vision.mp4", "vision.mp4"),
        (f"{args.server_output_dir}/{run_dir}/image.PNG", "image.PNG"),
    ]


def test_generate_shows_no_media_for_a_failed_sample(tmp_path: Path, server: _Server):
    server.status = "error"

    media_output, _, response_dict = asyncio.run(
        generate("", "A city", None, None, None, None, None, "{}", args=_args(server, tmp_path))
    )

    assert media_output == []
    assert response_dict["status"] == "error"
    assert response_dict["message"] == "Out of memory"


def test_generate_reports_errors_to_the_ui(tmp_path: Path, server: _Server):
    args = _args(server, tmp_path)

    with pytest.raises(gr.Error, match="Error generating"):
        asyncio.run(generate("nonexistent", "A city", None, None, None, None, None, "{}", args=args))
    with pytest.raises(gr.Error, match="Error generating"):
        asyncio.run(generate("", "A city", None, None, None, None, None, "not json", args=args))
    with pytest.raises(gr.Error, match="Error generating"):
        asyncio.run(generate("", "A city", None, None, None, None, None, '{"unknown_field": 1}', args=args))

    assert [request["model"] for request in server.generate_requests] == ["nonexistent"]


def test_ui_builder(tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")

    ui = ui_builder(_args(server, tmp_path))

    assert isinstance(ui, gr.Blocks)
    dropdowns = {block.label: block for block in ui.blocks.values() if isinstance(block, gr.Dropdown)}
    assert _choice_values(dropdowns["Input"]) == ["", *sorted(p.stem for p in _EXAMPLE_FILES)]
    assert dropdowns["Input"].value == "t2i"
    assert _choice_values(dropdowns["Model"]) == server.models
    assert dropdowns["Model"].value == server.models[0]
    assert any(isinstance(block, gr.JSON) and block.value == _ENVIRONMENT for block in ui.blocks.values())
    assert any(isinstance(block, gr.Gallery) for block in ui.blocks.values())
    assert any(isinstance(block, gr.Button) and block.value == "Generate" for block in ui.blocks.values())


def test_ui_builder_opens_on_a_blank_request_without_the_example_inputs(
    tmp_path: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
):
    """The installed distribution ships no ``inputs/`` (pyproject.toml excludes it): the frontend still starts."""
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setattr(gradio_ui, "INPUTS_DIR", tmp_path / "site-packages" / "cosmos_framework" / "inputs")

    ui = ui_builder(_args(server, tmp_path))

    dropdowns = {block.label: block for block in ui.blocks.values() if isinstance(block, gr.Dropdown)}
    assert _choice_values(dropdowns["Input"]) == [""]
    assert dropdowns["Input"].value == ""
    assert _choice_values(dropdowns["Model"]) == server.models
    # the page-load event fills the form from the dropdown's value: the blank request
    _, *values, extra_json = load_input(dropdowns["Input"].value, {})
    assert values == [None] * len(COMPONENTS)
    assert json.loads(extra_json) == json.loads(
        OmniSampleOverrides(name="").model_dump_json(exclude={*COMPONENTS, *EXCLUDE_FIELDS})
    )


def test_ui_builder_requires_a_model(tmp_path: Path, server: _Server):
    server.models = []

    with pytest.raises(ValueError, match="No models available"):
        ui_builder(_args(server, tmp_path))
