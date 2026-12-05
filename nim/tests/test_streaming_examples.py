# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Host-side checks on the streaming example client.

These checks cover client URLs, session cleanup, and sampling the bundled
video. H.264 sampling requires the host PyAV installation; the serving image
intentionally routes H.264 through NVDEC instead of software decoding.
"""

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.mark.parametrize(
    ("server_url", "expected"),
    [
        ("http://localhost:18000", "ws://localhost:18000/v1/streaming/ws"),
        ("http://localhost:18000/", "ws://localhost:18000/v1/streaming/ws"),
        ("https://server.internal:443", "wss://server.internal:443/v1/streaming/ws"),
    ],
)
def test_example_builds_websocket_url(server_url, expected):
    """https must map to wss, or the example silently downgrades to plaintext."""
    from examples.streaming_ws import _ws_url

    assert _ws_url(server_url) == expected


@pytest.mark.parametrize("frame_format,frame_text", [
    ("binary", []), ("base64", []), ("base64", ["Cars", "歩行者は？"]),
    ("base64", [""]),
])
@pytest.mark.parametrize("fail_frame", [False, True])
def test_rest_example_keeps_session_ids_and_cleans_up(frame_format, fail_frame, frame_text):
    import base64
    import json

    import requests

    from examples.streaming_rest import stream_sessions

    class HTTP:
        def __init__(self):
            self.sessions = {}
            self.uploads = []
            self.deleted = []

        def request(self, method, url, **kwargs):
            status = 200
            if method == "POST" and url.endswith("/sessions"):
                assert url.startswith("http://frontend/")
                sid = f"worker{len(self.sessions)}.opaque-session"
                self.sessions[sid] = 0
                data = {"session_id": sid}
                status = 201
            elif method == "POST":
                assert url.startswith("http://another-frontend/")
                sid = url.split("/")[-2]
                if fail_frame:
                    data = {"error": "inference failed"}
                    status = 503
                else:
                    if frame_format == "binary":
                        frame, text = kwargs["data"], ""
                    else:
                        frame = base64.b64decode(kwargs["json"]["image_b64"])
                        text = kwargs["json"]["text"]
                    self.uploads.append((sid, frame, text))
                    data = {"frame_index": self.sessions[sid], "text": "a car"}
                    self.sessions[sid] += 1
            else:
                assert method == "DELETE"
                assert url.startswith("http://another-frontend/")
                sid = url.split("/")[-1]
                self.deleted.append(sid)
                data = {"session_id": sid, "frames": self.sessions[sid]}
            response = requests.Response()
            response.status_code = status
            response._content = json.dumps(data).encode()
            return response

    http = HTTP()
    kwargs = dict(url="http://frontend", followup_url="http://another-frontend",
                  config={"system_prompt": "describe"}, sessions=2,
                  frame_format=frame_format, frame_text=frame_text)
    frames = [b"\xff\xd8frame1", b"\xff\xd8frame2"]
    if fail_frame:
        with pytest.raises(RuntimeError, match="HTTP 503"):
            stream_sessions(http, frames, **kwargs)
    else:
        stream_sessions(http, frames, **kwargs)
        assert http.uploads == [(sid, frame, frame_text[i] if i < len(frame_text) else "")
                                for i, frame in enumerate(frames) for sid in http.sessions]
    assert http.deleted == list(http.sessions)


@pytest.mark.host_only
def test_rest_example_samples_the_bundled_video():
    from examples.streaming_rest import DEFAULT_VIDEO, iter_frames

    frames = list(iter_frames(DEFAULT_VIDEO, fps=1, max_frames=2))
    assert frames
    assert all(frame.startswith(b"\xff\xd8") for frame in frames)


@pytest.mark.parametrize("module", ["streaming_rest", "streaming_ws"])
def test_example_rejects_text_in_binary_mode(monkeypatch, capsys, module):
    from importlib import import_module

    main = import_module(f"examples.{module}").main

    monkeypatch.setattr(sys, "argv", [module, "--frame-text", ""])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--frame-text requires --frame-format base64" in capsys.readouterr().err
