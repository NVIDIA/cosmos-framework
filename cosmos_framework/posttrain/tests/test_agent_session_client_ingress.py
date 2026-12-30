# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Ingress requests identify the application and retain the administration credential."""

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_health_and_administration_pass_an_ingress_that_rejects_the_stdlib_agent(tmp_path: Path) -> None:
    token = tmp_path / "admin.token"
    token.write_text("test-administration-credential")

    class Ingress(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.headers.get("User-Agent", "").startswith("Python-urllib/"):
                self.send_error(403)
                return
            if self.path == "/health":
                payload = {"status": "ok", "identity": {"model": "test-model"}}
            elif self.path == "/admin/admission":
                if self.headers.get("Authorization") != "Bearer " + token.read_text():
                    self.send_error(401)
                    return
                payload = {"open": False}
            else:
                self.send_error(404)
                return
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Ingress) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with pytest.raises(urllib.error.HTTPError) as failure:
                urllib.request.urlopen(url + "/health", timeout=5)
            with failure.value:
                assert failure.value.code == 403
            client = SessionClient(url, str(token))
            assert client.backend_identity() == {"model": "test-model"}
            assert client.admission() == {"open": False}
        finally:
            server.shutdown()
            worker.join()
