# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""One-shot loopback fixture for the caption-client eval. Prints its base URL on startup."""

import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL = "fixture/cosmos3-reasoner"


class CaptionEndpoint(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {})
        elif self.path == "/v1/models":
            self.reply(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            parts = request["messages"][0]["content"]
            has_jpeg = any(part.get("image_url", {}).get("url", "").startswith("data:image/jpeg;base64,/9j/") for part in parts)
            has_text = any(part.get("text") for part in parts)
            valid = request.get("model") == MODEL and has_jpeg and has_text
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            self.reply(400, {"error": "Expected the advertised model, a JPEG image, and a caption prompt."})
            return
        self.reply(200, {
            "id": "caption-client-check",
            "object": "chat.completion",
            "created": 1,
            "model": MODEL,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "The caption fixture received the robot image."
            }}],
        })
        self.server.caption_received = True


def main():
    with HTTPServer(("127.0.0.1", 0), CaptionEndpoint) as server:
        server.caption_received = False
        server.timeout = 1
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        deadline = time.monotonic() + 600
        while not server.caption_received and time.monotonic() < deadline:
            server.handle_request()
        if not server.caption_received:
            raise SystemExit("Timed out waiting for a valid caption request.")


if __name__ == "__main__":
    main()
