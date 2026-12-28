# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local HTTP recorder for testing proxy transport without a model/GPU."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Recorder(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"loaded": True, "checkpoint": self.server.identity, "ready": True}).encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length", 0)))
        self.server.requests.append((self.path, self.headers.get("authorization"), body))
        if self.headers.get("authorization") != "Bearer " + self.server.token:
            self.send_response(401)
            self.end_headers()
            return
        self.send_response(self.server.response_status)
        self.send_header("Content-Type", self.headers.get("content-type", "application/octet-stream"))
        self.send_header("Set-Cookie", "backend-private=value")
        self.end_headers()
        self.wfile.write(body)


def server(port=0, token="backend-secret", identity="checkpoint"):
    instance = ThreadingHTTPServer(("127.0.0.1", port), Recorder)
    instance.token, instance.identity = token, identity
    instance.requests, instance.response_status = [], 200
    return instance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--token", required=True)
    args = parser.parse_args()
    server(args.port, Path(args.token).read_text().strip()).serve_forever()
