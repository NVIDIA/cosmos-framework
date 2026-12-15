# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
"""Dynamo HTTP frontend with Cosmos streaming routes.

Dynamo's Rust frontend does not accept POST/DELETE route extensions. Run its
HTTP listener on loopback and share its DistributedRuntime with the session
adapter. Ordinary requests continue through the upstream frontend unchanged.
"""

import argparse
import asyncio
import logging
import os
import socket
import sys

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from .bridge import (
    SessionBridge,
    attach_proxy_routes,
    endpoint_path,
    error,
    get_request_timeout,
)

logger = logging.getLogger(__name__)

HOP_HEADERS = {
    b"connection",
    b"keep-alive",
    b"proxy-authenticate",
    b"proxy-authorization",
    b"te",
    b"trailer",
    b"transfer-encoding",
    b"upgrade",
}


def proxy_headers(headers):
    connection = {
        part.strip().lower()
        for key, value in headers
        if key.lower() == b"connection"
        for part in value.split(b",")
    }
    return [
        (key, value)
        for key, value in headers
        if key.lower() not in HOP_HEADERS | connection
    ]


def make_app(client, upstream_url, http, *, request_timeout=None):
    # Preserve upstream documentation and OpenAPI routes as well as inference.
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    attach_proxy_routes(
        app, SessionBridge(client, timeout=request_timeout).forward
    )

    async def proxy(request: Request):
        url = httpx.URL(upstream_url).copy_with(
            raw_path=request.scope.get("raw_path", request.url.path.encode())
            + (
                b"?" + request.scope["query_string"]
                if request.scope["query_string"]
                else b""
            )
        )
        headers = [
            (key, value)
            for key, value in proxy_headers(request.headers.raw)
            if key.lower() != b"host"
        ]
        try:
            response = await http.send(
                http.build_request(
                    request.method, url, headers=headers, content=request.stream()
                ),
                stream=True,
            )
        except httpx.HTTPError:
            return error("Dynamo frontend is unavailable", 503)

        async def body():
            try:
                async for chunk in response.aiter_raw():
                    yield chunk
            finally:
                await response.aclose()

        result = StreamingResponse(
            body(),
            status_code=response.status_code,
            background=BackgroundTask(response.aclose),
        )
        result.raw_headers = proxy_headers(response.headers.raw)
        return result

    app.add_api_route(
        "/{path:path}",
        proxy,
        methods=["GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS"],
    )
    return app


async def serve(
    runtime,
    upstream_run,
    args,
    kwargs,
    *,
    host,
    port,
    internal_port,
    endpoint,
    tls_cert=None,
    tls_key=None,
):
    import uvicorn

    client = await runtime.endpoint(endpoint).client()
    request_timeout = get_request_timeout()
    proxy_timeout = httpx.Timeout(
        None,
        connect=min(5.0, request_timeout),
        write=request_timeout,
        pool=min(5.0, request_timeout),
    )
    async with httpx.AsyncClient(timeout=proxy_timeout) as http:
        app = make_app(
            client,
            f"http://127.0.0.1:{internal_port}",
            http,
            request_timeout=request_timeout,
        )
        logger.info(
            "[Dynamo streaming] Frontend HTTP adapter attached: listen=%s:%d "
            "endpoint=%s; new sessions use round-robin or explicit worker hints, "
            "frames and deletion route to the session owner",
            host,
            port,
            endpoint,
        )
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host=host,
                port=port,
                log_level="info",
                ssl_certfile=tls_cert,
                ssl_keyfile=tls_key,
            )
        )
        tasks = [
            asyncio.ensure_future(upstream_run(runtime, *args, **kwargs)),
            asyncio.create_task(server.serve()),
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                await task
        finally:
            server.should_exit = True
            runtime.shutdown()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def main():
    import dynamo.frontend.main as upstream

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--http-host", default=os.environ.get("DYN_HTTP_HOST", "0.0.0.0")
    )
    parser.add_argument(
        "--http-port", type=int, default=os.environ.get("DYN_HTTP_PORT", "8000")
    )
    parser.add_argument("--streaming-endpoint", default=endpoint_path())
    parser.add_argument("--tls-cert-path", default=os.environ.get("DYN_TLS_CERT_PATH"))
    parser.add_argument("--tls-key-path", default=os.environ.get("DYN_TLS_KEY_PATH"))
    config, remaining = parser.parse_known_args()
    if bool(config.tls_cert_path) != bool(config.tls_key_path):
        parser.error("--tls-cert-path and --tls-key-path must be provided together")
    # TLS terminates on the public adapter; the upstream listener is loopback.
    os.environ.pop("DYN_TLS_CERT_PATH", None)
    os.environ.pop("DYN_TLS_KEY_PATH", None)
    # Let the OS select a free private port, avoiding collisions with worker
    # API, frontend and Dynamo system ports in host-network deployments.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        internal_port = sock.getsockname()[1]
    original_run = upstream.run_input

    async def run_input(runtime, *args, **kwargs):
        return await serve(
            runtime,
            original_run,
            args,
            kwargs,
            host=config.http_host,
            port=config.http_port,
            internal_port=internal_port,
            endpoint=config.streaming_endpoint,
            tls_cert=config.tls_cert_path,
            tls_key=config.tls_key_path,
        )

    upstream.run_input = run_input
    sys.argv = [
        sys.argv[0],
        *remaining,
        "--http-host",
        "127.0.0.1",
        "--http-port",
        str(internal_port),
    ]
    upstream.main()


if __name__ == "__main__":
    main()
