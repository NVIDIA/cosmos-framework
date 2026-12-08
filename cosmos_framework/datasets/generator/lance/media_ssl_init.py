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

"""Serialize first-use OpenSSL initialization for concurrent media clients."""

from __future__ import annotations

import os
import ssl
import threading
from collections.abc import Callable
from typing import Any, TypeVar

from botocore.awsrequest import AWSHTTPSConnection, AWSHTTPSConnectionPool
from botocore.httpsession import create_urllib3_context, get_cert_path

# A 512-node core dump showed two ordered-prefetch threads concurrently parsing
# botocore's CA bundle in OpenSSL. Prime the exact bundle after fork, then let
# every client serialize only its first completed request.
# Managed downloads can load CA certificates on transfer threads while the
# calling thread holds the first-request lock. Keep the CA lock independent.
_SSL_INIT_LOCK = threading.RLock()
_CA_LOAD_LOCK = threading.Lock()
_SSL_PREWARM_PID: int | None = None
_ResultT = TypeVar("_ResultT")


class _MediaHTTPSConnection(AWSHTTPSConnection):
    def connect(self) -> None:
        # Botocore normally shares a context across the pool. Give each handshake
        # its own botocore context so urllib3 can configure verification and ALPN
        # independently, including when a pooled connection reconnects.
        context = create_urllib3_context()
        load_ca = context.load_verify_locations

        def load_verify_locations(*args: Any, **kwargs: Any) -> None:
            with _CA_LOAD_LOCK:
                load_ca(*args, **kwargs)

        context.load_verify_locations = load_verify_locations
        self.ssl_context = context
        try:
            super().connect()
        finally:
            # Drop the closure and its bound method as soon as setup finishes.
            del context.load_verify_locations


class _MediaHTTPSConnectionPool(AWSHTTPSConnectionPool):
    ConnectionCls = _MediaHTTPSConnection


def guard_media_https_connections(client: Any) -> None:
    """Install before the first request. Botocore shares this per-session pool map with its proxy managers."""
    client._endpoint.http_session._pool_classes_by_scheme["https"] = _MediaHTTPSConnectionPool


class _SerializedFirstRequest:
    """Serialize a media client's first completed request, then allow concurrency."""

    def __init__(self) -> None:
        self._completed = False

    def run(self, operation: Callable[[], _ResultT]) -> _ResultT:
        if self._completed:
            return operation()
        with _SSL_INIT_LOCK:
            if not self._completed:
                result = operation()
                self._completed = True
                return result
        return operation()


def _run_serialized_ssl_init(operation: Callable[[], _ResultT]) -> _ResultT:
    """Run storage-client initialization without overlapping OpenSSL setup."""
    with _SSL_INIT_LOCK:
        return operation()


def _prewarm_botocore_ssl_cert_store() -> None:
    """Load botocore's CA bundle once after fork, before media-prefetch threads start."""
    global _SSL_PREWARM_PID
    current_pid = os.getpid()
    if _SSL_PREWARM_PID == current_pid:
        return
    with _SSL_INIT_LOCK:
        if _SSL_PREWARM_PID != current_pid:
            with _CA_LOAD_LOCK:
                ssl.create_default_context(cafile=get_cert_path(True))
            _SSL_PREWARM_PID = current_pid
