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

"""Shared retry helpers for transient object-store / transport errors.

This module is the single source of truth for what counts as a *transient*
(retryable) error when talking to an object store, and a small synchronous
``retry_on_transient_error`` wrapper around individual operations (e.g. an
``easy_io`` ``get``/``exists`` call).

It lives under ``easy_io`` -- the lowest-level storage layer -- so any caller
(datasets, ``ObjectStore``, etc.) can depend on it without creating a reverse
dependency on the higher-level dataset code.
"""

from __future__ import annotations

import random
import time
from http.client import IncompleteRead
from typing import Any, Callable, TypeVar

from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    ResponseStreamingError,
)
from botocore.exceptions import (
    ReadTimeoutError as BotocoreReadTimeoutError,
)

try:
    from multistorageclient.types import RetryableError
except (
    ModuleNotFoundError
):  # the MSC backend is optional (see backends/__init__.py); without it nothing raises its errors

    class RetryableError(Exception):  # type: ignore[no-redef]
        """Stand-in for ``multistorageclient.types.RetryableError`` when the optional MSC client is absent."""


from urllib3.exceptions import ProtocolError as URLLib3ProtocolError
from urllib3.exceptions import ReadTimeoutError as URLLib3ReadTimeoutError
from urllib3.exceptions import SSLError as URLLib3SSLError

from cosmos_framework.runtime.logging import log

__all__ = [
    "FOLDER_RACE_MAX_ATTEMPTS",
    "GCS_THROTTLE_MAX_ATTEMPTS",
    "RETRYABLE_EXCEPTIONS",
    "is_folder_already_exists",
    "is_retryable_exception",
    "retry_on_gcs_transient_response",
    "retry_on_transient_error",
]

T = TypeVar("T")

# Exceptions that indicate a *transient* transport failure and are worth
# retrying. These are connection/timeout/SSL/protocol errors -- never logical
# errors (e.g. a missing key, bad credentials, or a programming bug).
RETRYABLE_EXCEPTIONS = (
    # built-in
    IOError,
    # http
    IncompleteRead,
    # urllib3
    URLLib3ReadTimeoutError,
    URLLib3ProtocolError,
    URLLib3SSLError,
    # AWS SDK for Python (boto)
    BotocoreReadTimeoutError,
    ConnectionClosedError,
    EndpointConnectionError,
    ResponseStreamingError,
    # NVIDIA Multi-Storage Client (MSC)
    RetryableError,
)

# Default retry policy. Tuned for transient SSL / connection resets seen on
# long-running training jobs: a handful of attempts with exponential backoff
# is enough to ride out a brief blip without masking a real outage for long.
DEFAULT_MAX_RETRIES = 5
DEFAULT_BASE_DELAY_S = 0.5


def is_retryable_exception(exc: BaseException) -> bool:
    """Return True if ``exc`` -- or any exception in its cause/context chain -- is retryable.

    Object-store clients frequently re-wrap a transient transport error (e.g. an
    ``SSLError``) inside an opaque, non-retryable exception. Walking the
    ``__cause__``/``__context__`` chain lets us still recognise it. Also matches
    GCS S3-interop HTTP 429 throttling, which botocore does not retry on its own.
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, RETRYABLE_EXCEPTIONS):
            return True
        if isinstance(exc, ClientError):
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            code = exc.response.get("Error", {}).get("Code", "")
            if status == 429 or code in _GCS_THROTTLE_CODES:
                return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


# GCS S3-interop responses that botocore's standard/adaptive retry modes do not retry on S3:
# 1. ``409 FolderAlreadyExists`` when many ranks implicitly create the same HNS parent folder during a save.
# 2. ``429`` / ``TooManyRequests`` under burst traffic.
# Streaming multipart uploads cannot be restarted from outside once the pipe is consumed, so a single
# ``needs-retry.s3`` handler lets botocore rewind and resend the rejected request/part in place.
FOLDER_RACE_MAX_ATTEMPTS = 6
GCS_THROTTLE_MAX_ATTEMPTS = 10
_THROTTLE_BASE_DELAY_S = 2.0
_THROTTLE_MAX_DELAY_S = 60.0
_RETRY_JITTER = random.SystemRandom()
_GCS_THROTTLE_CODES = frozenset({"429", "TooManyRequests"})


def is_folder_already_exists(exc: BaseException) -> bool:
    """Return True if ``exc`` -- or any exception in its cause/context chain -- is a ``FolderAlreadyExists`` rejection.

    MSC re-raises the botocore ``ClientError`` as a ``RuntimeError``, so the chain has to be walked.
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, ClientError) and exc.response.get("Error", {}).get("Code") == "FolderAlreadyExists":
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def retry_on_gcs_transient_response(
    response: Any = None,
    attempts: int = 1,
    request_dict: dict[str, Any] | None = None,
    operation: Any = None,
    **_kwargs: Any,
) -> float | None:
    """botocore ``needs-retry.s3`` handler for GCS ``409 FolderAlreadyExists`` and ``429`` throttling.

    ``attempts`` counts the attempt that just finished, from 1. Returning a delay in seconds makes botocore sleep and
    resend the request with its body rewound; returning ``None`` leaves the decision to botocore's own retry policy.
    """
    if response is None or response[0] is None:
        return None
    http_response, parsed = response
    status = http_response.status_code
    code = parsed.get("Error", {}).get("Code", "") if isinstance(parsed, dict) else ""
    is_folder_race = status == 409 and code == "FolderAlreadyExists"
    is_throttle = status == 429 or code in _GCS_THROTTLE_CODES
    if not (is_folder_race or is_throttle):
        return None
    max_attempts = GCS_THROTTLE_MAX_ATTEMPTS if is_throttle else FOLDER_RACE_MAX_ATTEMPTS
    if attempts >= max_attempts:
        return None
    delay = (
        _RETRY_JITTER.uniform(0.0, min(_THROTTLE_MAX_DELAY_S, _THROTTLE_BASE_DELAY_S * 2 ** (attempts - 1)))
        if is_throttle
        else DEFAULT_BASE_DELAY_S * 2 ** (attempts - 1)
    )
    operation_name = getattr(operation, "name", "S3 request")
    reason = f"HTTP {status} {code}".strip()
    log.warning(
        f"{operation_name} {(request_dict or {}).get('url_path', '')} rejected with {reason} "
        f"-- retry {attempts}/{max_attempts} in {delay:.1f}s",
        rank0_only=False,
    )
    return delay


def retry_on_transient_error(
    func: Callable[[], T],
    operation: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY_S,
    is_retryable: Callable[[BaseException], bool] = is_retryable_exception,
) -> T:
    """Call ``func`` and retry it on transient transport errors with exponential backoff.

    Args:
        func: Zero-argument callable performing a single object-store operation.
        operation: Human-readable label for logging (e.g. ``"load_object(foo.pt)"``).
        max_retries: Total number of attempts (must be >= 1).
        base_delay: Base delay in seconds; attempt ``i`` (0-indexed) sleeps
            ``base_delay * 2**i`` before the next try.
        is_retryable: Decides whether a raised exception is worth another attempt.

    Returns:
        Whatever ``func`` returns on the first successful attempt.

    Raises:
        The last exception if all attempts fail, or immediately if a raised
        exception is not transient (see ``is_retryable``).
    """
    assert max_retries >= 1, f"max_retries must be >= 1, got {max_retries}"

    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            # Re-raise anything that is not a transient transport error, unchanged.
            if not is_retryable(e):
                raise
            # Out of retries: re-raise the last (transient) exception.
            if attempt == max_retries - 1:
                log.warning(
                    f"[{operation}] {type(e).__name__}: {e} -- giving up after {max_retries} attempts",
                    rank0_only=False,
                )
                raise
            delay = base_delay * 2**attempt
            log.warning(
                f"[{operation}] {type(e).__name__}: {e} -- retry {attempt + 1}/{max_retries} in {delay:.1f}s",
                rank0_only=False,
            )
            time.sleep(delay)

    # Unreachable: the loop either returns or raises on the final attempt.
    raise AssertionError("retry_on_transient_error exited its loop without returning or raising")
