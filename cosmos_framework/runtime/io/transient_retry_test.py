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

import random
from types import SimpleNamespace
from unittest import mock

import pytest
from botocore.exceptions import ClientError
from urllib3.exceptions import SSLError as URLLib3SSLError

from cosmos_framework.runtime.io.transient_retry import (
    FOLDER_RACE_MAX_ATTEMPTS,
    GCS_THROTTLE_MAX_ATTEMPTS,
    is_retryable_exception,
    retry_on_gcs_transient_response,
    retry_on_transient_error,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_is_retryable_exception_direct():
    # A transient transport error is retryable.
    assert is_retryable_exception(URLLib3SSLError("ssl handshake failed"))
    assert is_retryable_exception(IOError("connection reset"))
    # A logical/programming error is not.
    assert not is_retryable_exception(ValueError("bad value"))
    assert not is_retryable_exception(KeyError("missing"))


@pytest.mark.L0
@pytest.mark.CPU
def test_is_retryable_exception_walks_cause_chain():
    # An opaque wrapper that re-raises `from` a transient error is still retryable.
    try:
        try:
            raise URLLib3SSLError("ssl handshake failed")
        except URLLib3SSLError as inner:
            raise RuntimeError("opaque client error") from inner
    except RuntimeError as wrapped:
        assert is_retryable_exception(wrapped)

    # ...and via the implicit __context__ chain (raise during handling).
    try:
        try:
            raise URLLib3SSLError("ssl handshake failed")
        except URLLib3SSLError:
            raise RuntimeError("opaque client error")
    except RuntimeError as wrapped:
        assert is_retryable_exception(wrapped)


@pytest.mark.L0
@pytest.mark.CPU
def test_retry_returns_on_success_without_retrying():
    func = mock.Mock(return_value="ok")
    with mock.patch("cosmos_framework.runtime.io.transient_retry.time.sleep") as sleep:
        result = retry_on_transient_error(func, operation="op")
    assert result == "ok"
    assert func.call_count == 1
    sleep.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_retry_then_success():
    # Fail twice with a transient error, then succeed.
    func = mock.Mock(
        side_effect=[
            URLLib3SSLError("ssl"),
            URLLib3SSLError("ssl"),
            "ok",
        ]
    )
    with mock.patch("cosmos_framework.runtime.io.transient_retry.time.sleep") as sleep:
        result = retry_on_transient_error(func, operation="op", max_retries=5, base_delay=0.5)
    assert result == "ok"
    assert func.call_count == 3
    # Exponential backoff between the two failures: 0.5 * 2**0, then 0.5 * 2**1.
    assert [c.args[0] for c in sleep.call_args_list] == [0.5, 1.0]


@pytest.mark.L0
@pytest.mark.CPU
def test_non_retryable_reraised_immediately():
    func = mock.Mock(side_effect=ValueError("logical error"))
    with mock.patch("cosmos_framework.runtime.io.transient_retry.time.sleep") as sleep:
        with pytest.raises(ValueError, match="logical error"):
            retry_on_transient_error(func, operation="op", max_retries=5)
    # No retry for a non-transient error.
    assert func.call_count == 1
    sleep.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
def test_retry_exhausted_reraises_last_exception():
    func = mock.Mock(side_effect=URLLib3SSLError("persistent ssl failure"))
    with mock.patch("cosmos_framework.runtime.io.transient_retry.time.sleep") as sleep:
        with pytest.raises(URLLib3SSLError, match="persistent ssl failure"):
            retry_on_transient_error(func, operation="op", max_retries=3, base_delay=0.5)
    assert func.call_count == 3
    # Slept before attempts 2 and 3, but not after the final failure.
    assert [c.args[0] for c in sleep.call_args_list] == [0.5, 1.0]


@pytest.mark.L0
@pytest.mark.CPU
def test_is_retryable_exception_matches_gcs_429():
    err_429 = ClientError(
        {"Error": {"Code": "429", "Message": "rate limited"}, "ResponseMetadata": {"HTTPStatusCode": 429}},
        "PutObject",
    )
    err_404 = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "missing"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
        "GetObject",
    )
    assert is_retryable_exception(err_429)
    assert not is_retryable_exception(err_404)
    try:
        raise RuntimeError("wrapped") from err_429
    except RuntimeError as wrapped:
        assert is_retryable_exception(wrapped)


@pytest.mark.L0
@pytest.mark.CPU
def test_retry_on_gcs_transient_response_handles_429_and_409():
    resp_429 = (SimpleNamespace(status_code=429), {"Error": {"Code": "429"}})
    rng_state = random.getstate()
    delay_1 = retry_on_gcs_transient_response(response=resp_429, attempts=1)
    delay_2 = retry_on_gcs_transient_response(response=resp_429, attempts=2)
    delay_mid = retry_on_gcs_transient_response(response=resp_429, attempts=FOLDER_RACE_MAX_ATTEMPTS)
    delay_cap = retry_on_gcs_transient_response(response=resp_429, attempts=GCS_THROTTLE_MAX_ATTEMPTS - 1)
    assert random.getstate() == rng_state
    assert delay_1 is not None and 0.0 <= delay_1 <= 2.0
    assert delay_2 is not None and 0.0 <= delay_2 <= 4.0
    assert delay_mid is not None and 0.0 <= delay_mid <= 60.0
    assert delay_cap is not None and 0.0 <= delay_cap <= 60.0
    assert retry_on_gcs_transient_response(response=resp_429, attempts=GCS_THROTTLE_MAX_ATTEMPTS) is None

    resp_409 = (SimpleNamespace(status_code=409), {"Error": {"Code": "FolderAlreadyExists"}})
    assert retry_on_gcs_transient_response(response=resp_409, attempts=1) == 0.5
    assert retry_on_gcs_transient_response(response=resp_409, attempts=2) == 1.0
    assert retry_on_gcs_transient_response(response=resp_409, attempts=FOLDER_RACE_MAX_ATTEMPTS) is None

    resp_403 = (SimpleNamespace(status_code=403), {"Error": {"Code": "AccessDenied"}})
    assert retry_on_gcs_transient_response(response=resp_403, attempts=1) is None
