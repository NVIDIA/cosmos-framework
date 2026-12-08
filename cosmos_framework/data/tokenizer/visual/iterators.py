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

"""Tokenizer-local WebDataset iterator helpers."""

from __future__ import annotations

import io
import os
import random
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from itertools import zip_longest
from typing import IO, Any, BinaryIO, Protocol
from urllib.parse import urlparse

import pandas as pd
import webdataset.gopen as gopen_webdata
from botocore.exceptions import ClientError
from multistorageclient.types import PreconditionFailedError
from multistorageclient.utils import split_path
from webdataset.handlers import reraise_exception
from webdataset.tariterators import tar_file_iterator

from cosmos_framework.data.tokenizer.visual.error_handlers import (
    PairedTarMemberCountMismatchError,
    PairedTarMemberKeyMismatchError,
    is_verified_fully_unaligned_paired_tar_shard,
    verified_paired_tar_member_key_alignment_skips,
)
from cosmos_framework.data.tokenizer.visual.object_identity import (
    OBJECT_IDENTITY_MANIFEST_ROOT_ENV,
    FinalizedObjectIdentityError,
    get_configured_object_identity_manifest,
)
from cosmos_framework.data.tokenizer.visual.object_identity import (
    ObjectIdentity as _ObjectIdentity,
)
from cosmos_framework.data.webdataset.schema import TarSample
from cosmos_framework.runtime.io.backends import BaseStorageBackend
from cosmos_framework.runtime.io.backends.msc_backend import MSCBackend
from cosmos_framework.runtime.io.stream import RETRYABLE_EXCEPTIONS, RetryingStream
from cosmos_framework.runtime.logging import log

_NUM_OBJECT_STORE_READ_ATTEMPTS = 10
_OBJECT_STORE_RETRY_JITTER = random.SystemRandom()
_WRAPPED_RETRYABLE_RUNTIME_ERROR_MARKERS = (
    "error type: SSLError",
    "DECRYPTION_FAILED_OR_BAD_RECORD_MAC",
)
_INVALID_RANGE_ERROR_CODES = frozenset({"416", "InvalidRange", "RequestedRangeNotSatisfiable"})


class _ConditionalRangeReader(Protocol):
    """Backend-specific conditional object read interface."""

    def get_identity(self, filepath: str | os.PathLike[str]) -> _ObjectIdentity:
        """Return the current strict object identity."""
        ...

    def get(
        self,
        filepath: str | os.PathLike[str],
        *,
        offset: int | None,
        size: int | None,
        identity: _ObjectIdentity,
    ) -> bytes:
        """Read bytes only if the current object ETag still matches."""
        ...


class _MSCConditionalRangeReader:
    """Pin MSC S3/GCS-S3 reads to one ETag with conditional GET."""

    def __init__(self, backend: MSCBackend) -> None:
        self.backend = backend
        storage_client = getattr(backend, "_storage_client", None)
        translate_filepath = getattr(backend, "_translate_filepath", None)
        delegate = getattr(storage_client, "_delegate", None)
        provider = getattr(delegate, "_storage_provider", None)
        s3_client = getattr(provider, "_s3_client", None)
        prepend_base_path = getattr(provider, "_prepend_base_path", None)
        translate_errors = getattr(provider, "_translate_errors", None)
        if (
            storage_client is None
            or provider is None
            or s3_client is None
            or not callable(translate_filepath)
            or not callable(prepend_base_path)
            or not callable(translate_errors)
        ):
            raise RuntimeError("Tokenizer streaming requires the pinned MSC S3-compatible conditional-range interface.")
        self.storage_client = storage_client
        self.s3_client = s3_client
        self._translate_filepath: Callable[[str | os.PathLike[str]], str] = translate_filepath
        self._prepend_base_path: Callable[[str], str] = prepend_base_path
        self._translate_errors: Callable[..., Any] = translate_errors
        self.object_identity_manifest = get_configured_object_identity_manifest()

    def _translated_path(self, filepath: str | os.PathLike[str]) -> str:
        """Resolve easy_io and provider path mappings before direct conditional GET."""
        translated = self._translate_filepath(filepath)
        return self._prepend_base_path(translated)

    def _probe_identity(
        self,
        *,
        bucket: str,
        key: str,
        expected_identity: _ObjectIdentity | None = None,
    ) -> _ObjectIdentity:
        """Read one byte and return the exact generation represented by it."""
        request: dict[str, Any] = {"Bucket": bucket, "Key": key, "Range": "bytes=0-0"}
        if expected_identity is not None:
            if expected_identity.version_id is None:
                raise RuntimeError("Object identity validation requires a non-empty version_id.")
            request["IfMatch"] = expected_identity.etag
            request["VersionId"] = expected_identity.version_id

        def probe_object() -> dict[str, Any]:
            """Read one byte through MSC's provider-specific error translation."""
            return self.s3_client.get_object(**request)

        response = self._translate_errors(
            probe_object,
            operation="GET",
            bucket=bucket,
            key=key,
        )
        headers = response.get("ResponseMetadata", {}).get("HTTPHeaders", {})
        content_range = response.get("ContentRange") or headers.get("content-range")
        stored_content_length = headers.get("x-goog-stored-content-length")
        if content_range is not None and (
            not isinstance(content_range, str) or not content_range.startswith("bytes 0-0/")
        ):
            raise RuntimeError(f"Object identity probe returned an invalid Content-Range: {content_range!r}.")
        content_length_text = content_range.removeprefix("bytes 0-0/") if content_range is not None else None
        if content_length_text is not None and not content_length_text.isdigit():
            raise RuntimeError(f"Object identity probe returned an invalid Content-Range: {content_range!r}.")
        if stored_content_length is not None and (
            not isinstance(stored_content_length, str) or not stored_content_length.isdigit()
        ):
            raise RuntimeError(
                f"Object identity probe returned an invalid x-goog-stored-content-length: {stored_content_length!r}."
            )
        if content_length_text is None and stored_content_length is None:
            raise RuntimeError("Object identity probe returned no authoritative total content length.")
        if (
            content_length_text is not None
            and stored_content_length is not None
            and content_length_text != stored_content_length
        ):
            raise RuntimeError("Object identity probe returned conflicting total content lengths.")
        content_length = int(content_length_text or stored_content_length)
        if content_length < 1:
            raise RuntimeError(f"Object identity probe returned a nonpositive content length: {content_length}.")
        body = response.get("Body")
        if body is None or not callable(getattr(body, "read", None)):
            raise RuntimeError("Object identity probe returned no readable response body.")
        try:
            probe_payload = body.read()
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()
        if not isinstance(probe_payload, bytes):
            raise RuntimeError(f"Object identity probe returned non-byte payload {type(probe_payload).__name__}.")
        if len(probe_payload) != 1:
            raise RuntimeError(f"Object identity probe returned {len(probe_payload)} bytes instead of one.")
        identity = _ObjectIdentity(
            content_length=content_length,
            etag=response.get("ETag"),
            version_id=response.get("VersionId") or headers.get("x-goog-generation"),
        )
        if expected_identity is not None and identity != expected_identity:
            raise RuntimeError("Version-addressed object identity probe returned different metadata.")
        return identity

    def get_identity(self, filepath: str | os.PathLike[str]) -> _ObjectIdentity:
        """Return a shared version pinned after version-addressed validation."""
        translated = self._translated_path(filepath)
        if self.object_identity_manifest is None:
            backend_path = self._translate_filepath(filepath)
            metadata = self.storage_client.info(path=backend_path, strict=True)
            return _ObjectIdentity(content_length=metadata.content_length, etag=metadata.etag)
        pinned_identity = self.object_identity_manifest.get(translated)
        if pinned_identity is not None:
            return pinned_identity
        if self.object_identity_manifest.is_finalized():
            raise FinalizedObjectIdentityError(
                "Finalized object identity manifest has no entry for the requested object path; "
                "refusing to resolve a new generation."
            )

        bucket, key = split_path(translated)
        for attempt in range(_NUM_OBJECT_STORE_READ_ATTEMPTS):
            try:
                candidate = self._probe_identity(bucket=bucket, key=key)
                self._probe_identity(bucket=bucket, key=key, expected_identity=candidate)
            except RETRYABLE_EXCEPTIONS + (PreconditionFailedError,) as error:
                if attempt == _NUM_OBJECT_STORE_READ_ATTEMPTS - 1:
                    raise
                log.warning(
                    "Object identity discovery returned a generation that could not be validated; "
                    f"retrying discovery ({attempt + 1}/{_NUM_OBJECT_STORE_READ_ATTEMPTS}): {type(error).__name__}.",
                    rank0_only=False,
                )
                _sleep_before_object_store_retry(attempt)
                continue
            except RuntimeError as error:
                if not _is_wrapped_retryable_runtime_error(error):
                    raise
                if attempt == _NUM_OBJECT_STORE_READ_ATTEMPTS - 1:
                    raise IOError("Unable to validate object identity after repeated transport failures.") from error
                _sleep_before_object_store_retry(attempt)
                continue
            return self.object_identity_manifest.pin(translated, candidate)
        raise AssertionError("Object identity validation retry loop exited unexpectedly.")

    def get(
        self,
        filepath: str | os.PathLike[str],
        *,
        offset: int | None,
        size: int | None,
        identity: _ObjectIdentity,
    ) -> bytes:
        """Issue one ETag-pinned full or ranged S3 request."""
        bucket, key = split_path(self._translated_path(filepath))
        request: dict[str, Any] = {"Bucket": bucket, "Key": key, "IfMatch": identity.etag}
        if self.object_identity_manifest is not None:
            if identity.version_id is None:
                raise RuntimeError("Shared pinned object identity requires a non-empty version_id.")
            request["VersionId"] = identity.version_id
        if offset is not None or size is not None:
            read_offset = offset or 0
            request["Range"] = (
                f"bytes={read_offset}-" if size is None else f"bytes={read_offset}-{read_offset + size - 1}"
            )

        def read_object() -> bytes:
            """Execute the conditional request and consume its response body."""
            response = self.s3_client.get_object(**request)
            body = response.get("Body")
            if body is None or not callable(getattr(body, "read", None)):
                raise RuntimeError("Conditional object-store GET returned no readable response body.")
            try:
                return body.read()
            finally:
                close = getattr(body, "close", None)
                if callable(close):
                    close()

        try:
            return self._translate_errors(
                read_object,
                operation="GET",
                bucket=bucket,
                key=key,
            )
        except PreconditionFailedError as error:
            raise RuntimeError("Object ETag changed during a version-pinned object-store read.") from error


def _build_conditional_range_reader(easy_io_backend: BaseStorageBackend) -> _ConditionalRangeReader | None:
    """Return strict ETag pinning for the production MSC backend."""
    if isinstance(easy_io_backend, MSCBackend):
        return _MSCConditionalRangeReader(easy_io_backend)
    return None


def _is_wrapped_retryable_runtime_error(error: RuntimeError) -> bool:
    """Return whether MSC wrapped a transient object-store read failure in RuntimeError."""
    error_text = str(error)
    return any(marker in error_text for marker in _WRAPPED_RETRYABLE_RUNTIME_ERROR_MARKERS)


def _find_invalid_range_client_error(error: BaseException) -> ClientError | None:
    """Return a chained object-store invalid-range error, if present."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ClientError):
            response = current.response
            status_code = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            error_code = str(response.get("Error", {}).get("Code", ""))
            if status_code == 416 or error_code in _INVALID_RANGE_ERROR_CODES:
                return current
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return None


class _RetryableRuntimeErrorBackend:
    """Convert safe tokenizer-local object-store failures into retryable stream errors."""

    def __init__(self, easy_io_backend: BaseStorageBackend) -> None:
        self.easy_io_backend = easy_io_backend
        self._object_identities: dict[str, _ObjectIdentity] = {}
        self._conditional_range_reader = _build_conditional_range_reader(easy_io_backend)
        if os.environ.get(OBJECT_IDENTITY_MANIFEST_ROOT_ENV) is not None and self._conditional_range_reader is None:
            raise RuntimeError("Persistent object identity manifests require the production MSC backend.")

    def __getattr__(self, name: str) -> Any:
        return getattr(self.easy_io_backend, name)

    def _require_unchanged_object_identity(
        self,
        *,
        filepath: str | os.PathLike[str],
        cached_identity: _ObjectIdentity | None,
        failure_context: str,
    ) -> None:
        """Fail closed when an operational read error coincides with object drift."""
        if cached_identity is None:
            raise RuntimeError(f"Refusing to retry {failure_context} before validating object identity.")
        try:
            if self._conditional_range_reader is None:
                current_identity = _ObjectIdentity(
                    content_length=self.easy_io_backend.size(filepath=filepath),
                    etag="size-only-fallback",
                )
            else:
                current_identity = self._conditional_range_reader.get_identity(filepath)
        except RETRYABLE_EXCEPTIONS as size_error:
            raise IOError(f"Unable to revalidate object identity after {failure_context}.") from size_error
        except RuntimeError as size_error:
            if _is_wrapped_retryable_runtime_error(size_error):
                raise IOError(f"Unable to revalidate object identity after {failure_context}.") from size_error
            raise
        if current_identity != cached_identity:
            raise RuntimeError(
                "Object identity changed during an object-store read; refusing to continue: "
                f"cached_size={cached_identity.content_length}, current_size={current_identity.content_length}, "
                f"etag_changed={cached_identity.etag != current_identity.etag}."
            )

    def size(self, filepath: str | os.PathLike[str]) -> int:
        try:
            if self._conditional_range_reader is None:
                identity = _ObjectIdentity(
                    content_length=self.easy_io_backend.size(filepath=filepath),
                    etag="size-only-fallback",
                )
            else:
                identity = self._conditional_range_reader.get_identity(filepath)
            self._object_identities[os.fspath(filepath)] = identity
            return identity.content_length
        except RuntimeError as error:
            if _is_wrapped_retryable_runtime_error(error):
                raise IOError(str(error)) from error
            raise

    def get(
        self,
        filepath: str | os.PathLike[str],
        offset: int | None = None,
        size: int | None = None,
    ) -> bytes:
        filepath_key = os.fspath(filepath)
        cached_identity = self._object_identities.get(filepath_key)
        cached_size = None if cached_identity is None else cached_identity.content_length
        expected_size = size
        if expected_size is None and offset is not None and cached_size is not None:
            expected_size = cached_size - offset
        elif expected_size is None and offset is None:
            expected_size = cached_size
        if expected_size is not None and expected_size < 1:
            raise IOError(f"Invalid positive object-store read length {expected_size} for offset {offset!r}.")
        try:
            if self._conditional_range_reader is None:
                if cached_identity is not None:
                    # Slow compatibility fallback for non-MSC test/backends.
                    # Production MSC reads use one HEAD plus conditional GETs.
                    self._require_unchanged_object_identity(
                        filepath=filepath,
                        cached_identity=cached_identity,
                        failure_context="a fallback object-store read",
                    )
                if offset is None and size is None:
                    payload = self.easy_io_backend.get(filepath=filepath)
                else:
                    payload = self.easy_io_backend.get(filepath=filepath, offset=offset, size=size)
            else:
                if cached_identity is None:
                    raise RuntimeError("Version-pinned object-store read started before capturing object identity.")
                payload = self._conditional_range_reader.get(
                    filepath,
                    offset=offset,
                    size=size,
                    identity=cached_identity,
                )
            # RetryingStream calls this backend only for a positive read. Treat
            # an unexpected empty success as a retryable premature EOF.
            if payload == b"":
                if cached_identity is not None:
                    self._require_unchanged_object_identity(
                        filepath=filepath,
                        cached_identity=cached_identity,
                        failure_context="an unexpected empty response",
                    )
                raise IOError("Premature end of object-store stream detected.")
            if expected_size is not None and len(payload) != expected_size:
                if cached_identity is not None:
                    self._require_unchanged_object_identity(
                        filepath=filepath,
                        cached_identity=cached_identity,
                        failure_context="an unexpected byte-count response",
                    )
                raise IOError(
                    "Object-store read returned an unexpected byte count: "
                    f"expected={expected_size}, actual={len(payload)}."
                )
            return payload
        except (ClientError, RuntimeError) as error:
            if isinstance(error, RuntimeError) and _is_wrapped_retryable_runtime_error(error):
                raise IOError(str(error)) from error
            if _find_invalid_range_client_error(error) is None:
                raise
            self._require_unchanged_object_identity(
                filepath=filepath,
                cached_identity=cached_identity,
                failure_context="an invalid-range response",
            )
            raise IOError("Object-store range was rejected despite an unchanged object identity.") from error


def _sleep_before_object_store_retry(attempt: int) -> None:
    """Sleep with isolated bounded backoff before retrying one object-store read."""
    retry_interval = _object_store_retry_interval(attempt)
    log.info(f"Retrying object-store read after {retry_interval}s", rank0_only=False)
    time.sleep(retry_interval)


def _object_store_retry_interval(attempt: int) -> float:
    """Return retry jitter without consuming the worker's training-data RNG."""
    return min(0.1 * 2**attempt + _OBJECT_STORE_RETRY_JITTER.uniform(0, 1), 30)


def _get_easy_io_with_retry(easy_io_backend: BaseStorageBackend, filepath: str, max_attempts: int = 10) -> bytes:
    """Read one object-store payload with tokenizer-local wrapped-error retry."""
    for attempt in range(max_attempts):
        try:
            return easy_io_backend.get(filepath=filepath)
        except RETRYABLE_EXCEPTIONS as error:
            log.info(
                f"Got an exception while downloading data {filepath}: attempt={attempt + 1} - {error}. {type(error)}",
                rank0_only=False,
            )
            if attempt < max_attempts - 1:
                _sleep_before_object_store_retry(attempt)
        except RuntimeError as error:
            if not _is_wrapped_retryable_runtime_error(error):
                raise
            log.info(
                f"Got a wrapped retryable exception while downloading data {filepath}: attempt={attempt + 1} - "
                f"{error}. {type(error)}",
                rank0_only=False,
            )
            if attempt < max_attempts - 1:
                _sleep_before_object_store_retry(attempt)
    raise ConnectionError(f"Unable to read {filepath} from object store after {max_attempts} attempts.")


def gopen(
    url: tuple[str, str] | str,
    mode: str = "rb",
    bufsize: int = 8192,
    **kwargs: Any,
) -> io.BytesIO | RetryingStream | BinaryIO | IO[Any]:
    """Open a local or object-store URL."""
    verbose = int(os.environ.get("GOPEN_VERBOSE", 0))
    if verbose:
        log.info("GOPEN", url, gopen_webdata.info, file=sys.stderr)

    assert mode in ["rb", "wb"], mode
    if url == "-":
        if mode == "rb":
            return sys.stdin.buffer
        if mode == "wb":
            return sys.stdout.buffer
        raise ValueError(f"unknown mode {mode}")

    if "object_store" in kwargs and kwargs["object_store"]:
        assert isinstance(url, tuple)
        return gopen_s3(
            url=url,
            easy_io_backends=kwargs["easy_io_backend"],
            s3_bucket_name=kwargs["s3_bucket_name"],
            streaming_download=kwargs["streaming_download"],
        )

    local_url = url[0] if isinstance(url, tuple) else url
    assert isinstance(local_url, str)
    parsed_url = urlparse(local_url)
    if parsed_url.scheme == "":
        return open(local_url, mode, buffering=int(os.environ.get("GOPEN_BUFFER", -1)))
    if parsed_url.scheme == "file":
        return open(parsed_url.path, mode, buffering=int(os.environ.get("GOPEN_BUFFER", -1)))

    handler = gopen_webdata.gopen_schemes.get(parsed_url.scheme, gopen_webdata.gopen_schemes["__default__"])
    return handler(local_url, mode, bufsize, **kwargs)  # type: ignore[no-any-return]


def gopen_s3(
    url: tuple[str, str],
    easy_io_backends: dict[str, BaseStorageBackend],
    s3_bucket_name: dict[str, str],
    streaming_download: bool = True,
) -> io.BytesIO | RetryingStream:
    """Open one object-store entry with retry."""
    attempt = 0
    url_path, dataset_id = url
    easy_io_backend = easy_io_backends[dataset_id]
    bucket = s3_bucket_name[dataset_id]

    while attempt < _NUM_OBJECT_STORE_READ_ATTEMPTS:
        try:
            if streaming_download:
                retryable_backend = _RetryableRuntimeErrorBackend(easy_io_backend)
                return RetryingStream(retryable_backend, bucket=bucket, key=url_path)
            buffer = io.BytesIO()
            buffer.write(_get_easy_io_with_retry(easy_io_backend, filepath=f"s3://{bucket}/{url_path}"))
            buffer.seek(0)
            return buffer
        except RETRYABLE_EXCEPTIONS as error:
            attempt += 1
            log.info(
                f"Got an exception while downloading data {url_path}: attempt={attempt} - {error}. {type(error)}",
                rank0_only=False,
            )
            _sleep_before_object_store_retry(attempt)

    raise ConnectionError(f"Unable to read {url} from PBSS. {attempt} attempts tried.")


def url_opener(
    data: Iterable[dict[str, Any]],
    handler: Callable[[Exception], bool] = reraise_exception,
    **kwargs: Any,
) -> Iterator[dict[str, Any]]:
    """Open all streams referenced by each TAR sample."""
    for sample in data:
        assert "url" in sample
        tar_sample = sample["url"]
        assert isinstance(tar_sample, TarSample), "URL should be of type TarSample"
        try:
            stream_list: list[io.BytesIO | RetryingStream | BinaryIO | IO[Any]] = []
            for data_key in tar_sample.keys:
                url_path_full = os.path.join(tar_sample.root, data_key, tar_sample.path)
                stream_list.append(gopen((url_path_full, tar_sample.dset_id), **kwargs))

            sample.update(stream=stream_list)
            yield sample
        except Exception as error:
            log.info(f"Got an exception while opening urls - {error}", rank0_only=False)
            if isinstance(error, FinalizedObjectIdentityError):
                raise
            error.args = error.args + (tar_sample,)
            if handler(error):
                continue
            break


def _split_tar_member_name(fname: str) -> tuple[str, str]:
    """Return the normalized sample prefix and payload suffix for one TAR member."""
    fname_splits = fname.split(".")
    if len(fname_splits) == 2:
        prefix, suffix = fname_splits
    else:
        prefix = "-".join(fname_splits[:-1])
        suffix = fname_splits[-1]
    return prefix, suffix


def process_sample(sample: dict[str, Any], url: TarSample, key_idx: int) -> dict[str, Any]:
    """Attach data-key information to one tar sample entry."""
    assert "data" in sample and "fname" in sample
    sample["__url__"] = url
    data_key = url.keys[key_idx].replace("/", "_")
    prefix, suffix = _split_tar_member_name(sample["fname"])
    sample["fname"] = f"{prefix}.{data_key}.{suffix}"
    return sample


def tar_file_expander(
    data: Iterable[dict[str, Any]],
    handler: Callable[[Exception], bool] = reraise_exception,
    select_files: Callable[[str], bool] | None = None,
    rename_files: Callable[[str], str] | None = None,
    easy_io_backend: dict[str, BaseStorageBackend] | None = None,
    s3_bucket_name: dict[str, str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Expand multi-stream tar samples into per-key sample records."""
    for source in data:
        tar_sample = source["url"]
        try:
            stream_list = source["stream"]
            # With paired TARs (for example, VQA ``texts`` + ``media``), a
            # member-level skip can advance only one stream and silently pair
            # unrelated rows. Escalate to the source boundary instead.
            inner_handler = reraise_exception if len(stream_list) > 1 else handler
            tar_iterators = [
                tar_file_iterator(
                    stream,
                    handler=inner_handler,
                    select_files=select_files,
                    rename_files=rename_files,
                )
                for stream in stream_list
            ]

            if tar_sample.sample_keys_full_list is None:
                missing_sample = object()
                matched_member_count = 0
                for grouped_samples in zip_longest(*tar_iterators, fillvalue=missing_sample):
                    if any(sample is missing_sample for sample in grouped_samples):
                        missing_stream_indices = tuple(
                            stream_index
                            for stream_index, sample in enumerate(grouped_samples)
                            if sample is missing_sample
                        )
                        next_member_prefixes = tuple(
                            None
                            if sample is missing_sample
                            else (
                                _split_tar_member_name(sample["fname"])[0]
                                if isinstance(sample, dict) and isinstance(sample.get("fname"), str)
                                else "<invalid>"
                            )
                            for sample in grouped_samples
                        )
                        raise PairedTarMemberCountMismatchError(
                            root=tar_sample.root,
                            tar_path=tar_sample.path,
                            data_keys=tuple(tar_sample.keys),
                            matched_member_count=matched_member_count,
                            missing_stream_indices=missing_stream_indices,
                            next_member_prefixes=next_member_prefixes,
                        )
                    validated_samples: list[dict[str, Any]] = []
                    for sample in grouped_samples:
                        if not isinstance(sample, dict):
                            raise TypeError("TAR iterator returned a non-dictionary sample")
                        if not isinstance(sample.get("fname"), str):
                            raise TypeError("TAR iterator returned a sample without a filename")
                        if "data" not in sample:
                            raise TypeError("TAR iterator returned a sample without payload data")
                        validated_samples.append(sample)
                    if len(validated_samples) > 1:
                        prefixes = tuple(_split_tar_member_name(sample["fname"])[0] for sample in validated_samples)
                        if any(prefix != prefixes[0] for prefix in prefixes[1:]):
                            alignment_error = PairedTarMemberKeyMismatchError(
                                root=tar_sample.root,
                                tar_path=tar_sample.path,
                                data_keys=tuple(tar_sample.keys),
                                matched_member_count=matched_member_count,
                                member_prefixes=prefixes,
                            )
                            alignment_skips = verified_paired_tar_member_key_alignment_skips(alignment_error)
                            if alignment_skips is None:
                                if not is_verified_fully_unaligned_paired_tar_shard(alignment_error):
                                    raise alignment_error
                                if not handler(alignment_error):
                                    raise alignment_error
                                break
                            if not handler(alignment_error):
                                raise alignment_error
                            if len(alignment_skips) != len(validated_samples):
                                raise ValueError("Verified paired TAR alignment skip count has the wrong arity")

                            aligned_samples: list[dict[str, Any]] = []
                            for sample, iterator, skip_count in zip(
                                validated_samples,
                                tar_iterators,
                                alignment_skips,
                                strict=True,
                            ):
                                aligned_sample = sample
                                for _ in range(skip_count):
                                    aligned_sample = next(iterator)
                                    if not isinstance(aligned_sample, dict):
                                        raise TypeError("TAR iterator returned a non-dictionary sample")
                                    if not isinstance(aligned_sample.get("fname"), str):
                                        raise TypeError("TAR iterator returned a sample without a filename")
                                    if "data" not in aligned_sample:
                                        raise TypeError("TAR iterator returned a sample without payload data")
                                aligned_samples.append(aligned_sample)

                            aligned_prefixes = tuple(
                                _split_tar_member_name(sample["fname"])[0] for sample in aligned_samples
                            )
                            if any(prefix != aligned_prefixes[0] for prefix in aligned_prefixes[1:]):
                                raise PairedTarMemberKeyMismatchError(
                                    root=tar_sample.root,
                                    tar_path=tar_sample.path,
                                    data_keys=tuple(tar_sample.keys),
                                    matched_member_count=matched_member_count,
                                    member_prefixes=aligned_prefixes,
                                )
                            validated_samples = aligned_samples
                    for key_idx, sample in enumerate(validated_samples):
                        yield process_sample(sample=sample, url=tar_sample, key_idx=key_idx)
                    matched_member_count += 1
                continue

            assert easy_io_backend is not None
            assert s3_bucket_name is not None
            easy_io_backend_cur = easy_io_backend[tar_sample.dset_id]
            bucket_cur = s3_bucket_name[tar_sample.dset_id]
            sample_keys_full_list = read_sample_keys_full_list(
                key=tar_sample.sample_keys_full_list,
                easy_io_backend=easy_io_backend_cur,
                s3_bucket_name=bucket_cur,
            )
            sample_keys_full_to_index = {element: index for index, element in enumerate(sample_keys_full_list)}
            target_index = 0
            last_index = [-1] * len(tar_iterators)
            sample_list: list[dict[str, Any]] = []

            while True:
                skip_offset = False
                for key_idx, iterator in enumerate(tar_iterators):
                    if last_index[key_idx] >= target_index:
                        continue

                    sample, current_index = run_iterator_to_index(
                        iterator=iterator,
                        target_index=target_index,
                        sample_keys_full_to_index=sample_keys_full_to_index,
                        name=f"{tar_sample.sample_keys_full_list}.{tar_sample.keys[key_idx]}",
                    )
                    if sample is None:
                        if target_index < len(sample_keys_full_to_index):
                            missing_info = (
                                f"index_path={tar_sample.sample_keys_full_list} | "
                                f"id={target_index}, sample_key={sample_keys_full_list[target_index]};"
                            )
                            log.info(
                                f"[missing keys] found in tar file: data_key={tar_sample.keys[key_idx]} | {missing_info}",
                                rank0_only=False,
                            )
                        sample_list = []
                        break

                    last_index[key_idx] = current_index
                    sample = process_sample(sample=sample, url=tar_sample, key_idx=key_idx)

                    if current_index == target_index:
                        sample_list.append(sample)
                    elif current_index > target_index:
                        missing_info = f"index_path={tar_sample.sample_keys_full_list} | "
                        for missing_idx in range(target_index, current_index):
                            missing_info += f" id={missing_idx}, sample_key={sample_keys_full_list[missing_idx]}; "
                        log.info(
                            f"[missing keys] found in tar file: data_key={tar_sample.keys[key_idx]} | {missing_info}",
                            rank0_only=False,
                        )
                        target_index = current_index
                        sample_list = [sample]
                        skip_offset = True
                        break
                    else:
                        raise ValueError(
                            "Invalid output from run_iterator_to_index. current_index should be >= target_index."
                        )

                if len(sample_list) == len(tar_iterators):
                    all_prefixes = [sample["fname"].split(".")[0] for sample in sample_list]
                    assert all(prefix == all_prefixes[0] for prefix in all_prefixes)
                    for sample in correct_order(sample_list=sample_list, expected_keys_order=tar_sample.keys):
                        yield sample
                    sample_list = []
                elif len(sample_list) > 1:
                    raise ValueError(f"Unexpected length of sample_list: {len(sample_list)}")

                if not skip_offset:
                    target_index += 1
                if target_index == len(sample_keys_full_to_index):
                    break

            for iterator in tar_iterators:
                try:
                    next(iterator)
                except StopIteration:
                    pass
        except Exception as error:
            log.info(f"Got an exception while expanding tars - {error}", rank0_only=False)
            error.args = error.args + (source.get("stream"), source.get("url"))
            if handler(error):
                continue
            break


def correct_order(sample_list: list[dict[str, Any]], expected_keys_order: list[str]) -> list[dict[str, Any]]:
    """Restore the requested key ordering after out-of-order iterator progress."""
    data_keys_per_sample = [sample["fname"].split(".")[1] for sample in sample_list]
    normalized_expected = [key.replace("/", "_") for key in expected_keys_order]
    if data_keys_per_sample == normalized_expected:
        return sample_list

    ordered_sample_list: list[dict[str, Any] | None] = [None] * len(normalized_expected)
    for data_key, sample in zip(data_keys_per_sample, sample_list):
        ordered_sample_list[normalized_expected.index(data_key)] = sample

    return [sample for sample in ordered_sample_list if sample is not None]


def load_func_parquet(buffer: io.BytesIO) -> list[str]:
    """Read parquet sample keys from one buffer."""
    data_list = pd.read_parquet(buffer).values.tolist()
    return [data[0] for data in data_list]


def _read_sample_keys_full_list(key: str, easy_io_backend: BaseStorageBackend, s3_bucket_name: str) -> list[str]:
    """Download and parse one sample-keys parquet index."""
    with io.BytesIO() as buffer:
        buffer.write(_get_easy_io_with_retry(easy_io_backend, filepath=f"s3://{s3_bucket_name}/{key}"))
        buffer.seek(0)
        sample_keys_full_list = load_func_parquet(buffer)
    return [sample_key.split(".")[0] for sample_key in sample_keys_full_list]


def read_sample_keys_full_list(
    key: str,
    easy_io_backend: BaseStorageBackend,
    s3_bucket_name: str,
    max_attempts: int = 10,
) -> list[str]:
    """Read one sample-keys parquet index with retry."""
    for attempt in range(max_attempts):
        try:
            return _read_sample_keys_full_list(
                key=key,
                easy_io_backend=easy_io_backend,
                s3_bucket_name=s3_bucket_name,
            )
        except RETRYABLE_EXCEPTIONS as error:
            retry_interval = _object_store_retry_interval(attempt)
            log.exception(
                f"Failed to read sample_keys_full_list {key}, attempt {attempt}. {error}. "
                f"Retrying after {retry_interval}s."
            )
            if attempt < max_attempts - 1:
                time.sleep(retry_interval)
    raise ConnectionError(f"Unable to read sample_keys_full_list {key} after {max_attempts} attempts.")


def run_iterator_to_index(
    iterator: Iterator[dict[str, Any]],
    target_index: int,
    sample_keys_full_to_index: dict[str, int],
    name: str = "",
) -> tuple[dict[str, Any] | None, int | None]:
    """Advance one tar iterator until it reaches or passes the target key index."""
    sample: dict[str, Any] | None = None
    current_index: int | None = None
    skip_count = 0
    while True:
        try:
            sample = next(iterator)
            sample_key = sample["fname"].split(".")[0]
            if sample_key not in sample_keys_full_to_index:
                log.info(
                    f"Skipping ({skip_count}) unexpected key {sample_key}; "
                    f"not found in the sample_keys_full_to_index {name} {sample_keys_full_to_index.keys()}"
                )
                skip_count += 1
                continue

            current_index = sample_keys_full_to_index[sample_key]
            if current_index < target_index:
                continue
            break
        except StopIteration:
            sample = None
            current_index = None
            break

    return sample, current_index
