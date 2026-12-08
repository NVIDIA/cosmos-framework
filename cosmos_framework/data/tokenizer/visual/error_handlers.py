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

"""Tokenizer-local WebDataset decode error handlers."""

from __future__ import annotations

import tarfile

from webdataset.autodecode import DecodingError
from webdataset.handlers import reraise_exception

from cosmos_framework.runtime.io.transient_retry import is_retryable_exception
from cosmos_framework.runtime.logging import log

_IMAGE_FIELD_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".ppm",
    ".pgm",
    ".pbm",
    ".pnm",
    ".webp",
)
_KNOWN_CORRUPT_IMAGE_ERROR_PATTERNS: tuple[str, ...] = (
    "cannot identify image file",
    "unrecognized data stream contents when reading image file",
    "broken data stream when reading image file",
    "image file is truncated",
    "truncated",
)
_OBJECT_STORE_TAR_READ_MARKERS: tuple[str, ...] = (
    "retryingstream",
    "failed to get object(s)",
)
_OBJECT_STORE_OPERATIONAL_TAR_ERROR_PATTERNS: tuple[str, ...] = (
    "invalidrange",
    "requested range cannot be satisfied",
    "read size must be >= 1 or read offset must be < file size",
    "read size must be ≥ 1 or read offset must be < file size",
    "status_code: 416",
)
_KNOWN_PAIRED_TAR_TRAILING_MISMATCHES: frozenset[
    tuple[str, str, tuple[str, ...], int, tuple[int, ...], tuple[str | None, ...]]
] = frozenset(
    {
        (
            "webdataset_image_v5/llava_ov_midtrain_85m_en",
            "datacomp1b_en_w208-shard-000001.tar",
            ("image", "captions_llava_ov"),
            1_825,
            (0,),
            (None, "208_00006825"),
        ),
        (
            "webdataset_image_v5/llava_ov_midtrain_85m_en",
            "mint_en_w012-shard-000000.tar",
            ("image", "captions_llava_ov"),
            4_800,
            (0,),
            (None, "012_00004800"),
        ),
    }
)
_KNOWN_PAIRED_TAR_MEMBER_KEY_ALIGNMENT_SKIPS: dict[
    tuple[str, str, tuple[str, ...], int, tuple[str, ...]], tuple[int, ...]
] = {
    (
        "webdataset_image_v5/llava_ov_midtrain_85m_en",
        "mint_en_w016-shard-000001.tar",
        ("image", "captions_llava_ov"),
        0,
        ("016_00004019", "016_00005000"),
    ): (981, 0),
}
_KNOWN_FULLY_UNALIGNED_PAIRED_TAR_SHARDS: frozenset[tuple[str, str, tuple[str, ...], int, tuple[str, ...]]] = frozenset(
    {
        (
            "vlm-db-exports/cosmos3_video_convrow/live_whisperx",
            "00013989.tar",
            ("texts", "media"),
            0,
            (
                "live_whisperx__5bfbe8a9-4788-4ed5-aed4-083e17ac6403",
                "live_whisperx__91ef6e2c-af2b-4f64-91ed-3a8a0dd04c7a",
            ),
        ),
    }
)
_MAX_DETAILED_SKIP_LOGS: int = 20
_SKIP_LOG_INTERVAL: int = 500
_skipped_corrupt_image_decode_count: int = 0
_skipped_corrupt_image_payload_count: int = 0
_skipped_corrupt_object_store_tar_count: int = 0


class PairedTarMemberCountMismatchError(ValueError):
    """Describe one paired TAR EOF mismatch without losing its source identity."""

    root: str
    tar_path: str
    data_keys: tuple[str, ...]
    matched_member_count: int
    missing_stream_indices: tuple[int, ...]
    next_member_prefixes: tuple[str | None, ...]

    def __init__(
        self,
        *,
        root: str,
        tar_path: str,
        data_keys: tuple[str, ...],
        matched_member_count: int,
        missing_stream_indices: tuple[int, ...],
        next_member_prefixes: tuple[str | None, ...],
    ) -> None:
        super().__init__(
            "Paired TAR streams ended at different member counts: "
            f"root={root}, tar_path={tar_path}, data_keys={data_keys}, "
            f"matched_member_count={matched_member_count}, missing_stream_indices={missing_stream_indices}, "
            f"next_member_prefixes={next_member_prefixes}"
        )
        self.root = root
        self.tar_path = tar_path
        self.data_keys = data_keys
        self.matched_member_count = matched_member_count
        self.missing_stream_indices = missing_stream_indices
        self.next_member_prefixes = next_member_prefixes

    def signature(self) -> tuple[str, str, tuple[str, ...], int, tuple[int, ...], tuple[str | None, ...]]:
        """Return the immutable fields required to authorize a known trailing mismatch."""
        return (
            self.root,
            self.tar_path,
            self.data_keys,
            self.matched_member_count,
            self.missing_stream_indices,
            self.next_member_prefixes,
        )


class PairedTarMemberKeyMismatchError(ValueError):
    """Describe one paired TAR key mismatch without losing its source identity."""

    root: str
    tar_path: str
    data_keys: tuple[str, ...]
    matched_member_count: int
    member_prefixes: tuple[str, ...]

    def __init__(
        self,
        *,
        root: str,
        tar_path: str,
        data_keys: tuple[str, ...],
        matched_member_count: int,
        member_prefixes: tuple[str, ...],
    ) -> None:
        super().__init__(
            "Paired TAR streams contain misaligned member keys: "
            f"root={root}, tar_path={tar_path}, data_keys={data_keys}, "
            f"matched_member_count={matched_member_count}, member_prefixes={member_prefixes}"
        )
        self.root = root
        self.tar_path = tar_path
        self.data_keys = data_keys
        self.matched_member_count = matched_member_count
        self.member_prefixes = member_prefixes

    def signature(self) -> tuple[str, str, tuple[str, ...], int, tuple[str, ...]]:
        """Return the immutable fields required to authorize a known alignment repair."""
        return (
            self.root,
            self.tar_path,
            self.data_keys,
            self.matched_member_count,
            self.member_prefixes,
        )


def verified_paired_tar_member_key_alignment_skips(
    exn: PairedTarMemberKeyMismatchError,
) -> tuple[int, ...] | None:
    """Return verified per-stream leading-member skips for one exact malformed shard."""
    return _KNOWN_PAIRED_TAR_MEMBER_KEY_ALIGNMENT_SKIPS.get(exn.signature())


def is_verified_fully_unaligned_paired_tar_shard(exn: PairedTarMemberKeyMismatchError) -> bool:
    """Return whether an exact frozen shard contains no valid cross-stream pairs."""
    return exn.signature() in _KNOWN_FULLY_UNALIGNED_PAIRED_TAR_SHARDS


def _iter_exception_chain(exn: BaseException) -> list[BaseException]:
    """Return the exception chain from outermost to innermost."""
    chain: list[BaseException] = []
    seen_ids: set[int] = set()
    current: BaseException | None = exn
    while current is not None:
        current_id = id(current)
        if current_id in seen_ids:
            break
        seen_ids.add(current_id)
        chain.append(current)
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__context__ is not None:
            current = current.__context__
        else:
            current = None
    return chain


def _is_image_field(field_name: str | None) -> bool:
    """Return whether a decoded field name corresponds to an image payload."""
    if not field_name:
        return False
    return field_name.lower().endswith(_IMAGE_FIELD_EXTENSIONS)


def _is_known_corrupt_image_decoding_error(exn: Exception) -> bool:
    """Return whether an exception matches a known corrupt-image decode failure."""
    if not isinstance(exn, DecodingError):
        return False
    field_name = getattr(exn, "k", None)
    if not _is_image_field(field_name):
        return False
    return _has_known_corrupt_image_error_pattern(exn)


def _has_known_corrupt_image_error_pattern(exn: BaseException) -> bool:
    """Return whether an exception chain contains a known corrupt-image message."""
    exception_messages = " | ".join(str(err).lower() for err in _iter_exception_chain(exn))
    return any(pattern in exception_messages for pattern in _KNOWN_CORRUPT_IMAGE_ERROR_PATTERNS)


def _is_known_corrupt_object_store_tar_read_error(exn: Exception) -> bool:
    """Return whether a TAR read proves a known malformed object-store shard."""
    if isinstance(exn, PairedTarMemberCountMismatchError):
        return exn.signature() in _KNOWN_PAIRED_TAR_TRAILING_MISMATCHES
    if isinstance(exn, PairedTarMemberKeyMismatchError):
        return verified_paired_tar_member_key_alignment_skips(
            exn
        ) is not None or is_verified_fully_unaligned_paired_tar_shard(exn)
    if not isinstance(exn, tarfile.ReadError):
        return False
    exception_messages = " | ".join(str(err).lower() for err in _iter_exception_chain(exn))
    if not any(marker in exception_messages for marker in _OBJECT_STORE_TAR_READ_MARKERS):
        return False
    # Transient transport failures and inconsistent range metadata are not
    # evidence that the stored TAR is corrupt. They must fail closed after the
    # storage retry layer is exhausted instead of changing training exposure.
    if is_retryable_exception(exn):
        return False
    if any(pattern in exception_messages for pattern in _OBJECT_STORE_OPERATIONAL_TAR_ERROR_PATTERNS):
        return False
    return "unexpected end of data" in str(exn).lower()


def skip_known_corrupt_image_decoding_errors(exn: Exception) -> bool:
    """Skip known corrupt-image decode failures and re-raise all others."""
    global _skipped_corrupt_image_decode_count

    if _is_known_corrupt_image_decoding_error(exn):
        _skipped_corrupt_image_decode_count += 1
        if (
            _skipped_corrupt_image_decode_count <= _MAX_DETAILED_SKIP_LOGS
            or _skipped_corrupt_image_decode_count % _SKIP_LOG_INTERVAL == 0
        ):
            sample_url = getattr(exn, "url", "<unknown_url>")
            sample_key = getattr(exn, "key", "<unknown_key>")
            sample_field = getattr(exn, "k", "<unknown_field>")
            root_cause = _iter_exception_chain(exn)[-1]
            log.warning(
                "[WebDataset Decode] Skipping corrupt image sample "
                f"(count={_skipped_corrupt_image_decode_count}, "
                f"url={sample_url}, key={sample_key}, field={sample_field}, error={root_cause})"
            )
        return True

    reraise_exception(exn)
    return False


def skip_known_corrupt_image_payload_errors(
    exn: Exception,
    *,
    sample_url: str = "<unknown_url>",
    sample_key: str = "<unknown_key>",
    sample_field: str = "<unknown_field>",
) -> bool:
    """Skip known corrupt images decoded from nested VQA payloads."""
    global _skipped_corrupt_image_payload_count

    if isinstance(exn, (OSError, ValueError)) and _has_known_corrupt_image_error_pattern(exn):
        _skipped_corrupt_image_payload_count += 1
        if (
            _skipped_corrupt_image_payload_count <= _MAX_DETAILED_SKIP_LOGS
            or _skipped_corrupt_image_payload_count % _SKIP_LOG_INTERVAL == 0
        ):
            root_cause = _iter_exception_chain(exn)[-1]
            log.warning(
                "[VQA Payload Decode] Skipping corrupt image sample "
                f"(count={_skipped_corrupt_image_payload_count}, "
                f"url={sample_url}, key={sample_key}, field={sample_field}, error={root_cause})"
            )
        return True

    reraise_exception(exn)
    return False


def skip_known_corrupt_object_store_tar_errors(exn: Exception) -> bool:
    """Skip proven malformed object-store TAR remainders and fail closed otherwise."""
    global _skipped_corrupt_object_store_tar_count

    if _is_known_corrupt_object_store_tar_read_error(exn):
        _skipped_corrupt_object_store_tar_count += 1
        if (
            _skipped_corrupt_object_store_tar_count <= _MAX_DETAILED_SKIP_LOGS
            or _skipped_corrupt_object_store_tar_count % _SKIP_LOG_INTERVAL == 0
        ):
            root_cause = _iter_exception_chain(exn)[-1]
            log.warning(
                "[WebDataset TAR] Recovering from verified malformed object-store TAR layout "
                f"(count={_skipped_corrupt_object_store_tar_count}, error={root_cause})"
            )
        return True

    reraise_exception(exn)
    return False
