# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared helpers for local datasets (S3, video decoding, aspect ratio)."""

import io
import json
import random
import re
import subprocess
import tarfile
import time
from collections.abc import Callable, Generator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

from cosmos_framework.datasets.generator.lance.media_ssl_init import (
    _prewarm_botocore_ssl_cert_store,
)
from cosmos_framework.datasets.generator.lance.progress_logging import watch_operation
from cosmos_framework.runtime.logging import log

client_config = Config(
    response_checksum_validation="when_required",
    request_checksum_calculation="when_required",
    connect_timeout=10,
    read_timeout=5,
)
# transfer_config = TransferConfig(use_threads=False)
transfer_config = TransferConfig(use_threads=True, max_concurrency=2, multipart_chunksize=8 * 1024 * 1024)
_OBJECT_STORE_SCHEMES = {"s3", "gs"}
_RANGE_CHUNK_BYTES = 4 * 1024 * 1024
_RANGE_READ_BYTES = 256 * 1024
_RANGE_PART_READ_TIMEOUT_S = 45.0


def allocate_ranks_by_modality(
    total_data_ranks: int,
    train_num_dp_groups: int,
    datasource_names: list[str],
    ratio_by_name: dict[str, float],
    modality_by_name: dict[str, str],
) -> tuple[list[str], list[int], list[float]]:
    """Partition data-loader ranks across datasources, isolating image and video onto separate dp_ranks.

    When both image and video datasources are present, dp_ranks are first split between the two
    modalities (proportional to their combined ratios, at least 1 dp_rank each), and then the
    data_ranks within each modality group are allocated across individual datasources. This ensures
    every worker belonging to a given ``train_dp_rank`` processes only one modality.

    In the single-modality case the function falls back to a flat proportional allocation.

    Args:
        total_data_ranks: Total number of data-loader ranks
            (``train_num_dp_groups * num_workers_per_dp``).
        train_num_dp_groups: Number of training dp_rank groups.
        datasource_names: Sorted list of datasource names to allocate ranks for.
        ratio_by_name: Mapping from datasource name to its (unnormalised) sampling ratio.
        modality_by_name: Mapping from datasource name to ``"image"`` or ``"video"``.

    Returns:
        ordered_names: Datasource names in allocation order (image-first when mixed).
        allocations: Number of data_ranks assigned to each datasource, same order as
            ``ordered_names``.
        ordered_ratios: Raw ratios in the same order as ``ordered_names``.
    """
    image_names = [n for n in datasource_names if modality_by_name.get(n, "video") == "image"]
    video_names = [n for n in datasource_names if modality_by_name.get(n, "video") != "image"]
    has_mixed = len(image_names) > 0 and len(video_names) > 0

    if has_mixed:
        assert train_num_dp_groups >= 2, (
            f"Mixed image+video training requires at least 2 dp_ranks, got {train_num_dp_groups}."
        )
        num_workers_per_dp = total_data_ranks // train_num_dp_groups
        img_total_ratio = sum(float(ratio_by_name[n]) for n in image_names)
        vid_total_ratio = sum(float(ratio_by_name[n]) for n in video_names)
        total_ratio_all = img_total_ratio + vid_total_ratio

        # Ensure at least 1 dp_rank per modality.
        img_dp_ranks = round(train_num_dp_groups * img_total_ratio / total_ratio_all)
        img_dp_ranks = max(1, min(img_dp_ranks, train_num_dp_groups - 1))
        vid_dp_ranks = train_num_dp_groups - img_dp_ranks

        img_data_ranks = img_dp_ranks * num_workers_per_dp
        vid_data_ranks = vid_dp_ranks * num_workers_per_dp

        img_ratios = [float(ratio_by_name[n]) for n in image_names]
        vid_ratios = [float(ratio_by_name[n]) for n in video_names]
        img_allocations = allocate_total_ranks_by_ratios(img_data_ranks, img_ratios)
        vid_allocations = allocate_total_ranks_by_ratios(vid_data_ranks, vid_ratios)

        log.info(
            f"Mixed image+video allocation: {img_dp_ranks} dp_ranks -> image "
            f"({img_data_ranks} data_ranks), {vid_dp_ranks} dp_ranks -> video "
            f"({vid_data_ranks} data_ranks)",
            rank0_only=False,
        )
        # Image dp_ranks occupy the first img_dp_ranks dp slots; video occupies the rest.
        return image_names + video_names, img_allocations + vid_allocations, img_ratios + vid_ratios

    # Single-modality: flat proportional allocation.
    ratios = [float(ratio_by_name[n]) for n in datasource_names]
    return datasource_names, allocate_total_ranks_by_ratios(total_data_ranks, ratios), ratios


def allocate_total_ranks_by_ratios(world_size: int, ratios: list[float]) -> list[int]:
    """Split ``world_size`` ranks across groups proportionally to ``ratios``.

    Each group gets at least one rank. Tie-breaking matches
    ``RankPartitionedDataLoader`` in ``joint_dataloader``.
    """
    total_ratio = sum(ratios)
    assert total_ratio > 0, "ratios must sum to a positive value"
    ideal = [r / total_ratio * world_size for r in ratios]
    allocations = [max(1, int(q)) for q in ideal]
    remaining = world_size - sum(allocations)
    if remaining > 0:
        remainders = sorted(range(len(ratios)), key=lambda i: ideal[i] - allocations[i], reverse=True)
        for j in range(remaining):
            allocations[remainders[j]] += 1
    elif remaining < 0:
        deficit = -remaining
        while deficit > 0:
            best = max(
                (i for i in range(len(allocations)) if allocations[i] > 1),
                key=lambda i: (allocations[i] - ideal[i], allocations[i]),
            )
            allocations[best] -= 1
            deficit -= 1
    assert sum(allocations) == world_size
    return allocations


def parse_s3_url(s3_url: str) -> tuple[str, str]:
    parsed = urlparse(s3_url)
    if parsed.scheme not in _OBJECT_STORE_SCHEMES or not parsed.netloc:
        raise ValueError(f"Expected s3:// or gs:// URL, got: {s3_url}")
    key = parsed.path.lstrip("/")
    if not key:
        raise ValueError(f"Expected object key in URL, got: {s3_url}")
    return parsed.netloc, key


def _describe_s3_error(exc: BaseException) -> str:
    """Summarise an exception for logging: type, and S3 error code/status/request id when present.

    Never raises: logging an error must not mask the original failure.
    """
    try:
        parts = [type(exc).__name__]
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            error = response.get("Error") or {}
            metadata = response.get("ResponseMetadata") or {}
            # Same ``http=... code=...`` shape as download_s3_range. botocore leaves the code empty for an
            # error response without an XML body, so the HTTP status is always kept alongside it.
            if metadata.get("HTTPStatusCode") is not None:
                parts.append(f"http={metadata['HTTPStatusCode']}")
            if "Code" in error:
                parts.append(f"code={error['Code']!r}")
            if metadata.get("RequestId"):
                parts.append(f"request_id={metadata['RequestId']}")
            host_id = metadata.get("HostId") or (metadata.get("HTTPHeaders") or {}).get("x-amz-id-2")
            if host_id:
                parts.append(f"host_id={host_id}")
        parts.append(f"message={exc}")
        return " ".join(parts)
    except Exception:
        return repr(exc)


def download_from_s3(
    s3_client: Any, s3_url: str, max_tries: int = 20, transfer_config: TransferConfig = transfer_config
) -> bytes | None:
    """Download a file from S3-compatible object storage or a local path.

    ``transfer_config`` defaults to the module-global (two-way chunk concurrency), which
    callers such as the VLM SFT dataset use; callers that want different multipart
    behaviour (e.g. the Lance video source) pass their own.
    """
    parsed = urlparse(s3_url)
    if parsed.scheme not in _OBJECT_STORE_SCHEMES:
        # Non-object-store URLs are treated as local filesystem paths.
        try:
            return Path(s3_url).read_bytes()
        except FileNotFoundError:
            log.error(f"Local media path not found: {s3_url}", rank0_only=False)
            return None
    tries = 0
    start_time = time.monotonic()
    while True:
        tries += 1
        attempt_start = time.monotonic()
        try:
            bucket, key = parse_s3_url(s3_url)
            buffer = io.BytesIO()
            s3_client.download_fileobj(Bucket=bucket, Key=key, Fileobj=buffer, Config=transfer_config)
            data = buffer.getvalue()
            if tries > 1:
                log.info(
                    f"S3 download succeeded after {tries} tries ({len(data)} bytes, "
                    f"{time.monotonic() - start_time:.1f}s total): {s3_url}",
                    rank0_only=False,
                )
            return data
        except Exception as e:
            last_error = _describe_s3_error(e)
            log.error(
                f"Error downloading from S3 (try {tries}/{max_tries}, "
                f"{time.monotonic() - attempt_start:.1f}s): {s3_url} [{last_error}]",
                rank0_only=False,
            )
        if tries >= max_tries:
            log.error(
                f"Giving up downloading from S3 after {tries} tries "
                f"({time.monotonic() - start_time:.1f}s total): {s3_url} [last error: {last_error}]",
                rank0_only=False,
            )
            return None
        time.sleep(1)


# Old SwiftStack (``team-dir-images``) s3r buckets remapped onto GCS. Mirrors
# ``lance_image_browser.py`` / ``step_3_build_sft_image_lance.py`` so the same
# GCS credentials can fetch remapped ranges.
_SWIFTSTACK_GCS_BUCKET_MAPPING: dict[str, str] = {}


@dataclass(frozen=True)
class S3Range:
    """Parsed components of an ``s3r:`` byte-range URI inside a tar shard."""

    bucket_name: str
    object_path: str
    start_byte_offset: int
    byte_length: int
    profile_name: str | None = None
    crc32_checksum: int | None = None

    @classmethod
    def from_uri(cls, uri: str) -> "S3Range":
        if not uri.startswith("s3r:"):
            raise ValueError(f"Invalid s3r URI {uri!r}: must start with 's3r:'")
        body = uri[len("s3r:") :]
        profile_name, _, rest = body.partition("//")
        if not rest:
            raise ValueError(f"Invalid s3r URI {uri!r}: missing '//'")
        profile_name = profile_name or None

        main_part, sep, checksum_part = rest.rpartition("@")
        if not sep:
            main_part, checksum_part = rest, ""

        bucket_and_path, sep, offset_and_length = main_part.rpartition(":")
        if not sep:
            raise ValueError(f"Invalid s3r URI {uri!r}: missing byte range")

        bucket_name, sep, object_path = bucket_and_path.partition("/")
        if not sep:
            raise ValueError(f"Invalid s3r URI {uri!r}: missing object path")

        start_str, sep, length_str = offset_and_length.partition("-")
        if not sep:
            raise ValueError(f"Invalid s3r URI {uri!r}: invalid byte range (expected start-length)")
        try:
            start_byte_offset = int(start_str)
            byte_length = int(length_str)
        except ValueError as exc:
            raise ValueError(f"Invalid s3r URI {uri!r}: byte range must be integers") from exc

        crc32_checksum = int(checksum_part, 16) if checksum_part else None
        return cls(
            bucket_name=bucket_name,
            object_path=object_path,
            start_byte_offset=start_byte_offset,
            byte_length=byte_length,
            profile_name=profile_name,
            crc32_checksum=crc32_checksum,
        )

    @property
    def end_byte_offset(self) -> int:
        """Inclusive last byte offset of the range."""
        return self.start_byte_offset + self.byte_length - 1

    def remapped_to_gcs(self) -> "S3Range":
        """Rewrite legacy SwiftStack buckets onto their GCS locations."""
        gcs_prefix = _SWIFTSTACK_GCS_BUCKET_MAPPING.get(self.bucket_name)
        if gcs_prefix is None:
            return self
        bucket, _, prefix = gcs_prefix.partition("/")
        object_path = f"{prefix}/{self.object_path}" if prefix else self.object_path
        return S3Range(
            bucket_name=bucket,
            object_path=object_path,
            start_byte_offset=self.start_byte_offset,
            byte_length=self.byte_length,
            profile_name="team-gcs",
            crc32_checksum=self.crc32_checksum,
        )


def download_s3_range(
    s3_client: Any,
    s3r_uri: str,
    max_tries: int = 20,
    *,
    chunked: bool = False,
    backoff_s: Callable[[int], float] | None = None,
) -> bytes | None:
    """Fetch bytes for an ``s3r:`` byte-range URI (tar-shard member).

    Legacy SwiftStack ranges are remapped onto GCS before the Range GET. Returns
    ``None`` after ``max_tries`` failures of a range or one of its chunks.
    ``backoff_s`` receives the zero-based failed attempt; the default waits one second.

    Radar opts into 4 MiB parts with at most two requests/results in flight, matching
    the multiview managed downloader. Completed parts are retained across retries of
    another part. The caller still receives the complete clip, not its outer shard.
    Each chunk's response body has a 45-second deadline. Request/header waits
    still use the client's connect/read timeouts and SDK retry policy; this is
    not a deadline for the entire clip or batch. If one part fails, the executor
    waits for any running sibling to finish, including its remaining retries and backoff.

    Slow-operation diagnostics distinguish the request (including SDK retries)
    from reading its response body.
    """
    try:
        rng = S3Range.from_uri(s3r_uri).remapped_to_gcs()
    except ValueError as e:
        log.error(f"Invalid s3r URI: {e}")
        return None

    if not chunked:
        return _download_s3_range_part(s3_client, rng, max_tries, backoff_s)

    _prewarm_botocore_ssl_cert_store()
    if rng.byte_length <= _RANGE_CHUNK_BYTES:
        return _download_s3_range_part(s3_client, rng, max_tries, backoff_s, bounded_read=True)

    parts = (
        replace(rng, start_byte_offset=start, byte_length=min(_RANGE_CHUNK_BYTES, rng.end_byte_offset - start + 1))
        for start in range(rng.start_byte_offset, rng.end_byte_offset + 1, _RANGE_CHUNK_BYTES)
    )
    # Do not submit the whole clip up front: a slow early part must not let later
    # results accumulate a second clip-sized copy in memory.
    with ThreadPoolExecutor(max_workers=2) as pool, io.BytesIO() as output:
        pending = {
            pool.submit(_download_s3_range_part, s3_client, part, max_tries, backoff_s, bounded_read=True): part
            for part in islice(parts, 2)
        }
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                # Write at the clip-relative offset: a slow early chunk must not
                # prevent the other worker from downloading all the later chunks.
                while done:
                    future = done.pop()
                    part = pending.pop(future)
                    data = future.result()
                    if data is None:
                        return None
                    output.seek(part.start_byte_offset - rng.start_byte_offset)
                    output.write(data)
                    del data, future
                # Release completed result buffers before replenishing the two slots.
                for part in islice(parts, 2 - len(pending)):
                    pending[
                        pool.submit(_download_s3_range_part, s3_client, part, max_tries, backoff_s, bounded_read=True)
                    ] = part
            return output.getvalue()
        finally:
            for future in pending:
                future.cancel()
            # The executor waits for already-running reads to close their bodies;
            # failed clips cannot leave download threads behind on the next sample.


class _RangeReadCompatibilityError(RuntimeError):
    """The installed HTTP transport cannot enforce the range body deadline."""


def _download_s3_range_part(
    s3_client: Any,
    rng: S3Range,
    max_tries: int,
    backoff_s: Callable[[int], float] | None,
    *,
    bounded_read: bool = False,
) -> bytes | None:
    """Read one range, retrying its request/body failures without re-reading other parts."""
    range_uri = f"s3r://{rng.bucket_name}/{rng.object_path}:{rng.start_byte_offset}-{rng.byte_length}"
    tries = 0
    while True:
        tries += 1
        try:
            with watch_operation("range_get_object", source="download_s3_range", url=range_uri):
                # TLS setup is guarded on new media connections; response headers and SDK retries can overlap.
                resp = s3_client.get_object(
                    Bucket=rng.bucket_name,
                    Key=rng.object_path,
                    Range=f"bytes={rng.start_byte_offset}-{rng.end_byte_offset}",
                )
            with closing(resp["Body"]) as body:
                with watch_operation("range_read_body", source="download_s3_range", url=range_uri):
                    config = getattr(getattr(s3_client, "meta", None), "config", None)
                    data = (
                        _read_range_body(resp, rng, getattr(config, "read_timeout", None))
                        if bounded_read
                        else body.read()
                    )
            if len(data) != rng.byte_length:
                raise RuntimeError(f"Expected {rng.byte_length} bytes but received {len(data)}")
            return data
        except _RangeReadCompatibilityError:
            raise
        except Exception as e:
            # botocore prints an empty code for an error response without an XML body; keep the HTTP status.
            response = getattr(e, "response", None) or {}
            status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            code = response.get("Error", {}).get("Code")
            detail = f" [{type(e).__name__} http={status} code={code!r}]" if response else f" [{type(e).__name__}]"
            log.error(f"Error downloading s3r range (try {tries}): {e}{detail}\n{range_uri}", rank0_only=False)
        if tries >= max_tries:
            return None
        time.sleep(1.0 if backoff_s is None else backoff_s(tries - 1))


class _ReadOnceStream:
    """Let StreamingBody retain its length/checksum checks while using urllib3 read1."""

    def __init__(self, stream: Any) -> None:
        self.stream: Any = stream

    def read(self, amt: int | None = None) -> bytes:
        # read(amt) can wait indefinitely to fill amt while bytes trickle in.
        # read1 returns after one underlying read, allowing a deadline check.
        return self.stream.read1(amt, decode_content=False)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


def _read_range_body(response: dict[str, Any], rng: S3Range, socket_timeout_s: float | None) -> bytes:
    """Bound body reading, including a socket that continuously trickles bytes.

    Botocore exposes no read1, so adapt its per-response raw stream (urllib3 2.x)
    rather than bypassing StreamingBody and its optional checksum validation.
    The adapter is restored before closing; no shared client or class is mutated.
    """
    body = response["Body"]
    raw_stream = getattr(body, "_raw_stream", None)
    if not callable(getattr(raw_stream, "read1", None)):
        raise _RangeReadCompatibilityError(
            "Chunked radar reads require a botocore StreamingBody backed by urllib3 2.x with HTTPResponse.read1. "
            "Install the repository's locked urllib3 version in the training image."
        )
    expected_bytes = rng.byte_length
    metadata = response["ResponseMetadata"]
    headers = metadata["HTTPHeaders"]
    content_range = response.get("ContentRange", "")
    match = re.fullmatch(rf"bytes {rng.start_byte_offset}-{rng.end_byte_offset}/([0-9]+)", content_range)
    if metadata["HTTPStatusCode"] != 206 or match is None or int(match[1]) <= rng.end_byte_offset:
        raise ValueError(
            f"Unexpected Content-Range {content_range!r} for {rng.start_byte_offset}-{rng.end_byte_offset}"
        )
    # Chunk trailers can trickle inside a single read1() call past the deadline.
    if "transfer-encoding" in headers or response.get("ContentLength") != expected_bytes:
        raise ValueError(f"Expected a fixed-length range response of {expected_bytes} bytes")
    deadline = time.monotonic() + _RANGE_PART_READ_TIMEOUT_S
    body._raw_stream = _ReadOnceStream(raw_stream)
    try:
        with io.BytesIO() as output:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Range body exceeded {_RANGE_PART_READ_TIMEOUT_S:g}s deadline")
                if not raw_stream.closed:
                    # Preserve a shorter inactivity timeout, and cap the next
                    # socket read by the remaining total body budget.
                    body.set_socket_timeout(min(remaining, socket_timeout_s or remaining))
                data = body.read(_RANGE_READ_BYTES)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Range body exceeded {_RANGE_PART_READ_TIMEOUT_S:g}s deadline")
                if not data:
                    return output.getvalue()
                output.write(data)
                if output.tell() > expected_bytes:
                    raise RuntimeError(f"Range body exceeded expected {expected_bytes} bytes")
    finally:
        body._raw_stream = raw_stream


def extract_tar_bytes_to_directory(tar_bytes: bytes, dest_dir: str | Path) -> None:
    """Extract tar bytes (compressed or not) into ``dest_dir`` (created if missing)."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        tf.extractall(dest, filter="data")


def _rotation_degrees(stream: dict) -> float:
    """Return the rotation players apply to a video stream's stored frames, in degrees (0 when there is none).

    ffprobe reports it in the stream's display matrix side data (current ffmpeg) or, from older ffmpeg, as a
    ``rotate`` tag.
    """
    for side_data in stream.get("side_data_list") or []:
        if "rotation" in side_data:
            return float(side_data["rotation"])
    return float((stream.get("tags") or {}).get("rotate") or 0)


def get_video_metadata(video_path: str) -> dict:
    """
    Get video metadata using ffprobe.

    Args:
        video_path: Path to the video file

    Returns:
        Dictionary containing width, height, fps, and total_frames. ``width`` and ``height`` are the size
        ffmpeg decodes the frames at: a clip with a 90 or 270 degree rotation (phone footage usually is one)
        reports its stored size swapped, because ffmpeg rotates the frames upright when it decodes them.
    """
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-select_streams",
        "v:0",
        video_path,
    ]
    result = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True, text=True)
    probe_data = json.loads(result.stdout)

    # Decode output
    stream = probe_data["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])
    if abs(_rotation_degrees(stream)) % 180 == 90:
        width, height = height, width
    fps_parts = stream["r_frame_rate"].split("/")
    video_fps = float(fps_parts[0]) / float(fps_parts[1])
    if "nb_frames" in stream:
        total_frames = int(stream["nb_frames"])
    else:
        duration = float(stream.get("duration") or 0)
        total_frames = int(duration * video_fps)

    return dict(width=width, height=height, fps=video_fps, total_frames=total_frames)


def transcode_video_with_crf(
    frames: np.ndarray,
    crf: int | float,
    fps: float = 24.0,
    preset: str = "veryfast",
    num_threads: int = 1,
) -> np.ndarray:
    """Simulate H.264 compression by encoding frames with CRF and decoding them back.

    Args:
        frames: Video frames as numpy (T, H, W, 3), uint8.
        crf: H.264 CRF value in [0, 51]. Higher values produce stronger compression artifacts.
        fps: Frame rate used for the temporary encoded stream.
        preset: libx264 preset.
        num_threads: Number of FFmpeg threads.

    Returns:
        Video frames as numpy (T, H, W, 3), uint8.
    """
    crf_value = float(crf)
    if crf_value < 0 or crf_value > 51:
        raise ValueError(f"crf must be in [0, 51], got {crf}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    frames_thwc = np.asarray(frames, dtype=np.uint8)  # [T,H,W,C]
    if frames_thwc.ndim != 4 or frames_thwc.shape[-1] != 3:
        raise ValueError("frames must be (T, H, W, 3) uint8")
    if frames_thwc.shape[0] == 0:
        return frames_thwc.copy()  # [T,H,W,C]

    frames_thwc = np.ascontiguousarray(frames_thwc)  # [T,H,W,C]
    t, h, w, _ = frames_thwc.shape
    encode_cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-threads",
        str(num_threads),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf_value),
        "-pix_fmt",
        "yuv420p",
        "-f",
        "matroska",
        "pipe:1",
    ]
    encoded = subprocess.run(
        encode_cmd,
        input=frames_thwc.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if encoded.returncode != 0:
        log.error(f"FFmpeg H.264 encode failed: {encoded.stderr.decode()}")
        raise RuntimeError(f"FFmpeg H.264 encode exited with {encoded.returncode}")

    decode_cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-threads",
        str(num_threads),
        "-i",
        "pipe:0",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-vsync",
        "0",
        "pipe:1",
    ]
    decoded = subprocess.run(
        decode_cmd,
        input=encoded.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if decoded.returncode != 0:
        log.error(f"FFmpeg H.264 decode failed: {decoded.stderr.decode()}")
        raise RuntimeError(f"FFmpeg H.264 decode exited with {decoded.returncode}")

    frame_size = h * w * 3
    if len(decoded.stdout) % frame_size != 0:
        raise RuntimeError(f"FFmpeg H.264 decode produced incomplete frames: {len(decoded.stdout)} bytes")
    decoded_thwc = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape((-1, h, w, 3))  # [T,H,W,C]
    if decoded_thwc.shape[0] != t:
        raise RuntimeError(f"FFmpeg H.264 round trip changed frame count: {t} -> {decoded_thwc.shape[0]}")
    return decoded_thwc  # [T,H,W,C]


def ffmpeg_decode_video(
    video_path: str, scale_hw: tuple[int, int] | None = None, num_threads: int = 1
) -> Generator[np.ndarray, None, None]:
    """
    Decode video frames using ffmpeg and yield HWC uint8 RGB frames.

    Args:
        video_path: Path to the video file
        scale_hw: Tuple of width and height to scale the video to (default: None)

    Yields:
        np.ndarray: HWC uint8 RGB frames
    """
    if scale_hw is None:
        metadata = get_video_metadata(video_path)
        out_width = metadata["width"]
        out_height = metadata["height"]
    else:
        out_height, out_width = scale_hw

    # Calculate frame size in bytes
    frame_size = out_width * out_height * 3  # 3 channels (RGB)

    # Build ffmpeg command to decode and output raw RGB frames
    ffmpeg_cmd = [
        "ffmpeg",
        "-loglevel",
        "quiet",
        "-threads",
        str(num_threads),
        "-filter_threads",
        str(num_threads),
        "-filter_complex_threads",
        str(num_threads),
        "-i",
        video_path,
        "-threads",
        str(num_threads),
        "-filter_threads",
        str(num_threads),
        "-filter_complex_threads",
        str(num_threads),
        "-pix_fmt",
        "rgb24",
        "-sws_flags",
        "bicubic+accurate_rnd",  # lanczos too much ringing on graphics
        *(["-vf", f"scale={scale_hw[1]}:{scale_hw[0]}"] if scale_hw else []),  # WH
        "-f",
        "rawvideo",
        "-vsync",
        "0",
        "-",
    ]

    process = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,  # Set to None to print errors
        bufsize=-1,
    )

    try:
        while True:
            raw_frame = process.stdout.read(frame_size)

            if len(raw_frame) != frame_size:
                assert len(raw_frame) == 0, f"Incomplete frame: {len(raw_frame)} bytes"
                break

            frame = np.frombuffer(raw_frame, dtype=np.uint8)
            frame = frame.reshape((out_height, out_width, 3))

            yield frame
    finally:
        process.stdout.close()
        process.wait()


def get_aspect_ratio(width: int, height: int) -> str:
    """Compute aspect ratio bucket from width and height."""
    ratio = width / height

    if ratio < 0.65:
        return "9,16"  # 0.5625
    elif ratio < 0.88:
        return "3,4"  # 0.75
    elif ratio < 1.16:
        return "1,1"  # 1.0
    elif ratio < 1.55:
        return "4,3"  # 1.3333
    else:
        return "16,9"  # 1.7778


_IMAGE_AR_BINS: list[tuple[str, float]] = [
    ("9,16", 9 / 16),
    ("3,4", 3 / 4),
    ("1,1", 1.0),
    ("4,3", 4 / 3),
    ("16,9", 16 / 9),
]


def get_aspect_ratio_for_image_stochastic(width: int, height: int) -> str:
    """Stochastically assign an image to one of the two closest aspect ratio bins.

    Distances are computed in log-space so that reciprocal ratios (e.g. 3:4 vs 4:3)
    are symmetric around 1:1.  The probability of each bin is inversely proportional
    to its distance: P(bin_i) = d_j / (d_i + d_j), so an image sitting exactly on a
    bin boundary has equal chance of being assigned to either neighbor.
    """
    import math
    import random

    log_ratio = math.log(width / height)
    dists = [(name, abs(log_ratio - math.log(r))) for name, r in _IMAGE_AR_BINS]
    dists.sort(key=lambda x: x[1])

    name0, d0 = dists[0]
    name1, d1 = dists[1]

    if d0 + d1 == 0:
        return name0

    prob_closest = d1 / (d0 + d1)
    return name0 if random.random() < prob_closest else name1


def save_video_frames_to_mp4(
    frames: np.ndarray | Any,
    output_path: str,
    fps: float = 24.0,
    overlay_frame_id: bool = False,
    fps_to_show: float | None = None,
) -> None:
    """Encode video frames to MP4 using FFmpeg.

    Args:
        frames: Video frames as numpy (T, H, W, 3) or torch tensor (C, T, H, W), uint8.
        output_path: Path for the output .mp4 file.
        fps: Output video frame rate.
        overlay_frame_id: If True, draw frame index (0, 1, ...) on each frame via FFmpeg drawtext.
        fps_to_show: If provided, draw the FPS value on the video instead of the actual FPS.
    """
    cpu_fn = getattr(frames, "cpu", None)
    if callable(cpu_fn):
        frames = cpu_fn().numpy()  # type: ignore[union-attr]
    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim == 4 and frames.shape[0] == 3:
        # CTHW -> THWC
        frames = np.transpose(frames, (1, 2, 3, 0))
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must be (T, H, W, 3) or (C, T, H, W) uint8")
    t, h, w, _ = frames.shape
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if overlay_frame_id:
        # %{n} = frame index (0-based); add fps and resolution as literal text
        drawtext_frame = "drawtext=text='%{n}':x=10:y=10:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6"
        drawtext_fps = (
            f"drawtext=text='fps: {fps_to_show or fps}':x=10:y=40:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6"
        )
        drawtext_res = f"drawtext=text='{w}x{h}':x=10:y=70:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6"
        cmd += ["-vf", ",".join([drawtext_frame, drawtext_fps, drawtext_res])]
    cmd += [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        output_path,
    ]
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    _, stderr = process.communicate(input=frames.tobytes())
    if process.returncode != 0:
        log.error(f"FFmpeg failed: {stderr.decode()}")
        raise RuntimeError(f"FFmpeg exited with {process.returncode}")


def normalize_unicode_to_ascii(text: str) -> str:
    """
    Replace common Unicode characters with ASCII equivalents.

    Args:
        text: Input text that may contain Unicode characters

    Returns:
        Text with Unicode characters replaced by ASCII equivalents
    """
    # Define Unicode to ASCII mappings
    replacements = {
        "\u2014": "--",  # Em dash
        "\u2013": "-",  # En dash
        "\u2019": "'",  # Right single quotation mark (apostrophe)
        "\u2018": "'",  # Left single quotation mark
        "\u201c": '"',  # Left double quotation mark
        "\u201d": '"',  # Right double quotation mark
        "\u2026": "...",  # Horizontal ellipsis
        "\u2022": "*",  # Bullet
        "\u00a0": " ",  # Non-breaking space
        "\u00b7": "*",  # Middle dot
        "\u2032": "'",  # Prime (feet, arcminutes)
        "\u2033": '"',  # Double prime (inches, arcseconds)
        "\u2010": "-",  # Hyphen
        "\u2011": "-",  # Non-breaking hyphen
        "\u2012": "-",  # Figure dash
        "\u2015": "--",  # Horizontal bar
    }

    for unicode_char, ascii_char in replacements.items():
        text = text.replace(unicode_char, ascii_char)

    return text


def collapse_whitespace(text: str) -> str:
    """Replace any run of whitespace characters (spaces, tabs, newlines, etc.) with a single space."""
    return re.sub(r"\s+", " ", text)


# ---------------------------------------------------------------------------
# Caption helpers
# ---------------------------------------------------------------------------
def random_dropout_caption_fields(node: Any, drop_prob: float) -> Any:
    """Recursively drop dict keys (and list elements) in a parsed caption JSON tree.

    Walks ``node`` in place:
      * For dicts, each key is dropped with probability ``drop_prob``; surviving
        values are recursed into.
      * For lists, each element is dropped with probability ``drop_prob``;
        surviving elements are recursed into.
      * Leaves (str/int/float/bool/None) are returned unchanged.

    Returns the (possibly-mutated) node so callers can rebind for the
    list-rebuild case.
    """
    if isinstance(node, dict):
        for key in list(node.keys()):
            if random.random() < drop_prob:
                node.pop(key)
            else:
                node[key] = random_dropout_caption_fields(node[key], drop_prob)
        return node
    if isinstance(node, list):
        kept = []
        for item in node:
            if random.random() < drop_prob:
                continue
            kept.append(random_dropout_caption_fields(item, drop_prob))
        return kept
    return node


def contains_lone_surrogate(text: str) -> bool:
    """Return True if ``text`` contains any unpaired UTF-16 surrogate code point.

    Such strings (e.g. ``'\\udac0'``) can survive ``json.loads`` but raise
    ``UnicodeEncodeError: surrogates not allowed`` when later encoded to
    UTF-8 (e.g. inside the tokenizer's byte-level BPE). The cheapest check
    is to attempt a ``utf-8`` encode and catch the error.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def find_first_string_value(node: Any, target_key: str) -> str | None:
    """Return the first string value for ``target_key`` anywhere in a JSON-like tree."""
    if isinstance(node, dict):
        value = node.get(target_key)
        if isinstance(value, str):
            return value
        for child in node.values():
            value = find_first_string_value(child, target_key)
            if value is not None:
                return value
    if isinstance(node, list):
        for child in node:
            value = find_first_string_value(child, target_key)
            if value is not None:
                return value
    return None


def sample_caption(
    source: dict[str, Any],
) -> tuple[str, str]:
    """
    Selects a single caption from a record using provided ``caption_weights``.

    The dictionary provided can either be a per-clip ``window`` or the top-level ``metadata``.
    This dictionary must contain:
      * Candidate caption fields (as string values)
      * ``caption_weights``: a mapping from caption field name to an unnormalized weight

    Only keys present in both the dictionary and ``caption_weights`` are considered.
    """
    weights = source.get("caption_weights")
    if not weights:
        raise ValueError(f"No caption_weights found in record (keys: {sorted(source.keys())})")
    # Only consider keys that are both present in the dict and in caption_weights
    keys = [k for k in weights if k in source]
    if not keys:
        raise ValueError(
            f"None of the caption_weights keys {sorted(weights.keys())} are present in the record "
            f"(record keys: {sorted(source.keys())})"
        )
    ws = [weights[k] for k in keys]
    # Randomly select a key according to the provided weights
    chosen = random.choices(keys, weights=ws, k=1)[0]
    return source[chosen], chosen
