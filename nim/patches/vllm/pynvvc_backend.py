# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

# ============================================================================
# Cosmos3 addition — PyNVVideoBackend (NVDEC + codec-aware routing)
# ----------------------------------------------------------------------------
# Registered as the "pynvvc" video loader. Routes per-codec:
#   - h.264 / h.265 / MPEG-4 Part 2 -> NVDEC, with no CPU fallback
#   - vp8 / vp9 / av1 -> upstream "opencv" backend (CPU/libavcodec)
#   - every other or unrecognized codec/container -> 4xx-style ValueError
#
# Rationale: the shipped FFmpeg is built from an explicit allow-list. Its
# software side contains only the approved VP8, VP9, and AV1 decoders;
# h.264/h.265/MPEG-4 Part 2 decoders are deliberately absent and those inputs
# use NVDEC.
# Keeping the same allow-list here makes unsupported media fail closed before
# OpenCV or PyNvVideoCodec can discover another decoder through the runtime.
#
# ARCHITECTURE NOTE (vLLM 0.24 migration): this module was extracted from
# a full-file replacement of vllm/multimodal/video.py into a sidecar
# module. Upstream video.py stays unmodified except for one appended
# import line inserted by patch_video.py. This preserves the new v0.24
# per-model backends (Qwen3VLVideoBackend, Qwen2VLVideoBackend, etc.)
# that our previous full-file replacement was silently deleting.
#
# The demux packet count prevents requesting a phantom trailing frame from
# CUVID when an MP4 sample table over-claims its payload. Operators can still
# set DELETE_LAST_FRAMES as an additional defense for suspect inputs.
# ============================================================================

import atexit
import errno
import math
import mmap
import multiprocessing
import os
import pickle
import tempfile
import time
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from multiprocessing import reduction
from pathlib import Path
from queue import Empty, LifoQueue
from threading import Lock
from typing import Any

import numpy as np
import numpy.typing as npt

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch is required at runtime
    _TORCH_AVAILABLE = False

# PyAV is used by _sniff_codec_and_container to identify codec + container
# from the byte stream before either decoder is selected. Optional at import
# time so module discovery still produces a useful error, but a magic-byte
# container match alone is never enough to select a decoder: an unidentified
# codec is rejected rather than sent to NVDEC or OpenCV on a best-effort basis.
try:
    import av
    _AV_AVAILABLE = True
except ImportError:  # pragma: no cover - av is expected in the serving image
    av = None  # type: ignore[assignment]
    _AV_AVAILABLE = False

from vllm.logger import init_logger
from vllm.multimodal.video import (
    VideoLoader,
    VIDEO_LOADER_REGISTRY,
)


logger = init_logger(__name__)


def _read_bool_env(name: str) -> bool:
    value = os.environ.get(name, "0").strip().lower()
    if value not in ("0", "1", "true", "false", "yes", "no"):
        raise ValueError(f"{name}: expected a boolean, got {value!r}")
    return value in ("1", "true", "yes")


# Per-request verbose logging toggle. Off by default — turning it on
# adds 4-6 INFO log lines per video request (load_bytes ENTER, sniff
# result, route decision, decode summary). Useful for debugging and
# verifying the patch is doing what you expect; noise in production.
#
# Set COSMOS3_VERBOSE_VIDEO_LOG=1 in the container env to enable. The
# WARNING-level logs (REJECT routing, sniff failures, frame-count
# mismatches) always fire regardless of this flag — they only emit
# on anomalies anyway.
_VERBOSE_VIDEO = _read_bool_env("COSMOS3_VERBOSE_VIDEO_LOG")


# ----------------------------------------------------------------------------
# Per-stage perf logging.
# Stages emitted from this file:
#   * video_load_bytes_total — full PyNVVideoBackend.load_bytes wallclock
#   * video_sniff           — _sniff_codec_and_container (PyAV probe + demux)
#   * video_nvdec_decode    — _nvdec_decode (decoder init + frame fetch)
# Gated by COSMOS3_VIDEO_PERF_LOG=1.
# ----------------------------------------------------------------------------
_VIDEO_PERF_LOG = _read_bool_env("COSMOS3_VIDEO_PERF_LOG")


def _perf_log(stage: str, t_start: float, *, req: str = "-", **extras: object) -> None:
    if not (_read_bool_env("COSMOS3_VIDEO_PERF_LOG")):  # dynamic check
        return
    dt_ms = (time.perf_counter() - t_start) * 1000.0
    if extras:
        kv = " ".join(f"{k}={v}" for k, v in extras.items())
        logger.info("[COSMOS3_PERF] req=%s stage=%s dt_ms=%.2f %s", req, stage, dt_ms, kv)
    else:
        logger.info("[COSMOS3_PERF] req=%s stage=%s dt_ms=%.2f", req, stage, dt_ms)


_NVDEC_ENGINES = {
    "A100": 5, "A30": 2, "A10": 2, "A40": 3, "A16": 2,
    "H100": 7, "H200": 7, "H20": 7, "GH200": 7,
    "L40": 3, "L40S": 3, "L4": 2,
    "GB10": 1, "GB200": 7, "B200": 7, "GB300": 7, "B300": 7,
    "RTX PRO 6000": 4, "RTX PRO 5000": 3,
}


def nvdec_engine_count(device_name: str) -> int:
    """NVDEC engines on a GPU, by CUDA device name; 1 for unknown GPUs."""
    for gpu, count in _NVDEC_ENGINES.items():
        if gpu in device_name.upper():
            return count
    logger.warning("[NVDEC_DETECT] Unknown GPU %r, defaulting to 1 decoder", device_name)
    return 1


@VIDEO_LOADER_REGISTRY.register("pynvvc")
class PyNVVideoBackend(VideoLoader):
    """NVDEC-only HW decode + codec-aware routing.

    For H.264 / H.265 in supported ISO-BMFF, Matroska/WebM, FLV, and AVI
    containers, this backend writes the bytes to a tempfile (RAM-backed when
    /dev/shm has room for the clip; see ``_get_temp_dir``) and decodes via
    ``PyNvVideoCodec.SimpleDecoder``. Concurrency is gated by a class-level
    semaphore sized to the GPU's NVDEC engine count.

    VP8 / VP9 / AV1 in the same explicitly supported containers delegate to
    the upstream ``"opencv"`` backend (CPU/libavcodec). Every other codec,
    container, or unparseable input raises ``ValueError``.
    """

    # Source-side caps (before smart_resize downstream) on what NVDEC accepts
    # off the wire; they cover 4K UHD sources.
    _max_video_height = 2160
    _max_video_width = 3840
    _max_total_pixels = 8_000_000_000

    # Concurrency gate for NVDEC hardware engines.
    _sem: threading.Semaphore | None = None
    _sem_lock: Lock = Lock()
    _idle_decoders: LifoQueue = LifoQueue()

    # Belt-and-suspenders trim of the last DELETE_LAST_FRAMES frames. Default
    # is 0 because the demux probe in _sniff_codec_and_container already
    # gives us the ground-truth decodable count (the number of actual
    # packets in mdat), so we no longer need to "always drop 1" to defend
    # against the trailing-frame-mismatch SIGSEGV class. Operators can set
    # COSMOS3_DELETE_LAST_FRAMES>=1 as additional paranoia on suspect files.
    DELETE_LAST_FRAMES = int(os.getenv("COSMOS3_DELETE_LAST_FRAMES", "0"))
    SCRATCH_DIR = os.getenv("COSMOS3_SCRATCH_DIR", "")
    DEFAULT_MAP_CHUNK_SIZE = 16

    # ---- Codec routing tables -------------------------------------------------

    # Hardware-only codecs. Inputs identified as one of these are routed to
    # NVDEC ONLY — the CPU path's libavcodec has the corresponding decoders
    # stripped at build time. Aliases cover names supplied by container tags
    # and older probes even though patched PyAV normally reports the canonical
    # libavcodec names ("h264" and "hevc").
    HW_ONLY_CODECS = (
        "hevc", "h265", "hvc1", "avc", "avc1", "h264", "mpeg4"
    )

    # The complete CPU software-decode allow-list. Do not treat "any codec
    # other than HW_ONLY_CODECS" as software-safe: OpenCV may carry built-in
    # decoders and future dependency changes may add FFmpeg components. This
    # explicit set is the backend half of the packaging allow-list.
    SOFTWARE_CODECS = ("vp8", "vp9", "av1")

    # Container formats enabled in the minimal FFmpeg build. Names match
    # libavformat's AVInputFormat.name (which is what PyAV exposes via
    # container.format.name). ISO-BMFF variants (mp4/mov/3gp/...) and
    # Matroska/WebM are reported as comma-separated strings by libavformat.
    HW_OK_CONTAINERS = (
        "mov,mp4,m4a,3gp,3g2,mj2",
        "matroska,webm",
        "flv",
        "avi",
    )
    SOFTWARE_OK_CONTAINERS = HW_OK_CONTAINERS

    # Mapping from magic-byte container names to libavformat AVInputFormat
    # names. A magic match alone never identifies an approved codec; membership
    # in the routing tables remains authoritative.
    _MAGIC_TO_LIBAV = {
        "iso":      "mov,mp4,m4a,3gp,3g2,mj2",
        "webm":     "matroska,webm",
        "matroska": "matroska,webm",
        "avi":      "avi",
        "flv":      "flv",
        # ogg / unknown deliberately omitted — they're not in HW_OK_CONTAINERS
    }

    # ---- Codec sniffing ------------------------------------------------------

    @staticmethod
    def _detect_container_from_magic(buf: bytes) -> str:
        """Identify container format from magic bytes only — no PyAV.

        Pure Python, can't segfault. Used as a fallback when av.open()
        raises a Python exception. Returns one of: 'iso' (MP4/MOV/3GP),
        'webm', 'matroska', 'avi', 'flv', 'ogg', 'unknown'.
        """
        if len(buf) < 12:
            return "unknown"
        if buf[4:8] == b"ftyp":
            return "iso"
        if buf[0:4] == b"RIFF" and buf[8:12] == b"AVI ":
            return "avi"
        if buf[0:4] == b"FLV\x01":
            return "flv"
        if buf[0:4] == b"\x1a\x45\xdf\xa3":
            return "webm" if b"webm" in buf[:64] else "matroska"
        if buf[0:4] == b"OggS":
            return "ogg"
        return "unknown"

    @staticmethod
    def _sniff_codec_and_container(buf: bytes) -> tuple[str, str, int]:
        """Identify the primary video codec, container, AND decodable
        packet count.

        Three pieces of information from one PyAV pass:
          - codec_name: canonical libavcodec name ("h264", "hevc", "av1"...)
          - container_fmt: libavformat name ("mov,mp4,m4a,3gp,3g2,mj2"...)
          - demuxed_count: number of complete video packets actually
            present in mdat. **This is the ground truth that the
            container's sample table can lie about.**

        The stream is chosen through PyAV's ``streams.best("video")``, which
        wraps ``av_find_best_stream``. PyNvVideoCodec uses the same libavformat
        selection, so codec classification, packet counting, and NVDEC cannot
        silently operate on different video tracks in a multi-stream file.

        The packet count exists because some MP4 muxers leave a trailing
        entry in the sample table (stts/stsz) without a matching sample
        in mdat. PyNvVideoCodec's `len(SimpleDecoder)` reports the table
        count (over-claims), then SIGSEGVs CUVID when asked for the
        phantom last frame via get_batch_frames_by_index. We use the
        demuxer's count to clamp NVDEC's frame request to what's
        actually decodable.

        Demuxing is fast (no decoding) and we're already in av.open() for
        codec sniffing, so the additional cost is ~10-20 ms per video.

        Falls back to pure-Python magic-byte container detection if PyAV
        raises. Returns (codec_name, container_fmt, demuxed_count); the
        third element is 0 if the probe was inconclusive (caller treats
        0 as "no clamp, trust len(decoder)").

        WARNING: a C-level segfault inside libavformat / libavcodec on a
        truly malformed input can still kill the worker. Python try/except
        can't catch SIGSEGV. If a specific input crashes repeatedly,
        operators can set COSMOS3_DISABLE_HW_DECODING=1 to reject hardware-only
        inputs after sniffing, without redirecting them to software decoding.

        Implementation note: the source-built PyAV wheel adds
        ``Stream.codec_name``, read directly from the stream codec descriptor.
        Unlike ``codec_context.name`` it does not need an installed decoder,
        so stripped H.264/H.265 inputs still identify canonically. The codec
        object's names remain a compatibility fallback for stock PyAV builds.
        """
        # Silence libavcodec's per-decoder probe noise (V4L2 / VAAPI etc.
        # complain at AV_LOG_ERROR on missing /dev nodes). FATAL drops them.
        try:
            av.logging.set_level(av.logging.FATAL)
        except Exception:
            pass

        container_fmt = ""
        codec_name = ""
        demuxed_count = 0

        try:
            with av.open(BytesIO(buf), mode="r") as container:
                container_fmt = (container.format.name or "").lower()
                vs = container.streams.best("video")
                if vs is not None:
                    try:
                        codec_name = (
                            getattr(vs, "codec_name", "") or ""
                        ).lower()
                        if not codec_name:
                            codec_obj = vs.codec_context.codec
                            if codec_obj is not None:
                                codec_name = (
                                    getattr(codec_obj, "canonical_name", "")
                                    or getattr(codec_obj, "name", "")
                                    or ""
                                ).lower()
                    except Exception as e:
                        logger.warning(
                            "[VIDEO] codec lookup failed "
                            "(stripped decoder for this codec_id?): %s", e
                        )

                    # Demux probe: iterate packets without decoding to
                    # count actual mdat content. The flush packet at
                    # end-of-stream has dts=None and pts=None — ignore
                    # it. Anything else is a real compressed-frame
                    # packet that the decoder will be able to consume.
                    #
                    # A non-fragmented MP4 already lists every sample with
                    # its byte range in the demuxer index, so count those
                    # instead: demuxing hands the GIL back and forth for
                    # every packet, which is slow when other threads hold
                    # it. As with a truncated demux, the count ends at the
                    # first sample whose bytes run past the end of the
                    # input. Other containers, and indexes that do not
                    # list every sample, are still demuxed.
                    try:
                        entries = (
                            vs.index_entries
                            if container_fmt == "mov,mp4,m4a,3gp,3g2,mj2"
                            else ()
                        )
                        if len(entries) and len(entries) == vs.frames:
                            for entry in entries:
                                if entry.pos + entry.size > len(buf):
                                    break
                                demuxed_count += 1
                        else:
                            for packet in container.demux(vs):
                                if packet.dts is not None or packet.pts is not None:
                                    demuxed_count += 1
                    except Exception as e:
                        logger.warning(
                            "[VIDEO] demux probe failed: %s — frame "
                            "count fallback to len(decoder)", e
                        )
                        demuxed_count = 0
        except Exception as e:
            logger.warning(
                "[VIDEO] PyAV sniff failed: %s — falling back to "
                "magic-byte container detection", e
            )

        if not container_fmt:
            magic = PyNVVideoBackend._detect_container_from_magic(buf)
            container_fmt = PyNVVideoBackend._MAGIC_TO_LIBAV.get(magic, "")
            if container_fmt:
                logger.info(
                    "[VIDEO] magic-byte fallback: container=%s "
                    "(PyAV did not identify the file)", magic
                )

        return codec_name, container_fmt, demuxed_count

    # ---- NVDEC machinery -----------------------------------------------------

    @classmethod
    def _get_optimal_decoder_count(cls) -> int:
        """Per-GPU NVDEC engine count. Conservative defaults for unknown GPUs."""
        if not _TORCH_AVAILABLE or not torch.cuda.is_available():
            logger.warning("[NVDEC_DETECT] CUDA not available, defaulting to 1 decoder")
            return 1
        return nvdec_engine_count(torch.cuda.get_device_name(torch.cuda.current_device()))

    @classmethod
    def _get_semaphore(cls) -> threading.Semaphore:
        if cls._sem is None:
            with cls._sem_lock:
                if cls._sem is None:
                    n = min(
                        cls._get_optimal_decoder_count(),
                        max(1, int(os.environ.get("COSMOS3_NVDEC_PEAK_DECODERS", "8"))),
                    )
                    cls._sem = threading.Semaphore(n)
                    logger.info(
                        "[COSMOS3_BOOT] PyNVVideoBackend: NVDEC concurrency "
                        "semaphore initialized (limit=%d, "
                        "DELETE_LAST_FRAMES=%d, max_video=%dx%d, "
                        "max_total_pixels=%d, demux_probe=enabled, "
                        "verbose_log=%s)",
                        n, cls.DELETE_LAST_FRAMES,
                        cls._max_video_width, cls._max_video_height,
                        cls._max_total_pixels,
                        "ON" if _VERBOSE_VIDEO else "off "
                        "(set COSMOS3_VERBOSE_VIDEO_LOG=1 to enable per-request logs)",
                    )
        return cls._sem

    @classmethod
    def _create_decoder(
        cls,
        path: str,
        gpu_id: int,
        cuda_stream_handle: int,
        use_cvcuda: bool = False,
        codec: str = "",
    ) -> Any:
        import PyNvVideoCodec as nvc

        # Frames stay in device memory on both paths: PyNv's own host output
        # copies every frame to pageable memory, and those synchronous copies
        # stall the other decoders under concurrency.
        decoder_kwargs = {
            "use_device_memory": True,
            "need_scanned_stream_metadata": False,
            "gpu_id": gpu_id,
            "cuda_stream": cuda_stream_handle,
            "decoder_cache_size": 1,
        }
        # Let PyNv size surfaces from the first source. Reconfiguration falls
        # back to a new decoder when a later source needs different surfaces.
        return nvc.SimpleDecoder(
            path,
            output_color_type=(
                nvc.OutputColorType.NATIVE
                if use_cvcuda
                else nvc.OutputColorType.RGB
            ),
            **decoder_kwargs,
        )

    @staticmethod
    def _get_batch_frames_by_index(decoder: Any, indices: list[int]) -> list[Any]:
        """Translate PyNv's short indexed decode into a bad-video error.

        PyNvVideoCodec validates indices against container metadata, but its
        native decoder can still return fewer frames when the container index
        over-claims the decodable stream.  Its Python wrapper then raises an
        ``IndexError`` while rebuilding the requested ordering.  Match vLLM's
        behavior by treating that as an invalid input video, not as a worker
        failure or an unsupported GPU.
        """
        try:
            return decoder.get_batch_frames_by_index(indices)
        except IndexError as exc:
            logger.warning(
                "[COSMOS3_REQ] PyNvVideoCodec could not satisfy indexed frame "
                "request (count=%d first=%s last=%s): %s",
                len(indices),
                indices[0] if indices else "<none>",
                indices[-1] if indices else "<none>",
                exc,
            )
            raise ValueError("Invalid or unsupported video file.") from exc

    @classmethod
    def _get_temp_dir(cls, need_bytes: int = 0) -> str | None:
        """Prefer RAM-backed temp storage for decode input files.

        /dev/shm only helps if it has room for the clip. A container gets
        64 MB unless the operator passes --shm-size, which is less than one
        4K source video, and the write would then fail with ENOSPC partway
        through. Returning None hands the choice to tempfile (disk-backed):
        slower, but the file is only opened by path, so it works the same.

        This duplicates ``cosmos3_serving.generator.media.scratch_dir``, which the
        Generator media paths use -- this module is injected into the vLLM process
        and does not import the serving package. It honors the same COSMOS3_SCRATCH_DIR so one
        setting moves every staging site.
        """
        if cls.SCRATCH_DIR:
            return cls.SCRATCH_DIR
        try:
            stat = os.statvfs("/dev/shm")
        except OSError:
            return None
        if stat.f_bavail * stat.f_frsize >= need_bytes:
            return "/dev/shm"
        return None

    @classmethod
    def _write_temp_input(cls, data: bytes) -> str:
        """Stage ``data`` for the decoder, falling back to disk on ENOSPC.

        ``_get_temp_dir`` probes free space, but the probe is a guess: a
        concurrent request can take the headroom between the statvfs and the
        write. The payload is already in memory here, so unlike the streaming
        encode path a failed attempt is simply retried on disk rather than
        surfacing as a failed request. An explicit operator override is not
        second-guessed -- only an auto-selected /dev/shm falls back.
        """
        preferred = cls._get_temp_dir(len(data))
        try:
            return cls._write_to(data, preferred)
        except OSError as exc:
            if exc.errno != errno.ENOSPC or preferred != "/dev/shm":
                raise
            logger.warning(
                "Staging a %d-byte clip in %s failed with ENOSPC; retrying on disk.",
                len(data),
                preferred,
            )
        return cls._write_to(data, None)

    @classmethod
    def _write_to(cls, data: bytes, temp_dir: str | None) -> str:
        """Write ``data`` to a fresh temp file under ``temp_dir``."""
        fd, path = tempfile.mkstemp(suffix=".mp4", dir=temp_dir)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except BaseException:
            os.unlink(path)
            raise
        return path

    @classmethod
    def get_cuda_stream(cls, device: int | torch.device | None = None):
        """Create a stream for the decoder's CUDA device.

        Generator guardrails can run on another GPU and change the inference
        thread's current device between requests. A process-global cached stream
        can therefore belong to a different CUDA context than the next
        ``SimpleDecoder``. A reused decoder keeps its stream and is never used
        by concurrent calls.
        """
        if device is None:
            device = torch.cuda.current_device()
        return torch.cuda.Stream(device=device)

    @classmethod
    def _nvdec_decode(
        cls,
        data: bytes,
        num_frames: int = -1,
        n_demuxed: int = 0,
        codec: str = "",
        **kwargs,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        """Actual NVDEC decode path. Caller has already routed here for
        a hardware-only codec. Concurrency is bounded by the class
        semaphore; working decoders are reused after successful calls.

        ``n_demuxed`` is the demux-probe ground truth (real packet count
        in mdat, computed during the codec sniff). When ``n_demuxed > 0``
        and ``n_demuxed < len(SimpleDecoder)`` we trim NVDEC's frame
        request to ``n_demuxed`` — this prevents CUVID SIGSEGVs on MP4s
        whose sample table over-claims the trailing frames. ``n_demuxed
        == 0`` means the probe was inconclusive; fall back to trusting
        ``len(SimpleDecoder)``.
        """
        decoder = None
        reusable = False
        sem_acquired = False
        path = None
        sem = None
        try:
            path = cls._write_temp_input(data)

            gpu_id = torch.cuda.current_device()
            use_cvcuda = bool(kwargs.get("use_cvcuda", False))

            logger.info(
                "[COSMOS3_REQ] use_cvcuda=%s", use_cvcuda,
                )

            sem = cls._get_semaphore()
            sem.acquire()
            sem_acquired = True

            try:
                decoder, cuda_stream, decoder_gpu, decoder_cvcuda, decoder_codec = (
                    cls._idle_decoders.get_nowait()
                )
                if (decoder_gpu, decoder_cvcuda, decoder_codec) != (gpu_id, use_cvcuda, codec):
                    decoder = None
                else:
                    try:
                        with torch.cuda.stream(cuda_stream):
                            decoder.reconfigure_decoder(path)
                    except Exception:
                        decoder = None
            except Empty:
                pass
            if decoder is None:
                cuda_stream = cls.get_cuda_stream(gpu_id)
                with torch.cuda.stream(cuda_stream):
                    decoder = cls._create_decoder(
                        path, gpu_id, cuda_stream.cuda_stream, use_cvcuda, codec=codec
                    )

            with torch.cuda.stream(cuda_stream):
                total_frames_num = len(decoder)
                meta = decoder.get_stream_metadata()
                original_fps = meta.average_fps

                # Trim to the demux probe's count when it disagrees with
                # the decoder's claim. The probe is grounded in actual
                # mdat content; len(decoder) is grounded in the sample
                # table (which can over-claim).
                if 0 < n_demuxed < total_frames_num:
                    logger.info(
                        "[COSMOS3_REQ] NVDEC frame-count mismatch: container "
                        "claims %d frames, demuxer counted %d — trimming "
                        "to %d to avoid CUVID SIGSEGV on phantom frames",
                        total_frames_num, n_demuxed, n_demuxed,
                    )
                    total_frames_num = n_demuxed

                duration = (
                    total_frames_num / original_fps if original_fps > 0 else 0
                )

                if total_frames_num <= 0:
                    raise ValueError("Could not read any frames from the input video")

                target_fps = kwargs.get("fps")
                requested_num_frames = num_frames  # save before we mutate
                fps_based = False
                if target_fps is not None and target_fps > 0 and target_fps > original_fps:
                    raise ValueError(
                        f"Target fps ({target_fps}) must be <= original fps ({original_fps})."
                    )
                if target_fps is not None and target_fps > 0:
                    fps_based = True
                    n_from_fps = max(1, int(total_frames_num * target_fps / original_fps))
                    num_frames = (
                        min(num_frames, n_from_fps) if num_frames != -1 else n_from_fps
                    )

                frame_selection = kwargs.get("frame_selection", "sample")
                if frame_selection not in {"sample", "first", "last"}:
                    raise ValueError(
                        "frame_selection must be 'sample', 'first', or 'last'"
                    )

                aligned_max = total_frames_num - cls.DELETE_LAST_FRAMES
                # A verified two-frame clip is one complete Qwen temporal patch.
                # Trimming either frame makes an otherwise valid video unusable.
                if aligned_max < 1 or (total_frames_num == 2 and n_demuxed == 2):
                    aligned_max = total_frames_num
                full_read = num_frames == -1 or aligned_max <= num_frames
                if full_read:
                    num_frames = aligned_max
                    frame_idx = list(range(0, num_frames))
                elif frame_selection == "first":
                    frame_idx = list(range(0, num_frames))
                elif frame_selection == "last":
                    frame_idx = list(range(aligned_max - num_frames, aligned_max))
                else:
                    frame_idx = np.linspace(
                        0, aligned_max - 1, num_frames, dtype=int
                    ).tolist()

                # Log the sampling decision so operators can trace exactly
                # how (requested num_frames, target_fps) turned into (actual
                # frame_idx list). Useful when benchmarking different
                # (num_frames, fps) combos and comparing against each other.
                if _VERBOSE_VIDEO:
                    logger.info(
                        "[COSMOS3_REQ] sampling: requested num_frames=%s target_fps=%s "
                        "original_fps=%.2f total_frames=%d -> "
                        "actual num_frames=%d indices=[%d..%d step~%.2f] "
                        "path=%s",
                        requested_num_frames,
                        target_fps if target_fps is not None else "<unset>",
                        original_fps, total_frames_num,
                        len(frame_idx),
                        frame_idx[0], frame_idx[-1],
                        (frame_idx[-1] - frame_idx[0]) / max(1, len(frame_idx) - 1),
                        "full_read" if full_read
                        else ("fps_based" if fps_based else "num_frames_based"),
                    )

                w, h = meta.width, meta.height
                if w > cls._max_video_width or h > cls._max_video_height:
                    raise ValueError(
                        f"Video resolution {w}x{h} exceeds maximum "
                        f"{cls._max_video_width}x{cls._max_video_height}"
                    )
                total_pixels = w * h * num_frames
                if total_pixels > cls._max_total_pixels:
                    max_frames = cls._max_total_pixels // (w * h)
                    raise ValueError(
                        f"Video total pixels ({total_pixels:,} = {w}x{h}x{num_frames}) "
                        f"exceeds maximum ({cls._max_total_pixels:,}). "
                        f"For {w}x{h} the max supported frames is {max_frames}."
                    )

                chunk = int(kwargs.get("map_chunk_size", cls.DEFAULT_MAP_CHUNK_SIZE))
                discard_frames = bool(kwargs.get("discard_frames", False))
                out_cpu: list = []

                # MPEG-4 Part 2 keeps its final B-frame delayed. PyNvVideoCodec
                # can seek to that frame directly, but a forward indexed batch
                # ending there returns one fewer frame and its Python wrapper
                # raises IndexError. Prefetch the final requested frame before
                # forward decoding, then append it in the original order.
                decode_frame_idx = frame_idx
                prefetched_last: list[Any] = []
                if (
                    codec == "mpeg4"
                    and len(frame_idx) > 1
                    and frame_idx[-1] == aligned_max - 1
                ):
                    prefetched_last = cls._get_batch_frames_by_index(
                        decoder, [frame_idx[-1]]
                    )
                    decode_frame_idx = frame_idx[:-1]

                if discard_frames:
                    # Generator-side validation needs to prove every frame is
                    # decodable, but retaining a complete 4K input can consume
                    # tens of GB. Decode each chunk synchronously and release it.
                    for i in range(0, len(decode_frame_idx), chunk):
                        sub_idx = decode_frame_idx[i : i + chunk]
                        cls._get_batch_frames_by_index(decoder, sub_idx)
                    frames = np.empty((0, h, w, 3), dtype=np.uint8)
                elif use_cvcuda:
                    import cvcuda

                    def _to_rgb_cpu(decoded_frames: list[Any]) -> Any:
                        torch_tensor = torch.stack(
                            [torch.from_dlpack(f) for f in decoded_frames]
                        )
                        nv12_tensor = cvcuda.as_tensor(
                            torch_tensor.unsqueeze(-1), "NHWC"
                        )
                        rgb_tensor = cvcuda.cvtcolor(
                            nv12_tensor,
                            cvcuda.ColorConversion.YUV2RGB_NV12,
                            stream=cvcuda.as_stream(cuda_stream),
                        )
                        return torch.as_tensor(
                            rgb_tensor.cuda(), device="cuda"
                        ).cpu()

                    prefetched_last_cpu = (
                        _to_rgb_cpu(prefetched_last) if prefetched_last else None
                    )
                    for i in range(0, len(decode_frame_idx), chunk):
                        sub_idx = decode_frame_idx[i : i + chunk]
                        decoded_frames = cls._get_batch_frames_by_index(
                            decoder, sub_idx
                        )
                        out_cpu.append(_to_rgb_cpu(decoded_frames))
                    if prefetched_last_cpu is not None:
                        out_cpu.append(prefetched_last_cpu)
                    frames = torch.cat(out_cpu).numpy()
                else:
                    # Stack each decoded chunk on the GPU and queue one
                    # asynchronous copy into a single pinned host array. PyNv
                    # reuses its frame buffers on the next call; that call runs
                    # on the same stream, after the stack has read them.
                    out: Any = None

                    def _copy_to_host(decoded_frames: list[Any], start: int) -> None:
                        nonlocal out
                        batch = torch.stack([torch.from_dlpack(f) for f in decoded_frames])
                        if out is None:
                            out = torch.empty(
                                (len(frame_idx), *batch.shape[1:]),
                                dtype=batch.dtype,
                                pin_memory=True,
                            )
                        out[start : start + len(batch)].copy_(batch, non_blocking=True)

                    if prefetched_last:
                        _copy_to_host(prefetched_last, len(decode_frame_idx))
                    for i in range(0, len(decode_frame_idx), chunk):
                        sub_idx = decode_frame_idx[i : i + chunk]
                        decoded_frames = cls._get_batch_frames_by_index(
                            decoder, sub_idx
                        )
                        _copy_to_host(decoded_frames, i)
                    # The frames must be on the host before they are returned.
                    cuda_stream.synchronize()
                    frames = out.numpy()
            reusable = True
        except ValueError:
            raise
        except Exception as e:
            logger.error("Error during loading video using PyNVVideoBackend: %s", str(e))
            if "Error code : 2\n" in str(e):
                raise RuntimeError(
                    "NVDEC ran out of GPU memory while decoding video. "
                    "Reduce decoder concurrency or reserve more GPU memory "
                    "for video decoding."
                ) from e
            raise ValueError(
                f"Video resolution or format not supported on this GPU. Error: {e}."
            ) from e
        finally:
            # Never reuse a decoder after a failed decode. The decoder and its
            # slot are returned first: removing the input file needs neither.
            if decoder is not None:
                if reusable:
                    cls._idle_decoders.put((decoder, cuda_stream, gpu_id, use_cvcuda, codec))
                else:
                    del decoder
                    torch.cuda.empty_cache()
            if sem_acquired and sem is not None:
                sem.release()
            try:
                if path is not None:
                    os.remove(path)
            except (NameError, FileNotFoundError):
                pass

        metadata = {
            "total_num_frames": total_frames_num,
            "width": w,
            "height": h,
            "fps": original_fps,
            "duration": duration,
            "video_backend": "pynvvc",
            "frames_indices": frame_idx,
            "do_sample_frames": False,
        }
        if _VERBOSE_VIDEO:
            # Estimate what Qwen3-VL's transformers.smart_resize will do
            # to these frames. Constants below match
            # transformers.models.qwen3_vl.video_processing_qwen3_vl.smart_resize:
            #   factor=16, temporal_factor=2, max_pixels = 25_165_824.
            # This is a downstream step we don't run here (it happens in
            # the HF processor after this backend returns), but exposing
            # the expected downscaling makes it possible to compare
            # (num_frames, fps) combos on an apples-to-apples basis — see
            # https://github.com/huggingface/transformers/blob/v5.9.0/
            #   src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py
            _t_factor = 2
            _factor = 16
            _max_pixels = 25_165_824
            n_out = len(frame_idx)
            fh, fw = frames.shape[1], frames.shape[2] if frames.ndim >= 3 else (0, 0)
            t_bar = math.ceil(n_out / _t_factor) * _t_factor
            _resize_note = "no-op (fits budget)"
            _est_h, _est_w = fh, fw
            _est_beta = 1.0
            if fh > 0 and fw > 0 and t_bar * fh * fw > _max_pixels:
                _est_beta = math.sqrt((n_out * fh * fw) / _max_pixels)
                _est_h = int(round(fh / _est_beta / _factor)) * _factor
                _est_w = int(round(fw / _est_beta / _factor)) * _factor
                _resize_note = (
                    f"DOWNSCALE beta={_est_beta:.2f} "
                    f"({fh}x{fw} -> {_est_h}x{_est_w})"
                )
            _in_px = n_out * fh * fw
            _out_px = n_out * _est_h * _est_w
            logger.info(
                "[COSMOS3_REQ] NVDEC done: shape=%s sampled=%d/%d at "
                "original_fps=%.2f duration=%.2fs | "
                "downstream_smart_resize: %s in_pixels=%d out_pixels=%d "
                "(%.1f%% of budget %d)",
                getattr(frames, "shape", None), len(frame_idx), total_frames_num,
                original_fps, duration,
                _resize_note, _in_px, _out_px,
                100.0 * _out_px / _max_pixels, _max_pixels,
            )
        return frames, metadata

    @classmethod
    def decode_generator_video(
        cls,
        path: str,
        *,
        max_frames: int = -1,
        keep: str = "first",
        validate_only: bool = False,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        """Decode generator input through the reasoner's licensed NVDEC path.

        PyAV remains responsible for codec/container sniffing only. This entry
        point is intentionally limited to the hardware-only codecs whose
        software decoders are stripped from the image's FFmpeg build. Unknown
        codecs never reach NVDEC merely because their container looks valid.
        """
        if max_frames == 0 or max_frames < -1:
            raise ValueError("max_frames must be -1 or a positive integer")
        if keep not in {"first", "last"}:
            raise ValueError("keep must be either 'first' or 'last'")

        data = Path(path).read_bytes()
        codec, container, n_demuxed = cls._sniff_codec_and_container(data)
        if codec not in cls.HW_ONLY_CODECS:
            raise ValueError(
                f"NVDEC fallback does not support codec {codec or '<unknown>'!r}."
            )
        if container not in cls.HW_OK_CONTAINERS:
            raise ValueError(
                "Unsupported codec/container combination: "
                f"codec={codec!r} container={container!r}."
            )

        # Match the registered request router's emergency switch. Generator
        # endpoints call this helper directly after a decoder-less PyAV probe,
        # so they must not bypass the operator's explicit NVDEC shutdown.
        if _read_bool_env("COSMOS3_DISABLE_HW_DECODING"):
            raise ValueError(
                f"Hardware decoding is disabled and codec {codec!r} "
                "has no software fallback."
            )

        return cls._nvdec_decode(
            data,
            num_frames=max_frames,
            n_demuxed=n_demuxed,
            codec=codec,
            frame_selection=keep,
            discard_frames=validate_only,
        )

    # ---- Routing entry point (the registered VIDEO_LOADER_REGISTRY hook) ----

    @classmethod
    def load_bytes(
        cls,
        data: bytes,
        num_frames: int = -1,
        **kwargs,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        """Codec-aware dispatch.

        H.264 / H.265 / MPEG-4 Part 2 in canonical containers go to NVDEC.
        VP8 / VP9 / AV1 delegate to the upstream "opencv" backend. Anything
        else raises ValueError before either decoder is invoked.
        """
        pool = _decode_pool()
        if pool is not None:
            return pool.decode(data, num_frames, kwargs)
        _t_total = time.perf_counter() if _read_bool_env("COSMOS3_VIDEO_PERF_LOG") else 0.0

        # Surface every kwarg the request handed us so operators can verify
        # (via logs) that media_io_kwargs.video.fps / .num_frames / etc.
        # actually flowed end-to-end from request body to this backend.
        # Gated behind COSMOS3_VERBOSE_VIDEO_LOG=1.
        if _VERBOSE_VIDEO:
            logger.info(
                "[COSMOS3_REQ] PyNVVideoBackend.load_bytes ENTER size=%d "
                "num_frames=%s kwargs=%s",
                len(data), num_frames,
                {k: v for k, v in kwargs.items() if k != "data"},
            )

        _t_sniff = time.perf_counter() if _read_bool_env("COSMOS3_VIDEO_PERF_LOG") else 0.0
        codec, container, n_demuxed = cls._sniff_codec_and_container(data)
        _perf_log(
            "video_sniff",
            _t_sniff,
            codec=(codec or "?"),
            container=(container or "?").replace(" ", ""),
            demuxed=n_demuxed,
            bytes=len(data),
        )
        if _VERBOSE_VIDEO:
            logger.info(
                "[COSMOS3_REQ] sniff: codec=%s container=%s demuxed_packets=%d",
                codec or "<unknown>", container or "<unknown>", n_demuxed,
            )

        if codec in cls.HW_ONLY_CODECS:
            if container not in cls.HW_OK_CONTAINERS:
                logger.warning(
                    "[COSMOS3_REQ] route=REJECT codec=%s container=%s "
                    "(hardware-only codec in unsupported container)",
                    codec, container,
                )
                raise ValueError(
                    f"Unsupported codec/container combination: "
                    f"codec={codec!r} container={container!r}."
                )

            # Operator emergency switch — disable the hardware route, not the
            # routing policy. Hardware-only codecs must fail here instead of
            # silently crossing into an unavailable/unapproved CPU decoder.
            if _read_bool_env("COSMOS3_DISABLE_HW_DECODING"):
                logger.warning(
                    "[COSMOS3_REQ] route=REJECT codec=%s container=%s "
                    "(COSMOS3_DISABLE_HW_DECODING=1; no software fallback)",
                    codec, container,
                )
                raise ValueError(
                    f"Hardware decoding is disabled and codec {codec!r} "
                    "has no software fallback."
                )

            if _VERBOSE_VIDEO:
                logger.info(
                    "[COSMOS3_REQ] route=NVDEC (hardware-only codec %s "
                    "in supported container %s)", codec, container,
                )
            _t_dec = time.perf_counter() if _read_bool_env("COSMOS3_VIDEO_PERF_LOG") else 0.0
            result = cls._nvdec_decode(
                data,
                num_frames=num_frames,
                n_demuxed=n_demuxed,
                codec=codec,
                **kwargs,
            )
            _perf_log(
                "video_nvdec_decode",
                _t_dec,
                codec=codec,
                bytes=len(data),
                out_frames=(int(result[0].shape[0]) if hasattr(result[0], "shape") else -1),
            )
            _perf_log("video_load_bytes_total", _t_total, route="nvdec", codec=codec)
            return result

        if codec in cls.SOFTWARE_CODECS:
            if container not in cls.SOFTWARE_OK_CONTAINERS:
                logger.warning(
                    "[COSMOS3_REQ] route=REJECT codec=%s container=%s "
                    "(software codec in unsupported container)",
                    codec, container,
                )
                raise ValueError(
                    f"Unsupported codec/container combination: "
                    f"codec={codec!r} container={container!r}."
                )

            # This is the only path into OpenCV. Keeping it as an explicit
            # membership check prevents bundled OpenCV decoders or future
            # libavcodec additions from widening the image's media contract.
            if _VERBOSE_VIDEO:
                logger.info(
                    "[COSMOS3_REQ] route=CPU/opencv (approved software codec %s)",
                    codec,
                )
            cpu_loader = VIDEO_LOADER_REGISTRY.load("opencv")
            result = cpu_loader.load_bytes(data, num_frames=num_frames, **kwargs)
            _perf_log("video_load_bytes_total", _t_total, route="cpu", codec=codec)
            return result

        if codec:
            logger.warning(
                "[COSMOS3_REQ] route=REJECT codec=%s container=%s "
                "(codec is outside the explicit allow-list)",
                codec, container,
            )
            raise ValueError(
                f"Unsupported video codec {codec!r}; supported codecs are "
                "h264/hevc/mpeg4 (NVDEC) and vp8/vp9/av1 (software)."
            )

        logger.warning(
            "[COSMOS3_REQ] route=REJECT codec=<unknown> container=%s "
            "(codec identification is required)",
            container or "<unknown>",
        )
        raise ValueError(
            "Unsupported or malformed video input "
            "(failed to identify an approved video codec)."
        )


# ----------------------------------------------------------------------------
# COSMOS3_VIDEO_DECODE_PROCESSES > 1: decode in worker processes that share the GPU
# through CUDA MPS (the reasoner starts the MPS daemon and sets
# CUDA_MPS_PIPE_DIRECTORY). One process is capped by the GIL (packet scan,
# DLPack wrapping, copy submits) well before NVDEC is busy; each worker runs
# the in-process decoder above with its own decoder slots. Frames come back in
# a memfd that this process maps, so they are not copied again here.
# ----------------------------------------------------------------------------

# Smaller outputs are pickled; larger ones go through a memfd.
_INLINE_FRAME_BYTES = 1 << 20

_pool: "_DecodePool | None" = None
_pool_lock = Lock()


def _decode_pool() -> "_DecodePool | None":
    global _pool
    if _pool is not None:
        return _pool
    processes = int(os.environ.get("COSMOS3_VIDEO_DECODE_PROCESSES", "1"))
    if processes == 1:
        return None
    if not os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        raise RuntimeError(
            f"COSMOS3_VIDEO_DECODE_PROCESSES={processes} requires the CUDA MPS daemon "
            "started by the reasoner launcher (CUDA_MPS_PIPE_DIRECTORY is unset)."
        )
    with _pool_lock:
        if _pool is None:
            _pool = _DecodePool(processes)
    return _pool


class _DecodePool:
    def __init__(self, processes: int):
        threads = max(
            1, int(os.environ.get("VLLM_MEDIA_LOADING_THREAD_COUNT", "16")) // processes
        )
        context = multiprocessing.get_context("spawn")
        self._workers = [_DecodeWorker(context, threads) for _ in range(processes)]
        # Runs before multiprocessing stops the workers, so they are not restarted.
        atexit.register(lambda: [setattr(w, "closing", True) for w in self._workers])
        self._lock = Lock()
        self._next_id = 0
        logger.info(
            "[COSMOS3_BOOT] PyNVVideoBackend: decoding in %d MPS worker processes, "
            "%d threads each", processes, threads,
        )

    def decode(self, data: bytes, num_frames: int, kwargs: dict[str, Any]):
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
            worker = min(self._workers, key=lambda w: len(w.pending))
        return worker.submit(request_id, (data, num_frames, kwargs)).result()


class _DecodeWorker:
    """One worker process; a reader thread resolves its requests and restarts it if it dies."""

    def __init__(self, context, threads: int):
        self._context = context
        self._threads = threads
        self._lock = Lock()
        self.pending: dict[int, Future] = {}
        self.closing = False
        self._start()

    def _start(self) -> None:
        conn, child_conn = self._context.Pipe()
        process = self._context.Process(
            target=_decode_worker_main, args=(child_conn, self._threads), daemon=True
        )
        process.start()
        child_conn.close()
        self._conn = conn
        threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def submit(self, request_id: int, request: tuple) -> Future:
        future: Future = Future()
        with self._lock:
            self._conn.send((request_id, *request))
            self.pending[request_id] = future
        return future

    def _read(self, conn) -> None:
        try:
            while True:
                request_id, kind, payload = conn.recv()
                if kind == "memfd":
                    shape, dtype, metadata = payload
                    fd = reduction.recv_handle(conn)
                    try:
                        mapped = mmap.mmap(fd, math.prod(shape) * np.dtype(dtype).itemsize)
                    finally:
                        os.close(fd)
                    payload = (np.frombuffer(mapped, dtype=dtype).reshape(shape), metadata)
                with self._lock:
                    future = self.pending.pop(request_id)
                if kind == "error":
                    future.set_exception(payload)
                else:
                    future.set_result(payload)
        except (EOFError, OSError):
            pass
        with self._lock:
            failed, self.pending = self.pending, {}
            if not self.closing:
                logger.error(
                    "[COSMOS3_REQ] video decode worker exited; failing %d requests and "
                    "restarting it", len(failed),
                )
                self._start()
        for future in failed.values():
            future.set_exception(RuntimeError("Video decode worker process exited."))


def _decode_worker_main(conn, threads: int) -> None:
    os.environ["COSMOS3_VIDEO_DECODE_PROCESSES"] = "1"  # decode here, never forward again
    send_lock = Lock()

    def run(request_id: int, data: bytes, num_frames: int, kwargs: dict[str, Any]) -> None:
        fd = None
        try:
            frames, metadata = PyNVVideoBackend.load_bytes(data, num_frames=num_frames, **kwargs)
            if frames.nbytes < _INLINE_FRAME_BYTES:
                message = (request_id, "frames", (frames, metadata))
            else:
                fd = os.memfd_create("cosmos3-video-frames", os.MFD_CLOEXEC)
                os.ftruncate(fd, frames.nbytes)
                with mmap.mmap(fd, frames.nbytes) as mapped:
                    np.copyto(np.frombuffer(mapped, dtype=frames.dtype).reshape(frames.shape), frames)
                message = (request_id, "memfd", (frames.shape, frames.dtype.str, metadata))
        except Exception as exc:
            if fd is not None:
                os.close(fd)
                fd = None
            try:
                pickle.loads(pickle.dumps(exc))
            except Exception:
                exc = RuntimeError(f"{type(exc).__name__}: {exc}")
            message = (request_id, "error", exc)
        try:
            with send_lock:
                conn.send(message)
                if fd is not None:
                    reduction.send_handle(conn, fd, os.getppid())
        finally:
            if fd is not None:
                os.close(fd)

    with ThreadPoolExecutor(max_workers=threads) as executor:
        while True:
            try:
                request = conn.recv()
            except EOFError:
                return
            executor.submit(run, *request)
