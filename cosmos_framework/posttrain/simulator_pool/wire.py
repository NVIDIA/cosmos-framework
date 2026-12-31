# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Stdlib-only wire framing, RCB1 transport helpers, TCP keepalive, and shared verdict validation for SimPool.

Zero third-party dependencies so the Broker runs inside stock ``python:3.12-slim`` and GPU Workers run inside any
official simulator image without extra package installations.
"""

from __future__ import annotations

import base64
import io
import json
import socket
import struct
import urllib.parse
from typing import Any

# Binary worker reply frame: b"SPW1" + uint32 LE header length + UTF-8 JSON header + raw response body bytes.
# Eliminates base64 CPU/memory/bandwidth overhead (~33% inflation + 3x copies) on large RCB1 observations.
SPW1_MAGIC = b"SPW1"
SPW1_CONTENT_TYPE = "application/x-simpool-spw1"
SPW1_MAX_HEADER_BYTES = 1 * 1024 * 1024

# Header names forwarded transparently across the pure-EAI reverse-poll data plane.
IMAGE_ENCODING_HEADER = "X-EAI-Image-Encoding"
ACTION_SEQ_HEADER = "X-SimPool-Action-Seq"


def tcp_keepalive_options(*, idle_s: int = 60, interval_s: int = 30, count: int = 5) -> list[tuple[int, int, int]]:
    """Portable TCP keepalive socket options preventing silent NAT/gateway drops during slow robot moves."""
    opts: list[tuple[int, int, int]] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if hasattr(socket, "TCP_KEEPIDLE"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, idle_s))
    elif hasattr(socket, "TCP_KEEPALIVE"):  # macOS
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, idle_s))
    if hasattr(socket, "TCP_KEEPINTVL"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, interval_s))
    if hasattr(socket, "TCP_KEEPCNT"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, count))
    return opts


def apply_tcp_keepalive(sock: socket.socket | None, *, idle_s: int = 60, interval_s: int = 30, count: int = 5) -> None:
    """Best-effort TCP keepalive configuration on an existing socket (ignores non-TCP sockets)."""
    if sock is None:
        return
    for level, opt, val in tcp_keepalive_options(idle_s=idle_s, interval_s=interval_s, count=count):
        try:
            sock.setsockopt(level, opt, val)
        except OSError:
            pass


def is_safe_http_subpath(path: str) -> bool:
    """True iff ``path`` starts with ``/`` and has no literal or percent-encoded traversal or backslash."""
    if not path.startswith("/") or "\\" in path or "//" in path or "%2f" in path.lower() or "%5c" in path.lower():
        return False
    decoded = urllib.parse.unquote(path)
    if not decoded.startswith("/") or "\\" in decoded or "//" in decoded:
        return False
    parts = decoded.split("/")
    return ".." not in parts and "." not in parts


def encode_worker_reply(cmd_id: str, result: dict[str, Any]) -> tuple[str, bytes]:
    """Serialize ``(cmd_id, result)`` as raw binary ``SPW1`` when ``result`` carries ``_body_bytes``, else JSON."""
    raw_body = result.get("_body_bytes")
    if isinstance(raw_body, (bytes, bytearray, memoryview)):
        body_bytes = bytes(raw_body)
        meta_result = {k: v for k, v in result.items() if k not in ("_body_bytes", "body_b64")}
        meta_result["_spw1_len"] = len(body_bytes)
        header = json.dumps({"cmd_id": cmd_id, "result": meta_result}, separators=(",", ":")).encode("utf-8")
        if len(header) > SPW1_MAX_HEADER_BYTES:
            raise ValueError(f"SPW1 header exceeds {SPW1_MAX_HEADER_BYTES} bytes")
        return SPW1_CONTENT_TYPE, b"".join((SPW1_MAGIC, struct.pack("<I", len(header)), header, body_bytes))
    return "application/json", json.dumps({"cmd_id": cmd_id, "result": result}).encode("utf-8")


def decode_worker_reply(content_type: str, raw: bytes) -> tuple[str, dict[str, Any]]:
    """Decode a ``POST /worker/reply`` body in either binary ``SPW1`` or legacy JSON format."""
    ctype = (content_type or "").split(";", 1)[0].strip().lower()
    if ctype == SPW1_CONTENT_TYPE or raw[:4] == SPW1_MAGIC:
        if len(raw) < 8 or raw[:4] != SPW1_MAGIC:
            raise ValueError("malformed SPW1 reply: truncated or invalid magic")
        hdr_len = struct.unpack("<I", raw[4:8])[0]
        if hdr_len == 0 or hdr_len > min(SPW1_MAX_HEADER_BYTES, len(raw) - 8):
            raise ValueError(f"malformed SPW1 reply: invalid header length {hdr_len}")
        payload = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("malformed SPW1 reply: header must be a JSON object")
        cmd_id = str(payload.get("cmd_id") or "")
        result = payload.get("result")
        if not cmd_id or not isinstance(result, dict):
            raise ValueError("malformed SPW1 reply: cmd_id and result object are required")
        body_bytes = raw[8 + hdr_len :]
        expected_len = result.pop("_spw1_len", None)
        if expected_len is not None and (type(expected_len) is not int or expected_len != len(body_bytes)):
            raise ValueError(f"malformed SPW1 reply: body length mismatch ({len(body_bytes)} != {expected_len})")
        result = {**result, "_body_bytes": body_bytes}
        return cmd_id, result
    payload = json.loads(raw.decode("utf-8")) if raw else {}
    if not isinstance(payload, dict):
        raise ValueError("worker reply body must be a JSON object")
    cmd_id = str(payload.get("cmd_id") or "")
    result = payload.get("result")
    if not cmd_id or not isinstance(result, dict):
        raise ValueError("worker reply requires cmd_id and result object")
    return cmd_id, result


def reply_body_bytes(reply: dict[str, Any]) -> bytes:
    """Extract raw HTTP response bytes from a decoded worker reply (``SPW1`` raw bytes or legacy ``body_b64``)."""
    raw = reply.get("_body_bytes")
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    b64 = reply.get("body_b64")
    if isinstance(b64, str) and b64:
        return base64.b64decode(b64)
    return b""


def invalid_native_reason(payload: dict[str, Any]) -> str | None:
    """Shared release-verdict validation used identically by both worker and broker.

    Accepts valid older worker replies that omit ``infra_error`` on success, and rejects any non-zero
    ``finalize_rc``, missing ``has_final``, non-zero ``infra_error``, or explicit ``ok=False``.
    """
    finalize_rc, infra = payload.get("finalize_rc"), payload.get("infra_error", 0)
    if type(finalize_rc) is not int or finalize_rc != 0:
        detail = f"finalize-sim failed or unreported (finalize_rc={finalize_rc!r})"
    elif payload.get("has_final") is not True:
        detail = f"finalize-sim reported no verdict (has_final={payload.get('has_final')!r})"
    elif type(infra) is not int or infra != 0:
        detail = f"finalize-sim reported an infrastructure error (infra_error={infra!r})"
    elif payload.get("ok") is False:
        detail = "finalize-sim reported ok=false"
    else:
        return None
    error = payload.get("error")
    return error if isinstance(error, str) and error else detail


def inspect_rcb1_meta(raw: bytes) -> tuple[dict[str, Any] | None, bool]:
    """Validate an ``application/x-rcb1`` binary frame structure and return ``(meta, valid)`` without copying blobs."""
    if len(raw) < 8 or raw[:4] != b"RCB1":
        return None, False
    hdr_len = int.from_bytes(raw[4:8], "little")
    if hdr_len <= 0 or hdr_len > min(8 * 1024 * 1024, len(raw) - 8):
        return None, False
    try:
        header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None, False
    if not isinstance(header, dict) or header.get("v") != 1:
        return None, False
    meta = header.get("meta")
    parts = header.get("parts")
    if not isinstance(meta, dict) or not isinstance(parts, list):
        return None, False
    total = 8 + hdr_len
    for part in parts:
        if not isinstance(part, dict):
            return None, False
        plen = part.get("len")
        if type(plen) is not int or plen < 0:
            return None, False
        total += plen
    if total != len(raw):
        return None, False
    return meta, True


def parse_image_encoding_header(header: str | None) -> tuple[str, int]:
    """Parse ``X-EAI-Image-Encoding`` (e.g. ``jpeg;q=90`` -> ``('jpeg', 90)``; empty/raw -> ``('raw', 90)``)."""
    if not header or not header.strip():
        return "raw", 90
    tokens = [tok.strip() for tok in header.strip().split(";") if tok.strip()]
    enc = tokens[0].lower() if tokens else "raw"
    if enc in ("raw", "array", "none"):
        return "raw", 90
    if enc not in ("jpeg", "jpg"):
        return "raw", 90
    quality = 90
    for tok in tokens[1:]:
        key, sep, val = tok.partition("=")
        if sep and key.strip().lower() in ("q", "quality"):
            try:
                parsed = int(val.strip())
                if 1 <= parsed <= 95:
                    quality = parsed
            except ValueError:
                pass
    return "jpeg", quality


def transcode_rcb1_bytes_to_jpeg(raw: bytes, quality: int = 90) -> bytes:
    """Transcode raw ``last/<cam>`` RGB array parts inside a valid ``RCB1`` frame into standard ``jpeg`` parts.

    No-op (zero copy) when ``last/<cam>`` parts are already ``jpeg`` (e.g. encoded natively by ``rcb_limited.py``)
    or when Pillow is unavailable. Preserves all other parts (``frames/``, ``last_depth/``, ``proprio``, etc.) intact.
    """
    if len(raw) < 8 or raw[:4] != b"RCB1":
        return raw
    hdr_len = int.from_bytes(raw[4:8], "little")
    if hdr_len <= 0 or hdr_len > len(raw) - 8:
        return raw
    try:
        header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return raw
    parts = header.get("parts")
    if not isinstance(parts, list):
        return raw
    needs_transcode = any(
        isinstance(p, dict)
        and isinstance(p.get("name"), str)
        and p["name"].startswith("last/")
        and p.get("kind") == "array"
        and p.get("dtype") == "uint8"
        and isinstance(p.get("shape"), list)
        and len(p["shape"]) == 3
        and p["shape"][2] == 3
        for p in parts
    )
    if not needs_transcode:
        return raw
    try:
        from PIL import Image
    except ImportError:
        return raw

    new_parts: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    cursor = 8 + hdr_len
    for part in parts:
        plen = int(part["len"])
        blob = raw[cursor : cursor + plen]
        cursor += plen
        name = part.get("name")
        if (
            isinstance(name, str)
            and name.startswith("last/")
            and part.get("kind") == "array"
            and part.get("dtype") == "uint8"
            and isinstance(part.get("shape"), list)
            and len(part["shape"]) == 3
            and part["shape"][2] == 3
        ):
            h, w, c = int(part["shape"][0]), int(part["shape"][1]), int(part["shape"][2])
            if h > 0 and w > 0 and c == 3 and len(blob) == h * w * 3:
                buf = io.BytesIO()
                Image.frombytes("RGB", (w, h), blob).save(buf, format="JPEG", quality=int(quality))
                jpeg_bytes = buf.getvalue()
                new_parts.append(
                    {"name": name, "kind": "jpeg", "len": len(jpeg_bytes), "shape": [h, w, 3], "quality": int(quality)}
                )
                blobs.append(jpeg_bytes)
                continue
        new_parts.append(dict(part))
        blobs.append(blob)
    if cursor != len(raw):
        return raw
    new_hdr = json.dumps({"v": 1, "meta": header.get("meta") or {}, "parts": new_parts}, separators=(",", ":")).encode(
        "utf-8"
    )
    return b"".join((b"RCB1", struct.pack("<I", len(new_hdr)), new_hdr, *blobs))
