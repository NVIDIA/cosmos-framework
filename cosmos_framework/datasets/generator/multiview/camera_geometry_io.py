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

"""Optional sidecar IO. Missing objects preserve RGB; corrupt members skip the clip.

WebDataset pose / F-theta / rig sibling tars use ``RetryingStream``, the same
object-store path as RGB and radar. A GCS stall, absent sibling, or malformed
pose / F-theta / rig member skips the clip instead of killing the DataLoader
worker. Lance sidecars keep their range-read client.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit

from botocore.exceptions import ClientError

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.datasets.generator.multiview.camera_geometry import (
    SOURCE_CALIBRATION_ERROR_KEY,
    SOURCE_GEOMETRY_KEY,
    SOURCE_RIG_JSON_KEY,
    CameraGeometrySource,
    read_camera_sidecars,
)
from cosmos_framework.datasets.generator.multiview.camera_geometry_native import (
    MADS_FULL_FRAME_EXPORT,
    parse_ftheta_intrinsic_tar,
    parse_pose_entries,
)
from cosmos_framework.datasets.generator.multiview.sensor_rig import parse_sensor_rig
from cosmos_framework.runtime.io.easy_io import get_file_backend
from cosmos_framework.runtime.io.stream import RetryingStream, record_external_read
from cosmos_framework.runtime.io.transient_retry import is_retryable_exception
from cosmos_framework.runtime.logging import log

# Sibling roles :class:`LoadMadsCameraGeometry` can bind, and the member suffix
# each one is indexed by. Pose shards run to hundreds of MB while the rig fits in
# one GET, so a reader that only wants the rig asks for ``RIG_ONLY_ROLES``.
SIBLING_ROLES: dict[str, str] = {
    "pose": ".tar",
    "ftheta_intrinsic": ".tar",
    "rig_json": ".json",
}
ALL_GEOMETRY_ROLES: tuple[str, ...] = tuple(SIBLING_ROLES)
RIG_ONLY_ROLES: tuple[str, ...] = ("rig_json",)
# Roles that feed per-camera geometry, as opposed to the rig alone.
_CAMERA_ROLES: frozenset[str] = frozenset({"pose", "ftheta_intrinsic"})


def geometry_sample_key(member_name: str) -> str:
    """WebDataset sample key for one tar member: dots in the key become hyphens."""
    return "-".join(Path(member_name).name.split(".")[:-1])


def _open_optional(uri: str, client: Any, offset: int = 0, length: int | None = None) -> BinaryIO | None:
    """Open an optional object or member range, masking only confirmed absence."""
    parsed = urlsplit(uri)
    try:
        if parsed.scheme in {"s3", "gs"}:
            kwargs: dict[str, Any] = {"Bucket": parsed.netloc, "Key": parsed.path.lstrip("/")}
            if length is not None:
                kwargs["Range"] = f"bytes={offset}-{offset + length - 1}"
            response = client.get_object(**kwargs)
            if length is not None and response.get("ContentLength") != length:
                response["Body"].close()
                raise ValueError(f"Incorrect sidecar range response for {uri}")
            return response["Body"]
        if parsed.scheme not in {"", "file"}:
            raise ValueError(f"Unsupported camera sidecar URI: {uri}")
        stream = Path(parsed.path).open("rb")
        stream.seek(offset)
        return stream
    except FileNotFoundError:
        return None
    except ClientError as error:
        if error.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise


def _is_absent_object(error: BaseException) -> bool:
    """True when the object store confirmed the sibling is missing."""
    if isinstance(error, FileNotFoundError):
        return True
    if isinstance(error, ClientError):
        return error.response.get("Error", {}).get("Code") in {"NoSuchKey", "404", "NotFound"}
    return False


_CLIP_SKIP_ERRORS = (
    ValueError,
    OSError,
    KeyError,
    TypeError,
    IndexError,
    json.JSONDecodeError,
    tarfile.ReadError,
    UnicodeDecodeError,
)


def _should_skip_geometry_clip(error: BaseException) -> bool:
    """True when a sibling read or parse failure should drop the clip, not the job."""
    return is_retryable_exception(error) or _is_absent_object(error) or isinstance(error, _CLIP_SKIP_ERRORS)


def _object_store_backend(config: Any) -> Any:
    """The RGB iterator's S3/GCS backend, so geometry retries match video."""
    return get_file_backend(
        backend_args={
            "backend": "s3",
            "s3_credential_path": config.credentials,
            "path_mapping": None,
        },
        enable_singleton=True,
    )


def _open_wds_sibling(uri: str, backend: Any | None) -> BinaryIO | None:
    """Open one sibling object, masking only confirmed absence.

    Object-store URIs go through ``RetryingStream`` (range resume, 10 retries).
    Local files stay on ``Path.open``.
    """
    parsed = urlsplit(uri)
    if parsed.scheme in {"s3", "gs"}:
        if backend is None:
            raise ValueError(f"Object-store geometry URI requires a storage backend: {uri}")
        try:
            return RetryingStream(backend, parsed.netloc, parsed.path.lstrip("/"))
        except Exception as error:
            if _is_absent_object(error):
                return None
            raise
    if parsed.scheme not in {"", "file"}:
        raise ValueError(f"Unsupported camera sidecar URI: {uri}")
    try:
        return Path(parsed.path).open("rb")
    except FileNotFoundError:
        return None


def _index_geometry_members(path: Path, required_suffix: str) -> dict[str, tuple[int, int]]:
    """Map sample keys to uncompressed tar data offsets for one sibling archive."""
    members: dict[str, tuple[int, int]] = {}
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            # Aligned shards pad missing clips with empty ``.missing`` placeholders.
            if member.name.endswith(".missing") or member.size == 0:
                continue
            key = geometry_sample_key(member.name)
            if not member.name.endswith(required_suffix) or not key or key in members:
                raise ValueError(f"Invalid or duplicate geometry sample member: {member.name}")
            members[key] = (member.offset_data, member.size)
    return members


class CameraSidecarReader:
    """A small worker-local cache of payload bytes, shared by the row's RGB views.

    The caller owns the storage client. Cache keys include every locator and
    integrity field; validation remains per stream even when bytes are shared.
    """

    def __init__(self) -> None:
        self._cache: OrderedDict[tuple[Any, ...], tuple[bytes | None]] = OrderedDict()

    def read(self, asset: dict[str, Any], client: Any) -> CameraGeometrySource:
        payloads: dict[str, bytes | None] = {}
        locators: dict[str, Any] = {"stream_id": asset["stream_id"]}
        for role in ("calibration", "pose", "timestamps"):
            names = ("uri", "member_path", "byte_offset", "byte_length", "size_bytes", "sha256")
            locator = {name: asset.get(f"{role}_{name}") for name in names}
            locators[role] = locator
            uri = locator["uri"]
            packed = [locator[name] is not None for name in ("member_path", "byte_offset", "byte_length")]
            if any(packed) and (not all(packed) or not uri):
                raise ValueError(f"Incomplete {role} member locator")
            if uri is None:
                payloads[role] = None
                continue
            offset, length = locator["byte_offset"] or 0, locator["byte_length"]
            if offset < 0 or (length is not None and length <= 0):
                raise ValueError(f"Invalid {role} byte range")
            key = tuple(locator.values())
            cached = self._cache.get(key)
            if cached is None:
                start = time.perf_counter()
                stream = _open_optional(uri, client, offset, length)
                payload = None
                if stream is not None:
                    with stream:
                        payload = stream.read() if length is None else stream.read(length)
                    if (length is not None and len(payload) != length) or (
                        locator["size_bytes"] is not None and len(payload) != locator["size_bytes"]
                    ):
                        raise ValueError(f"Incorrect {role} sidecar size: {uri}")
                    if locator["sha256"] and hashlib.sha256(payload).hexdigest() != locator["sha256"]:
                        raise ValueError(f"Incorrect {role} sidecar SHA256: {uri}")
                    record_external_read(len(payload), time.perf_counter() - start)
                # Sidecars are small; cap both entry count and individual payload size.
                if payload is None or len(payload) <= 1024 * 1024:
                    self._cache[key] = (payload,)
                    if len(self._cache) > 64:
                        self._cache.popitem(last=False)
            else:
                payload = cached[0]
            payloads[role] = payload
        return read_camera_sidecars(asset["stream_id"], payloads, locators)


class LoadMadsCameraGeometry(Augmentor):
    """Join optional sibling shards by sample key, independently of the RGB iterator.

    Keep only the active shard on local temporary disk. Index the requested
    ``roles`` once; ``.missing`` and empty members are skipped.
    ``require_complete`` drops the sample when any requested role is absent.
    Object-store siblings use ``RetryingStream``. A stall, a sibling that
    vanishes after the stream opens, or a malformed pose member skips the clip
    and leaves the shard unbound so the next sample retries. No shard handles or
    backends are serialized to another worker.

    A malformed F-theta member, or under ``load_sensor_rig`` a missing or
    malformed rig, is instead deferred to the finalizer as
    ``SOURCE_CALIBRATION_ERROR_KEY``, whose reject-or-fall-back policy decides
    whether the sample trains without geometry.

    ``roles=RIG_ONLY_ROLES`` binds the rig alone, for a reader that needs the
    extrinsics but not the per-camera geometry -- the radar mount check, which
    would otherwise pay for the pose shard it never opens. That mode writes only
    ``SOURCE_RIG_JSON_KEY``, since there is no geometry to publish.
    """

    def __init__(
        self,
        require_complete: bool = False,
        roles: tuple[str, ...] = ALL_GEOMETRY_ROLES,
        load_sensor_rig: bool = False,
    ) -> None:
        super().__init__([], None, None)
        unknown = [role for role in roles if role not in SIBLING_ROLES]
        if unknown or not roles:
            raise ValueError(f"roles must be a non-empty subset of {ALL_GEOMETRY_ROLES}, got {roles}")
        if load_sensor_rig and "rig_json" not in roles:
            raise ValueError("load_sensor_rig requires the rig_json role")
        self.require_complete = require_complete
        self.roles = tuple(roles)
        self.load_sensor_rig: bool = load_sensor_rig
        self._shard: tuple[str, ...] | None = None
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._members: dict[str, dict[str, tuple[int, int]]] = {}
        self._backend: Any | None = None
        self._backend_id: tuple[str, str] | None = None
        self._last_key: str | None = None
        self._last_geometry: dict[str, CameraGeometrySource] = {}
        self._last_rig_json: dict[str, Any] | None = None
        self._last_complete: bool = False
        self._last_calibration_error: str | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {"require_complete": self.require_complete, "roles": self.roles, "load_sensor_rig": self.load_sensor_rig}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            require_complete=bool(state.get("require_complete", False)),
            roles=tuple(state.get("roles", ALL_GEOMETRY_ROLES)),
            load_sensor_rig=bool(state.get("load_sensor_rig", False)),
        )

    def _abandon_shard(self) -> None:
        """Drop a half-loaded sibling cache so the next clip can retry."""
        self._shard = None
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None
        self._members = {}
        self._last_key = None
        self._last_geometry = {}
        self._last_rig_json = None
        self._last_complete = False
        self._last_calibration_error = None

    def _bind_shard(self, *, root: str, path: str, config: Any) -> None:
        """Download and index the requested siblings for one RGB shard."""
        self._abandon_shard()
        self._directory = tempfile.TemporaryDirectory(prefix="mads-camera-")
        if config.enabled:
            backend_id = (str(config.credentials), str(config.bucket))
            if self._backend_id != backend_id:
                self._backend = _object_store_backend(config)
                self._backend_id = backend_id
        backend = self._backend if config.enabled else None
        for role in self.roles:
            required_suffix = SIBLING_ROLES[role]
            uri = f"{root.rstrip('/')}/{role}/{path}"
            start = time.perf_counter()
            stream = _open_wds_sibling(uri, backend)
            members: dict[str, tuple[int, int]] = {}
            if stream is not None:
                role_path = Path(self._directory.name) / role
                with stream, role_path.open("wb") as destination:
                    shutil.copyfileobj(stream, destination)
                record_external_read(role_path.stat().st_size, time.perf_counter() - start)
                members = _index_geometry_members(role_path, required_suffix)
            self._members[role] = members
        self._shard = (root, path, str(config.credentials) if config.enabled else "")

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any] | None:
        # Native geometry parsing runs only when this optional augmentor is enabled.
        url = data_dict["__url__"]
        config = url.meta.object_store_config
        root = f"s3://{config.bucket}/{url.root}" if config.enabled else url.root
        credentials = str(config.credentials) if config.enabled else ""
        shard = (root, url.path, credentials)
        if self._shard != shard:
            try:
                self._bind_shard(root=root, path=url.path, config=config)
            except Exception as error:
                self._abandon_shard()
                # FileNotFoundError is both retryable (IOError) and absent. A sibling
                # that disappears after RetryingStream's size lookup, or a corrupt
                # tar, must skip, not re-raise into the DataLoader worker.
                if _should_skip_geometry_clip(error):
                    log.warning(
                        f"Skipping camera-geometry clip after sibling tar read failed: {error}",
                        rank0_only=False,
                    )
                    return None
                raise
        key = data_dict["__key__"]
        if key != self._last_key:
            calibration_error = None
            try:
                payloads: dict[str, bytes] = {}
                for role, members in self._members.items():
                    if key in members:
                        assert self._directory is not None
                        offset, length = members[key]
                        with (Path(self._directory.name) / role).open("rb") as stream:
                            stream.seek(offset)
                            payloads[role] = stream.read(length)
                poses = parse_pose_entries(payloads["pose"]) if "pose" in payloads else {}
                try:
                    calibrations = (
                        parse_ftheta_intrinsic_tar(payloads["ftheta_intrinsic"])
                        if "ftheta_intrinsic" in payloads
                        else {}
                    )
                except ValueError as error:
                    # Defer malformed calibration to the finalizer's explicit reject-or-fail policy.
                    # Object-store, pose parsing, and programming errors still propagate normally.
                    calibrations = {}
                    calibration_error = f"{error}; calibration_source={root}/ftheta_intrinsic/{url.path}"
                rig_json = json.loads(payloads["rig_json"]) if "rig_json" in payloads else None
                rig_geometry = None
                if self.load_sensor_rig:
                    try:
                        if rig_json is None:
                            raise ValueError("Missing rig_json for camera geometry")
                        rig_geometry = parse_sensor_rig(rig_json)
                    except (ValueError, KeyError, TypeError) as error:
                        calibration_error = f"Invalid sensor rig: {error}; rig_source={root}/rig_json/{url.path}"
                geometry: dict[str, CameraGeometrySource] = {}
                for camera in poses.keys() | calibrations.keys():
                    calibration = None
                    if camera in calibrations:
                        cal = calibrations[camera]
                        fx, fy, cx, cy = cal.intrinsics
                        calibration = {
                            "stream_id": camera,
                            "camera_model": cal.camera_model,
                            "distortion_model": cal.distortion_model,
                            "distortion_coefficients": list(cal.distortion_coefficients),
                            "width_px": int(cal.distortion_coefficients[2]),
                            "height_px": int(cal.distortion_coefficients[3]),
                            "fx_px": fx,
                            "fy_px": fy,
                            "cx_px": cx,
                            "cy_px": cy,
                        }
                    geometry[f"camera_{camera}"] = CameraGeometrySource(
                        calibration=calibration,
                        poses=poses.get(camera, {}),
                        provenance={
                            "stream_id": camera,
                            "image_export": MADS_FULL_FRAME_EXPORT,
                            "sample_key": key,
                            "time_origin": "sample_start",
                            **({"rig_geometry": rig_geometry} if self.load_sensor_rig else {}),
                            **{role: f"{root}/{role}/{url.path}" for role in self._members},
                        },
                    )
            except Exception as error:
                if _should_skip_geometry_clip(error):
                    log.warning(
                        f"Skipping camera-geometry clip {key!r}: failed to parse pose/F-theta/rig: {error}",
                        rank0_only=False,
                    )
                    return None
                raise
            self._last_complete = all(role in payloads for role in self.roles) and (
                bool(geometry) or not _CAMERA_ROLES & set(self.roles)
            )
            self._last_key, self._last_geometry, self._last_rig_json = key, geometry, rig_json
            self._last_calibration_error = calibration_error
        if self.require_complete and not self._last_complete:
            return None
        if _CAMERA_ROLES & set(self.roles):
            data_dict[SOURCE_GEOMETRY_KEY] = self._last_geometry
        if "rig_json" in self.roles:
            data_dict[SOURCE_RIG_JSON_KEY] = self._last_rig_json
        if self._last_calibration_error is not None:
            data_dict[SOURCE_CALIBRATION_ERROR_KEY] = self._last_calibration_error
        return data_dict
