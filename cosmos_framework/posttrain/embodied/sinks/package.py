# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Episode-package sink: one immutable directory per episode, published atomically.

A package lives at ``<root>/<task>/<package_id>/`` and holds :func:`~embodied.sink.package_files`
for the embodiment's cameras plus an empty ``READY`` marker::

    episode.json    identity, outcome and provenance, as canonical JSON
    frames.npz      per-frame low-dimensional arrays
    <camera>.mp4    one HEVC stream per camera, frame ``t`` at pts ``t``
    READY           created last; a directory without it is not a package

``package_id`` derives from the :class:`EpisodeKey` alone, so ``already_landed`` is one ``stat``
and two writers of one episode produce interchangeable packages. The writer never writes
``DONE``; validation markers belong to whoever validates.

The encoder options (``hevc``, ``yuv420p``, ``bframes=0``, ``pts = frame index``) are part of the
format: downstream converters packet-remux these streams instead of re-encoding them.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import re
import socket
import threading
import time
from fractions import Fraction
from typing import Any, Callable, Mapping

import numpy as np

from cosmos_framework.posttrain.embodied.registry import register_sink
from cosmos_framework.posttrain.embodied.sink import (
    RECORD_ARRAYS,
    is_terminated,
    package_files,
    package_id_for,
    path_component,
    sha256_file,
)
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, Outcome
from cosmos_framework.posttrain.schema.trajectory import Transition

PACKAGE_VERSION = 1
#: Where ``campaign/reconcile.py`` files validated packages: ``<root>/packages/<task>/<outcome>/``.
FILED = "packages"

#: Host-qualified because PIDs collide across pods that share one root.
_HOST = re.sub(r"[^A-Za-z0-9_.-]", "-", socket.gethostname() or "unknown")[:63]
_TMP_COUNTER = itertools.count()


def canonical_json_dumps(obj: Any) -> str:
    """UTF-8, sorted keys, compact separators, no NaN, one trailing newline.

    ``episode.json`` is hashed by acceptance checks, so its bytes must be a function of its content.
    """
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _jsonable(obj: Any) -> Any:
    """Convert simulator metrics to canonical-JSON-safe values; non-finite floats become strings."""
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (bool, str)) or obj is None:
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if np.isfinite(value) else repr(value)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return str(obj)


def _fsync_path(path: str, flags: int = os.O_RDONLY) -> None:
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: str) -> None:
    _fsync_path(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))


class EpisodeVideoEncoder:
    """Streams one camera to an HEVC mp4 on a background thread.

    The queue is bounded and :meth:`add_frame` blocks when encoding lags, so an episode's frames
    are never held in memory (``EpisodeWriter.append`` contract). Every wait is timed and gives up
    once the thread has exited, so a failed encoder raises instead of blocking its caller.
    """

    def __init__(self, video_path: str, *, fps: int, crf: int, gop: int, encoder_threads: int, queue_size: int) -> None:
        self.video_path = video_path
        self.fps = fps
        self._options = {
            "g": str(gop),
            "crf": str(crf),
            # FFmpeg's thread count does not limit x265's host-sized worker pools.
            # One pool per camera can create thousands of threads across parallel episodes.
            "x265-params": f"log-level=0:bframes=0:pools=none:frame-threads={encoder_threads}",
            "threads": str(encoder_threads),
        }
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"encode-{os.path.basename(video_path)}")
        self._thread.start()

    def add_frame(self, frame: np.ndarray) -> None:
        """Queue one ``HxWx3`` uint8 RGB frame."""
        self._put(frame)

    def finish(self) -> None:
        """Flush and join; re-raise an encode error."""
        self._put(None)
        self._thread.join()
        self._raise_if_failed()

    def _put(self, item: np.ndarray | None) -> None:
        while True:
            self._raise_if_failed()
            if not self._thread.is_alive():
                raise RuntimeError(f"encoder for {self.video_path} exited")
            try:
                self._queue.put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            # UnitResult serializes repr(exc), which does not include chained exceptions.
            raise RuntimeError(f"encoder for {self.video_path} failed: {self._error!r}") from self._error

    def abort(self) -> None:
        """Stop without flushing and remove the partial file."""
        # Drain first: a full queue would otherwise block the sentinel.
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._queue.put(None)
        self._thread.join()
        try:
            os.remove(self.video_path)
        except OSError:
            pass

    def _run(self) -> None:
        container = stream = None
        index = 0
        try:
            import av  # the sink module must import without pyav

            av.logging.set_level(av.logging.ERROR)
            while (frame := self._queue.get()) is not None:
                if container is None:
                    container = av.open(self.video_path, "w")
                    stream = container.add_stream("hevc", self.fps, options=self._options)
                    stream.pix_fmt = "yuv420p"
                    stream.height, stream.width = frame.shape[:2]
                    stream.time_base = Fraction(1, self.fps)
                video_frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
                video_frame.pts = index
                video_frame.time_base = Fraction(1, self.fps)
                for packet in stream.encode(video_frame):
                    container.mux(packet)
                index += 1
            if stream is not None:
                for packet in stream.encode():
                    container.mux(packet)
        except BaseException as exc:  # noqa: BLE001 -- surfaced by finish()/add_frame()
            self._error = exc
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:  # noqa: BLE001
                    pass


class PackageEpisodeWriter:
    """One in-flight episode: a private tmp directory, one encoder per camera, low-dim buffers.

    The camera set, the presence of extrinsics and of goal counts are fixed by the first frame;
    a later frame that disagrees is a session bug and raises.
    """

    def __init__(self, sink: PackageSink, key: EpisodeKey, meta: Mapping[str, Any], tmp_dir: str) -> None:
        self._sink = sink
        self.key = key
        self.meta = dict(meta)
        self.tmp_dir = tmp_dir
        self.package_id = package_id_for(key)
        self._closed = False
        self.cameras: tuple[str, ...] = ()
        self.encoders: dict[str, Any] = {}
        self.camera_shapes: dict[str, list[int]] = {}
        self.columns: dict[str, list[Any]] = {
            k: [] for k in ("action", "state61", "raw_proprio", "reward", "terminated", "truncated")
        }
        self.goal_total: int | None = None

    @property
    def length(self) -> int:
        return len(self.columns["action"])

    def append(self, frame: Transition) -> None:
        if self._closed:
            raise RuntimeError(f"append after close on {self.package_id}")
        view = frame.obs.representations
        if not self.encoders:
            self._start(view, frame.info)
        cameras = tuple(k for k in view if k not in RECORD_ARRAYS)
        if cameras != self.cameras:
            raise ValueError(f"{self.package_id}: frame {self.length} has cameras {cameras}, expected {self.cameras}")
        for camera in self.cameras:
            self.encoders[camera].add_frame(np.asarray(view[camera]))

        cols = self.columns
        cols["action"].append(np.asarray(frame.action, dtype=np.float32).reshape(-1))
        cols["state61"].append(np.asarray(view["state61"], dtype=np.float32).reshape(-1))
        cols["raw_proprio"].append(np.asarray(view["raw_proprio"], dtype=np.float32).reshape(-1))
        cols["reward"].append(float((frame.reward or {}).get("env", 0.0)))
        cols["terminated"].append(is_terminated(frame))
        cols["truncated"].append(bool(frame.truncated))
        if "robot2cam" in cols:
            if view.get("robot2cam") is None:
                raise ValueError(f"{self.package_id}: frame {self.length - 1} lost the robot2cam extrinsics")
            cols["robot2cam"].append(np.asarray(view["robot2cam"], dtype=np.float32))
        if "goal_satisfied" in cols:
            cols["goal_satisfied"].append(int(frame.info.get("goal_satisfied", 0)))

    def _start(self, view: Mapping[str, Any], info: Mapping[str, Any]) -> None:
        """Fix the episode's schema from its first frame and start one encoder per camera."""
        self.cameras = tuple(path_component(k, "camera") for k in view if k not in RECORD_ARRAYS)
        if not self.cameras:
            raise ValueError(f"{self.package_id}: the record view carries no camera")
        # The rendered resolution, measured rather than copied from the requested config.
        self.camera_shapes = {c: [int(d) for d in np.asarray(view[c]).shape[:2]] for c in self.cameras}
        if view.get("robot2cam") is not None:
            self.columns["robot2cam"] = []
        if "goal_satisfied" in info:
            self.columns["goal_satisfied"] = []
            # Predicates counted at t=0; later frames can differ once the scene has changed.
            self.goal_total = int(info.get("goal_total", 0))
        sink = self._sink
        self.encoders = {
            c: sink.encoder_factory(
                os.path.join(self.tmp_dir, f"{c}.mp4"),
                fps=sink.fps,
                crf=sink.video_crf,
                gop=sink.video_g,
                encoder_threads=sink.encode_threads,
                queue_size=sink.encoder_queue_size,
            )
            for c in self.cameras
        }

    def commit(self, outcome: Outcome, metrics: Mapping[str, Any]) -> str:
        """Write the payload and publish it; return the package URI.

        Order: flush encoders, write ``frames.npz`` and ``episode.json``, fsync every payload,
        create and fsync ``READY``, fsync the tmp dir, rename into place, fsync the parent. A crash
        at any point leaves either an unpublished tmp dir or a complete package.
        """
        if self._closed:
            raise RuntimeError(f"commit after close on {self.package_id}")
        self._closed = True
        try:
            return self._commit(outcome, metrics)
        except BaseException:
            self._discard()  # stops every encoder and removes the tmp dir; a no-op once published
            raise

    def _commit(self, outcome: Outcome, metrics: Mapping[str, Any]) -> str:
        for enc in self.encoders.values():
            enc.finish()
        if self.length == 0:
            raise ValueError(f"{self.package_id}: refusing to publish an episode with no frames")
        cols = self.columns
        if not (cols["terminated"][-1] or cols["truncated"][-1]):
            raise ValueError(f"{self.package_id}: the last frame is neither terminated nor truncated")

        arrays: dict[str, Any] = {
            "action": np.stack(cols["action"]),
            "state61": np.stack(cols["state61"]),
            "raw_proprio": np.stack(cols["raw_proprio"]),
            "reward": np.asarray(cols["reward"], dtype=np.float32),
            "terminated": np.asarray(cols["terminated"], dtype=bool),
            "truncated": np.asarray(cols["truncated"], dtype=bool),
        }
        if "robot2cam" in cols:
            arrays["robot2cam"] = np.stack(cols["robot2cam"])
        if "goal_satisfied" in cols:
            arrays["goal_satisfied"] = np.asarray(cols["goal_satisfied"], dtype=np.int16)
            arrays["goal_total"] = np.int16(self.goal_total or 0)
        np.savez_compressed(os.path.join(self.tmp_dir, "frames.npz"), **arrays)

        payload = package_files(self.cameras)[1:]
        success = outcome is Outcome.SUCCESS
        meta = {**self._sink.static_meta, **_jsonable(self.meta)}
        meta.update(
            package_version=PACKAGE_VERSION,
            package_id=self.package_id,
            task_name=self.key.task,
            suite=self.key.suite,
            instance_id=self.key.instance,
            seed=self.key.seed,
            attempt=self.key.attempt,
            length=self.length,
            first_done_step=self.length - 1,
            success=success,
            outcome=outcome.value,
            # Recorded, not enforced: the outcome is the simulator's goal predicate, the flags
            # are the step semantics, and a disagreement is worth keeping for the acceptance gate.
            ended_terminated=bool(cols["terminated"][-1]),
            ended_truncated=bool(cols["truncated"][-1]),
            outcome_agrees_with_flags=bool(success == cols["terminated"][-1]),
            cameras=list(self.cameras),
            camera_shapes=dict(self.camera_shapes),
            raw_proprio_width=int(cols["raw_proprio"][0].shape[0]),
            state_dim=int(cols["state61"][0].shape[0]),
            action_dim=int(cols["action"][0].shape[0]),
            collected_at_unix_ms=int(time.time() * 1000),
            hostname=socket.gethostname(),
            provenance="policy_rollout",
            metrics=_jsonable(metrics),
            payload_sha256={name: sha256_file(os.path.join(self.tmp_dir, name)) for name in payload},
        )
        if self.goal_total is not None:
            meta["goal_total"] = self.goal_total
        with open(os.path.join(self.tmp_dir, "episode.json"), "w", encoding="utf-8") as f:
            f.write(canonical_json_dumps(meta))
            f.flush()
            os.fsync(f.fileno())
        for name in payload:
            _fsync_path(os.path.join(self.tmp_dir, name))
        _fsync_path(os.path.join(self.tmp_dir, "READY"), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        _fsync_dir(self.tmp_dir)
        return self._publish()

    def _publish(self) -> str:
        final_dir = self._sink.staged_path(self.key)
        parent = os.path.dirname(final_dir)
        os.makedirs(parent, exist_ok=True)
        # Another writer already landed this identity: its package is interchangeable with ours.
        # Not an error -- commit runs inside the driver's lane loop, and raising would abort the
        # sibling lanes that have not committed yet. Checked again after each sign of a racer.
        if (landed := self._duplicate()) is not None:
            return landed
        if os.path.lexists(final_dir):
            if (landed := self._duplicate()) is not None:
                return landed
            # A remnant without READY. rename(2) onto an EMPTY directory succeeds, so refuse
            # instead of silently replacing it.
            raise FileExistsError(f"{final_dir} exists without READY; refusing to publish over a remnant")
        try:
            os.rename(self.tmp_dir, final_dir)
        except OSError:
            # ENOTEMPTY or EEXIST when a racer landed between the checks above and here.
            if (landed := self._duplicate()) is not None:
                return landed
            raise
        _fsync_dir(parent)
        self._sink.published += 1
        return f"file://{final_dir}"

    def _duplicate(self) -> str | None:
        landed = self._sink.already_landed(self.key)
        if landed is not None:
            self._discard()
            self._sink.duplicates_discarded += 1
        return landed

    def abort(self, reason: str) -> None:
        """Discard the episode. Leaves no marker, so nothing reads the partial artifact."""
        del reason
        if not self._closed:
            self._closed = True
            self._discard()

    def _discard(self) -> None:
        for enc in self.encoders.values():
            try:
                enc.abort()
            except Exception:  # noqa: BLE001 -- cleanup must not mask the original error
                pass
        for name in (*package_files(self.cameras), "READY"):
            try:
                os.remove(os.path.join(self.tmp_dir, name))
            except OSError:
                pass
        try:
            os.rmdir(self.tmp_dir)
        except OSError:
            pass


class PackageSink:
    """Writes episode packages under ``root``; implements :class:`~embodied.sink.TrajectorySink`.

    ``static_meta`` is campaign provenance (code ref, checkpoint, policy config) merged into every
    ``episode.json`` beneath the per-episode fields. ``encoder_factory`` replaces the HEVC encoder,
    so the publish protocol can be tested without pyav.
    """

    wants_extrinsics = True
    writer_type: type[PackageEpisodeWriter] = PackageEpisodeWriter

    def __init__(
        self,
        root: str,
        *,
        fps: int = 30,
        video_crf: int = 30,
        video_g: int = 8,
        encode_threads: int = 2,
        encoder_queue_size: int = 32,
        static_meta: Mapping[str, Any] | None = None,
        encoder_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.root = str(root)
        self.fps = int(fps)
        self.video_crf = int(video_crf)
        self.video_g = int(video_g)
        self.encode_threads = int(encode_threads)
        self.encoder_queue_size = int(encoder_queue_size)
        self.static_meta = _jsonable(dict(static_meta or {}))
        self.encoder_factory = encoder_factory or EpisodeVideoEncoder
        self.published = 0
        #: Episodes built and dropped because the identity had already landed. Rising against a
        #: flat ``published`` means leases expire while their holders are still running.
        self.duplicates_discarded = 0
        os.makedirs(os.path.join(self.root, "_tmp"), exist_ok=True)

    def staged_path(self, key: EpisodeKey) -> str:
        return os.path.join(self.root, key.task, package_id_for(key))

    def open_episode(self, key: EpisodeKey, meta: Mapping[str, Any]) -> PackageEpisodeWriter:
        # A per-writer tmp name: two writers racing on one identity build apart and meet only
        # at publish, where the duplicate resolves harmlessly.
        token = f"{_HOST}-{os.getpid()}-{next(_TMP_COUNTER):06d}"
        tmp_dir = os.path.join(self.root, "_tmp", f"{package_id_for(key)}-{token}")
        os.makedirs(tmp_dir)
        return self.writer_type(self, key, meta, tmp_dir)

    def already_landed(self, key: EpisodeKey) -> str | None:
        """Staged here, or already validated and filed by outcome (which a re-run cannot know)."""
        pid = package_id_for(key)
        for path in (
            self.staged_path(key),
            os.path.join(self.root, FILED, key.task, "success", pid),
            os.path.join(self.root, FILED, key.task, "failure", pid),
        ):
            if os.path.exists(os.path.join(path, "READY")):
                return f"file://{path}"
        return None

    def heartbeat(self, snapshot: Mapping[str, Any]) -> None:
        """Atomically replace ``_tmp/heartbeat-<host>-<pid>.json``. Best effort."""
        path = os.path.join(self.root, "_tmp", f"heartbeat-{_HOST}-{os.getpid()}.json")
        tmp = f"{path}.partial"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(canonical_json_dumps(_jsonable(dict(snapshot))))
            os.replace(tmp, path)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def close(self) -> None:
        return None


register_sink("package", PackageSink)
