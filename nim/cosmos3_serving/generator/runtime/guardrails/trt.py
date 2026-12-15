# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""TensorRT engines for the ONNX guardrail models, and the guardrail detectors built on them.

Engines are built from the shipped ONNX checkpoints on first start and cached
on disk under a hash of everything a TensorRT engine depends on, so a different
GPU, TensorRT or CUDA version, checkpoint or build setting never reuses one.
Inputs and outputs are torch CUDA tensors, so callers keep data on the GPU.
"""

import contextlib
import errno
import fcntl
import hashlib
import json
import logging
import os
import platform
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from ..component import Offloadable

logger = logging.getLogger(__name__)

Shape = tuple[int, ...]
# One (min, opt, max) shape triple for the single network input.
Profile = tuple[Shape, Shape, Shape]

# Part of the cache key; bump when the build code changes in other ways.
_BUILD_SETTINGS = {"workspace_bytes": 4 << 30, "revision": 1}


def _checkpoint_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engine_fingerprint(
    component: str, checkpoint_path: Path, profile: Profile, device: torch.device,
    trt_version: str,
) -> dict:
    """Everything a serialized engine depends on."""
    props = torch.cuda.get_device_properties(device)
    return {
        "component": component,
        "checkpoint_sha256": _checkpoint_digest(checkpoint_path),
        "profile": [list(shape) for shape in profile],
        "build": _BUILD_SETTINGS,
        "tensorrt": trt_version,
        "cuda": torch.version.cuda,
        "gpu": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "arch": platform.machine(),
    }


def plan_path(cache_dir: Path, fingerprint: dict) -> Path:
    key = json.dumps(fingerprint, sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:32]
    return cache_dir / f"{fingerprint['component']}-{digest}.plan"


_TRT_LOGGER = None


def _trt_logger(trt):
    # TensorRT keeps the first logger it sees process-wide, so share one.
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    return _TRT_LOGGER


class TrtModel(Offloadable):
    """Single-input TensorRT engine with one optimization profile.

    Activation memory comes from the torch caching allocator, sized for the
    shape of each call rather than the profile maximum.
    """

    PROFILE: Profile

    def __init__(
        self,
        checkpoint_path: Path,
        cache_dir: Path,
        device: str | torch.device = "cuda:0",
        profile: Optional[Profile] = None,
    ):
        super().__init__()
        import tensorrt as trt

        self._trt = trt
        self._trt_logger = _trt_logger(trt)
        self._checkpoint_path = Path(checkpoint_path)
        self._device = torch.device(device)
        self._profile = profile or self.PROFILE
        self._plan_path = self._resolve_plan_path(Path(cache_dir))
        self._lock = threading.Lock()
        self._runtime = None
        self._engine = None
        self._ctx = None
        self._stream: Optional[torch.cuda.Stream] = None
        self._load()

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def max_batch(self) -> int:
        return self._profile[2][0]

    def _resolve_plan_path(self, cache_dir: Path) -> Path:
        self._fingerprint = engine_fingerprint(
            type(self).__name__, self._checkpoint_path, self._profile,
            self._device, self._trt.__version__,
        )
        return plan_path(cache_dir, self._fingerprint)

    def _build(self) -> bytes:
        trt = self._trt
        builder = trt.Builder(self._trt_logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        parser = trt.OnnxParser(network, self._trt_logger)
        if not parser.parse_from_file(str(self._checkpoint_path)):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed for {self._checkpoint_path}: {errors}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, _BUILD_SETTINGS["workspace_bytes"]
        )
        opt_profile = builder.create_optimization_profile()
        opt_profile.set_shape(network.get_input(0).name, *self._profile)
        config.add_optimization_profile(opt_profile)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT build failed for {self._checkpoint_path}")
        return bytes(serialized)

    def _write_plan(self, plan: bytes) -> None:
        tmp = self._plan_path.with_suffix(f".tmp{os.getpid()}")
        with open(tmp, "wb") as fh:
            fh.write(plan)
            fh.flush()
            # A crash after the rename must not leave a zero-length plan.
            os.fsync(fh.fileno())
        # Human-readable record of what this engine was built for.
        self._plan_path.with_suffix(".json").write_text(
            json.dumps(self._fingerprint, indent=2, sort_keys=True)
        )
        os.replace(tmp, self._plan_path)
        dir_fd = os.open(self._plan_path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    def _read_plan(self, reject: Optional[bytes]) -> Optional[bytes]:
        try:
            plan = self._plan_path.read_bytes()
        except FileNotFoundError:
            return None
        return None if plan == reject else plan

    @contextlib.contextmanager
    def _build_lock(self):
        """Serialize builds across GPUs and processes sharing the cache."""
        cache_dir = self._plan_path.parent
        not_writable = RuntimeError(
            f"{type(self).__name__}: no usable TensorRT engine at {self._plan_path} "
            f"and {cache_dir} is not writable. Building TensorRT engines requires "
            "a writable engine cache directory (COSMOS3_GUARDRAILS__TRT_ENGINE_CACHE)."
        )
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            lock_fh = open(self._plan_path.with_suffix(".lock"), "w")
        except OSError as exc:
            if exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM):
                raise not_writable from exc
            raise
        with lock_fh:
            # Fail before a minutes-long build, not when writing its result.
            if not os.access(cache_dir, os.W_OK | os.X_OK):
                raise not_writable
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            yield

    def _read_or_build_plan(
        self, allow_build: bool = True, reject: Optional[bytes] = None
    ) -> tuple[bytes, bool]:
        """Return ``(plan, freshly_built)``.

        ``reject`` is a cached plan that failed to deserialize: it is removed
        (unless another process already replaced it) and rebuilt.
        """
        # Plans are published with os.replace, so reading needs no lock and a
        # read-only cache holding a prebuilt engine works.
        cached = self._read_plan(reject)
        if cached is not None:
            return cached, False
        if not allow_build:
            raise RuntimeError(
                f"{type(self).__name__}: cached TensorRT plan {self._plan_path} is "
                "missing; it is never rebuilt while waking up, restart the runtime."
            )
        with self._build_lock():
            # Another process may have published a plan while we waited.
            cached = self._read_plan(reject)
            if cached is not None:
                return cached, False
            self._plan_path.unlink(missing_ok=True)
            logger.info(
                "Building TensorRT engine %s for %s (one-time, cached at %s).",
                type(self).__name__, self._device, self._plan_path,
            )
            start = time.monotonic()
            with torch.cuda.device(self._device):
                plan = self._build()
            self._write_plan(plan)
            logger.info(
                "Built %s in %.1fs.", type(self).__name__, time.monotonic() - start
            )
            return plan, True

    def _load(self, allow_build: bool = True) -> None:
        trt = self._trt
        plan, built = self._read_or_build_plan(allow_build)
        with torch.cuda.device(self._device):
            # The runtime must outlive the engines it deserializes.
            runtime = trt.Runtime(self._trt_logger)
            engine = runtime.deserialize_cuda_engine(plan)
            if engine is None and not built and allow_build:
                logger.warning(
                    "Cached TensorRT plan %s cannot be deserialized; rebuilding it.",
                    self._plan_path,
                )
                plan, _ = self._read_or_build_plan(reject=plan)
                engine = runtime.deserialize_cuda_engine(plan)
            if engine is None:
                raise RuntimeError(
                    f"Cannot deserialize TensorRT plan {self._plan_path}; "
                    "check the TensorRT and driver versions."
                )
            self._ctx = engine.create_execution_context(
                trt.ExecutionContextAllocationStrategy.USER_MANAGED
            )
            if self._stream is None:
                self._stream = torch.cuda.Stream(self._device)
        self._runtime = runtime
        self._engine = engine
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self._input = next(
            n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
        )
        self._outputs = [
            n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
        ]
        dtypes = {
            trt.float16: torch.float16, trt.float32: torch.float32,
            trt.uint8: torch.uint8, trt.int8: torch.int8,
            trt.int32: torch.int32, trt.int64: torch.int64, trt.bool: torch.bool,
        }
        self.input_dtype = dtypes[engine.get_tensor_dtype(self._input)]
        self._output_dtypes = [dtypes[engine.get_tensor_dtype(n)] for n in self._outputs]
        self.output_names = list(self._outputs)

    def infer(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run one batch. ``x`` must be on this component's device.

        Outputs are ready on the caller's current stream.
        """
        if self._ctx is None:
            raise RuntimeError(f"{type(self).__name__} is asleep")
        if x.device != self._device:
            raise ValueError(f"Input on {x.device}, engine on {self._device}")
        x = x.to(self.input_dtype).contiguous()
        caller = torch.cuda.current_stream(self._device)
        with self._lock, torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            self._stream.wait_stream(caller)
            ctx = self._ctx
            if not ctx.set_input_shape(self._input, tuple(x.shape)):
                raise ValueError(
                    f"{type(self).__name__}: shape {tuple(x.shape)} outside profile {self._profile}"
                )
            ctx.set_tensor_address(self._input, x.data_ptr())
            scratch = torch.empty(
                ctx.update_device_memory_size_for_shapes(),
                dtype=torch.uint8, device=self._device,
            )
            ctx.set_device_memory(scratch.data_ptr(), scratch.numel())
            outputs = {}
            for name, dtype in zip(self._outputs, self._output_dtypes):
                out = torch.empty(tuple(ctx.get_tensor_shape(name)), dtype=dtype, device=self._device)
                ctx.set_tensor_address(name, out.data_ptr())
                outputs[name] = out
            if not ctx.execute_async_v3(self._stream.cuda_stream):
                raise RuntimeError(f"{type(self).__name__}: enqueue failed")
            # Keep the caching allocator from reusing these before the engine is done.
            for t in (x, scratch, *outputs.values()):
                t.record_stream(self._stream)
        caller.wait_stream(self._stream)
        return outputs

    def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.infer(x)

    def device_scope(self):
        if self._device.type == "cuda":
            return torch.cuda.device(self._device)
        return contextlib.nullcontext()

    def _sleep(self) -> None:
        with self._lock:
            # Outstanding work may still read the engine's memory.
            if self._stream is not None:
                self._stream.synchronize()
            # Release in reverse order of creation.
            self._ctx = None
            self._engine = None
            self._runtime = None
        with torch.cuda.device(self._device):
            torch.cuda.empty_cache()

    def _wake_up(self) -> None:
        with self._lock:
            if self._ctx is None:
                self._load(allow_build=False)


def batched(
    component: TrtModel, x: torch.Tensor, batch_size: Optional[int] = None,
    pad: bool = False,
) -> Sequence[dict[str, torch.Tensor]]:
    """Run ``x`` in slices of at most ``batch_size`` rows.

    With ``pad`` the last slice is padded to ``batch_size`` by repeating its
    final row, so the engine sees one shape and outputs are trimmed back.
    """
    batch_size = batch_size or component.max_batch
    results = []
    for start in range(0, x.shape[0], batch_size):
        part = x[start : start + batch_size]
        n = part.shape[0]
        if pad and n < batch_size:
            part = torch.cat([part, part[-1:].expand(batch_size - n, *part.shape[1:])])
        out = component.infer(part)
        results.append({k: v[:n] for k, v in out.items()})
    return results


class TrtFaceDetector(TrtModel):
    """RetinaFace as a TensorRT engine over every API output resolution.

    Input stays NHWC fp16 like the ONNX graph, which does its own colour
    conversion and mean subtraction.
    """

    MAX_BATCH = 16
    PROFILE = (
        (1, 192, 192, 3),
        (MAX_BATCH, 480, 832, 3),
        (MAX_BATCH, 1280, 1280, 3),
    )
    # Frames per GPU upload. Smaller chunks cap the memory the guard process keeps
    # cached next to the engine; larger ones gain little speed for that memory.
    CHUNK_FRAMES = 16
    DETECT_WORKERS_PER_GPU = 1

    def detect(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Detect faces in uint8 NHWC frames on this engine's GPU."""
        with self.device_scope():
            x = torch.from_numpy(frames).to(self.device)
            outputs = batched(self, x, pad=True)
            loc = torch.cat([out["loc"] for out in outputs]).cpu().numpy()
            conf = torch.cat([out["conf"] for out in outputs]).cpu().numpy()
        return loc, conf


class TrtSiglip(TrtModel):
    MAX_BATCH = 32
    PROFILE = (
        (1, 3, 384, 384),
        (MAX_BATCH, 3, 384, 384),
        (MAX_BATCH, 3, 384, 384),
    )
    # Frames per GPU upload; bounds the processor's full-resolution intermediates,
    # which the guard process keeps cached next to the engine.
    CHUNK_FRAMES = 16

    @staticmethod
    def prepare(frames: np.ndarray, processor) -> np.ndarray:
        """Nothing up front: each chunk is preprocessed on the GPU in ``classify``."""
        return frames

    def classify(self, frames: np.ndarray, processor) -> np.ndarray:
        """Per-frame class labels; preprocessing and inference on this engine's GPU."""
        with self.device_scope():
            chw = torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2)
            pixel_values = processor(list(chw), return_tensors="pt", device=str(self.device))["pixel_values"]
            del chw
            outputs = batched(self, pixel_values)
            return per_frame(torch.cat([out["class"] for out in outputs]).cpu().numpy())


def per_frame(labels) -> np.ndarray:
    """One label per frame; a frame with several output values counts by its first."""
    arr = np.asarray(labels)
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr.reshape(arr.shape[0], -1)[:, 0] if arr.ndim > 1 else arr
