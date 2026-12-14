# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""ONNX Runtime models that run in-process on one GPU with a bounded memory arena."""

from pathlib import Path

import numpy as np
import torch

from ..component import DEVICE_LOCKS, Offloadable
from .trt import per_frame

_GIB = 1024**3
_NUMPY_DTYPES = {"float": np.float32, "bfloat16": np.float32, "int64": np.int64, "bool": np.bool_, "string": np.bytes_}


class OnnxModel(Offloadable):
    """A CUDA inference session; sleeping destroys the session and waking recreates it.

    ``memory_limit_bytes`` caps the session's arena so guardrails can share GPUs
    with generation. Memory-pattern planning is disabled: it pre-reserves arena
    chunks for every planned tensor of each input shape for the session's
    lifetime, which pinned the arena at its cap and caused OOMs under load. Lazy
    allocation tracks the true working set at ~5-15% extra latency. With a cap,
    power-of-two arena growth keeps distinct tensor sizes in reusable pools
    instead of fragmenting the budget.
    """

    def __init__(self, checkpoint_path: Path, *, device: str, memory_limit_bytes: int):
        super().__init__()
        self._checkpoint_path = checkpoint_path
        self._device = torch.device(device)
        device_id = self._device.index if self._device.index is not None else torch.cuda.current_device()
        self._providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": device_id,
                    "gpu_mem_limit": memory_limit_bytes,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                },
            )
        ]
        self.session = self._create_session()
        self.input_names = [tensor.name for tensor in self.session.get_inputs()]
        self.output_names = [tensor.name for tensor in self.session.get_outputs()]
        self.input_types = {tensor.name: _numpy_dtype(tensor.type) for tensor in self.session.get_inputs()}

    def infer(self, *inputs: np.ndarray) -> dict[str, np.ndarray]:
        """Run the session on positional inputs, in the order the model declares them."""
        if len(inputs) != len(self.input_names):
            raise ValueError(f"Expected {len(self.input_names)} inputs, got {len(inputs)}")
        feeds = {
            name: value.astype(self.input_types[name], copy=False)
            for name, value in zip(self.input_names, inputs)
        }
        with torch.cuda.device(self._device), DEVICE_LOCKS[self._device]:
            outputs = self.session.run(self.output_names, feeds)
        return dict(zip(self.output_names, outputs))

    def _sleep(self) -> None:
        self.session = None

    def _wake_up(self) -> None:
        self.session = self._create_session()

    def _create_session(self) -> "onnxruntime.InferenceSession":
        # Imported on use: ONNX Runtime aborts at import in the arm64 BuildKit sandbox,
        # where the image build checks that the serving modules import.
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 2
        options.enable_mem_pattern = False
        options.enable_cpu_mem_arena = True
        with DEVICE_LOCKS[self._device]:
            return ort.InferenceSession(self._checkpoint_path, sess_options=options, providers=self._providers)


class OnnxFaceDetector(OnnxModel):
    """RetinaFace; detectors share one interface with their TensorRT counterparts."""

    # Fixed batches keep memory use stable; the arena is sized for batch 4 at
    # the 720 tier (~1.5 GiB working set).
    BATCH = 4
    CHUNK_FRAMES = BATCH
    # The device lock covers only the session run; a second worker overlaps the
    # next batch's input copy with the current run.
    DETECT_WORKERS_PER_GPU = 2

    def __init__(self, checkpoint_path: Path, *, device: str):
        super().__init__(checkpoint_path, device=device, memory_limit_bytes=3 * _GIB)

    def detect(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Detect faces in uint8 NHWC frames, padding each run to ``BATCH``."""
        locs, confs = [], []
        for start in range(0, frames.shape[0], self.BATCH):
            part = frames[start : start + self.BATCH]
            count = part.shape[0]
            batch = np.empty((self.BATCH, *part.shape[1:]), dtype=np.float16)
            batch[:count] = part
            batch[count:] = part[-1]
            out = self.infer(batch)
            locs.append(out["loc"][:count])
            confs.append(out["conf"][:count])
        return np.concatenate(locs), np.concatenate(confs)


class OnnxSiglip(OnnxModel):
    """SigLIP; classifiers share one interface with their TensorRT counterparts."""

    # Chunks cap the self-attention tensors in the arena (~3 GiB at batch 8).
    CHUNK_FRAMES = 8

    def __init__(self, checkpoint_path: Path, *, device: str):
        super().__init__(checkpoint_path, device=device, memory_limit_bytes=6 * _GIB)

    @staticmethod
    def prepare(frames: np.ndarray, processor) -> np.ndarray:
        """Preprocess the whole video in one CPU call."""
        # The fast HF image processor only returns PyTorch tensors.
        return processor(list(frames), return_tensors="pt")["pixel_values"].cpu().numpy()

    def classify(self, pixel_values: np.ndarray, processor=None) -> np.ndarray:
        """Per-frame class labels for preprocessed frames."""
        labels = [
            per_frame(next(iter(self.infer(pixel_values[start : start + self.CHUNK_FRAMES]).values())))
            for start in range(0, pixel_values.shape[0], self.CHUNK_FRAMES)
        ]
        return np.concatenate(labels) if labels else np.empty(0)


def _numpy_dtype(onnx_type: str):
    name = onnx_type.split("(")[1].split(")")[0]
    return _NUMPY_DTYPES.get(name) or getattr(np, name)
