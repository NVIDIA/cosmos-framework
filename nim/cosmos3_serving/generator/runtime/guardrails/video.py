# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Output guardrails: RetinaFace face pixelation and the SigLIP content filter."""

import concurrent.futures
import functools
import os
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.ops as ops
from transformers import AutoImageProcessor

from .onnx import OnnxFaceDetector, OnnxSiglip
from .trt import TrtFaceDetector, TrtSiglip

_SIGLIP_UNSAFE_CLASSES = {1, 3, 4, 5, 6}
_SIGLIP_MAX_UNSAFE_FRAMES_PERCENT = 10


class VideoGuard:
    """Pixelates faces in generated frames and, optionally, blocks unsafe content.

    The ONNX Runtime and TensorRT models share one interface: ``detect`` for faces,
    ``prepare`` and ``classify`` for SigLIP, each working on ``CHUNK_FRAMES`` at a time.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        devices: list[int],
        *,
        backend: str,
        trt_engine_cache: Path | None,
        enable_siglip: bool,
        throughput: bool,
        offload: bool,
    ):
        """Load a face detector on each of ``devices`` (CUDA indices) and SigLIP on one or all of them."""
        checkpoints = checkpoint_path / "checkpoints"
        if backend == "onnx":
            face_class, siglip_class, kwargs = OnnxFaceDetector, OnnxSiglip, {}
        else:
            face_class, siglip_class, kwargs = TrtFaceDetector, TrtSiglip, {"cache_dir": trt_engine_cache}

        def load_all(model_class, path: Path, gpus: list[int]) -> list:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(gpus), os.cpu_count() or 1)) as executor:
                return list(executor.map(lambda gpu: model_class(path, device=f"cuda:{gpu}", **kwargs), gpus))

        self.face_detectors = load_all(face_class, checkpoints / "detect_faces/model.onnx", devices)
        self.siglip_processor = None
        self.siglip_models: list = []
        if enable_siglip:
            # Latency profiles keep SigLIP off the first GPU, which hosts generation.
            siglip_devices = devices if throughput else [devices[1] if len(devices) > 1 else devices[0]]
            self.siglip_processor = AutoImageProcessor.from_pretrained(checkpoints / "siglip_filter_processor")
            self.siglip_models = load_all(siglip_class, checkpoints / "siglip_filter/model.onnx", siglip_devices)
        self.offload = offload
        if offload:
            for model in self.models:
                model.sleep()

    @property
    def models(self) -> list:
        return [*self.face_detectors, *self.siglip_models]

    def await_sleep(self) -> None:
        """Wait until the previous request has moved the models off the GPU."""
        if self.offload:
            for model in self.models:
                model.await_sleep()

    def check(self, frames: np.ndarray) -> tuple[np.ndarray, str | None]:
        """Return the frames with faces pixelated, and the blocking guardrail if any."""
        if self.offload:
            for model in self.models:
                model.start_wake_up()
            for model in self.models:
                model.await_wake_up()
        try:
            if not self.siglip_models:
                return self._blur_faces(frames), None
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                blurred = executor.submit(self._blur_faces, frames)
                safe = self._siglip_is_safe(frames)
                return blurred.result(), None if safe else "siglip"
        finally:
            if self.offload:
                for model in self.models:
                    model.start_sleep()

    def _blur_faces(self, frames: np.ndarray) -> np.ndarray:
        """Detect chunk k on GPU k mod N; CPU pixelation overlaps the following detections.

        Pixelation runs on a copy so ``frames`` stays unmodified for the SigLIP check.
        """
        detectors = self.face_detectors
        step = detectors[0].CHUNK_FRAMES
        chunks = [frames[start : start + step] for start in range(0, frames.shape[0], step)]
        workers = len(detectors) * detectors[0].DETECT_WORKERS_PER_GPU
        blurred = np.empty_like(frames)

        def pixelate_chunk(k: int, loc: np.ndarray, conf: np.ndarray) -> None:
            target = blurred[k * step : k * step + len(chunks[k])]
            target[...] = chunks[k]
            _pixelate_faces(target, loc, conf)

        def detect_slot(slot: int, pool: concurrent.futures.Executor) -> list[concurrent.futures.Future]:
            detector = detectors[slot % len(detectors)]
            return [pool.submit(pixelate_chunk, k, *detector.detect(chunks[k])) for k in range(slot, len(chunks), workers)]

        # Two pixelation workers per GPU, at least four.
        pixelation_workers = min(len(chunks), os.cpu_count() or 1, max(4, 2 * len(detectors)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=pixelation_workers) as pixelate_pool:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as detect_pool:
                pending = list(detect_pool.map(lambda slot: detect_slot(slot, pixelate_pool), range(workers)))
            for future in (future for futures in pending for future in futures):
                future.result()
        return blurred

    def _siglip_is_safe(self, frames: np.ndarray) -> bool:
        """Classify chunks spread round-robin over the models."""
        models = self.siglip_models
        prepared = models[0].prepare(frames, self.siglip_processor)
        step = models[0].CHUNK_FRAMES
        chunks = [prepared[start : start + step] for start in range(0, prepared.shape[0], step)]

        def classify_slot(slot: int) -> list[tuple[int, np.ndarray]]:
            return [
                (k, models[slot].classify(chunks[k], self.siglip_processor))
                for k in range(slot, len(chunks), len(models))
            ]

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(models)) as executor:
            per_model = list(executor.map(classify_slot, range(len(models))))
        ordered = sorted((item for items in per_model for item in items), key=lambda item: item[0])
        labels = np.concatenate([chunk_labels for _, chunk_labels in ordered]) if ordered else np.empty(0)
        unsafe = sum(label in _SIGLIP_UNSAFE_CLASSES for label in labels.tolist())
        return labels.size == 0 or unsafe / labels.size * 100 <= _SIGLIP_MAX_UNSAFE_FRAMES_PERCENT


# RetinaFace (ResNet-50) decoding.
_MIN_SIZES = ((16, 32), (64, 128), (256, 512))
_STEPS = (8, 16, 32)
_VARIANCE = (0.1, 0.2)
_CONFIDENCE_THRESHOLD = 0.9
_NMS_THRESHOLD = 0.4
_TOP_K = 5_000
_KEEP_TOP_K = 750
_MIN_FACE_SIZE = 20


def _pixelate_faces(frames: np.ndarray, locs: np.ndarray, confs: np.ndarray) -> None:
    """Pixelate the faces of each frame in place."""
    height, width = frames.shape[1:3]
    for frame, loc, conf in zip(frames, locs, confs):
        if not np.any(conf[:, 1] > _CONFIDENCE_THRESHOLD):
            continue
        boxes = _face_boxes(torch.from_numpy(loc), torch.from_numpy(conf), height, width)
        frame_tensor = torch.from_numpy(frame)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            rows, cols = slice(max(y1, 0), min(y2, height)), slice(max(x1, 0), min(x2, width))
            face = frame_tensor[rows, cols, :].to(torch.float16)
            frame_tensor[rows, cols, :] = _pixelate(face).to(torch.uint8)


def _face_boxes(loc: torch.Tensor, conf: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Pixel boxes of confident, non-overlapping faces at least _MIN_FACE_SIZE wide and tall."""
    priors = _prior_boxes(height, width)
    with torch.no_grad():
        boxes = torch.cat(
            (
                priors[:, :2] + loc[:, :2] * _VARIANCE[0] * priors[:, 2:],
                priors[:, 2:] * torch.exp(loc[:, 2:] * _VARIANCE[1]),
            ),
            dim=1,
        )
        boxes[:, :2] -= boxes[:, 2:] / 2
        boxes[:, 2:] += boxes[:, :2]
        boxes = boxes * torch.tensor([width, height, width, height], dtype=torch.float16)

    scores = conf[:, 1]
    confident = scores > _CONFIDENCE_THRESHOLD
    boxes, scores = boxes[confident], scores[confident]
    order = scores.argsort(descending=True)[:_TOP_K]
    boxes, scores = boxes[order].to(torch.float32), scores[order].to(torch.float32)
    boxes = boxes[ops.nms(boxes, scores, _NMS_THRESHOLD)][:_KEEP_TOP_K]
    large = (boxes[:, 2] - boxes[:, 0] >= _MIN_FACE_SIZE) & (boxes[:, 3] - boxes[:, 1] >= _MIN_FACE_SIZE)
    return boxes[large]


@functools.cache
def _prior_boxes(height: int, width: int) -> torch.Tensor:
    anchors = []
    for step, min_sizes in zip(_STEPS, _MIN_SIZES):
        for i, j in product(range(ceil(height / step)), range(ceil(width / step))):
            for min_size in min_sizes:
                anchors += [(j + 0.5) * step / width, (i + 0.5) * step / height, min_size / width, min_size / height]
    return torch.Tensor(anchors).view(-1, 4).to(torch.float16)


def _pixelate(face: torch.Tensor, blocks: int = 5) -> torch.Tensor:
    """Downscale an HxWx3 region to ``blocks`` x ``blocks`` and scale it back up."""
    height, width, _ = face.shape
    channels_first = face.permute(2, 0, 1).unsqueeze(0)
    small = F.interpolate(channels_first, size=(blocks, blocks), mode="bilinear", align_corners=False)
    return F.interpolate(small, size=(height, width), mode="nearest").squeeze(0).permute(1, 2, 0)
