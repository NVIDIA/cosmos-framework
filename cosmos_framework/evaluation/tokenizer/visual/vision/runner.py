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

"""Tokenizer reconstruction execution for task-space RGB images.

Wraps the offline-evaluation reconstruction runners (UniAE, Wan 2.2, DC-AE 4x32x32)
behind one uint8-image reconstruction call. The contract mirrors the runs that
produced the reference table exactly:

- native resolution, no geometric resize, ever;
- edge/replicate padding up to the tokenizer's spatial compression factor
  (16 for UniAE/Wan 2.2, 32 for DC-AE), cropped back after decoding;
- single-frame media (T=1) in [-1, 1], FP32 inference with TF32 acceleration
  for UniAE by default;
- output mapped back to uint8 via ``(x + 1) / 2 * 255`` with truncation
  (NOT rounding) -- this matches the production decode path and the reference
  numbers, so keep it.
"""

from __future__ import annotations  # noqa: I001 - preserve source import order

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.distributed as dist
from cosmos_framework.evaluation.tokenizer.model_runners import (
    OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE,
    DCAE4x32x32EvalRunner,
    Wan2pt2EvalRunner,
    load_dc_ae_runner,
    load_uniae_model,
    load_wan2pt2_runner,
)
from cosmos_framework.runtime.backends.precision import model_compute_autocast
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.io.tokenizer.uniae_paths import resolve_checkpoint_cache_root

from cosmos_framework.inference.pipelines.tokenizer.visual import Tokenizer

RECON_MODELS = ("uniae", "wan2pt2", "dc_ae")
SPATIAL_COMPRESSION = {"wan2pt2": 16, "dc_ae": 32}
_CHECKPOINT_FILE_SUFFIXES = frozenset({".ckpt", ".pt", ".pth", ".safetensors"})


def _sha256_file(path: Path) -> str:
    """Return the SHA256 digest of one local checkpoint file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_directory(path: Path) -> str:
    """Return a canonical digest over every relative path, size, and file digest in a checkpoint tree."""
    manifest = [
        {
            "path": candidate.relative_to(path).as_posix(),
            "size": candidate.stat().st_size,
            "sha256": _sha256_file(candidate),
        }
        for candidate in sorted(path.rglob("*"))
        if candidate.is_file()
    ]
    if not manifest:
        raise ValueError(f"Checkpoint snapshot directory is empty: {path}.")
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _validate_expected_sha256(expected_sha256: str) -> None:
    """Require a lowercase hexadecimal SHA256 identity."""
    if len(expected_sha256) != 64 or any(character not in "0123456789abcdef" for character in expected_sha256):
        raise ValueError(
            f"Expected checkpoint SHA256 must be 64 lowercase hexadecimal characters: {expected_sha256!r}."
        )


def _verified_checkpoint_cache_path(checkpoint_path: str, expected_sha256: str) -> Path:
    """Return the immutable local path for one verified remote checkpoint."""
    filename = checkpoint_path.rstrip("/").rsplit("/", 1)[-1]
    if not filename:
        raise ValueError(f"Checkpoint URI has no filename: {checkpoint_path!r}.")
    return resolve_checkpoint_cache_root() / "vision_verified" / f"{expected_sha256}_{filename}"


def _materialize_verified_checkpoint(
    checkpoint_path: str,
    *,
    expected_sha256: str | None,
    s3_credential: str | None,
) -> str:
    """Verify a local checkpoint or atomically materialize and verify an S3 file."""
    if expected_sha256 is None:
        return checkpoint_path
    _validate_expected_sha256(expected_sha256)

    if not checkpoint_path.startswith("s3://"):
        local_path = Path(checkpoint_path).expanduser()
        if not local_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found for SHA256 verification: {local_path}.")
        actual_sha256 = _sha256_file(local_path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"Checkpoint SHA256 mismatch for {local_path}: expected {expected_sha256}, got {actual_sha256}."
            )
        return str(local_path)

    local_path = _verified_checkpoint_cache_path(checkpoint_path, expected_sha256)
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    local_error: str | None = None
    if rank == 0:
        try:
            if not local_path.is_file() or _sha256_file(local_path) != expected_sha256:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                file_descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".{local_path.name}.",
                    dir=local_path.parent,
                )
                os.close(file_descriptor)
                temporary_path = Path(temporary_name)
                try:
                    easy_io.copyfile_to_local(
                        checkpoint_path,
                        temporary_path,
                        dst_type="file",
                        backend_args={"backend": "s3", "s3_credential_path": s3_credential or ""},
                    )
                    actual_sha256 = _sha256_file(temporary_path)
                    if actual_sha256 != expected_sha256:
                        raise ValueError(
                            f"Checkpoint SHA256 mismatch for {checkpoint_path}: "
                            f"expected {expected_sha256}, got {actual_sha256}."
                        )
                    temporary_path.replace(local_path)
                finally:
                    temporary_path.unlink(missing_ok=True)
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
    if dist.is_available() and dist.is_initialized():
        errors = [local_error]
        dist.broadcast_object_list(errors, src=0)
        local_error = errors[0]
    if local_error is not None:
        raise RuntimeError(f"Checkpoint materialization failed: {local_error}")
    return str(local_path)


@contextmanager
def _private_verified_checkpoint_snapshot(
    checkpoint_path: str,
    *,
    expected_sha256: str | None,
    s3_credential: str | None,
) -> Iterator[tuple[str, str]]:
    """Yield a private, read-only, content-addressed snapshot consumed by the model loader."""
    if expected_sha256 is not None:
        _validate_expected_sha256(expected_sha256)
    is_remote_checkpoint = checkpoint_path.startswith("s3://")
    is_checkpoint_tree = (
        Path(checkpoint_path.rstrip("/")).suffix.lower() not in _CHECKPOINT_FILE_SUFFIXES
        if is_remote_checkpoint
        else Path(checkpoint_path).expanduser().is_dir()
    )
    materialized_path = checkpoint_path
    if not is_checkpoint_tree:
        materialized_path = _materialize_verified_checkpoint(
            checkpoint_path,
            expected_sha256=expected_sha256,
            s3_credential=s3_credential,
        )
    snapshots_root = resolve_checkpoint_cache_root() / "vision_load_snapshots"
    snapshots_root.mkdir(parents=True, exist_ok=True)
    filename = checkpoint_path.rstrip("/").rsplit("/", 1)[-1]
    if not filename:
        raise ValueError(f"Checkpoint path has no filename: {checkpoint_path!r}.")
    with tempfile.TemporaryDirectory(prefix=".vision-load-", dir=snapshots_root) as temporary_directory:
        temporary_root = Path(temporary_directory)
        temporary_root.chmod(0o700)
        staging_path = temporary_root / "checkpoint.snapshot"
        backend_args = {"backend": "s3", "s3_credential_path": s3_credential or ""}
        if is_checkpoint_tree and materialized_path.startswith("s3://"):
            easy_io.copytree_to_local(materialized_path, staging_path, backend_args=backend_args)
        elif is_checkpoint_tree:
            source_path = Path(materialized_path).expanduser()
            if not source_path.is_dir():
                raise FileNotFoundError(f"Checkpoint snapshot source is not a directory: {source_path}.")
            shutil.copytree(source_path, staging_path)
        elif materialized_path.startswith("s3://"):
            easy_io.copyfile_to_local(materialized_path, staging_path, dst_type="file", backend_args=backend_args)
        else:
            source_path = Path(materialized_path).expanduser()
            if not source_path.is_file():
                raise FileNotFoundError(f"Checkpoint snapshot source is not a regular file: {source_path}.")
            shutil.copyfile(source_path, staging_path)
        snapshot_sha256 = _sha256_directory(staging_path) if is_checkpoint_tree else _sha256_file(staging_path)
        if expected_sha256 is not None and snapshot_sha256 != expected_sha256:
            raise ValueError(
                f"Checkpoint SHA256 mismatch for private loader snapshot: "
                f"expected {expected_sha256}, got {snapshot_sha256}."
            )
        # Keep the caller-visible basename unchanged: DC-AE deliberately
        # infers its registered architecture from the checkpoint filename.
        # The parent directory, rather than the filename, carries the content
        # address so loaders retain their historical path semantics.
        content_addressed_root = temporary_root / snapshot_sha256
        content_addressed_root.mkdir(mode=0o700)
        snapshot_path = content_addressed_root / filename
        staging_path.replace(snapshot_path)
        if is_checkpoint_tree:
            for snapshot_file in snapshot_path.rglob("*"):
                if snapshot_file.is_file():
                    snapshot_file.chmod(0o400)
        else:
            snapshot_path.chmod(0o400)
        yield str(snapshot_path), snapshot_sha256
        final_sha256 = _sha256_directory(snapshot_path) if is_checkpoint_tree else _sha256_file(snapshot_path)
        if final_sha256 != snapshot_sha256:
            raise RuntimeError(
                "Private checkpoint snapshot changed while the vision model was loading: "
                f"before {snapshot_sha256}, after {final_sha256}."
            )


class _UniAETokenizer(Protocol):
    """Public UniAE tokenizer surface needed by the vision evaluator."""

    patch_size: tuple[int, int, int]

    def encode(self, images: torch.Tensor, return_features: bool = False) -> dict[str, Any]: ...

    def decode(self, latent: Any, use_discrete: bool = False) -> torch.Tensor: ...


class UniAEEvalRunner:
    """Dense-media reconstruction wrapper over UniAE's public sparse API."""

    def __init__(self, tokenizer: _UniAETokenizer) -> None:
        self._tokenizer = tokenizer

    @torch.inference_mode()
    def reconstruct(self, media: torch.Tensor) -> torch.Tensor:  # media: [B,C,T,H,W], returns [B,C,T,H,W]
        if media.ndim != 5 or media.shape[2] != 1:
            raise ValueError(f"UniAE vision evaluation expects [B,C,1,H,W] image media, got {tuple(media.shape)}.")
        images = media[:, :, 0]  # [B,C,H,W]
        encoded = self._tokenizer.encode(images)  # latent sparse mapping with original_temporal_length=1
        reconstruction = self._tokenizer.decode(encoded)  # [B,T,C,H,W]
        if reconstruction.ndim != 5 or reconstruction.shape[1] != 1:
            raise ValueError(
                f"UniAE image reconstruction must preserve one temporal frame, got {tuple(reconstruction.shape)}."
            )
        reconstruction = reconstruction.permute(0, 2, 1, 3, 4).contiguous()  # [B,C,T,H,W]
        return reconstruction.to(torch.float32).clamp(-1.0, 1.0)  # [B,C,T,H,W]


class TaskImageReconstructor:
    """uint8 (H, W, 3) -> tokenizer encode/decode -> uint8 (H, W, 3), native shape."""

    def __init__(
        self,
        runner: UniAEEvalRunner | Wan2pt2EvalRunner | DCAE4x32x32EvalRunner,
        spatial_factor: int,
        device: torch.device,
        dtype: torch.dtype,
        compute_model: object | None = None,
        checkpoint_loader_verified_sha256: str | None = None,
    ) -> None:
        self._runner = runner
        self.spatial_factor = int(spatial_factor)
        self._device = device
        self._dtype = dtype
        self._compute_model = compute_model
        self._checkpoint_loader_verified_sha256 = checkpoint_loader_verified_sha256

    def compute_autocast(self) -> AbstractContextManager[Any]:
        """Return the configured model-compute context for a benchmark task."""
        return model_compute_autocast(self._compute_model)

    @property
    def checkpoint_weights_loaded(self) -> str | None:
        """Return the actual UniAE checkpoint weight source when one was loaded."""
        if self._compute_model is None:
            return None
        source = getattr(self._compute_model, OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE, None)
        return source if isinstance(source, str) else None

    @property
    def resolved_model_name(self) -> str | None:
        """Return a tokenizer architecture name inferred by a family-specific runner."""
        model_name = getattr(self._runner, "model_name", None)
        return model_name if isinstance(model_name, str) and model_name else None

    @property
    def checkpoint_loader_verified_sha256(self) -> str | None:
        """Return the checkpoint digest reverified after the model loader completed."""
        return self._checkpoint_loader_verified_sha256

    @torch.inference_mode()
    def reconstruct(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 (H, W, 3) task image, got {rgb.dtype} {rgb.shape}")
        height, width = rgb.shape[:2]
        pad_h = (-height) % self.spatial_factor
        pad_w = (-width) % self.spatial_factor
        if pad_h or pad_w:
            rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

        media = torch.from_numpy(np.ascontiguousarray(rgb))
        media = media.permute(2, 0, 1).float().div_(127.5).sub_(1.0)  # [C,H,W] in [-1,1]
        media = media[None, :, None].to(device=self._device, dtype=self._dtype)  # [1,C,1,H,W]
        reconstruction = self._runner.reconstruct(media).float()  # [1,C,1,H,W] in [-1,1]
        image = ((reconstruction + 1.0) / 2.0).clamp_(0.0, 1.0)[0, :, 0]  # [C,H,W] in [0,1]
        out = (image.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)  # truncation, by contract
        return out[:height, :width]


def load_reconstructor(
    recon_model: str,
    checkpoint_path: str,
    *,
    device: torch.device,
    s3_credential: str | None,
    config_path: str | None = None,
    use_ema: bool = True,
    precision: str | None = None,
    dcae_model_name: str | None = None,
    expected_checkpoint_sha256: str | None = None,
) -> TaskImageReconstructor:
    """Build the reconstruction runner for one tokenizer family."""
    if precision is None:
        precision = "float32" if recon_model == "uniae" else "bfloat16"
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if precision not in dtype_map:
        raise ValueError(f"Unsupported precision {precision!r}")
    if recon_model not in RECON_MODELS:
        raise ValueError(f"Unknown recon_model {recon_model!r}; expected one of {RECON_MODELS}")
    if recon_model == "uniae" and not config_path:
        raise ValueError("config_path is required for UniAE vision benchmark evaluation.")
    if recon_model == "dc_ae" and precision != "bfloat16":
        raise ValueError("DC-AE evaluation runs in bfloat16 only.")
    with _private_verified_checkpoint_snapshot(
        checkpoint_path,
        expected_sha256=expected_checkpoint_sha256,
        s3_credential=s3_credential,
    ) as (snapshot_path, snapshot_sha256):
        if recon_model == "uniae":
            assert config_path is not None
            model, _config = load_uniae_model(
                config_path=config_path,
                checkpoint_path=snapshot_path,
                use_ema=use_ema,
                precision=precision,
                device=device,
                s3_credential=s3_credential,
            )
            tokenizer = Tokenizer(
                model,
                device=str(device),
                dtype=torch.float32,
            )
            runner = UniAEEvalRunner(tokenizer)
            patch_size = tuple(int(value) for value in tokenizer.patch_size)
            if len(patch_size) != 3 or patch_size[-2] != patch_size[-1]:
                raise ValueError(f"UniAE vision evaluation requires a square 3D patch size, got {patch_size}.")
            spatial_factor = patch_size[-1]
            compute_model = model
        elif recon_model == "wan2pt2":
            runner = load_wan2pt2_runner(
                snapshot_path,
                precision=precision,
                device=device,
                s3_credential=s3_credential,
            )
            spatial_factor = SPATIAL_COMPRESSION[recon_model]
            compute_model = None
        elif recon_model == "dc_ae":
            runner = load_dc_ae_runner(
                snapshot_path,
                device=device,
                s3_credential=s3_credential,
                model_name=dcae_model_name,
            )
            spatial_factor = SPATIAL_COMPRESSION[recon_model]
            compute_model = None
        input_dtype = torch.float32 if recon_model == "uniae" else dtype_map[precision]
        reconstructor = TaskImageReconstructor(
            runner,
            spatial_factor,
            device,
            input_dtype,
            compute_model,
            checkpoint_loader_verified_sha256=snapshot_sha256,
        )
    return reconstructor
