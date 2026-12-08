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

"""In-training held-out validation for the radar tokenizer (opt-in).

Every ``every_n`` optimizer steps, and at the final step, the callback reconstructs a
fixed list of held-out clips with the EMA weights and with the raw weights and logs, per
weight set, under ``val_heldout/<weights>/``:

* occupancy precision / recall / F1 at probability 0.5 (exact cell);
* joint Doppler recall / precision / F1 at +-0.3 m/s: a true return counts when the cell
  is predicted occupied *and* the wrap-aware Doppler error is within 0.3 m/s.

The definitions are the main-table ones (``experiment-kpis``: exact-cell matching, decode
of the posterior mean, threshold 0.5, wrapped phase difference scaled by the per-scan
ambiguity interval, counts pooled over every clip and scan). The clips are the first
``num_source_frames`` scans of each prepared clip tar, read from the locations in a committed
manifest (the job's source snapshot carries it; its sha256 is pinned in the config). A location
is a ``path`` (object-store URI or local file) plus an optional byte ``offset``: the bundled
manifest names each clip's MADS source shard in GCS and the clip member's data offset in it, so
one ranged read returns exactly the bytes the training loader reads for that clip.

Clips are sharded over ranks; each rank reads its own one at a time, scores it with every
weight set and drops it (memory does not grow with the manifest), and the integer counts
are summed with one ``all_reduce``. The forward runs on the unwrapped network under
``torch.no_grad`` in eval mode inside ``torch.random.fork_rng``, so no DDP collective,
gradient or training RNG state is touched.
A clip that cannot be read is skipped with a warning (never fails training); the number
of clips actually scored is logged with the metrics.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.data.tokenizer.radar.dataset import excluded_drives_file, load_excluded_drives
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import REPRESENTATION as PHASE_PLUS_A
from cosmos_framework.data.tokenizer.radar.doppler_phase_plus_a import phase_to_plus_a
from cosmos_framework.data.tokenizer.radar.grid import COS_PHASE, MASK, NUM_CHANNELS, SIN_PHASE
from cosmos_framework.data.tokenizer.radar.preprocessing import load_prepared_radar_video
from cosmos_framework.model.tokenizer.radar.normalization import radar_to_network
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.io.tokenizer.radar_paths import (
    is_remote_uri,
    resolve_credential_path,
    s3_backend_args,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.optimization.ema import ema_scope

PRECISIONS = {"float32": None, "bfloat16": torch.bfloat16}
JOINT_TOLERANCE_MPS = 0.3
OCCUPANCY_THRESHOLD = 0.5
# Pooled integer counts per weight set: ground-truth returns, predicted returns,
# exact-cell matches, joint (cell + Doppler within tolerance) matches, clips, scans.
COUNT_NAMES = ("gt", "pred", "tp", "joint_tp", "clips", "scans")
# The MADS WebDataset bucket (GCS) is read with the training credentials, as the MADS loaders do.
GCS_CREDENTIAL_PATH = "credentials/gcp_training.secret"
# Object-store tries per held-out Lance clip (one retry after 5 s), then the clip is skipped.
HELDOUT_READ_ATTEMPTS = 2


def _read_manifest(path: str | Path, sha256: str | None = None) -> Any:
    resolved = excluded_drives_file(path)
    raw = resolved.read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"held-out validation manifest {resolved} does not match the pinned sha256 {sha256}")
    return json.loads(raw)


def heldout_manifest_storage_key(path: str | Path) -> str | None:
    """The radar stream the manifest's clips come from (its ``storage_key``), or None if it does not say."""
    payload = _read_manifest(path)
    return payload.get("storage_key") if isinstance(payload, dict) else None


def load_heldout_manifest(path: str | Path, sha256: str | None = None) -> list[dict[str, Any]]:
    """Read the clip manifest (repo-relative paths resolve against the repo root).

    Each entry needs ``key`` (``<drive>_<start>_<end>``), ``path`` (the prepared clip tar, or the
    shard tar holding it, as an object-store URI or a local file) and ``bytes``; ``offset``
    (default 0) is the clip's first byte in ``path`` and ``sha256`` (optional) the clip's bytes'
    hash, checked on every read. An entry with a ``lance`` descriptor (``data_uri`` / ``byte_offset`` /
    ``byte_length``: the same clip tar in the multiview Lance table's assets) is read from there instead,
    and then needs its ``sha256``. A manifest with a ``storage_key`` (the radar stream, e.g.
    ``radar_processed_sensortime_v1/front_radar_ars620``) must have every path in that stream.
    With ``sha256`` the manifest file must hash to it.
    """
    resolved = excluded_drives_file(path)
    payload = _read_manifest(path, sha256)
    clips = payload["clips"] if isinstance(payload, dict) else payload
    if not clips:
        raise ValueError(f"held-out validation manifest {resolved} lists no clips")
    keys = [str(entry["key"]) for entry in clips]
    if len(set(keys)) != len(keys):
        raise ValueError(f"held-out validation manifest {resolved} repeats a clip key")
    for entry in clips:
        if int(entry["bytes"]) <= 0 or not str(entry["path"]) or int(entry.get("offset", 0)) < 0:
            raise ValueError(
                f"held-out validation manifest entry {entry['key']} needs a path, a positive size and offset >= 0"
            )
        lance = entry.get("lance")
        if lance and (
            int(lance["byte_length"]) != int(entry["bytes"])
            or int(lance["byte_offset"]) < 0
            or len(str(entry.get("sha256", ""))) != 64
        ):
            raise ValueError(
                f"held-out validation manifest entry {entry['key']}: Lance byte range / sha256 inconsistent"
            )
    storage_key = payload.get("storage_key") if isinstance(payload, dict) else None
    if storage_key is not None:
        outside = [entry["key"] for entry in clips if f"/{storage_key}/" not in str(entry["path"])]
        if outside:
            raise ValueError(
                f"{len(outside)} clips of {resolved} are not in its stream {storage_key}, e.g. {outside[0]}"
            )
    return [dict(entry) for entry in clips]


def wrapped_doppler_error_mps(
    pred_sin: torch.Tensor, pred_cos: torch.Tensor, ref_sin: torch.Tensor, ref_cos: torch.Tensor, interval: torch.Tensor
) -> torch.Tensor:
    """Wrap-aware Doppler error in m/s (the main-table formula), float64."""
    ps, pc, rs, rc = (value.double() for value in (pred_sin, pred_cos, ref_sin, ref_cos))
    angle = torch.atan2(ps * rc - pc * rs, pc * rc + ps * rs)
    return angle * interval.double() / (2.0 * math.pi)


def score_clip(
    reconstruction: torch.Tensor,  # [6,T,H,W] raw decoder output (channel MASK = occupancy logit)
    reference: torch.Tensor,  # [6,T,H,W] rasterized clip (channel MASK = {0,1} occupancy)
    ambiguity: torch.Tensor,  # [T] m/s
    *,
    tolerance_mps: float = JOINT_TOLERANCE_MPS,
) -> dict[str, int]:
    """Integer occupancy / joint-Doppler counts of one clip (all scans)."""
    occupied = reference[MASK] >= OCCUPANCY_THRESHOLD  # [T,H,W]
    predicted = torch.sigmoid(reconstruction[MASK].float()) >= OCCUPANCY_THRESHOLD  # [T,H,W]
    matched = occupied & predicted
    frame, row, col = torch.nonzero(matched, as_tuple=True)
    ps = reconstruction[SIN_PHASE, frame, row, col]
    pc = reconstruction[COS_PHASE, frame, row, col]
    rs = reference[SIN_PHASE, frame, row, col]
    rc = reference[COS_PHASE, frame, row, col]
    phase_ok = (torch.hypot(ps.double(), pc.double()) > 1e-6) & (torch.hypot(rs.double(), rc.double()) > 1e-6)
    error = wrapped_doppler_error_mps(ps, pc, rs, rc, ambiguity.to(reference.device)[frame])
    joint = int(((error.abs() <= tolerance_mps) & phase_ok).sum())
    return {
        "gt": int(occupied.sum()),
        "pred": int(predicted.sum()),
        "tp": int(matched.sum()),
        "joint_tp": joint,
        "clips": 1,
        "scans": int(reference.shape[1]),
    }


def summarize_counts(counts: dict[str, int]) -> dict[str, float]:
    """Pooled occupancy P/R/F1 at 0.5 and joint Doppler R/P/F1 at the tolerance (0 when undefined)."""
    gt, pred, tp, joint = counts["gt"], counts["pred"], counts["tp"], counts["joint_tp"]
    precision = tp / pred if pred else 0.0
    recall = tp / gt if gt else 0.0
    joint_recall = joint / gt if gt else 0.0
    joint_precision = joint / pred if pred else 0.0
    return {
        "occupancy_precision_0.5": precision,
        "occupancy_recall_0.5": recall,
        "occupancy_f1_0.5": 2 * tp / (pred + gt) if pred + gt else 0.0,
        "joint_recall_0.3": joint_recall,
        "joint_precision_0.3": joint_precision,
        "joint_f1_0.3": (
            2 * joint_recall * joint_precision / (joint_recall + joint_precision)
            if joint_recall + joint_precision
            else 0.0
        ),
        "clips": float(counts["clips"]),
        "scans": float(counts["scans"]),
    }


class RadarHeldoutValidationCallback(Callback):
    """Held-out occupancy / joint-Doppler validation of the EMA and raw weights (see module doc)."""

    def __init__(
        self,
        *,
        manifest_path: str,
        manifest_sha256: str | None = None,
        exclude_drives_path: str | None = None,
        exclude_drives_sha256: str | None = None,
        every_n: int = 500,
        num_source_frames: int = 8,
        prepend_first_frame: bool = False,
        precision: str = "float32",
        evaluate_ema: bool = True,
        evaluate_raw: bool = True,
        log_to_wandb: bool = True,
    ) -> None:
        super().__init__()
        if every_n < 1:
            raise ValueError(f"every_n must be >= 1, got {every_n}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {tuple(PRECISIONS)}, got {precision!r}")
        if not (evaluate_ema or evaluate_raw):
            raise ValueError("at least one of evaluate_ema / evaluate_raw must be on")
        self.clips = load_heldout_manifest(manifest_path, manifest_sha256)
        if exclude_drives_path is not None:
            # Every validation clip must come from a drive the training loader drops.
            excluded = load_excluded_drives(exclude_drives_path, exclude_drives_sha256)
            outside = [entry["key"] for entry in self.clips if str(entry["key"]).rsplit("_", 2)[0] not in excluded]
            if outside:
                raise ValueError(
                    f"{len(outside)} validation clips are not on the excluded-drive list, e.g. {outside[0]}"
                )
        self.manifest_path = manifest_path
        self.storage_key = heldout_manifest_storage_key(manifest_path)
        self.exclude_drives_path = exclude_drives_path
        self.exclude_drives_sha256 = exclude_drives_sha256
        self.every_n = int(every_n)
        self.num_source_frames = int(num_source_frames)
        self.prepend_first_frame = bool(prepend_first_frame)
        self.precision = precision
        self.evaluate_ema = bool(evaluate_ema)
        self.evaluate_raw = bool(evaluate_raw)
        self.log_to_wandb = bool(log_to_wandb)
        self.history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    def _due(self, iteration: int) -> bool:
        max_iter = getattr(getattr(getattr(self, "config", None), "trainer", None), "max_iter", None)
        return iteration % self.every_n == 0 or (max_iter is not None and iteration == int(max_iter))

    @staticmethod
    def _rank_world() -> tuple[int, int]:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def _load(self, entry: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """``(video [6,T,H,W], ambiguity [T])`` of one manifest clip."""
        path, offset, size = str(entry["path"]), int(entry.get("offset", 0)), int(entry["bytes"])
        lance_asset = entry.get("lance")  # the clip's byte range in the multiview Lance table
        if lance_asset:  # path / offset then only name the WDS source
            data = self._read_lance(lance_asset)
        elif is_remote_uri(path):
            backend_args = s3_backend_args(GCS_CREDENTIAL_PATH)
            if backend_args is None:
                raise FileNotFoundError(f"no object-store credentials ({GCS_CREDENTIAL_PATH}) to read {path}")
            data = easy_io.get(path, offset=offset, size=size, backend_args=backend_args)
        else:
            with open(path, "rb") as handle:
                handle.seek(offset)
                data = handle.read(size)
        if len(data) != size:
            raise OSError(f"{entry['path']}: {len(data)} bytes, manifest says {entry['bytes']}")
        if "sha256" in entry and hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise OSError(f"{entry['path']} at {offset}: the clip bytes do not match the manifest sha256")
        video, _, ambiguity = load_prepared_radar_video(
            data,
            modality="radar",
            num_source_frames=self.num_source_frames,
            start_index=0,
            prepend=self.prepend_first_frame,
        )
        return video, ambiguity

    def _read_lance(self, asset: dict[str, Any]) -> bytes:
        raise RuntimeError("Lance radar clips are not part of the public release; held-out clips must be local assets")
    def _check_clip_contract(self) -> None:
        """The held-out clips must be cut like the training clips (source scans, duplicated first scan)."""
        loader = getattr(getattr(getattr(self, "config", None), "dataloader_train", None), "dataloader_cfg", None)
        if loader is None:
            return
        expected = (int(loader.num_source_frames), bool(loader.prepend_first_frame))
        if (self.num_source_frames, self.prepend_first_frame) != expected:
            raise ValueError(
                f"held-out validation cuts clips as (num_source_frames, prepend_first_frame)="
                f"{(self.num_source_frames, self.prepend_first_frame)}, but the training loader uses {expected}"
            )

    def _check_training_excludes_the_heldout_drives(self) -> None:
        """Training must drop the drives this callback validates on, with the same pinned list."""
        loader = getattr(getattr(getattr(self, "config", None), "dataloader_train", None), "dataloader_cfg", None)
        if loader is None:
            return
        training = (loader.get("exclude_drives_path"), loader.get("exclude_drives_sha256"))
        if self.exclude_drives_path is None or training != (self.exclude_drives_path, self.exclude_drives_sha256):
            raise ValueError(
                f"held-out validation scores drives from {self.exclude_drives_path!r}, but the training loader excludes "
                f"{training[0]!r} (sha256 {training[1]!r}); training could see the held-out drives"
            )

    def _check_stream(self) -> None:
        """The held-out clips must come from the radar stream training reads (e.g. sensor time vs host time)."""
        if self.storage_key is None:
            return
        from cosmos_framework.datasets.generator.multiview import multiview_dataset

        training_key = multiview_dataset.RADAR_BEV_STORAGE_KEY
        loader = getattr(getattr(getattr(self, "config", None), "dataloader_train", None), "dataloader_cfg", None)
        if self.storage_key != training_key:
            raise ValueError(
                f"held-out clips come from {self.storage_key}, but training reads "
                f"{training_key} (COSMOS3_RADAR_BEV_STORAGE_KEY or the Lance column)"
            )

    def _readable(self, entry: dict[str, Any]) -> bool:
        """The clip's byte range lies inside its file (one HEAD for an object-store path): the Lance asset when the
        entry has one (that is what ``_load`` reads), else ``path``."""
        lance = entry.get("lance")
        if lance:
            uri, end = str(lance["data_uri"]), int(lance["byte_offset"]) + int(lance["byte_length"])
            try:
                if uri.startswith(("gs://", "s3://")):
                    bucket, _, key = uri.split("://", 1)[1].partition("/")
                    return int(self._lance_client().head_object(Bucket=bucket, Key=key)["ContentLength"]) >= end
                return os.path.getsize(uri) >= end
            except Exception:  # noqa: BLE001 - only a report; the read itself skips unreadable clips
                return False
        path, end = str(entry["path"]), int(entry.get("offset", 0)) + int(entry["bytes"])
        try:
            if is_remote_uri(path):
                backend_args = s3_backend_args(GCS_CREDENTIAL_PATH)
                return backend_args is not None and easy_io.size(path, backend_args=backend_args) >= end
            size = os.path.getsize(path)
        except Exception:  # noqa: BLE001 - only a report; the read itself skips unreadable clips
            return False
        # A whole prepared clip tar must match exactly; a clip inside a shard must fit in it.
        return size >= end if "offset" in entry else size == end

    def _load_or_skip(self, entry: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor] | None:
        try:
            return self._load(entry)
        except Exception as error:  # noqa: BLE001 - a missing clip must never stop training
            log.warning(f"held-out validation: skipping {entry['key']}: {error}", rank0_only=False)
            return None

    @torch.no_grad()
    def _score(self, model: Any, clips: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device) -> list[int]:
        network = model.network
        was_training = network.training
        network.eval()
        dtype = PRECISIONS[self.precision]
        totals = dict.fromkeys(COUNT_NAMES, 0)
        try:
            for video, ambiguity in clips:
                clip = video.unsqueeze(0).to(device=device, dtype=torch.float32)  # [1,6,T,H,W]
                normalized, _ = radar_to_network(clip)
                if getattr(network, "doppler_representation", "phase") == PHASE_PLUS_A:
                    # Channel 6 = the clip's own normalised per-scan A (channels 0..5 unchanged).
                    normalized = phase_to_plus_a(normalized, ambiguity.unsqueeze(0))
                autocast = (
                    torch.autocast(device_type=device.type, dtype=dtype)
                    if dtype is not None
                    else contextlib.nullcontext()
                )
                with autocast:
                    _, (mu, _) = network.encode(normalized)
                    # Posterior mean, as the main-table readers (sample_posterior=False).
                    recon, logits = network.decode(mu, return_validity=True)
                if logits is not None:
                    recon = torch.cat((recon[:, :MASK], logits), dim=1)
                output = recon[0, :NUM_CHANNELS].float()  # [6,T,H,W]; channel MASK = occupancy logit
                counts = score_clip(output, clip[0], ambiguity)
                for name in COUNT_NAMES:
                    totals[name] += counts[name]
        finally:
            network.train(was_training)
        return [totals[name] for name in COUNT_NAMES]

    # ------------------------------------------------------------------ hooks
    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        """Check the clip contract against the training loader; report (never raise) how many clips are readable."""
        self._check_clip_contract()
        self._check_training_excludes_the_heldout_drives()
        self._check_stream()
        rank, world = self._rank_world()
        mine = self.clips[rank::world]
        bad = [entry["key"] for entry in mine if not self._readable(entry)]
        message = (
            f"held-out validation: rank {rank} has {len(mine) - len(bad)}/{len(mine)} readable clips "
            f"from {self.manifest_path} (every {self.every_n} steps, {self.precision})"
        )
        if bad:
            log.warning(f"{message}; missing or wrong size: {bad[:4]}", rank0_only=False)
        else:
            log.info(message, rank0_only=False)

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self._due(iteration):
            self.run(model, iteration)

    def run(self, model: Any, iteration: int) -> dict[str, Any]:
        """Score every weight set; returns (and logs, on rank 0) the pooled metrics."""
        start = time.perf_counter()
        device = next(model.network.parameters()).device
        weight_sets = []
        if self.evaluate_ema and getattr(model, "ema", None) is not None:
            weight_sets.append("ema")
        if self.evaluate_raw:
            weight_sets.append("raw")
        rank, world = self._rank_world()
        local = [0] * (len(weight_sets) * len(COUNT_NAMES))
        load_seconds = 0.0
        # Eval-mode encode still draws a posterior sample; forking the RNG keeps the training
        # random stream exactly as it would be without this callback.
        rng_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices):
            # One clip in memory at a time: load it, score it with every weight set, drop it.
            for entry in self.clips[rank::world]:
                tick = time.perf_counter()
                clip = self._load_or_skip(entry)
                load_seconds += time.perf_counter() - tick
                if clip is None:
                    continue
                for index, name in enumerate(weight_sets):
                    with ema_scope(model, enabled=name == "ema"):
                        counts = self._score(model, [clip], device)
                    offset = index * len(COUNT_NAMES)
                    for position, value in enumerate(counts):
                        local[offset + position] += value
                del clip
        counts = torch.tensor(local, dtype=torch.int64, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts)
        pooled = counts.tolist()
        seconds = time.perf_counter() - start
        record: dict[str, Any] = {"iteration": iteration, "seconds": seconds, "load_seconds": load_seconds}
        metrics: dict[str, float] = {}
        for index, name in enumerate(weight_sets):
            block = dict(
                zip(COUNT_NAMES, pooled[index * len(COUNT_NAMES) : (index + 1) * len(COUNT_NAMES)], strict=True)
            )
            summary = summarize_counts(block)
            record[name] = {**block, **summary}
            metrics.update({f"val_heldout/{name}/{key}": value for key, value in summary.items()})
        metrics["val_heldout/seconds"] = seconds
        self.history.append(record)
        if rank == 0:
            print("RADAR_HELDOUT_VAL " + json.dumps(record, allow_nan=False), flush=True)
            if self.log_to_wandb:
                try:
                    import wandb
                except ImportError:
                    wandb = None
                if wandb is not None and wandb.run is not None:
                    wandb.log(metrics, step=iteration)
        return record
