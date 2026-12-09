# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""W&B sample visualization callback for radar tokenizer training.

Kept separate from ``callbacks.py`` so polar/BEV tests do not import UniAE
(and its ``ftfy`` dependency) just to log GIFs.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.tokenizer.radar.host_speed import last_training_iteration
from cosmos_framework.data.tokenizer.radar.grid import SENSOR_KEY
from cosmos_framework.evaluation.tokenizer.radar.visualize import (
    build_bev_reconstruction_video,
    build_reconstruction_channel_videos,
    wandb_video_array,
)
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log

try:
    import wandb

    _HAS_WANDB = True
except ImportError:
    wandb = None  # type: ignore[assignment]
    _HAS_WANDB = False


class RadarSampleVisualizationCallback(Callback):
    """Log polar-channel and BEV GIFs every ``vis_interval`` steps.

    Polar GIFs stack input → recon → abs error for each data channel plus the
    occupancy mask. The BEV GIF is input | recon, colored by Doppler phase.
    Rank 0 only; visualization failures never abort training.

    Only the batch of a step that renders is copied to the host, so the other
    steps pay no device-to-host copy (and the device sync it implies) on rank 0.

    Keyword ``options`` (none by default, so a config without them renders as before; the radar tokenizer recipe
    sets ``async_render=True``, and its debug variant leaves it out):
    ``async_render`` (``False``): ``True`` builds the panels and encodes the
    GIFs in one spawned worker process instead of on rank 0's training step
    (about 10 s per render on the v8 recipe, while every other rank waits at the
    next collective). The GIFs, with the same W&B keys, are logged at the first
    step end after they are ready, with ``vis/source_iteration`` set to the step
    they show. At most one render is in flight; a render due while the previous
    one still runs is skipped. At train end a pending render is waited for (up to
    ``async_finish_timeout_s`` seconds) and logged.
    """

    def __init__(
        self,
        vis_interval: int = 1000,
        *,
        max_samples: int = 1,
        fps: float = 10.0,
        log_to_wandb: bool = True,
        drop_prepended_frame: bool = True,
        log_bev: bool = True,
        bev_size_px: int = 512,
        **options: Any,
    ) -> None:
        super().__init__()
        unknown = set(options) - {"async_render", "async_finish_timeout_s"}
        if unknown:
            raise TypeError(f"unknown RadarSampleVisualizationCallback options {sorted(unknown)}")
        async_render = options.get("async_render", False)
        async_finish_timeout_s = options.get("async_finish_timeout_s", 120.0)
        if not isinstance(async_render, bool):
            raise TypeError(f"async_render must be a bool, got {async_render!r}")
        if not float(async_finish_timeout_s) >= 0.0:
            raise ValueError(f"async_finish_timeout_s must be >= 0, got {async_finish_timeout_s!r}")
        if vis_interval < 1:
            raise ValueError(f"vis_interval must be >= 1, got {vis_interval}")
        if max_samples < 1:
            raise ValueError(f"max_samples must be >= 1, got {max_samples}")
        self.vis_interval = int(vis_interval)
        self.max_samples = int(max_samples)
        self.fps = float(fps)
        self.log_to_wandb = bool(log_to_wandb)
        self.drop_prepended_frame = bool(drop_prepended_frame)
        self.log_bev = bool(log_bev)
        self.bev_size_px = int(bev_size_px)
        self._pending: dict[str, Any] | None = None
        self.async_render = async_render
        self.async_finish_timeout_s = float(async_finish_timeout_s)
        self._executor: ProcessPoolExecutor | None = None
        self._future: Future | None = None
        self._future_meta: tuple[int, str] | None = None

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: Any,
        iteration: int = 0,
    ) -> None:
        del model, loss
        if not distributed.is_rank0():
            return
        # ``on_training_step_end`` of this step receives ``iteration + 1``; only a step that renders needs its batch.
        if (iteration + 1) % self.vis_interval != 0:
            return
        video = output_batch.get("inputs")
        if video is None:
            video = output_batch.get("video")
        recons = output_batch.get("reconstructions")
        if video is None or recons is None:
            return
        modalities = data_batch.get("modality")
        self._pending = {
            "video": video.detach().float().cpu(),
            "reconstructions": recons.detach().float().cpu(),
            "modality": list(modalities) if modalities is not None else None,
        }

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: Any,
        iteration: int = 0,
    ) -> None:
        del model, data_batch, output_batch, loss
        if not distributed.is_rank0():
            return
        if self._future is not None and self._future.done():
            self._log_async(iteration)
        if iteration < 1 or iteration % self.vis_interval != 0:
            if self._future is not None and self._is_last_step(iteration):
                self._drain_async(iteration)
            return
        if self._pending is None:
            log.info(f"[RadarVis] Iter {iteration}: no cached batch yet")
            return

        video = self._pending["video"]
        recons = self._pending["reconstructions"]
        modalities = self._pending["modality"]
        self._pending = None

        n = min(int(video.shape[0]), self.max_samples)
        if not (self.log_to_wandb and _HAS_WANDB and wandb is not None and getattr(wandb, "run", None) is not None):
            log.info(f"[RadarVis] Iter {iteration}: W&B is not active; skipping visualization")
            return
        if self.async_render:
            self._submit_async(video[:n], recons[:n], modalities, iteration, n)
            if self._is_last_step(iteration):
                self._drain_async(iteration)
            return

        for sample_idx in range(n):
            sample_video = video[sample_idx : sample_idx + 1]  # [1,6,T,H,W]
            sample_recon = recons[sample_idx : sample_idx + 1]  # [1,6,T,H,W]
            modality = "radar" if modalities is None else str(modalities[sample_idx])
            try:
                channel_videos = build_reconstruction_channel_videos(
                    sample_video,
                    sample_recon,
                    drop_prepended_frame=self.drop_prepended_frame,
                )
                payload: dict[str, Any] = {}
                for channel_name, panels in channel_videos.items():
                    tag = _vis_tag(modality, _explicit_channel_name(modality, channel_name), sample_idx, n)
                    payload[tag] = wandb.Video(wandb_video_array(panels), fps=self.fps, format="gif")
                if self.log_bev:
                    bev_panels = build_bev_reconstruction_video(
                        sample_video,
                        sample_recon,
                        drop_prepended_frame=self.drop_prepended_frame,
                        bev_size_px=self.bev_size_px,
                    )
                    payload[_vis_tag(modality, "bev", sample_idx, n)] = wandb.Video(
                        wandb_video_array(bev_panels),
                        fps=self.fps,
                        format="gif",
                    )
                wandb.log(payload, step=iteration)
            except Exception as exc:  # noqa: BLE001 - never crash training on visualization
                log.warning(f"[RadarVis] Iter {iteration}: failed to render sample {sample_idx}: {exc}")

    # ---- asynchronous render (``async_render``) --------------------------------------------------------------------
    def _submit_async(self, video: Any, recons: Any, modalities: list[str] | None, iteration: int, n: int) -> None:
        if self._future is not None:
            log.info(f"[RadarVis] Iter {iteration}: previous render still running; skipping this one")
            return
        try:
            if self._executor is None:
                import multiprocessing

                import torch.multiprocessing  # noqa: F401 - registers shared-memory tensor pickling

                self._executor = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
            out_dir = tempfile.mkdtemp(prefix=f"radar-vis-{iteration}-")
            names = ["radar" if modalities is None else str(modalities[i]) for i in range(n)]
            self._future = self._executor.submit(
                render_gifs,
                video.contiguous(),
                recons.contiguous(),
                names,
                out_dir,
                drop_prepended_frame=self.drop_prepended_frame,
                log_bev=self.log_bev,
                bev_size_px=self.bev_size_px,
                fps=self.fps,
            )
            self._future_meta = (iteration, out_dir)
        except Exception as exc:  # noqa: BLE001 - never crash training on visualization
            log.warning(f"[RadarVis] Iter {iteration}: could not start the asynchronous render: {exc}")

    def _log_async(self, iteration: int) -> None:
        assert self._future is not None and self._future_meta is not None
        source_iteration, out_dir = self._future_meta
        future, self._future, self._future_meta = self._future, None, None
        try:
            files = future.result()
            n = len({sample_idx for _, sample_idx, _, _ in files}) or 1
            payload: dict[str, Any] = {
                _vis_tag(modality, channel, sample_idx, n): wandb.Video(path, fps=self.fps, format="gif")
                for modality, sample_idx, channel, path in files
            }
            payload["vis/source_iteration"] = source_iteration
            wandb.log(payload, step=iteration)
        except Exception as exc:  # noqa: BLE001 - never crash training on visualization
            log.warning(f"[RadarVis] Iter {source_iteration}: asynchronous render failed: {exc}")
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def _is_last_step(self, iteration: int) -> bool:
        """The trainer's last step (``host_speed.last_training_iteration``), when the callback knows it."""
        last = last_training_iteration(self)
        return last is not None and iteration >= last

    def _drain_async(self, iteration: int) -> None:
        """Wait (up to ``async_finish_timeout_s``) for the render in flight and log it; stop the worker if it hangs.

        Called at the last training step, because the W&B callback (first in the recipe) finishes the run in its own
        ``on_train_end``, before this callback's.
        """
        if self._future is None:
            return
        try:
            self._future.result(timeout=self.async_finish_timeout_s)
        except Exception as exc:  # noqa: BLE001 - never crash training on visualization
            log.warning(f"[RadarVis] pending asynchronous render dropped at the end of training: {exc}")
            self._stop_worker()
            if self._future_meta is not None:
                shutil.rmtree(self._future_meta[1], ignore_errors=True)
            self._future = self._future_meta = None
            return
        if _HAS_WANDB and wandb is not None and getattr(wandb, "run", None) is not None:
            self._log_async(iteration)
        else:
            shutil.rmtree(self._future_meta[1], ignore_errors=True)
            self._future = self._future_meta = None

    def _stop_worker(self) -> None:
        """Terminate the render worker (a hung encoder would otherwise keep the job alive at interpreter exit)."""
        if self._executor is None:
            return
        # ``ProcessPoolExecutor`` has no public way to kill a running task; terminate its worker processes.
        for process in list(getattr(self._executor, "_processes", {}).values()):
            process.terminate()
        for process in list(getattr(self._executor, "_processes", {}).values()):
            process.join(timeout=10)
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._executor = None

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        del model
        self._drain_async(iteration)
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None


def render_gifs(
    video: Any,
    recons: Any,
    modalities: list[str],
    out_dir: str,
    *,
    drop_prepended_frame: bool,
    log_bev: bool,
    bev_size_px: int,
    fps: float,
) -> list[tuple[str, int, str, str]]:
    """Worker side of the asynchronous render: the synchronous path's panels, encoded to GIF files in ``out_dir``.

    Returns ``(modality, sample_idx, W&B channel name, gif path)`` per video.
    """
    import wandb as _wandb

    files: list[tuple[str, int, str, str]] = []
    for sample_idx, modality in enumerate(modalities):
        sample_video = video[sample_idx : sample_idx + 1]  # [1,C,T,H,W]
        sample_recon = recons[sample_idx : sample_idx + 1]
        videos: list[tuple[str, Any]] = [
            (_explicit_channel_name(modality, channel_name), wandb_video_array(panels))
            for channel_name, panels in build_reconstruction_channel_videos(
                sample_video, sample_recon, drop_prepended_frame=drop_prepended_frame
            ).items()
        ]
        if log_bev:
            bev_panels = build_bev_reconstruction_video(
                sample_video, sample_recon, drop_prepended_frame=drop_prepended_frame, bev_size_px=bev_size_px
            )
            videos.append(("bev", wandb_video_array(bev_panels)))
        for name, array in videos:
            encoded = _wandb.Video(array, fps=fps, format="gif")  # the encoder the synchronous path uses
            path = os.path.join(out_dir, f"{sample_idx}_{name}.gif")
            shutil.copyfile(encoded._path, path)
            files.append((modality, sample_idx, name, path))
    return files


def _explicit_channel_name(modality: str, channel_name: str) -> str:
    common = {
        "elevation": "geometric_elevation",
        "sin_phase": "kinematic_radial_velocity_sin_phase",
        "cos_phase": "kinematic_radial_velocity_cos_phase",
        "mask": "occupancy_mask",
    }
    if channel_name in common:
        return common[channel_name]
    if channel_name == "radiometric_a":
        return "radiometric_snr" if modality == "radar" else "semantic_class_1"
    if channel_name == "radiometric_b":
        return "radiometric_rcs" if modality == "radar" else "semantic_class_2"
    return channel_name


def _vis_tag(modality: str, channel_name: str, sample_idx: int, n_samples: int) -> str:
    tag = f"vis/{SENSOR_KEY}_{modality}_{channel_name}"
    if n_samples == 1:
        return tag
    return f"{tag}/sample_{sample_idx}"
