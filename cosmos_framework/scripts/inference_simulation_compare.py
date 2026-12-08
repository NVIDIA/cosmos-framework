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


"""Compare native framework batch and session inference using one loaded model.

Supply resolved setup_args.json and sample_args.json from a compatible RGB-only
multiview run. Both paths hold the first caption per camera and disable the raw-pixel
memory optimization unsupported by the native batch route. Metrics compare RGB
before compression and generated latents, excluding the conditioned opening latent.
An optional reference directory compares against previously recorded session tensors.
Raw tensors and resolved arguments are saved beside comparison.json.
Inspect the per-camera metrics to assess parity.
"""

from cosmos_framework.runtime.launch.script_init import get_world_size, init_script

if __name__ == "__main__":
    init_script()

import argparse
import hashlib
import inspect
import json
import math
import subprocess
import time
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import torch

from cosmos_framework.inference.inferencer import Inferencer
from cosmos_framework.inference.pipelines.interactive import ar_multiview_rolling
from cosmos_framework.inference.pipelines.interactive import session as session_module
from cosmos_framework.inference.postprocessing import ar_multiview_outputs
from cosmos_framework.inference.preprocessing import multiview as native_inputs
from cosmos_framework.inference.preprocessing.causal_view_captions import per_view_captions
from cosmos_framework.inference.preprocessing.multiview_captions import (
    SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    load_caption_chunks,
)
from cosmos_framework.inference.preprocessing.omni_requests import (
    OmniSampleArgs,
    OmniSetupArgs,
)
from cosmos_framework.inference.runner import create_inferencer
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.interactive.executor import InteractiveMoTExecutor


def _git_head(directory: Path) -> str | None:
    """Return optional source metadata when Git and its checkout are available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=directory, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _view_latents(latent: torch.Tensor, num_views: int) -> torch.Tensor:
    """Unpack native [1,C,V*T,h,w] latents as [V,C,T,h,w]."""
    if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[2] % num_views:
        raise ValueError(f"Unexpected camera-major latent shape: {latent.shape}.")
    _, channels, _, height, width = latent.shape
    return latent[0].reshape(channels, num_views, -1, height, width).permute(1, 0, 2, 3, 4).contiguous()


def _metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    """Measure CPU [C,T,H,W] tensors with bounded float64 reduction storage."""
    if reference.shape != candidate.shape:
        raise ValueError(f"Output shapes differ: {reference.shape} versus {candidate.shape}.")
    max_abs = squared_error = 0.0
    for expected, actual in zip(reference.split(16, dim=1), candidate.split(16, dim=1), strict=True):
        difference = actual.double() - expected.double()
        if not torch.isfinite(difference).all():
            raise ValueError("Cannot compare nonfinite outputs.")
        max_abs = max(max_abs, difference.abs().max().item())
        squared_error += difference.square().sum().item()
    return {
        "exact_equal": torch.equal(reference, candidate),
        "max_abs": max_abs,
        "mse": squared_error / reference.numel(),
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _validate_reference(reference_dir: Path, report: dict[str, Any]) -> Path:
    """Check reference metadata and tensor availability before model loading."""
    previous_report = json.loads((reference_dir / "comparison.json").read_text())
    for key in ("checkpoint_path", "seed", "num_frames", "fps", "camera_keys", "control_frame_range"):
        if previous_report.get(key) != report[key]:
            raise ValueError(f"Recorded reference uses different {key}.")
    tensor_path = reference_dir / "session.pt"
    if not tensor_path.is_file():
        raise FileNotFoundError(f"Recorded reference tensors not found: {tensor_path}.")
    return tensor_path


def _native_batch(
    pipe: Inferencer,
    setup: OmniSetupArgs,
    sample: OmniSampleArgs,
    output_dir: Path,
    controls: torch.Tensor,
    openings: Sequence[torch.Tensor],
    prompts: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Observe native full-rollout inference using resolved samples and native media preparation."""
    assert sample.multiview is not None
    executor = cast(InteractiveMoTExecutor, pipe.executor)
    num_views = len(sample.multiview.views)
    width, height = sample.vision_size
    expected = per_view_captions(sample, prompts, h=height, w=width, system_prompt=SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER)
    videos: list[torch.Tensor] = []
    latents: list[torch.Tensor] = []
    seen_inputs: list[Any] = []
    seen_prompts: list[list[str]] = []
    native_pixels = native_inputs.multiview_sample_inputs
    native_prepare = executor.prepare_generation_inputs
    native_iterator = ar_multiview_rolling.iter_rolling_transfer_ar
    native_writer = ar_multiview_outputs.save_causal_multiview_outputs

    def observe_pixels(*args: Any, **kwargs: Any) -> Any:
        result = native_pixels(*args, **kwargs)
        assert result.control is not None
        camera_controls = result.control[0].reshape(3, num_views, -1, height, width).permute(1, 0, 2, 3, 4).cpu()
        camera_targets = result.target[0].reshape(3, num_views, -1, height, width).permute(1, 0, 2, 3, 4).cpu()
        if not torch.equal(camera_controls, controls) or not torch.equal(
            camera_targets[:, :, :1], torch.stack(list(openings))
        ):
            raise RuntimeError("Batch and session must receive identical opening and control pixels.")
        seen_inputs.append(result)
        return result

    def observe_prepare(*args: Any, **kwargs: Any) -> Any:
        captions = list(kwargs["multiview"]["captions"])
        if captions != list(expected.captions):
            raise RuntimeError("Batch and session must consume the same formatted camera captions.")
        seen_prompts.append(captions)
        return native_prepare(*args, **kwargs)

    def observe_chunks(*args: Any, **kwargs: Any) -> Generator[dict[str, torch.Tensor], None, None]:
        for payload in native_iterator(*args, **kwargs):
            latents.append(_view_latents(payload["vision"].detach().cpu().clone(), num_views))
            yield payload

    def observe_videos(*args: Any, **kwargs: Any) -> Any:
        videos.extend(video.detach().cpu().clone() for video in kwargs["videos"])
        return native_writer(*args, **kwargs)

    native_sample = sample.model_copy(update={"output_dir": output_dir / "sample", "num_outputs": 1})
    with (
        patch.object(native_inputs, "multiview_sample_inputs", observe_pixels),
        patch.object(executor, "prepare_generation_inputs", observe_prepare),
        patch.object(ar_multiview_rolling, "iter_rolling_transfer_ar", observe_chunks),
        patch.object(ar_multiview_outputs, "save_causal_multiview_outputs", observe_videos),
    ):
        # Resolved samples retain explicit nulls; the resident API also retains
        # the codec geometry recorded at load time. Native multiview preparation
        # loads its own media, so no caller-supplied raw batch is needed.
        pipe.generate_prepared_batch(
            [native_sample],
            {},
            guardrails=False,
            keep_going=False,
            skip_invalid_samples=False,
            warmup=0,
            num_iterations=1,
            benchmark=False,
            use_vae_decode_compile=setup.use_vae_decode_compile,
            use_vae_encode_compile=setup.use_vae_encode_compile,
            use_taehv_super_decoder=setup.use_taehv_super_decoder,
            use_separate_pipeline_vision_decode_gpu=setup.use_separate_pipeline_vision_decode_gpu,
        )
    if len(videos) != num_views or len(seen_inputs) != 1 or len(seen_prompts) != 1 or not latents:
        raise RuntimeError("The native batch path did not produce one observed full rollout.")
    return torch.stack(videos), torch.cat(latents, dim=2)


def _camera_metrics(
    sample: OmniSampleArgs,
    expected_rgb: torch.Tensor,
    expected_latent: torch.Tensor,
    actual_rgb: torch.Tensor,
    actual_latent: torch.Tensor,
) -> list[dict[str, Any]]:
    assert sample.multiview is not None
    result = []
    for view, camera in enumerate(sample.multiview.camera_keys):
        latent = _metrics(expected_latent[view], actual_latent[view])
        rgb = _metrics(expected_rgb[view], actual_rgb[view])
        rgb["psnr_db"] = "inf" if rgb["mse"] == 0 else -10.0 * math.log10(rgb["mse"])
        result.append({"camera": camera, "generated_latent": latent, "rgb": rgb})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-args", type=Path, required=True)
    parser.add_argument("--sample-args", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=149)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument(
        "--session-input-device",
        choices=("cpu", "model"),
        default="cpu",
        help="Stage session inputs on CPU or the model device before each call.",
    )
    args = parser.parse_args()
    if args.num_frames <= 1 or (args.num_frames - 1) % 4:
        parser.error("--num-frames must contain 1 + 4 * N frames, with N > 0, for the Wan2.2 tokenizer.")
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else get_world_size()
    if world_size != 1:
        parser.error("The batch/session comparison supports a single process only.")
    sample = OmniSampleArgs.model_validate_json(args.sample_args.read_text())
    if sample.multiview is None or sample.seed is None:
        raise ValueError("Supply resolved multiview arguments and an explicit seed.")
    first_caption = load_caption_chunks(sample, hold_first_caption=True)[0]
    frame_start = sample.multiview.control_frame_start
    if frame_start is None:
        frame_start = first_caption.frame_start
    frame_end = frame_start + args.num_frames
    sample = sample.model_copy(
        update={
            "num_frames": args.num_frames,
            "num_video_frames_per_chunk": args.num_frames,
            "output_dir": args.output_dir,
            "multiview": sample.multiview.model_copy(
                update={
                    "optimize_raw_pixel_memory": False,
                    "use_first_chunk_only": True,
                    "control_frame_start": frame_start,
                }
            ),
        }
    )
    assert sample.multiview is not None
    setup = OmniSetupArgs.model_validate_json(args.setup_args.read_text()).model_copy(
        update={"output_dir": args.output_dir}
    )
    report_path = args.output_dir / "comparison.json"
    source = Path(inspect.getfile(session_module)).resolve()
    report: dict[str, Any] = {
        "status": "loading",
        "head": _git_head(source.parent),
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, Path(__file__).resolve())
        },
        "checkpoint_path": str(setup.checkpoint_path),
        "seed": sample.seed,
        "num_frames": sample.num_frames,
        "fps": sample.fps,
        "camera_keys": sample.multiview.camera_keys,
        "timings_seconds": {},
        "control_frame_range": [frame_start, frame_end],
    }
    reference_path = _validate_reference(args.reference_dir, report) if args.reference_dir is not None else None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "setup_args.json").write_text(setup.model_dump_json(indent=2))
    (args.output_dir / "sample_args.json").write_text(sample.model_dump_json(indent=2))
    _write_report(report_path, report)
    session = None
    try:
        started = time.monotonic()
        pipe = create_inferencer(setup)
        pipe.load_published(setup)
        report["timings_seconds"]["model_load"] = time.monotonic() - started
        executor = cast(InteractiveMoTExecutor, pipe.executor)
        session = session_module.SimulationSession(executor, sample)
        pipeline = executor.pipeline
        input_device = pipeline.tensor_kwargs["device"] if args.session_input_device == "model" else "cpu"
        report["session_input_device"] = str(input_device)
        conditions = native_inputs.multiview_condition_frames(
            sample, temporal_compression_factor=pipeline.tokenizer_vision_gen.temporal_compression_factor
        )
        if any(frame is None for frame in conditions):
            raise ValueError("Supply an opening image for every camera.")
        openings = [frame for frame in conditions if frame is not None]
        control_source = native_inputs.multiview_control_frames(sample, num_frames=frame_end)
        if any(frames.shape[1] < frame_end for frames in control_source):
            raise ValueError("Recorded controls do not cover the requested rollout.")
        controls = torch.stack(
            native_inputs.chunk_control_frames(control_source, frame_start=frame_start, frame_end=frame_end)
        )
        prompts = first_caption.view_prompts
        if prompts is None:
            raise ValueError("Supply native per-camera caption sidecars.")
        report["status"] = "batch"
        _write_report(report_path, report)
        log.info("COMPARISON: native batch started")
        started = time.monotonic()
        batch_rgb, batch_latent = _native_batch(
            pipe, setup, sample, args.output_dir / "batch", controls, openings, prompts
        )
        report["timings_seconds"]["batch"] = time.monotonic() - started
        report["matched_input_pixels_and_captions"] = True
        torch.save({"rgb": batch_rgb, "latent": batch_latent}, args.output_dir / "batch.pt")
        report["status"] = "session"
        _write_report(report_path, report)
        log.info("COMPARISON: session started")
        started = time.monotonic()
        chunks = []
        session.start(
            [frame.to(device=input_device) for frame in openings],
            controls[:, :, :1].to(device=input_device),
            view_prompts=prompts,
        )
        cursor = 1
        while session.next_control_frames:
            stop = cursor + session.next_control_frames
            chunks.append(session.step(controls[:, :, cursor:stop].to(device=input_device)))
            cursor = stop
        session.close()
        report["timings_seconds"]["session"] = time.monotonic() - started
        session_rgb = torch.cat([chunk.rgb for chunk in chunks], dim=2)
        session_latent = torch.cat([_view_latents(chunk.latent, session.num_views) for chunk in chunks], dim=2)
        torch.save({"rgb": session_rgb, "latent": session_latent}, args.output_dir / "session.pt")
        report["chunk_rgb_frames"] = [chunk.rgb.shape[2] for chunk in chunks]
        report["per_camera"] = _camera_metrics(sample, batch_rgb, batch_latent[:, :, 1:], session_rgb, session_latent)
        report["exact_match"] = all(
            camera["generated_latent"]["exact_equal"] and camera["rgb"]["exact_equal"]
            for camera in report["per_camera"]
        )
        report["status"] = "completed"
        _write_report(report_path, report)
        log.info(f"COMPARISON: completed; exact native/session match: {report['exact_match']}")
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        _write_report(report_path, report)
        raise
    finally:
        if session is not None:
            session.close()

    if reference_path is not None:
        report["reference_dir"] = str(args.reference_dir)
        try:
            previous = torch.load(reference_path, map_location="cpu", weights_only=True)
            report["migration_per_camera"] = _camera_metrics(
                sample, previous["rgb"], previous["latent"], session_rgb, session_latent
            )
            report["reference_status"] = "completed"
        except Exception as error:
            report.update(reference_status="failed", reference_error=f"{type(error).__name__}: {error}")
            raise
        finally:
            _write_report(report_path, report)


if __name__ == "__main__":
    main()
