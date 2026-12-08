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

"""Example driver: load once and supply recorded controls one AR step at a time.

Pass setup_args.json and sample_args.json from a compatible multiview inference
run. The example supplies recorded control images through the session interface
and saves generated camera videos. Paths in the resolved argument files must be
accessible on this host. The example holds the first caption for the rollout;
by default its length follows the native first-caption window, or --num-frames
can select another finite horizon. Later caption chunks are not replayed.
"""

from cosmos_framework.runtime.launch.script_init import init_script

if __name__ == "__main__":
    init_script()

import argparse
from pathlib import Path
from typing import cast

import torch

from cosmos_framework.inference.pipelines.interactive.session import SimulationSession
from cosmos_framework.inference.postprocessing.media import save_img_or_video
from cosmos_framework.inference.preprocessing.multiview import (
    chunk_control_frames,
    multiview_condition_frames,
    multiview_control_frames,
)
from cosmos_framework.inference.preprocessing.multiview_captions import (
    chunk_frame_count,
    load_caption_chunks,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs, OmniSetupArgs
from cosmos_framework.inference.runner import create_inferencer
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.interactive.executor import InteractiveMoTExecutor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-args", type=Path, required=True)
    parser.add_argument("--sample-args", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, help="Override the native first-caption rollout length.")
    args = parser.parse_args()
    sample = OmniSampleArgs.model_validate_json(args.sample_args.read_text()).model_copy(
        update={"output_dir": args.output_dir}
    )
    setup = OmniSetupArgs.model_validate_json(args.setup_args.read_text()).model_copy(
        update={"output_dir": args.output_dir}
    )
    if sample.multiview is None:
        raise ValueError("Supply resolved multiview arguments.")
    first_caption = load_caption_chunks(sample, hold_first_caption=True)[0]
    num_frames = chunk_frame_count(sample, [first_caption]) if args.num_frames is None else args.num_frames
    if num_frames <= 1 or (num_frames - 1) % 4:
        parser.error("The rollout must contain 1 + 4 * N frames, with N > 0, for the Wan2.2 tokenizer.")
    sample = sample.model_copy(
        update={
            "num_frames": num_frames,
            "num_video_frames_per_chunk": num_frames,
            "multiview": sample.multiview.model_copy(update={"use_first_chunk_only": True}),
        }
    )
    assert sample.multiview is not None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipe = create_inferencer(setup)
    pipe.load_published(setup)  # Model weights are loaded once.
    executor = cast(InteractiveMoTExecutor, pipe.executor)
    conditions = multiview_condition_frames(
        sample, temporal_compression_factor=executor.pipeline.tokenizer_vision_gen.temporal_compression_factor
    )
    if any(frame is None for frame in conditions):
        raise ValueError("The example requires an opening image for every camera.")
    openings = [frame for frame in conditions if frame is not None]
    frame_start = sample.multiview.control_frame_start
    if frame_start is None:
        frame_start = first_caption.frame_start
    frame_end = frame_start + sample.num_frames
    control_source = multiview_control_frames(sample, num_frames=frame_end)
    if any(frames.shape[1] < frame_end for frames in control_source):
        raise ValueError(f"Recorded controls must cover source frames [{frame_start}, {frame_end}).")
    controls = torch.stack(chunk_control_frames(control_source, frame_start=frame_start, frame_end=frame_end))
    prompts = first_caption.view_prompts
    if prompts is None:
        raise ValueError("The example requires native per-camera caption sidecars.")

    session = SimulationSession(executor, sample)
    chunks: list[torch.Tensor] = []
    try:
        session.start(openings, controls[:, :, :1], view_prompts=prompts)
        cursor = 1
        while session.next_control_frames:
            stop = cursor + session.next_control_frames
            chunk = session.step(controls[:, :, cursor:stop])
            chunks.append(chunk.rgb)
            log.info(f"Controls [{cursor}, {stop}): returned {chunk.rgb.shape[2]} RGB frames per camera")
            cursor = stop
    finally:
        session.close()
    pixels = torch.cat(chunks, dim=2)
    for view, camera_key in enumerate(sample.multiview.camera_keys):
        save_img_or_video(
            pixels[view], str(args.output_dir / camera_key), fps=sample.multiview.output_fps or sample.fps
        )


if __name__ == "__main__":
    main()
