# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""VPP2 history selection over unchanged encoded camera frames."""

import time
import zlib
from collections import deque

import msgpack

MAX_OBSERVE_BATCH_FRAMES = 32


class History:
    def __init__(self, metadata: dict) -> None:
        if (metadata.get("protocol"), metadata.get("history_frames"), metadata.get("history_stride")) != (
            "vpp2-history-v1",
            8,
            25,
        ):
            raise ValueError("Unsupported VPP2 history contract")
        self.metadata = dict(metadata)
        replan_steps = metadata.get("replan_steps")  # the server's --replan-steps
        if type(replan_steps) is not int or not 1 <= replan_steps <= 32:
            raise ValueError("replan_steps must be an integer from 1 to 32")
        self.history_span = (metadata["history_frames"] - 1) * metadata["history_stride"]
        # Capacity follows the physical history window, not the upload strategy.
        self.frames = deque()
        self.anchor = None
        self.current = None
        self.step = -1
        self.inferences = 0
        self.encoding_ms = 0.0

    def observe(self, observation: dict, *, step: int | None = None) -> None:
        step = self.step + 1 if step is None else step
        if type(step) is not int or step < 0 or step <= self.step:
            raise ValueError("Observation physical step must strictly increase")
        if self.step == -1 and step != 0:
            raise ValueError("Episode history must begin at physical step zero")
        # The transport decoder owns these dictionaries; callers must not mutate
        # them after observation. Retain encoded RGB only for past frames.
        frame = {
            "vision": {
                name: {"color": observation["vision"][name]["color"]}
                for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
            }
        }
        started = time.perf_counter()
        frame = zlib.compress(msgpack.packb(frame, use_bin_type=True), level=1)
        self.encoding_ms += (time.perf_counter() - started) * 1000
        self.step = step
        self.frames.append((self.step, frame))
        while self.frames[0][0] < self.step - self.history_span:
            self.frames.popleft()
        if self.anchor is None:
            self.anchor = frame
        self.current = observation

    def observe_batch(self, observations: list[dict]) -> None:
        """Accept ordered observations; required history is checked only at inference."""
        if not isinstance(observations, list) or not 1 <= len(observations) <= MAX_OBSERVE_BATCH_FRAMES:
            raise ValueError(f"Expected 1 to {MAX_OBSERVE_BATCH_FRAMES} observations")
        previous = self.step
        for item in observations:
            if not isinstance(item, dict) or type(item.get("step")) is not int:
                raise ValueError("Observation step must be an integer")
            step = item["step"]
            if step < 0 or step <= previous or (previous == -1 and step != 0):
                raise ValueError("Observation physical steps must start at zero and strictly increase")
            if not isinstance(item.get("observation"), dict):
                raise ValueError("Observation must be a mapping")
            previous = step
        for item in observations:
            self.observe(item["observation"], step=item["step"])

    def request(self, context: dict | None = None) -> dict:
        if self.current is None:
            raise ValueError("No local observations; start a new episode after losing history")
        available = dict(self.frames)
        selected = [0] + [
            max(0, self.step - offset * self.metadata["history_stride"])
            for offset in reversed(range(self.metadata["history_frames"]))
        ]
        unique = list(dict.fromkeys(selected))
        missing = [step for step in unique if step != 0 and step not in available]
        if missing:
            raise ValueError(f"Missing required physical history frames: {missing}")
        frames = [self.anchor if step == 0 else available[step] for step in unique]
        instruction = self.current.get("task_instruction", self.current.get("instruction"))
        if context is not None:
            if not isinstance(context, dict) or set(context) != {"step", "instruction"}:
                raise ValueError("Inference context requires only step and instruction")
            if type(context["step"]) is not int or context["step"] != self.step:
                raise ValueError("Inference context must identify the latest physical observation step")
            instruction = context["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A nonempty instruction is required")
        seed = self.metadata["seed"] + self.inferences
        return dict(
            protocol="vpp2-history-v1",
            frame_codec="msgpack-zlib",
            frames=frames,
            indices=[unique.index(step) for step in selected],
            state=self.current["state"],
            instruction=instruction,
            action_seed=seed,
            video_seed=seed + self.metadata["video_seed_offset"],
        )

    def committed(self) -> None:
        self.inferences += 1
        self.encoding_ms = 0.0


def decompress_frame(data: bytes) -> bytes:
    """Bound decompression before upstream numpy/image decoding."""
    decoder = zlib.decompressobj()
    result = decoder.decompress(data, 16 << 20)
    if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("Invalid or oversized compressed camera frame")
    return result
