# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Opt-in episode events over the existing rollout feedback transport."""

from typing import Any, Mapping

from cosmos_framework.posttrain.embodied.unit import EpisodeKey


class EpisodeLifecycle:
    def __init__(self, rollout: Any, keys: Mapping[int, EpisodeKey], *, enabled: bool) -> None:
        self.rollout, self.keys, self.enabled = rollout, keys, enabled
        self.active: dict[int, dict[str, Any]] = {}

    def start(self, observations: Mapping[int, dict[str, Any]]) -> None:
        if not self.enabled:
            return
        for lane, obs in observations.items():
            if lane not in self.active:
                # Record before delivery so partially initialized policies are also aborted.
                self.active[lane] = obs
                self._send(lane, "start", obs)

    def observe(self, lane: int, observation: dict[str, Any]) -> None:
        if lane in self.active:
            self.active[lane] = observation

    def end(self, lane: int, *, reason: str = "complete") -> None:
        if lane in self.active:
            obs = self.active.pop(lane)
            self._send(lane, "end", obs, reason=reason)

    def abort(self) -> None:
        for lane in list(self.active):
            try:
                self.end(lane, reason="aborted")
            except Exception as exc:
                # Never replace the inference/simulation fault with a cleanup fault.
                print(f"[policy] episode cleanup failed for {self.keys[lane].slug()}: {exc!r}", flush=True)

    def _send(self, lane: int, event: str, obs: dict[str, Any], *, reason: str = "") -> None:
        self.rollout.feedback(
            [obs],
            context={"episode_events": [{"event": event, "stream": self.keys[lane].slug(), "reason": reason}]},
        )
