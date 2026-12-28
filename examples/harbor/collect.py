# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Collect an explicitly registered, synchronous Harbor group and its verifier receipts."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from examples.harbor.adapter import HarborSession
from examples.harbor.policy import ACTIONS
from examples.harbor.trajectory import AGENT, PolicySnapshot


def write(path: Path, data: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as f:
        f.write(blob)
    return digest(blob)


@dataclass(frozen=True)
class Attempt:
    name: str
    session: str
    group: str
    reward: float
    directory: Path
    version: int
    purpose: str
    manifest_sha256: str

    @property
    def root(self):
        return self.directory.parent.parent

    def verify(self) -> dict:
        # Own, newly created attempts only. Never accept a directory supplied by an external producer.
        root = self.root
        folder = root / "state" / "attempts" / self.name
        manifest = (folder / "manifest.json").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != self.manifest_sha256:
            raise ValueError("Attempt manifest changed")
        data = (folder / "result.json").read_bytes()
        if json.loads(manifest)["files"] != {"result.json": digest(data)}:
            raise ValueError("Attempt result changed")
        info = json.loads(data)
        trial = root / "trials" / self.name
        if (
            info["session_id"] != self.session
            or info["unit_id"] != f"{self.group}-{self.name}"
            or info["purpose"] != self.purpose
            or info["primary_score"] != self.reward
            or info["rewards"] != {"reward": self.reward}
            or info["identity_sha256"] != digest((root / "registration.json").read_bytes())["sha256"]
            or info["service_identity_sha256"] != digest((root / "policy.json").read_bytes())["sha256"]
            or info["trial_files"] != files(trial, TRIAL_FILES)
            or info["trajectory"]["files"] != files(self.directory, info["trajectory"]["files"])
        ):
            raise ValueError("Mismatched trial, reward or trajectory")
        if receipt := info["sft_trajectory"]:
            path = root / "sft_trajectories" / self.session
            if (
                self.purpose != "training"
                or self.reward != 1.0
                or receipt["session_id"] != self.session
                or receipt["files"] != files(path, receipt["files"])
            ):
                raise ValueError("Inconsistent supervised snapshot")
        elif self.purpose == "training" and self.reward == 1.0:
            raise ValueError("Successful training attempt missing SFT receipt")
        return info


def digest(blob: bytes) -> dict:
    return {"size": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


TRIAL_FILES = (
    "logs/input/instruction.md",
    "logs/input/task.toml",
    "logs/input/environment/records.json",
    "logs/input/tests/test.sh",
    "logs/input/tests/expected.json",
    "work/records.json",
    "work/lookup.txt",
    "work/submit.txt",
    "logs/verifier/reward.txt",
)


def files(folder: Path, names) -> dict:
    # Re-read only the known files in this producer's private trial.
    out = {}
    for name in names:
        path = folder / name
        if path.resolve() != path or not path.is_file() or not path.is_relative_to(folder):
            raise ValueError("Unexpected file in trial")
        out[name] = digest(path.read_bytes())
    return out


def play(
    root: Path, snapshot: PolicySnapshot, slot: int, seed: int, generator: torch.Generator, *, split: str
) -> Attempt:
    purpose = {"train": "training", "eval": "evaluation"}[split]
    name = f"slot-{slot:03d}"
    trial = root / "trials" / name
    task = HarborSession(split, trial / "work", trial / "logs", seed)
    group = root.name
    unit = f"{group}-{name}"
    record = snapshot.episode(episode_id=unit, group_id=group, purpose=purpose)
    identity = snapshot.resource_identity
    version = identity["weight_version"]
    messages = [{"role": "user", "content": task.instruction}]
    for turn in range(2):
        if tuple(task.choices()) != ACTIONS:
            raise ValueError("Task does not match the registered action space")
        prompt = snapshot.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False
        )
        token = record.sample(prompt, messages=messages, generator=generator)
        value = ACTIONS[identity["action_ids"].index(token)]
        observation = task.choose(value)
        messages.append({"role": "assistant", "content": value})
        if turn == 0:
            messages.append({"role": "user", "content": observation})
    # Propagate transport and verifier failures. Only a completed verdict can produce a zero.
    reward = asyncio.run(task.verify())
    folder = root / "trajectories" / record.session_id
    rl_files = record.seal(folder)
    trace = json.loads((folder / "trace.json").read_bytes())
    if (
        trace["state"] != "SEALED"
        or trace["session_id"] != record.session_id
        or trace["metadata"]["resource_identity"] != identity
        or trace["metadata"]["purpose"] != purpose
        or len(trace["requests"]) != 2
        or any(
            r["status"] != "completed"
            or r["weight_version_spans"] != [{"start": 0, "end": 1, "weight_version": version}]
            for r in trace["requests"]
        )
    ):
        raise ValueError("Incomplete rollout or version drift")
    sft = record.save_sft(root) if split == "train" and reward == 1.0 else None
    result = root / "state" / "attempts" / name
    header = dict(
        attempt=1,
        unit_id=unit,
        identity_sha256=hashlib.sha256((root / "registration.json").read_bytes()).hexdigest(),
        service_identity_sha256=hashlib.sha256((root / "policy.json").read_bytes()).hexdigest(),
    )
    item = write(
        result / "result.json",
        dict(
            **header,
            status="completed",
            success=reward == 1.0,
            primary_score=reward,
            rewards={"reward": reward},
            artifact_complete=True,
            session_id=record.session_id,
            trial_files=files(trial, TRIAL_FILES),
            trajectory={"directory": folder.relative_to(root).as_posix(), "files": rl_files},
            sft_trajectory=sft,
            purpose=purpose,
            verifier="harbor",
            turns=2,
        ),
    )
    pinned = write(
        result / "manifest.json",
        dict(**header, protocol="posttrain.agent-attempt.v5", complete=True, files={"result.json": item}),
    )
    return Attempt(name, record.session_id, group, reward, folder, version, purpose, pinned["sha256"])


def collect(root: Path, snapshot: PolicySnapshot, size: int, seed: int, generator: torch.Generator, *, split: str):
    root.mkdir()
    write(root / "policy.json", snapshot.resource_identity)
    write(
        root / "registration.json",
        dict(
            split=split,
            group=root.name,
            agent=AGENT,
            seed=seed,
            count=size,
            primary_reward="reward",
            success_value=1,
            actions=list(ACTIONS),
            turns=2,
        ),
    )
    attempts = [play(root, snapshot, i, seed, generator, split=split) for i in range(size)]
    snapshot.check()
    evidence = [a.verify() for a in attempts]
    for key in ("logs/input/instruction.md", "logs/input/environment/records.json", "logs/input/tests/test.sh"):
        if len({v["trial_files"][key]["sha256"] for v in evidence}) != 1:
            raise ValueError("Mixed task inputs in one group")
    write(
        root / "verdicts.json",
        {
            "scores": [a.reward for a in attempts],
            "sessions": [a.session for a in attempts],
            "manifests": {a.name: a.manifest_sha256 for a in attempts},
        },
    )
    return attempts
