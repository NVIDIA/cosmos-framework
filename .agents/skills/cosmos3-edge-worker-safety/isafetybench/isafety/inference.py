# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Batch Reasoner inference over a list of clips.

This drives ``cosmos_framework.scripts.inference`` with ``model_mode=reasoner``.

Why the framework entrypoint rather than ``transformers`` directly: the public
``nvidia/Cosmos3-Edge`` snapshot stores the language-model projections under
their pre-remap names (``to_q`` / ``to_k`` / ``to_v`` / ``to_out``), while the
live module tree expects ``model.language_model.layers.N.mixer.{q,k,v,o}_proj``.
``AutoModelForImageTextToText.from_pretrained`` does not apply that remap: it
loads, warns, and hands back a model whose LM is randomly initialised. It
produces fluent-looking token soup rather than raising, so the failure is easy
to mistake for a bad prompt. Only the framework loader converts the keys.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Cosmos3-Edge is a thinking model: the chat template opens a <think> block
# whenever `add_generation_prompt` is set, and the shipped inference CLI has no
# flag to pass `enable_thinking=False`. The base model therefore needs room to
# finish reasoning before it emits the answer; anything it does not finish is a
# truncation, not a wrong prediction, and is counted separately.
DEFAULT_MAX_NEW_TOKENS = 1024

# A post-trained checkpoint answers directly (see prepare.py: the SFT target is
# an empty think block followed by the JSON), so it needs a fraction of that.
SFT_MAX_NEW_TOKENS = 64

# The Framework receives this requested rate, but its processor currently
# reduces each clip to four frames. Keep the argument explicit for provenance;
# do not interpret it as the number of frames that reaches the model.
DEFAULT_VIDEO_FPS = 1.0


@dataclass
class Generation:
    name: str
    text: str
    finished: bool  # the <think> block closed, i.e. the answer is not truncated


def build_sample_file(
    clips: list,
    prompt: str,
    path: str | Path,
    *,
    video_fps: float = DEFAULT_VIDEO_FPS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> Path:
    """Write one JSON object per line for ``cosmos_framework.scripts.inference``.

    JSONL, not JSON: the loader treats a ``.json`` file as exactly one sample
    and fails on a list, while ``.jsonl`` is read one sample per line.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for clip in clips:
            handle.write(
                json.dumps(
                    {
                        "name": clip.clip_id,
                        "model_mode": "reasoner",
                        "prompt": prompt,
                        "vision_path": clip.path,
                        "video_fps": video_fps,
                        "max_new_tokens": max_new_tokens,
                    }
                )
                + "\n"
            )
    return path


def _venv_env(framework_dir: Path) -> dict:
    """Environment for the framework venv, with the torchcodec loader fix."""
    env = os.environ.copy()
    venv = framework_dir / ".venv"
    env["PATH"] = f"{venv / 'bin'}{os.pathsep}{env['PATH']}"
    env["VIRTUAL_ENV"] = str(venv)
    # See env.sh: clearing LD_LIBRARY_PATH outright (as the setup guide says)
    # leaves torchcodec unable to dlopen libnppicc.so.12. Rebuild it from the
    # venv's own nvidia/* wheels so host CUDA still cannot bleed in.
    site = next((venv / "lib").glob("python3.*/site-packages"), None)
    if site is not None:
        libs = sorted(str(p) for p in (site / "nvidia").glob("*/lib"))
        if libs:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    return env


def run_inference(
    sample_file: str | Path,
    output_dir: str | Path,
    checkpoint_path: str | Path,
    framework_dir: str | Path,
    *,
    seed: int = 0,
    overwrite: bool = False,
) -> Path:
    """Run the reasoner over every sample in ``sample_file``.

    Returns ``output_dir``, which holds one subdirectory per sample containing
    ``reasoner_text.txt``.
    """
    framework_dir = Path(framework_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable if not (framework_dir / ".venv").exists() else str(framework_dir / ".venv/bin/python"),
        "-m",
        "cosmos_framework.scripts.inference",
        "--parallelism-preset=latency",
        # The guardrail models are a separate multi-GB download and play no part
        # in classifying an already-captured clip.
        "--no-guardrails",
        "-i",
        str(Path(sample_file).resolve()),
        "-o",
        str(output_dir),
        "--checkpoint-path",
        str(Path(checkpoint_path).resolve()),
        "--seed",
        str(seed),
    ]
    proc = subprocess.run(cmd, cwd=framework_dir, env=_venv_env(framework_dir), capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
        raise RuntimeError(f"reasoner inference failed (exit {proc.returncode}):\n{tail}")
    return output_dir


def collect(output_dir: str | Path) -> dict[str, Generation]:
    """Read every ``<sample>/reasoner_text.txt`` under ``output_dir``."""
    output_dir = Path(output_dir)
    found: dict[str, Generation] = {}
    for text_file in sorted(output_dir.glob("*/reasoner_text.txt")):
        raw = text_file.read_text()
        found[text_file.parent.name] = Generation(
            name=text_file.parent.name, text=raw, finished="</think>" in raw
        )
    return found


def answer_span(generation: Generation) -> str:
    """The part of a generation that carries the answer.

    Everything before ``</think>`` is scratch reasoning and routinely mentions
    several candidate classes; parsing it would score the model's deliberation
    rather than its conclusion.
    """
    if "</think>" in generation.text:
        return generation.text.rsplit("</think>", 1)[1]
    return generation.text
