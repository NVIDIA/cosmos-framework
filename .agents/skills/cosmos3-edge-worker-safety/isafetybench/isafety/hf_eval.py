# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Evaluate a post-trained export with ``transformers``.

Why a second inference path exists in this recipe
-------------------------------------------------
The base snapshot and a post-trained export need *different* loaders, and each
one silently misbehaves with the other's:

* ``nvidia/Cosmos3-Edge`` stores the LM under pre-remap names
  (``to_q``/``to_k``/``to_v``/``to_out``). ``transformers`` does not apply the
  remap, so it returns a randomly-initialised LM — see ``inference.py``. The
  base model must go through ``cosmos_framework.scripts.inference``.
* A training export (``hf_exports/iter_N/``) holds post-remap ``transformers``
  keys (``lm_head.weight``, ``model.language_model.*``). The framework
  inference path cannot read it: ``CheckpointType`` classifies it as a diffusers
  checkpoint because of a stale copied ``transformer/`` index, and even with
  that removed the key names don't match the omni net. ``export_model`` is not
  an option either — it reads ``vlm_config.pretrained_weights.backbone_path``,
  which only exists on generator (VFM) configs, and raises ``KeyError`` on a
  reasoner run.

So the export is scored here, the way ``cosmos_framework.scripts.reasoner.eval_videophy2``
scores its own.

Cost note: the Edge port has no KV cache ("accepted for API parity; no cache
support"), so every generated token re-runs the full prefill — about 0.77 s per
token at 12k input tokens. Keep ``max_new_tokens`` just above the length of the
expected answer; the target is roughly 30 tokens.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from .inference import DEFAULT_VIDEO_FPS

# The answer is "</think>\n" plus a one-line JSON object — ~30 tokens. The cap is
# deliberately tight because generation cost is linear in tokens with no cache.
DEFAULT_MAX_NEW_TOKENS = 48


def load(checkpoint_path: str | Path, device: str = "cuda:0"):
    """Load a training export plus its bundled Edge processor."""
    # Importing the package registers model_type="cosmos3_edge" with the
    # transformers Auto classes (framework-native classes, no remote code).
    # Skill note (not in the source): both imports name the modules of the
    # framework checkout that contains this skill; the source imported
    # cosmos_framework.model.generator.reasoner.cosmos3_edge and
    # cosmos_framework.data.generator.processors.cosmos3_edge_processing.
    import cosmos_framework.model.reasoner.edge  # noqa: F401
    from transformers import AutoModelForImageTextToText

    from cosmos_framework.data.reasoner.processors.cosmos3_edge_processing import (
        build_cosmos3_edge_processor,
    )

    checkpoint_path = str(checkpoint_path)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint_path, dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    # AutoProcessor silently degrades to a bare tokenizer on native Edge
    # snapshots; build the framework port from the export's bundled files.
    processor = build_cosmos3_edge_processor(checkpoint_path)
    if getattr(processor, "tokenizer", None) is not None:
        # Left-pad so generated tokens land at the true end of each sequence.
        processor.tokenizer.padding_side = "left"
    return model, processor


def generate(
    model,
    processor,
    clips: list,
    prompt: str,
    *,
    device: str = "cuda:0",
    video_fps: float = DEFAULT_VIDEO_FPS,
    pin_sampling: bool = False,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    progress_every: int = 20,
) -> dict[str, str]:
    """Return ``{clip_id: generated_text}`` for each clip.

    ``pin_sampling=False`` preserves the Framework/processor default, which
    reduces each decoded list to four frames. Set ``pin_sampling=True`` with
    ``video_fps=2.0`` to retain the sampling used during training.
    """
    from cosmos_framework.inference.inference import _decode_reasoner_video

    outputs: dict[str, str] = {}
    started = time.time()
    for index, clip in enumerate(clips):
        video = _decode_reasoner_video(clip.path, video_fps)
        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video["frames"],
                        "fps": video["fps"],
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        processor_kwargs = {}
        if pin_sampling:
            frame_count = len(video["frames"])
            # Skill note (not in the source): frames_indices added. With do_sample_frames=False this
            # repository's processor computes each frame's timestamp from video_metadata.frames_indices
            # and stops with "'NoneType' object has no attribute 'tolist'" when the key is missing. The
            # decoded frames are used as they are, so the indices are 0..frame_count-1 at video["fps"].
            processor_kwargs = {
                "do_sample_frames": False,
                "video_metadata": {
                    "fps": video["fps"],
                    "total_num_frames": frame_count,
                    "duration": frame_count / video["fps"],
                    "frames_indices": list(range(frame_count)),
                },
            }
        inputs = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            **processor_kwargs,
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = generated[:, inputs["input_ids"].shape[-1] :]
        outputs[clip.clip_id] = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

        if progress_every and (index + 1) % progress_every == 0:
            rate = (time.time() - started) / (index + 1)
            remaining = rate * (len(clips) - index - 1)
            print(f"  {index + 1}/{len(clips)}  {rate:.1f}s/clip  ~{remaining / 60:.0f} min left", flush=True)
    return outputs


def answer_span(text: str) -> str:
    """Drop the scratch reasoning, keep the conclusion.

    A correctly post-trained checkpoint closes its think block immediately, so
    this is usually a no-op — but it keeps scoring identical to the zero-shot
    path, which does need it.
    """
    return text.rsplit("</think>", 1)[1] if "</think>" in text else text


def finished(text: str) -> bool:
    return "</think>" in text
