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

"""Native (in-model) prompt upsampling on the standalone route (RF-030-upsampling).

``prompt_upsampling: true`` without an endpoint selects the original native upsampler: the
request's prompt reaches the reasoner tower through the V4.2 template with the request's
sampling knobs (defaults 20000 / 0.7 / 0.8 / 20 / 1.0 / 1.5 / seed 3407, ``do_sample`` always on),
the cleaned reply replaces the conditional captions handed to the executor (t2i verbatim, video
tasks re-serialized with the clip duration), the negative prompt and the text guardrail keep the
request's prompt, and the endpoint ("dense") path of tracked change is untouched.
"""

from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

from cosmos_framework.inference import runner
from cosmos_framework.inference.runner_test import (  # noqa: F401  # fixture reuse
    _RANK0_T2I_TREE,
    FakeGuardrails,
    RecordingNet,
    RecordingPipeline,
    _receipt,
    _request,
    _snapshot,
    pipeline,
)
from cosmos_framework.inference.services.prompts import SYSTEM_MESSAGE, build_user_text

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

FENCED_REPLY = '```json\n{"subjects": ["a red cube"], "scene_imagination": "x"}\n```'


@pytest.fixture
def native(pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch) -> RecordingPipeline:
    """The runner_test pipeline stand-in with the attributes the original model exposed to the upsampler."""
    monkeypatch.delenv("PROMPT_UPSAMPLER_ENDPOINT_URL", raising=False)
    pipeline.parallel_dims = None  # single process: no CP / CFGP broadcast
    pipeline.net.reply = FENCED_REPLY
    return pipeline


def _reasoner_kwargs(pipeline: RecordingPipeline) -> dict[str, Any]:
    assert len(pipeline.net.calls) == 1, pipeline.net.calls
    call = dict(pipeline.net.calls[0])
    call.pop("input_ids")
    return call


def test_t2i_native_upsampling_feeds_the_cleaned_reply_verbatim_to_the_model(
    tmp_path: Path, native: RecordingPipeline
) -> None:
    request = _request(tmp_path, seed=4, prompt_upsampling=True)
    result = runner.run_inference([request], tmp_path / "out", pipeline=native)[0]
    assert result.status == "success"
    # The original hard-coded do_sample=True and mapped the request's prompt_upsampler_* defaults
    # (args.py _build_prompt_upsampling: 20000 / 0.7 / 0.8 / 20 / 1.0 / 1.5 / 3407) onto the reasoner call.
    assert _reasoner_kwargs(native) == {
        "max_new_tokens": 20000,
        "eos_token_id": 2,
        "pad_token_id": 2,
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "repetition_penalty": 1.0,
        "presence_penalty": 1.5,
        "seed": 3407,
        "return_only_new_tokens": True,
    }
    # The V4.2 t2i template carries the request geometry (256 "1,1" -> 256x256) under the upsampler's own
    # system message, whatever the model's use_system_prompt setting.
    receipt = _receipt(tmp_path / "out" / "sample")
    expected_ids = native.text_tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {
                "role": "user",
                "content": build_user_text(
                    "t2i", "A red cube.", aspect_ratio="1,1", resolution_w=256, resolution_h=256
                ),
            },
        ],
        tokenize=True,
        add_generation_prompt=True,
    )
    assert native.net.calls[0]["input_ids"].tolist() == [expected_ids]
    # t2i keeps the fenced reply verbatim and skips the resolution template (inference.py:807-810).
    assert native.calls[0]["prompts"] == [FENCED_REPLY]
    assert receipt["args"]["native_prompt_upsampling"] is True and receipt["args"]["prompt"] == "A red cube."
    assert receipt["args"]["aspect_ratio"] == "1,1"


def test_video_native_upsampling_restamps_the_duration_into_bare_json(
    tmp_path: Path, native: RecordingPipeline
) -> None:
    native.net.reply = '```json\n{"temporal_caption": "a cube spins", "duration": "0:07", "fps": 24}\n```'
    request = _request(tmp_path, num_frames=17, prompt_upsampling=True)
    result = runner.run_inference([request], tmp_path / "out", pipeline=native)[0]
    assert result.status == "success"
    # 17 frames at the text2video default 24 fps -> duration_secs = max(1, 17 // 24) = 1 (omni_mot_model.py:5350);
    # the video tasks strip the fence, overwrite `duration` and re-dump with json's default separators (:6329-6334).
    assert native.calls[0]["prompts"] == [json.dumps({"temporal_caption": "a cube spins", "duration": "1s", "fps": 24})]
    user_text = native.text_tokenizer.decode(native.net.calls[0]["input_ids"][0].tolist(), skip_special_tokens=True)
    assert 'duration: "0:01"' in user_text and "fps: 24" in user_text and 'aspect_ratio: "16,9"' in user_text


def test_explicit_prompt_upsampler_fields_reach_the_reasoner_call(tmp_path: Path, native: RecordingPipeline) -> None:
    request = _request(
        tmp_path,
        prompt_upsampling=True,
        prompt_upsampler_seed=11,
        prompt_upsampler_temperature=0.0,
        prompt_upsampler_top_k=0,
        prompt_upsampler_top_p=0.5,
        prompt_upsampler_repetition_penalty=1.1,
        prompt_upsampler_presence_penalty=0.0,
        prompt_upsampler_max_tokens=64,
    )
    assert runner.run_inference([request], tmp_path / "out", pipeline=native)[0].status == "success"
    call = _reasoner_kwargs(native)
    # temperature 0 is forwarded as is: the original still sampled (`logits / 1e-6` then multinomial).
    assert (call["seed"], call["temperature"], call["top_k"], call["top_p"]) == (11, 0.0, 0, 0.5)
    assert (call["repetition_penalty"], call["presence_penalty"], call["max_new_tokens"]) == (1.1, 0.0, 64)
    assert call["do_sample"] is True


def test_negative_prompt_and_text_guardrail_keep_the_request_prompt(
    tmp_path: Path, native: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGuardrails(monkeypatch)
    request = _request(tmp_path, prompt_upsampling=True, negative_prompt="blurry")
    result = runner.run_inference([request], tmp_path / "out", pipeline=native, guardrails=True)[0]
    assert result.status == "success"
    # The original's outer data_batch kept the request prompt (the upsampler returned a copy), so the
    # save-phase text guardrail checked the request's caption, and negatives were never upsampled.
    assert native.calls[0]["prompts"] == [FENCED_REPLY]
    assert native.calls[0]["negative_prompts"] == ["blurry\n\nMeta: This image is of 256x256 resolution."]
    assert fake.text.seen == ["A red cube."]


def test_json_object_prompt_is_not_upsampled_again(tmp_path: Path, native: RecordingPipeline) -> None:
    request = _request(tmp_path, prompt='{"subjects": ["a cube"]}', prompt_upsampling=True)
    result = runner.run_inference([request], tmp_path / "out", pipeline=native)[0]
    assert result.status == "success"
    # inference.py:660-664: a bare JSON object counts as already upsampled; the JSON prompt path then
    # injects the metadata (preprocessing/prompts.py) and no reasoner call happens.
    assert native.net.calls == []
    assert json.loads(native.calls[0]["prompts"][0])["resolution"] == {"H": 256, "W": 256}


def test_image_to_video_opt_in_fails_like_the_original_without_a_visual_tower(
    tmp_path: Path, native: RecordingPipeline
) -> None:
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8), mode="RGB").save(tmp_path / "frame.png")
    request = _request(
        tmp_path,
        model_mode="image2video",
        num_frames=5,
        vision_path=str(tmp_path / "frame.png"),
        prompt_upsampling=True,
    )
    # The original routed a conditioned video request to the i2v upsampler, which requires a reasoner
    # with a visual tower (inference.py:682-685); the published route loads none, so the request fails
    # before any sampling, with the original message.
    with pytest.raises(ValueError, match="visual tower"):
        runner.run_inference([request], tmp_path / "out", pipeline=native)
    assert native.calls == [] and native.net.calls == []


# A model loaded with its visual tower upsamples the request with its first frame, as the original did; that
# execution, and the endpoint path's, are in runner_i2v_upsampling_test.py (a file the CPU L0 jobs select).


def test_reasoner_requests_ignore_the_opt_in_like_the_original(tmp_path: Path, native: RecordingPipeline) -> None:
    native.net.reply = "a blue cube"
    request = _request(tmp_path, model_mode="reasoner", prompt="Describe.", prompt_upsampling=True)
    result = runner.run_inference([request], tmp_path / "out", pipeline=native)[0]
    assert result.status == "success"
    # The original reasoner batch path never called the upsampler (inference.py:3421-3508); exactly one
    # reasoner call runs, with the reasoner defaults, not the upsampler's sampling knobs.
    assert len(native.net.calls) == 1 and native.net.calls[0]["do_sample"] is False
    assert (tmp_path / "out" / "sample" / "reasoner_text.txt").read_text() == "a blue cube"




def test_size_table_gate_applies_to_the_endpoint_path_only(tmp_path: Path, native: RecordingPipeline) -> None:
    # The fixture's VLM name is not in the original upsampler size table; the native path never consulted it.
    assert native.snapshot.config["model"]["config"]["vlm_config"]["model_name"] == "nvidia/Cosmos3-Nano-Reasoner"
    request = _request(tmp_path, prompt_upsampling=True)
    assert runner.run_inference([request], tmp_path / "out", pipeline=native)[0].status == "success"
    assert len(native.net.calls) == 1


# ---- tracked change post-landing review F1 (test strength): the native upsampling block runs inside the generation vote ----


class _ScriptedReasonerNet(RecordingNet):
    """The runner_test reasoner stand-in scripted per rank: one rank's AR loop fails, every other rank replies."""

    def __init__(self, *, rank: int, failing_rank: int | None) -> None:
        super().__init__()
        self.reply = FENCED_REPLY
        self.rank = rank
        self.failing_rank = failing_rank
        self.raised: list[bool] = []

    def generate_reasoner_text(self, **kwargs: Any) -> torch.Tensor:
        if self.rank == self.failing_rank:
            self.calls.append(kwargs)
            self.raised.append(True)
            raise RuntimeError("scripted reasoner failure")
        self.raised.append(False)
        return super().generate_reasoner_text(**kwargs)


def _two_rank_native_upsampling_worker(rank: int, directory: str, scenario: dict[str, Any]) -> None:
    """``runner_test._two_rank_runner_worker`` for the native upsampling nodes, on one of two gloo ranks.

    The base worker cannot host these nodes: its pipeline stand-in has no ``parallel_dims`` (the service reads
    it for the CP / CFGP broadcast; ``None`` is the documented no-op, as in the single-process ``native``
    fixture), its reasoner cannot be scripted per rank, and it wraps ``generate`` in a collective that every rank
    is assumed to reach. A rank that fails in the reasoner never reaches it, and gloo then pairs that collective
    with the vote's ``all_reduce`` (an int64 against the int32 flag: a garbage sum on one rank and a hard
    ``gloo::EnforceNotMet`` abort on the other, measured). This mirror keeps the plain recording ``generate``.
    """
    root = Path(directory)
    # The runner reads the torchrun environment at call time; an endpoint variable would select the dense path.
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    os.environ.pop("PROMPT_UPSAMPLER_ENDPOINT_URL", None)
    # 60 s: under the CI pod's 4 xdist workers each spawning two children, torch import can exceed the 15 s the
    # single-session workers use; the assertions below never depend on this timeout (REVIEW tracked change CI note).
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo-init'}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    report: dict[str, Any] = {"rank": rank}
    try:
        fake = RecordingPipeline(_snapshot(root))
        fake.parallel_dims = None
        fake.net = _ScriptedReasonerNet(rank=rank, failing_rank=scenario.get("reasoner_fails_on_rank"))
        out_dir = root / f"out-{rank}"
        try:
            results = runner.run_inference(
                [root / scenario["request"]], out_dir, pipeline=fake, device="cpu", local_files_only=True
            )
            report["results"] = [[result.name, result.status, result.message] for result in results]
        except Exception as error:
            report["error"] = {"type": type(error).__name__, "message": str(error)}
        report["calls"] = [{"prompts": call["prompts"], "seed": call["seed"]} for call in fake.calls]
        report["reasoner_calls"] = [
            {"seed": call.get("seed"), "do_sample": call.get("do_sample"), "raised": raised}
            for call, raised in zip(fake.net.calls, fake.net.raised, strict=True)
        ]
        report["files"] = (
            sorted(str(path.relative_to(out_dir)) for path in out_dir.rglob("*") if path.is_file())
            if out_dir.exists()
            else []
        )
        report["initialized"] = dist.is_initialized()
    finally:
        (root / f"rank-{rank}.json").write_text(json.dumps(report))
        dist.destroy_process_group()


def _run_two_native_ranks(tmp_path: Path, scenario: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``runner_test._run_two_ranks`` with the worker above: the same deadline, cleanup and report contract."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    context = mp.spawn(_two_rank_native_upsampling_worker, args=(str(tmp_path), scenario), nprocs=2, join=False)
    try:
        deadline = time.monotonic() + 180
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("The two-rank native upsampling run did not complete within 180 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    reports = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert [report["rank"] for report in reports] == [0, 1]
    return reports[0], reports[1]


_UPSAMPLER_CALL = {"seed": 3407, "do_sample": True}


# Two spawned children re-import the inference stack; budgeted like the runner_test two-rank nodes.
@pytest.mark.timeout(240)
def test_two_rank_native_upsampling_failure_on_one_rank_aborts_both_ranks(tmp_path: Path) -> None:
    """Rank 1's reasoner raises inside the native upsampling: the generation vote aborts rank 0 as well.

    The block (``infer_native_upsample_task`` -> ``apply_native_prompt_upsampling`` -> ``generate``) runs
    inside the generation ``sync_distributed_errors``; nothing else pins that. The tracked change post-landing probe
    moved it above the vote: every CPU and two-rank node still passed while rank 0 returned a success receipt
    and rank 1 raised (rank 1's exception left ``run_pass`` outside any vote, rank 0's generation vote paired
    with rank 1's receipt vote, both flags 0). This node fails on that probe: rank 0 must leave with the peer
    error and an error receipt, never with ``results``.
    """
    _request(tmp_path, seed=4, prompt_upsampling=True)
    rank0, rank1 = _run_two_native_ranks(tmp_path, {"request": "sample.json", "reasoner_fails_on_rank": 1})
    first = tmp_path / "out-0" / "sample"
    # Every rank reached its own reasoner once, with the upsampler's seed and sampling on; rank 1 failed there
    # and never generated.
    assert rank0["reasoner_calls"] == [{**_UPSAMPLER_CALL, "raised": False}]
    assert rank1["reasoner_calls"] == [{**_UPSAMPLER_CALL, "raised": True}]
    assert rank1["calls"] == []
    # Both ranks leave through the vote: the failing rank with its own error, the writer with the original
    # cross-rank message; no rank returns results.
    assert "results" not in rank0 and "results" not in rank1
    # The original's abort form on both ranks: a ValueError naming the sample, chained from the rank's own error
    # (rank 1) or from the vote's peer error (rank 0).
    assert rank1["error"] == {
        "type": "ValueError",
        "message": "Error generating sample 'sample': scripted reasoner failure",
    }
    assert rank0["error"] == {
        "type": "ValueError",
        "message": "Error generating sample 'sample': A different GPU rank failed.",
    }
    # The stand-in reasoner is not collective (no mesh, no broadcast), so the writer learns of the peer's
    # failure at the vote only, after its own generation from the rewritten prompt completed and was saved, as
    # in test_two_rank_failure_protocol[runtime-rank1]; its receipt records the voted failure, never a success.
    assert rank0["calls"] == [{"prompts": [FENCED_REPLY], "seed": [4]}]
    assert rank0["files"] == _RANK0_T2I_TREE and rank1["files"] == []
    receipt = _receipt(first)
    assert receipt["status"] == "error"
    assert receipt["message"] == "Error generating sample 'sample': A different GPU rank failed."
    assert receipt["args"]["native_prompt_upsampling"] is True
    assert rank0["initialized"] and rank1["initialized"]


@pytest.mark.timeout(240)
def test_two_rank_native_upsampling_runs_the_reasoner_and_generate_once_per_rank(tmp_path: Path) -> None:
    _request(tmp_path, seed=4, prompt_upsampling=True)
    rank0, rank1 = _run_two_native_ranks(tmp_path, {"request": "sample.json"})
    assert "error" not in rank0 and "error" not in rank1
    # With the latency preset two ranks form one replica (cfgp=2, cp=1): each rank rewrites the caption through
    # its own reasoner once (seed 3407, do_sample on, as the single-process nodes pin) and hands the same
    # rewritten prompt to its own generate call; only the replica's first rank writes and returns.
    assert rank0["reasoner_calls"] == rank1["reasoner_calls"] == [{**_UPSAMPLER_CALL, "raised": False}]
    assert rank0["calls"] == rank1["calls"] == [{"prompts": [FENCED_REPLY], "seed": [4]}]
    assert rank0["results"] == [["sample", "success", None]] and rank1["results"] == []
    assert rank0["files"] == _RANK0_T2I_TREE and rank1["files"] == []
    receipt = _receipt(tmp_path / "out-0" / "sample")
    assert receipt["status"] == "success" and receipt["args"]["seed"] == 4
    assert receipt["args"]["native_prompt_upsampling"] is True and receipt["args"]["prompt"] == "A red cube."
    assert rank0["initialized"] and rank1["initialized"]
