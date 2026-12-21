# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Recorded SFT keeps complete token streams, source masks and exact data cursors."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from cosmos_framework.posttrain.algorithm.sft import make_objective
from cosmos_framework.posttrain.config.sft import SFTDatasetConfig
from cosmos_framework.posttrain.data.datasets.recorded_sft import RECORDED_SFT_PROTOCOL, recorded_content_identity
from cosmos_framework.posttrain.data.packer.sft import QwenSFTDataPacker, build_sft_packer
from cosmos_framework.posttrain.roles.env.sft import build_sft_env
from cosmos_framework.posttrain.roles.rollout.serving.identity import tokenizer_files_digest
from cosmos_framework.posttrain.schema import RecordedSegment, RecordedSFTTarget
from cosmos_framework.posttrain.tests.helpers.sft_objective import Policy
from cosmos_framework.posttrain.tests.helpers.sft_packer import local_tokenizer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _source(
    root: Path, length: int, *, vocab_offset: int | None = None
) -> tuple[SFTDatasetConfig, QwenSFTDataPacker, Path]:
    tokenizer_dir = root / "tokenizer"
    local_tokenizer().save_pretrained(tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    (tokenizer_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "vocab_size": len(tokenizer) + 8}))
    tokenizer_sha = tokenizer_files_digest(str(tokenizer_dir))
    directory = root / "episode"
    (directory / "segments").mkdir(parents=True)
    token = (
        tokenizer.encode("a", add_special_tokens=False)[0] if vocab_offset is None else len(tokenizer) + vocab_offset
    )
    ids = [token] * length
    mask = [0] * (length - 2) + [1, 1]
    payload = json.dumps(
        {
            "segment_id": "segment",
            "requests": ["request"],
            "token_ids": ids,
            "loss_mask": mask,
            "token_logprobs": [None] * (length - 2) + [-0.2, -0.3],
        }
    ).encode()
    path = directory / "segments/000000.json"
    path.write_bytes(payload)
    recording = RecordedSegment(
        str(directory),
        0,
        hashlib.sha256(payload).hexdigest(),
        "request",
        "session",
        "segment",
        length,
        1,
        0,
        excluded_spans=((length - 2, 1),),
    )
    row = {
        "recording": asdict(recording),
        "content_sha256": recorded_content_identity(ids, tokenizer_sha),
        "item": "task",
    }
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "protocol": RECORDED_SFT_PROTOCOL,
                "media_policy": "no_published_media_payloads",
                "tokenizer_sha256": tokenizer_sha,
                "rows": [row, {**row, "item": "other-task"}],
            }
        )
    )
    config = SFTDatasetConfig(
        factory="cosmos_framework.posttrain.data.datasets.recorded_sft.RecordedSFTDataset",
        factory_kwargs={"manifest_path": str(manifest)},
    )
    packer = build_sft_packer(str(tokenizer_dir), max_length=200000)
    assert isinstance(packer, QwenSFTDataPacker)
    return config, packer, path


def test_complete_200k_tokens_masks_and_cursor_resume(tmp_path: Path) -> None:
    config, packer, _path = _source(tmp_path, 200000)
    env = build_sft_env(config, 42)
    target = env.get_samples(1)[0].transitions[0].targets
    assert isinstance(target, RecordedSFTTarget)
    packed = packer.sft_process_sample(target)
    assert len(packed.input_ids) == len(packed.labels) == 200000
    assert packed.labels[:-1] == [-100] * 199999
    assert packed.labels[-1] == packed.input_ids[-1]
    state = env.state_dict()
    expected = env.get_samples(3)
    restored = build_sft_env(config, 42)
    assert restored.load_state_dict(state)
    assert restored.get_samples(3) == expected
    with pytest.raises(ValueError, match="truncation is forbidden"):
        build_sft_packer(packer.tokenizer.name_or_path, max_length=199999).sft_process_sample(target)


def test_recorded_sft_refuses_changed_source_or_tokenizer(tmp_path: Path) -> None:
    config, packer, path = _source(tmp_path, 8)
    target = build_sft_env(config, 42).get_samples(1)[0].transitions[0].targets
    with pytest.raises(ValueError, match="tokenizer differs"):
        packer.sft_process_sample(replace(target, tokenizer_sha256="0" * 64))
    with pytest.raises(ValueError, match="content identity"):
        packer.sft_process_sample(replace(target, content_sha256="0" * 64))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed after admission"):
        packer.sft_process_sample(target)


def test_recorded_source_reaches_sft_objective(tmp_path: Path) -> None:
    config, packer, _path = _source(tmp_path, 8)
    trajectories = build_sft_env(config, 42).get_samples(1)
    with torch.random.fork_rng(devices=[]):
        net = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=len(packer.tokenizer),
                bos_token_id=None,
                eos_token_id=None,
                n_positions=16,
                n_layer=1,
                n_head=2,
                n_embd=8,
                resid_pdrop=0.0,
                embd_pdrop=0.0,
                attn_pdrop=0.0,
            )
        )
    policy = Policy(net)
    loss, metrics = make_objective(packer)(policy, trajectories)  # loss: []
    loss.backward()
    assert metrics["sft_valid_tokens"] == 1
    expected = torch.nn.functional.cross_entropy(
        policy.last_logits[:, -2], torch.tensor([packer.tokenizer.encode("a")[0]])
    )  # []
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("offset", [7, 8])
def test_recorded_token_bound_uses_model_capacity(tmp_path: Path, offset: int) -> None:
    config, packer, _path = _source(tmp_path, 8, vocab_offset=offset)
    trajectories = build_sft_env(config, 42).get_samples(1)
    if offset == 8:
        with pytest.raises(ValueError, match="model vocabulary"):
            packer.sft_process_sample(trajectories[0].transitions[0].targets)
        return
    # HF models can have additional embedding/output rows beyond the tokenizer's defined IDs.
    with torch.random.fork_rng(devices=[]):
        net = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=len(packer.tokenizer) + 8,
                n_positions=16,
                n_layer=1,
                n_head=2,
                n_embd=8,
                bos_token_id=None,
                eos_token_id=None,
            )
        )
    policy = Policy(net)
    loss, metrics = make_objective(packer)(policy, trajectories)  # loss: []
    loss.backward()
    assert torch.isfinite(loss)
    assert metrics["sft_valid_tokens"] == 1
    assert net.transformer.wte.weight.grad is not None
    assert torch.count_nonzero(net.transformer.wte.weight.grad[-1]) > 0
