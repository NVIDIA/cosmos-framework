# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Offline integration of a real, reduced Qwen3-VL architecture and the native SFT contracts.

Random weights, a fixture tokenizer and generated images make this an adapter regression,
not a pretrained-model training or task-quality result. No model downloads are needed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from transformers import Qwen3VLConfig

from cosmos_framework.posttrain.algorithm.sft import make_objective
from cosmos_framework.posttrain.checkpoint.io import resolve_resume
from cosmos_framework.posttrain.config.model import NativePolicyBuildSpec, Qwen3VLModelConfig
from cosmos_framework.posttrain.data.datasets.sft import JSONLSFTDataset
from cosmos_framework.posttrain.data.packer.sft import QwenSFTDataPacker, build_sft_packer
from cosmos_framework.posttrain.model.qwen3_vl import (
    Qwen3VLBuildHooks,
    build_qwen3_vl_policy,
    override_qwen3_vl_forward,
)
from cosmos_framework.posttrain.model.sft_source import resolve_native_sft_source
from cosmos_framework.posttrain.roles.env.sft import SFTDatasetEnv
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from cosmos_framework.posttrain.roles.trainer.validation.sft import evaluate_sft_batch
from cosmos_framework.posttrain.tests.helpers.sft_packer import local_processor, local_tokenizer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _source(root: Path, colors: tuple[str, ...] = ("red", "blue", "green")) -> JSONLSFTDataset:
    root.mkdir()
    rows = []
    for index, color in enumerate(colors):
        Image.new("RGB", (8, 8), color).save(root / f"{index}.png")
        rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": f"{index}.png"},
                            {"type": "text", "text": "Name the color."},
                        ],
                    },
                    {"role": "assistant", "content": color},
                ],
                "meta": {"item": f"color-{color}"},
            }
        )
    path = root / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return JSONLSFTDataset(str(path))


def _trainer(packer: QwenSFTDataPacker, *, seed: int, checkpoint_format: str) -> LLMTrainer:
    torch.manual_seed(seed)
    tokenizer = packer.tokenizer
    config = Qwen3VLConfig(
        text_config={
            "vocab_size": len(tokenizer),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "max_position_embeddings": 512,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 3, 3]},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
        image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    )
    policy = build_qwen3_vl_policy(
        model_type="qwen3_vl",
        model_config=config,
        dtype=torch.float32,
        attn_implementation="eager",
        initialize_on_meta=False,
        hooks=Qwen3VLBuildHooks(
            prepare_model=lambda net: override_qwen3_vl_forward(net.model),
            materialize=lambda net: net.cpu(),
        ),
    )
    return LLMTrainer(
        policy,
        make_objective(packer),
        torch.optim.AdamW(policy.net.parameters(), lr=1e-3, weight_decay=0.0),
        checkpoint_format=checkpoint_format,
        require_gradients=True,
    )


def _equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _equal(left, right)
    else:
        assert actual == expected


@pytest.mark.parametrize("checkpoint_format", ["consolidated", "dcp"])
def test_real_qwen3_vl_image_sft_resume_continues_exactly(
    tmp_path: Path, checkpoint_format: str, record_property: Any
) -> None:
    """Check media gradients, masking, real checkpoint IO, cursor restore and two continued updates."""
    tokenizer = local_tokenizer()
    packer = QwenSFTDataPacker(tokenizer, processor=local_processor(tokenizer), max_length=512)
    dataset = _source(tmp_path / "data")
    data = SFTDatasetEnv(dataset, shuffle=True, seed=17)
    trainer = _trainer(packer, seed=17, checkpoint_format=checkpoint_format)
    record_property("native_model_class", f"{type(trainer.model.net).__module__}.{type(trainer.model.net).__name__}")
    artifact = tmp_path / "model"
    trainer.model.net.config.save_pretrained(artifact)
    packer.processor.save_pretrained(artifact)
    source, trust = resolve_native_sft_source(
        NativePolicyBuildSpec(
            builder="cosmos_framework.posttrain.model.qwen3_vl.build_qwen3_vl_native_policy",
            model_id=str(artifact),
            model_config=Qwen3VLModelConfig(),
            requires_collated_policy_forward=True,
        )
    )
    loaded_packer = build_sft_packer(source, max_length=512, trust_remote_code=trust)
    batch = data.get_samples(1)
    sample = packer.sft_process_sample(batch[0].transitions[0].targets)
    reloaded = loaded_packer.sft_process_sample(batch[0].transitions[0].targets)
    assert reloaded.input_ids == sample.input_ids and reloaded.labels == sample.labels
    _equal(reloaded.mm_kwargs, sample.mm_kwargs)
    assert sample.mm_kwargs is not None and "pixel_values" in sample.mm_kwargs
    color = batch[0].transitions[0].targets.messages[-1]["content"]
    expected_ids = tokenizer.encode(f"{color}<|im_end|>", add_special_tokens=False)
    start = len(sample.input_ids) - len(expected_ids) - 1  # final ChatML newline is ignored
    assert sample.labels == [-100] * start + expected_ids + [-100]
    assert tokenizer.decode([token for token in sample.labels if token != -100]) == f"{color}<|im_end|>"
    image_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert image_id in sample.input_ids
    assert all(label == -100 for token, label in zip(sample.input_ids, sample.labels, strict=True) if token == image_id)
    before = trainer.model.net.model.visual.patch_embed.proj.weight.detach().clone()
    loss, _ = trainer.objective(trainer.model, batch)
    loss.backward()
    visual_gradient = trainer.model.net.model.visual.patch_embed.proj.weight.grad
    assert visual_gradient is not None and visual_gradient.norm().item() > 0
    record_property("visual_gradient_norm", visual_gradient.norm().item())
    trainer.opt.zero_grad(set_to_none=True)
    metrics = trainer.train(batch)
    assert torch.isfinite(torch.as_tensor(metrics["train/loss_avg"]))
    assert not torch.equal(before, trainer.model.net.model.visual.patch_embed.proj.weight)
    checkpoint = tmp_path / "checkpoints" / "iter_000001"
    trainer.save(str(checkpoint), data_state=data.state_dict())
    trainer.finalize_checkpoints()

    copied = tmp_path / "branch-b" / "iter_000001"
    shutil.copytree(checkpoint, copied)
    fresh_root = tmp_path / "branch-b" / "checkpoints"
    assert resolve_resume("auto", str(fresh_root)) is None
    assert resolve_resume(str(copied), str(fresh_root)) == str(copied)
    restored_data = SFTDatasetEnv(dataset, shuffle=True, seed=17)
    restored = _trainer(packer, seed=999, checkpoint_format=checkpoint_format)
    assert restored.load(str(copied)) == 1
    state = restored.checkpoint_manager.load_component(str(copied), "data")
    assert restored_data.load_state_dict(state)
    for _ in range(2):
        uninterrupted_batch = data.get_samples(1)
        resumed_batch = restored_data.get_samples(1)
        assert [row.id for row in uninterrupted_batch] == [row.id for row in resumed_batch]
        expected = trainer.train(uninterrupted_batch)
        actual = restored.train(resumed_batch)
        _equal(actual, expected)
        _equal(restored.model.net.state_dict(), trainer.model.net.state_dict())
        _equal(restored.opt.state_dict(), trainer.opt.state_dict())
    assert restored.iteration() == trainer.iteration() == 3
    # A separate color/image checks held-out objective reload, not pretrained task quality.
    validation = SFTDatasetEnv(_source(tmp_path / "validation", ("yellow",)), training=False)
    held_out = validation.get_validation_batch(0, 1)
    expected = evaluate_sft_batch(trainer.model, trainer.objective, held_out)
    actual = evaluate_sft_batch(restored.model, restored.objective, held_out)
    _equal(actual, expected)
    assert actual["sft_valid_tokens"] > 0


def test_changed_image_content_refuses_exact_cursor_resume(tmp_path: Path) -> None:
    """A real data adapter must bind media bytes, even when JSONL rows and filenames stay unchanged."""
    dataset = _source(tmp_path / "data")
    data = SFTDatasetEnv(dataset, shuffle=True, seed=17)
    data.get_samples(1)
    state = data.state_dict()
    Image.new("RGB", (8, 8), "black").save(tmp_path / "data" / "0.png")
    changed = JSONLSFTDataset(str(tmp_path / "data" / "train.jsonl"))
    assert changed.cursor_fingerprint() != dataset.cursor_fingerprint()
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        SFTDatasetEnv(changed, shuffle=True, seed=17).load_state_dict(state)


def test_visual_signal_and_text_only_negative_control(tmp_path: Path, record_property: Any) -> None:
    """Pixels alone change logits; text-only dummy vision has zero gradient and zero update."""
    from copy import deepcopy

    from cosmos_framework.posttrain.schema import ObsBundle, SFTTarget, Trajectory, Transition

    tokenizer = local_tokenizer()
    packer = QwenSFTDataPacker(tokenizer, processor=local_processor(tokenizer), max_length=512)
    trainer = _trainer(packer, seed=17, checkpoint_format="consolidated")
    dataset = _source(tmp_path / "data")
    red = dataset[0]["messages"]
    blue = deepcopy(red)
    blue[0]["content"][0]["image"] = dataset[1]["messages"][0]["content"][0]["image"]
    samples = [packer.sft_process_sample(SFTTarget(messages)) for messages in (red, blue)]
    assert samples[0].input_ids == samples[1].input_ids
    assert samples[0].labels == samples[1].labels
    trainer.model.net.eval()
    with torch.no_grad():
        outputs = [
            trainer.model.forward_policy_batch(packer.sft_collate_fn([sample], len(sample.input_ids))).logits
            for sample in samples
        ]
    supervised_predictions = torch.tensor(samples[0].labels[1:]) != -100
    assert not torch.equal(outputs[0][0, :-1][supervised_predictions], outputs[1][0, :-1][supervised_predictions]), (
        "Changing only pixels must change answer logits"
    )
    record_property(
        "answer_logit_max_abs_difference",
        (outputs[0][0, :-1][supervised_predictions] - outputs[1][0, :-1][supervised_predictions]).abs().max().item(),
    )
    trainer.model.net.train()
    # Different answer lengths exercise right padding in a real two-image batch.
    image_batch = SFTDatasetEnv(dataset, shuffle=False).get_samples(2)
    packed = [packer.sft_process_sample(row.transitions[0].targets) for row in image_batch]
    assert len(packed[0].input_ids) != len(packed[1].input_ids)
    padded = packer.sft_collate_fn(packed, packer.sft_compute_max_len(packed))
    assert padded["attention_mask"].shape[0] == 2 and (padded["attention_mask"] == 0).any()
    loss, _ = trainer.objective(trainer.model, image_batch)
    loss.backward()
    assert trainer.model.net.model.visual.patch_embed.proj.weight.grad.norm().item() > 0
    trainer.opt.zero_grad(set_to_none=True)
    # No optimizer step has run, so image-training moments cannot affect this negative control.
    target = SFTTarget([{"role": "user", "content": "Name the color."}, {"role": "assistant", "content": "red"}])
    text_batch = [Trajectory(id="text-control", transitions=[Transition(obs=ObsBundle(), targets=target)])]
    weight = trainer.model.net.model.visual.patch_embed.proj.weight
    before = weight.detach().clone()
    loss, _ = trainer.objective(trainer.model, text_batch)
    loss.backward()
    assert weight.grad is not None and torch.count_nonzero(weight.grad).item() == 0
    record_property("text_only_vision_gradient_norm", weight.grad.norm().item())
    trainer.opt.zero_grad(set_to_none=True)
    trainer.train(text_batch)
    assert torch.equal(weight, before), "Text-only dummy vision must not update weights without weight decay"
    record_property("text_only_vision_weight_max_abs_difference", (weight.detach() - before).abs().max().item())
