# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Pinned TF5 SFT adapter parity, including trainable vision gradients and padding."""

import copy
import json
import os
from pathlib import Path

import pytest
import torch
import transformers

from cosmos_framework.model.reasoner.qwen3_vl.single_vision_forward import install_single_vision_forward

pytestmark = pytest.mark.skipif(transformers.__version__ != "5.8.1", reason="requires the pinned SFT runtime")


def tiny_model(device):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            max_position_embeddings=128,
            use_cache=False,
            attention_dropout=0.0,
            rope_parameters={"rope_type": "default", "mrope_section": [2, 1, 1], "rope_theta": 10000.0},
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=1,
            spatial_merge_size=1,
            out_hidden_size=32,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0],
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    config._attn_implementation = "eager"
    return Qwen3VLModel(config).to(device)


def inputs(device, kind):
    row = [1]
    result = {}
    for media in ("image", "video"):
        if kind not in (media, "mixed"):
            continue
        frames = 2 if media == "video" else 1
        token = 60 if media == "image" else 61
        for frame in range(frames):
            row += [2 + frame, 62] + [token] * 4 + [63]
        result[f"{media}_grid_thw"] = torch.tensor([[frames, 2, 2]], device=device)
        key = "pixel_values" if media == "image" else "pixel_values_videos"
        result[key] = torch.randn(frames * 4, 12, device=device)
    row += [3, 4]
    # A second, shorter text row exercises padding and mixed modality membership.
    ids = torch.tensor([row, [5, 6] + [0] * (len(row) - 2)], device=device)
    result.update(
        input_ids=ids,
        attention_mask=(ids != 0).long(),
        mm_token_type_ids=(ids == 60).int() + 2 * (ids == 61).int(),
        use_cache=False,
    )
    return result


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpus(1))])
@pytest.mark.parametrize("kind", ["text", "image", "video", "mixed"])
def test_pinned_forward_backward_and_update_parity(device, kind):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(617)
    baseline = tiny_model(device).train()
    candidate = copy.deepcopy(baseline)
    identity = {name: id(p) for name, p in candidate.named_parameters()}
    install_single_vision_forward(candidate, allow_native=False)
    assert identity == {name: id(p) for name, p in candidate.named_parameters()}
    batch = inputs(device, kind)
    calls = []
    hook = candidate.visual.register_forward_hook(lambda *args: calls.append(1))
    outputs = [m(**batch) for m in (baseline, candidate)]
    hook.remove()
    assert calls == [1]
    torch.testing.assert_close(outputs[0].last_hidden_state, outputs[1].last_hidden_state, atol=2e-6, rtol=2e-5)
    if outputs[0].rope_deltas is not None:
        torch.testing.assert_close(outputs[0].rope_deltas, outputs[1].rope_deltas, rtol=0, atol=0)
    weights = torch.linspace(0.1, 1.0, 32, device=device)
    for output in outputs:
        (output.last_hidden_state * weights * batch["attention_mask"].unsqueeze(-1)).sum().backward()
    for (name, before), (_, after) in zip(baseline.named_parameters(), candidate.named_parameters(), strict=True):
        if before.grad is None:
            # The text-only dummy vision graph must produce zero, never a feature update.
            assert after.grad is None or torch.count_nonzero(after.grad) == 0, name
        else:
            assert after.grad is not None, name
            torch.testing.assert_close(before.grad, after.grad, atol=2e-5, rtol=2e-4, msg=name)
    # SGD without decay isolates the actual gradient update, including zero dummy gradients.
    for model in (baseline, candidate):
        torch.optim.SGD(model.parameters(), lr=1e-4).step()
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(value, candidate.state_dict()[name], atol=2e-6, rtol=2e-5, msg=name)


def test_missing_modality_ids_keeps_upstream_rejection():
    model = tiny_model("cpu")
    install_single_vision_forward(model, allow_native=False)
    batch = inputs("cpu", "video")
    del batch["mm_token_type_ids"]
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        model(**batch)


def test_unqualified_transformers_version_fails_before_mutation(monkeypatch):
    model = tiny_model("cpu")
    monkeypatch.setattr(transformers, "__version__", "5.8.2")
    with pytest.raises(ValueError, match="not supported"):
        install_single_vision_forward(model, allow_native=False)
    assert "forward" not in vars(model)


def test_native_hf_owner_load_and_forward(tmp_path, monkeypatch):
    from transformers import Qwen3VLForConditionalGeneration

    from cosmos_framework.posttrain.model.hf import HFModel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(617)
    original = Qwen3VLForConditionalGeneration(tiny_model("cpu").config).eval()
    original.save_pretrained(tmp_path)
    owner = HFModel(str(tmp_path), dtype=torch.float32, attn_implementation="eager")
    owner.setup(None)
    owner.net.eval()
    for name, value in original.state_dict().items():
        torch.testing.assert_close(value, owner.net.state_dict()[name], rtol=0, atol=0, msg=name)
    batch = inputs("cpu", "video")
    with torch.no_grad():
        expected = original(**batch).logits
        actual = owner(**batch)
    torch.testing.assert_close(expected, actual, atol=2e-6, rtol=2e-5)


def _mixed_rank_worker(rank, rendezvous, destination):
    import datetime

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=datetime.timedelta(seconds=90)
    )
    try:
        torch.manual_seed(617)
        reference = tiny_model("cuda")
        sharded = copy.deepcopy(reference)
        install_single_vision_forward(sharded, allow_native=False)
        mesh = init_device_mesh("cuda", (2,))
        for block in sharded.visual.blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(sharded.visual, mesh=mesh)
        for block in sharded.language_model.layers:
            fully_shard(block, mesh=mesh)
        fully_shard(sharded, mesh=mesh)
        torch.manual_seed(811)
        batches = [inputs("cuda", "text"), inputs("cuda", "video")]
        weights = torch.linspace(0.1, 1.0, 32, device="cuda")
        for batch in batches:
            value = reference(**batch).last_hidden_state
            (value * weights * batch["attention_mask"].unsqueeze(-1)).sum().mul(0.5).backward()
        batch = batches[rank]
        output = sharded(**batch).last_hidden_state
        (output * weights * batch["attention_mask"].unsqueeze(-1)).sum().backward()
        for (name, expected), (_, actual) in zip(reference.named_parameters(), sharded.named_parameters(), strict=True):
            assert actual.grad is not None, name
            torch.testing.assert_close(expected.grad, actual.grad.full_tensor(), atol=3e-5, rtol=3e-4, msg=name)
        for model in (reference, sharded):
            torch.optim.SGD(model.parameters(), lr=1e-4).step()
        for (name, expected), (_, actual) in zip(reference.named_parameters(), sharded.named_parameters(), strict=True):
            torch.testing.assert_close(expected, actual.full_tensor(), atol=3e-6, rtol=3e-5, msg=name)
        (Path(destination) / f"rank-{rank}.json").write_text(json.dumps({"pass": True, "rank": rank}))
    finally:
        dist.destroy_process_group()


@pytest.mark.level(1)
@pytest.mark.gpus(int(os.environ.get("TEST_MAX_GPUS", "8")))
def test_fsdp_mixed_text_video_ranks_match_mean_gradient(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two allocated CUDA devices")
    torch.multiprocessing.spawn(
        _mixed_rank_worker, args=(f"file://{tmp_path}/rendezvous", str(tmp_path)), nprocs=2, join=True
    )
    for rank in range(2):
        assert json.loads((tmp_path / f"rank-{rank}.json").read_text())["pass"]
