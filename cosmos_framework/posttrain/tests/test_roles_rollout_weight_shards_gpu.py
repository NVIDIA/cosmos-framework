# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Four-GPU native reload parity for dense and MoE Qwen3-VL, including captured graphs."""

from __future__ import annotations

import base64
import json
import pickle
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.comm.vllm_weight_transfer import NativeIpcMover, _pack_bucket, packed_capacity
from cosmos_framework.posttrain.comm.weight_shards import WeightShardPlan
from cosmos_framework.posttrain.comm.weight_transfer import bucket_plan
from cosmos_framework.posttrain.tests.helpers.vllm_engine import release_in_process_engines

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


def _checkpoint(path: Path, moe: bool) -> dict[str, torch.Tensor]:  # values: [*full_shape]
    from transformers import (
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLMoeConfig,
        Qwen3VLMoeForConditionalGeneration,
    )

    text = dict(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=512,
        norm_topk_prob=True,
        num_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=250,
        max_position_embeddings=256,
        rope_scaling={"rope_type": "default", "mrope_section": [4, 6, 6]},
    )
    vision = dict(
        depth=1, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=128, deepstack_visual_indexes=[]
    )
    config = (Qwen3VLMoeConfig if moe else Qwen3VLConfig)(
        text_config=text,
        vision_config=vision,
        image_token_id=250,
        video_token_id=251,
        vision_start_token_id=252,
        vision_end_token_id=253,
        tie_word_embeddings=False,
    )
    torch.manual_seed(42)
    model = (Qwen3VLMoeForConditionalGeneration if moe else Qwen3VLForConditionalGeneration)(config).to(torch.bfloat16)
    state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}  # values: [*full_shape]
    # Match Qwen3VLWeightMapper's fused-expert wire format: native [E,out,in] -> [E,in,out].
    # Transformers 5 stores the native orientation, while the pinned vLLM expects this export layout.
    for name, tensor in state.items():
        if ".experts." in name and tensor.ndim == 3:
            state[name] = tensor.transpose(1, 2).contiguous()  # [E,in,out]
    model.save_pretrained(path)
    if moe:
        from safetensors.torch import save_file

        # save_pretrained applies Transformers' checkpoint conversion, so write the exact
        # trainer wire tensors explicitly after it has emitted the model configuration.
        save_file(state, path / "model.safetensors", metadata={"format": "pt"})
    return state


@pytest.mark.parametrize("moe", [False, True])
def test_native_tp4_shards_match_full_reload_and_generation(
    tmp_path: Path, moe: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("requires four GPUs")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # same private IPC control contract as serving
    from torch.multiprocessing.reductions import reduce_tensor
    from vllm import LLM, SamplingParams

    checkpoint = tmp_path / "model"
    original = _checkpoint(checkpoint, moe)  # values: [*full_shape]
    changed = {name: tensor + 0.01 for name, tensor in original.items()}  # values: [*full_shape]
    plan = bucket_plan([(name, tuple(t.shape), str(t.dtype)) for name, t in sorted(original.items())], 65536)
    engine = LLM(
        model=str(checkpoint),
        tensor_parallel_size=4,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=4,
        gpu_memory_utilization=0.25,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_prefix_caching=False,
        compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4]},
        weight_transfer_config={"backend": "ipc"},
        worker_extension_cls="cosmos_framework.posttrain.roles.rollout.serving.weight_extension.PosttrainWeightExtension",
    )

    def rpc(method: str, *args: Any) -> list:
        return engine.collective_rpc(method, args=args)

    def digests() -> list:
        return [json.loads(value) for value in rpc("posttrain_parameter_digests")]

    def generate() -> list[int]:
        return (
            engine.generate(
                [{"prompt_token_ids": [1, 3, 5]}], SamplingParams(temperature=0, max_tokens=4), use_tqdm=False
            )[0]
            .outputs[0]
            .token_ids
        )

    def storage_addresses() -> list:
        return engine.collective_rpc(
            lambda worker: {
                name: parameter.data_ptr() for name, parameter in worker._posttrain_model().named_parameters()
            }
        )

    try:
        original_storage = storage_addresses()
        before_plan = digests()
        gpu_uuids = [str(torch.cuda.get_device_properties(rank).uuid) for rank in range(4)]
        # A reversed actor/engine mapping must decline before tracing or modifying live weights.
        assert all(json.loads(value) is None for value in rpc("posttrain_plan_weight_shards", plan, gpu_uuids[::-1]))
        q_name = next(name for name in original if name.endswith("layers.0.self_attn.q_proj.weight"))
        plans = [json.loads(value) for value in rpc("posttrain_plan_weight_shards", plan, gpu_uuids, (q_name,))]
        assert all(plans), "native Qwen loader did not negotiate TP shards"
        assert digests() == before_plan, "slice planning changed the live model"
        shards = [WeightShardPlan(entries) for entries in plans]
        scatter_sources = engine.collective_rpc(lambda worker: sorted(worker._posttrain_shard_reload._owners))
        assert all(q_name not in names for names in scatter_sources)
        assert all(not entries[q_name]["parts"] for entries in plans)
        if moe:
            assert all(any("experts" in name for name in names) for names in scatter_sources)
        full_bytes = sum(t.numel() * t.element_size() for t in original.values())
        shard_bytes = [sum(t.numel() * t.element_size() for t in shard.project(original).values()) for shard in shards]
        assert max(shard_bytes) < full_bytes
        print(f"TP4 wire bytes per worker: full={full_bytes}, shards={shard_bytes}", flush=True)
        engine.init_weight_transfer_engine({"init_info": {"packed": True}})
        q_live = next(name for name in before_plan[0] if name.endswith("layers.0.self_attn.qkv_proj.weight"))
        witness = dict(
            wire_name=q_name,
            destination_name=q_live,
            shape=list(original[q_name].shape),
            dtype=str(original[q_name].dtype),
            layout="packed_qkv",
            packed_part="q",
        )

        def publish(state: dict[str, torch.Tensor], sharded: bool, version: int) -> None:  # values: [*full_shape]
            buffers, handles = [], {}
            movers = [NativeIpcMover() for _ in range(4)]
            for rank in range(4):
                with torch.cuda.device(rank):
                    if sharded:
                        movers[rank].reserve([shards[rank].wire_bucket(bucket) for bucket in plan])
                        movers[rank].allocate()
                        continue
                    buffer = torch.empty(packed_capacity(plan), dtype=torch.uint8, device="cuda")  # [capacity]
                    buffers.append(buffer)
                    handles[str(torch.cuda.get_device_properties(rank).uuid)] = reduce_tensor(buffer)[1]
            rpc("posttrain_capture_loads", str(version), witness)
            engine.start_weight_update()
            try:
                for bucket in plan:
                    updates = []
                    for rank in range(4):
                        with torch.cuda.device(rank):
                            full = {name: state[name].cuda() for name, _, _ in bucket}  # values: [*full_shape]
                            if sharded:
                                mover = movers[rank]
                                payload = shards[rank].project(full)  # values: [shard_numel]
                                packed = mover.fetch(mover.stage(payload))
                            else:
                                packed = _pack_bucket(full, buffers[rank], handles)
                            packed["ipc_handles_pickled"] = base64.b64encode(
                                pickle.dumps(packed.pop("ipc_handles"))
                            ).decode("ascii")
                            updates.append(packed)
                    if sharded:
                        rpc("posttrain_load_shard_bucket", updates)
                    else:
                        engine.update_weights({"update_info": updates[0]})
                engine.finish_weight_update(str(version))
                receipts = [json.loads(value) for value in rpc("posttrain_weight_receipt")]
                assert all(not receipt["missing"] and len(receipt["buckets"]) == len(plan) for receipt in receipts)
                from cosmos_framework.posttrain.comm.weight_digest import tensor_digests_equal

                assert all(tensor_digests_equal(r["witness"]["actual"], r["witness"]["expected"]) for r in receipts)
                assert storage_addresses() == original_storage, "reload replaced CUDA-graph parameter storage"
            finally:
                # The native finish releases IPC mappings before these exported buffers leave scope.
                for rank in range(4):
                    with torch.cuda.device(rank):
                        torch.cuda.synchronize()
                        movers[rank].close()

        publish(changed, False, 1)
        reference, tokens = digests(), generate()
        publish(original, False, 2)
        assert digests() != reference
        # The one negotiated plan must survive full reloads and reuse the original native loaders.
        publish(changed, True, 3)
        assert digests() == reference
        assert generate() == tokens
        publish(original, True, 4)
        assert digests() == before_plan
        publish(changed, True, 5)
        assert digests() == reference
        assert generate() == tokens
        # Full-tensor reload remains valid after sharded updates on the same serving workers.
        publish(original, False, 6)
        assert digests() == before_plan
        publish(changed, False, 7)
        assert digests() == reference
        assert generate() == tokens
    finally:
        release_in_process_engines()
