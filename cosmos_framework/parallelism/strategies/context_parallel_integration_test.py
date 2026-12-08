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

# Keep release-delimited imports attached to their original dependency blocks.
# isort: off
import os
from functools import partial
from itertools import cycle
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.trainer.pipelines.reasoner.load_balancing import compute_load_balancing_loss
from cosmos_framework.datasets.generator.joint_dataloader import IterativeJointDataLoader
from cosmos_framework.model.mot.attention.mot_attention import (
    SplitInfo,
    dispatch_attention,
)
from cosmos_framework.parallelism.strategies.context_parallel import (
    context_parallel_attention as _context_parallel_attention,
)
from cosmos_framework.parallelism.strategies.context_parallel_inputs import (
    ContextParallelInput as _ContextParallelInput,
)

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.model.common.load_balancing_stats import LBLMetadata, compute_sample_lbl_stats
from cosmos_framework.data.sequence_packing.common.sequence import (
    PackedSequence,
    build_sequence_plans_from_data_batch,
)
from cosmos_framework.data.sequence_packing.generator.packers import pack_input_sequence
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    from_all_seq,
    from_mode_splits,
    get_all_seq_unpadded,
    get_full_only_seq,
    get_gen_seq,
    get_und_seq,
    set_gen_seq,
    set_und_seq,
)
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.configs.base.defaults.multiview_attention import CrossViewAttentionMaskConfig
from cosmos_framework.runtime.manifests.mot import build_packed_sequence



from cosmos_framework.model.mot import sequence_pack
from cosmos_framework.runtime.manifests.mot import sequence_pack_from_packed_sequence
# isort: on

_PACK_OPS = SimpleNamespace(
    from_mode_splits=sequence_pack.from_mode_splits,
    from_und_gen_splits=sequence_pack.from_und_gen_splits,
    get_und_seq=sequence_pack.get_und_seq,
    get_gen_seq=sequence_pack.get_gen_seq,
    get_all_seq_unpadded=sequence_pack.get_all_seq_unpadded,
    get_causal_seq=sequence_pack.get_causal_seq,
    get_full_only_seq=sequence_pack.get_full_only_seq,
    get_und_position_ids=sequence_pack.get_und_position_ids,
    get_gen_position_ids=sequence_pack.get_gen_position_ids,
    # RF-056 sync 4 (main a835c1bc4a7; RR-01 option A): ContextParallelInput pads position IDs through the port.
    _pad_to_size=sequence_pack._pad_to_size,
)
context_parallel_attention = partial(_context_parallel_attention, pack_ops=_PACK_OPS)


# RF-056 sync 4 (main a835c1bc4a7; RR-01 option A): main replaced get_context_parallel_sharded_sequence with
# ContextParallelInput.from_packed, which takes the injected pack operations as a keyword.
class ContextParallelInput(_ContextParallelInput):
    @classmethod
    def from_packed(cls, input_pack, position_ids, parallel_dims):  # type: ignore[override]
        return _ContextParallelInput.from_packed(input_pack, position_ids, parallel_dims, pack_ops=_PACK_OPS)




def _broadcast_test_object(data: Any, parallel_dims: ParallelDims, iteration: int) -> Any:
    rank = parallel_dims.cp_rank
    cp_world_size = parallel_dims.cp_mesh.size()
    cp_data_batch_owner = iteration % cp_world_size

    broadcast_list = [data if rank == cp_data_batch_owner else None]
    cp_group = parallel_dims.cp_mesh.get_group()
    global_src_rank = dist.get_global_rank(cp_group, cp_data_batch_owner)
    dist.broadcast_object_list(broadcast_list, src=global_src_rank, group=cp_group)
    local_data = broadcast_list[0]
    assert local_data is not None
    return local_data


def setup_distributed_environment():
    """Initializes the distributed environment."""
    if "RANK" not in os.environ:
        pytest.skip("requires distributed environment (run with: torchrun --nproc_per_node=2)")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world_size


class MockDataLoader:
    def __init__(self, data):
        self.data = data
        self._iter = cycle(data)

    def __iter__(self):
        return self._iter

    def __len__(self):
        return len(self.data)


def create_raw_test_data_batch():
    """Creates a realistic raw data batch on all ranks."""
    torch.manual_seed(42)  # Ensure data is identical on all ranks

    special_tokens = {
        "eos_token_id": 1,
        "start_of_generation": 2,
        "end_of_generation": 3,
        "start_of_video": 4,
        "end_of_video": 5,
    }

    video_samples = [
        {
            "text_token_ids": torch.tensor([[30] * 50], dtype=torch.long),
            "video": [torch.randn(3, 32, 64, 64)],
            "timesteps": torch.tensor([0.5]),
        }
        for _ in range(128)
    ]

    video_loader = MockDataLoader(video_samples)

    joint_loader = IterativeJointDataLoader(
        {"video_ds": {"dataloader": video_loader, "ratio": 1}},
        tokenizer_spatial_compression_factor=4,
        tokenizer_temporal_compression_factor=4,
        patch_spatial=1,
        max_sequence_length=4096,
    )

    batch_size = 32
    batch_items = []
    iterator = iter(joint_loader)
    for i in range(batch_size):
        try:
            item = next(iterator)
            batch_items.append(item)
        except StopIteration:
            print(f"Warning: Loader exhausted at item {i} on rank {torch.distributed.get_rank()}")
            break

    input_text_tokens = [t[0].tolist() for x in batch_items for t in x["text_token_ids"]]
    input_images_or_videos = [img[0] for x in batch_items for img in x["video"]]
    input_timesteps = [t.item() for x in batch_items for t in x["timesteps"]]

    data_batch = {
        "input_text_tokens": input_text_tokens,
        "input_images_or_videos": input_images_or_videos,
        "input_timesteps": [t if t is not None else 0.0 for t in input_timesteps],
        "special_tokens": special_tokens,
    }
    return data_batch


def create_qkv_sequences(global_packed_data, device, num_q_heads, num_kv_heads, head_dim):
    sequence_length = global_packed_data.sequence_length

    # create random q, k, v sequences of length sequence_length, heads, head_dim
    global_packed_sequence_q = torch.randn(sequence_length, num_q_heads, head_dim, device=device, dtype=torch.bfloat16)
    global_packed_sequence_k = torch.randn(sequence_length, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
    global_packed_sequence_v = torch.randn(sequence_length, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)

    return global_packed_sequence_q, global_packed_sequence_k, global_packed_sequence_v


def get_factored_qkv_data(
    global_packed_sequence_q,
    global_packed_sequence_k,
    global_packed_sequence_v,
    attn_modes,
    split_lens,
    sample_lens,
    packed_und_token_indexes,
    packed_gen_token_indexes,
    cp_world_size: int = 1,
):
    print(f"DEBUG: packed_und_token_indexes length: {packed_und_token_indexes.shape[0]}")
    print(f"DEBUG: split_lens sum causal: {sum(l for l, m in zip(split_lens, attn_modes) if m == 'causal')}")

    global_q_pack = sequence_pack_from_packed_sequence(
        packed_sequence=global_packed_sequence_q,
        attn_modes=attn_modes,
        split_lens=split_lens,
        sample_lens=sample_lens,
        packed_und_token_indexes=packed_und_token_indexes,
        packed_gen_token_indexes=packed_gen_token_indexes,
        cp_world_size=cp_world_size,
    )
    global_k_pack = from_all_seq(global_packed_sequence_k, global_q_pack)
    global_v_pack = from_all_seq(global_packed_sequence_v, global_q_pack)
    print(f"DEBUG: global_q_pack causal_seq shape: {get_und_seq(global_q_pack).shape}")
    return global_q_pack, global_k_pack, global_v_pack


def verify_fwd_output(
    rank, local_output_pack, baseline_output_pack, world_size, cp_mesh, total_causal_len, total_full_len
):
    # GATHER: Collect the output shards from all ranks
    output_und_shard = get_und_seq(local_output_pack)
    output_gen_shard = get_gen_seq(local_output_pack)

    # Print output shard shapes on each rank
    print(f"[Rank {rank}] output_und_shard: {output_und_shard.shape}, output_gen_shard: {output_gen_shard.shape}")

    # Create lists to hold the gathered tensors from all ranks
    gathered_und_shards = [None for _ in range(world_size)]
    gathered_gen_shards = [None for _ in range(world_size)]

    dist.all_gather_object(gathered_und_shards, output_und_shard.cpu(), group=cp_mesh.get_group())
    dist.all_gather_object(gathered_gen_shards, output_gen_shard.cpu(), group=cp_mesh.get_group())

    # Print gathered shapes on rank 0
    if rank == 0:
        print(f"\n=== DEBUG: Gathered Output Shapes ===")
        for i, (und_shard, gen_shard) in enumerate(zip(gathered_und_shards, gathered_gen_shards)):
            print(f"Rank {i} - und: {und_shard.shape}, gen: {gen_shard.shape}")  # type: ignore

    # COMPARE: On rank 0, concatenate the shards and compare with the baseline
    if rank == 0:
        # cast baseline_output_pack to SequencePack
        baseline_output_pack = cast(SequencePack, baseline_output_pack)

        print(f"Comparing results for world_size={world_size}...")
        baseline_und_seq = get_und_seq(baseline_output_pack)
        baseline_gen_seq = get_gen_seq(baseline_output_pack)

        reconstructed_und_output = torch.cat(gathered_und_shards, dim=0).to(baseline_und_seq.device)
        reconstructed_gen_output = torch.cat(gathered_gen_shards, dim=0).to(baseline_gen_seq.device)

        # Compare only actual data (trim baseline padding)
        torch.testing.assert_close(
            reconstructed_und_output[:total_causal_len],
            baseline_und_seq[:total_causal_len],
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            reconstructed_gen_output[:total_full_len],
            baseline_gen_seq[:total_full_len],
            rtol=1e-3,
            atol=1e-3,
        )
        print(f"reconstructed_und_output shape: {reconstructed_und_output.shape}")
        print(f"baseline_und_seq shape: {baseline_und_seq.shape}")
        print(f"reconstructed_gen_output shape: {reconstructed_gen_output.shape}")
        print(f"baseline_gen_seq shape: {baseline_gen_seq.shape}")
        print("==== Forward passed: Distributed attention output matches baseline.")


def verify_bwd_output(
    rank,
    baseline_q_pack,
    baseline_k_pack,
    baseline_v_pack,
    local_q_pack,
    local_k_pack,
    local_v_pack,
    world_size,
    cp_mesh,
    total_causal_len,
    total_full_len,
    kv_head_repeats: int = 1,
):
    # Repeated K/V heads hit extra bf16 quantize/reduce steps versus the single-GPU baseline
    kv_atol = kv_rtol = 1e-1 if kv_head_repeats > 1 else 1e-3

    def verify_grad(local_pack, baseline_pack, name):
        # 1. Extract the local gradient shard (which is just the gradient of the local pack in this case)
        local_und_grad = get_und_seq(local_pack).grad
        local_gen_grad = get_gen_seq(local_pack).grad

        # 2. Gather shards from all ranks to Rank 0
        gathered_und_grads = [None for _ in range(world_size)]
        gathered_gen_grads = [None for _ in range(world_size)]

        dist.all_gather_object(gathered_und_grads, local_und_grad.cpu(), group=cp_mesh.get_group())
        dist.all_gather_object(gathered_gen_grads, local_gen_grad.cpu(), group=cp_mesh.get_group())

        # 3. Verify on Rank 0
        if rank == 0:
            reconstructed_und_grad = torch.cat(gathered_und_grads, dim=0).to(local_und_grad.device)
            reconstructed_gen_grad = torch.cat(gathered_gen_grads, dim=0).to(local_gen_grad.device)

            baseline_und_grad = get_und_seq(baseline_pack).grad
            baseline_gen_grad = get_gen_seq(baseline_pack).grad

            print(f"Verifying {name} Gradients...")
            print(f"  Reconstructed und_grad: {reconstructed_und_grad.shape}, baseline: {baseline_und_grad.shape}")
            print(f"  Reconstructed gen_grad: {reconstructed_gen_grad.shape}, baseline: {baseline_gen_grad.shape}")

            atol = kv_atol if name in ("K", "V") else 1e-3
            rtol = kv_rtol if name in ("K", "V") else 1e-3
            max_abs_diff_und = (
                (reconstructed_und_grad[:total_causal_len] - baseline_und_grad[:total_causal_len]).abs().max()
            )
            max_abs_diff_gen = (
                (reconstructed_gen_grad[:total_full_len] - baseline_gen_grad[:total_full_len]).abs().max()
            )
            print(
                f"  {name} max_abs_diff: und={max_abs_diff_und.item():.6f}, "
                f"gen={max_abs_diff_gen.item():.6f}, atol={atol}, rtol={rtol}"
            )

            torch.testing.assert_close(
                reconstructed_und_grad[:total_causal_len],
                baseline_und_grad[:total_causal_len],
                rtol=rtol,
                atol=atol,
            )
            torch.testing.assert_close(
                reconstructed_gen_grad[:total_full_len],
                baseline_gen_grad[:total_full_len],
                rtol=rtol,
                atol=atol,
            )

    verify_grad(local_q_pack, baseline_q_pack, "Q")
    verify_grad(local_k_pack, baseline_k_pack, "K")
    verify_grad(local_v_pack, baseline_v_pack, "V")

    if rank == 0:
        print("Backward pass: Distributed backward pass gradients match baseline.")


def create_packed_sequence(
    input_text_tokens: list[list[int]],
    input_images_or_videos: list[torch.Tensor],
    input_timesteps: list[float],
    special_tokens: dict[str, int],
    vae_spatial_downsample: int = 4,
    vae_temporal_downsample: int = 1,
    is_image_batch: bool = False,
    include_end_of_vision_token: bool = False,
) -> PackedSequence:
    num_samples = len(input_text_tokens)

    # 1. Build sequence plans
    data_batch = {"images" if is_image_batch else "video": input_images_or_videos}
    sequence_plans = build_sequence_plans_from_data_batch(
        data_batch=data_batch, input_video_key="video", input_image_key="images"
    )

    # 2. Stack images/videos
    input_vision_stacked = torch.stack(input_images_or_videos, dim=0)

    # 3. Create tokenized latents (simulating encoder output)
    B, C, T, H, W = input_vision_stacked.shape
    latent_C = 16  # arbitrary for test
    latent_T = T // vae_temporal_downsample
    latent_H = H // vae_spatial_downsample
    latent_W = W // vae_spatial_downsample

    # Just create random latents
    x0_tokens_vision = [
        torch.randn(1, latent_C, latent_T, latent_H, latent_W).to(input_vision_stacked.dtype) for _ in range(B)
    ]

    # 4. Create GenerationDataClean
    gen_data_clean = GenerationDataClean(
        batch_size=num_samples,
        is_image_batch=is_image_batch,
        raw_state_vision=input_vision_stacked,
        x0_tokens_vision=x0_tokens_vision,
        raw_state_action=None,
    )

    timesteps_tensor = torch.tensor(input_timesteps)

    # 5. Pack input sequence
    packed_sequence = pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=input_text_tokens,
        gen_data_clean=gen_data_clean,
        input_timesteps=timesteps_tensor,
        special_tokens=special_tokens,
        max_num_tokens=36864,  # default
        latent_patch_size=1,  # default
        include_end_of_generation_token=include_end_of_vision_token,
    )

    return packed_sequence


def test_context_parallel_attention_two_way():
    """
    Tests the context_parallel_attention implementation by comparing its output
    at a given world_size with the baseline output from a single-GPU execution.
    """
    rank, world_size = setup_distributed_environment()
    device = torch.device("cuda", rank)
    cp_size = 4
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 128

    if world_size < cp_size:
        print(f"Skipping test: requires at least {cp_size} GPUs.")
        return

    attention_function_to_wrap = partial(dispatch_attention)

    print(f"DEBUG: world_size: {world_size}")
    parallel_dims = ParallelDims(
        enable_inference_mode=True,
        world_size=world_size,
        dp_shard=1,
        cp=cp_size,
    )
    parallel_dims.build_meshes("cuda")
    cp_mesh = parallel_dims.cp_mesh

    if rank == 0:
        print(f"==== Running test_context_parallel_attention: rank: {rank}, world_size: {world_size}")

    # IterativeJointDataLoader prewarms with a distributed barrier, so every rank must enter it.
    data_batch = create_raw_test_data_batch()

    raw_data_batch = _broadcast_test_object(data_batch, parallel_dims, 0)

    # Each rank now creates the packed and factored sequences from the raw data
    global_packed_data = create_packed_sequence(
        input_text_tokens=raw_data_batch["input_text_tokens"],
        input_images_or_videos=raw_data_batch["input_images_or_videos"],
        input_timesteps=raw_data_batch["input_timesteps"],
        special_tokens=raw_data_batch["special_tokens"],
        vae_spatial_downsample=4,
        vae_temporal_downsample=1,
        is_image_batch=False,
        include_end_of_vision_token=False,
    )

    sequence_length = global_packed_data.sequence_length
    torch.manual_seed(42)  # Ensure all ranks have the same global sequence data

    global_packed_sequence_q, global_packed_sequence_k, global_packed_sequence_v = create_qkv_sequences(
        global_packed_data, device, num_q_heads, num_kv_heads, head_dim
    )
    global_q_pack, global_k_pack, global_v_pack = get_factored_qkv_data(
        global_packed_sequence_q,
        global_packed_sequence_k,
        global_packed_sequence_v,
        global_packed_data.attn_modes,
        global_packed_data.split_lens,
        global_packed_data.sample_lens,
        global_packed_data.text_indexes,
        global_packed_data.vision.sequence_indexes,
        # The pack below is sharded across the CP group, so it has to be built with the CP world
        # size the way the model path builds it (see build_packed_sequence): the trailing pad
        # segment is only rounded up to a CP-divisible length when the packer knows about CP.
        cp_world_size=cp_size,
    )

    # Verify global pack has full 32-sample metadata
    if rank == 0:
        print(f"\n=== DEBUG: Global Pack Metadata ===")
        all_seq = get_all_seq_unpadded(global_q_pack)
        print(f"global_q_pack all_seq shape: {all_seq.shape}")
        print(f"global_q_pack all_seq first 5: {all_seq[0:5, 0, 0]}")
        print(f"global_q_pack all_seq last 5: {all_seq[-5:, 0, 0]}")
        print(f"global_q_pack all_seq middle 5: {all_seq[all_seq.shape[0] // 2 : all_seq.shape[0] // 2 + 5, 0, 0]}")

        # DEBUG: Checksum heads
        print(f"DEBUG: global_q_pack und_seq sum all Q heads: {get_und_seq(global_q_pack).sum().item():.4f}")
        print(f"DEBUG: global_k_pack und_seq sum all KV heads: {get_und_seq(global_k_pack).sum().item():.4f}")

    # Initialize global attention mask
    global_attention_mask = SplitInfo(
        split_lens=global_packed_data.split_lens,
        attn_modes=global_packed_data.attn_modes,
        sample_lens=global_packed_data.sample_lens,
        actual_len=sequence_length,
    )

    # Calculate actual valid lengths (excluding padding) using the trimmed mask info
    causal_lens = [
        l for l, m in zip(global_attention_mask.split_lens, global_attention_mask.attn_modes) if m == "causal"
    ]
    total_causal_len = sum(causal_lens)
    full_lens = [l for l, m in zip(global_attention_mask.split_lens, global_attention_mask.attn_modes) if m == "full"]
    total_full_len = sum(full_lens)
    if rank == 0:
        print(f"Total valid causal len: {total_causal_len}, Total valid full len: {total_full_len}")

    # BASELINE: Run with CP=1 on Rank 0 to get the ground truth result
    baseline_output_pack = None

    get_und_seq(global_q_pack).requires_grad_(True)
    get_gen_seq(global_q_pack).requires_grad_(True)
    get_und_seq(global_k_pack).requires_grad_(True)
    get_gen_seq(global_k_pack).requires_grad_(True)
    get_und_seq(global_v_pack).requires_grad_(True)
    get_gen_seq(global_v_pack).requires_grad_(True)

    # Print global input shapes
    if rank == 0:
        print(f"\n=== DEBUG: Global Baseline Input Shapes ===")
        print(f"global_q_pack und_seq: {get_und_seq(global_q_pack).shape}")
        print(f"global_q_pack gen_seq: {get_gen_seq(global_q_pack).shape}")

    baseline_output_pack, _kv_to_store = dispatch_attention(
        global_q_pack,
        global_k_pack,
        global_v_pack,
        global_attention_mask,
    )

    # Print baseline output shapes
    if rank == 0:
        print(f"\n=== DEBUG: Baseline Output Shapes ===")
        print(f"baseline_output_pack und_seq: {get_und_seq(baseline_output_pack).shape}")
        print(f"baseline_output_pack gen_seq: {get_gen_seq(baseline_output_pack).shape}")

    # Compute baseline loss only on valid (non-padded) data
    baseline_und_seq = get_und_seq(baseline_output_pack)
    baseline_gen_seq = get_gen_seq(baseline_output_pack)
    baseline_loss = baseline_und_seq[:total_causal_len].sum() + baseline_gen_seq[:total_full_len].sum()
    baseline_loss.backward()
    print(f"baseline_loss (on valid data): {baseline_loss}")

    rank = torch.distributed.get_rank(cp_mesh.get_group())
    world_size = torch.distributed.get_world_size(cp_mesh.get_group())

    position_ids = global_packed_data.position_ids.to(device)
    local_q_pack = ContextParallelInput.from_packed(global_q_pack, position_ids, parallel_dims).input_pack
    local_k_pack = ContextParallelInput.from_packed(global_k_pack, position_ids, parallel_dims).input_pack
    local_v_pack = ContextParallelInput.from_packed(global_v_pack, position_ids, parallel_dims).input_pack

    # Verify local und/gen shapes
    print(
        f"[Rank {rank}] Local pack und_seq: {get_und_seq(local_q_pack).shape}, gen_seq: {get_gen_seq(local_q_pack).shape}"
    )

    # Detach and require grad for local inputs to make them leaves for the local backward pass
    for pack in [local_q_pack, local_k_pack, local_v_pack]:
        und_seq = get_und_seq(pack).detach().clone().requires_grad_(True)
        gen_seq = get_gen_seq(pack).detach().clone().requires_grad_(True)
        set_und_seq(pack, und_seq)
        set_gen_seq(pack, gen_seq)

    # Verify input sharding by gathering and comparing
    if rank == 0:
        print(f"\n=== DEBUG: Verifying Input Sharding ===")
    input_und_shard = get_und_seq(local_q_pack)
    input_gen_shard = get_gen_seq(local_q_pack)
    print(f"[Rank {rank}] Input und_shard: {input_und_shard.shape}, gen_shard: {input_gen_shard.shape}")

    # Gather input shards to verify partitioning
    gathered_input_und = [None for _ in range(world_size)]
    gathered_input_gen = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_input_und, input_und_shard.cpu(), group=cp_mesh.get_group())
    dist.all_gather_object(gathered_input_gen, input_gen_shard.cpu(), group=cp_mesh.get_group())

    if rank == 0:
        reconstructed_input_und = torch.cat(gathered_input_und, dim=0).to(device)
        reconstructed_input_gen = torch.cat(gathered_input_gen, dim=0).to(device)

        # Get baseline sequences (may be padded)
        baseline_und = get_und_seq(global_q_pack)
        baseline_gen = get_gen_seq(global_q_pack)

        # The reconstructed sequences have the actual data length (no padding)
        # The baseline may be padded, so trim it to match reconstructed length
        actual_und_len = reconstructed_input_und.shape[0]
        actual_gen_len = reconstructed_input_gen.shape[0]

        print(
            f"Reconstructed input und: {reconstructed_input_und.shape}, baseline (with padding): {baseline_und.shape}"
        )
        print(
            f"Reconstructed input gen: {reconstructed_input_gen.shape}, baseline (with padding): {baseline_gen.shape}"
        )

        # Compare only the actual data (trim baseline padding)
        torch.testing.assert_close(reconstructed_input_und, baseline_und[:actual_und_len], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(reconstructed_input_gen, baseline_gen[:actual_gen_len], rtol=1e-5, atol=1e-5)
        print("=== Input sharding verified: reconstruction matches baseline (after removing padding)")

    # Print local pack metadata before calling attention
    if rank == 0:
        print(f"\n=== DEBUG: Before context_parallel_attention ===")
        print(f"local_q_pack und_seq: {get_und_seq(local_q_pack).shape}")
        print(f"local_q_pack gen_seq: {get_gen_seq(local_q_pack).shape}")
        print(f"local_q_pack split_lens (len={len(local_q_pack['split_lens'])}): {local_q_pack['split_lens'][:4]}...")
        print(f"local_q_pack _causal_seq_offsets: {local_q_pack['_causal_seq_offsets'][:5]}...")
        print(f"local_q_pack _full_only_seq_offsets: {local_q_pack['_full_only_seq_offsets'][:5]}...")
        print(f"local_q_pack max_causal_len: {local_q_pack['max_causal_len']}")
        print(f"local_q_pack max_full_len: {local_q_pack['max_full_len']}")
        print(
            f"global_attention_mask split_lens (len={len(global_attention_mask.split_lens)}): {global_attention_mask.split_lens[:4]}..."
        )
        print(f"global_attention_mask max_causal_len: {global_attention_mask.max_causal_len}")
        print(f"global_attention_mask max_full_len: {global_attention_mask.max_full_len}")

    # Run the context parallel attention function
    local_output_pack, _ = context_parallel_attention(
        cp_mesh,
        local_q_pack,
        local_k_pack,
        local_v_pack,
        global_attention_mask,
        attention_function_to_wrap,
    )

    # Print output shapes
    if rank == 0:
        print(f"\n=== DEBUG: After context_parallel_attention ===")
        print(f"local_output_pack und_seq: {get_und_seq(local_output_pack).shape}")
        print(f"local_output_pack gen_seq: {get_gen_seq(local_output_pack).shape}")

    verify_fwd_output(
        rank, local_output_pack, baseline_output_pack, world_size, cp_mesh, total_causal_len, total_full_len
    )

    dist.barrier()

    # Compute how many valid tokens this rank has in its shard
    local_und_seq = get_und_seq(local_output_pack)
    local_gen_seq = get_gen_seq(local_output_pack)

    local_und_size = local_und_seq.shape[0]
    local_gen_size = local_gen_seq.shape[0]

    # Determine valid range for this rank
    und_start = rank * local_und_size
    und_end = min((rank + 1) * local_und_size, total_causal_len)
    valid_und_len = max(0, und_end - und_start)

    gen_start = rank * local_gen_size
    gen_end = min((rank + 1) * local_gen_size, total_full_len)
    valid_gen_len = max(0, gen_end - gen_start)

    # Compute loss only on valid tokens
    loss_local = local_und_seq[:valid_und_len].sum() + local_gen_seq[:valid_gen_len].sum()
    print(
        f"loss_local (rank {rank}, valid und={valid_und_len}/{local_und_size}, gen={valid_gen_len}/{local_gen_size}): {loss_local}"
    )

    # Gather all local losses to compute total
    all_local_losses = [None for _ in range(world_size)]
    dist.all_gather_object(all_local_losses, loss_local.item(), group=cp_mesh.get_group())

    if rank == 0:
        total_local_loss = sum(all_local_losses)
        print(f"\n=== Loss Comparison ===")
        print(f"Baseline loss (on valid data): {baseline_loss.item():.4f}")
        print(f"Sum of local losses: {total_local_loss:.4f}")
        print(f"Difference: {abs(baseline_loss.item() - total_local_loss):.6f}")

    loss_local.backward()

    kv_head_repeats = max(cp_size // num_kv_heads, 1)
    verify_bwd_output(
        rank,
        global_q_pack,
        global_k_pack,
        global_v_pack,
        local_q_pack,
        local_k_pack,
        local_v_pack,
        world_size,
        cp_mesh,
        total_causal_len,
        total_full_len,
        kv_head_repeats=kv_head_repeats,
    )

    dist.barrier()
    if rank == 0:
        print("=== Test passed")


def simple_packed_test():
    """
    Tests the simple packed test by comparing its output
    at a given world_size with the baseline output from a single-GPU execution.
    """
    data_batch = create_raw_test_data_batch()
    global_packed_data = create_packed_sequence(
        input_text_tokens=data_batch["input_text_tokens"],
        input_images_or_videos=data_batch["input_images_or_videos"],
        input_timesteps=data_batch["input_timesteps"],
        special_tokens=data_batch["special_tokens"],
        vae_spatial_downsample=4,
        vae_temporal_downsample=1,
        is_image_batch=False,
        include_end_of_vision_token=False,
    )
    device = torch.device("cuda", 0)
    num_heads = 32
    head_dim = 128
    global_packed_sequence_q, _, _ = create_qkv_sequences(global_packed_data, device, num_heads, num_heads, head_dim)

    factored_q_pack = sequence_pack_from_packed_sequence(
        packed_sequence=global_packed_sequence_q,
        attn_modes=global_packed_data.attn_modes,
        split_lens=global_packed_data.split_lens,
        sample_lens=global_packed_data.sample_lens,
        packed_und_token_indexes=global_packed_data.text_indexes,
        packed_gen_token_indexes=global_packed_data.vision.sequence_indexes,
    )
    print(f"\n=== DEBUG: Global Pack Metadata ===")
    all_seq = get_all_seq_unpadded(factored_q_pack)
    print(f"global_q_pack all_seq shape: {all_seq.shape}")
    print(f"local_pack all_seq first 5: {all_seq[0:5, 0, 0]}")
    print(f"local_pack all_seq last 5: {all_seq[-5:, 0, 0]}")
    print(f"local_pack all_seq middle 5: {all_seq[all_seq.shape[0] // 2 : all_seq.shape[0] // 2 + 5, 0, 0]}")

    text_seq = get_und_seq(factored_q_pack)
    gen_seq = get_gen_seq(factored_q_pack)

    text_seq1 = text_seq[: len(text_seq) // 2]
    gen_seq1 = gen_seq[: len(gen_seq) // 2]
    local_pack1 = from_mode_splits(text_seq1, gen_seq1, factored_q_pack, is_sharded=True)

    text_seq2 = text_seq[len(text_seq) // 2 :]
    gen_seq2 = gen_seq[len(gen_seq) // 2 :]
    local_pack2 = from_mode_splits(text_seq2, gen_seq2, factored_q_pack, is_sharded=True)

    local_text1 = get_und_seq(
        local_pack1,
    )
    local_gen1 = get_gen_seq(local_pack1)
    local_text2 = get_und_seq(local_pack2)
    local_gen2 = get_gen_seq(local_pack2)

    merged_text_seq = torch.cat([local_text1, local_text2], dim=0)
    merged_gen_seq = torch.cat([local_gen1, local_gen2], dim=0)
    merged_pack = from_mode_splits(merged_text_seq, merged_gen_seq, factored_q_pack, is_sharded=False)

    print(f"\n=== DEBUG: Local Pack Metadata ===")
    all_seq = get_all_seq_unpadded(merged_pack)
    print(f"local_pack all_seq shape: {all_seq.shape}")
    print(f"local_pack all_seq first 5: {all_seq[0:5, 0, 0]}")
    print(f"local_pack all_seq last 5: {all_seq[-5:, 0, 0]}")
    print(f"local_pack all_seq middle 5: {all_seq[all_seq.shape[0] // 2 : all_seq.shape[0] // 2 + 5, 0, 0]}")


def _make_factored_pack(
    causal_seq: torch.Tensor,
    full_only_seq: torch.Tensor,
    S_und_global: int,
    S_gen_global: int,
    device: torch.device,
    is_sharded: bool = False,
) -> SequencePack:
    """Minimal single-sample SequencePack for unit tests.

    Metadata always uses GLOBAL (pre-sharding) token counts so the metadata
    is consistent before and after all-to-all inside context_parallel_attention().
    The causal_seq / full_only_seq tensors may be either sharded or global.
    """
    return {
        "causal_seq": causal_seq,
        "full_only_seq": full_only_seq,
        "is_sharded": is_sharded,
        "sample_offsets": torch.tensor([0, S_und_global + S_gen_global], device=device, dtype=torch.int32),
        "max_num_tokens": S_und_global + S_gen_global,
        "max_sample_len": S_und_global + S_gen_global,
        "max_causal_len": S_und_global,
        "max_full_len": S_gen_global,
        "_causal_indices": torch.arange(S_und_global, device=device, dtype=torch.int32),
        "_full_indices": torch.arange(S_und_global, S_und_global + S_gen_global, device=device, dtype=torch.int32),
        "_causal_seq_offsets": torch.tensor([0, S_und_global], device=device, dtype=torch.int32),
        "_full_only_seq_offsets": torch.tensor([0, S_gen_global], device=device, dtype=torch.int32),
        "_causal_sample_ids": torch.zeros(S_und_global, device=device, dtype=torch.int64),
        "_full_only_sample_ids": torch.zeros(S_gen_global, device=device, dtype=torch.int64),
        "_num_causal_tokens": S_und_global,
        "_num_full_tokens": S_gen_global,
    }




@pytest.mark.L0
def test_context_parallel_input_ownership_three_way() -> None:
    """Both streams shard to independently owned 1/world_size tensors per rank.

    This once pinned that the "three_way" mode causal_8b_480p needs (it comes with
    video_temporal_causal=True) was not turned away by an ``attn_implementation``
    assertion. That parameter is gone: the split operates on the SequencePack's und/gen
    partition and never looked at the attention pattern, so there is nothing left to
    reject. What remains is the claim the assertion was standing in front of.
    """
    rank, world_size = setup_distributed_environment()
    if world_size < 2:
        pytest.skip("requires at least 2 GPUs")

    device = torch.device("cuda", rank)
    parallel_dims = ParallelDims(enable_inference_mode=True, world_size=world_size, dp_shard=1, cp=world_size)
    parallel_dims.build_meshes("cuda")

    hidden_dim = 16
    S_und = world_size * 4  # divisible by world_size
    S_gen = world_size * 2  # divisible by world_size
    S_total = S_und + S_gen

    und_seq = torch.arange(S_und * hidden_dim, device=device, dtype=torch.float32).view(S_und, hidden_dim)  # [S_und, H]
    gen_seq = torch.arange(S_gen * hidden_dim, device=device, dtype=torch.float32).view(S_gen, hidden_dim)  # [S_gen, H]
    position_ids = torch.arange(S_total, device=device, dtype=torch.long)  # [S_total]

    input_pack = _make_factored_pack(
        und_seq.new_empty((S_und, 0)),  # [S_und,0]
        gen_seq.new_empty((S_gen, 0)),  # [S_gen,0]
        S_und,
        S_gen,
        device,
        is_sharded=False,
    )

    ownership = ContextParallelInput.from_packed(
        input_pack=input_pack,
        position_ids=position_ids,
        parallel_dims=parallel_dims,
    )
    shard = ownership.select(position_ids)
    global_values = torch.cat((und_seq, gen_seq))  # [S_total,H]
    local_values = global_values.index_select(0, shard.source_rows)  # [S_local,H]
    local_hidden = local_values.new_zeros((ownership.local_length, hidden_dim))  # [L,H]
    shard.write(local_hidden, local_values)
    local_pack = ownership.pack(local_hidden)

    s_und_per_rank = S_und // world_size
    s_gen_per_rank = S_gen // world_size

    # Each rank receives its contiguous shard
    expected_und = und_seq[rank * s_und_per_rank : (rank + 1) * s_und_per_rank]  # [S_und/cp, H]
    expected_gen = gen_seq[rank * s_gen_per_rank : (rank + 1) * s_gen_per_rank]  # [S_gen/cp, H]
    local_und = get_und_seq(local_pack)  # [S_und/cp,H]
    local_gen = get_gen_seq(local_pack)  # [S_gen/cp,H]

    torch.testing.assert_close(local_und, expected_und, msg=f"rank {rank}: und shard mismatch")
    torch.testing.assert_close(local_gen, expected_gen, msg=f"rank {rank}: gen shard mismatch")

    # Compare storage pointers rather than tensor data pointers: a nonzero-offset view has a
    # different tensor pointer while still retaining its source's complete backing allocation.
    assert local_und.untyped_storage().data_ptr() != und_seq.untyped_storage().data_ptr()
    assert local_gen.untyped_storage().data_ptr() != gen_seq.untyped_storage().data_ptr()
    # Each stream owns its local storage, matching the independent decoder outputs.
    assert local_und.untyped_storage().data_ptr() != local_gen.untyped_storage().data_ptr()
    assert local_und.untyped_storage().nbytes() == local_und.numel() * local_und.element_size()
    assert local_gen.untyped_storage().nbytes() == local_gen.numel() * local_gen.element_size()

    dist.barrier()
    if rank == 0:
        print("=== test_context_parallel_input_ownership_three_way passed")


@pytest.mark.L1
@pytest.mark.GPU
def test_sample_lbl_cp_matches_unsharded_baseline() -> None:
    """CP loss and HSDP-averaged router parameter gradients match an unsharded baseline."""
    rank, world_size = setup_distributed_environment()
    if world_size < 2:
        pytest.skip("requires at least 2 GPUs")

    device = torch.device("cuda", rank)
    parallel_dims = ParallelDims(
        enable_inference_mode=True,
        world_size=world_size,
        dp_shard=world_size,
        cp=world_size,
    )
    parallel_dims.build_meshes("cuda")

    tokens_per_rank = 4
    padded_num_tokens = world_size * tokens_per_rank
    num_tokens = padded_num_tokens - 1
    sample_lens = [tokens_per_rank + 1, num_tokens - tokens_per_rank - 1]
    packed_sequence = torch.arange(num_tokens, device=device, dtype=torch.float32).unsqueeze(-1)  # [N,1]
    packed_und_token_indexes = torch.empty(0, device=device, dtype=torch.int64)  # [0]
    packed_gen_token_indexes = torch.arange(num_tokens, device=device, dtype=torch.int64)  # [N]
    input_pack = sequence_pack_from_packed_sequence(
        packed_sequence=packed_sequence,
        attn_modes=["full", "full"],
        split_lens=sample_lens,
        sample_lens=sample_lens,
        packed_und_token_indexes=packed_und_token_indexes,
        packed_gen_token_indexes=packed_gen_token_indexes,
        cp_world_size=world_size,
    )
    position_ids = torch.arange(num_tokens, device=device, dtype=torch.int64)  # [N]
    local_pack = ContextParallelInput.from_packed(input_pack, position_ids, parallel_dims).input_pack

    probability_expert_0 = torch.linspace(0.1, 0.9, num_tokens, device=device)  # [N]
    routing_probabilities_base = torch.stack(
        [probability_expert_0, 1.0 - probability_expert_0],
        dim=-1,
    )  # [N,E]
    expert_indices = (torch.arange(num_tokens, device=device) % 2).unsqueeze(-1)  # [N,K]
    padded_routing_probabilities = torch.cat(
        [routing_probabilities_base, routing_probabilities_base.new_tensor([[0.5, 0.5]])],
        dim=0,
    )  # [N_padded,E]
    padded_expert_indices = torch.cat(
        [expert_indices, expert_indices.new_zeros((1, 1))],
        dim=0,
    )  # [N_padded,K]
    padded_global_sample_ids = input_pack["_full_only_sample_ids"]  # [N_padded]
    assert padded_global_sample_ids.shape[0] == padded_num_tokens
    assert bool((padded_global_sample_ids[num_tokens:] == 2).all())
    global_sample_ids = padded_global_sample_ids[:num_tokens]  # [N]

    baseline_router_scale = torch.ones(2, device=device, requires_grad=True)  # [E]
    baseline_routing_probabilities = routing_probabilities_base * baseline_router_scale  # [N,E]
    baseline_routing_probabilities.retain_grad()
    baseline_counts, baseline_num_tokens, baseline_probability_sums = compute_sample_lbl_stats(
        baseline_routing_probabilities,
        expert_indices,
        global_sample_ids,
        num_samples=2,
    )
    baseline_metadata = LBLMetadata(
        num_tokens_per_expert=baseline_counts.sum(dim=0, keepdim=True),  # [1,E]
        num_tokens=torch.tensor([[num_tokens]], device=device, dtype=torch.int64),  # [1,1]
        mean_router_prob_per_expert=baseline_routing_probabilities.mean(dim=0, keepdim=True),  # [1,E]
        top_k=torch.tensor([[expert_indices.shape[-1]]], device=device, dtype=torch.int64),  # [1,1]
        sample_num_tokens_per_expert=baseline_counts.unsqueeze(0),  # [1,B,E]
        sample_num_tokens=baseline_num_tokens.unsqueeze(0),  # [1,B,1]
        sample_router_prob_sum_per_expert=baseline_probability_sums.unsqueeze(0),  # [1,B,E]
    )
    baseline_loss = compute_load_balancing_loss(
        baseline_metadata,
        coeff=1.0,
        method="sample",
        device_mesh=None,
    )
    assert baseline_loss is not None
    baseline_loss.backward()

    shard_start = rank * tokens_per_rank
    local_router_scale = torch.ones(2, device=device, requires_grad=True)  # [E]
    local_routing_probabilities = (
        padded_routing_probabilities.narrow(0, shard_start, tokens_per_rank) * local_router_scale
    )  # [N/CP,E]
    local_routing_probabilities.retain_grad()
    local_expert_indices = padded_expert_indices.narrow(0, shard_start, tokens_per_rank)  # [N/CP,K]
    local_sample_ids = local_pack["_full_only_sample_ids"]  # [N/CP]
    local_counts, local_num_tokens, local_probability_sums = compute_sample_lbl_stats(
        local_routing_probabilities,
        local_expert_indices,
        local_sample_ids,
        num_samples=2,
    )
    local_metadata = LBLMetadata(
        num_tokens_per_expert=local_counts.sum(dim=0, keepdim=True),  # [1,E]
        num_tokens=local_num_tokens.sum(dim=0, keepdim=True),  # [1,1]
        mean_router_prob_per_expert=local_routing_probabilities.mean(dim=0, keepdim=True),  # [1,E]
        top_k=torch.tensor([[local_expert_indices.shape[-1]]], device=device, dtype=torch.int64),  # [1,1]
        sample_num_tokens_per_expert=local_counts.unsqueeze(0),  # [1,B,E]
        sample_num_tokens=local_num_tokens.unsqueeze(0),  # [1,B,1]
        sample_router_prob_sum_per_expert=local_probability_sums.unsqueeze(0),  # [1,B,E]
    )
    cp_loss = compute_load_balancing_loss(
        local_metadata,
        coeff=1.0,
        method="sample",
        device_mesh=parallel_dims.dp_mesh,
        context_parallel_mesh=parallel_dims.cp_mesh,
    )
    assert cp_loss is not None
    cp_loss.backward()

    torch.testing.assert_close(cp_loss, baseline_loss)
    assert baseline_routing_probabilities.grad is not None
    assert local_routing_probabilities.grad is not None
    padded_baseline_grad = torch.zeros_like(padded_routing_probabilities)  # [N_padded,E]
    padded_baseline_grad[:num_tokens] = baseline_routing_probabilities.grad
    expected_local_grad = padded_baseline_grad.narrow(0, shard_start, tokens_per_rank)  # [N/CP,E]
    # Every CP rank evaluates the same loss. Summed backward cotangents are CP-scaled
    # before HSDP averages replicated parameter gradients; activation gradients are not averaged.
    torch.testing.assert_close(local_routing_probabilities.grad, expected_local_grad * parallel_dims.cp_size)
    assert local_router_scale.grad is not None and baseline_router_scale.grad is not None
    assert parallel_dims.dp_mesh is not None and parallel_dims.dp_mesh.size() == world_size
    # This fixture’s HSDP mesh spans the world, so its mean reduction is a world all-reduce.
    averaged_router_gradient = local_router_scale.grad.clone()  # [E]
    dist.all_reduce(averaged_router_gradient, op=dist.ReduceOp.SUM)  # [E]
    averaged_router_gradient /= world_size  # [E]
    torch.testing.assert_close(averaged_router_gradient, baseline_router_scale.grad)
    dist.barrier()


@pytest.mark.L1
@pytest.mark.GPU
def test_sample_lbl_hsdp_weighting_matches_global_sample_mean() -> None:
    """Unequal rank sample counts produce the global-sample gradient after HSDP averaging."""
    rank, world_size = setup_distributed_environment()
    if world_size < 2:
        pytest.skip("requires at least 2 GPUs")

    device = torch.device("cuda", rank)
    parallel_dims = ParallelDims(enable_inference_mode=True, world_size=world_size, dp_shard=world_size)
    parallel_dims.build_meshes("cuda")

    local_sample_count = rank + 1
    router_value = (rank + 1) / (world_size + 1)
    router_scale = torch.ones((), device=device, requires_grad=True)  # []
    probability_expert_0 = (
        torch.full((1, local_sample_count, 1), router_value, device=device) * router_scale
    )  # [num_layers,num_samples,1]
    sample_probability_sums = torch.cat(
        [probability_expert_0, torch.zeros_like(probability_expert_0)],
        dim=-1,
    )  # [num_layers,num_samples,num_experts]
    sample_counts = torch.cat(
        [
            torch.ones((1, local_sample_count, 1), device=device, dtype=torch.int64),
            torch.zeros((1, local_sample_count, 1), device=device, dtype=torch.int64),
        ],
        dim=-1,
    )  # [num_layers,num_samples,num_experts]
    sample_num_tokens = torch.ones(
        (1, local_sample_count, 1),
        device=device,
        dtype=torch.int64,
    )  # [num_layers,num_samples,1]
    metadata = LBLMetadata(
        num_tokens_per_expert=sample_counts.sum(dim=1),  # [num_layers,num_experts]
        num_tokens=sample_num_tokens.sum(dim=1),  # [num_layers,1]
        mean_router_prob_per_expert=sample_probability_sums.mean(dim=1),  # [num_layers,num_experts]
        top_k=torch.ones((1, 1), device=device, dtype=torch.int64),  # [num_layers,1]
        sample_num_tokens_per_expert=sample_counts,
        sample_num_tokens=sample_num_tokens,
        sample_router_prob_sum_per_expert=sample_probability_sums,
    )

    loss = compute_load_balancing_loss(
        metadata,
        coeff=1.0,
        method="sample",
        device_mesh=parallel_dims.dp_mesh,
    )
    assert loss is not None
    loss.backward()
    assert router_scale.grad is not None

    # Simulate FSDP's mean reduction of parameter gradients.
    averaged_gradient = router_scale.grad.detach().clone()  # []
    dist.all_reduce(averaged_gradient, op=dist.ReduceOp.SUM)
    averaged_gradient /= world_size

    global_loss_derivative_sum = torch.tensor(
        2.0 * local_sample_count * router_value,
        device=device,
    )  # []
    global_sample_count = torch.tensor(float(local_sample_count), device=device)  # []
    dist.all_reduce(global_loss_derivative_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(global_sample_count, op=dist.ReduceOp.SUM)
    expected_gradient = global_loss_derivative_sum / global_sample_count  # []
    torch.testing.assert_close(averaged_gradient, expected_gradient)
    dist.barrier()


def _multiview_maskless_cp_case(
    samples: list[tuple[int, int, int]],
    *,
    items_per_sample: int,
    per_view_captions: bool,
    cp_size: int,
    device: torch.device,
    parallel_dims: ParallelDims,
    temporal_window_seconds: tuple[float, float] | None = None,
) -> None:
    """Run one multiview batch through the decomposition at CP=1 and at ``cp_size``, and compare.

    Context parallelism here is Ulysses, not ring: ``context_parallel_attention`` all-to-alls the
    sharded pack back to the whole sequence over a slice of the heads before calling into
    attention. The decomposition's folds therefore address the same global token grid they do at
    CP=1, and the two runs agree exactly rather than to a tolerance -- no partial softmax is
    recombined across ranks, so there is no reassociation to lose bits to.
    """
    from cosmos_framework.model.mot.attention.multiview_maskless_attention import (
        build_multiview_maskless_plan,
    )

    q_heads, kv_heads, head_dim, patch_h, patch_w = 8, 4, 128, 2, 2
    spatial = patch_h * patch_w

    und_lens = [caption_tokens for _, _, caption_tokens in samples]
    gen_lens = [views * frames * spatial * items_per_sample for views, frames, _ in samples]

    split_lens: list[int] = []
    und_indexes: list[int] = []
    gen_indexes: list[int] = []
    start = 0
    for und_len, gen_len in zip(und_lens, gen_lens):
        split_lens.extend((und_len, gen_len))
        und_indexes.extend(range(start, start + und_len))
        gen_indexes.extend(range(start + und_len, start + und_len + gen_len))
        start += und_len + gen_len

    # Per-view captions tile each sample's causal split across its views, which is the layout
    # ``_build_caption_offsets`` checks; one caption per sample leaves the pass on its per-sample
    # form. The budget is split rather than grown so both layouts pack the same UND length.
    caption_lens: list[list[int]] | None = None
    if per_view_captions:
        caption_lens = []
        for (views, _, _), und_len in zip(samples, und_lens):
            base, extra = divmod(und_len, views)
            caption_lens.append([base + (1 if index < extra else 0) for index in range(views)])

    torch.manual_seed(1234)  # every rank builds the same global batch

    def _pack(num_heads: int) -> SequencePack:
        tokens = torch.randn(start, num_heads, head_dim, device=device, dtype=torch.bfloat16)
        return build_packed_sequence(
            "two_way",
            packed_sequence=tokens,
            attn_modes=["causal", "full"] * len(samples),
            split_lens=split_lens,
            sample_lens=[und + gen for und, gen in zip(und_lens, gen_lens)],
            packed_und_token_indexes=cast(torch.LongTensor, torch.tensor(und_indexes, dtype=torch.long, device=device)),
            packed_gen_token_indexes=cast(torch.LongTensor, torch.tensor(gen_indexes, dtype=torch.long, device=device)),
            num_heads=num_heads,
            head_dim=head_dim,
            num_layers=1,
            cp_world_size=cp_size,
            full_seq_alignment=1,
            causal_seq_alignment=1,
            text_caption_lens=caption_lens,
        )[0]

    packs = [_pack(q_heads), _pack(kv_heads), _pack(kv_heads)]
    for pack in packs:
        for getter, setter in ((get_und_seq, set_und_seq), (get_gen_seq, set_gen_seq)):
            setter(pack, getter(pack).detach().clone().requires_grad_(True))

    plan = build_multiview_maskless_plan(
        [views for views, _, _ in samples for _ in range(items_per_sample)],
        [(views * frames, patch_h, patch_w) for views, frames, _ in samples for _ in range(items_per_sample)],
        device=device,
        items_per_sample=[items_per_sample] * len(samples),
        # Within a stream every item but the last conditions the one after it, which is what a
        # transfer pack's control item is.
        is_control=[index < items_per_sample - 1 for _ in samples for index in range(items_per_sample)],
        view_axis=[0] * (items_per_sample * len(samples)),
        captions=([list(enumerate(sample_lens)) for sample_lens in caption_lens] if caption_lens is not None else None),
        padded_gen_tokens=int(get_full_only_seq(packs[0])[0].shape[0]),
        cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=temporal_window_seconds),
        seconds_per_frame=[2 / 15] * (items_per_sample * len(samples)) if temporal_window_seconds is not None else None,
    )

    def _mask() -> SplitInfo:
        info = SplitInfo(
            split_lens=split_lens,
            attn_modes=["causal", "full"] * len(samples),
            sample_lens=[und + gen for und, gen in zip(und_lens, gen_lens)],
            actual_len=start,
        )
        info.multiview_maskless = plan
        return info

    total_gen = sum(gen_lens)
    reference_pack, _ = dispatch_attention(*packs, _mask())
    reference_out = get_gen_seq(reference_pack)[:total_gen]

    position_ids = torch.arange(start, device=device)
    local_packs = []
    for pack in packs:
        local_pack = ContextParallelInput.from_packed(pack, position_ids, parallel_dims).input_pack
        for getter, setter in ((get_und_seq, set_und_seq), (get_gen_seq, set_gen_seq)):
            setter(local_pack, getter(local_pack).detach().clone().requires_grad_(True))
        local_packs.append(local_pack)

    cp_mesh = parallel_dims.cp_mesh
    output_pack, _ = context_parallel_attention(cp_mesh, *local_packs, _mask(), attention_function=dispatch_attention)
    local_gen = get_gen_seq(output_pack)
    # The shard is a contiguous slice of the GEN stream, so concatenating in rank order rebuilds
    # it -- the same partition ``ContextParallelInput`` assigned to each rank.
    assert local_gen.shape[0] * cp_size == get_gen_seq(packs[0]).shape[0]

    def _gathered(local: torch.Tensor) -> torch.Tensor:
        buffer = [torch.empty_like(local) for _ in range(cp_size)]
        dist.all_gather(buffer, local.contiguous(), group=cp_mesh.get_group())
        return torch.cat(buffer, dim=0)[:total_gen]

    # Both forwards are compared before either backward runs. ``merge_attentions`` reaches its
    # branches' saved tensors by data pointer on the way back, and the caching allocator is free
    # to have recycled one of those addresses into a tensor still in use -- so a value read after
    # a backward is not necessarily the value the forward produced.
    torch.testing.assert_close(_gathered(local_gen), reference_out, rtol=0, atol=0)

    reference_out.sum().backward()
    reference_grads = [get_gen_seq(pack).grad[:total_gen].clone() for pack in packs]
    local_gen.sum().backward()
    for local_pack, reference_grad in zip(local_packs, reference_grads):
        torch.testing.assert_close(_gathered(get_gen_seq(local_pack).grad), reference_grad, rtol=0, atol=0)


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires real GPU attention and merge kernels")
def test_context_parallel_multiview_maskless() -> None:
    """The decomposition under context parallelism is the decomposition without it.

    Three layouts, because they take different paths through the plan: one sample of one item,
    a ragged batch whose samples differ in views, frames and caption length, beside a control
    item, and per-view captions (the caption gather). Each is checked forward and backward.

    The CP degree is whatever the launcher supplied, so ``--nproc_per_node`` chooses it. Worth
    running at more than 2: the all-to-all divides the query heads by the CP degree, and at 4
    the local KV head count reaches 1, which is a launch shape 2 does not cover.
    """
    rank, world_size = setup_distributed_environment()
    cp_size = world_size
    if cp_size < 2:
        pytest.skip(f"requires at least 2 GPUs, got {world_size}")
    device = torch.device("cuda", rank)
    parallel_dims = ParallelDims(enable_inference_mode=False, world_size=world_size, dp_shard=1, cp=cp_size)
    parallel_dims.build_meshes("cuda")

    case = dict(cp_size=cp_size, device=device, parallel_dims=parallel_dims)
    _multiview_maskless_cp_case([(3, 4, 16)], items_per_sample=1, per_view_captions=False, **case)
    _multiview_maskless_cp_case(
        [(3, 4, 16), (2, 6, 8), (1, 5, 24)], items_per_sample=2, per_view_captions=False, **case
    )
    _multiview_maskless_cp_case([(3, 4, 18), (2, 6, 8)], items_per_sample=1, per_view_captions=True, **case)
    _multiview_maskless_cp_case(
        [(7, 4, 21), (1, 3, 6)],
        items_per_sample=1,
        per_view_captions=True,
        **case,
    )
    _multiview_maskless_cp_case(
        [(3, 4, 18), (2, 3, 8)],
        items_per_sample=2,
        per_view_captions=True,
        **case,
    )
    _multiview_maskless_cp_case(
        [(11, 5, 21), (1, 3, 6)],
        items_per_sample=1,
        per_view_captions=True,
        temporal_window_seconds=(-0.2, 0.2),
        **case,
    )
    _multiview_maskless_cp_case(
        [(7, 5, 21), (1, 3, 6)],
        items_per_sample=1,
        per_view_captions=True,
        temporal_window_seconds=(-0.4, 0.0),
        **case,
    )
    _multiview_maskless_cp_case(
        [(3, 5, 18), (2, 4, 8)],
        items_per_sample=2,
        per_view_captions=True,
        temporal_window_seconds=(-0.4, 0.0),
        **case,
    )
    dist.barrier()


if __name__ == "__main__":
    test_context_parallel_attention_two_way()
    test_context_parallel_input_ownership_three_way()
    test_context_parallel_multiview_maskless()
