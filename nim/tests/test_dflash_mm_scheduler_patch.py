# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""DFlash multimodal boundaries and draft attention configuration."""

import unittest
from unittest.mock import Mock

import pytest

pytest.importorskip("vllm")
import torch  # noqa: E402
from transformers import Qwen3Config  # noqa: E402
from vllm.config import (  # noqa: E402
    CacheConfig, CompilationConfig, ModelConfig, SchedulerConfig, VllmConfig,
    set_current_vllm_config,
)
from vllm.v1.attention.backend import CommonAttentionMetadata  # noqa: E402
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder  # noqa: E402
from vllm.v1.kv_cache_interface import FullAttentionSpec  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator  # noqa: E402
from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func  # noqa: E402

from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager  # noqa: E402
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.request import Request  # noqa: E402


class DFlashMultimodalSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.scheduler = Scheduler.__new__(Scheduler)
        self.scheduler.scheduler_config = SchedulerConfig(
            max_model_len=131072,
            max_num_batched_tokens=24300,
            disable_chunked_mm_input=True,
            is_encoder_decoder=False,
        )
        self.scheduler.is_encoder_decoder = False
        self.scheduler.ec_connector = None
        self.scheduler.encoder_cache_mismatch_reqs = set()
        self.cache = Mock(spec=EncoderCacheManager)
        self.cache.get_cached_num_encoder_embeds.return_value = None
        self.cache.check_and_update_cache.return_value = False
        self.cache.can_allocate.return_value = True
        self.scheduler.encoder_cache_manager = self.cache
        # Sample 207: timestamps/markers make the span larger than its embeddings.
        mask = torch.zeros(24406, dtype=torch.bool)
        mask[:23895] = True
        self.request = Request(
            request_id="sample-207",
            prompt_token_ids=[1] * 24483,
            sampling_params=SamplingParams(max_tokens=10),
            pooling_params=None,
            mm_features=[MultiModalFeatureSpec(
                data=None,
                modality="video",
                identifier="sample-207-video",
                mm_position=PlaceholderRange(offset=9, length=24406, is_embed=mask),
            )],
        )

    def schedule(self, computed, tokens, shift, budget=24300):
        # (scheduled encoder inputs, new tokens, encoder budget); later fields vary by vLLM version.
        return self.scheduler._try_schedule_encoder_inputs(
            self.request, computed, tokens, budget, shift_computed_tokens=shift,
        )[:3]

    def test_dflash_advances_and_schedules_the_full_encoder(self):
        self.assertEqual(self.schedule(0, 24300, 1), ([], 8, 24300))
        self.assertEqual(self.schedule(8, 24300, 1), ([0], 24300, 405))
        # The next decoder chunk reuses the already-computed video encoder.
        self.cache.check_and_update_cache.return_value = True
        self.assertEqual(self.schedule(24308, 175, 1), ([], 175, 24300))

    def test_non_speculative_progress_is_preserved(self):
        self.assertEqual(self.schedule(0, 24300, 0), ([], 9, 24300))
        self.assertEqual(self.schedule(9, 24300, 0), ([0], 24300, 405))

    def test_larger_lookahead_reaches_its_effective_boundary(self):
        self.assertEqual(self.schedule(0, 24300, 7), ([], 2, 24300))
        self.assertEqual(self.schedule(2, 24300, 7), ([0], 24300, 405))

    def test_video_that_fits_is_scheduled_whole(self):
        self.assertEqual(self.schedule(0, 24483, 1, budget=32768),
                         ([0], 24483, 8873))

    def test_encoder_pressure_still_defers_then_allows_progress(self):
        self.cache.can_allocate.return_value = False
        self.assertEqual(self.schedule(8, 24300, 1), ([], 0, 24300))
        self.cache.can_allocate.return_value = True
        self.assertEqual(self.schedule(8, 24300, 1), ([0], 24300, 405))


@pytest.fixture
def draft_config(tmp_path):
    configs = []
    for name, heads, kv_heads in [('target', 64, 8), ('draft', 32, 32)]:
        path = tmp_path / name
        Qwen3Config(
            architectures=['Qwen3ForCausalLM'], hidden_size=5120,
            num_attention_heads=heads, num_key_value_heads=kv_heads,
            head_dim=128, num_hidden_layers=1, intermediate_size=8192,
            vocab_size=128, max_position_embeddings=262144,
        ).save_pretrained(path)
        configs.append(ModelConfig(model=str(path), skip_tokenizer_init=True,
                                   dtype='bfloat16', max_model_len=262144))
    target = VllmConfig(
        model_config=configs[0], cache_config=CacheConfig(block_size=16, cache_dtype='fp8'),
        compilation_config=CompilationConfig(cudagraph_mode='NONE'),
        scheduler_config=SchedulerConfig(max_model_len=262144, max_num_seqs=80, is_encoder_decoder=False,
                                         max_num_batched_tokens=16384),
    )
    # Avoid loading weights; exercise the real speculator configuration property.
    speculator = DFlashSpeculator.__new__(DFlashSpeculator)
    speculator.vllm_config = target
    speculator.draft_model_config = configs[1]
    speculator.requires_non_causal = True
    result = speculator.attn_vllm_config
    assert result.model_config is configs[1]
    assert result.attention_config.use_non_causal
    assert target.model_config is configs[0]
    assert not target.attention_config.use_non_causal
    return result


@pytest.mark.parametrize('dtype', [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize('long_k', [113569, 142824])
def test_draft_schedule_matches_attention_output(draft_config, dtype, long_k):
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('FA3 regression requires Hopper')
    device = torch.device('cuda')
    draft_config.cache_config.cache_dtype = 'fp8' if dtype == torch.float8_e4m3fn else 'auto'
    spec = FullAttentionSpec(block_size=16, num_kv_heads=32, head_size=128, dtype=dtype)
    with set_current_vllm_config(draft_config):
        builder = FlashAttentionMetadataBuilder(spec, [], draft_config, device)
    assert (builder.num_heads_q, builder.num_heads_kv) == (32, 32)
    # Captured from the 73-request Super + DFlash failure. The batch mixes
    # one long video request with 72 independent text decodes.
    short_lengths = [3084, 3061, 3076, 3120, 3152, 3076, 3144, 3144, 3144, 3145, 3152, 3136, 3137, 3124, 3137, 3055, 3136, 3129, 3128, 3129, 3136, 3129, 3107, 3121, 3054, 3121, 3093, 3067, 3113, 3051, 3114, 3114, 3105, 3105, 3051, 3111, 3105, 3051, 3098, 3084, 3049, 3097, 3092, 3048, 3088, 3089, 3048, 3048, 3081, 3081, 3081, 3082, 3080, 3073, 3073, 3073, 3046, 3080, 3065, 3065, 3058, 3065, 3051, 3059, 3056, 3045, 3057, 3044, 3057, 3043, 3050, 3049]
    lengths = short_lengths + [long_k]
    seq = torch.tensor(lengths, dtype=torch.int32, device=device)
    cuq = torch.arange(74, dtype=torch.int32, device=device) * 8
    counts = [(n + 15) // 16 for n in lengths]
    table = torch.zeros((73, 16384), dtype=torch.int32, device=device)
    offset = 0
    for row, count in enumerate(counts):
        table[row, :count] = torch.arange(offset, offset + count, dtype=torch.int32, device=device)
        offset += count
    torch.manual_seed(0)
    q = (torch.randn((584, 32, 128), dtype=torch.bfloat16, device=device) * .1).to(dtype)
    kv = (torch.randn((offset, 16, 32, 2, 128), dtype=torch.bfloat16, device=device) * .1).to(dtype)
    k, v = kv.unbind(3)
    common = CommonAttentionMetadata(
        query_start_loc=cuq, query_start_loc_cpu=cuq.cpu(), seq_lens=seq,
        seq_lens_cpu_upper_bound=seq.cpu(), max_seq_len=long_k, num_reqs=73,
        num_actual_tokens=584, max_query_len=8, block_table_tensor=table,
        slot_mapping=torch.zeros(584, dtype=torch.int64, device=device), causal=False,
    )
    with set_current_vllm_config(draft_config):
        metadata = builder.build(0, common).scheduler_metadata
    # The prepared query lengths include the Q/KV head ratio, which is 1 for
    # this draft. Accidentally using the target makes these 64 instead of 8.
    assert metadata[:73].tolist() == [8] * 73
    scales = torch.ones(1, dtype=torch.float32, device=device).expand(73, 32)
    args = dict(q=q, k=k, v=v, max_seqlen_q=8, cu_seqlens_q=cuq,
                max_seqlen_k=long_k, seqused_k=seq, block_table=table,
                causal=False, fa_version=3)
    if dtype == torch.float8_e4m3fn:
        args.update(q_descale=scales, k_descale=scales, v_descale=scales)
    actual = flash_attn_varlen_func(**args, scheduler_metadata=metadata, num_splits=0)
    expected = flash_attn_varlen_func(**args, num_splits=1)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
