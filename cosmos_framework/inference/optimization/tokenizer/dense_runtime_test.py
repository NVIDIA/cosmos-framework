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

"""Tests for the dense tokenizer runtime scaffolding."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch._inductor import config as inductor_config

from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL
from cosmos_framework.inference.optimization.tokenizer.dense_runtime import (
    DenseAutoencoderRuntime,
    DenseGridMetadata,
    DenseRuntimeCompatibilityError,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention import full_attn
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

pytestmark = [pytest.mark.L0]


def _build_minimal_autoencoder(**overrides: object) -> AutoencoderKL:
    config = {
        "patch_size": (4, 16, 16),
        "in_channels": 3072,
        "out_channels": 3072,
        "latent_channels": 8,
        "encoder_model_channels": 8,
        "encoder_num_blocks": 1,
        "encoder_num_heads": 1,
        "encoder_mlp_channels": 8,
        "encoder_pe_mode": "joint",
        "encoder_qk_rms_norm": False,
        "encoder_use_bias": False,
        "encoder_use_rms_norm": True,
        "decoder_model_channels": 8,
        "decoder_num_blocks": 1,
        "decoder_num_heads": 1,
        "decoder_mlp_channels": 8,
        "decoder_pe_mode": "joint",
        "decoder_qk_rms_norm": False,
        "decoder_use_bias": False,
        "decoder_use_rms_norm": True,
        "use_decoder": True,
        "use_quantizer": False,
        "use_text_alignment": False,
        "use_post_text_alignment": False,
        "use_text_decoder": False,
        "pretrained_model_name": None,
        "random_num_sample_frames_batch_sizes": None,
        "use_dual_latent": False,
        "concat_latent": None,
        "inference_num_sample_frames_batch_size": 16,
        "inference_num_sample_frames_stride": 16,
        "inference_kv_cache_size": 0,
    }
    config.update(overrides)
    return AutoencoderKL(**config)


def _sparse_tensor_to_dense_grid(sparse_tensor: SparseTensor) -> torch.Tensor:
    coords = sparse_tensor.coords.long()
    batch_size = sparse_tensor.shape[0]
    temporal_patches = int(coords[:, 1].max().item()) + 1
    height_patches = int(coords[:, 2].max().item()) + 1
    width_patches = int(coords[:, 3].max().item()) + 1
    channels = sparse_tensor.feats.shape[-1]
    dense = sparse_tensor.feats.new_empty((batch_size, temporal_patches, height_patches, width_patches, channels))
    dense[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]] = sparse_tensor.feats
    return dense


def _dense_grid_to_sparse_tensor(dense_grid: torch.Tensor) -> SparseTensor:
    batch_size, temporal_patches, height_patches, width_patches, channels = dense_grid.shape
    coords = (
        torch.stack(
            torch.meshgrid(
                torch.arange(batch_size),
                torch.arange(temporal_patches),
                torch.arange(height_patches),
                torch.arange(width_patches),
                torch.arange(1),
                indexing="ij",
            ),
            dim=-1,
        )
        .reshape(-1, 5)
        .to(dtype=torch.int32)
    )
    layout = [
        slice(
            batch_index * temporal_patches * height_patches * width_patches,
            (batch_index + 1) * temporal_patches * height_patches * width_patches,
        )
        for batch_index in range(batch_size)
    ]
    feats = dense_grid.reshape(batch_size * temporal_patches * height_patches * width_patches, channels)
    return SparseTensor(
        feats=feats,
        coords=coords.to(device=dense_grid.device),
        shape=torch.Size((batch_size, channels)),
        layout=layout,
        has_special_tokens=False,
    )


def _fake_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    max_q_seqlen: int,
    max_kv_seqlen: int,
) -> torch.Tensor:
    del max_q_seqlen, max_kv_seqlen
    q_offsets = cu_seqlens_q.tolist()
    kv_offsets = cu_seqlens_kv.tolist()
    if len(q_offsets) != len(kv_offsets):
        raise AssertionError("Test fake varlen attention expects matching batch dimensions for Q/KV metadata.")

    attended_chunks = []
    for q_start, q_end, kv_start, kv_end in zip(
        q_offsets[:-1], q_offsets[1:], kv_offsets[:-1], kv_offsets[1:], strict=True
    ):
        q_batched = q[q_start:q_end].permute(1, 0, 2).unsqueeze(0)
        k_batched = k[kv_start:kv_end].permute(1, 0, 2).unsqueeze(0)
        v_batched = v[kv_start:kv_end].permute(1, 0, 2).unsqueeze(0)
        attended = F.scaled_dot_product_attention(
            q_batched,
            k_batched,
            v_batched,
            dropout_p=0.0,
            is_causal=False,
        )
        attended_chunks.append(attended.squeeze(0).permute(1, 0, 2))
    return torch.cat(attended_chunks, dim=0)


def _reference_dense_attention(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    **kwargs: object,
) -> torch.Tensor:
    del kwargs
    attended = F.scaled_dot_product_attention(
        query.permute(0, 2, 1, 3),
        key.permute(0, 2, 1, 3),
        value.permute(0, 2, 1, 3),
        dropout_p=0.0,
        is_causal=False,
    )
    return attended.permute(0, 2, 1, 3)


class TestDenseAutoencoderRuntime:
    """Scaffolding tests for the dense runtime wrapper."""

    def test_decode_output_projection_can_opt_into_fp32_under_autocast(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dense inference must honor the decoder's mixed output policy."""
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="varlen")
        features = torch.randn(1, 4, 8, dtype=torch.float32)  # [B,S,L]

        def _identity_block_stack(**kwargs: object) -> torch.Tensor:  # returns: [B,S,D]
            block_features = kwargs["feats"]
            assert isinstance(block_features, torch.Tensor)
            return block_features  # [B,S,D]

        monkeypatch.setattr(runtime, "_run_block_stack", _identity_block_stack)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            reduced_output = runtime._decode_chunk_core(  # [B,S,P]
                features,
                learned_pe=None,
                rope_freqs_cis=None,
            )
            autoencoder.decoder.force_fp32_output_projection = True
            fp32_output = runtime._decode_chunk_core(  # [B,S,P]
                features,
                learned_pe=None,
                rope_freqs_cis=None,
            )

        assert reduced_output.dtype == torch.bfloat16
        assert fp32_output.dtype == torch.float32

    def test_from_autoencoder_holds_single_reference(self) -> None:
        autoencoder = _build_minimal_autoencoder()

        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="auto")

        assert runtime.autoencoder is autoencoder
        assert runtime.resolve_backend(use_compile=False) == "varlen"
        assert runtime.resolve_backend(use_compile=True) == "batched"
        assert runtime.encoder_chunk_spec.raw_frames == 16
        assert runtime.encoder_chunk_spec.patch_frames == 4
        assert runtime.decoder_window_spec.raw_frames == 16
        assert runtime.decoder_stride_spec.raw_frames == 16
        assert runtime.decoder_cache_spec.raw_frames == 0
        assert runtime.image_temporal_padding == "zero"
        assert runtime.video_temporal_mode == "standalone_first_frame"
        assert runtime.metadata_cache_max_entries == 32

    @pytest.mark.parametrize("encoder_window", [96, 160])
    def test_from_autoencoder_preserves_configured_encoder_window_by_default(self, encoder_window: int) -> None:
        """Wrapping an e96/e160 checkpoint must not silently reset its encoder window to e16."""
        autoencoder = _build_minimal_autoencoder()
        autoencoder.num_sample_frames_batch_size = encoder_window

        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, video_temporal_mode="native")

        assert runtime.encoder_chunk_spec.raw_frames == encoder_window
        assert autoencoder.num_sample_frames_batch_size == encoder_window

    def test_from_autoencoder_rejects_fractional_latent_boundary_trim(self) -> None:
        autoencoder = _build_minimal_autoencoder()
        autoencoder.num_sample_frames_batch_size = 32

        with pytest.raises(ValueError, match="divisible by the temporal patch size"):
            DenseAutoencoderRuntime.from_autoencoder(
                autoencoder,
                pad_frames=1,
                pixel_trim=False,
                chunk_size=16,
            )

        assert autoencoder.num_sample_frames_batch_size == 32

    def test_from_autoencoder_requires_decoder(self) -> None:
        autoencoder = _build_minimal_autoencoder(use_decoder=False)

        with pytest.raises(ValueError, match="use_decoder=True"):
            DenseAutoencoderRuntime.from_autoencoder(autoencoder)

    def test_from_autoencoder_rejects_concat_latent(self) -> None:
        autoencoder = _build_minimal_autoencoder(concat_latent=[0])

        with pytest.raises(ValueError, match="concat_latent"):
            DenseAutoencoderRuntime.from_autoencoder(autoencoder)

    def test_from_autoencoder_rejects_dual_latent(self) -> None:
        autoencoder = _build_minimal_autoencoder(use_dual_latent=True)

        with pytest.raises(ValueError, match="dual latent"):
            DenseAutoencoderRuntime.from_autoencoder(autoencoder)

    def test_constructor_rejects_quantized_latent_path(self) -> None:
        autoencoder = _build_minimal_autoencoder()
        autoencoder.use_quantizer = True

        with pytest.raises(ValueError, match="quantized latent"):
            DenseAutoencoderRuntime(autoencoder)

    @pytest.mark.parametrize("temporal_mode", ["causal_mask", "causal"])
    def test_from_autoencoder_rejects_causal_decoder(self, temporal_mode: str) -> None:
        autoencoder = _build_minimal_autoencoder(decoder_temporal_mode=temporal_mode)

        with pytest.raises(ValueError, match="only supports decoder_temporal_mode='bidirectional'"):
            DenseAutoencoderRuntime.from_autoencoder(autoencoder)

    def test_from_autoencoder_rejects_decoder_kv_cache(self) -> None:
        autoencoder = _build_minimal_autoencoder(inference_kv_cache_size=4)

        with pytest.raises(ValueError, match="does not support decoder KV cache"):
            DenseAutoencoderRuntime.from_autoencoder(autoencoder)

    def test_constructor_validates_runtime_options(self) -> None:
        autoencoder = _build_minimal_autoencoder()

        with pytest.raises(ValueError, match="image_temporal_padding"):
            DenseAutoencoderRuntime(autoencoder, image_temporal_padding="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="video_temporal_mode"):
            DenseAutoencoderRuntime(autoencoder, video_temporal_mode="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="metadata_cache_max_entries"):
            DenseAutoencoderRuntime(autoencoder, metadata_cache_max_entries=-1)

    def test_from_autoencoder_rejects_decoder_multiscale(self) -> None:
        autoencoder = _build_minimal_autoencoder()
        autoencoder.decoder.multiscale_outputs = {1: {"layer_id": 0}}

        with pytest.raises(ValueError, match="multiscale"):
            DenseAutoencoderRuntime.from_autoencoder(autoencoder)

    @pytest.mark.parametrize(
        ("incompatibility", "reason"),
        [
            ("causal_decoder", "decoder_temporal_mode"),
            ("quantizer", "quantized latent"),
            ("concat_latent", "concat_latent"),
            ("encoder_multiscale", "encoder multiscale"),
            ("decoder_multiscale", "decoder multiscale"),
            ("unsupported_pe", "encoder learned/joint PE"),
            ("wrong_learned_pe", "expects encoder LearnedPositionEmbedder"),
            ("nonuniform_rope", "uniform encoder RoPE"),
            ("kv_cache", "decoder KV cache"),
            ("missing_decoder", "use_decoder=True"),
        ],
    )
    def test_compatibility_query_covers_the_full_static_runtime_contract(
        self,
        incompatibility: str,
        reason: str,
    ) -> None:
        """Auto selection should use every recognized dense-runtime architecture rejection."""
        from cosmos_framework.evaluation.tokenizer.visual.offline.reconstruction import (
            resolve_uniae_inference_backend,
        )

        config: dict[str, object] = {}
        if incompatibility == "causal_decoder":
            config["decoder_temporal_mode"] = "causal_mask"
        elif incompatibility == "concat_latent":
            config["concat_latent"] = [0]
        elif incompatibility == "unsupported_pe":
            config["encoder_pe_mode"] = "rope"
        elif incompatibility == "nonuniform_rope":
            config["encoder_num_blocks"] = 2
        elif incompatibility == "kv_cache":
            config["inference_kv_cache_size"] = 32
        elif incompatibility == "missing_decoder":
            config["use_decoder"] = False

        autoencoder = _build_minimal_autoencoder(**config)
        if incompatibility == "quantizer":
            autoencoder.use_quantizer = True
        elif incompatibility == "encoder_multiscale":
            autoencoder.encoder.blocks[0].multiscale = {"factor": (1, 1, 1)}
        elif incompatibility == "decoder_multiscale":
            autoencoder.decoder.multiscale_outputs = {1: {"layer_id": 0}}
        elif incompatibility == "wrong_learned_pe":
            autoencoder.encoder.pos_embedder = torch.nn.Identity()
        elif incompatibility == "nonuniform_rope":
            autoencoder.encoder.blocks[1].attn.rope.pos_cls_token = 1

        incompatibility_reason = DenseAutoencoderRuntime.get_autoencoder_incompatibility(autoencoder)

        assert incompatibility_reason is not None
        assert reason in incompatibility_reason
        assert resolve_uniae_inference_backend(SimpleNamespace(network=autoencoder), "auto") == "sparse"
        with pytest.raises(DenseRuntimeCompatibilityError, match=reason):
            DenseAutoencoderRuntime.from_autoencoder(autoencoder)

    def test_compatibility_query_does_not_mask_unexpected_validation_errors(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only recognized architecture incompatibilities may trigger automatic fallback."""
        autoencoder = _build_minimal_autoencoder()

        def raise_unexpected_error(_autoencoder: AutoencoderKL) -> None:
            raise RuntimeError("unexpected validation failure")

        monkeypatch.setattr(DenseAutoencoderRuntime, "_validate_autoencoder", staticmethod(raise_unexpected_error))

        with pytest.raises(RuntimeError, match="unexpected validation failure"):
            DenseAutoencoderRuntime.get_autoencoder_incompatibility(autoencoder)

    def test_resolve_backend_rejects_unknown_value(self) -> None:
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime(autoencoder=autoencoder, backend="auto")
        runtime.backend = "bad"  # type: ignore[assignment]

        with pytest.raises(ValueError, match="Unsupported dense runtime backend"):
            runtime.resolve_backend(use_compile=False)

    def test_canonicalize_dense_latent_rejects_ambiguous_layout(self) -> None:
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="varlen")
        ambiguous_latent = torch.randn(1, 8, 2, 4, 8, dtype=torch.float32)

        with pytest.raises(ValueError, match="cannot infer 5D latent layout"):
            runtime._canonicalize_dense_latent(ambiguous_latent)

    def test_run_block_stack_auto_uses_batched_when_compiling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.inference.optimization.tokenizer.dense_runtime as dense_runtime_module

        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="auto")
        feats = torch.randn(1, 2, 8, dtype=torch.float32)
        cu_seqlens_q = torch.tensor([0, 2], dtype=torch.int32)
        call_log: list[str] = []

        def _fake_varlen(
            blocks: torch.nn.ModuleList,
            feats: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            q_freqs_cis: torch.Tensor | None,
        ) -> torch.Tensor:
            del blocks, feats, q_seqlen, cu_seqlens_q, max_q_seqlen, q_freqs_cis
            call_log.append("varlen")
            return torch.zeros(1, 2, 8, dtype=torch.float32)

        def _fake_batched(
            blocks: torch.nn.ModuleList,
            feats: torch.Tensor,
            q_freqs_cis: torch.Tensor | None,
        ) -> torch.Tensor:
            del blocks, q_freqs_cis
            call_log.append("batched")
            return feats + 1.0

        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        monkeypatch.setattr(dense_runtime_module, "run_varlen_block_stack", _fake_varlen)
        monkeypatch.setattr(dense_runtime_module, "run_batched_block_stack", _fake_batched)

        outputs = runtime._run_block_stack(
            torch.nn.ModuleList(),
            feats,
            q_seqlen=[2],
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=2,
            rope_freqs_cis=None,
        )

        assert call_log == ["batched"]
        torch.testing.assert_close(outputs, feats + 1.0)

    def test_batched_checkpoint_recomputes_with_correct_block_gradients(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Checkpointed dense blocks should recompute with the block used in forward."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.dense_backends as dense_backends

        class _ScaleBlock(torch.nn.Module):
            def __init__(self, scale: float):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(scale, dtype=torch.float32))
                self.use_checkpoint = True

        blocks = torch.nn.ModuleList([_ScaleBlock(2.0), _ScaleBlock(3.0)])
        blocks.train()
        feats = torch.tensor([[[5.0]]], dtype=torch.float32, requires_grad=True)  # [B,S,D]

        def _fake_run_batched_block(
            block: _ScaleBlock,
            input_feats: torch.Tensor,
            cu_seqlens_q: torch.Tensor | None = None,
            max_q_seqlen: int | None = None,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del cu_seqlens_q, max_q_seqlen, q_freqs_cis
            return input_feats * block.scale.square()  # [B,S,D]

        monkeypatch.setattr(dense_backends, "run_batched_block", _fake_run_batched_block)

        outputs = dense_backends.run_batched_block_stack(blocks, feats)  # [B,S,D]
        loss = outputs.sum()  # []
        loss.backward()

        expected_outputs = torch.tensor([[[180.0]]], dtype=torch.float32)  # [B,S,D]
        expected_first_scale_grad = torch.tensor(180.0, dtype=torch.float32)  # []
        expected_second_scale_grad = torch.tensor(120.0, dtype=torch.float32)  # []
        expected_feats_grad = torch.tensor([[[36.0]]], dtype=torch.float32)  # [B,S,D]
        torch.testing.assert_close(outputs, expected_outputs)
        torch.testing.assert_close(blocks[0].scale.grad, expected_first_scale_grad)
        torch.testing.assert_close(blocks[1].scale.grad, expected_second_scale_grad)
        torch.testing.assert_close(feats.grad, expected_feats_grad)

    def test_batched_backend_rejects_missing_fused_to_qkv(self) -> None:
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="batched")
        block = autoencoder.encoder.blocks[0]
        delattr(block.attn, "to_qkv")

        with pytest.raises(ValueError, match="requires fused to_qkv"):
            runtime._run_block_stack(
                torch.nn.ModuleList([block]),
                torch.randn(1, 2, 8, dtype=torch.float32),
                q_seqlen=None,
                cu_seqlens_q=None,
                max_q_seqlen=None,
                rope_freqs_cis=None,
            )

    def test_batched_backend_routes_attention_through_i4_frontend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.dense_backends as dense_backends_module

        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="batched")
        block = autoencoder.encoder.blocks[0]
        block.attn.use_rope = False
        captured: dict[str, object] = {}

        def _fake_dense_attention(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            cu_seqlens_q: torch.Tensor | None = None,
            cu_seqlens_kv: torch.Tensor | None = None,
            max_q_seqlen: int | None = None,
            max_kv_seqlen: int | None = None,
        ) -> torch.Tensor:
            del cu_seqlens_q, cu_seqlens_kv, max_q_seqlen, max_kv_seqlen
            captured["query_shape"] = tuple(q.shape)
            captured["key_shape"] = tuple(k.shape)
            captured["value_shape"] = tuple(v.shape)
            return q + 1.0

        monkeypatch.setattr(dense_backends_module, "tensor_dense_scaled_dot_product_attention", _fake_dense_attention)

        outputs = runtime._run_block_stack(
            torch.nn.ModuleList([block]),
            torch.randn(1, 2, 8, dtype=torch.float32),
            q_seqlen=None,
            cu_seqlens_q=None,
            max_q_seqlen=None,
            rope_freqs_cis=None,
        )

        assert outputs.shape == (1, 2, 8)
        assert captured["query_shape"] == (1, 2, 1, 8)
        assert captured["key_shape"] == (1, 2, 1, 8)
        assert captured["value_shape"] == (1, 2, 1, 8)

    def test_encode_moments_matches_sparse_encode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            image_temporal_padding="repeat",
            video_temporal_mode="standalone_first_frame",
        )
        runtime.eval()

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        # Noncausal valid T values (1 + k*4) are T≡1 (mod 4), which never satisfies the
        # sparse encoder's T%patch_time==0 requirement for T>1.  For T=1 the dense runtime
        # internally expands the single frame to patch_time=4 copies before encoding; we
        # do the same expansion explicitly for the sparse encoder so both see identical input.
        video = torch.randn(2, 1, 32, 32, 3, dtype=torch.float32)
        video_expanded = video.expand(-1, 4, -1, -1, -1).contiguous()

        with torch.inference_mode():
            sparse_moments, _, _ = autoencoder.encode(video_expanded, compute_image_feat=False)
            dense_moments = runtime.encode_moments(video)

        torch.testing.assert_close(
            dense_moments,
            _sparse_tensor_to_dense_grid(sparse_moments),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_native_video_encode_matches_sparse_encode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Native mode must patch frame zero together with the rest of the video."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            pad_frames=1,
            chunk_size=16,
            video_temporal_mode="native",
        )
        runtime.eval()

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        video = torch.randn(2, 14, 32, 32, 3, dtype=torch.float32)  # [B,T,H,W,3]
        padded_video = torch.cat((video[:, :1], video, video[:, -1:]), dim=1)  # [B,T+2,H,W,3]

        with torch.inference_mode():
            sparse_moments, _, _ = autoencoder.encode(padded_video, compute_image_feat=False)  # [N,2C]
            dense_moments = runtime.encode_moments(video)  # [B,Tp,Hp,Wp,2C]

        assert dense_moments.shape[1] == 4
        torch.testing.assert_close(
            dense_moments,
            _sparse_tensor_to_dense_grid(sparse_moments),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_default_zero_padded_image_encode_matches_sparse_encode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules
        from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
            batch_tensor_to_sparse,
        )

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="varlen")
        runtime.eval()

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        image = torch.randn(2, 32, 32, 3, dtype=torch.float32)  # [B,H,W,3]
        sparse_image = batch_tensor_to_sparse(image, autoencoder.patch_size)

        with torch.inference_mode():
            sparse_moments, _, _ = autoencoder.encode(sparse_image, compute_image_feat=False)
            dense_moments = runtime.encode_moments(image.unsqueeze(1))  # [B,1,Hp,Wp,2C]

        torch.testing.assert_close(
            dense_moments,
            _sparse_tensor_to_dense_grid(sparse_moments),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_encode_sample_posterior_changes_channel_dim(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            video_temporal_mode="standalone_first_frame",
        )
        runtime.eval()

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        # T=17: valid noncausal count (remaining=16, 16%16=0).
        # Latents: 1 (frame 0) + 4 (frames 1-16) = 5 temporal patches.
        video = torch.randn(1, 17, 32, 32, 3, dtype=torch.float32)

        with torch.inference_mode():
            moments = runtime.encode(video, sample_posterior=False)
            sample = runtime.encode(video, sample_posterior=True)

        assert moments.shape == (1, 5, 2, 2, 16)
        assert sample.shape == (1, 5, 2, 2, 8)

    def test_decode_matches_sparse_decode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            image_temporal_padding="repeat",
            video_temporal_mode="standalone_first_frame",
        )
        runtime.eval()

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        # Use a single temporal-patch latent (image): both sparse and dense decode
        # as one chunk with full attention, so the decoded content must be identical.
        # Dense runtime trims image output to T=1 (the last frame, which is the
        # reconstructed original); compare against the last frame of sparse decode.
        # Multi-patch latents cannot be compared to sparse decoder because noncausal
        # decode partitions attention (first latent decoded independently).
        latent = torch.randn(2, 1, 2, 2, 8, dtype=torch.float32)

        with torch.inference_mode():
            sparse_decoded = autoencoder.decode(
                _dense_grid_to_sparse_tensor(latent),
                return_batched_tensor=True,
                training=False,
            ).sample
            dense_decoded = runtime.decode(latent)

        torch.testing.assert_close(dense_decoded, sparse_decoded[:, -1:], atol=1e-5, rtol=1e-5)

    def test_native_video_decode_matches_sparse_decode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Native mode must decode latent zero in the same bidirectional window as later latents."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            pad_frames=1,
            chunk_size=16,
            video_temporal_mode="native",
        )
        runtime.eval()

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        latent = torch.randn(2, 4, 2, 2, 8, dtype=torch.float32)  # [B,Tp,Hp,Wp,C]

        with torch.inference_mode():
            sparse_decoded = autoencoder.decode(
                _dense_grid_to_sparse_tensor(latent),
                return_batched_tensor=True,
                training=False,
            ).sample  # [B,T,H,W,C]
            dense_decoded = runtime.decode(latent, is_image=False)  # [B,T-2,H,W,C]

        assert dense_decoded.shape[1] == 14
        torch.testing.assert_close(dense_decoded, sparse_decoded[:, 1:-1], atol=1e-5, rtol=1e-5)

    def test_native_single_patch_video_decode_keeps_all_frames(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A native one-patch video must not be mistaken for an image latent."""
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            video_temporal_mode="native",
        )
        runtime.eval()

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        latent = torch.randn(2, 1, 2, 2, 8, dtype=torch.float32)  # [B,1,Hp,Wp,C]

        with pytest.raises(ValueError, match="Native decode with one temporal latent is ambiguous"):
            runtime.decode(latent)

        with torch.inference_mode():
            sparse_decoded = autoencoder.decode(
                _dense_grid_to_sparse_tensor(latent),
                return_batched_tensor=True,
                training=False,
            ).sample  # [B,Pt,H,W,C]
            dense_decoded = runtime.decode(latent, is_image=False)  # [B,Pt,H,W,C]

        assert dense_decoded.shape[1] == 4
        torch.testing.assert_close(dense_decoded, sparse_decoded, atol=1e-5, rtol=1e-5)

    def test_default_zero_padded_image_decode_keeps_sparse_first_frame(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="varlen")
        runtime.eval()

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        latent = torch.randn(2, 1, 2, 2, 8, dtype=torch.float32)  # [B,1,Hp,Wp,C]

        with torch.inference_mode():
            sparse_decoded = autoencoder.decode(
                _dense_grid_to_sparse_tensor(latent),
                return_batched_tensor=True,
                training=False,
            ).sample  # [B,Pt,H,W,C]
            dense_decoded = runtime.decode(latent, is_image=True)  # [B,1,H,W,C]

        torch.testing.assert_close(dense_decoded, sparse_decoded[:, :1], atol=1e-5, rtol=1e-5)

    def test_metadata_cache_is_lru_bounded(self) -> None:
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, metadata_cache_max_entries=2)
        runtime.eval()

        def _get_metadata(temporal_patches: int) -> DenseGridMetadata:
            return runtime._get_or_build_grid_metadata(
                module_name="encoder",
                module=autoencoder.encoder,
                batch_size=1,
                temporal_patches=temporal_patches,
                height_patches=2,
                width_patches=2,
                device=torch.device("cpu"),
                dtype=autoencoder.encoder.input_layer.weight.dtype,
            )

        with torch.inference_mode():
            first = _get_metadata(1)
            _get_metadata(2)
            first_again = _get_metadata(1)
            _get_metadata(3)

        assert len(runtime._metadata_cache) == 2
        cached_values = list(runtime._metadata_cache.values())
        assert first_again.cu_seqlens.data_ptr() == first.cu_seqlens.data_ptr()
        assert [value.temporal_patches for value in cached_values] == [1, 3]
        assert all(value.learned_pe is None for value in cached_values)

    def test_metadata_cache_rebuilds_learned_positions_after_inplace_eval_update(self) -> None:
        """Eval metadata must not retain a stale learned PE after an in-place update."""
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, metadata_cache_max_entries=2)
        runtime.eval()
        position_weight = autoencoder.encoder.pos_embedder.position_embedding.weight  # [N,D]

        def _get_metadata() -> DenseGridMetadata:
            return runtime._get_or_build_grid_metadata(
                module_name="encoder",
                module=autoencoder.encoder,
                batch_size=1,
                temporal_patches=1,
                height_patches=2,
                width_patches=2,
                device=torch.device("cpu"),
                dtype=autoencoder.encoder.input_layer.weight.dtype,
            )

        with torch.inference_mode():
            first = _get_metadata()
            position_pointer = position_weight.data_ptr()
            position_weight.data.add_(1.0)  # [N,D]
            second = _get_metadata()
            runtime.clear_metadata_cache()
            uncached = _get_metadata()

        assert position_weight.data_ptr() == position_pointer
        assert first.learned_pe is not None
        assert second.learned_pe is not None
        assert uncached.learned_pe is not None
        assert not torch.equal(first.learned_pe, second.learned_pe)
        torch.testing.assert_close(second.learned_pe, uncached.learned_pe)
        assert first.cu_seqlens.data_ptr() == second.cu_seqlens.data_ptr()
        assert len(runtime._metadata_cache) == 1
        assert next(iter(runtime._metadata_cache.values())).learned_pe is None

    def test_metadata_cache_rebuilds_learned_positions_after_parameter_replacement(self) -> None:
        """Eval metadata must not retain learned PE from a replaced parameter."""
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, metadata_cache_max_entries=2)
        runtime.eval()
        position_embedding = autoencoder.encoder.pos_embedder.position_embedding
        original_weight = position_embedding.weight  # [N,D]
        replacement_weight = torch.nn.Parameter(  # [N,D]
            original_weight.detach().clone() + 1.0,
            requires_grad=original_weight.requires_grad,
        )

        def _get_metadata() -> DenseGridMetadata:
            return runtime._get_or_build_grid_metadata(
                module_name="encoder",
                module=autoencoder.encoder,
                batch_size=1,
                temporal_patches=1,
                height_patches=2,
                width_patches=2,
                device=torch.device("cpu"),
                dtype=autoencoder.encoder.input_layer.weight.dtype,
            )

        with torch.inference_mode():
            first = _get_metadata()
            position_embedding.weight = replacement_weight
            second = _get_metadata()
            runtime.clear_metadata_cache()
            uncached = _get_metadata()

        assert first.learned_pe is not None
        assert second.learned_pe is not None
        assert uncached.learned_pe is not None
        assert not torch.equal(first.learned_pe, second.learned_pe)
        torch.testing.assert_close(second.learned_pe, uncached.learned_pe)
        assert first.cu_seqlens.data_ptr() == second.cu_seqlens.data_ptr()
        assert len(runtime._metadata_cache) == 1
        assert next(iter(runtime._metadata_cache.values())).learned_pe is None

    @pytest.mark.parametrize("module_name", ["encoder", "decoder"])
    def test_zero_position_embedding_scale_omits_dense_ape(self, module_name: str) -> None:
        """Dense execution must omit both learned APE tensors when their scale is zero."""
        autoencoder = _build_minimal_autoencoder(
            encoder_position_embedding_scale=0.0,
            decoder_position_embedding_scale=0.0,
        )
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, metadata_cache_max_entries=2)
        module = getattr(autoencoder, module_name)

        metadata = runtime._get_or_build_grid_metadata(
            module_name=module_name,
            module=module,
            batch_size=1,
            temporal_patches=1,
            height_patches=2,
            width_patches=2,
            device=torch.device("cpu"),
            dtype=module.input_layer.weight.dtype,
        )

        assert module.position_embedding_scale == 0.0
        assert metadata.learned_pe is None

    def test_metadata_cache_can_be_disabled(self) -> None:
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, metadata_cache_max_entries=0)
        runtime.eval()

        with torch.inference_mode():
            metadata = runtime._get_or_build_grid_metadata(
                module_name="encoder",
                module=autoencoder.encoder,
                batch_size=1,
                temporal_patches=1,
                height_patches=2,
                width_patches=2,
                device=torch.device("cpu"),
                dtype=autoencoder.encoder.input_layer.weight.dtype,
            )

        assert metadata is not None
        assert not runtime._metadata_cache

    def test_metadata_cache_does_not_reuse_trainable_position_graph_across_steps(self) -> None:
        """Trainable learned PE metadata must be rebuilt after each backward."""
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, metadata_cache_max_entries=2)
        runtime.train()
        position_weight = autoencoder.encoder.pos_embedder.position_embedding.weight
        optimizer = torch.optim.SGD([position_weight], lr=1.0e-2)

        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            metadata = runtime._get_or_build_grid_metadata(
                module_name="encoder",
                module=autoencoder.encoder,
                batch_size=1,
                temporal_patches=1,
                height_patches=2,
                width_patches=2,
                device=torch.device("cpu"),
                dtype=autoencoder.encoder.input_layer.weight.dtype,
            )
            assert metadata.learned_pe is not None
            loss = metadata.learned_pe.square().mean()  # []
            loss.backward()
            optimizer.step()

        assert position_weight.grad is not None
        assert not runtime._metadata_cache

    def test_metadata_cache_does_not_cache_trainable_positions_in_train_no_grad(self) -> None:
        """No-grad work in train mode must not retain mutable learned positions."""
        autoencoder = _build_minimal_autoencoder()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, metadata_cache_max_entries=2)
        runtime.train()

        def _get_metadata() -> object:
            return runtime._get_or_build_grid_metadata(
                module_name="encoder",
                module=autoencoder.encoder,
                batch_size=1,
                temporal_patches=1,
                height_patches=2,
                width_patches=2,
                device=torch.device("cpu"),
                dtype=autoencoder.encoder.input_layer.weight.dtype,
            )

        with torch.no_grad():
            first = _get_metadata()
            second = _get_metadata()

        assert second is not first
        assert not runtime._metadata_cache

    def test_dense_runtime_training_backward_populates_encoder_and_decoder_grads(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        autoencoder = _build_minimal_autoencoder(
            encoder_use_checkpoint=True,
            decoder_use_checkpoint=True,
        )
        autoencoder.train()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            video_temporal_mode="standalone_first_frame",
        )
        runtime.train()

        # T=9, chunk_raw_frames=8: remaining=8, 8%8=0 → valid noncausal.
        video = torch.randn(1, 9, 32, 32, 3, dtype=torch.float32)
        moments = runtime.encode_moments(video, chunk_raw_frames=8)
        latent = runtime._sample_dense_posterior(moments)  # [B,T,H,W,C]
        decoded = runtime.decode(latent, chunk_raw_frames=8)
        loss = decoded.square().mean()  # []
        loss.backward()

        assert autoencoder.encoder.input_layer.weight.grad is not None
        assert autoencoder.decoder.out_layer.weight.grad is not None
        assert torch.count_nonzero(autoencoder.encoder.input_layer.weight.grad).item() > 0
        assert torch.count_nonzero(autoencoder.decoder.out_layer.weight.grad).item() > 0

    def test_dense_runtime_chunk_overrides_support_train_windows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            video_temporal_mode="standalone_first_frame",
        )
        runtime.eval()

        # T=21: valid noncausal (remaining=20, 20%16=4, 4%4=0; with chunk=8: 20%8=0).
        # Latents: 1 (frame 0) + 4 (frames 1-16) + 1 (frames 17-20) = 6 patches.
        video = torch.randn(1, 21, 32, 32, 3, dtype=torch.float32)
        latent = torch.randn(1, 6, 2, 2, 8, dtype=torch.float32)

        with torch.inference_mode():
            default_moments = runtime.encode_moments(video)
            override_moments = runtime.encode_moments(video, chunk_raw_frames=8)
            default_decoded = runtime.decode(latent)
            override_decoded = runtime.decode(latent, chunk_raw_frames=8)

        assert override_moments.shape == default_moments.shape
        assert override_decoded.shape == default_decoded.shape
        assert override_moments.dtype == default_moments.dtype
        assert override_decoded.dtype == default_decoded.dtype

        _chunk_err = re.escape(
            "chunk_raw_frames + 2 * pad_frames must be divisible by patch_size[0]=4, got chunk_raw_frames=6, self.pad_frames=0."
        )
        with pytest.raises(ValueError, match=_chunk_err):
            runtime.encode_moments(video, chunk_raw_frames=6)
        with pytest.raises(ValueError, match="chunk_raw_frames must be divisible"):
            runtime.decode(latent, chunk_raw_frames=6)

    def test_batched_backend_matches_varlen_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _fake_varlen_attention)
        monkeypatch.setattr(full_attn, "i4_attention", _reference_dense_attention)

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime_varlen = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="varlen",
            video_temporal_mode="standalone_first_frame",
        )
        runtime_batched = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="batched",
            video_temporal_mode="standalone_first_frame",
        )
        runtime_varlen.eval()
        runtime_batched.eval()

        # T=21: valid noncausal, produces 6 temporal-patch latents (same for varlen and batched).
        video = torch.randn(2, 21, 32, 32, 3, dtype=torch.float32)
        latent = torch.randn(2, 6, 2, 2, 8, dtype=torch.float32)

        with torch.inference_mode():
            varlen_moments = runtime_varlen.encode_moments(video)
            batched_moments = runtime_batched.encode_moments(video)
            varlen_decoded = runtime_varlen.decode(latent)
            batched_decoded = runtime_batched.decode(latent)

        torch.testing.assert_close(batched_moments, varlen_moments, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(batched_decoded, varlen_decoded, atol=1e-4, rtol=1e-4)

    def test_batched_encoder_chunk_batching_matches_sequential_encode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(full_attn, "i4_attention", _reference_dense_attention)

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(
            autoencoder,
            backend="batched",
            pad_frames=1,
            chunk_size=16,
            video_temporal_mode="standalone_first_frame",
        )
        runtime.eval()

        # T=45: frame 0 + three full 14-frame chunks + one valid 2-frame tail.
        video = torch.randn(1, 45, 32, 32, 3, dtype=torch.float32)  # [B,T,H,W,3]

        with torch.inference_mode():
            sequential_moments = runtime.encode_moments(video, encode_chunk_batch_size=1)  # [B,Tp,Hp,Wp,2C]
            chunk_batched_moments = runtime.encode_moments(video, encode_chunk_batch_size=2)  # [B,Tp,Hp,Wp,2C]

        assert sequential_moments.shape == (1, 14, 2, 2, 16)
        torch.testing.assert_close(chunk_batched_moments, sequential_moments, atol=1e-4, rtol=1e-4)

    # Budget only: 34.3-36.9 s in lane [spawn] on the x86 GPU runner (junit of jobs 539865665 and 540009960), more
    # than half of the lanes' 60 s.
    @pytest.mark.CPU
    @pytest.mark.timeout(180)
    def test_batched_encoder_chunk_core_compiles(self, monkeypatch: pytest.MonkeyPatch) -> None:
        if not hasattr(torch, "compile"):
            pytest.skip("torch.compile is not available in this environment.")

        # Keep this CPU smoke's compilation synchronous outside CI as well.
        monkeypatch.setattr(inductor_config, "compile_threads", 1)
        monkeypatch.setattr(full_attn, "i4_attention", _reference_dense_attention)

        autoencoder = _build_minimal_autoencoder()
        autoencoder.eval()
        runtime = DenseAutoencoderRuntime.from_autoencoder(autoencoder, backend="batched")
        runtime.eval()

        video = torch.randn(1, 16, 32, 32, 3, dtype=torch.float32)
        patch_feats = runtime._patchify_dense_video(video)
        metadata = runtime._get_or_build_grid_metadata(
            module_name="encoder",
            module=autoencoder.encoder,
            batch_size=1,
            temporal_patches=4,
            height_patches=2,
            width_patches=2,
            device=patch_feats.device,
            dtype=autoencoder.encoder.input_layer.weight.dtype,
        )

        compiled_core = torch.compile(runtime._encode_chunk_core, fullgraph=False)

        with torch.inference_mode():
            eager = runtime._encode_chunk_core(
                patch_feats,
                learned_pe=metadata.learned_pe,
                rope_freqs_cis=metadata.rope_freqs_cis,
            )
            compiled = compiled_core(
                patch_feats,
                learned_pe=metadata.learned_pe,
                rope_freqs_cis=metadata.rope_freqs_cis,
            )

        torch.testing.assert_close(compiled, eager, atol=1e-4, rtol=1e-4)
