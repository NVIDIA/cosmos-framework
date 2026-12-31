# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from functools import partial
from unittest.mock import DEFAULT, call, patch

import pytest
import torch

from cosmos_framework.configs.core.flags import Device
from cosmos_framework.runtime.manifests import wan2pt2 as wan


@pytest.mark.L0
@pytest.mark.CPU
def test_frozen_decoder_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the real codec and its cache without a checkpoint or CUDA."""
    core = wan.WanVAE_(dim=4, dec_dim=4, num_res_blocks=1, temporal_window=4)
    monkeypatch.setattr(wan, "_video_vae", lambda **kwargs: core)
    monkeypatch.setattr(wan, "WanVAE", partial(wan.WanVAE, device=Device.CPU))
    video = torch.randn(1, 3, 5, 32, 32)
    with (
        patch.object(core.encoder, "to", wraps=core.encoder.to) as encoder,
        patch.object(core.conv1, "to", wraps=core.conv1.to) as conv1,
        patch.object(core.decoder, "to", wraps=core.decoder.to) as decoder,
        patch.object(core.conv2, "to", wraps=core.conv2.to) as conv2,
    ):
        baseline = wan.Wan2pt2VAEInterface()
        latent = baseline.encode(video)
        expected = baseline.decode(latent)
        decoder.assert_not_called()
        conv2.assert_not_called()

        tokenizer = wan.Wan2pt2VAEInterface(offload_decoder=True)
        for _ in range(2):
            assert torch.equal(tokenizer.encode(video), latent)
        decoder.assert_called_once_with(device="cpu")
        conv2.assert_called_once_with(device="cpu")
        with tokenizer.use_cached_decoder():
            first = tokenizer.decode(latent[:, :, :1])
            rest = tokenizer.decode(latent[:, :, 1:])
        assert torch.equal(torch.cat([first, rest], dim=2), expected)
        decoder.reset_mock()
        conv2.reset_mock()
        with tokenizer.use_cached_decoder():
            tokenizer.decode(latent[:, :, :1])
            with patch.object(core.decoder, "forward", side_effect=RuntimeError("decode failed")):
                with pytest.raises(RuntimeError, match="decode failed"):
                    tokenizer.decode(latent[:, :, 1:])
            assert all(x is None for x in core._dec_cache)
        moves = [call(device=latent.device), call(device="cpu")]
        assert decoder.call_args_list == conv2.call_args_list == moves * 2

        decoder.reset_mock()
        conv2.reset_mock()
        decoder.side_effect = [torch.OutOfMemoryError("move failed"), DEFAULT]
        with patch.object(core, "clear_decoder_cache", wraps=core.clear_decoder_cache) as clear:
            with pytest.raises(torch.OutOfMemoryError, match="move failed"):
                tokenizer.decode(latent)
            clear.assert_called_once_with()
        assert decoder.call_args_list == conv2.call_args_list == moves
        decoder.side_effect = None
        assert torch.equal(tokenizer.decode(latent), expected)
        encoder.assert_not_called()
        conv1.assert_not_called()
        assert all(p.dtype == torch.bfloat16 and not p.requires_grad for p in core.parameters())

        # An indexed CPU destination forces a real copy even on CPU-only runners.
        before = [next(m.parameters()).detach() for m in (core.conv2, core.decoder)]
        with torch.inference_mode():
            tokenizer.model._move_decoder("cpu:0")
        for old, module in zip(before, (core.conv2, core.decoder), strict=True):
            assert next(module.parameters()).data_ptr() != old.data_ptr()
            assert all(not p.is_inference() for p in module.parameters())
