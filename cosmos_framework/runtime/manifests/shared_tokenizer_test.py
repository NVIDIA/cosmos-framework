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

"""Shared tokenizer execution must work without inference codec dependencies."""

from __future__ import annotations

import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.tokenizer.visual.wan_vae import wan2pt2 as network
from cosmos_framework.runtime.manifests import wan2pt2 as runtime
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_runtime_import_without_inference_tokenizer() -> None:
    # A fresh process catches transitive imports and class-base dependencies.
    source = """
import importlib.abc
import sys
class RejectInferenceTokenizer(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("cosmos_framework.inference.pipelines.tokenizer", "cosmos_framework.inference.optimization.tokenizer")):
            raise AssertionError("shared tokenizer imported inference: " + fullname)
sys.meta_path.insert(0, RejectInferenceTokenizer())
from cosmos_framework.runtime.manifests import wan2pt1, wan2pt2
from cosmos_framework.runtime.manifests import tokenizer_compile
from cosmos_framework.model.tokenizer.visual.wan_vae import adapters
assert wan2pt1.WanVAE.encode is adapters.Wan2pt1Codec.encode
assert wan2pt2.WanVAE.encode is adapters.Wan2pt2Codec.encode
assert wan2pt2.Wan2pt2VAEInterface.encode is adapters.Wan2pt2Decoder.encode
assert wan2pt2.Wan2pt2VAEInterface.compile_encode is tokenizer_compile.Wan2pt2Compile.compile_encode
"""
    subprocess.run([sys.executable, "-c", source], env=dict(os.environ), check=True, timeout=120)


def test_training_and_direct_codec_share_real_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Construct a small real network, then use the public adapter through both
    # the training pipeline and direct codec API; no alternate execution body.
    monkeypatch.setattr(
        runtime,
        "WanVAE_",
        partial(network.WanVAE_, dim=4, dec_dim=4, z_dim=48, dim_mult=[1, 2, 2, 2], num_res_blocks=1),
    )
    torch.manual_seed(937)
    checkpoint = tmp_path / "tiny-wan.pt"
    initialized = network.WanVAE_(dim=4, dec_dim=4, z_dim=48, dim_mult=[1, 2, 2, 2], num_res_blocks=1)
    torch.save(initialized.state_dict(), checkpoint)
    wrapper = runtime.WanVAE(vae_pth=str(checkpoint), device="cpu", dtype=torch.float32, temporal_window=4)
    tokenizer = object.__new__(runtime.Wan2pt2VAEInterface)
    tokenizer.model = wrapper
    tokenizer._decoder_override = None
    tokenizer._keep_decoder_cache = False
    pipeline = SimpleNamespace(tokenizer_vision_gen=tokenizer)
    pixels = torch.linspace(-1, 1, 3 * 5 * 32 * 32).reshape(1, 3, 5, 32, 32).requires_grad_()
    direct = tokenizer.encode(pixels)
    training = MoTPipeline.encode(pipeline, pixels)
    torch.testing.assert_close(training, direct, rtol=0, atol=0)
    assert not training.requires_grad and pixels.grad is None
    torch.testing.assert_close(MoTPipeline.decode(pipeline, training), tokenizer.decode(direct), rtol=0, atol=0)
