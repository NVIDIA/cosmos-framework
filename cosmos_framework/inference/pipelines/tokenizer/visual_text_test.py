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

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _MockTextNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.text_encoder = nn.Identity()
        self.seen_tokens: torch.Tensor | None = None
        self.seen_normalize: bool | None = None

    def encode_text(self, text: torch.Tensor, normalize: bool = False) -> torch.Tensor:
        self.seen_tokens = text.clone()
        self.seen_normalize = normalize
        return text.float() + 1.0


class _ModelTokenizer:
    def __call__(self, texts: list[str]) -> torch.Tensor:
        del texts
        return torch.tensor([[1, 2, 3]], dtype=torch.long)


def test_encode_text_uses_model_level_tokenizer() -> None:
    from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

    class _ModelWrapper:
        def __init__(self) -> None:
            self.network = _MockTextNetwork()
            self.tokenizer = _ModelTokenizer()

    model = _ModelWrapper()
    tokenizer = Tokenizer(model, device="cpu", dtype=torch.float32)

    text_feat = tokenizer.encode_text("a caption", normalize=False)

    assert torch.equal(model.network.seen_tokens, torch.tensor([[1, 2, 3]], dtype=torch.int32))
    assert model.network.seen_normalize is False
    assert torch.equal(text_feat, torch.tensor([[2.0, 3.0, 4.0]]))


def test_encode_text_falls_back_to_texttokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    import cosmos_framework.data.tokenizer.visual.sparse_preprocessors as sparse_preprocessors
    from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

    class _FakeTextTokenizer:
        def __init__(self, tokenizer_name: str) -> None:
            assert tokenizer_name == "siglip2"

        def __call__(self, texts: list[str]) -> torch.Tensor:
            del texts
            return torch.tensor([[4, 5]], dtype=torch.long)

    monkeypatch.setattr(sparse_preprocessors, "TextTokenizer", _FakeTextTokenizer)

    network = _MockTextNetwork()
    tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

    text_feat = tokenizer.encode_text(["hello"], normalize=True)

    assert torch.equal(network.seen_tokens, torch.tensor([[4, 5]], dtype=torch.int32))
    assert network.seen_normalize is True
    assert torch.equal(text_feat, torch.tensor([[5.0, 6.0]]))


def test_encode_text_supports_hf_style_tokenizer() -> None:
    from cosmos_framework.inference.pipelines.tokenizer import Tokenizer

    class _HFStyleTokenizer:
        def __call__(self, texts: list[str], **kwargs) -> SimpleNamespace:
            del texts, kwargs
            return SimpleNamespace(input_ids=torch.tensor([[7, 8]], dtype=torch.long))

    network = _MockTextNetwork()
    network.tokenizer = _HFStyleTokenizer()
    tokenizer = Tokenizer(network, device="cpu", dtype=torch.float32)

    text_feat = tokenizer.encode_text(["hello"], normalize=True)

    assert torch.equal(network.seen_tokens, torch.tensor([[7, 8]], dtype=torch.int32))
    assert network.seen_normalize is True
    assert torch.equal(text_feat, torch.tensor([[8.0, 9.0]]))
