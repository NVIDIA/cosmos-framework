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

"""``compile_patches``: the compiled methods are bound to the given network's modules only, the options are
validated, and the compiled modules compute the eager function."""

from __future__ import annotations

import copy

import pytest
import torch

from cosmos_framework.model.tokenizer.lidar.network import transformer_vae as tv
from cosmos_framework.model.tokenizer.radar import compile_patches as cp


class _Tiny(torch.nn.Module):
    """One module of every patched kind (the neighbourhood block needs NATTEN only when it runs)."""

    def __init__(self) -> None:
        super().__init__()
        self.ffn = tv.FeedForwardNetwork(16, 32)
        self.temporal = tv.CausalTemporalAttention(16, 2)
        self.spatial = tv.CircularNeighborhoodSelfAttentionBlock(16, 2, kernel_size=[3, 3])


def _bound(module: torch.nn.Module, name: str) -> bool:
    return name in vars(module)


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_compile_options() -> None:
    assert cp.validate_compile_options(None, "auto", 1) == ()
    assert cp.validate_compile_options(["attn", "norm", "attn"], "static", None) == ("norm", "attn")
    with pytest.raises(ValueError, match="unknown compile_parts"):
        cp.validate_compile_options(["norm", "conv"], "auto", 1)
    with pytest.raises(TypeError, match="list of part names"):
        cp.validate_compile_options("norm", "auto", 1)
    with pytest.raises(ValueError, match="compile_dynamic"):
        cp.validate_compile_options(["norm"], "on", 1)
    for bad in (0, -1, 4, True, 1.5):
        with pytest.raises(ValueError, match="compile_num_threads"):
            cp.validate_compile_options(["norm"], "auto", bad)


@pytest.mark.L0
@pytest.mark.CPU
def test_compile_binds_only_this_networks_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)  # keep the test process's thread count
    original = {
        "norm": tv.RMSNorm.forward,
        "ffn": tv.FeedForwardNetwork.forward,
        "spatial": tv.CircularNeighborhoodSelfAttentionBlock.forward,
        "qkv": tv.CausalTemporalAttention._project_qkv,
        "finish": tv.CausalTemporalAttention._finish,
    }
    target, other = _Tiny(), _Tiny()
    counts = cp.compile_network(target, ["norm", "ffn", "attn"])
    norms = [m for m in target.modules() if isinstance(m, tv.RMSNorm)]
    assert counts == {"norm": len(norms), "ffn": 1, "attn": 2} and len(norms) == 3
    assert all(_bound(m, "forward") for m in norms)
    assert _bound(target.ffn, "forward") and _bound(target.spatial, "forward")
    assert _bound(target.temporal, "_project_qkv") and _bound(target.temporal, "_finish")
    # Other instances and the classes keep their eager code (the LiDAR tokenizer shares these classes).
    assert not any(_bound(m, name) for m in other.modules() for name in ("forward", "_project_qkv", "_finish"))
    assert original == {
        "norm": tv.RMSNorm.forward,
        "ffn": tv.FeedForwardNetwork.forward,
        "spatial": tv.CircularNeighborhoodSelfAttentionBlock.forward,
        "qkv": tv.CausalTemporalAttention._project_qkv,
        "finish": tv.CausalTemporalAttention._finish,
    }
    # One compiled function per source for the whole process; a copy is rebound to the copy's modules.
    assert target.ffn.forward.__func__ is cp._compiled("ffn", "auto")
    copied = copy.deepcopy(target)
    assert copied.ffn.forward.__self__ is copied.ffn and copied.ffn.forward.__func__ is target.ffn.forward.__func__
    assert copied.state_dict().keys() == target.state_dict().keys()


@pytest.mark.L0
@pytest.mark.CPU
def test_parts_bind_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    net = _Tiny()
    assert cp.compile_network(net, ["ffn"]) == {"ffn": 1}
    assert _bound(net.ffn, "forward") and not _bound(net.ffn.norm, "forward")
    assert not _bound(net.temporal, "_project_qkv") and not _bound(net.spatial, "forward")
    assert cp.compile_network(_Tiny(), []) == {}


@pytest.mark.L0
@pytest.mark.CPU
def test_num_threads_is_set_only_when_given(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    cp.compile_network(_Tiny(), ["norm"], num_threads=1)
    cp.compile_network(_Tiny(), ["norm"], num_threads=None)
    cp.compile_network(_Tiny(), [], num_threads=1)  # nothing compiled: nothing changed
    assert calls == [1]


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="inductor needs a GPU (Triton) in this image")
@pytest.mark.parametrize("dynamic", ["auto", "static"])
def test_compiled_modules_compute_the_eager_function(dynamic: str) -> None:
    """fp32 (TF32 off): each compiled module matches its eager twin's output and input gradient."""
    pytest.importorskip("natten")
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(0)
        eager = _Tiny().cuda()
        for module in eager.modules():
            for name in ("out_proj", "linear"):
                layer = getattr(module, name, None)
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.normal_(layer.weight, std=0.05)
        compiled = copy.deepcopy(eager)
        cp.compile_network(compiled, ["norm", "ffn", "attn"], dynamic=dynamic, num_threads=None)
        cases = [
            ("ffn", (torch.randn(2, 8, 12, 16, device="cuda"),)),
            ("temporal", (torch.randn(24, 4, 16, device="cuda"),)),
            ("spatial", (torch.randn(2, 8, 12, 16, device="cuda"), torch.rand(1, 2, 8, 12, device="cuda"))),
        ]
        for name, inputs in cases:
            for shape_scale in (1, 2):  # a second shape exercises the dynamic-shape recompile
                xs = [x.repeat_interleave(shape_scale, dim=1) if i == 0 else x for i, x in enumerate(inputs)]
                if name == "spatial" and shape_scale == 2:
                    xs[1] = xs[1].repeat_interleave(2, dim=2)
                outs = []
                for model in (eager, compiled):
                    x = xs[0].clone().requires_grad_(True)
                    y = getattr(model, name)(x, *xs[1:])
                    y.square().sum().backward()
                    outs.append((y.detach(), x.grad))
                torch.testing.assert_close(outs[1][0], outs[0][0], rtol=1e-4, atol=1e-5, msg=name)
                torch.testing.assert_close(outs[1][1], outs[0][1], rtol=1e-4, atol=1e-4, msg=name)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
