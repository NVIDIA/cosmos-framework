# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise dense HF reloads and the collective path used by checkpoint export."""

import json
import os
import traceback
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from cosmos_framework.callbacks.hf_export import HFExportCallback
from cosmos_framework.runtime.transforms.lora import LoraInjectedLinear, inject_lora_pre_fsdp

pytestmark = pytest.mark.L0


class _SharedBaseNetwork(nn.Module):
    def __init__(self, layers):
        super().__init__()
        for name, layer in layers:
            self.add_module(name, layer)

    def forward(self, inputs):
        return self.base(inputs) + self.adapted(inputs)


def _model(*, lora=True, use_rslora=False, dtype=torch.float32, tied_embeddings=False):
    torch.manual_seed(123)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tied_embeddings,
    )
    config._attn_implementation = "eager"
    model = Qwen2ForCausalLM(config).to(dtype=dtype).eval()
    if lora:
        inject_lora_pre_fsdp(
            model,
            lora_rank=4,
            lora_alpha=8.0,
            lora_target_modules="q_proj,v_proj",
            lora_use_rslora=use_rslora,
            lora_precision="float32",
        )
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, LoraInjectedLinear):
                    module.lora_A.weight.normal_(std=0.1)
                    module.lora_B.weight.normal_(std=0.1)
    return model


def _wrapped(model):
    return SimpleNamespace(model=SimpleNamespace(model=model))


def _callback(dtype="float32"):
    callback = HFExportCallback(dtype=dtype)
    callback.config = SimpleNamespace(
        checkpoint=SimpleNamespace(
            hf_export=SimpleNamespace(upload_to_object_store=SimpleNamespace(enabled=False), hf_repo_id="")
        )
    )
    callback._MAX_SHARD_BYTES = 1024  # Exercise multiple shards and their index.
    return callback


@pytest.fixture(scope="module")
def fsdp_group():
    """Keep the process group alive across cases, including DTensor's cached ops."""
    if os.environ.get("WORLD_SIZE") != "2":
        pytest.skip("requires torchrun --nproc_per_node=2 for actual FSDP/NCCL collectives")
    rank = int(os.environ["RANK"])
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    torch.distributed.init_process_group("nccl", timeout=timedelta(seconds=60))
    try:
        yield rank, device
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.GPU
@pytest.mark.parametrize("lora,tied_embeddings", [(False, False), (True, False), (False, True)])
def test_fsdp_export_gathers_once_in_rank_order_and_reloads(
    tmp_path, lora, tied_embeddings, fsdp_group, export_matmul_precision
):
    """Run with torchrun --nproc_per_node=2, like the other distributed CI cases."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    rank, _ = fsdp_group
    output = str(tmp_path / "export")
    model = _model(lora=lora, use_rslora=True, tied_embeddings=tied_embeddings)
    tokens = torch.tensor([[1, 4, 9, 2]])
    # The reload runs on CPU, so compute its reference on CPU too. CUDA may use
    # TF32 kernels, whose rounding is unrelated to checkpoint correctness.
    with torch.no_grad():
        expected = model(tokens).logits
    model = model.cuda()
    fully_shard(model, mesh=init_device_mesh("cuda", (2,)))
    parameters = dict(model.named_parameters())
    assert all(isinstance(parameter, DTensor) for parameter in parameters.values())
    before = {name: parameter.full_tensor().detach().clone() for name, parameter in parameters.items()}
    names = {id(parameter): name for name, parameter in parameters.items()}
    order = []
    full_tensor = DTensor.full_tensor

    def recording_full_tensor(tensor, *args, **kwargs):
        order.append(names[id(tensor)])
        return full_tensor(tensor, *args, **kwargs)

    callback = _callback()
    DTensor.full_tensor = recording_full_tensor
    try:
        chunks, manifest, total_size = callback._gather_weights(_wrapped(model))
    finally:
        DTensor.full_tensor = full_tensor
    orders = [None, None]
    torch.distributed.all_gather_object(orders, order)
    assert orders[0] == orders[1]
    assert len(order) == len(parameters) and set(order) == set(parameters)
    for name, parameter in model.named_parameters():
        assert parameter is parameters[name]
        torch.testing.assert_close(parameter.full_tensor(), before[name], rtol=0, atol=0)
    with _collective_export_check():
        if rank == 0:
            callback._do_save_and_upload(chunks, manifest, total_size, model.config, "", output, 1)
            dense, info = AutoModelForCausalLM.from_pretrained(
                output,
                local_files_only=True,
                dtype=torch.float32,
                attn_implementation="eager",
                output_loading_info=True,
            )
            assert not info["unexpected_keys"] and not info["missing_keys"]
            if tied_embeddings:
                assert dense.get_input_embeddings().weight is dense.get_output_embeddings().weight
            with torch.no_grad():
                torch.testing.assert_close(dense(tokens).logits, expected, atol=2e-6, rtol=2e-5)
        else:
            assert (chunks, manifest, total_size) == ([], {}, 0)


@pytest.fixture(params=["highest", "high"], ids=["fp32", "tf32"])
def export_matmul_precision(request):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(request.param)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def _collective_export_check():
    """Report local validation errors on every rank before starting another case."""
    error = None
    try:
        yield
    except Exception:
        error = traceback.format_exc()
    errors = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(errors, error)
    failures = "\n".join(f"Rank {rank}:\n{error}" for rank, error in enumerate(errors) if error is not None)
    assert not failures, failures


@pytest.mark.GPU
@pytest.mark.parametrize("failing_rank,error_type", [(0, AssertionError), (1, OSError)])
def test_fsdp_export_validation_failure_reaches_all_ranks(fsdp_group, failing_rank, error_type):
    rank, _ = fsdp_group
    with pytest.raises(AssertionError, match=rf"(?s)Rank {failing_rank}:.*injected export validation failure"):
        with _collective_export_check():
            if rank == failing_rank:
                raise error_type("injected export validation failure")
    # The failure must leave the group usable for the next case, not strand a
    # peer in the old barrier until the NCCL watchdog kills the test process.
    torch.distributed.barrier()


@pytest.mark.GPU
@pytest.mark.parametrize("adapted_first", [False, True])
def test_fsdp_rejects_shared_lora_base_before_collectives(adapted_first, fsdp_group, monkeypatch):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    _, device = fsdp_group
    base = nn.Linear(4, 3, bias=False, device=device)
    adapted = LoraInjectedLinear(base, rank=2, alpha=4)
    layers = [("base", base), ("adapted", adapted)]
    network = _SharedBaseNetwork(reversed(layers) if adapted_first else layers)
    fully_shard(network, mesh=init_device_mesh("cuda", (2,)))
    assert network.base.weight is network.adapted.weight
    assert isinstance(base.weight, DTensor)
    before = base.weight.to_local().detach().clone()

    def unexpected_gather(*args, **kwargs):
        pytest.fail("Ambiguous aliases must be rejected before any tensor collective")

    monkeypatch.setattr(DTensor, "full_tensor", unexpected_gather)
    with pytest.raises(ValueError, match="LoRA") as error:
        _callback()._gather_weights(_wrapped(network))
    messages = [None, None]
    torch.distributed.all_gather_object(messages, str(error.value))
    assert messages[0] == messages[1]
    assert "adapted.weight" in messages[0] and "base.weight" in messages[0]
    torch.testing.assert_close(base.weight.to_local(), before, rtol=0, atol=0)
