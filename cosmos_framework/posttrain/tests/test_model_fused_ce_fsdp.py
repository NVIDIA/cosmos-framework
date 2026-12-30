# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""GPU: fused CE under FSDP2 on tiny dense and MoE Qwen3.5 matches the logits backend.

Each spawned rank builds the same checkpoint for two logits repeats and the fused backend on a 4-way
FSDP mesh, then compares one accumulated optimizer update over unequal per-rank supervision, including a
zero-weight validation row on one rank. The fused path must never call ``lm_head.forward`` and must see a
gathered (non-DTensor) head weight. Run inside an image with liger-kernel (see ``docs/guides/sft.md``).
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers", minversion="5.8.1")
from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import IMAGE_TOKENS, image_media

pytestmark = [pytest.mark.L1, pytest.mark.GPU]

WORLD = 4


def _rows(packer: Any, rank: int) -> list[Any]:
    """Two microbatches per rank; rank 3's second microbatch is a zero-weight validation dummy."""
    base = 4 * rank + 1
    first = packer.add(
        [base, *IMAGE_TOKENS, base + 1, base + 2, 9, 10], [-100, -100, -100, -100, base + 1, base + 2, 9, 10]
    )
    packer.samples[first.id].mm_kwargs = image_media(seed=rank)
    length = 3 + rank
    second = packer.add(list(range(1, 1 + length)), [-100, *range(2, 1 + length)], weight=float(rank != 3))
    return [first, second]


def _worker(rank: int, port: int, model_dir: str, mode: str, moe: bool) -> None:
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    from cosmos_framework.posttrain.algorithm.sft import make_objective
    from cosmos_framework.posttrain.config.build import resolve_pdims
    from cosmos_framework.posttrain.model import fused_ce
    from cosmos_framework.posttrain.model.fused_ce import enable_fused_ce, require_fused_ce_runtime
    from cosmos_framework.posttrain.model.hf import HFModel
    from cosmos_framework.posttrain.model.qwen3_5_moe import Qwen35MoePolicy
    from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
    from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import QwenPacker

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(WORLD))
    original = fused_ce.chunked_conversation_ce
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        assert require_fused_ce_runtime().startswith("0.")
        pdims = resolve_pdims()
        dtypes = {
            "fp32": (torch.float32, "fsdp"),
            "bf16_autocast": (torch.bfloat16, "autocast"),
            "bf16_fsdp_autocast": (torch.bfloat16, "fsdp_autocast"),
        }[mode]
        model_class = Qwen35MoePolicy if moe else HFModel
        backends = (False, False, True)
        models = []
        for fused in backends:
            model = model_class(
                model_dir,
                dtype=dtypes[0],
                attn_implementation="sdpa",
                master_dtype=torch.float32,
                mixed_precision_mode=dtypes[1],
                grad_ckpt=True,
            )
            model.setup(pdims)
            if fused:
                # Enabled after FSDP wrapping and gradient checkpointing, as the SFT entry does.
                enable_fused_ce(model)
            models.append(model)
        head = models[-1].net.lm_head
        observed: list[bool] = []
        head.register_forward_pre_hook(lambda module, args: observed.append(True))
        gathered: list[bool] = []

        def spy(segments: Any, weight: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            gathered.append(not isinstance(weight, DTensor) and tuple(weight.shape) == (64, 32))
            return original(segments, weight, **kwargs)

        fused_ce.chunked_conversation_ce = spy
        packer = QwenPacker()
        rows = _rows(packer, rank)
        results = []
        gradients: list[dict[str, torch.Tensor]] = []

        def capture_gradients(optimizer: torch.optim.Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            captured = {}
            for name, param in model.net.named_parameters():
                assert param.grad is not None
                grad = param.grad  # [*parameter_shape]
                if isinstance(grad, DTensor):
                    grad = grad.full_tensor()  # [*parameter_shape]
                captured[name] = grad.detach().float().clone()  # [*parameter_shape]
            gradients.append(captured)

        for fused, model in zip(backends, models, strict=True):
            objective = make_objective(
                packer, ce_exponent=0.5, **({"ce_backend": "fused", "fused_ce_chunk_size": 3} if fused else {})
            )
            optimizer = torch.optim.SGD(model.net.parameters(), lr=0.5)
            hook = optimizer.register_step_pre_hook(capture_gradients)
            trainer = LLMTrainer(model, objective, optimizer, grad_accum=2)
            try:
                losses = [trainer.train([row])["train/loss_avg"] for row in rows]
            finally:
                hook.remove()
            assert trainer.iteration() == 1
            full = {
                name: (param.full_tensor() if isinstance(param, DTensor) else param).detach().float()
                for name, param in model.net.named_parameters()
            }
            results.append((losses, full))
        assert not observed, "fused CE must not call lm_head.forward"
        assert gathered and all(gathered), "fused CE must see the gathered head weight"
        tolerance = 1e-4 if mode == "fp32" else 2e-2
        for label, index in (("logits_repeat", 1), ("fused", 2)):
            differences = []
            for name, expected in gradients[0].items():
                actual = gradients[index][name]  # [*parameter_shape]
                delta = actual - expected  # [*parameter_shape]
                norm = expected.norm().item()  # []
                error_norm = delta.norm().item()  # []
                maximum = expected.abs().max().item()  # []
                error_maximum = delta.abs().max().item()  # []
                differences.append(
                    {
                        "parameter": name,
                        "relative_l2": error_norm / max(norm, 1e-12),
                        "l2_error": error_norm,
                        "max_abs": error_maximum,
                        "reference_max": maximum,
                        "reference_l2": norm,
                    }
                )
            if rank == 0:
                print(
                    "FUSED_GRADIENT_COMPARISON "
                    + json.dumps(
                        {
                            "moe": moe,
                            "mode": mode,
                            "comparison": label,
                            "worst_l2": sorted(differences, key=lambda item: item["relative_l2"], reverse=True)[:8],
                            "worst_abs": sorted(differences, key=lambda item: item["max_abs"], reverse=True)[:3],
                        }
                    ),
                    flush=True,
                )
            for item in differences:
                name = item["parameter"]
                if mode == "fp32":
                    torch.testing.assert_close(
                        gradients[index][name], gradients[0][name], rtol=tolerance, atol=1e-6, msg=name
                    )
                else:
                    # Near-zero entries can have large relative rounding error. Bound both the complete
                    # gradient's L2 error and its largest element error at the tensor's own scale.
                    assert item["l2_error"] <= tolerance * item["reference_l2"] + 1e-6, item
                    assert item["max_abs"] <= tolerance * item["reference_max"] + 1e-6, item
        for (name, expected), actual in zip(results[0][1].items(), results[-1][1].values(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance, msg=name)
        for expected, actual in zip(results[0][0], results[-1][0], strict=True):
            torch.testing.assert_close(
                torch.as_tensor(actual), torch.as_tensor(expected), rtol=tolerance, atol=tolerance
            )
    finally:
        fused_ce.chunked_conversation_ce = original
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["fp32", "bf16_autocast", "bf16_fsdp_autocast"])
@pytest.mark.parametrize("moe", [False, True])
def test_fused_ce_matches_logits_under_fsdp(tmp_path: Path, mode: str, moe: bool) -> None:
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"{WORLD} CUDA devices are required")
    pytest.importorskip("liger_kernel")
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText

    from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import tiny_qwen3_5_config, tiny_qwen3_5_moe_config

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5)
        config = tiny_qwen3_5_moe_config() if moe else tiny_qwen3_5_config()
        source = AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa", dtype=torch.float32)
    source.config.save_pretrained(tmp_path)
    save_file(
        {name: tensor.contiguous() for name, tensor in source.state_dict().items()}, tmp_path / "model.safetensors"
    )
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        port = handle.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(port, str(tmp_path), mode, moe), nprocs=WORLD, join=True)
