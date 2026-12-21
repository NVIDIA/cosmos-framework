# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""`build_optimizer(name="fusedadam")` (fp32 master + fp32 moments) — the bf16-update-underflow regression.

Root cause this guards (wallace 8B DPO repro, 2026-07-06): plain `torch.optim.AdamW`
on a bf16 net keeps bf16 moments and applies bf16 updates; at posttrain lr the relative
update (lr/|w| ~ 2.5e-4) is below bf16 resolution (2^-8 ~ 3.9e-3), so params never move.
The framework's Transformer Engine `FusedAdam` accumulates in fp32 masters and must keep learning.
It also reads the checkpoints of the apex wrapper posttrain carried before it (same state layout)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cosmos_framework.posttrain.config.build import build_optimizer
from cosmos_framework.posttrain.config.rl import OptimizerConfig


@pytest.mark.L0
@pytest.mark.CPU
def test_unknown_optimizer_name_fails_loud():
    net = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError, match="adamw.*fusedadam|fusedadam.*adamw"):
        build_optimizer(net, OptimizerConfig(name="sgd", train_keys=[]))


@pytest.mark.L0
@pytest.mark.GPU
def test_bf16_underflow_adamw_vs_fusedadam():
    """Constant grad, lr far below bf16 resolution of the param: AdamW-bf16 must stall
    (that IS the bug), FusedAdam must keep moving via its fp32 master accumulation."""
    pytest.importorskip("transformer_engine")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    lr, steps = 5e-6, 100

    def run(opt_name: str) -> tuple[float, float]:
        p = torch.nn.Parameter(torch.full((256,), 0.02, dtype=torch.bfloat16, device="cuda"))
        start = float(p.detach().float().mean())  # bf16-rounded 0.02, the true anchor
        opt = build_optimizer(
            torch.nn.ParameterList([p]),
            OptimizerConfig(name=opt_name, lr=lr, weight_decay=0.0, betas=[0.9, 0.99], train_keys=[]),
        )
        for _ in range(steps):
            p.grad = torch.ones_like(p)
            opt.step()
            opt.zero_grad()
        return start, float(p.detach().float().mean())

    adamw_start, adamw_end = run("adamw")
    fused_start, fused_end = run("fusedadam")
    # AdamW-bf16: every update rounds away — the param is bit-identical to its start.
    assert adamw_end == pytest.approx(adamw_start, abs=1e-9), "bf16 AdamW unexpectedly moved (env change?)"
    # FusedAdam: ~lr per step accumulated in fp32 → clearly visible drop after `steps`.
    assert fused_start - fused_end > lr * steps * 0.5, f"FusedAdam barely moved: {fused_start} -> {fused_end}"


@pytest.mark.L0
@pytest.mark.GPU
def test_fusedadam_state_is_fp32_and_checkpoint_shaped():
    """Moments must be fp32 tensors shaped like the param (DCP-friendly), and the
    state_dict round-trip must preserve them."""
    pytest.importorskip("transformer_engine")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    p = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16, device="cuda"))
    opt = build_optimizer(
        torch.nn.ParameterList([p]),
        OptimizerConfig(name="fusedadam", lr=1e-4, train_keys=[]),
    )
    p.grad = torch.randn_like(p)
    opt.step()
    st = opt.state[p]
    assert st["exp_avg"].dtype == torch.float32 and st["exp_avg"].shape == p.shape
    assert st["exp_avg_sq"].dtype == torch.float32

    sd = opt.state_dict()
    opt2 = build_optimizer(
        torch.nn.ParameterList([p]),
        OptimizerConfig(name="fusedadam", lr=1e-4, train_keys=[]),
    )
    opt2.load_state_dict(sd)
    st2 = opt2.state[p]
    assert torch.equal(st2["exp_avg"], st["exp_avg"])
    # Masters rebuild lazily after load (reference semantics) — next step must not crash.
    p.grad = torch.randn_like(p)
    opt2.step()


def _apex_wrapper_state(params: list[torch.nn.Parameter], lr: float) -> dict:
    """An optimizer state as posttrain's retired apex `FusedAdam` wrote it with `checkpoint_master_weights=True`
    after one update: fp32 moments and the fp32 master per parameter under the same keys the framework's
    implementation uses, one shared int32 step tensor and a tensor learning rate on the group."""
    from cosmos_framework.trainer.optimization.fused_adam import MASTER_KEY

    return {
        "state": {
            index: {
                "exp_avg": torch.full_like(param, 0.1 * (index + 1), dtype=torch.float32),
                "exp_avg_sq": torch.full_like(param, 0.01, dtype=torch.float32),
                MASTER_KEY: param.detach().float() + 1e-3,  # a master the bf16 parameter cannot show
            }
            for index, param in enumerate(params)
        },
        "param_groups": [
            {
                "lr": torch.tensor(lr, dtype=torch.float32),
                "bias_correction": True,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "weight_decay": 0.0,
                "step": torch.tensor([1], dtype=torch.int32),
                "params": list(range(len(params))),
            }
        ],
    }


@pytest.mark.L0
@pytest.mark.GPU
def test_a_checkpoint_of_the_retired_apex_wrapper_resumes_into_the_te_implementation() -> None:
    """The apex wrapper is gone; its checkpoints are not. `fusedadam` with `checkpoint_master_weights` must take
    the saved masters and moments as they are (no rebuild, no warning) and continue with a plain Adam step from
    them: the masters move, the bf16 parameters follow, exactly as an fp32 AdamW on the same state would."""
    pytest.importorskip("transformer_engine")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from cosmos_framework.trainer.optimization.fused_adam import MASTER_KEY

    lr = 0.1
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(64, dtype=torch.bfloat16, device="cuda")) for _ in range(2)]  # [64] each
    checkpoint = _apex_wrapper_state(params, lr)
    expected = [torch.nn.Parameter(checkpoint["state"][i][MASTER_KEY].clone()) for i in range(2)]  # [64] each
    reference = torch.optim.AdamW(
        expected, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False, capturable=False
    )
    for index, param in enumerate(expected):
        reference.state[param] = {
            "step": torch.tensor(float(checkpoint["param_groups"][0]["step"]), device="cpu"),
            "exp_avg": checkpoint["state"][index]["exp_avg"].clone(),
            "exp_avg_sq": checkpoint["state"][index]["exp_avg_sq"].clone(),
        }

    optimizer = build_optimizer(
        torch.nn.ParameterList(params),
        OptimizerConfig(name="fusedadam", lr=lr, train_keys=[], checkpoint_master_weights=True),
    )
    optimizer.load_state_dict(checkpoint)
    for index, param in enumerate(params):
        assert torch.equal(optimizer.state[param][MASTER_KEY], checkpoint["state"][index][MASTER_KEY])
        assert optimizer.state[param]["exp_avg"].dtype == torch.float32
    for param in (*params, *expected):
        param.grad = torch.ones_like(param)
    optimizer.step()
    reference.step()
    torch.cuda.synchronize()

    for param, target in zip(params, expected, strict=True):
        # The TE kernel and torch's fp32 AdamW agree to fp32 rounding (a few 1e-7 absolute on O(1) masters); the bf16
        # parameter is exactly the master's rounded view.
        master = optimizer.state[param][MASTER_KEY]  # [64]
        torch.testing.assert_close(master, target.detach(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(param, master.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(
            optimizer.state[param]["exp_avg"], reference.state[target]["exp_avg"], rtol=1e-5, atol=1e-6
        )
