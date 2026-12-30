# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""posttrain's apex `FusedAdam` wrapper (fp32 master + fp32 moments), the deprecated `impl="apex"` route kept for
existing jobs — the bf16-update-underflow regression and its state layout.

Root cause this guards (wallace 8B DPO repro, 2026-07-06): plain `torch.optim.AdamW`
on a bf16 net keeps bf16 moments and applies bf16 updates; at posttrain lr the relative
update (lr/|w| ~ 2.5e-4) is below bf16 resolution (2^-8 ~ 3.9e-3), so params never move.
`utils/fused_adam.FusedAdam` accumulates in fp32 masters and must keep learning. The default
route (the framework's Transformer Engine FusedAdam) is covered by `test_config_build_fusedadam.py`."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cosmos_framework.posttrain.config.build import build_optimizer
from cosmos_framework.posttrain.config.rl import OptimizerConfig


@pytest.mark.L0
@pytest.mark.GPU
def test_bf16_underflow_adamw_vs_fusedadam():
    """Constant grad, lr far below bf16 resolution of the param: AdamW-bf16 must stall
    (that IS the bug), FusedAdam must keep moving via its fp32 master accumulation."""
    pytest.importorskip("apex")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    lr, steps = 5e-6, 100

    def run(opt_name: str) -> tuple[float, float]:
        p = torch.nn.Parameter(torch.full((256,), 0.02, dtype=torch.bfloat16, device="cuda"))
        start = float(p.detach().float().mean())  # bf16-rounded 0.02, the true anchor
        impl = "apex" if opt_name == "fusedadam" else ""
        opt = build_optimizer(
            torch.nn.ParameterList([p]),
            OptimizerConfig(name=opt_name, impl=impl, lr=lr, weight_decay=0.0, betas=[0.9, 0.99], train_keys=[]),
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
    pytest.importorskip("apex")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    p = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16, device="cuda"))
    opt = build_optimizer(
        torch.nn.ParameterList([p]),
        OptimizerConfig(name="fusedadam", impl="apex", lr=1e-4, train_keys=[]),
    )
    p.grad = torch.randn_like(p)
    opt.step()
    st = opt.state[p]
    assert st["exp_avg"].dtype == torch.float32 and st["exp_avg"].shape == p.shape
    assert st["exp_avg_sq"].dtype == torch.float32

    sd = opt.state_dict()
    opt2 = build_optimizer(
        torch.nn.ParameterList([p]),
        OptimizerConfig(name="fusedadam", impl="apex", lr=1e-4, train_keys=[]),
    )
    opt2.load_state_dict(sd)
    st2 = opt2.state[p]
    assert torch.equal(st2["exp_avg"], st["exp_avg"])
    # Masters rebuild lazily after load (reference semantics) — next step must not crash.
    p.grad = torch.randn_like(p)
    opt2.step()


def _te_shaped_state(params: list[torch.nn.Parameter], lr: float, source: str) -> dict:
    """An optimizer state as the framework's TE FusedAdam (`checkpoint_master_weights=True`) writes it after one update
    in which only the first parameter received a gradient: every parameter has its fp32 master (materialized up
    front), only the updated one has moments. `source="te"` runs the real implementation, `"shaped"` builds the same
    layout by hand so the contract is checked where Transformer Engine is not installed."""
    from cosmos_framework.posttrain.utils.fused_adam import MASTER_KEY

    if source == "te":
        pytest.importorskip("transformer_engine")
        from cosmos_framework.trainer.optimization.fused_adam import FusedAdam as TEFusedAdam

        te = TEFusedAdam(params, lr=lr, master_weights=True, masters_in_state=True)
        te.ensure_master_weights()
        params[0].grad = torch.ones_like(params[0])
        te.step()
        params[0].grad = None
        state = te.state_dict()
        assert MASTER_KEY in state["state"][1] and "exp_avg" not in state["state"][1], "TE's layout changed"
        return state
    used, unused = params
    return {
        "state": {
            0: {
                "exp_avg": torch.full_like(used, 0.1, dtype=torch.float32),
                "exp_avg_sq": torch.full_like(used, 0.01, dtype=torch.float32),
                MASTER_KEY: used.detach().float(),
            },
            1: {MASTER_KEY: unused.detach().float() + 1e-3},  # a master the bf16 parameter cannot show
        },
        "param_groups": [
            {
                "lr": torch.tensor(lr, dtype=torch.float32),
                "bias_correction": True,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "weight_decay": 0.0,
                "step": torch.tensor([1], dtype=torch.int32),
                "params": [0, 1],
            }
        ],
    }


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.parametrize("source", ["te", "shaped"])
def test_an_apex_update_activates_a_parameter_the_te_checkpoint_left_without_moments(source: str) -> None:
    """TE -> apex restore, then the first gradient on a parameter the TE run never updated: apex must start that
    parameter's moments while keeping the restored master (state non-empty is not state complete), and the update
    must come out as a fresh Adam step from the master, not a KeyError or a rebuilt master."""
    pytest.importorskip("apex")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from cosmos_framework.posttrain.utils.fused_adam import MASTER_KEY, FusedAdam

    lr = 0.1
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(64, dtype=torch.bfloat16, device="cuda")) for _ in range(2)]  # [64] each
    checkpoint = _te_shaped_state(params, lr, source)
    restored_master = checkpoint["state"][1][MASTER_KEY].clone()  # [64]
    used_exp_avg = checkpoint["state"][0]["exp_avg"].clone()  # [64]

    apex = FusedAdam(params, lr=lr, masters_in_state=True)
    apex.load_state_dict(checkpoint)
    assert torch.equal(apex.state[params[1]][MASTER_KEY], restored_master.to(params[1].device))
    assert "exp_avg" not in apex.state[params[1]]

    # The reference: plain fp32 Adam from the restored master with zero moments and the group's step count.
    expected = torch.nn.Parameter(restored_master.clone())
    reference = torch.optim.AdamW(
        [expected], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False, capturable=False
    )
    reference.state[expected] = {
        "step": torch.tensor(float(checkpoint["param_groups"][0]["step"]), device="cpu"),
        "exp_avg": torch.zeros_like(expected),
        "exp_avg_sq": torch.zeros_like(expected),
    }
    for p in params:
        p.grad = torch.ones_like(p)
    expected.grad = torch.ones_like(expected)
    apex.step()
    reference.step()
    torch.cuda.synchronize()

    state = apex.state[params[1]]
    assert state["exp_avg"].dtype == torch.float32 and state["exp_avg"].shape == params[1].shape
    torch.testing.assert_close(state[MASTER_KEY], expected.detach(), rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(params[1], expected.detach().bfloat16(), rtol=0, atol=0)
    # The parameter the TE run did update keeps its restored moments (continued, not restarted).
    torch.testing.assert_close(
        apex.state[params[0]]["exp_avg"], 0.9 * used_exp_avg + 0.1 * torch.ones_like(used_exp_avg), rtol=1e-6, atol=1e-8
    )


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.parametrize("masters_in_state", [False, True])
def test_fusedadam_empty_shard_at_apex_metadata_boundary(masters_in_state: bool) -> None:
    """An empty 30th entry must not corrupt the following nonempty updates."""
    pytest.importorskip("apex")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from cosmos_framework.posttrain.utils.fused_adam import MASTER_KEY, FusedAdam

    params = [
        torch.nn.Parameter(torch.ones(0 if index == 29 else 256, dtype=torch.bfloat16, device="cuda"))  # [N]
        for index in range(31)
    ]
    references = [torch.nn.Parameter(param.detach().float().clone()) for param in params]  # each [N]
    optimizer = FusedAdam(params, lr=0.1, masters_in_state=masters_in_state)
    reference = torch.optim.AdamW(references, lr=0.1, weight_decay=0.0, foreach=False)
    for param, expected in zip(params, references, strict=True):
        param.grad = torch.ones_like(param)  # [N]
        expected.grad = torch.ones_like(expected)  # [N]
    optimizer.step()
    reference.step()
    torch.cuda.synchronize()

    for index, (param, expected) in enumerate(zip(params, references, strict=True)):
        torch.testing.assert_close(param, expected.bfloat16(), rtol=0, atol=0)
        state = optimizer.state[param]
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(state[key], reference.state[expected][key], rtol=2e-5, atol=1e-8)
        master = state[MASTER_KEY] if masters_in_state else optimizer.param_groups_master[0]["params"][index]  # [N]
        torch.testing.assert_close(master, expected, rtol=1e-6, atol=1e-8)
