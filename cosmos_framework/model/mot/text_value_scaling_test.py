# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.state_dict_saver import save
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor
from torch.utils.checkpoint import checkpoint

from cosmos_framework.callbacks import parameter_geometry_callback as geometry
from cosmos_framework.checkpoint import dcp
from cosmos_framework.checkpoint.dcp import CheckpointLoadSource
from cosmos_framework.checkpoint.loading import _load_model
from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig
from cosmos_framework.contracts.representation import PackedSequencePort
from cosmos_framework.data.sequence_packing.common.modality import ModalityData
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence
from cosmos_framework.model.attention.flex.cudnn import FlexCudnnPlan
from cosmos_framework.model.attention.flex.torch_backend import FlexBackend
from cosmos_framework.model.mot import inference_text_kv_memory as text_kv_memory
from cosmos_framework.model.mot.attention import mot_attention as attention
from cosmos_framework.model.mot.attention import multiview_attention
from cosmos_framework.model.mot.causal import attention as causal_attention
from cosmos_framework.model.mot.causal.memory_modules import MemoryState
from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig, TextValueScale
from cosmos_framework.model.mot.sequence_pack import SequencePack
from cosmos_framework.model.mot.unified_mot import _impl_forward
from cosmos_framework.runtime.manifests.mot import (
    build_cosmos3_vfm_network,
    sequence_pack_from_packed_sequence,
)
from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer


def _pack() -> SequencePack:
    return sequence_pack_from_packed_sequence(
        torch.tensor([[2.0], [6.0]]),
        attn_modes=["causal", "full"],
        split_lens=[1, 1],
        sample_lens=[2],
        packed_und_token_indexes=torch.tensor([0]),
        packed_gen_token_indexes=torch.tensor([1]),
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["fixed", "exp", "linear"])
def test_scale_materialization_and_update(mode: str) -> None:
    with torch.device("meta"):
        scale = TextValueScale(2, [0.25, 0.5], mode)
    scale.to_empty(device="cpu")
    scale.reset_parameters()
    torch.testing.assert_close(scale(), torch.tensor([0.25, 0.5]))
    assert not scale.s0.requires_grad
    if mode == "fixed":
        assert list(scale.state_dict()) == ["s0"]
        assert not list(scale.parameters())
        return
    assert set(scale.state_dict()) == {"s0", "delta", f"mode_{mode}"}
    assert scale.delta is not None
    scale().sum().backward()
    assert scale.delta.grad is not None
    torch.testing.assert_close(scale.delta.grad, scale.s0)
    with torch.no_grad():
        scale.delta.copy_(torch.tensor([0.1, -0.2]))
    expected = torch.exp(scale.delta) if mode == "exp" else 1 + scale.delta
    torch.testing.assert_close(scale(), scale.s0 * expected)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", [None, "fixed", "exp", "linear"])
def test_text_value_parameter_geometry(monkeypatch: pytest.MonkeyPatch, mode: str | None) -> None:
    logged: list[tuple[dict[str, float], int]] = []
    monkeypatch.setattr(geometry.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(geometry.wandb, "run", object())
    monkeypatch.setattr(geometry.wandb, "log", lambda metrics, step: logged.append((metrics, step)))
    scale = TextValueScale(94, torch.linspace(0.5, 1.5, 94).roll(17).tolist(), mode) if mode else None
    if scale is not None and scale.delta is not None:
        with torch.no_grad():
            scale.delta.copy_(torch.linspace(-0.2, 0.4, 94).roll(53))
    model: Any = SimpleNamespace(net=SimpleNamespace(text_value_scale_moe_gen=scale))
    callback = geometry.ParameterGeometryCallback(every_n=500)
    monkeypatch.setattr(callback, "trainer", SimpleNamespace(), raising=False)
    for step in (499, 500):
        callback.on_training_step_end(model, {}, {}, torch.tensor(0.0), iteration=step)
    if scale is None:
        assert not logged
        return

    assert len(logged) == 1
    metrics, iteration = logged[0]
    assert iteration == 500
    expected = {"text_value_scale": scale().detach()}
    if scale.delta is not None:
        expected["text_value_delta"] = scale.delta.detach()
    assert len(metrics) == len(expected) * (94 + 3)
    for name, values in expected.items():
        prefix = f"parameter_geometry/{name}/gen"
        assert [metrics[f"{prefix}/layer_{i:03d}"] for i in range(94)] == pytest.approx(values.tolist())
        assert metrics[f"{prefix}/mean"] == pytest.approx(values.mean().item())
        assert metrics[f"{prefix}/min"] == pytest.approx(values.min().item())
        assert metrics[f"{prefix}/max"] == pytest.approx(values.max().item())


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("multiview", [True, False])
def test_generator_only_text_value_scaling(monkeypatch: pytest.MonkeyPatch, multiview: bool) -> None:
    # One text token and one generated token. Zero Q/K give equal attention to both.
    def mean_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        assert torch.count_nonzero(q) == torch.count_nonzero(k) == 0
        if kwargs.get("is_causal"):
            return v
        # Keep the separate pad segment. Multiview concatenates streams,
        # whereas two-way attention interleaves them in sample order.
        return v.reshape(1, 2, 2, 1, 1).mean(dim=1 if multiview else 2)

    monkeypatch.setattr(attention, "attention", mean_attention)
    monkeypatch.setattr(multiview_attention, "attention", mean_attention)
    monkeypatch.setattr(multiview_attention, "flex_cudnn_attention", mean_attention)

    def layer(pack: SequencePack, *args: Any, **kwargs: Any) -> tuple[SequencePack, dict[str, Any], None]:
        v = dict(pack)
        qk = dict(pack)
        for key in ("causal_seq", "full_only_seq"):
            v[key] = pack[key].unsqueeze(1)
            qk[key] = torch.zeros_like(v[key])
        if multiview:
            out = multiview_attention.multiview_attention(
                qk,
                qk,
                v,
                flex_backend=FlexBackend(name="flex_cudnn", block_size=(1, 1), kernel_options=None),
                flex_cudnn_plan=FlexCudnnPlan(handle=torch.zeros(1, dtype=torch.int64), q_seq_len=2, kv_seq_len=4),
            )
        else:
            out = attention.two_way_attention(qk, qk, v)
        return out, {}, None

    def checkpointed(*args: Any, **kwargs: Any) -> Any:
        return checkpoint(layer, *args, use_reentrant=False, **kwargs)

    trunk = SimpleNamespace(
        rotary_emb=lambda x, position_ids: (position_ids, position_ids),
        layers=[checkpointed, checkpointed],
        norm=nn.Identity(),
        norm_moe_gen=nn.Identity(),
    )
    pack = _pack()
    unscaled, _ = _impl_forward(trunk, pack, None, torch.arange(2))
    torch.testing.assert_close(unscaled["full_only_seq"], torch.tensor([[3.0], [0.0]]))
    scale = TextValueScale(2, [0.25, 0.5], "exp")
    pack["gen_text_value_scales"] = scale()
    result, _ = _impl_forward(trunk, pack, None, torch.arange(2))
    assert "gen_text_value_scales" in pack and "gen_text_value_scale" not in result
    # Layer 0 gives (2 * 0.25 + 6) / 2 = 3.25, layer 1 gives (2 * 0.5 + 3.25) / 2.
    torch.testing.assert_close(result["causal_seq"], unscaled["causal_seq"])
    torch.testing.assert_close(result["full_only_seq"], torch.tensor([[2.125], [0.0]]))
    result["full_only_seq"].sum().backward()
    assert scale.delta is not None
    assert scale.delta.grad is not None
    torch.testing.assert_close(scale.delta.grad, torch.tensor([0.125, 0.5]))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("s0", [[1.0], [0.0, 1.0], [1.0, float("nan")], [1.0, float("inf")]])
def test_invalid_text_value_calibration(s0: list[float]) -> None:
    with pytest.raises(ValueError, match="s0"):
        TextValueScale(2, s0, "linear")


@pytest.mark.L0
@pytest.mark.CPU
def test_invalid_text_value_parameterization() -> None:
    with pytest.raises(ValueError, match="Unknown text value scale parameterization"):
        TextValueScale(2, [1.0, 1.0], "quadratic")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["fixed", "exp", "linear"])
def test_inference_recovers_training_calibration(tmp_path: Path, mode: str) -> None:
    train = nn.Module()
    expected = {}
    for branch, correction in (("net", 0.1), ("net_ema", 0.05)):
        scale = TextValueScale(2, [0.25, 0.5], mode)
        if scale.delta is not None:
            nn.init.constant_(scale.delta, correction)
        expected[branch] = scale().detach().clone()
        train.add_module(branch, nn.ModuleDict({"text_value_scale_moe_gen": scale}))
    save(train.state_dict(), checkpoint_id=tmp_path)

    for ema in (False, True):
        # The experiment may have been recalibrated after this checkpoint was saved.
        infer = nn.Module()
        restored = TextValueScale(2, 1.0, mode)
        infer.net = nn.ModuleDict({"text_value_scale_moe_gen": restored})
        _load_model(infer, str(tmp_path), credential_path=None, load_ema_to_reg=ema)
        torch.testing.assert_close(restored(), expected["net_ema" if ema else "net"])


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["fixed", "exp", "linear"])
def test_scaling_donor_and_continuation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Only the original donor resets router moments. Trained gains and moments survive both resume paths."""
    monkeypatch.setattr(dcp.dist, "barrier", lambda: None)
    donor, trained = tmp_path / "donor", tmp_path / "trained"
    config = CheckpointConfig(keys_to_skip_loading=["state.net.router_moe_gen"])
    loader = dcp.DistributedCheckpointer(config, JobConfig(), skip_keys_from_checkpoint=f"{donor}/")

    def build(scaled: bool) -> tuple[Any, OptimizersContainer]:
        model: Any = nn.ModuleDict()
        for name in ("net", "net_ema"):
            branch = nn.Module()
            branch.router_moe_gen = nn.Linear(2, 1, bias=False)
            if scaled:
                branch.text_value_scale_moe_gen = TextValueScale(2, 1.0, mode)
            model[name] = branch
        model.net_ema.requires_grad_(False)
        return model, OptimizersContainer(model, "adamw", keys_to_select=["moe_gen"], lr=1e-4, fused=True)

    def snapshot(path: Path, model: nn.Module, opt: OptimizersContainer) -> None:
        save(dcp.ModelWrapper(model).state_dict(), checkpoint_id=path / "model")
        opt.state_dict()  # Materialize the optimizer template before populating the moments.
        for state in opt.optimizers[0].state.values():
            state["exp_avg"].fill_(0.5)
            state["exp_avg_sq"].fill_(0.25)
            state["step"].fill_(10)
        save(opt.state_dict(), checkpoint_id=path / "optim")

    def load(path: Path, warm: bool) -> tuple[Any, OptimizersContainer]:
        source = CheckpointLoadSource(
            path=str(path), backend_key=None, object_store=config.load_from_object_store, warm_start=warm
        )
        monkeypatch.setattr(loader, "keys_to_resume_during_load", lambda: ({"model", "optim"}, source))
        model, opt = build(True)
        loader.load(model, opt)
        return model, opt

    snapshot(donor, *build(False))
    model, opt = load(donor, True)
    assert not opt.optimizers[0].state[model.net.router_moe_gen.weight]["exp_avg"].any()
    for branch, delta in ((model.net, 0.25), (model.net_ema, 0.125)):
        scale = branch.text_value_scale_moe_gen
        torch.testing.assert_close(scale(), torch.ones(2))
        scale.s0.fill_(1.5)
        if scale.delta is not None:
            nn.init.constant_(scale.delta, delta)
    snapshot(trained, model, opt)
    for warm in (True, False):
        restored, restored_opt = load(trained, warm)
        for name in ("net", "net_ema"):
            torch.testing.assert_close(
                restored[name].text_value_scale_moe_gen(), model[name].text_value_scale_moe_gen()
            )
        for param in restored.net.parameters():
            state = restored_opt.optimizers[0].state[param]
            assert state["step"] == 10
            assert torch.all(state["exp_avg"] == 0.5) and torch.all(state["exp_avg_sq"] == 0.25)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("mode,other", [("linear", "exp"), ("exp", "linear")])
def test_scaling_inference_compatibility(tmp_path: Path, ema: bool, mode: str, other: str) -> None:
    def branch(arm: str | None) -> nn.Module:
        net = nn.Module()
        net.main = nn.Linear(1, 1)
        if arm:
            net.text_value_scale_moe_gen = TextValueScale(2, 1.0, arm)
        return net

    train = nn.ModuleDict({"net": branch(mode), "net_ema": branch(mode)})
    selected = "net_ema" if ema else "net"
    state = train.state_dict()
    prefix = f"{selected}.text_value_scale_moe_gen."
    state[prefix + "delta"].fill_(0.25)
    save(state, checkpoint_id=tmp_path / "trained")
    for target, skips in ((None, []), ("fixed", []), (other, []), (mode, [prefix + "delta"])):
        with pytest.raises(CheckpointException, match="Text value scaling"):
            _load_model(
                nn.ModuleDict({"net": branch(target)}),
                str(tmp_path / "trained"),
                None,
                keys_to_skip_loading=skips,
                load_ema_to_reg=ema,
            )

    # An untagged pre-MR checkpoint still restores the configured formula. A missing
    # delta or s0 must fail even when the other branch has all its tensors.
    del state[prefix + "mode_" + mode]
    save(state, checkpoint_id=tmp_path / "legacy")
    model = nn.ModuleDict({"net": branch(mode)})
    _load_model(model, str(tmp_path / "legacy"), None, load_ema_to_reg=ema)
    restored_scale = model["net"].text_value_scale_moe_gen
    expected_scale = train[selected].text_value_scale_moe_gen
    assert isinstance(restored_scale, TextValueScale) and isinstance(expected_scale, TextValueScale)
    torch.testing.assert_close(restored_scale(), expected_scale())
    del state[prefix + "delta"]
    save(state, checkpoint_id=tmp_path / "partial")
    with pytest.raises(CheckpointException, match="Text value scaling"):
        _load_model(model, str(tmp_path / "partial"), None, load_ema_to_reg=ema)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("scaled", [False, True])
def test_reject_unsupported_text_norm_checkpoint(tmp_path: Path, ema: bool, scaled: bool) -> None:
    branch = "net_ema" if ema else "net"
    net = nn.ModuleDict({"main": nn.Linear(1, 1)})
    if scaled:
        net["text_value_scale_moe_gen"] = TextValueScale(2, 1.0, "fixed")
    state = {f"{branch}.{key}": value for key, value in net.state_dict().items()}
    state[f"{branch}.language_model.model.layers.0.text_input_layernorm_moe_gen.weight"] = torch.ones(1)
    save(state, checkpoint_id=tmp_path)
    with pytest.raises(CheckpointException, match="Generator text RMSNorm checkpoint"):
        _load_model(nn.ModuleDict({"net": net}), str(tmp_path), None, load_ema_to_reg=ema)


@pytest.mark.L0
@pytest.mark.CPU
def test_interactive_three_way_generator_text_values(monkeypatch: pytest.MonkeyPatch) -> None:
    # One valid token per stream. Equal logits give the two generator contributions equal weight.
    def one_token(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> Any:
        assert not q.any() and not k.any()
        return (v, torch.zeros_like(v[..., 0])) if kwargs.get("return_lse") else v

    def merge(outputs: list[torch.Tensor], **kwargs: Any) -> tuple[torch.Tensor, None]:
        return torch.stack(outputs).mean(0), None

    monkeypatch.setattr(causal_attention, "attention", one_token)
    monkeypatch.setattr(causal_attention, "merge_attentions_ac_safe", merge)
    values = _pack()
    qk = dict(values)
    for key in ("causal_seq", "full_only_seq"):
        values[key] = values[key].unsqueeze(1)
        qk[key] = torch.zeros_like(values[key])
    gain = torch.tensor(2.0, requires_grad=True)
    values["gen_text_value_scale"] = gain
    mask = attention.SplitInfo([1, 1], ["causal", "full"], [2], 2, is_three_way=True)
    out, _ = causal_attention.dispatch_attention_with_memory(qk, qk, values, mask, packed_key_states_normalized=qk)
    assert out["causal_seq"][0].item() == 2.0
    assert out["full_only_seq"][0].item() == 5.0
    out["full_only_seq"].sum().backward()
    assert gain.grad is not None
    torch.testing.assert_close(gain.grad, torch.tensor(1.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_three_way_and_multi_control_generator_text_values(monkeypatch: pytest.MonkeyPatch) -> None:
    def one_token(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> Any:
        assert not q.any() and not k.any()
        if kwargs.get("return_lse"):
            return v, torch.zeros_like(v[..., 0])
        if kwargs.get("is_causal"):
            return v
        # Multi-control passes [1, S_kv, H, D]; equal zero Q/K averages V over S_kv.
        return v.mean(dim=1, keepdim=True).expand_as(q)

    def merge(outputs: list[torch.Tensor], **kwargs: Any) -> tuple[torch.Tensor, None]:
        return torch.stack(outputs).mean(0), None

    monkeypatch.setattr(attention, "attention", one_token)
    monkeypatch.setattr(attention, "merge_attentions", merge)

    # Standard three_way_attention: UND stays 2.0, GEN merges full_sa (6.0) and scaled text (2.0 * 2.0 = 4.0) -> 5.0.
    values = _pack()
    qk = dict(values)
    for key in ("causal_seq", "full_only_seq"):
        values[key] = values[key].unsqueeze(1)
        qk[key] = torch.zeros_like(values[key])
    gain = torch.tensor(2.0, requires_grad=True)
    values["gen_text_value_scale"] = gain
    out_3way = attention.three_way_attention(qk, qk, values, None, packed_key_states_normalized=qk)
    assert out_3way["causal_seq"][0].item() == 2.0
    assert out_3way["full_only_seq"][0].item() == 5.0
    out_3way["full_only_seq"].sum().backward()
    assert gain.grad is not None
    torch.testing.assert_close(gain.grad, torch.tensor(1.0))

    # Multi-control two_way_attention: 1 text token (val 2.0), 1 control token (val 4.0), 1 noisy token (val 8.0).
    mc_pack = sequence_pack_from_packed_sequence(
        torch.tensor([[2.0], [4.0], [8.0]]),
        attn_modes=["causal", "full"],
        split_lens=[1, 2],
        sample_lens=[3],
        packed_und_token_indexes=torch.tensor([0]),
        packed_gen_token_indexes=torch.tensor([1, 2]),
    )
    mc_v = dict(mc_pack)
    mc_qk = dict(mc_pack)
    for key in ("causal_seq", "full_only_seq"):
        mc_v[key] = mc_pack[key].unsqueeze(1)
        mc_qk[key] = torch.zeros_like(mc_v[key])
    mc_v["gen_text_value_scale"] = torch.tensor(3.0)
    mc_split = attention.SplitInfo([1, 2], ["causal", "full"], [3], 3)
    mc_split.control_stream_token_ranges = [(0, 1)]
    mc_split.noisy_token_range = (1, 2)
    mc_split.control_weights = [1.0]
    with torch.no_grad():
        out_mc = attention.multi_control_two_way_attention(mc_qk, mc_qk, mc_v, mc_split)
    # Reasoner text V stays unscaled (2.0). Control and noisy attend [text*3=6, ctrl=4, noisy=8] -> 6.0.
    assert out_mc["causal_seq"][0].item() == 2.0
    torch.testing.assert_close(out_mc["full_only_seq"][:2, 0], torch.tensor([6.0, 6.0]))


@pytest.mark.L0
@pytest.mark.CPU
def test_single_sample_cached_text_kv_scaling_preserves_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    heads, dim = 2, 4
    k_und, v_und = torch.randn(2, 1, 3, heads, dim)
    q, k, v = torch.randn(3, 2, heads, dim)
    cache = text_kv_memory.UndKVCache()
    cache.store(k_und, v_und)
    und_offsets = torch.tensor([0, 3], dtype=torch.int32)
    gen_offsets = torch.tensor([0, 2], dtype=torch.int32)
    state = text_kv_memory.InferenceTextKVMemoryState([cache])
    state.init(
        {"_num_full_tokens": 2, "_causal_seq_offsets": und_offsets, "_full_only_seq_offsets": gen_offsets},
        torch.device("cpu"),
    )

    def dense_sdpa(*, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **_: object) -> torch.Tensor:
        out = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        return out.transpose(1, 2)

    monkeypatch.setattr(text_kv_memory, "attention", dense_sdpa)
    values: SequencePack = {
        "causal_seq": v.new_empty(0, *v.shape[1:]),
        "full_only_seq": v,
        "sample_offsets": torch.tensor([0, 2]),
        "max_sample_len": 2,
        "max_causal_len": 0,
        "max_full_len": 2,
        "_causal_indices": torch.empty(0, dtype=torch.int64),
        "_full_indices": torch.arange(2),
        "_causal_seq_offsets": und_offsets,
        "_full_only_seq_offsets": gen_offsets,
        "is_sharded": False,
        "gen_text_value_scale": torch.tensor(1.5),
    }
    q_pack = dict(values, full_only_seq=q)
    k_pack = dict(values, full_only_seq=k)
    output, _ = text_kv_memory._attention_gen_with_cached_text(q_pack, k_pack, values, state.read_for_layer(0))

    torch.testing.assert_close(cache.get()[1], v_und)
    k_all = torch.cat([k_und[0], k]).transpose(0, 1)
    v_all = torch.cat([v_und[0] * 1.5, v]).transpose(0, 1)
    expected = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1), k_all, v_all)
    torch.testing.assert_close(output["full_only_seq"], expected.transpose(0, 1).flatten(-2, -1))


@pytest.mark.L0
@pytest.mark.CPU
def test_scaling_warm_start_read_ema_into_reg_from_unscaled_donor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct EMA->reg warm start (no net_ema on target) skips absent text scales on an unscaled donor."""
    monkeypatch.setattr(dcp.dist, "barrier", lambda: None)
    donor = tmp_path / "donor"
    donor_model = nn.ModuleDict()
    for name, fill in (("net", 2.0), ("net_ema", 3.0)):
        branch = nn.Module()
        branch.linear = nn.Linear(1, 1, bias=False)
        nn.init.constant_(branch.linear.weight, fill)
        donor_model[name] = branch
    save(dcp.ModelWrapper(donor_model).state_dict(), checkpoint_id=donor / "model")

    config = CheckpointConfig(load_ema_to_reg=True, load_training_state=False)
    loader = dcp.DistributedCheckpointer(config, JobConfig())
    source = CheckpointLoadSource(
        path=str(donor), backend_key=None, object_store=config.load_from_object_store, warm_start=True
    )
    monkeypatch.setattr(loader, "keys_to_resume_during_load", lambda: ({"model"}, source))

    target: Any = nn.ModuleDict()
    net = nn.Module()
    net.linear = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(net.linear.weight)
    net.text_value_scale_moe_gen = TextValueScale(2, [0.5, 1.5], "fixed")
    target["net"] = net

    loader.load(target)
    assert target.net.linear.weight.item() == 3.0
    torch.testing.assert_close(target.net.text_value_scale_moe_gen(), torch.tensor([0.5, 1.5]))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("load_ema_to_reg", [False, True])
def test_scaling_warm_start_ignores_unrelated_scaled_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_ema_to_reg: bool
) -> None:
    """Scale-presence preflight checks only the loaded branch(es), ignoring scaled teacher/fake-score branches."""
    monkeypatch.setattr(dcp.dist, "barrier", lambda: None)
    donor = tmp_path / "donor"
    donor_model = nn.ModuleDict()
    for name, fill, scaled in (
        ("net", 2.0, load_ema_to_reg),
        ("net_ema", 3.0, False),
        ("net_teacher", 4.0, True),
    ):
        branch: Any = nn.Module()
        branch.linear = nn.Linear(1, 1, bias=False)
        nn.init.constant_(branch.linear.weight, fill)
        if scaled:
            branch.text_value_scale_moe_gen = TextValueScale(2, [0.8, 1.2], "exp")
        donor_model[name] = branch
    save(dcp.ModelWrapper(donor_model).state_dict(), checkpoint_id=donor / "model")

    config = CheckpointConfig(load_ema_to_reg=load_ema_to_reg, load_training_state=False)
    loader = dcp.DistributedCheckpointer(config, JobConfig())
    source = CheckpointLoadSource(
        path=str(donor), backend_key=None, object_store=config.load_from_object_store, warm_start=True
    )
    monkeypatch.setattr(loader, "keys_to_resume_during_load", lambda: ({"model"}, source))

    target: Any = nn.ModuleDict()
    net: Any = nn.Module()
    net.linear = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(net.linear.weight)
    net.text_value_scale_moe_gen = TextValueScale(2, [0.5, 1.5], "fixed")
    target["net"] = net

    loader.load(target)
    assert target.net.linear.weight.item() == (3.0 if load_ema_to_reg else 2.0)
    torch.testing.assert_close(target.net.text_value_scale_moe_gen(), torch.tensor([0.5, 1.5]))

    # A scaled selected branch with a mismatched parameterization must still fail rather than auto-skip.
    mismatched_donor = tmp_path / "mismatched"
    selected_branch: Any = donor_model["net_ema" if load_ema_to_reg else "net"]
    selected_branch.text_value_scale_moe_gen = TextValueScale(2, [0.8, 1.2], "exp")
    save(dcp.ModelWrapper(donor_model).state_dict(), checkpoint_id=mismatched_donor / "model")
    mismatched_source = CheckpointLoadSource(
        path=str(mismatched_donor), backend_key=None, object_store=config.load_from_object_store, warm_start=True
    )
    monkeypatch.setattr(loader, "keys_to_resume_during_load", lambda: ({"model"}, mismatched_source))
    with pytest.raises((ValueError, CheckpointException), match="Text value scaling checkpoint mismatch"):
        loader.load(target)


@pytest.mark.L0
@pytest.mark.CPU
def test_scaling_warm_start_read_ema_into_reg_legacy_learned_mode_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct EMA->reg warm start accepts legacy learned scales without mode_*, while keeping s0/delta checks strict."""
    monkeypatch.setattr(dcp.dist, "barrier", lambda: None)
    donor_model = nn.ModuleDict()
    for name, fill in (("net", 2.0), ("net_ema", 3.0)):
        branch: Any = nn.Module()
        branch.linear = nn.Linear(1, 1, bias=False)
        nn.init.constant_(branch.linear.weight, fill)
        scale = TextValueScale(2, [0.5, 1.5], "exp")
        assert scale.delta is not None
        with torch.no_grad():
            scale.delta.copy_(torch.tensor([0.2, -0.1]))
        branch.text_value_scale_moe_gen = scale
        donor_model[name] = branch

    def make_target() -> Any:
        target: Any = nn.ModuleDict()
        net: Any = nn.Module()
        net.linear = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(net.linear.weight)
        net.text_value_scale_moe_gen = TextValueScale(2, [0.5, 1.5], "exp")
        target["net"] = net
        return target

    def load_from(ckpt_dir: Path) -> Any:
        config = CheckpointConfig(load_ema_to_reg=True, load_training_state=False)
        loader = dcp.DistributedCheckpointer(config, JobConfig())
        source = CheckpointLoadSource(
            path=str(ckpt_dir), backend_key=None, object_store=config.load_from_object_store, warm_start=True
        )
        monkeypatch.setattr(loader, "keys_to_resume_during_load", lambda: ({"model"}, source))
        target = make_target()
        loader.load(target)
        return target

    base_state = dcp.ModelWrapper(donor_model).state_dict()
    legacy_state = {k: v for k, v in base_state.items() if k != "net_ema.text_value_scale_moe_gen.mode_exp"}
    legacy_dir = tmp_path / "legacy"
    save(legacy_state, checkpoint_id=legacy_dir / "model")

    restored = load_from(legacy_dir)
    assert restored.net.linear.weight.item() == 3.0
    expected_scale = torch.tensor([0.5, 1.5]) * torch.exp(torch.tensor([0.2, -0.1]))
    torch.testing.assert_close(restored.net.text_value_scale_moe_gen(), expected_scale)
    assert torch.equal(restored.net.text_value_scale_moe_gen.get_buffer("mode_exp"), torch.zeros(1, dtype=torch.uint8))

    # Missing s0 or delta on a legacy checkpoint, or a mismatched mode tag, must still fail strictly.
    for case_name, dropped_key in (
        ("missing_s0", "net_ema.text_value_scale_moe_gen.s0"),
        ("missing_delta", "net_ema.text_value_scale_moe_gen.delta"),
    ):
        broken_dir = tmp_path / case_name
        save({k: v for k, v in legacy_state.items() if k != dropped_key}, checkpoint_id=broken_dir / "model")
        with pytest.raises(ValueError, match="has no EMA source"):
            load_from(broken_dir)

    wrong_mode_state = dict(legacy_state)
    wrong_mode_state["net_ema.text_value_scale_moe_gen.mode_linear"] = torch.zeros(1, dtype=torch.uint8)
    wrong_mode_dir = tmp_path / "wrong_mode"
    save(wrong_mode_state, checkpoint_id=wrong_mode_dir / "model")
    with pytest.raises(ValueError, match="has no EMA source"):
        load_from(wrong_mode_dir)


@pytest.mark.L0
@pytest.mark.CPU
def test_network_text_value_scaling_init_and_memory_guard() -> None:
    """Cosmos3VFMNetwork resets TextValueScale in init_weights, emits scales, and rejects unsupported MemoryState."""
    captured: list[SequencePack] = []

    class _StubLanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=16,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                num_hidden_layers=2,
            )
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(8, 16)

        def init_weights(self, buffer_device: torch.device | None = None) -> None:
            pass

        def forward(self, input_pack: SequencePack, **kwargs: Any) -> tuple[SequencePack, dict[str, Any]]:
            captured.append(input_pack)
            return input_pack, {}

    class _UnsupportedMemory(MemoryState):
        def init(self, hidden_states: dict[str, Any], device: torch.device) -> None:
            pass

        def read_for_layer(self, layer_idx: int) -> Any:
            return None

        def write_for_layer(self, layer_idx: int, kv_to_store: Any) -> None:
            pass

        def is_gen_only(self) -> bool:
            return False

        def requires_natten_metadata(self) -> bool:
            return False

    with torch.device("meta"):
        lm = _StubLanguageModel()
        cfg = Cosmos3VFMNetworkConfig(
            vlm_config=lm.config,
            vision_gen=False,
            action_gen=False,
            sound_gen=False,
            text_value_scaling={"s0": [0.4, 0.8], "parameterization": "exp"},
        )
        net = build_cosmos3_vfm_network(lm, cfg)
    net.to_empty(device="cpu")
    net.init_weights(buffer_device=torch.device("cpu"))
    assert net.text_value_scale_moe_gen is not None
    torch.testing.assert_close(net.text_value_scale_moe_gen(), torch.tensor([0.4, 0.8]))
    assert torch.equal(net.text_value_scale_moe_gen.get_buffer("mode_exp"), torch.zeros(1, dtype=torch.uint8))

    packed_seq = PackedSequence(
        sequence_length=2,
        sample_lens=[2],
        split_lens=[1, 1],
        attn_modes=["causal", "full"],
        position_ids=torch.arange(2),
        text_ids=torch.tensor([1]),
        text_indexes=torch.tensor([0]),
        vision=ModalityData(token_shapes=[(1, 1, 1)], sequence_indexes=torch.tensor([1])),
    )

    packed_port = cast(PackedSequencePort, packed_seq)
    net.forward(packed_port, memory=None)
    torch.testing.assert_close(captured[-1]["gen_text_value_scales"], torch.tensor([0.4, 0.8]))

    kv_memory = text_kv_memory.InferenceTextKVMemoryState(text_kv_memory.make_inference_text_kv_cache(2))
    net.forward(packed_port, memory=kv_memory)
    torch.testing.assert_close(captured[-1]["gen_text_value_scales"], torch.tensor([0.4, 0.8]))

    with pytest.raises(ValueError, match="joint attention and inference text K/V reuse only"):
        net.forward(packed_port, memory=_UnsupportedMemory())


@pytest.mark.L0
@pytest.mark.CPU
def test_compute_text_value_metrics_materializes_dtensor_delta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scale = TextValueScale(4, [0.5, 0.75, 1.0, 1.25], "exp")
    assert scale.delta is not None
    expected_delta = torch.tensor([-0.2, 0.0, 0.15, 0.3], dtype=torch.float32)
    with torch.no_grad():
        scale.delta.copy_(expected_delta)
    expected_scale = scale.s0 * torch.exp(expected_delta)

    vfm = nn.Module()
    vfm.text_value_scale_moe_gen = scale

    full_tensor_calls = 0
    orig_full_tensor = DTensor.full_tensor

    def _recording_full_tensor(self: DTensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal full_tensor_calls
        full_tensor_calls += 1
        return orig_full_tensor(self, *args, **kwargs)

    monkeypatch.setattr(DTensor, "full_tensor", _recording_full_tensor)

    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        scale.delta = nn.Parameter(distribute_tensor(scale.delta.detach(), mesh, [Replicate()]))
        assert isinstance(scale.delta, DTensor)

        metrics = geometry.compute_text_value_metrics(vfm)
        assert full_tensor_calls == 1
        assert set(metrics) == {"text_value_scale", "text_value_delta"}
        assert not isinstance(metrics["text_value_delta"], DTensor)
        assert not isinstance(metrics["text_value_scale"], DTensor)
        torch.testing.assert_close(metrics["text_value_delta"], expected_delta)
        torch.testing.assert_close(metrics["text_value_scale"], expected_scale)
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_safetensors_load_vfm_model_validates_text_value_scaling(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from cosmos_framework.checkpoint.formats.huggingface import load_vfm_model

    def _make_vfm(parameterization: str | None) -> nn.Module:
        mod = nn.Module()
        mod.main = nn.Linear(2, 2)
        if parameterization is not None:
            mod.text_value_scale_moe_gen = TextValueScale(2, [0.5, 1.0], parameterization)
        return mod

    # Export an exp-scaled safetensors checkpoint (with non-zero learned delta).
    src_exp = _make_vfm("exp")
    assert isinstance(src_exp.text_value_scale_moe_gen, TextValueScale)
    assert src_exp.text_value_scale_moe_gen.delta is not None
    with torch.no_grad():
        src_exp.text_value_scale_moe_gen.delta.fill_(0.25)
    exp_dir = tmp_path / "exp_ckpt"
    exp_dir.mkdir()
    save_file(src_exp.state_dict(), str(exp_dir / "model.safetensors"))

    # Matching parameterization loads cleanly and restores delta.
    dst_exp = _make_vfm("exp")
    load_vfm_model(dst_exp, str(exp_dir), credential_path=None, parallel_dims=None)
    assert isinstance(dst_exp.text_value_scale_moe_gen, TextValueScale)
    torch.testing.assert_close(dst_exp.text_value_scale_moe_gen(), src_exp.text_value_scale_moe_gen())

    # Compile and activation-checkpoint wrappers may precede the outer model.net prefix on just the gains.
    wrapped_dir = tmp_path / "wrapped"
    wrapped_dir.mkdir()
    wrapped_state = {
        ("_orig_mod._checkpoint_wrapped_module." if "text_value_scale_moe_gen." in key else "")
        + "model.net."
        + key: value
        for key, value in src_exp.state_dict().items()
    }
    save_file(wrapped_state, str(wrapped_dir / "model.safetensors"))
    wrapped = _make_vfm("exp")
    loaded = load_vfm_model(wrapped, str(wrapped_dir), credential_path=None, parallel_dims=None)
    assert loaded == set(src_exp.state_dict())
    torch.testing.assert_close(wrapped.state_dict(), src_exp.state_dict())

    # Loading exp checkpoint into linear, fixed, or unscaled model must fail instead of silently changing scales.
    for target_param in ("linear", "fixed", None):
        with pytest.raises(ValueError, match="Text value scaling checkpoint mismatch"):
            load_vfm_model(_make_vfm(target_param), str(exp_dir), credential_path=None, parallel_dims=None)

    # Legacy untagged learned checkpoint (no mode_* buffer) still loads into matching learned model.
    legacy_state = {k: v for k, v in src_exp.state_dict().items() if not k.endswith(".mode_exp")}
    legacy_dir = tmp_path / "legacy_ckpt"
    legacy_dir.mkdir()
    save_file(legacy_state, str(legacy_dir / "model.safetensors"))
    dst_legacy = _make_vfm("exp")
    load_vfm_model(dst_legacy, str(legacy_dir), credential_path=None, parallel_dims=None)
    assert isinstance(dst_legacy.text_value_scale_moe_gen, TextValueScale)
    torch.testing.assert_close(dst_legacy.text_value_scale_moe_gen(), src_exp.text_value_scale_moe_gen())

    # Unscaled checkpoint into scaled model fails unless explicitly skipped via skip_patterns.
    unscaled_dir = tmp_path / "unscaled_ckpt"
    unscaled_dir.mkdir()
    save_file(_make_vfm(None).state_dict(), str(unscaled_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="Text value scaling checkpoint mismatch"):
        load_vfm_model(_make_vfm("exp"), str(unscaled_dir), credential_path=None, parallel_dims=None)
    load_vfm_model(
        _make_vfm("exp"),
        str(unscaled_dir),
        credential_path=None,
        parallel_dims=None,
        skip_patterns=[r"text_value_scale_moe_gen\..*"],
    )

    # Legacy RMSNorm safetensors checkpoint is rejected (both nested and root-level after model.net. strip).
    for rmsnorm_key in (
        "language_model.model.layers.0.text_input_layernorm_moe_gen.weight",
        "model.net.generator_text_rmsnorm_initial",
    ):
        rmsnorm_dir = tmp_path / f"rmsnorm_{rmsnorm_key.rsplit('.', 1)[-1]}"
        rmsnorm_dir.mkdir()
        rmsnorm_state = _make_vfm(None).state_dict()
        rmsnorm_state[rmsnorm_key] = torch.ones(2)
        save_file(rmsnorm_state, str(rmsnorm_dir / "model.safetensors"))
        with pytest.raises(ValueError, match="Generator text RMSNorm checkpoint"):
            load_vfm_model(_make_vfm(None), str(rmsnorm_dir), credential_path=None, parallel_dims=None)

    # Wrapper-prefixed EMA and sibling-branch superset keys do not cause false scale mismatches.
    superset_dir = tmp_path / "superset_ckpt"
    superset_dir.mkdir()
    superset_state = {f"model.net.{k}": v for k, v in _make_vfm(None).state_dict().items()}
    superset_state["_orig_mod.net_ema.text_value_scale_moe_gen.s0"] = torch.ones(2)
    superset_state["model.net_teacher.text_value_scale_moe_gen.s0"] = torch.ones(2)
    save_file(superset_state, str(superset_dir / "model.safetensors"))
    load_vfm_model(_make_vfm(None), str(superset_dir), credential_path=None, parallel_dims=None)
