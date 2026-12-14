# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU recipe and serialization contracts; no checkpoint download or GPU needed."""

import json

import pytest
import torch

from cosmos_framework.quantization import _NVFP4Recipe, checkpoint_io, export, model_utils, nvfp4, nvfp4_recipe


def name(index, projection="self_attn.q_proj_moe_gen"):
    return f"net.language_model.model.layers.{index}.{projection}"


@pytest.mark.parametrize("depth,tail", [(36, 6), (64, 0), (36, 0), (36, 36)])
def test_tail_and_reasoner_are_independent(depth, tail):
    for index in range(depth):
        expected = "FP8" if index >= depth - tail else "NVFP4"
        for projection in (
            "self_attn.q_proj_moe_gen",
            "self_attn.k_proj_moe_gen",
            "self_attn.v_proj_moe_gen",
            "self_attn.o_proj_moe_gen",
            "mlp_moe_gen.gate_proj",
            "mlp_moe_gen.up_proj",
            "mlp_moe_gen.down_proj",
        ):
            for reasoner in (True, False):
                assert nvfp4_recipe.module_precision(name(index, projection), depth, tail, reasoner) == expected
        assert nvfp4_recipe.module_precision(name(index, "mlp.up_proj"), depth, tail, True) == "FP8"
        assert nvfp4_recipe.module_precision(name(index, "mlp.up_proj"), depth, tail, False) == "BF16"
    for excluded in ("net.vae2llm", "net.language_model.visual.proj", name(0, "self_attn.q_norm_moe_gen")):
        assert nvfp4_recipe.module_precision(excluded, depth, tail, True) == "BF16"


@pytest.mark.parametrize("tail", [-1, 37, True, 1.5])
def test_invalid_tail(tail):
    with pytest.raises(ValueError):
        nvfp4_recipe.validate_recipe("nvfp4", tail, 3, 36)


def test_recipe_rejects_fp8_tail_on_fp8_and_invalid_steps():
    with pytest.raises(ValueError):
        nvfp4_recipe.validate_recipe("fp8", 6, 3)
    with pytest.raises(ValueError):
        nvfp4_recipe.validate_recipe("nvfp4", 6, -1)
    nvfp4_recipe.validate_recipe("nvfp4", 6, 0, 36)


@pytest.mark.parametrize(
    "source,target",
    [
        ("layers.35.self_attn.add_q_proj", "gen_layers.35.cross_attention.to_q"),
        ("layers.35.self_attn.to_add_out", "gen_layers.35.cross_attention.to_out"),
        ("layers.35.mlp_moe_gen.down_proj", "gen_layers.35.mlp.down_proj"),
        ("layers.0.self_attn.to_q", "language_model.layers.0.self_attn.to_q"),
        ("layers.0.mlp.up_proj", "language_model.layers.0.mlp.up_proj"),
    ],
)
def test_runtime_keys(source, target):
    assert nvfp4_recipe.runtime_module_name(source) == target


def test_overlay_keeps_packed_weights_scales_and_dense_components():
    nv = "layers.0.self_attn.add_q_proj"
    fp = "layers.1.self_attn.add_q_proj"
    dense = torch.ones(16, 32, dtype=torch.bfloat16)
    bf16 = {nv + ".weight": dense, fp + ".weight": dense, "proj_out.weight": dense}
    quantized = {
        nv + ".weight": torch.zeros(16, 16, dtype=torch.uint8),
        nv + ".weight_scale": torch.ones(16, 2, dtype=torch.float8_e4m3fn),
        nv + ".weight_scale_2": torch.tensor(0.5),
        nv + ".input_scale": torch.tensor(0.25),
        fp + ".weight": torch.zeros(16, 32, dtype=torch.float8_e4m3fn),
        fp + ".weight_scale": torch.tensor(0.5),
        fp + ".input_scale": torch.tensor(0.25),
    }
    merged, layers = nvfp4.overlay_nvfp4_weights(bf16, quantized)
    assert merged["proj_out.weight"] is dense
    assert all(merged[key] is value for key, value in quantized.items())
    assert layers["gen_layers.0.cross_attention.to_q"] == {"quant_algo": "NVFP4", "group_size": 16}
    assert layers["gen_layers.1.cross_attention.to_q"] == {"quant_algo": "FP8"}
    del quantized[nv + ".weight_scale_2"]
    with pytest.raises(ValueError, match="weight_scale_2"):
        nvfp4.overlay_nvfp4_weights(bf16, quantized)


def test_overlay_rejects_unpacked_uint8():
    key = "layers.0.self_attn.add_q_proj.weight"
    with pytest.raises(ValueError, match="shape"):
        nvfp4.overlay_nvfp4_weights(
            {key: torch.ones(16, 32, dtype=torch.bfloat16)},
            {key: torch.ones(16, 32, dtype=torch.uint8)},
        )


class TinyDecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        for suffix in ("", "_moe_gen"):
            for projection in ("q_proj", "k_proj", "v_proj"):
                setattr(self.self_attn, projection + suffix, torch.nn.Linear(32, 32, bias=False))
            mlp = torch.nn.Module()
            mlp.gate_proj = torch.nn.Linear(32, 32, bias=False)
            mlp.up_proj = torch.nn.Linear(32, 32, bias=False)
            setattr(self, "mlp" + suffix, mlp)

    def forward(self, x):
        outputs = []
        for suffix in ("", "_moe_gen"):
            attention = sum(getattr(self.self_attn, key + suffix)(x) for key in ("q_proj", "k_proj", "v_proj"))
            mlp = getattr(self, "mlp" + suffix)
            outputs.append(mlp.gate_proj(attention) * mlp.up_proj(attention))
        return sum(outputs)


def test_modelopt_calibrates_and_exports_mixed_checkpoint(tmp_path, monkeypatch):
    from modelopt.torch.quantization.qtensor import nvfp4_tensor

    # ModelOpt 0.44 probes CUDA device 0 before checking input.is_cuda.
    # Select its PyTorch packer on this CPU-only runner.
    monkeypatch.setattr(nvfp4_tensor, "fp4_compatible", lambda: False)
    model = torch.nn.Module()
    model.net = torch.nn.Module()
    model.net.language_model = torch.nn.Module()
    model.net.language_model.model = torch.nn.Module()
    layers = torch.nn.Sequential(TinyDecoderLayer(), TinyDecoderLayer()).bfloat16()
    model.net.language_model.model.layers = layers
    model.net.vae2llm = torch.nn.Linear(32, 32, bias=False).bfloat16()
    source = tmp_path / "base" / "transformer"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    weights = {}
    for name, weight in layers.state_dict().items():
        for key in ("q", "k", "v"):
            name = name.replace(f".{key}_proj_moe_gen.", f".add_{key}_proj.").replace(f".{key}_proj.", f".to_{key}.")
        weights[f"layers.{name}"] = weight
    checkpoint_io.save_sharded_safetensors(weights, source)

    groups = [
        ("self_attn", "qkv_proj", ["q_proj", "k_proj", "v_proj"]),
        ("self_attn", "qkv_proj_moe_gen", ["q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen"]),
        ("mlp", "gate_up_proj", ["gate_proj", "up_proj"]),
        ("mlp_moe_gen", "gate_up_proj", ["gate_proj", "up_proj"]),
    ]
    strategy = _NVFP4Recipe(fp8_last_k_layers=1)
    strategy.calibrate(model, 2, True, "max", lambda _: layers(torch.ones(2, 32, dtype=torch.bfloat16)))

    assert not model.net.vae2llm.weight_quantizer.is_enabled
    for layer in layers:
        for parent, fused, keys in groups:
            group = getattr(layer, parent)
            assert not hasattr(group, fused)
            siblings = [getattr(group, key) for key in keys]
            for role in ("input_quantizer", "weight_quantizer"):
                scales = [getattr(linear, role)._amax for linear in siblings]
                assert scales[0].max() > 0
                assert all(torch.equal(scale, scales[0]) for scale in scales[1:])

    output = tmp_path / "output"
    stage = strategy.staging_dir(output, "t2v", 3)
    strategy.export_transformer(model, stage, source)
    export.assemble_output_dir(source.parent, output, stage, write_modelopt_state=strategy.write_modelopt_state)
    transformer = output / "transformer"
    tensors = checkpoint_io.load_sharded_safetensors(transformer)
    config = json.loads((transformer / "config.json").read_text())["quantization_config"]
    for name in weights:
        prefix = name.removesuffix(".weight")
        packed = name.startswith("layers.0.") and ("add_" in name or "mlp_moe_gen" in name)
        assert tensors[name].dtype == (torch.uint8 if packed else torch.float8_e4m3fn)
        assert tensors[name].shape == (32, 16 if packed else 32)
        assert prefix + ".weight_scale" in tensors and prefix + ".input_scale" in tensors
        if packed:
            assert prefix + ".weight_scale_2" in tensors
        assert config["quantized_layers"][nvfp4_recipe.runtime_module_name(prefix)]["quant_algo"] == (
            "NVFP4" if packed else "FP8"
        )
    assert config["quant_algo"] == "MIXED_PRECISION"
    assert config.pop("runtime")["diffusion_step_policy"]["reasoner"] == "native"
    assert json.loads((output / "hf_quant_config.json").read_text()) == config
    assert not (output / "modelopt_state.pth").exists()


@pytest.mark.parametrize("keys", [("q", "k", "v"), ("gate", "up")])
def test_fused_views_release_activations_after_last_sibling(keys):
    linears = {key: torch.nn.Linear(4, 4) for key in keys}
    fused = model_utils.FusedLinear.from_linears(**linears)
    views = {key: model_utils.LinearView(fused, key) for key in keys}
    calls = []
    fused.register_forward_hook(lambda *_: calls.append(1))
    x = torch.randn(2, 4)
    with torch.no_grad():
        for _ in range(2):
            # A repeated sibling must not evict a result still needed by another view.
            for key in (keys[-1], *reversed(keys)):
                torch.testing.assert_close(views[key](x), linears[key](x))
            assert fused._view_cache is None
    assert len(calls) == 2
