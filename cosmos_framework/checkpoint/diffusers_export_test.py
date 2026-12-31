# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline export and upstream reload of miniature Klein weights."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.checkpoint.diffusers_export import export_diffusers
from cosmos_framework.runtime.backends.diffusers.backend import (
    DiffusersSpec,
    GeneralDiffusersBackend,
    build_diffusers,
)
from cosmos_framework.runtime.backends.diffusers.klein import KleinAdapter

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _TinyKlein(KleinAdapter):
    """Use upstream components with small dimensions instead of the production 4B profile."""

    def validate_snapshot(self, path: Path) -> None:
        index = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
        assert index["_class_name"] == "Flux2KleinPipeline"
        assert index["transformer"] == ["diffusers", "Flux2Transformer2DModel"]


def _tiny_pipeline(*, text_layers: int = 1) -> Any:
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "red": 2, "boat": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.chat_template = "{{ messages[0].content }}"
    return diffusers.Flux2KleinPipeline(
        tokenizer=tokenizer,
        text_encoder=transformers.Qwen3ForCausalLM(
            transformers.Qwen3Config(
                hidden_size=16,
                intermediate_size=32,
                vocab_size=8,
                num_hidden_layers=text_layers,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            )
        ),
        transformer=diffusers.Flux2Transformer2DModel(
            in_channels=128,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=48,
            axes_dims_rope=(4, 4, 4, 4),
            guidance_embeds=False,
        ),
        vae=diffusers.AutoencoderKLFlux2(
            down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",),
            block_out_channels=(32,),
            latent_channels=32,
        ),
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
    )


@pytest.mark.parametrize("stage", ["full", "lora"])
def test_upstream_reload_after_update(tmp_path: Path, stage: str) -> None:
    if stage == "lora":
        pytest.importorskip("peft")
    base = tmp_path / "base"
    pipeline = _tiny_pipeline()
    pipeline.save_pretrained(str(base), safe_serialization=True)
    runtime = build_diffusers(
        pretrained_model_name_or_path=base,
        mode="train",
        stage=stage,
        adapter=_TinyKlein(),
        local_files_only=True,
        device="cpu",
        dtype="float32",
    )
    selected = [p for p in runtime.trainable_module.parameters() if p.requires_grad]
    assert selected
    optimizer = torch.optim.SGD(selected, lr=0.01)
    torch.stack([p.mean() for p in selected]).sum().backward()
    optimizer.step()
    path = export_diffusers(runtime, tmp_path / "export")
    assert not (path / ".export-incomplete").exists()
    if stage == "full":
        restored = type(pipeline).from_pretrained(str(path), local_files_only=True, use_safetensors=True)
        for name in ("transformer", "text_encoder", "vae"):
            torch.testing.assert_close(
                getattr(runtime.model, name).state_dict(),
                getattr(restored, name).state_dict(),
                rtol=0,
                atol=0,
            )
        assert restored.tokenizer.chat_template == pipeline.tokenizer.chat_template
    else:
        from peft import get_peft_model_state_dict

        assert [p.name for p in path.iterdir()] == ["pytorch_lora_weights.safetensors"]
        pipeline.load_lora_weights(
            str(path),
            weight_name="pytorch_lora_weights.safetensors",
            adapter_name="restored",
            local_files_only=True,
        )
        expected = get_peft_model_state_dict(runtime.trainable_module)
        actual = get_peft_model_state_dict(pipeline.transformer, adapter_name="restored")
        assert len(expected) == 12
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        export_diffusers(runtime, path)


def test_bf16_lora_training_matches_reloaded_prompt(tmp_path: Path) -> None:
    """Compare real Qwen3 hidden states through the training path and an upstream-only reload."""
    pytest.importorskip("peft")

    base = tmp_path / "base"
    pipeline = _tiny_pipeline(text_layers=30)
    pipeline.save_pretrained(str(base), safe_serialization=True)
    runtime = build_diffusers(
        pretrained_model_name_or_path=base,
        mode="train",
        stage="lora",
        adapter=_TinyKlein(),
        local_files_only=True,
        device="cpu",
        dtype="bfloat16",
    )
    prompt = "red boat " * 12
    assert len(runtime.model.tokenizer.encode(prompt)) == 24
    batch = runtime.prepare_inputs({"prompt": prompt, "latents": torch.randn(1, 128, 2, 3), "noise_seed": 7})
    result = runtime.forward_train(batch)
    before = result.output.embeddings, result.output.txt_ids
    params = [p for p in runtime.trainable_module.parameters() if p.requires_grad]
    assert params and all(p.dtype == torch.float32 for p in params)
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    original = [p.detach().clone() for p in params]
    assert torch.isfinite(result.loss)
    result.loss.backward()
    optimizer.step()
    assert any(not torch.equal(p, old) for p, old in zip(params, original, strict=True))
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    masters = {key: value.clone() for key, value in get_peft_model_state_dict(runtime.trainable_module).items()}
    export = export_diffusers(runtime, tmp_path / "adapter")
    artifact = load_file(str(export / "pytorch_lora_weights.safetensors"))
    assert artifact.keys() == {f"transformer.{key}" for key in masters}
    for key, value in masters.items():
        torch.testing.assert_close(artifact[f"transformer.{key}"], value.bfloat16(), rtol=0, atol=0)
    assert all(p.dtype == torch.float32 for p in params)
    torch.testing.assert_close(get_peft_model_state_dict(runtime.trainable_module), masters, rtol=0, atol=0)
    restored = type(pipeline).from_pretrained(
        str(base), local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16
    )
    restored.load_lora_weights(str(export), weight_name="pytorch_lora_weights.safetensors", local_files_only=True)
    with torch.no_grad():
        after = restored.encode_prompt(prompt=prompt, device=torch.device("cpu"))
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_export_rejects_invalid_runtime_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = DiffusersSpec(tmp_path / "base", "text-to-image", torch.device("cpu"), torch.float32, "train", "full")
    transformer = torch.nn.Linear(1, 1)
    model = SimpleNamespace(transformer=transformer, components={"transformer": transformer})
    runtime = GeneralDiffusersBackend(spec, model, None, KleinAdapter())
    destination = tmp_path / "export"
    with pytest.raises(ValueError, match="original"):
        export_diffusers(runtime, spec.path / "export")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match="single worker"):
        export_diffusers(runtime, destination)
    monkeypatch.setenv("WORLD_SIZE", "1")
    spec.mode = "inference"
    with pytest.raises(ValueError, match="training runtime"):
        export_diffusers(runtime, destination)
    spec.mode, spec.stage = "train", "lora"
    with pytest.raises(ValueError, match="exactly one"):
        export_diffusers(runtime, destination)
    spec.stage = "full"
    transformer.to("meta")
    with pytest.raises(RuntimeError, match="unsharded"):
        export_diffusers(runtime, destination)
    assert not destination.exists()


def test_classic_fsdp_export_rejected_without_process_group(tmp_path: Path) -> None:
    from torch.distributed.fsdp import FullyShardedDataParallel

    spec = DiffusersSpec(tmp_path / "base", "text-to-image", torch.device("cpu"), torch.float32, "train", "full")
    wrapped = Mock(spec=FullyShardedDataParallel)
    wrapped.modules.return_value = (wrapped,)
    model = SimpleNamespace(transformer=wrapped, components={"transformer": wrapped})
    runtime = GeneralDiffusersBackend(spec, model, None, KleinAdapter())
    with pytest.raises(RuntimeError, match="unwrapped"):
        export_diffusers(runtime, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_interrupted_full_export_keeps_marker_and_never_overwrites(tmp_path: Path) -> None:
    spec = DiffusersSpec(tmp_path / "base", "text-to-image", torch.device("cpu"), torch.float32, "train", "full")
    transformer = torch.nn.Linear(1, 1)
    save = Mock(side_effect=OSError("write interrupted"))
    model = SimpleNamespace(transformer=transformer, components={"transformer": transformer}, save_pretrained=save)
    runtime = GeneralDiffusersBackend(spec, model, None, KleinAdapter())
    path = tmp_path / "export"
    with pytest.raises(OSError, match="write interrupted"):
        export_diffusers(runtime, path)
    assert (path / ".export-incomplete").is_file()
    with pytest.raises(FileExistsError):
        export_diffusers(runtime, path)
    save.assert_called_once()


@pytest.mark.parametrize("error", ["missing", "extra", "dtype", "shape", "value"])
def test_invalid_lora_file_keeps_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str) -> None:
    from safetensors.torch import save_file

    from cosmos_framework.checkpoint import diffusers_export

    spec = DiffusersSpec(tmp_path / "base", "text-to-image", torch.device("cpu"), torch.float32, "train", "lora")
    transformer = torch.nn.Linear(1, 1)
    layers = {"proj.lora_A.weight": torch.ones(1, 2), "proj.lora_B.weight": torch.zeros(2, 1)}
    monkeypatch.setattr(diffusers_export, "_lora_weights", lambda runtime: layers)

    def save(
        directory: str,
        *,
        transformer_lora_layers: dict[str, torch.Tensor],
        weight_name: str,
        **kwargs: Any,
    ) -> None:
        stored = {f"transformer.{key}": value for key, value in transformer_lora_layers.items()}
        key = "transformer.proj.lora_A.weight"
        if error == "missing":
            del stored[key]
        elif error == "extra":
            stored["unexpected"] = torch.ones(1)
        elif error == "dtype":
            stored[key] = stored[key].half()
        elif error == "shape":
            stored[key] = stored[key].reshape(2, 1)
        else:
            stored[key] = stored[key] + 1
        save_file(stored, str(Path(directory) / weight_name))

    model = SimpleNamespace(transformer=transformer, components={"transformer": transformer}, save_lora_weights=save)
    runtime = GeneralDiffusersBackend(spec, model, None, KleinAdapter())
    path = tmp_path / "export"
    with pytest.raises(ValueError, match="LoRA export (key|tensor) mismatch"):
        export_diffusers(runtime, path)
    assert (path / ".export-incomplete").is_file()


@pytest.mark.parametrize("case", ["unet", "unsupported", "ambiguous", "missing"])
def test_export_uses_unique_primary_component(tmp_path: Path, case: str) -> None:
    peft = pytest.importorskip("peft")
    from safetensors.torch import load_file, save_file

    class Adapter(_TinyKlein):
        def primary_module(self, model: Any) -> torch.nn.Module:
            return model.unet

    unet = torch.nn.Sequential(torch.nn.Linear(4, 4))
    peft.inject_adapter_in_model(peft.LoraConfig(r=2, lora_alpha=2, target_modules=["0"]), unet)
    components = {"unet": unet}
    if case == "ambiguous":
        components["alias"] = unet
    if case == "missing":
        components.clear()
    if case == "unsupported":
        components = {"transformer_2": unet}

    def save(
        directory: str,
        *,
        unet_lora_layers: dict[str, torch.Tensor],
        weight_name: str,
        **kwargs: Any,
    ) -> None:
        assert kwargs == {"safe_serialization": True}
        save_file(
            {f"unet.{k}": v for k, v in unet_lora_layers.items()},
            str(Path(directory) / weight_name),
        )

    model = SimpleNamespace(unet=unet, components=components, save_lora_weights=save)
    spec = DiffusersSpec(tmp_path / "base", "text-to-image", torch.device("cpu"), torch.float32, "train", "lora")
    runtime = GeneralDiffusersBackend(spec, model, None, Adapter())
    path = tmp_path / "export"
    if case == "unet":
        export_diffusers(runtime, path)
        artifact = load_file(str(path / "pytorch_lora_weights.safetensors"))
        assert artifact.keys() == {"unet.0.lora_A.weight", "unet.0.lora_B.weight"}
    else:
        with pytest.raises(ValueError, match="unique pipeline component|does not support"):
            export_diffusers(runtime, path)
        assert not path.exists()
