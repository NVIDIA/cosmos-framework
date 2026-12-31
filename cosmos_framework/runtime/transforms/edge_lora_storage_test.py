# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import hashlib
import pickle
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.amp.grad_scaler import GradScaler
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex, TensorStorageMetadata
from torch.distributed.checkpoint.state_dict_saver import save
from torch.distributed.fsdp import MixedPrecisionPolicy

from cosmos_framework.checkpoint.dcp import CheckpointLoadSource, DistributedCheckpointer
from cosmos_framework.checkpoint.storage.filesystem import FileSystemReader
from cosmos_framework.configs.core import instantiate
from cosmos_framework.configs.core.config import CheckpointConfig, JobConfig
from cosmos_framework.runtime import assembly
from cosmos_framework.runtime.transforms import edge_lora_storage as storage
from cosmos_framework.runtime.transforms.lora import (
    LoraInjectedLinear,
    init_lora_weights_post_materialization,
    inject_lora_pre_fsdp,
    merge_lora_adapters_,
)
from cosmos_framework.tools.export.source_model import load_source_state_dict
from cosmos_framework.trainer.optimization.optimizer_factory import build_optimizer
from cosmos_framework.trainer.pipelines.mot import pipeline
from cosmos_framework.trainer.pipelines.mot.config import MoTExecutorConfig, MoTPipelineConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_OPT = SimpleNamespace(optimizer_type="AdamW", keys_to_select=["lora_"])
_POLICY = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, cast_forward_inputs=False)
_LAST = "language_model.model.layers.27.mlp_moe_gen.down_proj.weight"


def _net() -> nn.Module:
    with torch.device("meta"):
        layers = nn.ModuleList()
        net = nn.Module()
        net.language_model = nn.ModuleDict({"model": nn.ModuleDict({"layers": layers})})
        net.head = nn.Linear(4, 4)
        for _ in range(28):
            attn = nn.ModuleDict(
                {f"{p}_proj{s}": nn.Linear(4, 4, bias=False) for s in ("", "_moe_gen") for p in "qkvo"}
            )
            block = nn.ModuleDict({"self_attn": attn, "norm": nn.LayerNorm(4)})
            for key in ("mlp", "mlp_moe_gen"):
                block[key] = nn.ModuleDict({p + "_proj": nn.Linear(4, 4, bias=False) for p in ("up", "down")})
            layers.append(block)
    return net


@pytest.fixture(scope="module", autouse=True)
def _single_rank(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    path = tmp_path_factory.mktemp("edge") / "rendezvous"
    dist.init_process_group("gloo", init_method=path.as_uri(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.fixture
def config() -> MoTPipelineConfig:
    cfg = MoTPipelineConfig(lora_enabled=True)
    cfg.vlm_config.pretrained_weights.enabled = False
    cfg.ema.enabled = False
    cfg.parallelism.fsdp_reduce_dtype = "bfloat16"
    return cfg


@pytest.fixture
def base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DistributedCheckpointer:
    monkeypatch.setattr(JobConfig, "path_local", property(lambda job: str(tmp_path / job.path)))
    data = {
        "net." + k: torch.full(p.shape, 0.125, dtype=torch.bfloat16)  # [*parameter_shape]
        for k, p in _net().named_parameters()
    }
    digest = hashlib.sha256()
    for key, value in sorted(data.items()):
        if "_proj" in key:
            digest.update(f"{key[4:]}:{tuple(value.shape)}:".encode())
            digest.update(value.view(torch.uint8).numpy())  # [O,2I]
    monkeypatch.setattr(storage, "_EDGE_SHA256", digest.hexdigest())
    save(data, checkpoint_id=tmp_path / "base/model", no_dist=True)
    cfg = CheckpointConfig(load_path=str(tmp_path / "base"), keys_to_skip_loading=["net_ema.", "lora_"])
    return DistributedCheckpointer(cfg, JobConfig(project="edge", group="test", name="run"))


def test_generation_start_resume_and_export(
    base: DistributedCheckpointer, config: MoTPipelineConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Exercise the real constructor, injection, dtype policy and materialization without codecs or GPU sharding.
    monkeypatch.setattr(pipeline, "DEVICE", "cpu")
    monkeypatch.setattr(pipeline.MoTPipeline, "set_up_tokenizers", lambda self: None)
    monkeypatch.setattr(pipeline.MoTPipeline, "set_up_parallelism", lambda self: setattr(self, "parallel_dims", None))
    monkeypatch.setattr(assembly, "build_from_manifest", lambda *_: _net())
    monkeypatch.setattr(assembly, "parallelize_model", lambda net, **kwargs: net)
    executor = MoTExecutorConfig()
    executor.ema.enabled = False
    config.lora_alpha = 11
    default = pipeline.MoTPipeline(config, executor)
    assert not hasattr(default, "checkpoint_load_guard")
    assert all(p.dtype == torch.float32 for p in default.parameters())
    destination = tmp_path / "dense"
    with pytest.raises(ValueError, match="absolute local"):
        storage.EdgeLoraFP32Export("s3://example-bucket/dense")
    export = storage.EdgeLoraFP32Export(str(destination))
    with pytest.raises(ValueError, match="edge_lora_frozen_bf16"):
        export.on_train_start(default)
    with pytest.raises(ValueError, match="edge_lora_frozen_bf16"):
        export.on_train_end(default)
    assert not destination.exists()
    with pytest.raises(ValueError, match="train_experiment"):
        pipeline.MoTPipeline(config, executor, edge_lora_frozen_bf16=True)
    with pytest.raises(TypeError, match="edge_lora_storage"):
        pipeline.MoTPipeline(config, executor, edge_lora_storage=None)

    def build() -> pipeline.MoTPipeline:
        node = dict(_target_=pipeline.MoTPipeline, config=config, executor_config=executor, edge_lora_frozen_bf16=True)
        cfg = SimpleNamespace(model=node, optimizer=_OPT)
        kwargs = pipeline.MoTPipeline.training_init_kwargs(cfg, SimpleNamespace(checkpointer=base, config=cfg))
        model = instantiate(node, **kwargs)
        init_lora_weights_post_materialization(model.net)
        return model

    # Both the preflight and the real restore must accept a Python 3.13 path on 3.12.
    directory = tmp_path / "base/model"
    metadata = FileSystemReader(directory).read_metadata()
    assert metadata.storage_meta is not None
    metadata.storage_meta.checkpoint_id = directory
    payload = pickle.dumps(metadata, protocol=2).replace(b"cpathlib\nPosixPath\n", b"cpathlib._local\nPosixPath\n")
    (directory / ".metadata").write_bytes(payload.replace(b"cpathlib._local\n", b"cunknown_path_module\n"))
    with pytest.raises(ValueError, match="forbidden global unknown_path_module.PosixPath"):
        build()
    (directory / ".metadata").write_bytes(payload)
    model = build()
    optimizer = build_optimizer(model, **vars(_OPT), lr=0.01, fused=True)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer.optimizers[0])
    scaler = GradScaler("cpu", enabled=False)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}  # [*parameter_shape]
    with monkeypatch.context() as patch:
        patch.setitem(optimizer.optimizers[0].param_groups[0], "amsgrad", True)
        with pytest.raises(ValueError, match="AMSGrad"):
            base.load(model, optimizer)
    for invalid in (None, optimizer.optimizers[0]):
        with pytest.raises(ValueError, match="optimizer container"):
            base.load(model, invalid)
        for name, p in model.named_parameters():
            torch.testing.assert_close(p, initial[name], rtol=0, atol=0, equal_nan=True)
    assert base.load(model, optimizer, scheduler, scaler) == 0
    for name, p in model.net.named_parameters():
        assert p.requires_grad == ("lora_" in name)
        assert p.dtype == (torch.bfloat16 if "_proj" in name and not p.requires_grad else torch.float32)
        if not p.requires_grad:
            assert (p == 0.125).all()
    # Force nonzero updates to every adapter, including the zero-initialized B.
    loss = torch.stack([p.sum() for p in model.parameters() if p.requires_grad]).sum()  # []
    loss.backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    optimizer.step()
    scheduler.step()
    # Like Trainer, pass the container: its named DCP state differs from the inner AdamW state.
    base.save(model, optimizer, scheduler, scaler, iteration=1)  # pyright: ignore[reportArgumentType]
    restored = build()
    resumed = build_optimizer(restored, **vars(_OPT), lr=0.01, fused=True)
    resumed_scheduler = torch.optim.lr_scheduler.ConstantLR(resumed.optimizers[0])
    assert base.load(restored, resumed, resumed_scheduler, scaler) == 1
    restored_state = restored.state_dict()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored_state[key], value, rtol=0, atol=0)
    for old, new in zip(optimizer.optimizers[0].state.values(), resumed.optimizers[0].state.values(), strict=True):
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert new[key].dtype == torch.float32
            assert torch.equal(new[key], old[key])

    layer = restored.net.get_submodule("language_model.model.layers.0.self_attn.q_proj_moe_gen")
    assert isinstance(layer, LoraInjectedLinear)
    before = layer.weight.detach().clone()  # [O,I]
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing")
    for occupied in (tmp_path, dangling):
        blocked = storage.EdgeLoraFP32Export(str(occupied))
        with pytest.raises(FileExistsError):
            blocked.on_train_start(restored)
        with pytest.raises(FileExistsError):
            blocked.on_train_end(restored)
    assert dangling.is_symlink()
    export.on_train_start(restored, iteration=1)
    assert not destination.exists()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        export.on_train_end(restored, iteration=1)
    with pytest.raises(FileExistsError):
        export.on_train_end(restored)
    dense = load_source_state_dict(destination)
    reference = model.state_dict()
    assert dense.keys() == {key for key in reference if ".lora_" not in key}
    for key, tensor in dense.items():
        expected = reference[key].float()  # [*parameter_shape]
        path = key.removesuffix(".weight")
        if path + ".lora_A.weight" in reference:
            a, b = reference[path + ".lora_A.weight"], reference[path + ".lora_B.weight"]  # [R,I], [O,R]
            expected = expected + (11 / 16) * (b @ a)  # [O,I]
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.state_dict(), reference, rtol=0, atol=0)
    torch.testing.assert_close(resumed.optimizers[0].state_dict(), optimizer.optimizers[0].state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="in place"):
        merge_lora_adapters_(restored.net)
    assert torch.equal(before, layer.weight)

    # Auto-resume takes precedence over the still-valid warm start. Never fall
    # back to the latter's precision evidence, even on a non-strict restore.
    base.config_checkpoint.strict_resume = False
    resume = storage.EdgeLoraStorage(base, _OPT).directory
    save({"other": 1}, checkpoint_id=resume.parent / "optim", no_dist=True)
    with pytest.raises(ValueError, match="state.net"):
        build()
    restored_state["net." + _LAST] = restored_state["net." + _LAST].float()  # [O,I]
    save(restored_state, checkpoint_id=resume, no_dist=True)
    with pytest.raises(ValueError, match="torch.bfloat16"):
        build()


@pytest.mark.parametrize(
    "bad", ["missing", "fp32", "forged", "shape", "revision", "trainable", "alias", "view", "scope", "mp"]
)
def test_invalid_source_or_model_is_atomic(
    base: DistributedCheckpointer, config: MoTPipelineConfig, bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    net = inject_lora_pre_fsdp(_net(), lora_rank=16, lora_alpha=32, lora_target_modules=config.lora_target_modules)
    weight = net.get_parameter(_LAST)  # [O,I]
    if bad == "alias":
        net.register_parameter("alias", weight)
    elif bad == "view":
        net.register_buffer("view", weight.view(-1))  # [O*I]
    elif bad == "trainable":
        weight.requires_grad_(True)
    elif bad == "scope":
        net.get_parameter("head.weight").requires_grad_(True)  # [O,I]
    elif bad != "mp":
        data = {
            "net." + k: torch.full(p.shape, 0.125, dtype=torch.bfloat16)
            for k, p in net.named_parameters()
            if not p.requires_grad
        }
        key = "net." + _LAST
        if bad == "missing":
            del data[key]
        elif bad in ("fp32", "forged"):
            data[key] = data[key].float()  # [O,I]
        elif bad == "shape":
            data[key] = data[key].view(-1)  # [O*I]
        else:
            data[key].zero_()  # [O,I]
        assert base.load_path is not None
        save(data, checkpoint_id=Path(base.load_path) / "model", no_dist=True)
        if bad == "forged":
            metadata = FileSystemReader(Path(base.load_path) / "model").read_metadata()
            entry = metadata.state_dict_metadata[key]
            assert isinstance(entry, TensorStorageMetadata)
            entry.properties.dtype = torch.bfloat16
            monkeypatch.setattr(FileSystemReader, "read_metadata", lambda self: metadata)
    guard = storage.EdgeLoraStorage(base, _OPT)
    with pytest.raises(ValueError, match="native torch.bfloat16" if bad == "forged" else None):
        guard.prepare(net, config, None if bad == "mp" else _POLICY)
    assert all(p.dtype == torch.float32 for p in net.parameters())


@pytest.mark.parametrize(
    "bad",
    ["lora", "head", "moment", "step", "chunks", "transform", "storage_data", "save_id", "amsgrad", "max_exp_avg_sq"],
)
def test_resume_checks_payload_before_cast(
    base: DistributedCheckpointer, config: MoTPipelineConfig, bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    net = inject_lora_pre_fsdp(_net(), lora_rank=16, lora_alpha=32, lora_target_modules=config.lora_target_modules)
    assert base.load_path is not None
    root = Path(base.load_path)
    model = {
        "net." + name: torch.full(  # [*parameter_shape]
            p.shape, 0.125, dtype=torch.bfloat16 if "_proj" in name and not p.requires_grad else torch.float32
        )
        for name, p in net.named_parameters()
    }
    optim = {
        f"state.net.{name}.{field}": torch.zeros(() if field == "step" else p.shape)  # [] or [R,I]/[O,R]
        for name, p in net.named_parameters()
        if p.requires_grad
        for field in ("step", "exp_avg", "exp_avg_sq")
    }
    lora = "net.language_model.model.layers.0.self_attn.q_proj_moe_gen.lora_A.weight"
    key = {"lora": lora, "head": "net.head.weight", "step": f"state.{lora}.step"}.get(bad, f"state.{lora}.exp_avg")
    target = model if key in model else optim
    if bad in ("lora", "head", "moment", "step"):
        target[key] = target[key].bfloat16()  # [*tensor_shape]
    elif bad == "max_exp_avg_sq":
        optim[f"state.{lora}.max_exp_avg_sq"] = torch.zeros_like(optim[key])  # [R,I]
    save(model, checkpoint_id=root / "model", no_dist=True)
    save({**optim, f"param_groups.{lora}.amsgrad": bad == "amsgrad"}, checkpoint_id=root / "optim", no_dist=True)
    original = FileSystemReader.read_metadata

    def spoof(reader: FileSystemReader) -> Metadata:
        metadata = original(reader)
        entry = metadata.state_dict_metadata.get(key)
        if isinstance(entry, TensorStorageMetadata):
            if bad == "chunks":
                entry.chunks.append(entry.chunks[0])
            elif bad == "transform":
                metadata.storage_data[MetadataIndex(key, [0, 0])].transform_descriptors = ("zstd",)
            elif bad == "storage_data":
                metadata.storage_data = None
            elif bad == "save_id":
                assert metadata.storage_meta is not None
                metadata.storage_meta.save_id = ""
            else:
                entry.properties.dtype = torch.float32
        return metadata

    monkeypatch.setattr(FileSystemReader, "read_metadata", spoof)
    source = CheckpointLoadSource(
        path=str(root), backend_key=None, object_store=base.config_checkpoint.save_to_object_store, warm_start=False
    )
    monkeypatch.setattr(base, "keys_to_resume_during_load", lambda: ({"model", "optim"}, source))
    expected = bad if bad in ("storage_data", "save_id", "amsgrad", "max_exp_avg_sq") else key
    with pytest.raises(ValueError, match=expected):
        storage.EdgeLoraStorage(base, _OPT).prepare(net, config, _POLICY)
    assert all(p.dtype == torch.float32 for p in net.parameters())
    assert all(layer.allow_inplace_merge for layer in net.modules() if isinstance(layer, LoraInjectedLinear))


def test_reject_skip_and_source_races(base: DistributedCheckpointer) -> None:
    with pytest.raises(ValueError, match="AMSGrad"):
        storage.EdgeLoraStorage(base, SimpleNamespace(**vars(_OPT), amsgrad=True))
    with pytest.raises(ValueError, match="optimizer=adamw"):
        storage.EdgeLoraStorage(base, SimpleNamespace(optimizer_type="FusedAdam", keys_to_select=["lora_"]))
    for invalid in (None, SimpleNamespace(optimizer_type="AdamW", keys_to_select=None)):
        with pytest.raises(ValueError, match="keys_to_select"):
            storage.EdgeLoraStorage(base, invalid)
    guard = storage.EdgeLoraStorage(base, _OPT)
    base.load_path = None
    with pytest.raises(ValueError, match="source changed"):
        guard.validate_load(base, None, set(), nn.Module(), None)
    (guard.directory / ".metadata").touch()
    with pytest.raises(ValueError, match="changed"):
        guard.check_version()
    base.load_path = guard.source.path
    base.config_checkpoint.keys_to_skip_loading = ["mlp"]
    with pytest.raises(ValueError, match="warm start"):
        storage.EdgeLoraStorage(base, _OPT)
