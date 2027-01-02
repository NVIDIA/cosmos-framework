# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Evaluation-facing inference boundaries share the existing request lifecycle."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import torch
import tyro
from PIL import Image

from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.inferencer import Inferencer
from cosmos_framework.inference.loading import compile as compile_loading
from cosmos_framework.inference.loading import pipeline as pipeline_loading
from cosmos_framework.inference.preprocessing.batching import _finalize_data_batch
from cosmos_framework.inference.preprocessing.omni_requests import (
    ModelMode,
    OmniSampleOverrides,
    OmniSetupArgs,
    OmniSetupOverrides,
)
from cosmos_framework.inference.preprocessing.requests import CheckpointType, ConfigFileType
from cosmos_framework.inference.runner_test import (
    RecordingPipeline,
    _BatchPipeline,
    _request,
    _snapshot,
)
from cosmos_framework.runtime.assembly import project_inference_config

if TYPE_CHECKING:
    from cosmos_framework.configs.base.config import Config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _view(pipeline: RecordingPipeline) -> Any:
    root = SimpleNamespace(
        model=deepcopy(pipeline.snapshot.config["model"]),
        trainer=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=False)),
        job=SimpleNamespace(name="evaluation-interfaces"),
    )
    return project_inference_config(cast("Config", root))


def test_config_view_accepts_snapshotless_executor_and_keeps_identity(tmp_path: Path) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    view = _view(executor)
    del executor.snapshot
    owner = Inferencer.from_executor(cast(Any, executor), config_view=view)
    assert owner.executor is executor
    assert owner.settings.input_caption_key == "ai_caption"
    result = owner.run([_request(tmp_path)], tmp_path / "output")
    assert result[0].status == "success"
    assert len(executor.calls) == 1
    with pytest.raises(AttributeError):
        owner.settings = {}  # type: ignore[misc]


def test_snapshotless_executor_without_view_keeps_refusal(tmp_path: Path) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    del executor.snapshot
    with pytest.raises(ValueError, match="An existing training executor uses generate/generate_batch"):
        Inferencer.from_executor(cast(Any, executor)).run([_request(tmp_path)], tmp_path / "output")
    assert executor.calls == []


def test_snapshot_has_precedence_over_supplied_view(tmp_path: Path) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    view = _view(executor)
    view["model"]["config"]["resolution"] = "480"
    owner = Inferencer.from_executor(cast(Any, executor), config_view=view)
    assert owner.settings.resolution == "256"
    owner.run([_request(tmp_path)], tmp_path / "output")
    assert executor.calls[0]["height"] == 256
    assert owner.settings.resolution == "256"


@pytest.mark.parametrize("mode", ["text2image", "reasoner"])
def test_files_and_memory_requests_share_outputs_and_do_not_mutate_requests(tmp_path: Path, mode: str) -> None:
    request_file = _request(tmp_path, model_mode=mode, seed=37)
    requests = OmniSampleOverrides.from_files([request_file])
    before = [r.model_dump(mode="json") for r in requests]
    executor = RecordingPipeline(_snapshot(tmp_path))
    owner = Inferencer.from_executor(cast(Any, executor))
    output = tmp_path / "output"
    torch.manual_seed(123)
    file_result = owner.run([request_file], output)
    calls = deepcopy(executor.calls)
    executor.calls.clear()
    torch.manual_seed(123)
    memory_result = owner.generate_requests(requests, output)
    assert [r.model_dump(mode="json") for r in file_result] == [r.model_dump(mode="json") for r in memory_result]
    assert executor.calls == calls
    assert [r.model_dump(mode="json") for r in requests] == before


def test_memory_requests_use_validation_and_skip_receipts(tmp_path: Path) -> None:
    owner = Inferencer.from_executor(cast(Any, RecordingPipeline(_snapshot(tmp_path))))
    request = OmniSampleOverrides(name="unsupported", autoregressive=True)
    with pytest.raises(ValueError):
        owner.generate_requests([request], tmp_path / "strict")
    with pytest.raises(ValueError, match="All 1 inference samples were skipped"):
        owner.generate_requests([request], tmp_path / "skip", skip_invalid_samples=True)
    receipt = json.loads((tmp_path / "skip/unsupported/sample_outputs.json").read_text())
    assert receipt["status"] == "skip"
    assert request.output_dir is None


def test_batch_iterator_reuses_run_plan_and_raw_data(tmp_path: Path) -> None:
    executor = _BatchPipeline(_snapshot(tmp_path))
    owner = Inferencer.from_executor(cast(Any, executor))
    requests = [OmniSampleOverrides(name=f"sample-{i}", prompt=f"cube {i}", num_frames=1, seed=i) for i in range(3)]
    owner.generate_requests(requests, tmp_path / "output", max_num_seqs=2)
    generated = deepcopy(executor.calls)
    samples = []
    for request in requests:
        resolved = request.model_copy(update={"output_dir": tmp_path / "raw" / str(request.name)})
        samples.append(resolved.build_sample(model_config=owner.settings))
    batches = list(owner.iter_batches(samples, max_num_seqs=2))
    assert [len(batch) for batch, _ in batches] == [2, 1]
    assert [batch[0].seed for batch, _ in batches] == [0, 2]
    for (batch, raw), call in zip(batches, generated, strict=True):
        model = SimpleNamespace(input_caption_key="ai_caption", input_video_key="video", input_image_key="images")
        data = _finalize_data_batch(raw, len(batch), model)
        assert data["ai_caption"] == call["prompts"]
        assert data["num_frames"].tolist() == [1] * len(batch)
        assert [sample.seed for sample in batch] == call["seed"]
    assert [sample.num_outputs for sample in samples] == [1, 1, 1]


@pytest.mark.parametrize("rank, expected", [(0, True), (1, False), (2, True), (3, False)])
def test_writer_uses_supplied_executor_replica_mesh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rank: int, expected: bool
) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    setattr(executor, "pipeline", SimpleNamespace(parallel_dims=SimpleNamespace(cp_size=2, cfgp_size=1, dp_shard=1)))
    # Read the four-rank topology patched below instead of inheriting the runner's WORLD_SIZE=1 under Slurm.
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(inferencer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(inferencer.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(inferencer.dist, "get_world_size", lambda: 4)
    owner = Inferencer.from_executor(cast(Any, executor))
    assert owner.is_writer is expected
    assert owner.num_replicas == 2
    with pytest.raises(AttributeError):
        owner.num_replicas = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    "input_option, output_option", [("-i", "-o"), ("--input", "--output"), ("--input-files", "--output-dir")]
)
def test_cli_accepts_legacy_checkpoint_fields(input_option: str, output_option: str) -> None:
    args = tyro.cli(
        runner.InferenceArgs,
        args=[
            input_option,
            "requests.jsonl",
            output_option,
            "output",
            "--credential-path",
            "checkpoint.secret",
            "--checkpoint-cache-dir",
            "cache",
            "--no-use-ema-weights",
            "--mixed-precision-first-steps",
            "3",
            "--mixed-precision-last-steps",
            "3",
            "--model-size",
            "8B",
        ],
    )
    assert args.input == [Path("requests.jsonl")]
    assert args.output == Path("output")
    assert (args.mixed_precision_first_steps, args.mixed_precision_last_steps) == (3, 3)
    assert args.credential_path == "checkpoint.secret"
    assert args.checkpoint_cache_dir == Path("cache")
    assert args.use_ema_weights is False
    assert args.model_size == "8B"
    defaults = runner.InferenceArgs(input=[], output=Path("output"))
    assert defaults.credential_path == "credentials/<credential>.secret"
    assert defaults.checkpoint_cache_dir is None
    assert defaults.use_ema_weights is True
    assert defaults.model_size is None


def test_published_runner_never_imports_training_loader_in_a_fresh_process() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys

class RejectTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'cosmos_framework.trainer' or fullname.startswith('cosmos_framework.trainer.') or fullname == 'cosmos_framework.runtime.manifests.mot_checkpoint':
            raise AssertionError('Published route imported training code: ' + fullname)

sys.meta_path.insert(0, RejectTraining())
from pathlib import Path
from cosmos_framework.inference import runner

class PublishedOwner:
    def __init__(self, *args, **kwargs):
        pass
    def run(self, *args, **kwargs):
        return []

runner.Inferencer = PublishedOwner
assert runner.run_inference([], Path('unused'), checkpoint_path='nvidia/Cosmos3-Nano') == []
import tempfile
with tempfile.TemporaryDirectory() as checkpoint:
    assert runner.run_inference([], Path('unused'), checkpoint_path=checkpoint) == []
""",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("remote, use_ema", [(False, True), (True, False)])
@pytest.mark.parametrize("separate_reasoner_mlp", [False, True])
def test_dcp_module_route_adopts_one_executor_and_preserves_load_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, remote: bool, use_ema: bool, separate_reasoner_mlp: bool
) -> None:
    from cosmos_framework.checkpoint import registrations
    from cosmos_framework.inference.loading import compile as compile_loading
    from cosmos_framework.inference.loading import pipeline as pipeline_loading
    from cosmos_framework.inference.preprocessing import omni_requests
    from cosmos_framework.parallelism import context
    from cosmos_framework.runtime import assembly
    from cosmos_framework.runtime.manifests import mot_checkpoint

    executor = RecordingPipeline(_snapshot(tmp_path))
    view = _view(executor)
    del executor.snapshot
    events: list[str] = []
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            config=SimpleNamespace(video_temporal_causal=False),
            eval=lambda: events.append("eval"),
            maybe_convert_linears_to_nvfp4=lambda: events.append("nvfp4"),
        ),
    )
    root = SimpleNamespace(
        model=view["model"],
        trainer=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=False)),
        job=SimpleNamespace(name="training-checkpoint"),
    )
    calls: list[dict[str, Any]] = []
    resolutions: list[dict[str, Any]] = []
    resolve = inferencer._setup_parallelism

    def resolve_parallelism(**kwargs: Any) -> Any:
        resolutions.append(kwargs)
        return resolve(**kwargs)

    def load(**kwargs: Any) -> tuple[Any, Any]:
        events.append("load")
        calls.append(kwargs)
        return executor, root

    def save(config: Any, output: Path) -> None:
        assert config is root
        assert output == tmp_path / "output"
        events.append("save")

    monkeypatch.setattr(context, "_maybe_init_distributed", lambda: events.append("distributed"))
    monkeypatch.setattr(omni_requests, "_get_device_memory_bytes", lambda: 256 * 1024**3)
    monkeypatch.setattr(compile_loading, "apply_original_compiler_settings", lambda: events.append("compiler"))
    monkeypatch.setattr(registrations, "register_checkpoints", lambda: events.append("register"))
    monkeypatch.setattr(
        pipeline_loading,
        "install_loaded_post_saturation_mode",
        lambda owner: events.append("post-saturation") if owner is executor else pytest.fail("wrong executor"),
    )
    monkeypatch.setattr(
        compile_loading,
        "apply_causal_multiview_compiler_settings",
        lambda config: (
            events.append("mv-budget")
            if config is getattr(executor, "pipeline").config
            else pytest.fail("wrong config")
        ),
    )
    monkeypatch.setattr(mot_checkpoint, "load_model_from_checkpoint", load)
    monkeypatch.setattr(assembly, "save_config", save)
    monkeypatch.setattr(inferencer, "_setup_parallelism", resolve_parallelism)
    checkpoint_dir = tmp_path / "checkpoint/model"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / ".metadata").touch()
    (checkpoint_dir / "part.distcp").touch()
    path = "s3://bucket/recipe/checkpoints/iter_12" if remote else str(checkpoint_dir.parent)
    result = runner.run_inference(
        [_request(tmp_path)],
        tmp_path / "output",
        checkpoint_path=path,
        experiment="test-recipe",
        config_file=Path("cosmos_framework/configs/base/config.py"),
        experiment_overrides=["model.config.precision=bfloat16"],
        credential_path="test.secret",
        checkpoint_cache_dir=tmp_path / "cache",
        use_ema_weights=use_ema,
        model_size="8B",
        sampler="edm",
        use_torch_compile=False,
        cp_size=1,
        cfgp_size=1,
        dp_shard_size=1,
        fsdp_separate_reasoner_mlp=separate_reasoner_mlp,
        sample_overrides=OmniSampleOverrides(joint_generation=False),
    )
    assert [item.status for item in result] == ["success"]
    assert events == [
        "distributed",
        "compiler",
        "register",
        "load",
        "eval",
        "nvfp4",
        "save",
        "post-saturation",
        "mv-budget",
    ]
    assert len(calls) == len(executor.calls) == 1
    call = calls[0]
    assert call["checkpoint_path"] == (path + "/model" if remote else str(checkpoint_dir))
    setup_receipt = json.loads((tmp_path / "output/setup_args.json").read_text())
    assert setup_receipt["checkpoint_path"] == call["checkpoint_path"]
    assert len(resolutions) == 1
    assert resolutions[0]["checkpoint_path"] == call["checkpoint_path"]
    assert [resolutions[0][key] for key in ("dp_shard_size", "cp_size", "cfgp_size")] == [1, 1, 1]
    assert call["credential_path"] == "test.secret"
    assert call["load_ema_to_reg"] is use_ema
    assert call["use_cache_checkpoint"] is True
    assert call["cache_checkpoint_rootdir"] == str(tmp_path / "cache")
    assert call["load_lidar_tokenizer"] is False
    assert call["parallelism_config"]["enable_inference_mode"] is True
    assert call["parallelism_config"]["fsdp_separate_reasoner_mlp"] is separate_reasoner_mlp
    assert setup_receipt["fsdp_separate_reasoner_mlp"] is separate_reasoner_mlp
    assert call["compile_config"]["enabled"] is False
    assert "model.config.precision=bfloat16" in call["experiment_opts"]
    assert "model.config.rectified_flow_inference_config.scheduler_type=edm" in call["experiment_opts"]


def test_q1_training_construction_still_rejects_inference_mode() -> None:
    from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

    config = MoTPipelineConfig()
    config.parallelism.enable_inference_mode = True
    config.ema.enabled = False
    with pytest.raises(ValueError, match="Inference construction requires component_loader"):
        MoTPipeline(config)


@pytest.mark.parametrize("distilled", [False, True])
def test_q1_recipe_inference_constructs_once_and_uses_inference_executor_policy(
    monkeypatch: pytest.MonkeyPatch, distilled: bool
) -> None:
    from cosmos_framework.inference.preprocessing.batching import distilled_sampling_options
    from cosmos_framework.parallelism.mesh import ParallelDims
    from cosmos_framework.trainer.pipelines.mot.config import (
        FixedStepSamplerConfig,
        MoTExecutorConfig,
        MoTPipelineConfig,
    )
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
    from cosmos_framework.trainer.pipelines.mot.pipeline import (
        MoTPipeline,
        _get_master_dtype_and_mp_policy,
    )

    events: list[str] = []
    stages = ["set_precision", "set_up_data_key", "set_up_tokenizers", "set_up_parallelism", "set_up_model"]

    def stage(name: str) -> Any:
        def record(pipeline: MoTPipeline) -> None:
            events.append(name)
            if name == "set_precision":
                pipeline.precision = torch.bfloat16
                pipeline.tensor_kwargs = {"dtype": torch.bfloat16, "device": "cpu"}
                pipeline.tensor_kwargs_fp32 = {"dtype": torch.float32, "device": "cpu"}
            elif name == "set_up_parallelism":
                pipeline.parallel_dims = ParallelDims(
                    world_size=2,
                    dp_shard=1,
                    dp_replicate=2,
                    cfgp=pipeline.config.parallelism.cfg_parallel_shard_degree,
                    cp=1,
                    enable_inference_mode=pipeline.config.parallelism.enable_inference_mode,
                )
            elif name == "set_up_model":
                dtype, policy = _get_master_dtype_and_mp_policy(
                    cast(MoTPipelineConfig, pipeline.config), pipeline.precision
                )
                assert dtype is torch.bfloat16 and policy is None
                pipeline.net = torch.nn.Linear(2, 2, dtype=dtype)

        return record

    for name in stages:
        monkeypatch.setattr(MoTPipeline, name, stage(name))
    config = MoTPipelineConfig()
    config.parallelism.enable_inference_mode = True
    config.parallelism.cfg_parallel_shard_degree = 2
    config.parallelism.fsdp_master_dtype = "float32"
    config.ema.enabled = False
    config.fixed_step_sampler_config = FixedStepSamplerConfig() if distilled else None
    policy = MoTExecutorConfig()
    policy.ema.enabled = False
    pipeline = MoTPipeline(config, policy)
    executor = MoTPipelineExecutor(pipeline, policy)
    assert events == stages
    assert pipeline.config is not config
    assert pipeline.parallel_dims is not None and pipeline.parallel_dims.cfgp == 2
    assert pipeline.parallel_dims.enable_inference_mode is True
    assert pipeline.net.weight.dtype is torch.bfloat16
    assert executor.pipeline is pipeline
    assert not hasattr(executor, "_cp_local_training_payload")
    assert executor.rectified_flow_video is not None
    assert isinstance(executor.config, MoTExecutorConfig)
    assert executor.config.ema.enabled is False
    assert not hasattr(pipeline, "net_ema")
    options = distilled_sampling_options(executor)
    if distilled:
        assert options == {"sampler": executor.fixed_step_sampler, "guidance": 1.0}
        assert options["sampler"] is not None
    else:
        assert options == {}


@pytest.mark.parametrize("offload", [False, True])
def test_q1_checkpoint_builder_uses_the_existing_inference_policy_and_one_executor(
    monkeypatch: pytest.MonkeyPatch, offload: bool
) -> None:
    from cosmos_framework.runtime.manifests.mot_checkpoint_test import (
        _collaborators,
        _entry,
        _RootConfig,
    )

    config = _RootConfig(offload=offload)
    config.model.config.parallelism.enable_inference_mode = True
    namespace, events = _collaborators(config)
    original_instantiate = namespace["instantiate"]

    def instantiate(recipe: Any, *, pipeline: Any = None, **options: Any) -> Any:
        if pipeline is None:
            assert options == {"executor_config": config.executor.config}
        else:
            assert options == {}
        return original_instantiate(recipe, pipeline=pipeline, **options)

    namespace["instantiate"] = instantiate
    pipeline, executor, full_root = _entry(namespace)(
        "test", checkpoint_path="/checkpoint", quantization_config={"method": "fp8"}
    )
    assert full_root is config and executor.pipeline is pipeline
    assert config.model.config.ema.enabled is config.executor.config.ema.enabled is False
    assert executor.config.ema.enabled is False
    assert events.count("pipeline") == events.count("executor") == 1
    load_index = next(index for index, event in enumerate(events) if isinstance(event, tuple) and event[0] == "dcp")
    assert events.index("pipeline") < events.index("executor") < events.index("hook") < load_index
    assert ("cuda" in events) is not offload
    if not offload:
        assert events.index("cuda") < events.index("hook")
    assert events[load_index][1] is pipeline
    assert events[load_index][2]["checkpoint_path"] == "/checkpoint/model"
    assert events[-2] == ("reload", pipeline)
    assert events[-1] == ("ptq", pipeline, "fp8")


@pytest.mark.parametrize(
    "config_file, expected",
    [
        ("projects/cosmos3/cosmos3/configs/base/config.py", "cosmos_framework/configs/base/config.py"),
        (
            "projects/cosmos3/interactive/configs/config.py",
            "cosmos_framework/configs/base/experiment/interactive/config.py",
        ),
        (
            "cosmos_framework/configs/base/config.py",
            "cosmos_framework/configs/base/config.py",
        ),
        ("custom/recipe.py", "custom/recipe.py"),
    ],
)
def test_training_factory_preserves_quantization_and_normalizes_config_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_file: str, expected: str
) -> None:
    import attrs

    from cosmos_framework.checkpoint import registrations
    from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
    from cosmos_framework.inference.loading import compile as compile_loading
    from cosmos_framework.runtime import assembly
    from cosmos_framework.runtime.manifests import mot_checkpoint

    executor = RecordingPipeline(_snapshot(tmp_path))
    root = SimpleNamespace(
        model=_view(executor)["model"],
        job=SimpleNamespace(name="factory"),
        trainer=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=False)),
    )
    setattr(
        executor, "pipeline", SimpleNamespace(config=SimpleNamespace(video_temporal_causal=False), eval=lambda: None)
    )
    events: list[str] = []
    calls: list[dict[str, Any]] = []
    setup = SimpleNamespace(
        cp_size=1,
        ep_size=1,
        cfgp_size=1,
        dp_shard_size=1,
        dp_replicate_size=1,
        use_torch_compile=False,
        use_cuda_graphs=False,
        cuda_graph_scope="block",
        compiled_region="all",
        compile_dynamic=True,
        ar_post_saturation_mode="static-compile",
        quantization_method="fp8",
        quantization_fp8_granularity="per_tensor",
        quantization_include_regex=["net.*"],
        quantization_exclude_regex=[".*embed.*"],
        mixed_precision_first_steps=1,
        mixed_precision_last_steps=2,
        mixed_precision_reasoner_policy="base_precision",
        mixed_precision_w8a16_cache="none",
        config_file=config_file,
        experiment="recipe",
        checkpoint_path="/checkpoint/model",
        credential_path="test.secret",
        fsdp_cpu_offload=False,
        fsdp_separate_reasoner_mlp=False,
        moe_backend=None,
        use_separate_pipeline_vision_decode_gpu=False,
        use_ema_weights=False,
        experiment_overrides=[],
        sampler="unipc",
        attention_io_layout="bshd",
        checkpoint_cache_dir=None,
        sample_overrides=OmniSampleOverrides(joint_generation=False),
        output_dir=tmp_path,
    )

    def load(**kwargs: Any) -> tuple[Any, Any]:
        events.append("load")
        calls.append(kwargs)
        return executor, root

    monkeypatch.setattr(compile_loading, "apply_original_compiler_settings", lambda: events.append("compiler"))
    monkeypatch.setattr(registrations, "register_checkpoints", lambda: events.append("register"))
    monkeypatch.setattr(mot_checkpoint, "load_model_from_checkpoint", load)
    monkeypatch.setattr(assembly, "save_config", lambda *_: None)
    owner = runner.training_inferencer(cast(Any, setup))
    assert owner.executor is executor
    assert events == ["compiler", "register", "load"]
    assert len(calls) == 1
    assert calls[0]["config_file"] == expected
    assert calls[0]["compile_config"]["ar_post_saturation_mode"] == "static-compile"
    assert setup.config_file == config_file
    assert calls[0]["quantization_config"] == attrs.asdict(
        QuantizationConfig(
            method="fp8",
            fp8_granularity="per_tensor",
            include_regex=["net.*"],
            exclude_regex=[".*embed.*"],
            mixed_precision_first_steps=1,
            mixed_precision_last_steps=2,
            mixed_precision_reasoner_policy="base_precision",
            mixed_precision_w8a16_cache="none",
        )
    )


@pytest.mark.parametrize(
    "pipeline_mode, explicit_executor_mode", [(False, None), (True, None), (True, False), (False, True)]
)
def test_recipe_sampling_preserves_the_original_process_rng_contract(
    pipeline_mode: bool, explicit_executor_mode: bool | None
) -> None:
    from cosmos_framework.inference.preprocessing.batching import distilled_sampling_options
    from cosmos_framework.trainer.pipelines.mot.config import MoTExecutorConfig
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
    from cosmos_framework.trainer.pipelines.mot.executor_rng_scope_test import _Pipeline

    pipeline = _Pipeline()
    setattr(pipeline, "config", SimpleNamespace(parallelism=SimpleNamespace(enable_inference_mode=pipeline_mode)))
    policy = (
        MoTExecutorConfig()
        if explicit_executor_mode is None
        else SimpleNamespace(enable_inference_mode=explicit_executor_mode)
    )
    executor = object.__new__(MoTPipelineExecutor)
    executor.pipeline = cast(Any, pipeline)
    executor.config = cast(Any, policy)
    executor._fixed_step_sampler = cast(Any, object())
    generator = torch.Generator().manual_seed(42)
    initial = generator.get_state()
    expected_draw = torch.rand(3, generator=generator)
    next_after_draw = torch.rand(3, generator=generator)
    original = torch.get_rng_state()
    try:
        torch.set_rng_state(initial)
        with MoTPipelineExecutor._sampling_scope(cast(Any, executor)):
            assert not pipeline.training
            assert torch.equal(torch.rand(3), expected_draw)
        advanced = explicit_executor_mode if explicit_executor_mode is not None else pipeline_mode
        assert torch.equal(torch.rand(3), next_after_draw if advanced else expected_draw)
        assert pipeline.training
        assert distilled_sampling_options(executor) == (
            {"sampler": executor.fixed_step_sampler, "guidance": 1.0} if advanced else {}
        )
    finally:
        torch.set_rng_state(original)


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("inference_mode", [False, True])
def test_resolved_recipe_checkpoint_binds_the_current_executor_policy(
    monkeypatch: pytest.MonkeyPatch, offload: bool, inference_mode: bool
) -> None:
    from importlib import import_module

    from omegaconf import OmegaConf

    from cosmos_framework.configs.base.defaults.model import MOT_FSDP_CONFIG

    instantiate: Any = getattr(import_module("cosmos_framework.configs.core"), "instantiate")
    from cosmos_framework.runtime.manifests.mot_checkpoint_test import (
        _collaborators,
        _entry,
        _RootConfig,
    )
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
    from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

    root = _RootConfig(offload=offload)
    recipe = OmegaConf.create(MOT_FSDP_CONFIG, flags={"allow_objects": True})
    OmegaConf.resolve(recipe)
    root.model, root.executor = recipe.model, recipe.executor
    root.model.config.parallelism.enable_inference_mode = inference_mode
    root.model.config.parallelism.fsdp_cpu_offload = offload
    assert root.model.executor_config.ema.enabled is True
    namespace, events = _collaborators(root)
    objects: list[Any] = []

    def construct(declaration: Any, **kwargs: Any) -> Any:
        result = instantiate(declaration, **kwargs)
        events.append("pipeline" if declaration is root.model else "executor")
        objects.append(result)
        return result

    def precision(pipeline: MoTPipeline) -> None:
        pipeline.precision = torch.bfloat16
        pipeline.tensor_kwargs = {"dtype": torch.bfloat16, "device": "cpu"}
        pipeline.tensor_kwargs_fp32 = {"dtype": torch.float32, "device": "cpu"}

    monkeypatch.setattr(MoTPipeline, "set_precision", precision)
    for name in ["set_up_data_key", "set_up_tokenizers", "set_up_parallelism"]:
        monkeypatch.setattr(MoTPipeline, name, lambda self: None)
    monkeypatch.setattr(MoTPipeline, "set_up_model", lambda self: setattr(self, "net", torch.nn.Linear(2, 2)))
    monkeypatch.setattr(MoTPipeline, "cuda", lambda self: self)
    monkeypatch.setattr(MoTPipelineExecutor, "on_train_start", lambda self: events.append("hook"))
    namespace["instantiate"] = construct
    pipeline, executor, config = _entry(namespace)("recipe", checkpoint_path="/checkpoint")
    assert config is root and objects == [pipeline, executor]
    assert executor.pipeline is pipeline
    assert root.model.executor_config.ema.enabled is True
    assert root.executor.config.ema.enabled is root.model.config.ema.enabled is False
    assert pipeline.config.ema.enabled is executor.config.ema.enabled is False
    assert not hasattr(pipeline, "net_ema")


@pytest.mark.parametrize("checkpoint_type, module", [("hf", True), ("dcp", False), ("dcp", True)])
def test_public_factory_selects_the_original_checkpoint_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, checkpoint_type: str, module: bool
) -> None:
    from cosmos_framework.parallelism import context

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / ("weights.safetensors" if checkpoint_type == "hf" else "part.distcp")).touch()
    (checkpoint / ("config.json" if checkpoint_type == "hf" else ".metadata")).write_text("{}")
    config = "cosmos_framework/configs/base/config.py"
    if not module:
        path = tmp_path / "inference.json"
        path.write_text("{}")
        config = str(path)
    setup = OmniSetupOverrides(
        checkpoint_path=str(checkpoint),
        config_file=config,
        experiment="example",
        output_dir=tmp_path / "out",
        dp_shard_size=1,
        cp_size=1,
        cfgp_size=1,
        use_torch_compile=False,
        sample_overrides=OmniSampleOverrides(seed=91),
    ).build_setup(world_size=1, local_world_size=1, device_memory_bytes=10**12)
    before = setup.model_dump(mode="json")
    events: list[Any] = []
    owner = SimpleNamespace()
    monkeypatch.setattr(context, "_maybe_init_distributed", lambda: events.append("distributed"))
    monkeypatch.setattr(
        runner,
        "training_inferencer",
        lambda value, *, experiment_module=None: events.append(value) or owner,
    )
    monkeypatch.setattr(runner, "Inferencer", lambda *args, **kwargs: events.append((args, kwargs)) or owner)
    result = runner.create_inferencer(setup, revision="pinned", device="cpu", local_files_only=True)
    assert result is owner and owner._setup_args.model_dump(mode="json") == before
    assert setup.model_dump(mode="json") == before
    if checkpoint_type == "dcp" and module:
        assert events[0] == "distributed" and events[1].model_dump(mode="json") == before
        assert len(events) == 2
    else:
        assert len(events) == 1
        args, kwargs = events[0]
        assert args == (str(checkpoint),)
        assert kwargs["revision"] == "pinned" and kwargs["device"] == "cpu" and kwargs["local_files_only"]
        assert kwargs["use_torch_compile"] is False and kwargs["cp_size"] == kwargs["cfgp_size"] == 1


@pytest.mark.parametrize("causal", [False, True])
def test_loaded_post_saturation_uses_only_existing_family_discovery(
    monkeypatch: pytest.MonkeyPatch, causal: bool
) -> None:
    owner = SimpleNamespace(pipeline=SimpleNamespace(config=SimpleNamespace(video_temporal_causal=causal)))
    installed: list[Any] = []
    imported: list[str] = []

    def load(name: str) -> Any:
        imported.append(name)
        return SimpleNamespace(install_ar_post_saturation_mode=installed.append)

    monkeypatch.setattr(pipeline_loading.importlib, "import_module", load)
    pipeline_loading.install_loaded_post_saturation_mode(owner)
    assert installed == ([owner] if causal else [])
    assert imported == ([pipeline_loading.INTERACTIVE_INFERENCE_MANIFEST] if causal else [])


@pytest.mark.parametrize(
    "causal, implementation, expected",
    [
        (True, "multiview_maskless_kv", True),
        (True, "multiview_flex_kv", True),
        (True, "singleview_threeway_kv", False),
        (False, "multiview_maskless_kv", False),
    ],
)
def test_causal_multiview_budget_restores_only_the_original_family(
    monkeypatch: pytest.MonkeyPatch, causal: bool, implementation: str, expected: bool
) -> None:
    import torch._dynamo.config as dynamo
    import torch.fx.experimental._config as fx

    monkeypatch.setattr(dynamo, "recompile_limit", 11)
    monkeypatch.setattr(dynamo, "accumulated_recompile_limit", 37)
    monkeypatch.setattr(fx, "use_duck_shape", True)
    compile_loading.apply_causal_multiview_compiler_settings(
        SimpleNamespace(video_temporal_causal=causal, teacher_forcing_kv_implementation=implementation)
    )
    assert (dynamo.recompile_limit, dynamo.accumulated_recompile_limit, fx.use_duck_shape) == (
        (512, 4096, False) if expected else (11, 37, True)
    )


@pytest.mark.parametrize("native", [False, True])
def test_complete_receipt_keeps_legacy_setup_fields_and_values(tmp_path: Path, native: bool) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    owner = inferencer.Inferencer.from_executor(cast(Any, executor))
    setup = OmniSetupOverrides(
        checkpoint_path="Cosmos3-Nano",
        output_dir=tmp_path / "out",
        use_torch_compile=False,
        use_cuda_graphs=False,
        compile_dynamic=False,
        sampler="edm",
        credential_path="example.secret",
        use_ema_weights=False,
        checkpoint_cache_dir=tmp_path / "cache",
        dp_shard_size=1,
        cp_size=1,
        cfgp_size=1,
        sample_overrides=OmniSampleOverrides(seed=91),
    ).build_setup(world_size=1, local_world_size=1, device_memory_bytes=10**12)
    if native:
        setup = setup.model_copy(
            update={
                "checkpoint_type": CheckpointType.DCP,
                "config_file": "cosmos_framework/configs/base/config.py",
                "config_file_type": ConfigFileType.MODULE,
                "experiment": "native-recipe",
            }
        )
    owner._setup_args = setup
    owner.checkpoint_path = setup.checkpoint_path
    owner.sampler = setup.sampler
    owner.use_torch_compile = setup.use_torch_compile
    owner.use_cuda_graphs = setup.use_cuda_graphs
    owner.compile_dynamic = setup.compile_dynamic
    result = owner.run([_request(tmp_path)], tmp_path / "out", sample_overrides=setup.sample_overrides)
    assert result[0].status == "success"
    text = (tmp_path / "out/setup_args.json").read_text()
    actual = OmniSetupArgs.model_validate_json(text)
    assert actual.model_dump(mode="json") == setup.model_dump(mode="json")
    assert text == actual.model_dump_json(indent=2)
    assert actual.sampler == "edm" and actual.compile_dynamic is False
    assert actual.credential_path == "example.secret" and actual.use_ema_weights is False
    assert actual.checkpoint_cache_dir == tmp_path / "cache"
    assert actual.sample_overrides.seed == 91
    assert set(json.loads(text)) == set(setup.model_dump(mode="json"))


@pytest.mark.parametrize(
    "pipeline_mode, explicit_mode, expected",
    [(True, None, True), (False, None, False), (True, False, False), (False, True, True)],
)
def test_recipe_executor_has_one_mode_for_sampling_and_training_guards(
    pipeline_mode: bool, explicit_mode: bool | None, expected: bool
) -> None:
    from cosmos_framework.trainer.pipelines.mot.config import MoTExecutorConfig
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

    owner = object.__new__(MoTPipelineExecutor)
    owner.pipeline = cast(
        Any, SimpleNamespace(config=SimpleNamespace(parallelism=SimpleNamespace(enable_inference_mode=pipeline_mode)))
    )
    owner.config = (
        MoTExecutorConfig()
        if explicit_mode is None
        else cast(Any, SimpleNamespace(enable_inference_mode=explicit_mode))
    )
    assert owner.inference_mode is expected
    if expected:
        with pytest.raises(RuntimeError, match="inference-only"):
            owner.init_optimizer_scheduler(cast(Any, None), cast(Any, None))
        with pytest.raises(RuntimeError, match="inference-only"):
            owner.training_step({}, 0)


@pytest.mark.parametrize("dp_shard, cp, world, valid", [(1, 2, 4, True), (1, 2, 3, False), (3, 2, 6, False)])
def test_replica_properties_apply_the_runs_same_mesh_validation(
    monkeypatch: pytest.MonkeyPatch, dp_shard: int, cp: int, world: int, valid: bool
) -> None:
    owner = Inferencer.from_executor(
        cast(
            Any,
            SimpleNamespace(
                device="cpu",
                pipeline=SimpleNamespace(parallel_dims=SimpleNamespace(dp_shard=dp_shard, cp_size=cp, cfgp_size=1)),
            ),
        )
    )
    monkeypatch.setattr(inferencer, "_rank_world_size", lambda: (0, world))
    if valid:
        assert owner.num_replicas == world // cp and owner.is_writer
        assert owner._replica_layout(rank=0, world_size=world, cp_size=cp, cfgp_size=1) == (0, world // cp, True)
    else:
        with pytest.raises(ValueError):
            _ = owner.num_replicas
        with pytest.raises(ValueError):
            owner._replica_layout(rank=0, world_size=world, cp_size=cp, cfgp_size=1)


@pytest.mark.parametrize("resolved", [True, False])
def test_resolved_hf_factory_keeps_the_setup_pinned_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, resolved: bool
) -> None:
    overrides = OmniSetupOverrides(
        checkpoint_path="Cosmos3-Nano",
        output_dir=tmp_path / "out",
        dp_shard_size=1,
        cp_size=1,
        cfgp_size=1,
    )
    build = OmniSetupOverrides.build_setup
    setup = build(overrides, world_size=1, local_world_size=1, device_memory_bytes=10**12)
    monkeypatch.setattr(
        OmniSetupOverrides,
        "build_setup",
        lambda value: build(value, world_size=1, local_world_size=1, device_memory_bytes=10**12),
    )
    assert setup.checkpoint_hf is not None
    pinned = tmp_path / "declared-hf-snapshot"
    pinned.mkdir()
    downloaded: list[OmniSetupArgs] = []
    constructed: list[Any] = []

    def download(args: OmniSetupArgs) -> Path:
        downloaded.append(args)
        return pinned

    monkeypatch.setattr(OmniSetupArgs, "download_checkpoint", download)
    monkeypatch.setattr(runner, "Inferencer", lambda source, **kwargs: constructed.append(source) or SimpleNamespace())
    owner = runner.create_inferencer(setup if resolved else overrides)
    assert constructed == [pinned] and len(downloaded) == 1
    assert downloaded[0].checkpoint_hf == setup.checkpoint_hf
    assert owner._setup_args is not None
    assert owner._setup_args.checkpoint_path == setup.checkpoint_path
    assert owner._setup_args.checkpoint_hf == setup.checkpoint_hf


@pytest.mark.parametrize("frames, save_outputs", [(1, True), (9, True), (1, False), (9, False)])
def test_prepared_batch_keeps_samples_pixels_and_exact_output_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frames: int, save_outputs: bool
) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    calls: list[Any] = []
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            config=SimpleNamespace(video_temporal_causal=False, sound_gen=False),
            decode=lambda latent: latent,
        ),
    )

    def generate(data: dict[str, Any], **kwargs: Any) -> Any:
        calls.append((data, kwargs))
        return {"vision": [torch.zeros(1, 3, frames, 256, 256, dtype=torch.bfloat16)]}

    setattr(executor, "generate_samples_from_batch", generate)
    owner = Inferencer.from_executor(cast(Any, executor))
    target = tmp_path / "chosen-server-directory"
    sample = OmniSampleOverrides(
        name="server",
        output_dir=target,
        prompt="original unformatted",
        aspect_ratio="1,1",
        num_frames=frames,
        seed=71,
        prompt_upsampling=False,
    ).build_sample(model_config=owner.settings)
    assert sample.camera_translation_scale == 1.0
    marker = object()
    pixels = torch.zeros(1, 3, frames, 256, 256)
    data = {"ai_caption": ["the caller's formatted caption"], "video": pixels, "opaque_camera_data": marker}
    before = sample.model_dump(mode="json")

    def unexpected(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("A prepared batch must not rebuild or revalidate sample overrides")

    monkeypatch.setattr(inferencer, "_prepare_requests", unexpected)
    monkeypatch.setattr(inferencer, "_build_samples", unexpected)
    result = owner.generate_prepared_batch([sample], data, save_outputs=save_outputs)
    assert len(calls) == 1
    actual, options = calls[0]
    assert actual["opaque_camera_data"] is marker
    assert actual["ai_caption"] == ["the caller's formatted caption"]
    assert options["seed"] == [71] and options["num_steps"] == sample.num_steps
    assert data["video"] is pixels and data["ai_caption"] == ["the caller's formatted caption"]
    assert sample.model_dump(mode="json") == before
    assert not (target / "0").exists() and not (target / "server").exists()
    assert not (tmp_path / "setup_args.json").exists() and not (tmp_path / "inference_config.json").exists()
    if save_outputs:
        assert len(result) == 1 and result[0].status == "success"
        assert (target / ("vision.jpg" if frames == 1 else "vision.mp4")).is_file()
        assert json.loads((target / "sample_args.json").read_text())["output_dir"] == str(target)
    else:
        assert result == [] and not target.exists()


def test_prepared_autoregressive_forward_dynamics_batch_is_handed_over_as_supplied(tmp_path: Path) -> None:
    """legacy inference.py:4335-4434 (generate_batch): an autoregressive sample's supplied forward_dynamics batch -- the
    camera-navigation benchmark's dataset batch -- is the loop's input; ``_camera_geometry`` leaves the finalized copy only
    under kv_cache_frustum_path and the caller's own dict is never changed."""
    from cosmos_framework.inference.preprocessing.ar_requests import SuppliedARBatch

    executor = RecordingPipeline(_snapshot(tmp_path))
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            config=SimpleNamespace(video_temporal_causal=True, sound_gen=False),
        ),
    )
    owner = Inferencer.from_executor(cast(Any, executor))
    built = OmniSampleOverrides(
        name="navigation",
        output_dir=tmp_path / "navigation",
        prompt="Move forward.",
        aspect_ratio="1,1",
        num_frames=93,
        seed=71,
        prompt_upsampling=False,
    ).build_sample(model_config=owner.settings)
    frustum = tmp_path / "camera_batch.json"
    frustum.write_text(json.dumps({"pose_source": "camera_batch"}))
    geometry = {"c2w": torch.eye(4).repeat(61, 1, 1), "fps": 30.0}

    def raw() -> dict[str, Any]:
        return {
            "ai_caption": ["Move forward."],
            "video": torch.zeros(1, 3, 61, 16, 16, dtype=torch.uint8),
            "action": torch.zeros(1, 60, 64),
            "_camera_geometry": [geometry],
        }

    interactive = {"autoregressive": True, "action_condition": True}
    data = raw()
    prepared = owner._prepare_supplied_batch([built.model_copy(update=interactive)], data, executor)
    (supplied,) = prepared["action_inputs"]
    assert isinstance(supplied, SuppliedARBatch) and supplied.batch is prepared["supplied_data"]
    assert supplied.num_frames == 61 and supplied.camera_geometry is None
    assert supplied.batch["_camera_geometry"] == [geometry]  # no frustum field: the key is not read
    assert prepared["action_batches"] == []  # nothing for the bidirectional generate call

    data = raw()
    sample = built.model_copy(update={**interactive, "kv_cache_frustum_path": frustum})
    prepared = owner._prepare_supplied_batch([sample], data, executor)
    (supplied,) = prepared["action_inputs"]
    assert "_camera_geometry" not in supplied.batch  # popped from the finalized copy, never packed for the model
    assert supplied.camera_geometry["fps"] == 30.0 and torch.equal(supplied.camera_geometry["c2w"], geometry["c2w"])
    assert data["_camera_geometry"] == [geometry] and isinstance(data["video"], torch.Tensor)  # the caller's dict

    assert owner._prepare_supplied_batch([built], raw(), executor)["action_inputs"] == []  # bidirectional sample
    plain = built.model_copy(update={"autoregressive": True})  # supplied text2video: the request loop, as before
    assert owner._prepare_supplied_batch([plain], raw(), executor)["action_inputs"] == []


def test_prepared_forward_dynamics_batch_accepts_the_legacy_builders_nested_media(tmp_path: Path) -> None:
    """legacy action.py:368 / interactive.py:177 build ``[[video]] * batch_size`` and ``[[action]] * batch_size``; the
    model stacks the one-item inner list. A caller's list is not unbound by ``_finalize_data_batch``, so the supplied
    autoregressive batch and the image-conditioned source both read the sample's clip from that inner item."""
    from cosmos_framework.inference.preprocessing.ar_requests import SuppliedARBatch

    executor = RecordingPipeline(_snapshot(tmp_path))
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            config=SimpleNamespace(video_temporal_causal=True, sound_gen=False),
        ),
    )
    owner = Inferencer.from_executor(cast(Any, executor))
    built = OmniSampleOverrides(
        name="navigation",
        output_dir=tmp_path / "navigation",
        prompt="Move forward.",
        aspect_ratio="1,1",
        num_frames=93,
        seed=71,
        prompt_upsampling=False,
    ).build_sample(model_config=owner.settings)
    clip = torch.full((3, 61, 16, 16), 255, dtype=torch.uint8)
    clip[:, 1:] = 0  # the first frame alone is white
    data = {"ai_caption": ["Move forward."], "video": [[clip]], "action": [[torch.zeros(60, 64)]]}
    interactive = {"autoregressive": True, "action_condition": True}

    prepared = owner._prepare_supplied_batch([built.model_copy(update=interactive)], data, executor)
    (supplied,) = prepared["action_inputs"]
    assert isinstance(supplied, SuppliedARBatch) and supplied.num_frames == 61
    assert supplied.batch["video"][0][0] is clip and data["video"][0][0] is clip  # handed over as the caller built it
    assert prepared["images"] == [None]

    # An image-conditioned sample (the path names the mode; a prepared batch never opens it).
    image_conditioning = {"condition_frame_indexes_vision": [0], "vision_path": tmp_path / "first.png"}
    conditioned = built.model_copy(update={**interactive, **image_conditioning})
    prepared = owner._prepare_supplied_batch([conditioned], data, executor)
    (image,) = prepared["images"]
    assert image.shape == (3, 16, 16) and image.dtype == torch.float32 and bool((image == 1.0).all())
    (supplied,) = prepared["action_inputs"]
    assert supplied.num_frames == 61


def test_prepared_batch_returns_empty_without_loading_or_writing(tmp_path: Path) -> None:
    owner = Inferencer("missing-published-repo", device="cpu")
    assert owner.generate_prepared_batch([], {}) == []
    assert list(tmp_path.iterdir()) == []


def test_prepared_batch_propagates_generation_errors_even_with_keep_going(tmp_path: Path) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            config=SimpleNamespace(video_temporal_causal=False, sound_gen=False),
            decode=lambda latent: latent,
        ),
    )

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("prepared model failed")

    setattr(executor, "generate_samples_from_batch", fail)
    owner = Inferencer.from_executor(cast(Any, executor))
    sample = OmniSampleOverrides(name="raw", output_dir=tmp_path / "raw", prompt="cube", num_frames=1).build_sample(
        model_config=owner.settings
    )
    with pytest.raises(RuntimeError, match="prepared model failed"):
        owner.generate_prepared_batch([sample], {"ai_caption": ["cube"]}, keep_going=True)


def test_resolution_shift_table_matches_source_t_without_new_2b_defaults() -> None:
    assert OmniSampleOverrides._RESOLUTION_SHIFT_DEFAULTS == {
        ("8B", "256"): 3.0,
        ("8B", "480"): 5.0,
        ("8B", "720"): 10.0,
        ("8B", "768"): 10.0,
        ("32B", "256"): 5.0,
        ("32B", "480"): 5.0,
        ("32B", "720"): 5.0,
        ("32B", "768"): 5.0,
    }


@pytest.mark.parametrize(
    "base",
    ["projects/cosmos3/cosmos3/configs/base/config.py", "cosmos_framework/configs/base/config.py"],
)
def test_transfer_default_config_selects_an_existing_canonical_interactive_root(base: str) -> None:
    setup = OmniSetupOverrides(
        checkpoint_path="s3://bucket/experiment/checkpoints/iter_12/model",
        config_file=base,
        experiment="causal_8b_sf_dmd_transfer_example",
        use_torch_compile=False,
    )
    setup.checkpoint_type = CheckpointType.DCP
    setup._apply_sf_dmd_transfer_setup_contract()
    assert setup.config_file == "cosmos_framework/configs/base/experiment/interactive/config.py"
    assert Path(__file__).parents[1].joinpath("configs/base/experiment/interactive/config.py").is_file()


@pytest.mark.parametrize("mode, frames", [("text2image", 1), ("text2video", 9), ("image2video", 9)])
def test_sample_data_keeps_shared_placeholder_rng_and_built_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, frames: int
) -> None:
    executor = _BatchPipeline(_snapshot(tmp_path))
    owner = Inferencer.from_executor(cast(Any, executor))
    image_path = tmp_path / "condition.png"
    Image.new("RGB", (301, 193), (17, 91, 203)).save(image_path)
    sample = OmniSampleOverrides(
        name="resident",
        output_dir=tmp_path / "chosen",
        model_mode=ModelMode(mode),
        prompt="A cube",
        num_frames=frames,
        resolution="256",
        aspect_ratio="1,1",
        seed=42,
        vision_path=str(image_path) if mode == "image2video" else None,
    ).build_sample(model_config=owner.settings)
    original = sample.model_dump(mode="json")
    torch.manual_seed(142)
    expected = owner._prepare_batch(
        [sample],
        executor,
        owner.settings,
        SimpleNamespace(input_caption_key="ai_caption"),
        writer=True,
        padding=False,
        collect_data=True,
    )["data_batches"][0]
    expected_rng = torch.get_rng_state()

    def unexpected(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("sample_data must not rebuild, shard, expand or generate the sample")

    monkeypatch.setattr(inferencer, "_build_samples", unexpected)
    monkeypatch.setattr(owner, "_plan_batches", unexpected)
    monkeypatch.setattr(owner, "_pad_batches", unexpected)
    torch.manual_seed(142)
    actual = owner.sample_data(sample)
    assert actual.keys() == expected.keys()
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(actual["t5_text_embeddings"], expected["t5_text_embeddings"])
    key = "images" if frames == 1 else "video"
    assert len(actual[key]) == 1 and torch.equal(actual[key][0], expected[key][0])
    assert actual["ai_caption"] == expected["ai_caption"]
    assert sample.model_dump(mode="json") == original
    assert executor.calls == [] and not sample.output_dir.exists()
    if mode == "image2video":
        assert actual["sequence_plan"] == expected["sequence_plan"]
        assert actual["_prompt_upsampling_images"][0].tobytes() == expected["_prompt_upsampling_images"][0].tobytes()
    else:
        assert "_prompt_upsampling_images" not in actual


@pytest.mark.parametrize("upsampling", [False, True])
def test_sample_data_supplies_original_image_to_prepared_native_upsampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upsampling: bool
) -> None:
    from cosmos_framework.inference.postprocessing import debug_data
    from cosmos_framework.inference.preprocessing.images import load_conditioning_image_pixels
    from cosmos_framework.inference.services import prompt_upsampling as native

    executor: Any = RecordingPipeline(_snapshot(tmp_path))
    pipeline = SimpleNamespace(
        input_caption_key="ai_caption",
        input_video_key="video",
        input_image_key="images",
        config=SimpleNamespace(video_temporal_causal=False, sound_gen=False),
        net=SimpleNamespace(language_model=SimpleNamespace(visual=object())),
        decode=lambda latent: latent,
    )
    executor.pipeline = pipeline
    owner = Inferencer.from_executor(executor)
    image_path = tmp_path / "condition.png"
    pixels = np.arange(193 * 301 * 3, dtype=np.uint32).reshape(193, 301, 3).astype(np.uint8)
    Image.fromarray(pixels, mode="RGB").save(image_path)
    sample = OmniSampleOverrides(
        name="native",
        output_dir=tmp_path / "chosen",
        model_mode=ModelMode.IMAGE2VIDEO,
        prompt="A red cube moves",
        num_frames=9,
        resolution="256",
        aspect_ratio="1,1",
        seed=42,
        vision_path=str(image_path),
        prompt_upsampling=upsampling,
        prompt_upsampler_seed=17,
    ).build_sample(model_config=owner.settings)

    def no_reconstruction(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("The original image loader must provide the VLM image explicitly")

    monkeypatch.setattr(debug_data, "_prompt_upsampling_image", no_reconstruction)
    raw = owner.sample_data(sample)
    expected = load_conditioning_image_pixels(image_path, 256, 256).permute(1, 2, 0).numpy()
    assert len(raw["_prompt_upsampling_images"]) == len(raw["sequence_plan"]) == 1
    assert np.array_equal(np.asarray(raw["_prompt_upsampling_images"][0]), expected)
    original_caption = list(raw["ai_caption"])
    calls: list[dict[str, Any]] = []

    def upsample(model: Any, captions: list[str], **options: Any) -> list[str]:
        assert model is pipeline and captions == original_caption
        assert options["task"] == "i2v" and options["seed"] == 17
        assert np.array_equal(np.asarray(options["images"][0]), expected)
        calls.append(options)
        return ['{"description":"An expanded red cube"}']

    monkeypatch.setattr(native, "upsample_captions", upsample)

    def generate(data: dict[str, Any], **options: Any) -> Any:
        assert options["upsample_task"] == ("i2v" if upsampling else None)
        expanded = native._maybe_apply_prompt_upsampling(
            pipeline, data, **{name: value for name, value in options.items() if name.startswith("upsample_")}
        )
        assert expanded["ai_caption"] == (
            ['{"description":"An expanded red cube"}'] if upsampling else original_caption
        )
        return {"vision": [torch.zeros(1, 3, 9, 256, 256, dtype=torch.bfloat16)]}

    executor.generate_samples_from_batch = generate
    assert owner.generate_prepared_batch([sample], raw, save_outputs=False) == []
    assert len(calls) == int(upsampling)
    assert raw["ai_caption"] == original_caption and not sample.output_dir.exists()


@pytest.mark.parametrize("entry", ["file", "runner"])
@pytest.mark.parametrize("frames", [1, 9])
@pytest.mark.parametrize("upsampling", [False, True])
def test_published_requests_keep_the_prepared_batch_sampling_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, entry: str, frames: int, upsampling: bool
) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            config=SimpleNamespace(video_temporal_causal=False, sound_gen=False),
            net=SimpleNamespace(language_model=SimpleNamespace(visual=object())),
            decode=lambda latent: latent,
        ),
    )

    def original_sampling(data: dict[str, Any], **options: Any) -> dict[str, list[torch.Tensor]]:
        calls.append((data, options))
        return {"vision": [torch.full((1, 3, frames, 256, 256), 0.125, dtype=torch.bfloat16)]}

    def unexpected(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Published requests must keep the prepared entry's original sampling and upsampling")

    setattr(executor, "generate_samples_from_batch", original_sampling)
    monkeypatch.setattr(executor, "generate", unexpected)
    monkeypatch.setattr(inferencer, "apply_native_prompt_upsampling", unexpected)
    owner = Inferencer.from_executor(cast(Any, executor))
    request_file = _request(
        tmp_path,
        model_mode="text2image" if frames == 1 else "text2video",
        num_frames=frames,
        aspect_ratio="1,1",
        seed=37,
        num_steps=3,
        guidance=1.75,
        shift=2.5,
        prompt_upsampling=upsampling,
    )
    requests = OmniSampleOverrides.from_files([request_file])
    before = [request.model_dump(mode="json") for request in requests]
    output = tmp_path / "output"
    results = (
        owner.run([request_file], output)
        if entry == "file"
        else runner.run_inference([request_file], output, device="cpu", pipeline=cast(Any, executor))
    )
    assert len(results) == len(calls) == 1 and results[0].status == "success"
    data, options = calls[0]
    assert data["num_frames"].tolist() == [frames]
    pixels = (data["images"] if frames == 1 else data["video"])[0]
    assert pixels.shape[-2:] == (256, 256)
    if frames > 1:
        assert pixels.shape[-3] == frames
    assert options["seed"] == [37] and options["n_sample"] == 1
    assert options["num_steps"] == 3 and options["guidance"] == 1.75 and options["shift"] == 2.5
    assert options["upsample_task"] == (("t2i" if frames == 1 else "t2v") if upsampling else None)
    assert [request.model_dump(mode="json") for request in requests] == before
    receipt = json.loads((output / "sample/sample_args.json").read_text())
    assert receipt["output_dir"] == str(output / "sample") and receipt["num_frames"] == frames


@pytest.mark.parametrize("entry", ["file", "requests"])
@pytest.mark.parametrize("snapshotless", [False, True])
def test_video_edit_first_frame_reaches_original_batch_without_overwriting_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, entry: str, snapshotless: bool
) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    view = _view(executor)
    if snapshotless:
        del executor.snapshot
    source = torch.linspace(-1, 1, 3 * 9 * 32 * 32).reshape(3, 9, 32, 32).to(torch.bfloat16)
    pixels = (np.arange(32 * 32 * 3) % 251).astype(np.uint8).reshape(32, 32, 3)
    edited_path = tmp_path / "edited.png"
    Image.fromarray(pixels).save(edited_path)
    clip = tmp_path / "source.mp4"
    clip.write_bytes(b"source decoding is replaced with the deterministic tensor")
    monkeypatch.setattr(inferencer, "load_video_editing_source", lambda *args, **kwargs: source.clone())
    monkeypatch.setattr(inferencer, "_save_vision", lambda video, path, **kwargs: [path])
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            config=SimpleNamespace(video_temporal_causal=False, sound_gen=False),
            decode=lambda latent: latent,
        ),
    )
    calls: list[dict[str, Any]] = []

    def sample(data: dict[str, Any], **options: Any) -> dict[str, list[torch.Tensor]]:
        calls.append(data)
        assert options["seed"] == [17]
        return {"vision": [torch.zeros(1, 3, 9, 32, 32)]}

    def unexpected(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Edited frame zero must use the source and target tensors of the original batch entry")

    setattr(executor, "generate_samples_from_batch", sample)
    monkeypatch.setattr(executor, "generate", unexpected)
    owner = Inferencer.from_executor(cast(Any, executor), config_view=view if snapshotless else None)
    request = _request(
        tmp_path,
        model_mode="video2video",
        prompt=None,
        editing_instruction="Make the ball blue.",
        vision_path=str(clip),
        edited_first_frame_path=str(edited_path),
        num_frames=9,
        seed=17,
    )
    output = tmp_path / "output"
    results = (
        owner.run([request], output)
        if entry == "file"
        else owner.generate_requests(OmniSampleOverrides.from_files([request]), output)
    )
    assert len(results) == len(calls) == 1 and results[0].status == "success"
    data = calls[0]
    assert len(data["video"]) == 2
    torch.testing.assert_close(data["video"][0][0], source, rtol=0, atol=0)
    target = data["video"][1]
    expected = (torch.from_numpy(pixels).permute(2, 0, 1).float() / 127.5 - 1).to(torch.bfloat16)
    torch.testing.assert_close(target[0, :, 0], expected, rtol=0, atol=0)
    assert torch.count_nonzero(target[:, :, 1:]).item() == 0
    assert data["sequence_plan"][0].condition_frame_indexes_vision == [0]
    assert data["sequence_plan"][0].share_vision_temporal_positions is True
    assert data["num_vision_items_per_sample"] == [2]


@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize(
    "revision,offline", [(None, True), ("requested-revision", True), ("requested-revision", False)]
)
def test_hf_factory_applies_selection_before_registered_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, resolved: bool, revision: str | None, offline: bool
) -> None:
    import huggingface_hub

    overrides = OmniSetupOverrides(
        checkpoint_path="Cosmos3-Nano", output_dir=tmp_path / "out", dp_shard_size=1, cp_size=1, cfgp_size=1
    )
    build = OmniSetupOverrides.build_setup
    setup = build(overrides, world_size=1, local_world_size=1, device_memory_bytes=10**12)
    before = setup.model_dump(mode="json")
    monkeypatch.setattr(
        OmniSetupOverrides,
        "build_setup",
        lambda value: build(value, world_size=1, local_world_size=1, device_memory_bytes=10**12),
    )
    hf = setup.checkpoint_hf
    assert hf is not None
    downloaded: list[dict[str, Any]] = []
    constructed: list[tuple[Any, dict[str, Any]]] = []
    snapshot = tmp_path / "hub-snapshot"
    (snapshot / hf.subdirectory).mkdir(parents=True)

    def download(**kwargs: Any) -> str:
        downloaded.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(
        OmniSetupArgs,
        "download_checkpoint",
        lambda self: pytest.fail("The unqualified download must not precede revision/offline selection"),
    )
    monkeypatch.setattr(
        runner,
        "Inferencer",
        lambda source, **kwargs: constructed.append((source, kwargs)) or SimpleNamespace(),
    )
    owner = runner.create_inferencer(setup if resolved else overrides, revision=revision, local_files_only=offline)
    assert len(downloaded) == len(constructed) == 1
    call = downloaded[0]
    assert call["repo_id"] == hf.repository and call["repo_type"] == hf.repository_type.value
    assert call["revision"] == (hf.revision if revision is None else revision)
    assert call["local_files_only"] is offline
    assert constructed[0][0] == snapshot / hf.subdirectory
    prefix = hf.subdirectory.rstrip("/") + "/" if hf.subdirectory else ""
    assert call["allow_patterns"] == [prefix + pattern for pattern in (hf.include or ("*",))]
    assert call["ignore_patterns"] == [prefix + pattern for pattern in hf.exclude]
    assert isinstance(owner._setup_args, OmniSetupArgs) and owner._setup_args.checkpoint_hf is not None
    assert owner._setup_args.checkpoint_hf.revision == call["revision"]
    assert setup.model_dump(mode="json") == before


@pytest.mark.parametrize("save_outputs", [False, True])
def test_prepared_padding_enters_generation_without_output_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, save_outputs: bool
) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    calls: list[Any] = []
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            config=SimpleNamespace(video_temporal_causal=False, sound_gen=False),
            decode=lambda latent: latent,
        ),
    )

    def generate(data: dict[str, Any], **kwargs: Any) -> Any:
        calls.append(data)
        return {"vision": [torch.zeros(1, 3, 1, 256, 256, dtype=torch.bfloat16)]}

    setattr(executor, "generate_samples_from_batch", generate)
    owner = Inferencer.from_executor(cast(Any, executor))
    target = tmp_path / "unused-output"
    sample = (
        OmniSampleOverrides(
            name="resident",
            output_dir=target,
            prompt="cube",
            num_frames=1,
            seed=7,
            prompt_upsampling=False,
        )
        .build_sample(model_config=owner.settings)
        .model_copy(update={"name": "padding", "output_dir": None})
    )
    monkeypatch.chdir(tmp_path)
    result = owner.generate_prepared_batch(
        [sample],
        {"ai_caption": ["cube"], "video": torch.zeros(1, 3, 1, 256, 256)},
        save_outputs=save_outputs,
    )
    assert len(calls) == 1 and result == []
    assert sample.output_dir is None and not target.exists()
    assert not (tmp_path / "setup_args.json").exists() and not (tmp_path / "inference_config.json").exists()
    assert not list(tmp_path.glob("**/vision.*"))


def test_prepared_native_upsampling_refuses_multiple_replicas_before_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executor = RecordingPipeline(_snapshot(tmp_path))
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            config=SimpleNamespace(video_temporal_causal=False, sound_gen=False),
            decode=lambda latent: latent,
        ),
    )
    calls: list[Any] = []
    setattr(executor, "generate_samples_from_batch", lambda *args, **kwargs: calls.append(args) or {"vision": []})
    owner = Inferencer.from_executor(cast(Any, executor))
    owner.dp_shard_size = owner.cp_size = owner.cfgp_size = 1
    sample = OmniSampleOverrides(
        name="resident",
        output_dir=tmp_path / "out",
        prompt="cube",
        num_frames=9,
        seed=7,
        prompt_upsampling=True,
    ).build_sample(model_config=owner.settings)
    assert sample.native_prompt_upsampling
    monkeypatch.setattr(inferencer, "_rank_world_size", lambda: (0, 2))
    monkeypatch.setattr(inferencer, "_init_distributed", lambda: None)
    with pytest.raises(ValueError, match="Native prompt upsampling needs one replica"):
        owner.generate_prepared_batch([sample], {"ai_caption": ["cube"]}, save_outputs=False)
    assert calls == []


def test_inference_observer_excludes_warmup_and_reports_each_measured_pass(tmp_path: Path) -> None:
    from contextlib import contextmanager

    executor = RecordingPipeline(_snapshot(tmp_path))
    owner = Inferencer.from_executor(cast(Any, executor))
    owner.use_torch_compile = False
    events = []

    @contextmanager
    def observe(device: torch.device, qualified: bool):
        events.append(("start", str(device), qualified, len(executor.calls)))
        yield
        events.append(("end", str(device), qualified, len(executor.calls)))

    owner.inference_context = observe
    results = owner.run([_request(tmp_path)], tmp_path / "out", warmup=1, num_iterations=2, benchmark=True)

    assert events == [
        ("start", "cpu", True, 1),
        ("end", "cpu", True, 2),
        ("start", "cpu", True, 2),
        ("end", "cpu", True, 3),
    ]
    assert results[0].status == "success"
    assert results[0].outputs[0].files == [tmp_path / "out/sample/vision.jpg"]
    assert Image.open(results[0].outputs[0].files[0]).size == (256, 256)


def test_inference_observer_closes_before_output_encoding(tmp_path: Path) -> None:
    from contextlib import contextmanager

    executor = RecordingPipeline(_snapshot(tmp_path))
    owner = Inferencer.from_executor(cast(Any, executor))
    owner.use_torch_compile = False
    output = tmp_path / "out/sample/vision.jpg"
    events = []

    @contextmanager
    def observe(device: torch.device, qualified: bool):
        events.append(("start", str(device), qualified, output.exists()))
        yield
        events.append(("end", str(device), qualified, output.exists()))

    owner.inference_context = observe
    results = owner.run([_request(tmp_path)], tmp_path / "out")

    assert events == [("start", "cpu", True, False), ("end", "cpu", True, False)]
    assert results[0].outputs[0].files == [output]
    assert Image.open(output).size == (256, 256)


def test_compiled_inference_is_reported_unqualified(tmp_path: Path) -> None:
    from contextlib import contextmanager

    executor = RecordingPipeline(_snapshot(tmp_path))
    owner = Inferencer.from_executor(cast(Any, executor))
    owner.use_torch_compile = True
    events = []

    @contextmanager
    def observe(device: torch.device, qualified: bool):
        events.append((str(device), qualified))
        yield

    owner.inference_context = observe
    results = owner.run([_request(tmp_path)], tmp_path / "out")

    assert events == [("cpu", False)]
    assert results[0].outputs[0].files == [tmp_path / "out/sample/vision.jpg"]
    assert Image.open(results[0].outputs[0].files[0]).size == (256, 256)


def test_inference_failure_exits_observer_and_preserves_workload_error(tmp_path: Path) -> None:
    from contextlib import contextmanager

    class FailingPipeline(RecordingPipeline):
        def generate(self, captions: list[str], **kwargs: Any) -> list[torch.Tensor]:
            raise RuntimeError("generation failed")

    executor = FailingPipeline(_snapshot(tmp_path))
    owner = Inferencer.from_executor(cast(Any, executor))
    owner.use_torch_compile = False
    events = []

    @contextmanager
    def observe(device: torch.device, qualified: bool):
        events.append(("start", str(device), qualified))
        try:
            yield
        finally:
            events.append(("end", str(device), qualified))

    owner.inference_context = observe
    with pytest.raises(ValueError) as error:
        owner.run([_request(tmp_path)], tmp_path / "out")

    assert str(error.value) == "Error generating sample 'sample': generation failed"
    assert str(error.value.__cause__) == "generation failed"
    assert events == [("start", "cpu", True), ("end", "cpu", True)]
    assert (tmp_path / "out/sample/vision.jpg").exists() is False


def test_unsupported_reasoner_reports_unqualified_work(tmp_path: Path) -> None:
    from contextlib import contextmanager

    executor = RecordingPipeline(_snapshot(tmp_path))
    owner = Inferencer.from_executor(cast(Any, executor))
    owner.use_torch_compile = False
    events = []

    @contextmanager
    def observe(device: torch.device, qualified: bool):
        events.append((str(device), qualified))
        yield

    owner.inference_context = observe
    results = owner.run([_request(tmp_path, model_mode="reasoner")], tmp_path / "out")

    assert events == [("cpu", False)]
    assert results[0].outputs[0].files == [tmp_path / "out/sample/reasoner_text.txt"]
    assert (tmp_path / "out/sample/reasoner_text.txt").read_text() == "a blue cube"
