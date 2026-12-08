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

"""The resident-caller facade delegates every step to the route and keeps the legacy surface."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.inference.pipelines import omni
from cosmos_framework.inference.pipelines.omni import OmniInference
from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupArgs

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Inferencer:
    def __init__(self) -> None:
        self.calls: list[Any] = []
        self.executor = SimpleNamespace(pipeline=SimpleNamespace(config="cfg"))
        self.guardrails = None
        self._timer = None

    def generate_prepared_batch(self, samples, data_batch, *, save_outputs=True, **options):
        assert options == {"profile": False, "warmup": 0, "num_iterations": 1}
        self.calls.append(("generate_prepared_batch", list(samples), data_batch, save_outputs))
        return [f"out:{s}" for s in samples]

    def iter_batches(self, requests, *, max_model_len=None, max_num_seqs=1):
        self.calls.append(("iter_batches", list(requests), max_model_len, max_num_seqs))
        yield list(requests), {"batch": True}

    def get_timer_results(self):
        return {"all": {}, "average": {}}

    def _get_timer(self, name):
        self.calls.append(("timer", name))
        return torch.no_grad()


def test_facade_is_the_setup_inference_class() -> None:
    # The resident callers reach the facade through the setup's own hook: setup.get_inference_cls().create(setup).
    assert OmniSetupArgs.get_inference_cls() is OmniInference


def test_stand_in_construction_matches_the_legacy_object(monkeypatch: pytest.MonkeyPatch) -> None:
    # The benchmarks' tests build the legacy object with keyword stand-ins and with object.__new__ + model assignment.
    model = SimpleNamespace(
        config=SimpleNamespace(resolution="480"), parallel_dims=SimpleNamespace(cp_size=2, cfgp_size=1)
    )
    pipe = OmniInference(setup_args=SimpleNamespace(debug=False), model=model, guardrails=None, _timer=None)
    assert pipe.model_config is model.config
    assert pipe.get_timer_results() is None
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert (pipe.replica_size, pipe.num_replicas, pipe.replica_id, pipe.index_in_replica) == (2, 2, 1, 1)
    assert not pipe.should_process_sample(SimpleNamespace(output_dir=Path("x")))
    bare = object.__new__(OmniInference)
    bare.model = SimpleNamespace(config="c")
    assert bare.model_config == "c"
    # A bare-model handle adopts the model as the route's executor (the mock-model tests of the benchmarks).
    route = pipe.inferencer
    assert route.executor.pipeline is model and route._setup_args is pipe.setup_args
    assert str(route.device) == "cpu"
    assert pipe.inferencer is route
    # The stand-in's mesh and config become the route's parallelism and config view (no preset re-derivation).
    assert (route.dp_shard_size, route.cp_size, route.cfgp_size) == (1, 2, 1)
    view = route._view()
    assert view["model"]["config"]["resolution"] == "480"
    assert view["model"]["config"]["precision"] == "bfloat16" and view["job_name"] == "resident"
    assert route.executor.dtype == torch.bfloat16


def test_view_from_model_mirrors_the_batch_keys_and_defaults(tmp_path: Path) -> None:
    model = SimpleNamespace(
        config=SimpleNamespace(
            resolution="256",
            vlm_config=SimpleNamespace(model_name="q"),
            tokenizer=SimpleNamespace(temporal_compression_factor=4),
        ),
        input_caption_key="caption",
        input_video_key="video",
    )
    view = omni._view_from_model(model, torch.float16)
    config = view["model"]["config"]
    assert config["input_caption_key"] == "caption" and config["input_video_key"] == "video"
    assert config["precision"] == "float16" and config["vlm_config"] == {"model_name": "q", "use_system_prompt": False}
    assert config["tokenizer"] == {"temporal_compression_factor": 4}
    from omegaconf import OmegaConf

    node_model = SimpleNamespace(config=OmegaConf.create({"resolution": "720", "vlm_config": {"model_name": "q"}}))
    assert omni._view_from_model(node_model, torch.bfloat16)["model"]["config"]["vlm_config"] == {
        "model_name": "q",
        "use_system_prompt": False,
    }


def test_generate_batch_and_generate_delegate_to_the_route(monkeypatch: pytest.MonkeyPatch) -> None:
    route = _Inferencer()
    setup = SimpleNamespace(max_model_len=None, max_num_seqs=4)
    pipe = OmniInference(setup_args=setup, model=route.executor.pipeline, inferencer=route)
    monkeypatch.setattr(omni, "OmniSampleArgs", object)  # accept the plain stand-ins below
    outputs = pipe.generate_batch(["a", "b"], {"k": 1}, save_outputs=False)
    assert outputs == ["out:a", "out:b"]
    assert route.calls[-1] == ("generate_prepared_batch", ["a", "b"], {"k": 1}, False)
    assert pipe.generate(["c"]) == ["out:c"]
    assert route.calls[-2] == ("iter_batches", ["c"], None, 4)
    assert route.calls[-1] == ("generate_prepared_batch", ["c"], {"batch": True}, True)
    assert pipe.get_timer_results() == {"all": {}, "average": {}}
    with pipe._get_timer("x"):
        pass
    assert route.calls[-1] == ("timer", "x")


def test_create_loads_through_the_route_and_patching_create_is_honoured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    route = _Inferencer()
    seen: list[Any] = []

    def fake_create_inferencer(setup: Any) -> Any:
        seen.append(setup)
        return route

    import cosmos_framework.inference.runner as runner

    monkeypatch.setattr(runner, "create_inferencer", fake_create_inferencer)
    setup = SimpleNamespace(output_dir=tmp_path)
    monkeypatch.setattr(omni, "OmniSetupArgs", SimpleNamespace)
    pipe = OmniInference.create(setup)
    assert seen == [setup]
    assert pipe.model is route.executor.pipeline and pipe.inferencer is route

    class Sub(OmniInference):
        @classmethod
        def _create(cls, setup_args, /, **kwargs):
            inference = super()._create(setup_args, **kwargs)
            inference.model.tagged = True
            return inference

    assert Sub.create(setup).model.tagged is True


def test_save_data_is_the_route_writer(tmp_path: Path) -> None:
    files = OmniInference.save_data(
        {"vision": torch.zeros(2), "meta": {"a": 1}, "action_processing_record": object()},
        output_dir=tmp_path,
        output_name="sample",
    )
    assert sorted(f.name for f in files) == ["sample.pickle", "sample.safetensors"]


def test_create_loads_a_published_checkpoint_as_the_first_run_would(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A lazily loading route object is loaded eagerly with the run's own sequence and bookkeeping."""
    from cosmos_framework.inference import inferencer as route
    from cosmos_framework.inference.loading import compile as compile_module
    from cosmos_framework.inference.loading import pipeline as pipeline_module
    from cosmos_framework.inference.preprocessing import ar_requests

    calls: dict[str, Any] = {}
    # A publication without the reasoner's visual tower: the load is the pre-existing call (no ``include_visual``).
    snapshot = SimpleNamespace(path=tmp_path / "snap", family="qwen3_vl", weight_map={})
    view = {"model": {"config": {"resolution": "480", "dtype": "bf16"}}}
    monkeypatch.setattr(route, "_rank_world_size", lambda: (0, 1))
    monkeypatch.setattr(route, "_model_memory_bytes", lambda path: 7)
    monkeypatch.setattr(route, "_setup_parallelism", lambda **kw: SimpleNamespace(dp_shard_size=1))
    monkeypatch.setattr(route, "_resolve_parallelism", lambda **kw: (1, 2, 1))
    monkeypatch.setattr(route, "resolve_public_model", lambda path: f"resolved:{path}")
    monkeypatch.setattr(
        route.DiffusersSnapshot,
        "from_pretrained",
        classmethod(lambda cls, src, **kw: calls.setdefault("snapshot", (src, kw)) and snapshot),
    )
    monkeypatch.setattr(route, "_request_view", lambda snap, config_file: view)
    monkeypatch.setattr(route, "_inference_dtype", lambda config: torch.bfloat16)
    monkeypatch.setattr(ar_requests, "student_for_run", lambda config, *, root_config: None)
    monkeypatch.setattr(
        compile_module,
        "compile_config_from_switches",
        lambda **kw: calls.setdefault("compile", kw) and "compile-config",
    )
    loaded = SimpleNamespace(pipeline=SimpleNamespace(config="cfg", parallel_dims=None), device="cpu")
    monkeypatch.setattr(
        pipeline_module, "load_mot_inference", lambda path, **kw: calls.setdefault("load", (path, kw)) and loaded
    )

    inferencer = route.Inferencer("nvidia/Cosmos3-Nano", device="cpu")
    import cosmos_framework.inference.runner as runner

    monkeypatch.setattr(runner, "create_inferencer", lambda setup: inferencer)
    monkeypatch.setattr(omni, "OmniSetupArgs", SimpleNamespace)
    setup = SimpleNamespace(
        output_dir=tmp_path,
        use_vae_decode_compile=False,
        use_vae_encode_compile=False,
        use_taehv_super_decoder=False,
        use_separate_pipeline_vision_decode_gpu=False,
        diffusion_cache=False,
        sample_overrides=SimpleNamespace(resolution="480", aspect_ratio="16,9"),
    )
    pipe = OmniInference.create(setup)
    assert pipe.model is loaded.pipeline and pipe.inferencer is inferencer
    assert calls["snapshot"] == ("resolved:nvidia/Cosmos3-Nano", {"revision": None, "local_files_only": False})
    assert calls["load"][0] == snapshot.path
    assert calls["load"][1] == {
        "device": "cpu",
        "dtype": torch.bfloat16,
        "local_files_only": True,
        "dp_shard_size": 1,
        "cp_size": 2,
        "cfgp_size": 1,
        "compile_config": "compile-config",
    }
    assert calls["compile"]["cp_size"] == 2 and calls["compile"]["dp_shard_size"] == 1
    assert inferencer.executor is loaded and inferencer._executor_supplied is False
    assert inferencer._active_view is view
    assert inferencer._loaded_codec_settings == (route.VisionCodecOptions(), None)


def test_resident_load_records_the_geometry_every_later_batch_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review finding (tracked change): with a VAE compile switch on, the eager load recorded ("480", "16,9", "480") while the
    first generate_batch ran with (None, None, "480") and raised RECONFIGURED_CODEC_MESSAGE. The route now owns the
    eager load and generate_prepared_batch forwards the setup's sample overrides, so both sides see one geometry."""
    from cosmos_framework.inference import inferencer as route
    from cosmos_framework.inference.loading import compile as compile_module
    from cosmos_framework.inference.loading import pipeline as pipeline_module
    from cosmos_framework.inference.preprocessing import ar_requests

    snapshot = SimpleNamespace(path=tmp_path / "snap", family="qwen3_vl", weight_map={})
    view = {"model": {"config": {"resolution": "480", "dtype": "bf16"}}}
    monkeypatch.setattr(route, "_rank_world_size", lambda: (0, 1))
    monkeypatch.setattr(route, "_model_memory_bytes", lambda path: 7)
    monkeypatch.setattr(route, "_setup_parallelism", lambda **kw: SimpleNamespace(dp_shard_size=1))
    monkeypatch.setattr(route, "_resolve_parallelism", lambda **kw: (1, 1, 1))
    monkeypatch.setattr(route, "resolve_public_model", lambda path: path)
    monkeypatch.setattr(route.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, src, **kw: snapshot))
    monkeypatch.setattr(route, "_request_view", lambda snap, config_file: view)
    monkeypatch.setattr(route, "_inference_dtype", lambda config: torch.bfloat16)
    monkeypatch.setattr(ar_requests, "student_for_run", lambda config, *, root_config: None)
    monkeypatch.setattr(compile_module, "compile_config_from_switches", lambda **kw: "compile-config")
    loads: list[dict[str, Any]] = []
    loaded = SimpleNamespace(pipeline=SimpleNamespace(config="cfg", parallel_dims=None), device="cpu")
    monkeypatch.setattr(pipeline_module, "load_mot_inference", lambda path, **kw: loads.append(kw) or loaded)

    inferencer = route.Inferencer("nvidia/Cosmos3-Nano", device="cpu")
    import cosmos_framework.inference.runner as runner

    monkeypatch.setattr(runner, "create_inferencer", lambda setup: inferencer)
    monkeypatch.setattr(omni, "OmniSetupArgs", SimpleNamespace)
    monkeypatch.setattr(omni, "OmniSampleArgs", object)
    setup = SimpleNamespace(
        output_dir=tmp_path,
        use_vae_decode_compile=False,
        use_vae_encode_compile=True,
        use_taehv_super_decoder=False,
        use_separate_pipeline_vision_decode_gpu=False,
        diffusion_cache=False,
        sample_overrides=SimpleNamespace(resolution="480", aspect_ratio="16,9"),
        # the run options generate_prepared_batch forwards from the setup
        keep_going=False,
        skip_invalid_samples=False,
        guardrails=False,
        offload_guardrail_models=False,
        max_model_len=None,
        max_num_seqs=1,
        use_batched_cfg=False,
        debug=False,
        profile=False,
        benchmark=False,
        warmup=0,
        num_iterations=1,
        diffusion_cache_thresh=None,
        diffusion_cache_residual_order=None,
        diffusion_cache_max_consecutive_cached=None,
    )
    pipe = OmniInference.create(setup)
    assert pipe.inferencer is inferencer

    expected_codec = route.VisionCodecOptions(use_vae_encode_compile=True)
    assert inferencer._loaded_codec_settings == (expected_codec, ("480", "16,9", "480"))
    assert loads[0]["sample_resolution"] == "480" and loads[0]["model_resolution"] == "480"

    # the resident caller's first batch: the run receives the setup's sample overrides and recomputes the same geometry
    inferencer._setup_args = setup
    seen: dict[str, Any] = {}

    def fake_run(*args: Any, **kwargs: Any) -> list[Any]:
        seen.update(kwargs)
        return []

    monkeypatch.setattr(inferencer, "_run", fake_run)
    pipe.generate_batch([SimpleNamespace(num_outputs=1, output_dir=tmp_path)], {"x": 1})
    assert seen["sample_overrides"] is setup.sample_overrides
    assert seen["use_vae_encode_compile"] is True and seen["use_vae_decode_compile"] is False
    requested = route.VisionCodecOptions(
        use_vae_decode_compile=seen["use_vae_decode_compile"],
        use_vae_encode_compile=seen["use_vae_encode_compile"],
        use_taehv_super_decoder=seen["use_taehv_super_decoder"],
        use_separate_pipeline_vision_decode_gpu=seen["use_separate_pipeline_vision_decode_gpu"],
    )
    requested_geometry = route._codec_geometry(seen["sample_overrides"], view["model"]["config"]["resolution"])
    assert (requested, requested_geometry if requested.compiles else None) == inferencer._loaded_codec_settings


@pytest.mark.parametrize(
    "family, shard, expected",
    [
        ("qwen3_vl", "vision_encoder/model.safetensors", True),  # Nano, Super
        ("qwen3_vl", "transformer/model.safetensors", False),  # a publication without the tower's shards
        ("nemotron", "vision_encoder/model.safetensors", False),  # Edge never had the reasoner's tower
    ],
)
def test_resident_load_builds_the_visual_tower_a_publication_bundles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, family: str, shard: str, expected: bool
) -> None:
    """The original built the tower with every Nano / Super load (``include_visual: true`` in the registry document),
    so its resident handle answered reasoner media and native I2V upsampling. The eager load knows no request."""
    from cosmos_framework.inference import inferencer as route
    from cosmos_framework.inference.loading import compile as compile_module
    from cosmos_framework.inference.loading import pipeline as pipeline_module
    from cosmos_framework.inference.preprocessing import ar_requests

    snapshot = SimpleNamespace(path=tmp_path / "snap", family=family, weight_map={"visual.proj.weight": shard})
    view = {"model": {"config": {"resolution": "480", "dtype": "bf16"}}}
    monkeypatch.setattr(route, "_rank_world_size", lambda: (0, 1))
    monkeypatch.setattr(route, "_model_memory_bytes", lambda path: 7)
    monkeypatch.setattr(route, "_setup_parallelism", lambda **kw: SimpleNamespace(dp_shard_size=1))
    monkeypatch.setattr(route, "_resolve_parallelism", lambda **kw: (1, 1, 1))
    monkeypatch.setattr(route, "resolve_public_model", lambda path: path)
    monkeypatch.setattr(route.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, src, **kw: snapshot))
    monkeypatch.setattr(route, "_request_view", lambda snap, config_file: view)
    monkeypatch.setattr(route, "_inference_dtype", lambda config: torch.bfloat16)
    monkeypatch.setattr(ar_requests, "student_for_run", lambda config, *, root_config: None)
    monkeypatch.setattr(compile_module, "compile_config_from_switches", lambda **kw: "compile-config")
    loads: list[dict[str, Any]] = []
    loaded = SimpleNamespace(pipeline=SimpleNamespace(config="cfg", parallel_dims=None), device="cpu")
    monkeypatch.setattr(pipeline_module, "load_mot_inference", lambda path, **kw: loads.append(kw) or loaded)

    inferencer = route.Inferencer("nvidia/Cosmos3-Nano", device="cpu")
    import cosmos_framework.inference.runner as runner

    monkeypatch.setattr(runner, "create_inferencer", lambda setup: inferencer)
    monkeypatch.setattr(omni, "OmniSetupArgs", SimpleNamespace)
    setup = SimpleNamespace(
        output_dir=tmp_path,
        use_vae_decode_compile=False,
        use_vae_encode_compile=False,
        use_taehv_super_decoder=False,
        use_separate_pipeline_vision_decode_gpu=False,
        diffusion_cache=False,
        sample_overrides=SimpleNamespace(resolution="480", aspect_ratio="16,9"),
    )
    pipe = OmniInference.create(setup)
    assert pipe.model is loaded.pipeline and len(loads) == 1
    # Without the tower the keyword is absent (the pre-existing call), never False.
    assert loads[0].get("include_visual", True) is True
    assert ("include_visual" in loads[0]) is expected


def test_open_bimanual_session_delegates_to_the_session_owner_and_batches_wait_for_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The public ``pipe.open_bimanual_session()`` method hands the facade to the repository's session owner; while
    the session it returns is live, the batch entry refuses to run (the session owns the cached decoder)."""
    import sys
    import types
    import weakref

    route = _Inferencer()
    setup = SimpleNamespace(max_model_len=None, max_num_seqs=4)
    pipe = OmniInference(setup_args=setup, model=route.executor.pipeline, inferencer=route)
    monkeypatch.setattr(omni, "OmniSampleArgs", object)
    calls: list[dict[str, Any]] = []

    class _Session:
        closed = False

        def close(self) -> None:
            self.closed = True

    def open_bimanual_session(handle: Any, **kwargs: Any) -> _Session:
        assert handle is pipe
        calls.append(kwargs)
        session = _Session()
        handle.model._active_bimanual_session = weakref.ref(session)
        return session

    owner = types.ModuleType("cosmos_framework.inference.bimanual_session")
    owner.open_bimanual_session = open_bimanual_session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, owner.__name__, owner)


    session = pipe.open_bimanual_session(vision_path=tmp_path / "initial.png", prompt="move the cup", seed=3)
    assert calls == [
        {
            "vision_path": tmp_path / "initial.png",
            "prompt": "move the cup",
            "domain_name": "agibotworld",
            "fps": 30,
            "seed": 3,
            "resolution": "480",
        }
    ]
    with pytest.raises(RuntimeError, match="active Bimanual session"):
        pipe.generate_batch(["a"], {"k": 1}, save_outputs=False)
    with pytest.raises(RuntimeError, match="active Bimanual session"):
        pipe.open_bimanual_session(vision_path=tmp_path / "initial.png", prompt="again")
    session.close()
    assert pipe.generate_batch(["a"], {"k": 1}, save_outputs=False) == ["out:a"]
