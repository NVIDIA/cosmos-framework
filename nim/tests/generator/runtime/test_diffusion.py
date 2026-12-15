# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Generator adapter contracts."""

import asyncio
import json
import os
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pytriton")
pytest.importorskip("vllm_omni")
from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.generator.runtime import diffusion
from cosmos3_serving.generator.runtime.diffusion import (
    Cosmos3OmniDiffusion,
    _action_to_list,
    _extract_visual_frames,
    _read_action_output,
)
from cosmos3_serving.generator.schemas import model_frame_count
from PIL import Image


def grouped_config(
    *,
    cfg_size=1,
    tp_size=1,
    ulysses_size=1,
    dp_replicas=1,
    enable_vae_parallelism=False,
    offload_mode="none",
    unified_memory=False,
):
    """The parts of ``GeneratorConfig`` that ``build_omni`` reads."""
    return SimpleNamespace(
        core=SimpleNamespace(model_variant="nano"),
        multiview_engine_env={},
        model=SimpleNamespace(model_path="/tmp/model"),
        parallelism=SimpleNamespace(
            cfg_size=cfg_size, tp_size=tp_size, ulysses_size=ulysses_size, dp_replicas=dp_replicas
        ),
        acceleration=SimpleNamespace(
            enable_torch_compile=False,
            enable_vae_parallelism=enable_vae_parallelism,
            vae_spatial_temporal_chunk_size=None,
            vae_fast_path="lossless",
            max_sequence_length=4096,
            cache_backend=None,
            cache_config=None,
            linear_backend=None,
            attention_backend=None,
            diffusion_attention_config=None,
        ),
        memory=SimpleNamespace(offload_mode=offload_mode, unified_memory=unified_memory),
    )


@pytest.mark.parametrize("nested", [False, True])
def test_canonical_multiview_lidar_output_is_staged(tmp_path, monkeypatch, nested):
    import torch
    from safetensors.numpy import load_file

    metadata = {
        "multiview": {"cameras": ["camera_front_wide_120fov"], "frames_per_view": 1},
        "lidar": {"fps": 10, "num_frames": 1, "shape": [1, 3, 1, 128, 1800]},
    }
    raw = SimpleNamespace(
        images=[np.zeros((1, 1, 2, 2, 3), dtype=np.float32)],
        multimodal_output={"metadata": metadata,
                           "lidar": torch.zeros((1, 3, 1, 128, 1800), dtype=torch.float32)},
    )
    output = SimpleNamespace(request_output=raw) if nested else raw
    path = tmp_path / "lidar.safetensors"

    def write_blob(blob):
        path.write_bytes(blob)
        return str(path)

    monkeypatch.setattr(diffusion, "write_media_file", write_blob)
    extracted = diffusion._extract_visual_metadata(output)
    diffusion._stage_lidar_output(output, extracted)
    assert extracted["multiview"] == metadata["multiview"]
    assert extracted["lidar"]["path"] == str(path)
    assert load_file(path)["frames"].shape == (3, 1, 128, 1800)


def test_lidar_metadata_without_payload_fails():
    output = SimpleNamespace(images=[np.zeros((1, 1, 2, 2, 3))],
                             multimodal_output={"metadata": {"lidar": {"fps": 10}}})
    with pytest.raises(RuntimeError, match="no LiDAR payload"):
        diffusion._stage_lidar_output(output, diffusion._extract_visual_metadata(output))


def _tiny_request(seed):
    return {
        "model_mode": "text2image",
        "input_path": "",
        "prompt": "a park",
        "negative_prompt": "",
        "height": 2,
        "width": 2,
        "num_frames": 1,
        "num_inference_steps": 1,
        "guidance_scale": 4.0,
        "flow_shift": 10.0,
        "seed": seed,
        "fps": 24.0,
    }


async def _generate_tiny_image(component, seed):
    frames, _, _ = await component.generate_diffusion(data=_tiny_request(seed))
    return frames


def _tiny_output(seed):
    return [SimpleNamespace(images=[Image.new("RGB", (2, 2), color=(seed, 0, 0))])]


class _AsyncOmni:
    async def check_health(self):
        pass

    async def generate(self, *, prompt, sampling_params_list, output_modalities):
        yield _tiny_output(sampling_params_list[0].seed)[0]


def test_shared_diffusion_engine_keeps_concurrent_results_with_their_callers():
    async def scenario():
        ready = asyncio.Event()

        class InterleavedOmni(_AsyncOmni):
            started = 0

            async def generate(self, *, prompt, sampling_params_list, output_modalities):
                self.started += 1
                if self.started == 8:
                    ready.set()
                await ready.wait()
                yield _tiny_output(sampling_params_list[0].seed)[0]

        component = Cosmos3OmniDiffusion(InterleavedOmni(), 0, max_sequence_length=8192)
        return await asyncio.wait_for(
            asyncio.gather(*(_generate_tiny_image(component, seed) for seed in range(8))),
            timeout=5,
        )

    results = asyncio.run(scenario())
    assert [int(frames[0, 0, 0, 0]) for frames in results] == list(range(8))


def test_distinct_diffusion_engines_can_generate_in_parallel():
    async def scenario():
        started = [asyncio.Event(), asyncio.Event()]

        class IndependentOmni(_AsyncOmni):
            async def generate(self, *, prompt, sampling_params_list, output_modalities):
                seed = sampling_params_list[0].seed
                started[seed].set()
                await started[1 - seed].wait()
                yield _tiny_output(seed)[0]

        components = [Cosmos3OmniDiffusion(IndependentOmni(), i, max_sequence_length=8192)
                      for i in range(2)]
        return await asyncio.wait_for(
            asyncio.gather(*(_generate_tiny_image(components[i], i) for i in range(2))),
            timeout=5,
        )

    results = asyncio.run(scenario())
    assert [int(frames[0, 0, 0, 0]) for frames in results] == [0, 1]


def test_generation_error_allows_later_requests_on_the_same_replica():
    failure = ValueError("invalid conditioning")

    class FailingOnceOmni(_AsyncOmni):
        async def generate(self, *, prompt, sampling_params_list, output_modalities):
            seed = sampling_params_list[0].seed
            yield _tiny_output(seed)[0]
            if seed == 0:
                raise failure

    async def scenario():
        component = Cosmos3OmniDiffusion(FailingOnceOmni(), 0, max_sequence_length=8192)

        def inputs(seed):
            return [{"request_json": np.array([json.dumps(_tiny_request(seed)).encode()])}]

        with pytest.raises(ValueError) as raised:
            await component(inputs(0))
        assert raised.value is failure
        results = await component(inputs(1))
        assert len(results) == 1
        result = results[0]
        frames_path = Path(result["output_frames_path"].item().decode())
        try:
            assert int(np.load(frames_path, allow_pickle=False)[0, 0, 0, 0]) == 1
        finally:
            frames_path.unlink()
        assert json.loads(result["action_json"].item()) is None
        assert json.loads(result["policy_json"].item()) is None

    asyncio.run(scenario())


def test_failed_engine_health_prevents_generation():
    failure = RuntimeError("engine unavailable")

    class UnhealthyOmni(_AsyncOmni):
        async def check_health(self):
            raise failure

        async def generate(self, **kwargs):
            pytest.fail("An unhealthy engine must not receive a request")
            yield

    component = Cosmos3OmniDiffusion(UnhealthyOmni(), 0, max_sequence_length=8192)
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(_generate_tiny_image(component, 0))
    assert raised.value is failure


def test_request_cancellation_reaches_engine_and_allows_later_requests():
    async def scenario():
        started, cleaned_up = asyncio.Event(), asyncio.Event()

        class CancellableOmni(_AsyncOmni):
            async def generate(self, *, prompt, sampling_params_list, output_modalities):
                seed = sampling_params_list[0].seed
                if seed == 0:
                    started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        cleaned_up.set()
                yield _tiny_output(seed)[0]

        component = Cosmos3OmniDiffusion(CancellableOmni(), 0, max_sequence_length=8192)
        request = asyncio.create_task(_generate_tiny_image(component, 0))
        await asyncio.wait_for(started.wait(), timeout=5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert cleaned_up.is_set()
        assert int((await _generate_tiny_image(component, 1))[0, 0, 0, 0]) == 1

    asyncio.run(scenario())


def test_action_output_normalizes_shape_and_metadata():
    output = SimpleNamespace(
        custom_output={
            "action": np.array([[[1.0, 2.0], [3.0, 4.0]]]),
            "raw_action_dim": 2,
            "action_mode": "policy",
            "domain_id": 7,
        }
    )

    action, action_only = _read_action_output(output)

    assert action == {
        "data": [[1.0, 2.0], [3.0, 4.0]],
        "shape": [2, 2],
        "dtype": "float32",
        "raw_action_dim": 2,
        "action_mode": "policy",
        "domain_id": 7,
    }
    assert not action_only
    with pytest.raises(ValueError, match=r"expected a \[T, D\]"):
        _action_to_list(np.zeros((1, 1, 1, 1)))


def test_action_output_can_be_ignored_without_validating_metadata():
    output = SimpleNamespace(
        multimodal_output={
            "actions": object(),
            "metadata": {"common": {"action_only_output": False}},
        }
    )

    assert _read_action_output(output, include_action=False) == (None, False)


def test_action_only_output_is_detected_without_visual_data():
    output = SimpleNamespace(
        images=[],
        multimodal_output={
            "actions": np.zeros((1, 32, 8), dtype=np.float32),
            "metadata": {
                "actions": {
                    "raw_action_dim": 8,
                    "action_mode": "policy",
                    "domain_id": 8,
                },
                "common": {"action_only_output": True},
            },
        },
    )

    action, action_only = _read_action_output(output)

    assert action_only
    assert action["shape"] == [32, 8]


def test_action_output_supports_wrapped_private_multimodal_payload():
    output = SimpleNamespace(
        multimodal_output={
            "metadata": {
                "video": {"fps": 24.0},
                "common": {"action_only_output": False},
            }
        },
        request_output=SimpleNamespace(
            _multimodal_output=MappingProxyType(
                {
                    "actions": np.array([[[5.0, 6.0]]]),
                    "metadata": MappingProxyType(
                        {
                            "actions": MappingProxyType(
                                {
                                    "raw_action_dim": 2,
                                    "action_mode": "inverse_dynamics",
                                    "domain_id": 4,
                                }
                            ),
                            "common": MappingProxyType(
                                {"action_only_output": True}
                            ),
                        }
                    ),
                }
            )
        )
    )

    action, action_only = _read_action_output(output)

    assert action == {
        "data": [[5.0, 6.0]],
        "shape": [1, 2],
        "dtype": "float32",
        "raw_action_dim": 2,
        "action_mode": "inverse_dynamics",
        "domain_id": 4,
    }
    assert action_only


def test_action_output_supports_mapping_wrappers_and_private_fallback():
    output = MappingProxyType(
        {
            "request_output": MappingProxyType(
                {
                    "multimodal_output": object(),
                    "_multimodal_output": {
                        "actions": np.array([[[7.0, 8.0]]]),
                        "metadata": {
                            "actions": {
                                "raw_action_dim": 2,
                                "action_mode": "policy",
                                "domain_id": 3,
                            }
                        },
                    },
                }
            )
        }
    )

    action, _ = _read_action_output(output)

    assert action["data"] == [[7.0, 8.0]]


def test_canonical_action_output_takes_precedence_over_legacy_fields():
    output = SimpleNamespace(
        multimodal_output={
            "actions": np.array([[[9.0, 10.0]]]),
            "metadata": {
                "actions": {
                    "raw_action_dim": 2,
                    "action_mode": "policy",
                    "domain_id": 9,
                },
                "common": {"action_only_output": True},
            },
        },
        custom_output={
            "action": np.array([[[1.0, 2.0]]]),
            "raw_action_dim": 2,
            "action_mode": "inverse_dynamics",
            "domain_id": 1,
            "action_only_output": False,
        },
    )

    action, action_only = _read_action_output(output)

    assert action["data"] == [[9.0, 10.0]]
    assert action["domain_id"] == 9
    assert action_only


def test_canonical_action_output_requires_complete_metadata():
    output = SimpleNamespace(
        multimodal_output={
            "actions": np.array([[[1.0, 2.0]]]),
            "metadata": {"actions": {"raw_action_dim": 2}},
        }
    )

    with pytest.raises(
        RuntimeError,
        match="missing required fields: action_mode, domain_id",
    ):
        _read_action_output(output)


@pytest.mark.parametrize("video_dtype", [np.float32, np.uint8])
def test_visual_output_distinguishes_image_and_video_contracts(video_dtype):
    image = Image.new("RGB", (3, 2), color=(1, 2, 3))
    image_frames = _extract_visual_frames(
        SimpleNamespace(images=[image]),
        is_t2i=True,
    )
    assert image_frames.shape == (1, 2, 3, 3)
    assert image_frames.dtype == np.uint8

    video = np.zeros((1, 4, 2, 3, 3), dtype=video_dtype)
    video_frames = _extract_visual_frames(
        SimpleNamespace(images=[video]),
        is_t2i=False,
    )
    assert video_frames.shape == (4, 2, 3, 3)
    assert video_frames.dtype == video_dtype

    with pytest.raises(RuntimeError, match="exactly one image"):
        _extract_visual_frames(
            SimpleNamespace(images=[image, image]),
            is_t2i=True,
        )


@pytest.mark.parametrize(
    "output",
    [
        MappingProxyType({"images": [Image.new("RGB", (3, 2))]}),
        MappingProxyType(
            {
                "images": [],
                "request_output": MappingProxyType(
                    {"images": [Image.new("RGB", (3, 2))]}
                ),
            }
        ),
    ],
)
def test_visual_output_supports_direct_and_nested_mapping_wrappers(output):
    image_frames = _extract_visual_frames(output, is_t2i=True)

    assert image_frames.shape == (1, 2, 3, 3)
    assert image_frames.dtype == np.uint8


def test_diffusion_reports_request_timing():
    component = Cosmos3OmniDiffusion(_AsyncOmni(), 3, max_sequence_length=8192)
    request = [{"request_json": np.array([json.dumps(_tiny_request(1)).encode()])}]
    result = asyncio.run(component(request))[0]
    Path(result["output_frames_path"].item().decode()).unlink()

    timing = json.loads(result["metadata_json"].item())["timing"]
    assert timing["diffusion_replica"] == 3
    assert timing["steps"] == 1
    assert timing["video_decode"] == 0.0
    assert timing["total"] >= timing["omni"] >= 0.0


@pytest.mark.parametrize(
    ("offload_mode", "expected_keyword", "dp_replicas"),
    [
        ("model", "enable_cpu_offload", 1),
        ("layer", "enable_layerwise_offload", 2),
    ],
)
def test_engine_factory_maps_offload_mode(
    monkeypatch, offload_mode, expected_keyword, dp_replicas
):
    captured = {}

    def fake_omni(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(shutdown=lambda: None)

    monkeypatch.setattr(diffusion, "AsyncOmni", fake_omni)
    cfg = grouped_config(dp_replicas=dp_replicas, offload_mode=offload_mode)

    diffusion.build_omni(cfg, 0)

    assert captured[expected_keyword] is True
    assert captured.get("distributed_executor_backend") == (
        "mp" if dp_replicas > 1 else None
    )
    assert captured["enable_multithread_weight_load"] is False
    assert captured["num_weight_load_threads"] == 1


@pytest.mark.parametrize(
    ("enabled", "cfg_size", "tp_size", "ulysses_size", "expected_size"),
    [
        (True, 1, 1, 1, None),
        (False, 1, 1, 1, None),
        (True, 1, 2, 1, 2),
        (True, 2, 1, 4, 8),
        (False, 2, 1, 4, None),
    ],
)
def test_engine_factory_maps_vae_parallelism(
    monkeypatch,
    enabled,
    cfg_size,
    tp_size,
    ulysses_size,
    expected_size,
):
    captured = {}

    def fake_omni(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(shutdown=lambda: None)

    monkeypatch.setattr(diffusion, "AsyncOmni", fake_omni)
    cfg = grouped_config(
        cfg_size=cfg_size,
        tp_size=tp_size,
        ulysses_size=ulysses_size,
        enable_vae_parallelism=enabled,
    )

    diffusion.build_omni(cfg, 0)

    if expected_size is None:
        assert "vae_parallel_mode" not in captured
        assert "vae_patch_parallel_size" not in captured
    else:
        assert captured["vae_parallel_mode"] == "spatial_shard_width"
        assert captured["vae_patch_parallel_size"] == expected_size


_OMNI_CASES = [
    pytest.param(
        "t2i-custom",
        dict(image="", video="", frames=1, steps=17, guidance=2.5, flow=4.5, seed=9, fps=23.976),
        None,
        None,
        {"modalities": ["image"]},
        {},
        [],
        id="t2i-custom-sampling",
    ),
    pytest.param(
        "t2v-custom",
        dict(image="", video="", frames=26, steps=21, guidance=5.5, flow=8.0, seed=10, fps=30.0),
        None,
        None,
        {},
        {},
        [],
        id="t2v-custom-sampling",
    ),
    pytest.param(
        "i2v",
        dict(image="IMAGE", video="", frames=33, steps=35, guidance=6.0, flow=10.0, seed=11, fps=24.0),
        None,
        None,
        {"multi_modal_data": "image"},
        {},
        [],
        id="i2v-image-conditioning",
    ),
    pytest.param(
        "v2v-first",
        dict(image="", video="source.mp4", frames=33, steps=35, guidance=6.0, flow=10.0, seed=12, fps=24.0),
        None,
        {"condition_frame_indexes_vision": [0, 2], "condition_video_keep": "first"},
        {"multi_modal_data": "video"},
        {"condition_frame_indexes_vision": [0, 2], "condition_video_keep": "first"},
        [("source.mp4", 9, "first")],
        id="v2v-first",
    ),
    pytest.param(
        "v2v-last",
        dict(image="", video="source.mp4", frames=33, steps=35, guidance=6.0, flow=10.0, seed=13, fps=24.0),
        None,
        {"condition_frame_indexes_vision": [1, 3], "condition_video_keep": "last"},
        {"multi_modal_data": "video"},
        {"condition_frame_indexes_vision": [1, 3], "condition_video_keep": "last"},
        [("source.mp4", 13, "last")],
        id="v2v-last",
    ),
    pytest.param(
        "transfer-single",
        dict(image="", video="source.mp4", frames=33, steps=50, guidance=3.0, flow=10.0, seed=14, fps=30.0),
        None,
        {
            "edge": {"control_path": "edge.mp4", "control_weight": 0.25}, "control_guidance": 1.5,
            "num_video_frames_per_chunk": 33, "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0, "resolution": "480", "max_frames": 33,
        },
        {"multi_modal_data": "video"},
        {
            "edge": {"control": ["edge.mp4-frame"], "control_weight": 0.25}, "control_guidance": 1.5,
            "num_video_frames_per_chunk": 33, "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0, "resolution": "480", "max_frames": 33,
        },
        [("source.mp4", 33, "first"), ("edge.mp4", 33, "first")],
        id="transfer-single-precomputed",
    ),
    pytest.param(
        "transfer-multi",
        dict(image="", video="", frames=33, steps=50, guidance=3.0, flow=10.0, seed=15, fps=30.0),
        None,
        {
            "edge": {"control_path": "edge.mp4", "control_weight": 0.25},
            "depth": {"control_path": "depth.mp4"},
            "seg": {"control_path": "seg.mp4"},
            "control_guidance": 1.5, "num_video_frames_per_chunk": 33,
            "num_conditional_frames": 1, "num_first_chunk_conditional_frames": 0,
            "resolution": "480", "max_frames": 33,
        },
        {},
        {
            "edge": {"control": ["edge.mp4-frame"], "control_weight": 0.25},
            "depth": {"control": ["depth.mp4-frame"]},
            "seg": {"control": ["seg.mp4-frame"]},
            "control_guidance": 1.5, "num_video_frames_per_chunk": 33,
            "num_conditional_frames": 1, "num_first_chunk_conditional_frames": 0,
            "resolution": "480", "max_frames": 33,
        },
        [("edge.mp4", 33, "first"), ("depth.mp4", 33, "first"), ("seg.mp4", 33, "first")],
        id="transfer-multi-control",
    ),
    pytest.param(
        "transfer-derived",
        dict(image="", video="source.mp4", frames=33, steps=50, guidance=3.0, flow=10.0, seed=16, fps=30.0),
        None,
        {
            "edge": {"preset_edge_threshold": "high"},
            "blur": {"preset_blur_strength": "medium"}, "control_guidance": 1.5,
            "num_video_frames_per_chunk": 33, "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0, "resolution": "480", "max_frames": 33,
        },
        {"multi_modal_data": "video"},
        {
            "edge": {"preset_edge_threshold": "high"},
            "blur": {"preset_blur_strength": "medium"}, "control_guidance": 1.5,
            "num_video_frames_per_chunk": 33, "num_conditional_frames": 1,
            "num_first_chunk_conditional_frames": 0, "resolution": "480", "max_frames": 33,
        },
        [("source.mp4", 33, "first")],
        id="transfer-derived-edge-blur",
    ),
    pytest.param(
        "transfer-wsm",
        dict(
            image="",
            video="",
            frames=3,
            steps=4,
            guidance=1.0,
            flow=1.0,
            seed=17,
            fps=24.0,
        ),
        None,
        {"wsm": {"control_path": "wsm.mp4"}},
        {},
        {"wsm": None},
        [("wsm.mp4", 3, "first")],
        id="transfer-wsm-padding",
    ),
    pytest.param(
        "forward",
        dict(image="IMAGE", video="", frames=5, steps=30, guidance=1.0, flow=10.0, seed=17, fps=10.0),
        {
            "action_mode": "forward_dynamics", "domain_name": "av", "domain_id": 1,
            "action_chunk_size": 4, "raw_action_dim": 9,
            "action_space": "joint_pos", "image_size": "480",
            "action": [[0.0] * 9] * 4,
        },
        None,
        {"multi_modal_data": "image"},
        {
            "action_mode": "forward_dynamics", "domain_name": "av", "domain_id": 1,
            "action_chunk_size": 4, "raw_action_dim": 9,
            "action_space": "joint_pos", "image_size": "480",
            "action": [[0.0] * 9] * 4,
        },
        [],
        id="forward-dynamics",
    ),
    pytest.param(
        "policy",
        dict(image="IMAGE", video="", frames=5, steps=30, guidance=1.0, flow=10.0, seed=18, fps=10.0),
        {
            "action_mode": "policy", "domain_name": "av", "domain_id": 1,
            "action_chunk_size": 4, "raw_action_dim": 9,
            "action_space": "joint_pos", "image_size": "480",
            "history_length": 2, "use_state": True, "observation": {"state": [1.0]},
        },
        None,
        {"multi_modal_data": "image"},
        {
            "action_mode": "policy", "domain_name": "av", "domain_id": 1,
            "action_chunk_size": 4, "raw_action_dim": 9,
            "action_space": "joint_pos", "image_size": "480",
            "history_length": 2, "use_state": True, "observation": {"state": [1.0]},
        },
        [],
        id="policy-state-observation",
    ),
    pytest.param(
        "inverse",
        dict(image="", video="source.mp4", frames=5, steps=30, guidance=1.0, flow=10.0, seed=19, fps=10.0),
        {
            "action_mode": "inverse_dynamics", "domain_name": "bridge_orig_lerobot",
            "domain_id": 7, "action_chunk_size": 4, "raw_action_dim": 10,
            "action_space": "joint_pos", "image_size": "480",
        },
        None,
        {"multi_modal_data": "video"},
        {
            "action_mode": "inverse_dynamics", "domain_name": "bridge_orig_lerobot",
            "domain_id": 7, "action_chunk_size": 4, "raw_action_dim": 10,
            "action_space": "joint_pos", "image_size": "480",
        },
        [("source.mp4", 5, "first")],
        id="inverse-dynamics",
    ),
    pytest.param(
        "nano-droid",
        dict(image="IMAGE", video="", frames=33, steps=4, guidance=3.0, flow=5.0, seed=20, fps=15.0),
        {
            "action_mode": "policy", "domain_name": "droid_lerobot", "domain_id": 8,
            "action_chunk_size": 32, "raw_action_dim": 8, "action_space": "joint_pos",
            "image_size": "480", "action_fps": 15.0, "history_length": 1,
            "use_state": True, "observation": {"joint": [0.0] * 8},
            "resolution": "480", "image_height": 540, "image_width": 640,
            "conditioning_fps": 15.0, "num_inference_steps": 4,
            "guidance_scale": 3.0, "flow_shift": 5.0, "seed": 20,
        },
        None,
        {"multi_modal_data": "image"},
        {
            "action_mode": "policy", "domain_name": "droid_lerobot", "domain_id": 8,
            "action_chunk_size": 32, "raw_action_dim": 8, "action_space": "joint_pos",
            "image_size": "480", "action_fps": 15.0, "history_length": 1,
            "use_state": True, "observation": {"joint": [0.0] * 8},
            "resolution": "480", "image_height": 540, "image_width": 640,
            "conditioning_fps": 15.0, "num_inference_steps": 4,
            "guidance_scale": 3.0, "flow_shift": 5.0, "seed": 20,
        },
        [],
        id="nano-droid-action-only-policy",
    ),
    pytest.param(
        "four-t2i",
        dict(image="", video="", frames=1, steps=4, guidance=1.0, flow=1.0, seed=21, fps=24.0),
        None,
        None,
        {"modalities": ["image"]},
        {},
        [],
        id="four-step-t2i",
    ),
    pytest.param(
        "four-i2v",
        dict(image="IMAGE", video="", frames=33, steps=4, guidance=1.0, flow=1.0, seed=22, fps=24.0),
        None,
        None,
        {"multi_modal_data": "image"},
        {},
        [],
        id="four-step-i2v",
    ),
]


@pytest.mark.parametrize(
    "case_name,scalars,action_args,video_args,expected_prompt_keys,expected_specific_extras,expected_decodes",
    _OMNI_CASES,
)
def test_generate_diffusion_preserves_reviewed_omni_inputs(
    monkeypatch,
    tmp_path,
    case_name,
    scalars,
    action_args,
    video_args,
    expected_prompt_keys,
    expected_specific_extras,
    expected_decodes,
):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    image_path = tmp_path / "conditioning.png"
    Image.new("RGB", (4, 3), color=(7, 8, 9)).save(image_path)
    if scalars["image"]:
        scalars = {**scalars, "image": str(image_path)}

    decodes = []

    def fake_decode(path, *, max_frames, keep):
        decodes.append((path, max_frames, keep))
        if path == "wsm.mp4":
            return [
                Image.new("RGB", (2, 2), color=(index, 0, 0))
                for index in range(max_frames - 1)
            ]
        return [f"{path}-frame"]

    monkeypatch.setattr(diffusion, "decode_video_frames", fake_decode)
    captured = {}

    class FakeOmni(_AsyncOmni):
        async def generate(self, *, prompt, sampling_params_list, output_modalities):
            (sampling_params,) = sampling_params_list
            captured["prompt"] = prompt
            captured["sampling"] = sampling_params
            captured["output_modalities"] = output_modalities
            multimodal_output = {}
            action_only = False
            if action_args and action_args.get("action_mode") in {"policy", "inverse_dynamics"}:
                action_only = case_name == "nano-droid"
                multimodal_output = {
                    "actions": np.zeros((1, 2, 2), dtype=np.float32),
                    "metadata": {
                        "actions": {
                            "raw_action_dim": 2,
                            "action_mode": action_args["action_mode"],
                            "domain_id": action_args["domain_id"],
                        },
                        "common": {"action_only_output": action_only},
                    },
                }
            if action_only:
                images = []
            elif scalars["frames"] == 1:
                images = [Image.new("RGB", (2, 2), color=(1, 2, 3))]
            else:
                images = [
                    np.zeros(
                        (1, sampling_params.num_frames, 2, 2, 3),
                        dtype=np.float32,
                    )
                ]
            yield SimpleNamespace(
                images=images,
                multimodal_output=multimodal_output,
            )

    component = Cosmos3OmniDiffusion(
        FakeOmni(), 0, max_sequence_length=8192, transfer_attention_layout="dense"
    )

    if scalars["image"]:
        input_path = scalars["image"]
    else:
        input_path = scalars["video"]
    if scalars["frames"] == 1:
        model_mode = "text2image"
    elif action_args:
        model_mode = action_args["action_mode"]
    elif scalars["image"]:
        model_mode = "image2video"
    elif scalars["video"]:
        model_mode = "video2video"
    else:
        model_mode = "text2video"
    request = {
        "model_mode": model_mode,
        "prompt": "reviewed prompt",
        "negative_prompt": "reviewed negative",
        "input_path": input_path,
        "height": 480,
        "width": 832,
        "num_frames": scalars["frames"],
        "num_inference_steps": scalars["steps"],
        "guidance_scale": scalars["guidance"],
        "flow_shift": scalars["flow"],
        "seed": scalars["seed"],
        "fps": scalars["fps"],
        "action_args": action_args,
        "video_args": video_args,
    }
    visual_frames, _, _ = asyncio.run(component.generate_diffusion(data=request))

    prompt_payload = captured["prompt"]
    assert prompt_payload["prompt"] == "reviewed prompt"
    assert prompt_payload["negative_prompt"] == "reviewed negative"
    assert set(prompt_payload) == {"prompt", "negative_prompt", *expected_prompt_keys}
    assert captured["output_modalities"] == expected_prompt_keys.get("modalities")
    if expected_prompt_keys.get("modalities"):
        assert prompt_payload["modalities"] == ["image"]
    if expected_prompt_keys.get("multi_modal_data") == "image":
        image = prompt_payload["multi_modal_data"]["image"]
        assert isinstance(image, Image.Image)
        assert image.size == (4, 3) and image.getpixel((0, 0)) == (7, 8, 9)
    elif expected_prompt_keys.get("multi_modal_data") == "video":
        assert prompt_payload["multi_modal_data"]["video"] == [f"{scalars['video']}-frame"]

    sampling = captured["sampling"]
    assert isinstance(sampling, OmniDiffusionSamplingParams)
    assert sampling.height == 480
    assert sampling.width == 832
    assert sampling.num_frames == model_frame_count(scalars["frames"])
    assert sampling.num_inference_steps == scalars["steps"]
    assert sampling.guidance_scale == scalars["guidance"]
    assert sampling.seed == scalars["seed"]
    assert sampling.fps == scalars["fps"]
    assert sampling.max_sequence_length == 8192
    if case_name == "transfer-wsm":
        wsm_frames = sampling.extra_args["wsm"]["control"]
        assert len(wsm_frames) == 3
        assert wsm_frames[-1] is not wsm_frames[-2]
        assert wsm_frames[-1].getpixel((0, 0)) == wsm_frames[-2].getpixel((0, 0))
        expected_specific_extras = {
            **expected_specific_extras,
            "wsm": {"control": wsm_frames},
        }
    if scalars["frames"] > 1 and action_args is None:
        expected_specific_extras = {
            **expected_specific_extras,
            "preserve_uint8_video": True,
        }
    # Only transfer requests are pinned to the dense attention layout.
    if case_name.startswith("transfer"):
        expected_specific_extras = {
            **expected_specific_extras,
            "attention_layout": "dense",
        }
    assert sampling.extra_args == {
        "flow_shift": scalars["flow"],
        "max_sequence_length": 4096,
        "use_duration_template": False,
        "use_system_prompt": False,
        **expected_specific_extras,
    }
    assert decodes == expected_decodes
    if case_name == "nano-droid":
        assert visual_frames is None
    else:
        assert visual_frames.shape[0] == scalars["frames"]


def test_attention_strategy_reaches_omni_only_when_resolved(monkeypatch):
    captured = []
    monkeypatch.setattr(diffusion, "AsyncOmni", lambda **kwargs: captured.append(kwargs))
    dense = grouped_config()
    sparse = grouped_config()
    sparse.acceleration.diffusion_attention_config = {"layouts": {"dense": {"default": "dense"}}}
    diffusion.build_omni(dense, 0)
    diffusion.build_omni(sparse, 0)

    assert "diffusion_attention_config" not in captured[0]
    assert captured[1]["diffusion_attention_config"] == {"layouts": {"dense": {"default": "dense"}}}


@pytest.mark.parametrize("unified", [True, False])
def test_eager_weight_loader_is_disabled_only_on_unified_memory(monkeypatch, unified):
    captured = {}

    def fake_omni(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(shutdown=lambda: None)

    monkeypatch.setattr(diffusion, "AsyncOmni", fake_omni)
    diffusion.build_omni(grouped_config(unified_memory=unified), 0)

    assert captured.get("enable_multithread_weight_load") is (
        False if unified else None
    )


def test_frames_fall_back_to_the_temp_dir_when_scratch_writes_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(diffusion, "scratch_dir", lambda size: str(tmp_path / "missing"))
    frames = np.zeros((2, 3, 4, 3), dtype=np.uint8)
    path = Path(diffusion._write_frames_file(frames))
    try:
        assert path.parent == Path(diffusion.tempfile.gettempdir())
        np.testing.assert_array_equal(np.load(path), frames)
    finally:
        path.unlink()


@pytest.mark.parametrize("negative", ["", "blur and artifacts"])
def test_multiview_never_forwards_shared_negative(negative):
    camera = "camera_front_wide_120fov"
    class Engine(_AsyncOmni):
        async def generate(self, *, prompt, sampling_params_list, output_modalities):
            sampling = sampling_params_list[0]
            assert "negative_prompt" not in prompt
            assert getattr(sampling, "negative_prompt", None) is None
            assert sampling.extra_args.get("per_view_negative_prompt", "") == negative
            yield SimpleNamespace(
                images=[np.zeros((1, 201, 2, 2, 3), dtype=np.float32)],
                multimodal_output={"metadata": {"multiview": {
                    "cameras": [camera], "frames_per_view": 201,
                }}},
            )
    extra = {"multiview": {"views": [{"camera_key": camera, "prompt": "road"}]}, "wsm": {}}
    if negative:
        extra["per_view_negative_prompt"] = negative
    component = Cosmos3OmniDiffusion(Engine(), 0, max_sequence_length=4096)
    frames, _, metadata = asyncio.run(component.generate_diffusion(data={
        "model_mode": "text2video", "input_path": "", "prompt": "road",
        "negative_prompt": negative, "height": 480, "width": 832,
        "num_frames": 200, "num_inference_steps": 35, "guidance_scale": 6,
        "flow_shift": 10, "seed": 0, "fps": 30, "video_args": extra,
    }))
    assert frames.shape[0] == 200


def test_multiview_engine_metadata_cannot_replace_request_timing():
    camera = "camera_front_wide_120fov"

    class Engine(_AsyncOmni):
        async def generate(self, *, prompt, sampling_params_list, output_modalities):
            yield SimpleNamespace(
                images=[np.zeros((1, 201, 2, 2, 3), dtype=np.float32)],
                multimodal_output={"metadata": {
                    "timing": {"engine": 1.0},
                    "multiview": {"cameras": [camera], "frames_per_view": 201},
                }},
            )

    extra = {"multiview": {"views": [{"camera_key": camera, "prompt": "road"}]}, "wsm": {}}
    component = Cosmos3OmniDiffusion(Engine(), 3, max_sequence_length=4096)
    _, _, metadata = asyncio.run(component.generate_diffusion(data={
        "model_mode": "text2video", "input_path": "", "prompt": "road",
        "negative_prompt": "", "height": 480, "width": 832,
        "num_frames": 200, "num_inference_steps": 35, "guidance_scale": 6,
        "flow_shift": 10, "seed": 0, "fps": 30, "video_args": extra,
    }))
    assert metadata["timing"]["diffusion_replica"] == 3
    assert "engine" not in metadata["timing"]
    assert metadata["multiview"]["frames_per_view"] == 200


def multiview_config(*, num_gpus=1, profile="latency", offload="none", cfg=1, ulysses=1, tp=1, dp=1, **acceleration):
    return GeneratorConfig(
        core={"model_variant": "multiview", "num_gpus": num_gpus, "performance_profile": profile},
        memory={"offload_mode": offload},
        parallelism={"cfg_size": cfg, "ulysses_size": ulysses, "tp_size": tp, "dp_replicas": dp},
        acceleration=acceleration,
    ).resolve()


def build_with_fake_omni(config, monkeypatch):
    captured = {}
    monkeypatch.setattr(diffusion, "AsyncOmni", lambda **kwargs: captured.update(kwargs))
    diffusion.build_omni(config, 0)
    return captured


@pytest.mark.parametrize(
    ("cfg", "ulysses", "dp"),
    [(1, 1, 1), (2, 1, 1), (1, 2, 1), (2, 2, 1), (2, 4, 1), (1, 1, 2), (1, 1, 4), (1, 1, 8)],
)
def test_multiview_parallel_profile_reaches_omni(monkeypatch, cfg, ulysses, dp):
    config = multiview_config(
        num_gpus=cfg * ulysses * dp, profile="throughput" if dp > 1 else "latency", cfg=cfg, ulysses=ulysses, dp=dp
    )
    captured = build_with_fake_omni(config, monkeypatch)
    assert captured["model_class_name"] == "Cosmos3MultiviewPipeline"
    assert captured["cfg_parallel_size"] == cfg
    assert captured["ulysses_degree"] == ulysses
    assert captured["tensor_parallel_size"] == 1
    assert captured["cache_backend"] == "sea_cache"
    assert (captured.get("distributed_executor_backend") == "mp") == (dp > 1)
    assert "vae_parallel_mode" not in captured


@pytest.mark.parametrize("compile_enabled", [False, True])
@pytest.mark.parametrize(
    ("tp", "cfg", "ulysses", "dp"), [(1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2, 1), (2, 1, 1, 2)]
)
def test_multiview_layer_offload_reaches_omni(monkeypatch, compile_enabled, tp, cfg, ulysses, dp):
    config = multiview_config(
        num_gpus=tp * cfg * ulysses * dp,
        offload="layer",
        tp=tp,
        cfg=cfg,
        ulysses=ulysses,
        dp=dp,
        enable_torch_compile=compile_enabled,
    )
    captured = build_with_fake_omni(config, monkeypatch)
    assert captured["diffusion_offload_config"] == {"mode": "layer", "components": ["dit"]}
    assert captured["vae_use_tiling"] is True
    assert captured["diffusion_compile_dynamic"] is False
    assert captured["enforce_eager"] is not compile_enabled
    assert "enable_layerwise_offload" not in captured


@pytest.mark.parametrize("compile_enabled", [False, True])
def test_multiview_compile_is_regional_and_static(monkeypatch, compile_enabled):
    captured = build_with_fake_omni(multiview_config(enable_torch_compile=compile_enabled), monkeypatch)
    assert captured["enforce_eager"] is not compile_enabled
    if compile_enabled:
        assert captured["diffusion_compile_granularity"] == "regional"
        assert captured["diffusion_compile_dynamic"] is False
    else:
        assert "diffusion_compile_granularity" not in captured
    assert "vae_use_tiling" not in captured


def test_other_variants_use_the_standard_pipeline_and_drop_multiview_engine_env(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS", "8")
    with caplog.at_level("WARNING", logger=diffusion.logger.name):
        captured = build_with_fake_omni(GeneratorConfig().resolve(), monkeypatch)
    assert captured["model_class_name"] == "Cosmos3OmniDiffusersPipeline"
    assert "VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS" not in os.environ
    assert "Ignoring multiview-only settings: VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS" in caplog.text


def test_multiview_engine_env_defaults_yield_to_user_values_and_the_kernel_is_not_user_owned(
    monkeypatch, caplog
):
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS", "2")
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_MASKLESS_KERNEL", "fa3")
    with caplog.at_level("WARNING", logger=diffusion.logger.name):
        build_with_fake_omni(multiview_config(offload="layer"), monkeypatch)
    assert os.environ["VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS"] == "2"
    assert os.environ["VLLM_OMNI_SEACACHE_HISTORY_DEVICE"] == "cpu"
    assert os.environ["VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD"] == "1"
    assert os.environ["VLLM_OMNI_COSMOS3_MASKLESS_KERNEL"] == "sage"
    assert "Ignoring VLLM_OMNI_COSMOS3_MASKLESS_KERNEL" in caplog.text


@pytest.mark.parametrize(
    ("num_splits", "fused_merge", "expected"),
    [(None, True, (None, "1")), (None, False, (None, "0")), (0, True, ("0", "1")), (2, False, ("2", "0"))],
)
def test_multiview_fa3_knobs_reach_workers_normalized(monkeypatch, num_splits, fused_merge, expected):
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS", "7")
    config = multiview_config(multiview_fa3_num_splits=num_splits, multiview_fused_indexed_merge=fused_merge)
    build_with_fake_omni(config, monkeypatch)
    assert (
        os.environ.get("VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS"),
        os.environ.get("VLLM_OMNI_COSMOS3_FUSED_INDEXED_MERGE"),
    ) == expected


def test_vram_optimization_log_names_effective_values(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS", "8")
    monkeypatch.delenv("VLLM_OMNI_SEACACHE_HISTORY_DEVICE", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    config = multiview_config(offload="layer")
    with caplog.at_level("INFO", logger=diffusion.logger.name):
        diffusion.log_vram_optimizations(config)
    text = caplog.text
    assert "DiT layer offload (disable: COSMOS3_MEMORY__OFFLOAD_MODE=none)" in text
    assert "VAE offload (disable: VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD=0)" in text
    assert "maskless attention in 8 KV-head groups" in text
    # Reductions that are off are not listed.
    assert "SeaCache" not in text
    assert "allocator" not in text


def _stage_lidar_in(tmp_path, monkeypatch):
    path = tmp_path / "lidar.safetensors"

    def write_blob(blob):
        path.write_bytes(blob)
        return str(path)

    monkeypatch.setattr(diffusion, "write_media_file", write_blob)
    return path


def test_multiview_trim_failure_removes_the_staged_lidar_file(tmp_path, monkeypatch):
    import torch

    lidar_path = _stage_lidar_in(tmp_path, monkeypatch)
    camera = "camera_front_wide_120fov"

    class Engine(_AsyncOmni):
        async def generate(self, *, prompt, sampling_params_list, output_modalities):
            yield SimpleNamespace(
                images=[np.zeros((1, 50, 2, 2, 3), dtype=np.float32)],
                multimodal_output={
                    "metadata": {
                        "multiview": {"cameras": [camera], "frames_per_view": 201},
                        "lidar": {"fps": 10, "num_frames": 1, "shape": [1, 3, 1, 128, 1800]},
                    },
                    "lidar": torch.zeros((1, 3, 1, 128, 1800), dtype=torch.float32),
                },
            )

    extra = {
        "multiview": {"views": [{"camera_key": camera, "prompt": "road"}]},
        "wsm": {}, "lidar": {"return_output": True},
    }
    component = Cosmos3OmniDiffusion(Engine(), 0, max_sequence_length=4096)
    with pytest.raises(RuntimeError, match="frame count does not match"):
        asyncio.run(component.generate_diffusion(data={
            "model_mode": "text2video", "input_path": "", "prompt": "road",
            "negative_prompt": "", "height": 480, "width": 832,
            "num_frames": 200, "num_inference_steps": 35, "guidance_scale": 6,
            "flow_shift": 10, "seed": 0, "fps": 30, "video_args": extra,
        }))
    assert not lidar_path.exists()


def test_failure_after_generation_removes_the_staged_lidar_file(tmp_path, monkeypatch):
    lidar_path = tmp_path / "lidar.safetensors"
    lidar_path.write_bytes(b"lidar")

    async def generate_diffusion(*, data):
        return (
            np.zeros((1, 2, 2, 3), dtype=np.uint8), None,
            {"timing": {}, "lidar": {"path": str(lidar_path)}},
        )

    def fail(_frames):
        raise OSError("no space left on device")

    component = Cosmos3OmniDiffusion(_AsyncOmni(), 0, max_sequence_length=4096)
    component.generate_diffusion = generate_diffusion
    monkeypatch.setattr(diffusion, "_write_frames_file", fail)
    request = [{"request_json": np.array([json.dumps(_tiny_request(1)).encode()])}]
    with pytest.raises(OSError):
        asyncio.run(component(request))
    assert not lidar_path.exists()


@pytest.mark.parametrize("backend", ["sea_cache", "cache_dit", "none"])
def test_engine_receives_the_effective_cache_configuration(monkeypatch, backend):
    monkeypatch.setenv("COSMOS3_ACCELERATION__CACHE_BACKEND", backend)
    config = GeneratorConfig().resolve()
    captured = build_with_fake_omni(config, monkeypatch)
    assert captured["cache_backend"] == backend
    assert captured["cache_config"] == config.acceleration.cache_config
