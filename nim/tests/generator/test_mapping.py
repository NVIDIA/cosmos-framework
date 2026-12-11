# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public request -> exact normalized private JSON mapping contracts."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.generator.api import mapping
from cosmos3_serving.generator.schemas import Cosmos3Request


def request(payload):
    return Cosmos3Request.model_validate(payload).root


def settings(*, allow_url_input=False, prompt_upsampling=None, model_variant="nano"):
    config = GeneratorConfig(core={"model_variant": model_variant}).resolve()
    update = {"runtime": config.runtime.model_copy(update={"allow_url_input": allow_url_input})}
    if prompt_upsampling is not None:
        update["prompt_upsampling"] = prompt_upsampling
    return config.model_copy(update=update)


def private(prepared):
    assert set(prepared) == {"request_json"}
    raw = prepared["request_json"]
    assert raw.shape == (1,)
    return json.loads(raw.item())


def request_dir(monkeypatch, tmp_path):
    path = tmp_path / "request"
    path.mkdir()
    monkeypatch.setattr(mapping.tempfile, "mkdtemp", lambda **_: str(path))
    return path


def variant(model_variant, allowed_mode, steps=None, flow_shift=None):
    """A config stub for ``model_variant`` with the given contract, which derives from the variant."""
    return SimpleNamespace(
        core=SimpleNamespace(model_variant=model_variant),
        allowed_mode=allowed_mode,
        default_steps=steps,
        default_flow_shift=flow_shift,
        runtime=settings().runtime,
        transfer_allowed=settings().transfer_allowed,
        prompt_upsampling=settings().prompt_upsampling,
    )


def action_params(**overrides):
    values = {"domain_name": "av", "action_chunk_size": 4}
    values.update(overrides)
    return values


def media_decode(monkeypatch, path: Path, *, image_size=None):
    calls = []

    def decode(value, **kwargs):
        calls.append((value, kwargs))
        return SimpleNamespace(path=str(path), image_size=image_size)

    monkeypatch.setattr(mapping, "decode_media_input", decode)
    return calls


def test_t2i_renamed_sampling_fields_map_to_one_complete_json(monkeypatch, tmp_path):
    directory = request_dir(monkeypatch, tmp_path)
    req = request(
        {
            "model_mode": "text2image",
            "prompt": "星空",
            "negative_prompt": "noise",
            "resolution": "480_4_3",
            "num_frames": 1,
            "num_inference_steps": 17,
            "guidance_scale": 2.3,
            "flow_shift": 4.1,
            "seed": 9,
            "fps": 23.976,
        }
    )
    payload = private(
        mapping.prepare_request(req, settings())
    )
    assert payload == {
        "model_mode": "text2image",
        "prompt": "星空",
        "negative_prompt": "noise",
        "height": 544,
        "width": 736,
        "num_frames": 1,
        "num_inference_steps": 17,
        "guidance_scale": float(mapping.np.float32(2.3)),
        "flow_shift": float(mapping.np.float32(4.1)),
        "seed": 9,
        "fps": float(mapping.np.float32(23.976)),
        "request_dir": str(directory),
        "input_path": "",
        "action_args": None,
        "video_args": None,
    }


def test_generated_seed_and_video_defaults_are_normalized_once(monkeypatch, tmp_path):
    request_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(mapping.np.random, "randint", lambda *a, **k: 1234)
    req = request({"model_mode": "text2video", "prompt": "motion"})
    payload = private(
        mapping.prepare_request(req, settings())
    )
    assert payload["seed"] == 1234
    assert payload["negative_prompt"] == req.negative_prompt
    assert payload["num_frames"] == 189
    assert payload["num_inference_steps"] == 35
    assert (payload["width"], payload["height"]) == (1280, 720)


def test_image_reference_is_decoded_exactly_once_and_only_path_crosses_triton(
    monkeypatch, tmp_path
):
    directory = request_dir(monkeypatch, tmp_path)
    image = directory / "input_image.png"
    image.write_bytes(b"image")
    calls = media_decode(monkeypatch, image, image_size=(640, 360))
    req = request(
        {
            "model_mode": "image2video",
            "input_reference": "public-image-base64",
            "prompt": "animate",
            "seed": 3,
        }
    )
    payload = private(
        mapping.prepare_request(req, settings(allow_url_input=True))
    )
    assert len(calls) == 1
    assert calls[0] == (
        "public-image-base64",
        {
            "media_type": "image",
            "temp_dir": str(directory),
            "filename": "input_image.png",
            "allow_url": True,
            "max_bytes": None,
        },
    )
    assert payload["input_path"] == str(image)
    assert "public-image-base64" not in json.dumps(payload)
    assert payload["video_args"] is None


def test_v2v_maps_normalized_indexes_and_validates_probe(monkeypatch, tmp_path):
    directory = request_dir(monkeypatch, tmp_path)
    video = directory / "input_video.mp4"
    video.write_bytes(b"video")
    calls = media_decode(monkeypatch, video)
    info = SimpleNamespace(frame_count=100, width=640, height=360)
    validations = []
    monkeypatch.setattr(mapping, "probe_video", lambda path: info)
    monkeypatch.setattr(
        mapping,
        "require_conditioning_frames",
        lambda *args, **kwargs: validations.append((args, kwargs)),
    )
    req = request(
        {
            "model_mode": "video2video",
            "input_reference": "public-video",
            "condition_frame_indexes_vision": [5, 1, 5],
            "condition_video_keep": "last",
            "seed": 7,
        }
    )
    payload = private(
        mapping.prepare_request(req, settings())
    )
    assert len(calls) == 1 and calls[0][1]["media_type"] == "video"
    assert calls[0][1]["max_bytes"] == mapping.MAX_VIDEO_INPUT_BYTES
    assert payload["input_path"] == str(video)
    assert payload["video_args"] == {
        "condition_frame_indexes_vision": [1, 5],
        "condition_video_keep": "last",
    }
    assert validations == [
        ((info, [1, 5]), {"temporal_compression_factor": 4})
    ]


def test_precomputed_multi_transfer_maps_complete_direct_omni_extras(
    monkeypatch, tmp_path
):
    directory = request_dir(monkeypatch, tmp_path)
    paths = {}
    for name in ("edge", "depth", "seg"):
        path = directory / f"transfer_{name}.mp4"
        path.write_bytes(name.encode())
        paths[path.name] = path

    calls = []

    def decode(value, **kwargs):
        calls.append((value, kwargs))
        return SimpleNamespace(path=str(paths[kwargs["filename"]]), image_size=None)

    monkeypatch.setattr(mapping, "decode_media_input", decode)
    monkeypatch.setattr(
        mapping,
        "probe_video",
        lambda path: SimpleNamespace(frame_count=200, width=832, height=480),
    )
    monkeypatch.setattr(mapping, "require_transfer_video", lambda *a, **k: None)
    req = request(
        {
            "model_mode": "video2video",
            "prompt": "controls",
            "resolution": "480_16_9",
            "seed": 7,
            "transfer": {
                "edge": {"video": "edge-control"},
                "depth": {"video": "depth-control", "control_weight": 3.0},
                "seg": {"video": "seg-control"},
                "control_guidance": 2.25,
                "num_video_frames_per_chunk": 81,
                "num_conditional_frames": 2,
                "num_first_chunk_conditional_frames": 0,
            },
        }
    )
    payload = private(
        mapping.prepare_request(req, settings())
    )
    assert [call[1]["filename"] for call in calls] == [
        "transfer_edge.mp4",
        "transfer_depth.mp4",
        "transfer_seg.mp4",
    ]
    assert payload["input_path"] == ""
    assert payload["video_args"] == {
        "edge": {"control_path": str(paths["transfer_edge.mp4"])},
        "depth": {
            "control_path": str(paths["transfer_depth.mp4"]),
            "control_weight": 3.0,
        },
        "seg": {"control_path": str(paths["transfer_seg.mp4"])},
        "control_guidance": 2.25,
        "num_video_frames_per_chunk": 81,
        "num_conditional_frames": 2,
        "num_first_chunk_conditional_frames": 0,
        "resolution": "480",
        "max_frames": 121,
    }


def test_derived_transfer_decodes_source_once_and_maps_presets(monkeypatch, tmp_path):
    directory = request_dir(monkeypatch, tmp_path)
    source = directory / "input_video.mp4"
    source.write_bytes(b"source")
    calls = media_decode(monkeypatch, source)
    monkeypatch.setattr(
        mapping,
        "probe_video",
        lambda path: SimpleNamespace(frame_count=200, width=640, height=480),
    )
    monkeypatch.setattr(mapping, "require_transfer_video", lambda *a, **k: None)
    req = request(
        {
            "model_mode": "video2video",
            "input_reference": "source-video",
            "resolution": "480_4_3",
            "transfer": {
                "edge": {"preset_edge_threshold": "high", "control_weight": 0.25},
                "blur": {},
            },
        }
    )
    payload = private(
        mapping.prepare_request(req, settings())
    )
    assert len(calls) == 1
    assert payload["video_args"] == {
        "edge": {"preset_edge_threshold": "high", "control_weight": 0.25},
        "blur": {"preset_blur_strength": "medium"},
        "control_guidance": 1.5,
        "num_video_frames_per_chunk": 93,
        "num_conditional_frames": 1,
        "num_first_chunk_conditional_frames": 0,
        "resolution": "480",
        "max_frames": 121,
    }


def test_transfer_aggregate_decoded_size_limit_is_preserved(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"123")
    control = tmp_path / "control.mp4"
    control.write_bytes(b"456")
    req = request(
        {
            "model_mode": "video2video",
            "input_reference": "source",
            "transfer": {"depth": {"video": "control"}},
        }
    )
    monkeypatch.setattr(mapping, "MAX_TRANSFER_INPUT_BYTES", 5)
    monkeypatch.setattr(
        mapping,
        "decode_media_input",
        lambda *a, **k: SimpleNamespace(path=str(control), image_size=None),
    )
    monkeypatch.setattr(
        mapping,
        "probe_video",
        lambda path: SimpleNamespace(frame_count=200, width=1280, height=720),
    )
    monkeypatch.setattr(mapping, "require_transfer_video", lambda *a, **k: None)
    with pytest.raises(ValueError, match="aggregate decoded-size limit"):
        mapping._build_transfer_args(
            req,
            input_path=str(source),
            request_dir=str(tmp_path),
            width=1280,
            height=720,
            allow_url_input=False,
        )


@pytest.mark.parametrize(
    ("mode", "reference", "expected_media"),
    [
        ("forward_dynamics", "image", "image"),
        ("policy", "image", "image"),
        ("inverse_dynamics", "video", "video"),
    ],
)
def test_action_modes_map_mode_and_complete_extras(
    monkeypatch, tmp_path, mode, reference, expected_media
):
    directory = request_dir(monkeypatch, tmp_path)
    path = directory / f"input_{expected_media}.{'png' if expected_media == 'image' else 'mp4'}"
    path.write_bytes(b"media")
    calls = media_decode(monkeypatch, path, image_size=(640, 360) if expected_media == "image" else None)
    if expected_media == "video":
        monkeypatch.setattr(
            mapping,
            "probe_video",
            lambda _: SimpleNamespace(frame_count=20, width=1280, height=720),
        )
    params = action_params()
    if mode == "forward_dynamics":
        params["action"] = [[0.0] * 9 for _ in range(4)]
    elif mode == "policy":
        params.update(history_length=2, use_state=True)
    req = request(
        {
            "model_mode": mode,
            "input_reference": reference,
            "action_params": params,
            "seed": 8,
        }
    )
    payload = private(
        mapping.prepare_request(req, settings())
    )
    assert len(calls) == 1 and calls[0][1]["media_type"] == expected_media
    assert payload["num_frames"] == 5
    assert payload["action_args"]["action_mode"] == mode
    assert payload["action_args"]["domain_id"] == 1
    assert payload["action_args"]["format_prompt_as_json"] is False
    assert payload["action_args"]["raw_action_dim"] == 9
    assert "mode" not in payload["action_args"]
    if mode == "policy":
        assert (payload["action_args"]["history_length"], payload["action_args"]["use_state"]) == (2, True)
    if mode == "inverse_dynamics":
        assert (payload["width"], payload["height"]) == (1280, 720)


@pytest.mark.parametrize("model_variant", ["nano", "super"])
@pytest.mark.parametrize("domain_name", ["av", "bridge_orig_lerobot", "droid_lerobot", "umi"])
@pytest.mark.parametrize(
    "observation",
    [{}, {"observation/joint_position": [0.0] * 7, "observation/gripper_position": 0.0}],
)
def test_base_profile_rejects_observation_before_media_and_accepts_followup_requests(
    monkeypatch, tmp_path, model_variant, domain_name, observation
):
    directory = request_dir(monkeypatch, tmp_path)
    calls = media_decode(monkeypatch, directory / "input_image.png", image_size=(640, 360))
    profile = variant(model_variant, "any")
    invalid = request(
        {
            "model_mode": "policy",
            "input_reference": "image",
            "action_params": action_params(domain_name=domain_name, observation=observation),
        }
    )

    with pytest.raises(ValueError, match="COSMOS3_CORE__MODEL_VARIANT=nano-droid"):
        mapping.prepare_request(invalid, profile)
    assert calls == []

    policy = private(
        mapping.prepare_request(
            request(
                {
                    "model_mode": "policy",
                    "input_reference": "image",
                    "action_params": action_params(),
                }
            ),
            profile,
        )
    )
    assert policy["action_args"]["domain_name"] == "av"
    assert "observation" not in policy["action_args"]
    assert len(calls) == 1

    video = private(
        mapping.prepare_request(
            request({"model_mode": "text2video", "prompt": "A car driving."}),
            profile,
        )
    )
    assert video["model_mode"] == "text2video"
    assert video["action_args"] is None
    assert len(calls) == 1


@pytest.mark.parametrize("model_variant", ["nano", "super"])
@pytest.mark.parametrize("observation_fields", [{}, {"observation": None}])
def test_base_profile_preserves_droid_policy_without_observation(
    monkeypatch, tmp_path, model_variant, observation_fields
):
    directory = request_dir(monkeypatch, tmp_path)
    media_decode(monkeypatch, directory / "input_image.png", image_size=(640, 360))
    payload = private(
        mapping.prepare_request(
            request(
                {
                    "model_mode": "policy",
                    "input_reference": "image",
                    "action_params": action_params(
                        domain_name="droid_lerobot", **observation_fields
                    ),
                }
            ),
            variant(model_variant, "any"),
        )
    )
    assert payload["action_args"]["domain_name"] == "droid_lerobot"
    assert payload["action_args"]["raw_action_dim"] == 10
    assert "observation" not in payload["action_args"]


def nano_request():
    return request(
        {
            "model_mode": "policy",
            "prompt": "Place paper in trash.",
            "input_reference": "image",
            "seed": 7,
            "action_params": {
                "domain_name": "droid_lerobot",
                "action_chunk_size": 32,
                "observation": {
                    "observation/joint_position": [0.0] * 7,
                    "observation/gripper_position": 0.0,
                },
            },
        }
    )


@pytest.mark.parametrize("model_variant", ["edge-droid", "nano-droid"])
def test_droid_maps_profile_extras_without_public_fixed_fields(
    monkeypatch, tmp_path, model_variant
):
    directory = request_dir(monkeypatch, tmp_path)
    image = directory / "input_image.png"
    image.write_bytes(b"image")
    media_decode(monkeypatch, image, image_size=(800, 600))
    payload = private(
        mapping.prepare_request(
            nano_request(),
            variant(model_variant, "action"),
        )
    )
    assert (payload["width"], payload["height"]) == (640, 540)
    assert (payload["num_frames"], payload["fps"]) == (33, 15.0)
    assert payload["num_inference_steps"] == 4
    assert payload["action_args"] == {
        "domain_name": "droid_lerobot",
        "domain_id": 8,
        "format_prompt_as_json": True,
        "action_chunk_size": 32,
        "raw_action_dim": 8,
        "action_space": "joint_pos",
        "image_size": "480",
        "action_fps": 15.0,
        "history_length": 1,
        "use_state": True,
        "observation": {
            "observation/joint_position": [0.0] * 7,
            "observation/gripper_position": 0.0,
            "prompt": "Place paper in trash.",
        },
        "action_mode": "policy",
        "resolution": "480",
        "image_height": 540,
        "image_width": 640,
        "conditioning_fps": 15.0,
        "num_inference_steps": 4,
        "guidance_scale": 3.0,
        "flow_shift": 5.0,
        "seed": 7,
    }


def test_full_step_i2v_uses_profile_flow_default_unless_explicit():
    implicit = request(
        {"model_mode": "image2video", "input_reference": "image"}
    )
    explicit = request(
        {
            "model_mode": "image2video",
            "input_reference": "image",
            "flow_shift": 7.0,
        }
    )
    profile = variant("super-i2v", "image2video", flow_shift=1.0)
    mapping._apply_variant_contract(implicit, profile)
    mapping._apply_variant_contract(explicit, profile)
    assert implicit.flow_shift == 1.0
    assert explicit.flow_shift == 7.0


def test_four_step_profiles_require_sampling_fields_omitted():
    req = request({"model_mode": "text2image", "prompt": "image"})
    mapping._apply_variant_contract(
        req, variant("super-t2i-4step", "text2image", steps=4, flow_shift=1.0)
    )
    assert (req.num_inference_steps, req.guidance_scale, req.flow_shift) == (4, 1.0, 1.0)
    i2v = request(
        {"model_mode": "image2video", "input_reference": "image"}
    )
    mapping._apply_variant_contract(
        i2v, variant("super-i2v-4step", "image2video", steps=4, flow_shift=1.0)
    )
    assert (i2v.num_inference_steps, i2v.guidance_scale, i2v.flow_shift) == (4, 1.0, 1.0)

    for field, value in (
        ("num_inference_steps", 4),
        ("guidance_scale", 1.0),
        ("flow_shift", 1.0),
    ):
        explicit = request(
            {"model_mode": "text2image", "prompt": "image", field: value}
        )
        with pytest.raises(ValueError, match="omit"):
            mapping._apply_variant_contract(
                explicit,
                variant("super-t2i-4step", "text2image", steps=4, flow_shift=1.0),
            )


@pytest.mark.parametrize(
    ("failure", "safe_reason"),
    [(mapping.UpsamplerRequestError("HTTP 400"), "HTTP 400"), (ValueError("private upstream details"), "ValueError")],
)
def test_prompt_upsampling_success_and_fallback(monkeypatch, tmp_path, caplog, failure, safe_reason):
    request_dir(monkeypatch, tmp_path)
    config = SimpleNamespace(enabled=True)
    monkeypatch.setattr(mapping, "upsample_prompt", lambda *a, **k: "expanded")
    success = private(
        mapping.prepare_request(
            request({"model_mode": "text2video", "prompt": "raw", "seed": 1}),
            settings(prompt_upsampling=config),
        )
    )
    assert success["prompt"] == "expanded"

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.setattr(mapping.tempfile, "mkdtemp", lambda **_: str(other_dir))

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(mapping, "upsample_prompt", fail)
    fallback = private(
        mapping.prepare_request(
            request({"model_mode": "text2video", "prompt": "raw", "seed": 1}),
            settings(prompt_upsampling=config),
        )
    )
    assert fallback["prompt"] == "raw"
    assert f"Prompt upsampling failed ({safe_reason})" in caplog.text
    assert "private upstream details" not in caplog.text


def action_output(mode="policy"):
    return {
        "data": [[0.0] * 9 for _ in range(4)],
        "shape": [4, 9],
        "dtype": "float32",
        "raw_action_dim": 9,
        "action_mode": mode,
        "domain_id": 1,
    }


def scalar(value):
    return SimpleNamespace(item=lambda: value)


def test_response_mapping_reads_media_path(tmp_path):
    staged = tmp_path / "out.mp4"
    staged.write_bytes(b"mp4-bytes")
    video = mapping.parse_response(
        request({"model_mode": "text2video", "prompt": "x"}),
        {"media": scalar(str(staged).encode()), "action_json": scalar(b"null")},
    )
    assert video.b64_video == base64.b64encode(b"mp4-bytes").decode()
    assert not staged.exists()


def test_response_mapping_selects_media_from_explicit_mode():
    image = mapping.parse_response(
        request({"model_mode": "text2image", "prompt": "x"}),
        {"media": scalar(b"aW1hZ2U="), "action_json": scalar(b"null")},
    )
    assert image.b64_image == "aW1hZ2U=" and image.b64_video is None

    policy_req = request(
        {
            "model_mode": "policy",
            "input_reference": "image",
            "action_params": action_params(),
        }
    )
    video = mapping.parse_response(
        policy_req,
        {
            "media": scalar(b"dmlkZW8="),
            "action_json": scalar(json.dumps(action_output()).encode()),
        },
    )
    assert video.b64_video == "dmlkZW8=" and video.action.action_mode == "policy"


def test_response_mapping_surfaces_policy_decision_before_media_validation():
    req = request({"model_mode": "text2video", "prompt": "input"})

    with pytest.raises(mapping.GuardrailViolationError) as exc_info:
        mapping.parse_response(
            req,
            {
                "media": scalar(b""),
                "action_json": scalar(b"null"),
                "policy_json": scalar(
                    b'{"decision":"blocked","guardrail":"qwen3guard"}'
                ),
            },
        )

    assert exc_info.value.guardrail == "qwen3guard"


def test_response_mapping_rejects_unknown_policy_decision():
    req = request({"model_mode": "text2video", "prompt": "input"})

    with pytest.raises(RuntimeError, match="unknown policy decision"):
        mapping.parse_response(
            req,
            {
                "media": scalar(b""),
                "action_json": scalar(b"null"),
                "policy_json": scalar(b'{"decision":"maybe","guardrail":"siglip"}'),
            },
        )


def test_response_mapping_requires_predicted_action():
    req = request(
        {
            "model_mode": "inverse_dynamics",
            "input_reference": "video",
            "action_params": action_params(),
        }
    )
    with pytest.raises(RuntimeError, match="produced no predicted action"):
        mapping.parse_response(
            req, {"media": scalar(b"video"), "action_json": scalar(b"null")}
        )


def test_non_multiview_response_keeps_the_base_model_and_ignores_null_multiview():
    response = mapping.parse_response(
        request({"model_mode": "text2video", "prompt": "x"}),
        {
            "media": scalar(b"dmlkZW8="),
            "action_json": scalar(b"null"),
            "multiview_json": scalar(b"null"),
        },
    )
    assert type(response) is mapping.Cosmos3Response
    assert response.model_dump(exclude_none=True) == {"b64_video": "dmlkZW8="}


def test_non_multiview_response_rejects_backend_multiview_output():
    with pytest.raises(RuntimeError, match="multiview output for a non-multiview request"):
        mapping.parse_response(
            request({"model_mode": "text2video", "prompt": "x"}),
            {
                "media": scalar(b"dmlkZW8="),
                "action_json": scalar(b"null"),
                "multiview_json": scalar(b'{"videos": []}'),
            },
        )


def test_multiview_request_json_carries_no_frame_size(monkeypatch, tmp_path):
    from cosmos3_serving.generator.schemas import MultiviewCosmos3Request

    request_dir(monkeypatch, tmp_path)
    seen = {}

    def fake_build(public, **kwargs):
        seen.update(kwargs)
        return {"multiview": {"views": []}}

    monkeypatch.setattr(mapping, "build_multiview_extra_args", fake_build)
    public = MultiviewCosmos3Request.model_validate({
        "model_mode": "text2video",
        "multiview": {"per_view_negative_prompt": "", "views": [
            {"camera_key": "camera_front_wide_120fov", "control": "ctl", "prompt": "Road"},
        ]},
    }).root
    payload = private(mapping.prepare_request(public, settings(model_variant="multiview")))
    assert payload["width"] is None and payload["height"] is None
    assert "width" not in seen and "height" not in seen


def test_multiview_requests_cannot_set_frame_size():
    from pydantic import ValidationError
    from cosmos3_serving.generator.schemas import MultiviewCosmos3Request

    with pytest.raises(ValidationError):
        MultiviewCosmos3Request.model_validate({
            "model_mode": "text2video", "width": 832, "height": 480,
            "multiview": {"per_view_negative_prompt": "", "views": [
                {"camera_key": "camera_front_wide_120fov", "control": "ctl", "prompt": "Road"},
            ]},
        })


FRONT, RIGHT = "camera_front_wide_120fov", "camera_cross_right_120fov"


def staged_output(tmp_path, *, lidar=None, order=None):
    paths = []
    videos = []
    for key in (FRONT, RIGHT):
        path = tmp_path / f"{key}.mp4"
        path.write_bytes(key.encode())
        paths.append(path)
        videos.append({"camera_key": key, "path": str(path)})
    raw = {
        "videos": videos, "camera_order": order or [FRONT, RIGHT],
        "frames_per_view": 2, "fps": 10.0, "width": 3, "height": 2,
    }
    if lidar is not None:
        lidar_path = tmp_path / "lidar.safetensors"
        lidar_path.write_bytes(b"lidar")
        paths.append(lidar_path)
        raw["lidar"] = {
            "path": str(lidar_path), "fps": 10.0, "num_frames": 1, "shape": [3, 1, 128, 1800],
            "channels": ["range"], "units": ["meters"],
            "apply_validity_mask": True, "validity_threshold": 0.5, **lidar,
        }
    return raw, paths


def parse_multiview(raw):
    return mapping._parse_multiview_output(scalar(json.dumps(raw).encode()))


def test_multiview_response_reads_and_removes_every_staged_file(tmp_path):
    raw, paths = staged_output(tmp_path, lidar={})
    output = parse_multiview(raw)
    assert [v.b64_video for v in output.videos] == [
        base64.b64encode(key.encode()).decode() for key in (FRONT, RIGHT)
    ]
    assert output.lidar.b64_frames == base64.b64encode(b"lidar").decode()
    assert not any(path.exists() for path in paths)


def test_multiview_response_removes_staged_files_when_a_later_camera_is_invalid(tmp_path):
    raw, paths = staged_output(tmp_path, lidar={})
    raw["videos"].insert(1, {"camera_key": FRONT})
    with pytest.raises(RuntimeError, match="missing media"):
        parse_multiview(raw)
    assert not any(path.exists() for path in paths)


def test_multiview_response_removes_staged_files_when_lidar_is_malformed(tmp_path):
    raw, paths = staged_output(tmp_path, lidar={})
    raw["lidar"]["path"] = ""
    with pytest.raises(RuntimeError, match="lidar output is missing media"):
        parse_multiview(raw)
    assert not any(path.exists() for path in paths[:2])


def test_multiview_backend_inconsistency_is_a_server_error_not_a_422(tmp_path):
    raw, paths = staged_output(tmp_path, order=[RIGHT, FRONT])
    with pytest.raises(RuntimeError, match="invalid multiview output") as exc_info:
        parse_multiview(raw)
    assert type(exc_info.value) is RuntimeError
    assert not any(path.exists() for path in paths)


def test_multiview_lidar_with_inline_payload_and_path_still_removes_the_file(tmp_path):
    raw, paths = staged_output(tmp_path, lidar={"b64_frames": "aW5saW5l"})
    output = parse_multiview(raw)
    assert output.lidar.b64_frames == "aW5saW5l"
    assert not any(path.exists() for path in paths)


def test_text_only_request_stages_nothing():
    request = Cosmos3Request.model_validate(
        {"model_mode": "text2video", "prompt": "a lighthouse", "resolution": "480_16_9"}
    ).root
    assert mapping._scratch_requirement(request) == 0


def test_transfer_request_reserves_one_video_per_enabled_hint():
    request = Cosmos3Request.model_validate({
        "model_mode": "video2video",
        "prompt": "controls",
        "resolution": "480_16_9",
        "transfer": {"edge": {"video": "edge-control"}, "depth": {"video": "depth-control"}, "control_guidance": 2.25},
    }).root
    assert mapping._scratch_requirement(request) == 2 * mapping.MAX_TRANSFER_INPUT_BYTES
