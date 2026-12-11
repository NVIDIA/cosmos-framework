# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Public mode-discriminated Generator request contracts."""

import typing

import pytest
from pydantic import ValidationError

import cosmos3_serving.generator.schemas.multiview as multiview_models
import cosmos3_serving.generator.schemas.requests as generation_models
from cosmos3_serving.generator.schemas import (
    DEFAULT_NEGATIVE_PROMPT,
    MAX_NUM_FRAMES_BY_TIER,
    Cosmos3Request,
    Cosmos3Response,
    ImageToVideoRequest,
    MultiviewCosmos3Request,
    MultiviewCosmos3Response,
    TextToVideoRequest,
    VideoToVideoRequest,
    generator_api_models,
    model_frame_count,
)
from cosmos3_serving.generator.schemas.shapes import (
    MAX_IMAGE_INPUT_BYTES,
    MAX_LIDAR_INPUT_BYTES,
    MAX_VIDEO_INPUT_BYTES,
    base64_length,
)

IMAGE = "data:image/png;base64,iVBORw0KGgo="
VIDEO = "data:video/mp4;base64,aGVsbG8="


@pytest.mark.parametrize("mode", ["text2video", "image2video"])
def test_multiview_accepts_exact_200_output_frames(mode):
    view = {"camera_key": "camera_front_wide_120fov", "control": VIDEO, "prompt": "A city intersection"}
    if mode != "text2video":
        view["vision"] = IMAGE
    request = MultiviewCosmos3Request.model_validate({
        "model_mode": mode,
        "resolution": "480_16_9", "num_frames": 200,
        "multiview": {"per_view_negative_prompt": "", "views": [view]},
    }).root
    assert request.num_frames == 200
    assert model_frame_count(request.num_frames) == 201


def parse(payload):
    return Cosmos3Request.model_validate(payload).root


def parse_multiview(payload):
    return MultiviewCosmos3Request.model_validate(payload).root


def policy(**overrides):
    values = {"domain_name": "av", "action_chunk_size": 16}
    values.update(overrides)
    return values


@pytest.mark.parametrize(
    ("payload", "mode"),
    [
        ({"model_mode": "text2image", "prompt": "still"}, "text2image"),
        ({"model_mode": "text2video", "prompt": "motion"}, "text2video"),
        ({"model_mode": "image2video", "input_reference": IMAGE}, "image2video"),
        ({"model_mode": "video2video", "input_reference": VIDEO}, "video2video"),
        ({"model_mode": "policy", "input_reference": IMAGE, "action_params": policy()}, "policy"),
    ],
)
def test_explicit_modes_round_trip_without_root_wrapper(payload, mode):
    request = Cosmos3Request.model_validate(payload)
    assert request.root.model_mode == mode
    assert request.model_dump()["model_mode"] == mode
    assert "root" not in request.model_dump()


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": "inferred mode is gone"},
        {"model_mode": "text2video", "prompt": "x", "steps": 35},
        {"model_mode": "text2video", "prompt": "x", "num_output_frames": 29},
        {"model_mode": "image2video", "image": IMAGE},
        {"model_mode": "video2video", "video": VIDEO},
        {
            "model_mode": "policy",
            "input_reference": IMAGE,
            "action_params": {**policy(), "mode": "policy"},
        },
    ],
)
def test_removed_request_contracts_receive_normal_validation_errors(payload):
    with pytest.raises(ValidationError):
        Cosmos3Request.model_validate(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_inference_steps", "35"),
        ("num_inference_steps", 35.0),
        ("num_inference_steps", True),
        ("num_frames", "29"),
        ("num_frames", 29.0),
        ("num_frames", True),
        ("seed", "7"),
        ("seed", 7.0),
        ("seed", True),
        ("guidance_scale", "6.0"),
        ("guidance_scale", True),
        ("flow_shift", "10.0"),
        ("flow_shift", True),
        ("fps", "24.0"),
        ("fps", True),
    ],
)
def test_sampling_fields_never_coerce_strings_floats_or_booleans(field, value):
    with pytest.raises(ValidationError):
        parse(
            {
                "model_mode": "text2video",
                "prompt": "strict types",
                field: value,
            }
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("guidance_scale", float("nan")),
        ("guidance_scale", float("inf")),
        ("flow_shift", float("-inf")),
        ("fps", float("nan")),
    ],
)
def test_sampling_float_fields_require_finite_numbers(field, value):
    with pytest.raises(ValidationError, match="finite"):
        parse(
            {
                "model_mode": "text2video",
                "prompt": "finite values",
                field: value,
            }
        )


@pytest.mark.parametrize("model_mode", ["text2image", "text2video"])
@pytest.mark.parametrize("flow_shift", [0.0, -0.0, -1.0])
def test_nonpositive_flow_shift_is_rejected(model_mode, flow_shift):
    with pytest.raises(ValidationError) as exc_info:
        parse({"model_mode": model_mode, "prompt": "x", "flow_shift": flow_shift})
    assert any(
        error["loc"][-1] == "flow_shift" and error["type"] == "greater_than"
        for error in exc_info.value.errors()
    )


def test_openapi_requires_positive_flow_shift_in_every_mode():
    schema = Cosmos3Request.model_json_schema()
    for branch in schema["oneOf"]:
        model_schema = schema["$defs"][branch["$ref"].rsplit("/", 1)[-1]]
        assert model_schema["properties"]["flow_shift"]["exclusiveMinimum"] == 0


def test_v2v_indexes_and_action_integers_are_also_strict():
    for index in ("1", 1.0, True):
        with pytest.raises(ValidationError, match="integers"):
            parse(
                {
                    "model_mode": "video2video",
                    "input_reference": VIDEO,
                    "condition_frame_indexes_vision": [0, index],
                }
            )
    for value in ("16", 16.0, True):
        with pytest.raises(ValidationError, match="integer"):
            parse(
                {
                    "model_mode": "policy",
                    "input_reference": IMAGE,
                    "action_params": {
                        "domain_name": "av",
                        "action_chunk_size": value,
                    },
                }
            )


@pytest.mark.parametrize("mode", ["text2image", "text2video"])
def test_text_modes_forbid_input_reference(mode):
    with pytest.raises(ValidationError, match="input_reference"):
        parse({"model_mode": mode, "prompt": "x", "input_reference": IMAGE})


@pytest.mark.parametrize(
    ("mode", "reference"),
    [
        ("image2video", IMAGE),
        ("video2video", VIDEO),
        ("forward_dynamics", IMAGE),
        ("policy", IMAGE),
        ("inverse_dynamics", VIDEO),
    ],
)
def test_conditioned_modes_require_one_typed_input_reference(mode, reference):
    action_params = None
    if mode == "forward_dynamics":
        action_params = {
            "domain_name": "av",
            "action_chunk_size": 4,
            "action": [[0.0] * 9 for _ in range(4)],
        }
    elif mode in {"policy", "inverse_dynamics"}:
        action_params = policy()
    payload = {"model_mode": mode, "input_reference": reference}
    if action_params is not None:
        payload["action_params"] = action_params
    assert parse(payload).input_reference == reference
    payload.pop("input_reference")
    with pytest.raises(ValidationError, match="input_reference"):
        parse(payload)


def test_openapi_schema_exposes_unwrapped_discriminated_union():
    schema = Cosmos3Request.model_json_schema()
    assert schema["discriminator"]["propertyName"] == "model_mode"
    assert len(schema["oneOf"]) == 7
    assert "root" not in str(schema["oneOf"])


def test_input_reference_length_limits_are_mode_specific():
    image_schema = ImageToVideoRequest.model_json_schema()
    video_schema = VideoToVideoRequest.model_json_schema()
    assert image_schema["properties"]["input_reference"]["maxLength"] == base64_length(
        MAX_IMAGE_INPUT_BYTES
    )
    video_ref = video_schema["properties"]["input_reference"]
    assert any(
        branch.get("maxLength") == base64_length(MAX_VIDEO_INPUT_BYTES)
        for branch in video_ref["anyOf"]
    )


def test_mode_specific_defaults_preserve_sampling_semantics():
    t2i = parse({"model_mode": "text2image", "prompt": "paper robot"})
    assert (
        t2i.resolution,
        t2i.num_frames,
        t2i.num_inference_steps,
        t2i.guidance_scale,
        t2i.flow_shift,
        t2i.negative_prompt,
    ) == ("720_1_1", 1, 50, 4.0, 3.0, "")

    t2v = parse({"model_mode": "text2video", "prompt": "paper robot"})
    assert t2v.negative_prompt == DEFAULT_NEGATIVE_PROMPT
    i2v = parse({"model_mode": "image2video", "input_reference": IMAGE})
    assert i2v.negative_prompt == DEFAULT_NEGATIVE_PROMPT


@pytest.mark.parametrize("frames", [25, 26, 27, 28, 29, 80, 81, 189, 297, 397])
def test_video_frame_count_accepts_every_integer_in_range(frames):
    request = parse(
        {
            "model_mode": "text2video",
            "prompt": "x",
            "num_frames": frames,
            "resolution": "256",
        }
    )
    assert request.num_frames == frames


@pytest.mark.parametrize("frames", [1, 5, 24])
def test_video_frame_floor_rejects_short_videos(frames):
    with pytest.raises(ValidationError):
        parse({"model_mode": "text2video", "prompt": "x", "num_frames": frames})


@pytest.mark.parametrize(("resolution", "maximum"), MAX_NUM_FRAMES_BY_TIER.items())
def test_resolution_tier_caps_frames(resolution, maximum):
    assert parse(
        {
            "model_mode": "text2video",
            "prompt": "x",
            "resolution": resolution,
            "num_frames": maximum,
        }
    ).num_frames == maximum
    if maximum < 397:
        with pytest.raises(ValidationError, match="maximum"):
            parse(
                {
                    "model_mode": "text2video",
                    "prompt": "x",
                    "resolution": resolution,
                    "num_frames": maximum + 4,
                }
            )


def test_num_frames_schema_describes_exact_arbitrary_output_count():
    field = TextToVideoRequest.model_json_schema()["properties"]["num_frames"]
    assert "Exact number of output frames" in field["description"]
    assert [model_frame_count(frames) for frames in (1, 25, 26, 27, 28, 29)] == [
        1,
        25,
        29,
        29,
        29,
        29,
    ]


def test_v2v_indexes_normalize_and_validate_against_output_latents():
    with pytest.raises(ValidationError, match="requires non-negative indexes"):
        parse(
            {
                "model_mode": "video2video",
                "input_reference": VIDEO,
                "condition_frame_indexes_vision": [],
            }
        )

    request = parse(
        {
            "model_mode": "video2video",
            "input_reference": VIDEO,
            "condition_frame_indexes_vision": [3, 1, 3, 0],
            "condition_video_keep": "last",
        }
    )
    assert request.condition_frame_indexes_vision == [0, 1, 3]
    assert request.condition_video_keep == "last"
    with pytest.raises(ValidationError, match="outside"):
        parse(
            {
                "model_mode": "video2video",
                "input_reference": VIDEO,
                "num_frames": 25,
                "condition_frame_indexes_vision": [7],
            }
        )
    assert parse(
        {
            "model_mode": "video2video",
            "input_reference": VIDEO,
            "num_frames": 26,
            "condition_frame_indexes_vision": [7],
        }
    ).condition_frame_indexes_vision == [7]


def test_action_frame_count_is_derived_and_sampling_defaults_are_local():
    request = parse(
        {
            "model_mode": "policy",
            "input_reference": IMAGE,
            "action_params": policy(),
        }
    )
    assert request.num_frames == 17
    assert (request.num_inference_steps, request.guidance_scale, request.fps) == (30, 1.0, 10.0)

    padded = parse(
        {
            "model_mode": "policy",
            "input_reference": f"  {IMAGE}  ",
            "action_params": policy(),
        }
    )
    assert padded.input_reference == IMAGE
    with pytest.raises(ValidationError, match="conditioning media"):
        parse(
            {
                "model_mode": "policy",
                "input_reference": "  ",
                "action_params": policy(),
            }
        )
    with pytest.raises(ValidationError, match="num_frames"):
        parse(
            {
                "model_mode": "policy",
                "input_reference": IMAGE,
                "num_frames": 17,
                "action_params": policy(),
            }
        )


def test_action_mode_models_declaratively_forbid_inapplicable_fields():
    with pytest.raises(ValidationError, match="action"):
        parse(
            {
                "model_mode": "policy",
                "input_reference": IMAGE,
                "action_params": policy(action=[[0.0] * 9]),
            }
        )
    with pytest.raises(ValidationError, match="observation"):
        parse(
            {
                "model_mode": "inverse_dynamics",
                "input_reference": VIDEO,
                "action_params": policy(observation={"state": [0.0]}),
            }
        )


def test_forward_dynamics_requires_complete_trajectory():
    payload = {
        "model_mode": "forward_dynamics",
        "input_reference": IMAGE,
        "action_params": {
            "domain_name": "av",
            "action_chunk_size": 4,
            "action": [[0.0] * 9 for _ in range(4)],
        },
    }
    assert parse(payload).num_frames == 5
    payload["action_params"]["action"].pop()
    with pytest.raises(ValidationError, match="action_chunk_size"):
        parse(payload)


def test_transfer_source_rules_and_defaults():
    precomputed = parse(
        {
            "model_mode": "video2video",
            "transfer": {"depth": {"video": VIDEO}},
        }
    )
    assert precomputed.input_reference is None
    assert (
        precomputed.num_frames,
        precomputed.num_inference_steps,
        precomputed.fps,
        precomputed.guidance_scale,
    ) == (121, 50, 30.0, 3.0)

    with pytest.raises(ValidationError, match="requires input_reference"):
        parse({"model_mode": "video2video", "transfer": {"edge": True}})
    derived = parse(
        {
            "model_mode": "video2video",
            "input_reference": VIDEO,
            "transfer": {"edge": True, "blur": {}},
        }
    )
    assert derived.transfer.enabled_hints == ("edge", "blur")


def test_wsm_transfer_uses_special_defaults():
    request = parse(
        {"model_mode": "video2video", "transfer": {"wsm": {"video": VIDEO}}}
    )
    assert (
        request.num_frames,
        request.fps,
        request.guidance_scale,
        request.transfer.control_guidance,
        request.transfer.num_video_frames_per_chunk,
    ) == (101, 10.0, 1.0, 3.0, 101)


def test_response_rejects_image_and_video_together():
    with pytest.raises(ValidationError):
        Cosmos3Response(b64_image="image", b64_video="video")


LIDAR = "data:application/octet-stream;base64,aGVsbG8="


def _multiview_payload(**multiview):
    view = {"camera_key": "camera_front_wide_120fov", "control": VIDEO, "prompt": "A city intersection"}
    return {
        "model_mode": "text2video",
        "multiview": {"per_view_negative_prompt": "", "views": [view], **multiview},
    }


def test_multiview_defaults_guidance_scale():
    assert parse_multiview(_multiview_payload()).guidance_scale == 1.5


@pytest.mark.parametrize("mode", ["text2video", "image2video"])
def test_multiview_schema_advertises_the_defaults_it_applies(mode):
    payload = _multiview_payload()
    payload["model_mode"] = mode
    if mode == "image2video":
        payload["multiview"]["views"][0]["vision"] = IMAGE
    request = parse_multiview(payload)
    name = {"text2video": "MultiviewTextToVideoRequest", "image2video": "MultiviewImageToVideoRequest"}[mode]
    schema = MultiviewCosmos3Request.model_json_schema()["$defs"][name]
    props = schema["properties"]

    assert (request.resolution, request.num_frames) == ("480", 201)
    assert (request.num_inference_steps, request.guidance_scale, request.flow_shift) == (35, 1.5, 10.0)
    for field in ("resolution", "num_frames", "num_inference_steps", "guidance_scale", "flow_shift"):
        assert props[field]["default"] == getattr(request, field), field
    assert (props["num_frames"]["minimum"], props["num_frames"]["maximum"]) == (2, 401)
    assert props["num_inference_steps"]["const"] == 35
    assert set(props["resolution"]["enum"]) == set(multiview_models.MULTIVIEW_ALLOWED_RESOLUTIONS)
    assert {key.split("_", 1)[0] for key in props["resolution"]["enum"]} == {"480", "720"}
    assert "multiview" in schema["required"]


def test_multiview_schema_offers_only_text2video_and_image2video():
    schema = MultiviewCosmos3Request.model_json_schema()
    assert set(schema["discriminator"]["mapping"]) == {"text2video", "image2video"}


@pytest.mark.parametrize(
    "mode_payload",
    [
        {"model_mode": "text2image", "prompt": "still"},
        {"model_mode": "video2video", "input_reference": VIDEO},
        {"model_mode": "policy", "input_reference": IMAGE, "action_params": policy()},
    ],
)
def test_multiview_request_rejects_single_view_modes(mode_payload):
    with pytest.raises(ValidationError, match="'text2video', 'image2video'"):
        parse_multiview(mode_payload)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"resolution": "256"}, "resolution"),
        ({"num_inference_steps": 50}, "num_inference_steps"),
    ],
)
def test_multiview_rejects_values_outside_its_schema(override, message):
    with pytest.raises(ValidationError, match=message):
        parse_multiview({**_multiview_payload(), **override})


def test_multiview_request_requires_the_multiview_field():
    with pytest.raises(ValidationError, match="multiview\n  Field required"):
        parse_multiview({"model_mode": "text2video"})


@pytest.mark.parametrize("guidance", [1.0, 3.0, 6.0])
def test_multiview_accepts_explicit_guidance(guidance):
    assert parse_multiview({**_multiview_payload(), "guidance_scale": guidance}).guidance_scale == guidance


@pytest.mark.parametrize("guidance", [0.5, 7.5])
def test_multiview_rejects_guidance_outside_request_bounds(guidance):
    with pytest.raises(ValidationError):
        parse_multiview({**_multiview_payload(), "guidance_scale": guidance})


def test_multiview_runs_at_a_fixed_30_fps():
    assert parse_multiview(_multiview_payload()).fps == 30.0


@pytest.mark.parametrize("fps", [10.0, 24.0, 30, 30.0])
def test_multiview_rejects_any_fps_field(fps):
    with pytest.raises(ValidationError, match="fixed 30 FPS; remove fps"):
        parse_multiview({**_multiview_payload(), "fps": fps})


def _multiview_mode_payload(mode):
    payload = _multiview_payload()
    payload["model_mode"] = mode
    if mode == "image2video":
        payload["multiview"]["views"][0]["vision"] = IMAGE
    return payload


MULTIVIEW_REJECTED_FIELDS = {"fps", "prompt", "negative_prompt", "input_reference"}


def test_multiview_schema_does_not_expose_rejected_fields():
    from cosmos3_serving.generator.schemas import MultiviewImageToVideoRequest, MultiviewTextToVideoRequest

    published = MultiviewCosmos3Request.model_json_schema()["$defs"]
    for model in (MultiviewTextToVideoRequest, MultiviewImageToVideoRequest):
        for schema in (model.model_json_schema(), published[model.__name__]):
            assert not MULTIVIEW_REJECTED_FIELDS & set(schema["properties"]), model.__name__
            assert schema["additionalProperties"] is False


def test_base_schema_still_exposes_prompts_and_input_reference():
    base = Cosmos3Request.model_json_schema()["$defs"]
    assert {"prompt", "negative_prompt"} <= set(base["TextToVideoRequest"]["properties"])
    assert {"prompt", "negative_prompt", "input_reference"} <= set(
        base["ImageToVideoRequest"]["properties"]
    )


PROMPT_REJECTED = "Multiview rejects prompt; supply a caption in every multiview.views[].prompt."
NEGATIVE_REJECTED = (
    "Multiview rejects negative_prompt; supply multiview.per_view_negative_prompt explicitly."
)


@pytest.mark.parametrize(
    ("mode", "field", "value", "message"),
    [
        (mode, field, value, message)
        for mode in ("text2video", "image2video")
        for field, message in (("prompt", PROMPT_REJECTED), ("negative_prompt", NEGATIVE_REJECTED))
        for value in ("x", None)
    ]
    + [
        (
            "image2video",
            "input_reference",
            IMAGE,
            "multiview image2video does not accept top-level input_reference.",
        )
    ],
)
def test_multiview_rejects_hidden_fields_by_name(mode, field, value, message):
    with pytest.raises(ValidationError) as caught:
        parse_multiview({**_multiview_mode_payload(mode), field: value})
    assert [(e["loc"], e["msg"]) for e in caught.value.errors()] == [
        ((mode,), f"Value error, {message}")
    ]


def test_multiview_frame_error_reports_enforced_minimum():
    with pytest.raises(ValidationError, match="greater than or equal to 2"):
        parse_multiview({**_multiview_payload(), "num_frames": 1})


@pytest.mark.parametrize("mode", ["text2video", "image2video"])
@pytest.mark.parametrize("frames", [2, 24, 93, 200, 400, 401])
def test_multiview_accepts_frames_up_to_the_multiview_maximum(mode, frames):
    payload = _multiview_payload()
    payload["model_mode"] = mode
    if mode == "image2video":
        payload["multiview"]["views"][0]["vision"] = IMAGE
    assert parse_multiview({**payload, "num_frames": frames}).num_frames == frames


@pytest.mark.parametrize("mode", ["text2video", "image2video"])
def test_multiview_rejects_frames_above_the_multiview_maximum(mode):
    payload = _multiview_payload()
    payload["model_mode"] = mode
    if mode == "image2video":
        payload["multiview"]["views"][0]["vision"] = IMAGE
    with pytest.raises(ValidationError, match="less than or equal to 401"):
        parse_multiview({**payload, "num_frames": 402})


def test_multiview_frames_below_the_recommended_minimum_warn(caplog):
    with caplog.at_level("WARNING", logger=multiview_models.__name__):
        parse_multiview({**_multiview_payload(), "num_frames": 9})
    assert "below the recommended minimum of 24" in caplog.text


def test_multiview_maximum_is_native_and_does_not_raise_other_modes():
    maximum = multiview_models.MULTIVIEW_MAX_NUM_FRAMES
    assert maximum == 401
    assert model_frame_count(maximum) == maximum
    schema = MultiviewCosmos3Request.model_json_schema()["$defs"]
    assert schema["MultiviewTextToVideoRequest"]["properties"]["num_frames"]["maximum"] == maximum
    assert schema["MultiviewImageToVideoRequest"]["properties"]["num_frames"]["maximum"] == maximum
    base = Cosmos3Request.model_json_schema()["$defs"]
    assert base["TextToVideoRequest"]["properties"]["num_frames"]["maximum"] == 397
    with pytest.raises(ValidationError):
        parse({"model_mode": "text2video", "prompt": "x", "resolution": "256", "num_frames": 398})


def test_media_base64_limits_derive_from_decoded_byte_limits():
    def max_length(annotated):
        return annotated.__metadata__[0].metadata[0].max_length

    assert max_length(generation_models.ImageReference) == base64_length(MAX_IMAGE_INPUT_BYTES)
    assert max_length(generation_models.VideoReference) == base64_length(MAX_VIDEO_INPUT_BYTES)
    assert max_length(multiview_models.LidarReference) == base64_length(MAX_LIDAR_INPUT_BYTES)
    # Image fields keep their historical base64 schema limit.
    assert max_length(generation_models.ImageReference) == 20_000_000
    # A base64 string at the limit decodes to at most the byte limit.
    for limit in (MAX_IMAGE_INPUT_BYTES, MAX_VIDEO_INPUT_BYTES, MAX_LIDAR_INPUT_BYTES):
        assert 3 * base64_length(limit) // 4 - 2 <= limit <= 3 * base64_length(limit) // 4


def test_multiview_reuses_the_base_media_references_and_camera_keys():
    assert multiview_models.ImageReference is generation_models.ImageReference
    assert multiview_models.VideoReference is generation_models.VideoReference
    assert multiview_models.MULTIVIEW_CAMERA_KEYS == typing.get_args(multiview_models.MultiviewCameraKey)
    assert len(set(multiview_models.MULTIVIEW_CAMERA_KEYS)) == 11


def test_multiview_defaults_to_wsm_input_and_camera_output():
    request = parse_multiview(_multiview_payload())
    assert request.multiview.control_modality == "wsm"
    assert request.multiview.output_modality == "camera"
    assert request.multiview.lidar is None


@pytest.mark.parametrize("modality", ["edge", "depth", "seg", "blur", "rgb"])
def test_multiview_rejects_non_wsm_input_modality(modality):
    with pytest.raises(ValidationError):
        parse_multiview(_multiview_payload(control_modality=modality))


def test_multiview_rejects_unknown_output_modality():
    with pytest.raises(ValidationError):
        parse_multiview(_multiview_payload(output_modality="lidar"))


def test_joint_output_requires_a_lidar_control():
    with pytest.raises(ValidationError, match="requires multiview.lidar.control"):
        parse_multiview(_multiview_payload(output_modality="camera_lidar"))


def test_lidar_control_requires_joint_output():
    with pytest.raises(ValidationError, match="output_modality 'camera_lidar'"):
        parse_multiview(_multiview_payload(lidar={"control": LIDAR}))


def test_joint_output_accepts_a_lidar_control():
    request = parse_multiview(
        _multiview_payload(output_modality="camera_lidar", lidar={"control": LIDAR})
    )
    assert request.multiview.output_modality == "camera_lidar"
    assert request.multiview.lidar.control == LIDAR


@pytest.mark.parametrize("model_variant", ["nano", "super"])
def test_non_multiview_variants_serve_the_base_models(model_variant):
    assert generator_api_models(model_variant) == (Cosmos3Request, Cosmos3Response)
    assert "multiview" not in str(Cosmos3Request.model_json_schema())
    assert "multiview" not in str(Cosmos3Response.model_json_schema())


def test_multiview_variant_serves_the_multiview_models():
    assert generator_api_models("multiview") == (
        MultiviewCosmos3Request,
        MultiviewCosmos3Response,
    )


@pytest.mark.parametrize(
    ("payload", "loc", "message"),
    [
        ({"model_mode": "text2video"}, ("text2video", "prompt"), "Field required"),
        (
            {"model_mode": "text2video", "prompt": " "},
            ("text2video", "prompt"),
            "Value error, prompt must be non-empty for text2video.",
        ),
        (
            {"model_mode": "image2video", "prompt": "x"},
            ("image2video", "input_reference"),
            "Field required",
        ),
        (
            {"model_mode": "image2video", "input_reference": None},
            ("image2video", "input_reference"),
            "Input should be a valid string",
        ),
        (
            {"model_mode": "text2video", "prompt": "x", "multiview": None},
            ("text2video", "multiview"),
            "Extra inputs are not permitted",
        ),
        (
            {**_multiview_payload(), "prompt": "x"},
            ("text2video", "multiview"),
            "Extra inputs are not permitted",
        ),
    ],
)
def test_non_multiview_validation_errors_match_the_base_contract(payload, loc, message):
    with pytest.raises(ValidationError) as caught:
        Cosmos3Request.model_validate(payload)
    errors = [(error["loc"], error["msg"]) for error in caught.value.errors()]
    assert errors == [(loc, message)]


@pytest.mark.parametrize("multiview", [None, {"videos": []}])
def test_base_response_rejects_a_multiview_field(multiview):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Cosmos3Response(b64_video="video", multiview=multiview)


@pytest.mark.parametrize("hint", ["edge", "blur", "depth", "seg", "wsm"])
@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_transfer_rejects_invalid_control_weights(hint, weight):
    with pytest.raises(ValidationError, match="control_weight"):
        parse(
            {
                "model_mode": "video2video",
                "transfer": {hint: {"video": VIDEO, "control_weight": weight}},
            }
        )


@pytest.mark.parametrize("weight", [0.0, 1e308])
def test_transfer_rejects_invalid_total_control_weight(weight):
    with pytest.raises(ValidationError, match="finite positive sum"):
        parse(
            {
                "model_mode": "video2video",
                "transfer": {
                    "edge": {"video": VIDEO, "control_weight": weight},
                    "depth": {"video": VIDEO, "control_weight": weight},
                },
            }
        )


def test_transfer_weights_preserve_defaults_and_allow_zero_weight_hint():
    request = parse(
        {
            "model_mode": "video2video",
            "input_reference": VIDEO,
            "transfer": {
                "edge": True,
                "blur": {"control_weight": 0.0},
                "depth": {"video": VIDEO},
            },
        }
    )
    assert request.transfer.edge is True
    assert request.transfer.blur.control_weight == 0.0
    assert request.transfer.depth.control_weight == 1.0
    assert request.transfer.control_guidance == 1.5
    assert request.guidance_scale == 3.0
