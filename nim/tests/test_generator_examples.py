# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Stable offline contracts for the editable Generator examples."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys

import pytest

from cosmos3_serving.generator.schemas import Cosmos3Request


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples import (  # noqa: E402
    generator_artifacts,
    generator_cases,
    run_generator,
)


def test_generator_example_modules_import_and_catalog_requests_validate():
    assert generator_cases.GENERATOR_CASES
    assert callable(run_generator.run_case)

    for case_id, request in generator_cases.SELECTABLE_GENERATOR_CASES.items():
        assert case_id
        if callable(request):
            # Multiview cases load their sample on demand; see test_multiview_smoke.py.
            continue
        assert json.loads(json.dumps(request)) == request
        Cosmos3Request.model_validate(request)


@pytest.mark.parametrize(
    ("case_id", "resolution"),
    [
        ("t2i-4step", "480_1_1"),
        ("i2v-4step", "480"),
    ],
)
def test_four_step_cases_are_explicit_and_profile_driven(case_id, resolution):
    selected = generator_cases.select_generator_cases(case_id, resolution="480")
    request = selected[0][1]

    assert selected[0][0] == case_id
    assert request["resolution"] == resolution
    assert {"num_inference_steps", "guidance_scale", "flow_shift"}.isdisjoint(request)
    Cosmos3Request.model_validate(request)


def test_multi_transfer_case_uses_spatially_aligned_controls():
    request = generator_cases.GENERATOR_CASES["transfer_multi_edge_depth_seg"]
    transfer = request["transfer"]

    control_urls = {
        transfer[hint]["video"]
        for hint in ("edge", "depth", "seg")
    }
    assert len(control_urls) == 1


def test_all_excludes_explicit_only_cases():
    selected_ids = {
        case_id
        for case_id, _ in generator_cases.select_generator_cases("all")
    }

    assert selected_ids.isdisjoint(
        generator_cases.EXPLICIT_ONLY_GENERATOR_CASES
    )


@pytest.mark.parametrize("case_id", ["edge-droid", "nano-droid"])
def test_droid_case_is_explicit_action_only_contract(case_id):
    selected = generator_cases.select_generator_cases(case_id)

    assert [selected_id for selected_id, _ in selected] == [case_id]
    request = selected[0][1]
    assert request["model_mode"] == "policy"
    assert request["input_reference"].startswith("data:image/jpeg;base64,")
    assert "mode" not in request["action_params"]
    assert request["action_params"]["domain_name"] == "droid_lerobot"
    assert request["action_params"]["action_chunk_size"] == 32
    assert {"raw_action_dim", "action_space", "image_size"}.isdisjoint(
        request["action_params"]
    )
    assert {
        "num_inference_steps",
        "guidance_scale",
        "flow_shift",
        "fps",
        "num_frames",
    }.isdisjoint(request)
    Cosmos3Request.model_validate(request)


def test_selector_maps_one_case_without_mutating_catalog():
    original = generator_cases.GENERATOR_CASES["t2i"].copy()

    selected = generator_cases.select_generator_cases(
        "examples/t2i.py",
        resolution="480",
    )

    assert selected == [
        (
            "t2i",
            {
                **original,
                "resolution": "480_1_1",
            },
        )
    ]
    assert generator_cases.GENERATOR_CASES["t2i"] == original


@pytest.mark.parametrize(
    ("selector", "resolution"),
    [
        ("unregistered.py", "480"),
        ("t2v", "1080"),
    ],
)
def test_selector_rejects_meaningless_inputs(selector, resolution):
    with pytest.raises(ValueError):
        generator_cases.select_generator_cases(
            selector,
            resolution=resolution,
        )


def test_duplicate_case_ids_fail_catalog_construction():
    with pytest.raises(ValueError, match="Duplicate generator case ID"):
        generator_cases.build_generator_catalog(
            (
                ("first.py", {"duplicate": {"prompt": "first"}}),
                ("second.py", {"duplicate": {"prompt": "second"}}),
            )
        )


@pytest.mark.parametrize(
    ("case_id", "response", "artifact_name", "artifact_bytes"),
    [
        (
            "image",
            {
                "b64_image": base64.b64encode(b"jpeg").decode(),
                "b64_video": None,
            },
            "vision.jpg",
            b"jpeg",
        ),
        (
            "video",
            {
                "b64_video": base64.b64encode(b"mp4").decode(),
                "action": {
                    "shape": [1, 2],
                    "dtype": "float32",
                    "action_mode": "policy",
                },
            },
            "vision.mp4",
            b"mp4",
        ),
        (
            "action-only",
            {
                "action": {
                    "data": [[0.0] * 8 for _ in range(32)],
                    "shape": [32, 8],
                    "dtype": "float32",
                    "raw_action_dim": 8,
                    "action_mode": "policy",
                    "domain_id": 8,
                },
            },
            "action.json",
            None,
        ),
    ],
)
def test_generator_artifacts_preserve_visual_modality(
    tmp_path, case_id, response, artifact_name, artifact_bytes
):
    output_dir, payload = generator_artifacts.begin_case(
        case_id,
        {"prompt": "hello"},
        output_root=tmp_path,
    )
    result = generator_artifacts.complete_case(
        output_dir,
        response,
        backend="unit",
        elapsed=1.25,
    )

    assert json.loads(payload) == {"prompt": "hello"}
    if artifact_bytes is not None:
        assert (output_dir / artifact_name).read_bytes() == artifact_bytes
    else:
        assert (output_dir / artifact_name).is_file()
        assert not (output_dir / "vision.jpg").exists()
        assert not (output_dir / "vision.mp4").exists()
    assert json.loads((output_dir / "result.json").read_text()) == result
    if response.get("action"):
        assert (output_dir / "action.json").is_file()


def test_generator_artifacts_assert_requested_video_frame_count(monkeypatch, tmp_path):
    output_dir, _ = generator_artifacts.begin_case(
        "frame-mismatch",
        {"num_frames": 101},
        output_root=tmp_path,
    )
    monkeypatch.setattr(generator_artifacts, "_video_frame_count", lambda _path: 100)

    with pytest.raises(ValueError, match="requested 101, got 100"):
        generator_artifacts.complete_case(
            output_dir,
            {"b64_video": base64.b64encode(b"mp4").decode()},
            backend="unit",
            elapsed=0,
            expected_video_frames=101,
        )


@pytest.mark.parametrize(
    "response",
    [
        {},
        {
            "b64_image": base64.b64encode(b"jpeg").decode(),
            "b64_video": base64.b64encode(b"mp4").decode(),
        },
        {"b64_video": "not-base64"},
    ],
)
def test_generator_artifacts_reject_invalid_media_contract(response, tmp_path):
    output_dir, _ = generator_artifacts.begin_case(
        "invalid",
        {"prompt": "hello"},
        output_root=tmp_path,
    )
    with pytest.raises(ValueError):
        generator_artifacts.complete_case(
            output_dir,
            response,
            backend="unit",
            elapsed=0,
        )


def test_failure_result_removes_stale_media(tmp_path):
    output_dir, _ = generator_artifacts.begin_case(
        "failure",
        {"prompt": "hello"},
        output_root=tmp_path,
    )
    for name in ("vision.jpg", "vision.mp4", "action.json"):
        (output_dir / name).write_text("stale")

    generator_artifacts.fail_case(
        output_dir,
        RuntimeError("server unavailable"),
        backend="http",
        elapsed=0.5,
        http_status=503,
    )

    result = json.loads((output_dir / "result.json").read_text())
    assert result["error"] == "RuntimeError: server unavailable"
    assert result["http_status"] == 503
    for name in ("vision.jpg", "vision.mp4", "action.json"):
        assert not (output_dir / name).exists()


class _FakeResponse:
    def __init__(self, status_code, text):
        self.status_code = status_code
        self.text = text
        self.ok = status_code < 400


_GUARDRAIL_BODY = json.dumps(
    {
        "error": {
            "message": "This request has been blocked by our AI guidelines.",
            "type": "UnprocessableEntityError",
            "code": 422,
        }
    }
)
_VALIDATION_BODY = json.dumps(
    {"error": {"message": "seed: bad", "type": "UnprocessableEntityError", "code": 422}}
)


@pytest.mark.parametrize(
    ("case_id", "body", "tolerated"),
    [
        ("transfer_derived_edge_robot", _GUARDRAIL_BODY, True),
        ("transfer_derived_blur_robot", _GUARDRAIL_BODY, True),
        ("transfer_precomputed_edge", _GUARDRAIL_BODY, True),
        ("transfer_derived_edge_robot", _VALIDATION_BODY, False),
        ("t2v", _GUARDRAIL_BODY, False),
    ],
)
def test_guardrail_block_is_warning_only_for_tolerated_cases(
    monkeypatch, tmp_path, case_id, body, tolerated
):
    monkeypatch.setattr(
        run_generator.requests,
        "post",
        lambda *_args, **_kwargs: _FakeResponse(422, body),
    )

    if tolerated:
        assert run_generator.run_case(case_id, {"prompt": "x"}, output_root=tmp_path) is None
    else:
        with pytest.raises(RuntimeError):
            run_generator.run_case(case_id, {"prompt": "x"}, output_root=tmp_path)
    result = json.loads((tmp_path / case_id / "result.json").read_text())
    assert result["http_status"] == 422
