# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Joint smoke admission and output checks, without a GPU server."""

import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
import pytest
from safetensors.numpy import save, load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples import generator_artifacts, multiview, multiview_daytime, run_generator
from cosmos3_serving.generator.schemas import MULTIVIEW_CAMERA_KEYS, MultiviewCosmos3Request


def test_daytime_download_verifies_and_reuses_only_matching_cached_files(tmp_path, monkeypatch):
    name = "daytime_scene/wsm/example.mp4"
    payload = b"sample control"
    checksums = {name: hashlib.sha256(payload).hexdigest()}
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(multiview_daytime, "urlopen", download)
    fetch = multiview_daytime._fetch
    path = fetch(tmp_path, name, checksums)
    assert fetch(tmp_path, name, checksums).read_bytes() == payload
    assert len(calls) == 1
    path.write_bytes(b"damaged")
    assert fetch(tmp_path, name, checksums).read_bytes() == payload
    assert len(calls) == 2
    with pytest.raises(multiview.ExampleRequestError, match="checksum mismatch"):
        fetch(tmp_path, name, {name: "0" * 64})
    assert path.read_bytes() == payload


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "control.mp4").write_bytes(b"fixture")
    (tmp_path / "hdmap.safetensors").write_bytes(
        save({"frames": np.zeros((3, 1, 128, 1800), dtype=np.float32)})
    )
    manifest = {
        "model_mode": "image2video", "prompt": "A road", "fps": 30,
        "aspect_ratio": "16,9",
        "multiview": {"per_view_negative_prompt": "", "views": [
            {"camera_key": key, "prompt": "A road", "control_path": "control.mp4",
             "vision_path": "unused.mp4"} for key in MULTIVIEW_CAMERA_KEYS
        ]},
        "lidar": {"control_path": "hdmap.safetensors"},
    }
    (tmp_path / "inputs.json").write_text(json.dumps(manifest))
    return tmp_path, manifest


def test_joint_request_is_wsm_and_hdmap_without_rgb(inputs):
    root, _ = inputs
    request = multiview.build_request(root, joint_lidar=True)
    MultiviewCosmos3Request.model_validate(request)
    assert request["model_mode"] == "text2video"
    assert "prompt" not in request
    assert request["num_frames"] == 200
    assert "fps" not in request
    assert request["multiview"]["output_modality"] == "camera_lidar"
    assert all("control" in view and "vision" not in view
               for view in request["multiview"]["views"])


@pytest.mark.parametrize("joint", [False, True])
def test_default_daytime_sample_accepts_seven_cameras(inputs, monkeypatch, joint):
    root, manifest = inputs
    manifest["model_mode"] = "text2video"
    manifest.pop("aspect_ratio")
    views = [view for view in manifest["multiview"]["views"]
             if view["camera_key"] in multiview.DAYTIME_CAMERAS]
    for view in views:
        view.pop("vision_path")
    manifest["multiview"]["views"] = views

    def sample(*, include_lidar):
        assert include_lidar == joint
        return root, manifest

    monkeypatch.delenv(multiview.INPUT_ROOT_ENV, raising=False)
    monkeypatch.setattr(multiview, "daytime_manifest", sample)
    request = multiview.build_request(joint_lidar=joint)
    MultiviewCosmos3Request.model_validate(request)
    assert len(request["multiview"]["views"]) == 7
    assert ("lidar" in request["multiview"]) == joint
    assert "fps" not in request


def test_joint_request_builds_outside_pytest_import_environment(inputs):
    subprocess.run(
        [sys.executable, "-c",
         "from pathlib import Path; from examples.multiview import build_request; "
         "import sys; build_request(Path(sys.argv[1]), joint_lidar=True)",
         str(inputs[0])],
        cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True,
    )


def test_camera_smoke_reuses_wsm_without_requesting_lidar(inputs):
    root, manifest = inputs
    for view in manifest["multiview"]["views"]:
        view.pop("vision_path")
    manifest["model_mode"] = "text2video"
    manifest.pop("aspect_ratio")
    (root / "inputs.json").write_text(json.dumps(manifest))
    request = multiview.build_request(root)
    MultiviewCosmos3Request.model_validate(request)
    assert request["multiview"]["output_modality"] == "camera"
    assert "lidar" not in request["multiview"]
    assert "lidar" not in request


def test_camera_case_ignores_lidar_control_override(inputs, monkeypatch):
    root, manifest = inputs
    for view in manifest["multiview"]["views"]:
        view.pop("vision_path")
    (root / "inputs.json").write_text(json.dumps(manifest))
    monkeypatch.setenv(multiview.INPUT_ROOT_ENV, str(root))
    monkeypatch.setenv(multiview.LIDAR_CONTROL_ENV, str(root / "hdmap.safetensors"))
    request = multiview.camera_request()
    assert request["multiview"]["output_modality"] == "camera"
    assert "lidar" not in request["multiview"]
    assert multiview.lidar_request()["multiview"]["output_modality"] == "camera_lidar"


def test_lidar_control_requires_joint_case(inputs):
    with pytest.raises(multiview.ExampleRequestError):
        multiview.build_request(inputs[0], lidar_control=inputs[0] / "hdmap.safetensors")


@pytest.mark.parametrize("missing", ["camera", "wsm", "lidar"])
def test_joint_request_requires_complete_controls(inputs, missing):
    root, manifest = inputs
    if missing == "camera":
        manifest["multiview"]["views"].pop()
    elif missing == "wsm":
        del manifest["multiview"]["views"][0]["control_path"]
    else:
        del manifest["lidar"]
    (root / "inputs.json").write_text(json.dumps(manifest))
    with pytest.raises(multiview.ExampleRequestError):
        multiview.build_request(root, joint_lidar=True)


@pytest.fixture
def lidar():
    frames = np.zeros((3, 1, 128, 1800), dtype=np.float32)
    return {
        "b64_frames": base64.b64encode(save({"frames": frames})).decode(),
        "shape": list(frames.shape), "num_frames": 1, "fps": 10,
        "apply_validity_mask": True,
    }


def test_lidar_artifact_is_saved_and_stale_output_is_removed(tmp_path, lidar):
    result = generator_artifacts._write_lidar_output(tmp_path, lidar)
    assert "b64_frames" not in result
    assert load_file(tmp_path / result["path"])["frames"].shape == (3, 1, 128, 1800)
    generator_artifacts.begin_case(tmp_path.name, {}, output_root=tmp_path.parent)
    assert not (tmp_path / "lidar.safetensors").exists()


# 1-frame 32x32 VP9-in-MP4, generated once from a rawvideo source.
# The test container's ffmpeg and PyAV are decode-only builds; this avoids
# any encoder dependency while remaining decodable by av.open(..., mode="r").
_ONE_FRAME_VP9_MP4 = (
    "AAAAHGZ0eXBpc29tAAACAGlzb21pc28ybXA0MQAAAAhmcmVlAAAAJW1kYXSCSYNCAAHwAfYAOCQc"
    "GEoAADBgAAAQ3//9WRWAAAAAAu5tb292AAAAbG12aGQAAAAAAAAAAAAAAAAAAAPoAAAAZAABAAAB"
    "AAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAACAAACGXRyYWsAAABcdGtoZAAAAAMAAAAAAAAAAAAAAAEAAAAAAAAA"
    "ZAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAIAAA"
    "ACAAAAAAACRlZHRzAAAAHGVsc3QAAAAAAAAAAQAAAGQAAAAAAAEAAAAAAZFtZGlhAAAAIG1kaGQA"
    "AAAAAAAAAAAAAAAAACgAAAAEAFXEAAAAAAAtaGRscgAAAAAAAAAAdmlkZQAAAAAAAAAAAAAAAFZp"
    "ZGVvSGFuZGxlcgAAAAE8bWluZgAAABR2bWhkAAAAAQAAAAAAAAAAAAAAJGRpbmYAAAAcZHJlZgAA"
    "AAAAAAABAAAADHVybCAAAAABAAAA/HN0YmwAAACYc3RzZAAAAAAAAAABAAAAiHZwMDkAAAAAAAAA"
    "AQAAAAAAAAAAAAAAAAAAAAAAIAAgAEgAAABIAAAAAAAAAAEXTGF2YzYzLjEuMTAxIGxpYnZweC12"
    "cDkAAAAAAAAAAAAY//8AAAAUdnBjQwEAAAAACoICAgIAAAAAAApmaWVsAQAAAAAUYnRydAAAAAAA"
    "AAkQAAAAAAAAABhzdHRzAAAAAAAAAAEAAAABAAAEAAAAABxzdHNjAAAAAAAAAAEAAAABAAAAAQAA"
    "AAEAAAAUc3RzegAAAAAAAAAdAAAAAQAAABRzdGNvAAAAAAAAAAEAAAAsAAAAYXVkdGEAAABZbWV0"
    "YQAAAAAAAAAhaGRscgAAAAAAAAAAbWRpcmFwcGwAAAAAAAAAAAAAAAAsaWxzdAAAACSpdG9vAAAA"
    "HGRhdGEAAAABAAAAAExhdmY2My4xLjEwMQ=="
)


def test_joint_http_success_decodes_all_cameras_and_lidar(inputs, tmp_path, lidar, monkeypatch):
    encoded = _ONE_FRAME_VP9_MP4
    output = {
        "videos": [{"camera_key": key, "b64_video": encoded} for key in MULTIVIEW_CAMERA_KEYS],
        "camera_order": list(MULTIVIEW_CAMERA_KEYS), "lidar": lidar,
    }

    class Response:
        ok = True
        status_code = 200

        def json(self):
            return {"multiview": output}

    monkeypatch.setattr(run_generator.requests, "post", lambda *a, **kw: Response())
    request = multiview.build_request(inputs[0], joint_lidar=True)
    request["num_frames"] = 1
    result = run_generator.run_case(
        multiview.LIDAR_CASE_ID, request, output_root=tmp_path / "outputs"
    )
    assert all(item["frames"] == 1 for item in result["multiview"]["videos"])
    assert result["multiview"]["lidar"]["num_frames"] == 1
    assert len(list((tmp_path / "outputs/multiview-lidar").glob("*.mp4"))) == 11


@pytest.mark.parametrize("fault", ["base64", "shape", "count", "nan", "range", "validity"])
def test_lidar_validation_rejects_corruption(tmp_path, lidar, fault):
    if fault == "base64":
        lidar["b64_frames"] = "bad!"
    elif fault == "shape":
        lidar["shape"] = [3, 2, 128, 1800]
    elif fault == "count":
        lidar["num_frames"] = 2
    else:
        frames = np.zeros((3, 1, 128, 1800), dtype=np.float32)
        if fault == "nan":
            frames[0, 0, 0, 0] = np.nan
        elif fault == "range":
            frames[0, 0, 0, 0] = -1
        else:
            frames[2, 0, 0, 0] = 0.5
        lidar["b64_frames"] = base64.b64encode(save({"frames": frames})).decode()
    with pytest.raises(ValueError):
        generator_artifacts._write_lidar_output(tmp_path, lidar)


@pytest.mark.parametrize("missing", ["camera", "lidar"])
def test_http_success_with_missing_joint_output_fails(inputs, tmp_path, monkeypatch, missing):
    root, _ = inputs
    request = multiview.build_request(root, joint_lidar=True)
    cameras = list(MULTIVIEW_CAMERA_KEYS)
    if missing == "camera":
        cameras.pop()
    output = {"videos": [{"camera_key": key} for key in cameras], "camera_order": cameras}

    class Response:
        ok = True
        status_code = 200

        def json(self):
            return {"multiview": output}

    monkeypatch.setattr(run_generator.requests, "post", lambda *a, **kw: Response())
    with pytest.raises(ValueError):
        run_generator.run_case(
            multiview.LIDAR_CASE_ID, request, output_root=tmp_path / "outputs"
        )
    result = json.loads((tmp_path / "outputs/multiview-lidar/result.json").read_text())
    assert "error" in result


def test_multiview_cases_are_explicit_only_and_built_lazily(inputs, monkeypatch):
    from examples import generator_cases

    assert multiview.CASE_ID not in generator_cases.GENERATOR_CASES
    assert multiview.LIDAR_CASE_ID not in generator_cases.GENERATOR_CASES
    assert callable(generator_cases.EXPLICIT_ONLY_GENERATOR_CASES[multiview.CASE_ID])
    assert generator_cases.GENERATOR_CASE_TIMEOUT_SECONDS[multiview.CASE_ID] == 3600

    (inputs[0] / "unused.mp4").write_bytes(b"fixture")
    monkeypatch.setenv(multiview.INPUT_ROOT_ENV, str(inputs[0]))
    ((camera_id, camera),) = generator_cases.select_generator_cases(multiview.CASE_ID)
    ((lidar_id, lidar),) = generator_cases.select_generator_cases(multiview.LIDAR_CASE_ID)
    assert (camera_id, lidar_id) == (multiview.CASE_ID, multiview.LIDAR_CASE_ID)
    assert camera["multiview"]["output_modality"] == "camera"
    assert lidar["multiview"]["output_modality"] == "camera_lidar"
