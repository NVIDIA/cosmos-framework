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

"""The inferencer's three refusals of autoregression and how T4 block 2 lifts them: unchanged without the driver (the
released route, D-T4-10), lifted for a recognised causal student with it. The gate is `ar_requests.ar_driver_available`
(find_spec), patched here both ways; no executor is loaded."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from cosmos_framework.inference import inferencer
from cosmos_framework.inference.preprocessing import ar_requests, control_requests
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_FIXTURES = Path(__file__).resolve().parent / "config" / "tests" / "fixtures"


def _document(name: str) -> dict[str, Any]:
    document = json.loads((_FIXTURES / f"causal-student.{name}.config.json").read_text())["model"]["config"]
    # the settings view the inferencer hands to build_sample needs the few generic keys the fixtures trimmed away
    document.setdefault("tokenizer", {})["temporal_compression_factor"] = 4
    document.setdefault("vlm_config", {})["model_name"] = "Qwen/Qwen3-VL-8B-Instruct"
    document["simulation_mode"] = None
    return document


def _request(tmp_path: Path, **fields: Any) -> OmniSampleOverrides:
    return OmniSampleOverrides(
        name="ar", output_dir=tmp_path / "ar", prompt="A red cube rolls.", num_frames=17, **fields
    )


@pytest.fixture(params=[False, True], ids=["driver-absent", "driver-present"])
def driver(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setattr(ar_requests, "ar_driver_available", lambda: request.param)
    return request.param


# --- the run-level recogniser (inferencer.run calls it before the parallelism setup) ---------------------------------


def test_student_for_run_keeps_the_released_refusal_without_the_driver_and_recognises_with_it(driver: bool) -> None:
    sf_dmd = _document("sf_dmd")
    tf = _document("tf")
    if not driver:
        with pytest.raises(ValueError) as excinfo:
            ar_requests.student_for_run(sf_dmd)
        assert str(excinfo.value) == control_requests.SF_DMD_STUDENT_REFUSED  # verbatim (RF-032-4 D2)
        assert ar_requests.student_for_run(tf) is None  # not the six-key form: refused later by the bidirectional path
    else:
        assert ar_requests.student_for_run(sf_dmd).kind == "SF_DMD"  # type: ignore[union-attr]
        assert ar_requests.student_for_run(tf).kind == "TF"  # type: ignore[union-attr]
    assert ar_requests.student_for_run({"video_temporal_causal": False}) is None


def test_student_for_run_reads_the_omegaconf_view_on_both_sides(monkeypatch: pytest.MonkeyPatch) -> None:
    view = OmegaConf.create(_document("sf_dmd"))
    monkeypatch.setattr(ar_requests, "ar_driver_available", lambda: False)
    with pytest.raises(ValueError, match="autoregressive \\(SF-DMD\\) Transfer student"):
        ar_requests.student_for_run(view)
    monkeypatch.setattr(ar_requests, "ar_driver_available", lambda: True)
    assert ar_requests.student_for_run(view).is_sf_dmd_transfer  # type: ignore[union-attr]


# --- the field gate ------------------------------------------------------------------------------------------------------


def test_the_interactive_fields_are_refused_by_default_and_admitted_for_a_student(tmp_path: Path) -> None:
    request = _request(tmp_path, autoregressive=True, ar_use_text_cache=True)
    with pytest.raises(ValueError, match="does not support active options: ar_use_text_cache, autoregressive"):
        inferencer._validate_supported(request)
    inferencer._validate_supported(request, allow_autoregressive=True)
    with pytest.raises(ValueError, match="does not support active options"):
        inferencer._validate_request(request, OmegaConf.create(_document("tf")))
    inferencer._validate_request(request, OmegaConf.create(_document("tf")), allow_autoregressive=True)


def test_sigma_diffusion_forcing_passes_the_gate_of_a_student_and_reaches_the_built_sample(tmp_path: Path) -> None:
    """legacy inference.py:4411-4417 reads the request's ``sigma_diffusion_forcing`` in the autoregressive branch; the
    bidirectional path keeps its refusal."""
    request = _request(tmp_path, sigma_diffusion_forcing=0.5)
    with pytest.raises(ValueError, match="does not support active options: sigma_diffusion_forcing"):
        inferencer._validate_supported(request)
    inferencer._validate_supported(request, allow_autoregressive=True)
    settings = OmegaConf.create(_document("tf"))
    inferencer._validate_request(request, settings, allow_autoregressive=True)
    sample = inferencer._build_sample(request, settings, allow_autoregressive=True)
    assert sample.autoregressive is True and sample.sigma_diffusion_forcing == 0.5


# --- the resolved-sample refusal --------------------------------------------------------------------------------------------


def test_a_causal_checkpoint_is_refused_at_build_time_unless_the_student_was_recognised(tmp_path: Path) -> None:
    settings = OmegaConf.create(_document("tf"))
    request = _request(tmp_path)  # autoregressive unset: the causal checkpoint resolves it to True
    with pytest.raises(ValueError, match="unsupported modality or autoregression"):
        inferencer._build_sample(request, settings)
    sample = inferencer._build_sample(request, settings, allow_autoregressive=True)
    assert sample.autoregressive is True
    # an explicit autoregressive=false request on a causal checkpoint still builds on the bidirectional path
    assert inferencer._build_sample(_request(tmp_path, autoregressive=False), settings).autoregressive is False


def test_prepare_and_build_thread_the_flag(tmp_path: Path) -> None:
    requests = tmp_path / "requests.jsonl"  # one request per line; a .json file holds a single request dict
    requests.write_text(
        json.dumps({"name": "ar", "prompt": "A red cube rolls.", "num_frames": 17, "autoregressive": True}) + "\n"
    )
    view = {"model": {"config": _document("tf")}}
    # without the flag both stages keep the released refusals (loud by default, a receipt under skip_invalid_samples)
    with pytest.raises(ValueError, match="does not support active options: autoregressive"):
        inferencer._prepare_requests([requests], tmp_path / "out", view, None, write_receipts=False)
    receipts = inferencer._prepare_requests(
        [requests], tmp_path / "out", view, None, skip_invalid_samples=True, write_receipts=False
    )
    assert len(receipts) == 1 and isinstance(receipts[0], inferencer.SampleOutputs)
    prepared = inferencer._prepare_requests(
        [requests], tmp_path / "out", view, None, write_receipts=False, allow_autoregressive=True
    )
    assert len(prepared) == 1 and not isinstance(prepared[0], inferencer.SampleOutputs)
    with pytest.raises(ValueError, match="unsupported modality or autoregression"):
        inferencer._build_samples(prepared, view, write_receipts=False)
    samples, skipped = inferencer._build_samples(prepared, view, write_receipts=False, allow_autoregressive=True)
    assert len(samples) == 1 and samples[0].autoregressive is True and not skipped


# --- the single-sample batch rule and the setup pin are the admission's, not the inferencer's -------------------------------


def test_the_single_sample_message_and_the_dispatch_hook_are_pinned_in_the_inferencer_source() -> None:
    source = Path(inferencer.__file__).read_text()
    assert source.count("ar_requests.student_for_run(") == 1
    assert source.count("ar_requests.pin_ar_setup(") == 1
    assert source.count("ar_dispatch.run_autoregressive_sample(") == 1  # the one dispatch hook (split rule)
    assert "ar_requests.AR_SINGLE_SAMPLE_BATCHES" in source
    # A3 (§42.3): the mesh pin follows legacy's scope -- only the SF-DMD Transfer student is pinned; no up-front refusal
    assert "ar_parallelism_refused" not in source
    assert source.count("pin_parallelism=student.is_sf_dmd_transfer,") == 1
    message = ar_requests.ar_context_parallel_refused(mode="video2video", cp_size=2)
    assert "cp_size=2" in message and "--cp-size 1" in message  # names the fix (QA ask)
    # the SF-DMD pin re-derives the replica layout and loads on the pinned mesh (legacy args.py:2871-2872); a supplied
    # executor's mesh cannot be re-derived
    assert source.count("replica_layout(rank, world_size, cp_size * cfgp_size)") == 1
    assert source.count("ar_requests.ar_supplied_executor_mesh_refused(") == 1
    pinned = ar_requests.ar_supplied_executor_mesh_refused(cp_size=1, cfgp_size=2)
    assert "pins cp_size = cfgp_size = 1" in pinned and "cp_size=1 cfgp_size=2" in pinned
    # the recogniser runs where the released route read the snapshot: after the parallelism setup and setup_args.json
    assert source.index('"setup_args.json"') < source.index("ar_requests.student_for_run(")
    assert "conditioning_image=images[0]" in source  # the prepare loop's loaded clip reaches the ARRequest (D ask)
    # T4b: the action arm's ActionSampleInputs of the (single) action sample reaches the ARRequest
    assert "action_inputs.append(inputs)" in source
    assert "action=action_inputs[0] if action_inputs else None" in source
    assert "control_requests.SF_DMD_STUDENT_REFUSED" not in source  # the released refusal moved behind student_for_run


def test_the_dispatch_hook_hands_the_multiview_entries_to_the_admission() -> None:
    """T4c: the one dispatch hook passes the sample's chunk-0 entries (None for every single-view sample)."""
    from cosmos_framework.inference import inferencer

    source = Path(inferencer.__file__).read_text(encoding="utf-8")
    assert source.count("ar_dispatch.run_autoregressive_sample(") == 1
    assert "multiview=multiview_samples[0]," in source
    # slice 4: the setup refusal takes the separate-decode knob too (multi-line call), and the text guardrail reaches the
    # dispatch bound to the runners
    assert source.count("multiview_ar_requests.refuse_multiview_setup(") == 1
    assert "use_separate_pipeline_vision_decode_gpu=use_separate_pipeline_vision_decode_gpu," in source
    assert "else functools.partial(_run_text_guardrail, guardrail_runners)" in source
    # T4d J4: the joint LiDAR allowance follows the recognised student into the field gate
    assert "allow_joint_lidar=ar_requests.joint_lidar_admitted(student)," in source
    assert (
        'ar_requests.student_for_run(view["model"]["config"], root_config=view)' in source
    )  # the ROOT document: per_view_captions


def test_the_field_gate_refuses_the_serialized_inputs_of_a_forward_dynamics_multiview_request(tmp_path: Path) -> None:
    """tensors_file / pickle_file were admitted only for the robot multiview action arm, which was removed with the
    separate-camera multiview action conditioning layout; every request now keeps the generic refusal."""
    from cosmos_framework.inference.preprocessing.omni_requests import ModelMode

    serialized = tmp_path / "batch.pkl"
    serialized.write_bytes(b"not read by the gate")
    views = [{"camera_key": f"cam{index}"} for index in range(3)]
    request = _request(
        tmp_path,
        model_mode=ModelMode.FORWARD_DYNAMICS,
        autoregressive=True,
        action_condition=True,
        pickle_file=str(serialized),
        multiview={"views": views, "load_caption_from_data": False},
    )
    with pytest.raises(ValueError, match="does not support active options: .*pickle_file"):
        inferencer._validate_supported(request, allow_autoregressive=True)
    tensors = request.model_copy(update={"pickle_file": None, "tensors_file": serialized})
    with pytest.raises(ValueError, match="does not support active options: .*tensors_file"):
        inferencer._validate_supported(tensors, allow_autoregressive=True)
    assert inferencer._ar_admission(True, False) == {"allow_autoregressive": True}
