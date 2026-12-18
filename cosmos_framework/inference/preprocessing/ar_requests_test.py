# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Admission of causal students (T4 block 2): the recogniser over the three student kinds, the request-time checks,
the D8 setup contract and the ``ARRequest`` block 3 consumes.

Fixtures under ``inference/config/tests/fixtures/causal-student.{tf,tf_dcm,sf_dmd}.config.json``: the re-exported
Sim-Transfer SF-DMD student (2026-10-29), Sheng Zhang's Bimanual Stage-1 TF checkpoint config
(``teacher_forcing_frames_per_chunk`` 2, no fixed sampler) and a Stage-2 TF-dCM document synthesized from the SF-DMD one;
``model.config`` trimmed to the admission keys.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from cosmos_framework.inference.preprocessing import ar_requests, control_requests
from cosmos_framework.inference.preprocessing.ar_requests import (
    AR_REQUEST_FIELDS,
    UNSUPPORTED_CAUSAL_STAGE,
    ARRequest,
    admit_ar_request,
    ar_context_parallel_refused,
    ar_driver_available,
    ar_mode_for,
    fixed_step_t_list,
    latent_frames_for_pixel_frames,
    pin_ar_setup,
    recognise_causal_student,
    require_causal_transfer_pyav,
    setup_contract_log_line,
    supplied_ar_batch,
    trained_horizon_warning,
)
from cosmos_framework.inference.preprocessing.control_requests import TransferSampleInputs
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides, TransferHintKey

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_FIXTURES = Path(__file__).resolve().parent.parent / "config" / "tests" / "fixtures"
_KINDS = {"tf": "TF", "tf_dcm": "TF_DCM", "sf_dmd": "SF_DMD"}
_T_LIST = (1.0, 0.9375, 0.8333333333333334, 0.625)
_SEED = 7


def _document(name: str) -> dict[str, Any]:
    return json.loads((_FIXTURES / f"causal-student.{name}.config.json").read_text())["model"]["config"]


# --- recogniser -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_the_three_student_kinds_are_recognised_from_the_published_document(name: str) -> None:
    student = recognise_causal_student(_document(name))
    assert student is not None and student.kind == _KINDS[name]
    if name == "tf":
        assert student.sampler_mode == "rf" and student.distilled_num_steps is None and student.t_list is None
        assert student.frames_per_chunk == 2 and student.attention_sink_size == 0
        assert student.kv_cache_inference_size is None and student.causal_training_strategy == "teacher_forcing"
    else:
        assert student.sampler_mode == "distilled" and student.distilled_num_steps == 4 and student.t_list == _T_LIST
        assert (
            student.frames_per_chunk == 1 and student.attention_sink_size == 1 and student.kv_cache_inference_size == 51
        )
    # The six-key Transfer contract (control_requests, unchanged) names the distilled causal Transfer students: the
    # Stage-2 and Stage-3 documents carry the same six keys; the Stage-1 TF one (no fixed sampler, 2 frames per chunk) not.
    assert student.is_sf_dmd_transfer is (name != "tf")
    assert student.is_sf_dmd_transfer == control_requests.is_sf_dmd_transfer_config(_document(name))
    assert student.replay_policy is not None and student.replay_policy["clean_pass_causality"] == "frame"


def test_the_recogniser_reads_an_omegaconf_settings_view_like_the_inferencer_holds() -> None:
    settings = OmegaConf.create(_document("sf_dmd"))
    student = recognise_causal_student(settings)
    assert student is not None and student.kind == "SF_DMD" and student.t_list == _T_LIST and student.is_sf_dmd_transfer


def test_a_bidirectional_checkpoint_is_not_a_student() -> None:
    assert (
        recognise_causal_student({"video_temporal_causal": False, "fixed_step_sampler_config": {"t_list": [1.0]}})
        is None
    )
    assert recognise_causal_student({}) is None


def test_the_self_forcing_training_spelling_uses_the_distilled_sampler_whatever_its_strategy() -> None:
    document = _document("sf_dmd")
    document["simulation_mode"] = "self_forcing"
    document["causal_training_strategy"] = "teacher_forcing"  # an inherited strategy, as the original's comment says
    student = recognise_causal_student(document)
    assert student is not None and student.kind == "SF_DMD" and student.is_self_forcing
    document["fixed_step_sampler_config"] = None
    with pytest.raises(ValueError, match="not one of the supported autoregressive stages"):
        recognise_causal_student(document)


@pytest.mark.parametrize(
    ("strategy", "fixed"),
    [("teacher_forcing", True), ("teacher_forcing_dcm", False), ("none", False), ("unknown", True), (None, False)],
)
def test_unsupported_stages_are_refused_with_the_stage_named(strategy: str | None, fixed: bool) -> None:
    document = _document("sf_dmd")
    document["causal_training_strategy"] = strategy
    if not fixed:
        document["fixed_step_sampler_config"] = None
    with pytest.raises(ValueError) as excinfo:
        recognise_causal_student(document)
    assert str(excinfo.value) == UNSUPPORTED_CAUSAL_STAGE.format(
        strategy=strategy, fixed_step="present" if fixed else "absent", simulation_mode=None
    )


def test_the_distilled_schedule_drops_the_terminal_zero_the_original_appends_itself() -> None:
    assert fixed_step_t_list({"fixed_step_sampler_config": {"t_list": [1.0, 0.5, 0.0]}}) == (1.0, 0.5)
    assert fixed_step_t_list({"fixed_step_sampler_config": {"t_list": [1.0, 0.5]}}) == (1.0, 0.5)
    assert fixed_step_t_list({"fixed_step_sampler_config": None}) is None
    with pytest.raises(ValueError, match="only the terminal 0.0"):
        fixed_step_t_list({"fixed_step_sampler_config": {"t_list": [0.0]}})
    with pytest.raises(ValueError, match="t_list is missing"):
        fixed_step_t_list({"fixed_step_sampler_config": {"sample_type": "sde"}})


# --- request-time checks ----------------------------------------------------------------------------------------------------


def test_the_pyav_major_check_is_the_originals(monkeypatch: pytest.MonkeyPatch) -> None:
    import av

    monkeypatch.setattr(av, "__version__", "18.1.0")
    require_causal_transfer_pyav()
    monkeypatch.setattr(av, "__version__", "17.0.0")
    with pytest.raises(RuntimeError, match=r"PyAV >=18,<19 .* found PyAV 17.0.0"):
        require_causal_transfer_pyav()
    monkeypatch.setattr(av, "__version__", "19.0.0")
    with pytest.raises(RuntimeError, match="found PyAV 19.0.0"):
        require_causal_transfer_pyav()


def test_latent_frames_and_the_trained_horizon_follow_the_original() -> None:
    assert latent_frames_for_pixel_frames(1, 4) == 1
    assert latent_frames_for_pixel_frames(93, 4) == 24
    assert latent_frames_for_pixel_frames(201, 4) == 51
    assert latent_frames_for_pixel_frames(202, 4) == 52
    assert trained_horizon_warning(51, 1) is None
    assert trained_horizon_warning(52, 1) == (
        "Requested 52 latent frames but AR transfer checkpoints were trained on clips of at most 51 latent frames; "
        "quality may degrade past the trained horizon."
    )
    assert trained_horizon_warning(151, 2) is None
    assert "most 151 latent frames" in (trained_horizon_warning(152, 2) or "")


# --- setup contract (D8) ------------------------------------------------------------------------------------------------------


def test_the_setup_contract_pins_the_runtime_and_lists_the_transitions() -> None:
    contract = pin_ar_setup(
        use_torch_compile=True,
        use_cuda_graphs=False,
        compiled_region="all",
        diffusion_cache=True,
        cp_size=2,
        cfgp_size=2,
    )
    assert (contract.cp_size, contract.cfgp_size, contract.diffusion_cache, contract.cfgp_enabled) == (
        1,
        1,
        False,
        False,
    )
    assert contract.use_torch_compile is True and contract.use_cuda_graphs is True
    assert contract.compiled_region == "language"
    assert contract.transitions == (
        "use_cuda_graphs=False->True",
        "compiled_region='all'->'language'",
        "diffusion_cache=True->False",
        "cp_size=2->1",
        "cfgp_size=2->1",
    )
    assert setup_contract_log_line(contract) == (
        "Applying the SF-DMD Transfer runtime contract; overriding use_cuda_graphs=False->True, "
        "compiled_region='all'->'language', diffusion_cache=True->False, cp_size=2->1, cfgp_size=2->1."
    )
    eager = pin_ar_setup(
        use_torch_compile=False,
        use_cuda_graphs=False,
        compiled_region="language",
        diffusion_cache=False,
        cp_size=0,
        cfgp_size=0,
    )
    assert eager.use_cuda_graphs is False and eager.transitions == () and setup_contract_log_line(eager) is None
    with pytest.raises(ValueError, match="CUDA graphs require torch.compile"):
        pin_ar_setup(
            use_torch_compile=False,
            use_cuda_graphs=True,
            compiled_region="language",
            diffusion_cache=False,
            cp_size=1,
            cfgp_size=1,
        )


def test_the_setup_contract_pins_the_mesh_for_the_sf_dmd_transfer_student_only() -> None:
    """A3: legacy applies the contract to the SF-DMD Transfer student alone (args.py:2837-2839); a TF / TF-dCM / action
    student keeps the validated mesh and cfgp_enabled feeds cfg_active (omni_mot_causal_model.py:2208)."""
    carried = pin_ar_setup(
        use_torch_compile=False,
        use_cuda_graphs=False,
        compiled_region="language",
        diffusion_cache=False,
        cp_size=1,
        cfgp_size=2,
        pin_parallelism=False,
    )
    assert (carried.cp_size, carried.cfgp_size, carried.cfgp_enabled) == (1, 2, True)
    assert carried.transitions == () and setup_contract_log_line(carried) is None
    context = pin_ar_setup(
        use_torch_compile=False,
        use_cuda_graphs=False,
        compiled_region="language",
        diffusion_cache=False,
        cp_size=2,
        cfgp_size=1,
        pin_parallelism=False,
    )
    assert (context.cp_size, context.cfgp_size, context.cfgp_enabled) == (2, 1, False)
    pinned = pin_ar_setup(
        use_torch_compile=False,
        use_cuda_graphs=False,
        compiled_region="language",
        diffusion_cache=False,
        cp_size=1,
        cfgp_size=2,
        pin_parallelism=True,
    )
    assert (pinned.cp_size, pinned.cfgp_size, pinned.cfgp_enabled) == (1, 1, False)
    assert pinned.transitions == ("cfgp_size=2->1",)
    assert setup_contract_log_line(pinned) == (
        "Applying the SF-DMD Transfer runtime contract; overriding cfgp_size=2->1."
    )


def test_context_parallelism_is_admitted_for_the_single_view_modes_legacy_runs(tmp_path: Path) -> None:
    """A3 after the tracked change follow-up (DECLARED change of the admission refusal): legacy's single-view dispatch has no cp
    refusal (inference.py:4470-4592), so text2video / image2video / forward_dynamics are admitted at cp > 1 on the launch's
    own mesh; the multiview arms run under cp as legacy does (retirement row 11); a video_transfer request passes admission
    and meets legacy's own refusal in the loop (ar_video.iter_ar_latents). The hint-free video2video prefix, which legacy's
    loop rejects ('Invalid mode: video2video', omni_mot_causal_model.py:2056-2069), keeps the admission refusal."""
    import PIL.Image

    cp2 = pin_ar_setup(
        use_torch_compile=False,
        use_cuda_graphs=False,
        compiled_region="language",
        diffusion_cache=False,
        cp_size=2,
        cfgp_size=1,
        pin_parallelism=False,
    )
    admit = dict(student=_student("tf"), setup=cp2, temporal_compression_factor=4, seed=_SEED)
    image = tmp_path / "first.png"
    PIL.Image.new("RGB", (16, 16)).save(image)
    text = admit_ar_request(_sample(tmp_path, "tf"), **admit)
    assert text.mode == "text2video" and text.setup is cp2 and text.setup.cp_size == 2
    first_frame = admit_ar_request(_sample(tmp_path, "tf", vision_path=str(image)), **admit)
    assert first_frame.mode == "image2video" and first_frame.setup is cp2
    dynamics = admit_ar_request(_forward_dynamics_sample(tmp_path), action=_action_inputs(), **admit)
    assert dynamics.mode == "forward_dynamics" and dynamics.setup is cp2
    prefix = _sample(tmp_path, "tf", model_mode="video2video", vision_path=str(image))
    assert admit_ar_request(prefix, **{**admit, "setup": _SETUP}).mode == "image2video"  # cp 1: the image2video loop
    with pytest.raises(ValueError, match="cp_size=2.*not admitted for video2video autoregressive") as refused:
        admit_ar_request(prefix, **admit)
    assert str(refused.value) == ar_context_parallel_refused(mode="video2video", cp_size=2)
    assert "Resubmit with --cp-size 1." in str(refused.value) and "Invalid mode: video2video" in str(refused.value)
    transfer = admit_ar_request(
        _transfer_sample(tmp_path, "tf", share_vision_temporal_positions=True),
        student=_student("tf"),
        setup=cp2,
        temporal_compression_factor=4,
        control=_control(total_frames=93),
        seed=_SEED,
    )
    assert transfer.mode == "video_transfer" and transfer.setup is cp2
    cfgp2 = pin_ar_setup(
        use_torch_compile=False,
        use_cuda_graphs=False,
        compiled_region="language",
        diffusion_cache=False,
        cp_size=1,
        cfgp_size=2,
        pin_parallelism=False,
    )
    request = admit_ar_request(
        _sample(tmp_path, "tf"), student=_student("tf"), setup=cfgp2, temporal_compression_factor=4, seed=_SEED
    )
    assert request.cfg_active is True  # guidance != 1 or cfgp_enabled


# --- the admitted request -----------------------------------------------------------------------------------------------------


def _settings(name: str) -> SimpleNamespace:
    """The inferencer's model settings for ``build_sample``, as the existing request tests shape them."""
    document = _document(name)
    policy = document.get("teacher_forcing_replay_policy") or {}
    fixed = document.get("fixed_step_sampler_config")
    return SimpleNamespace(
        action_gen=bool(document.get("action_gen")),
        sound_gen=False,
        resolution="480",
        tokenizer=SimpleNamespace(temporal_compression_factor=4),
        video_temporal_causal=True,
        causal_training_strategy=document.get("causal_training_strategy"),
        fixed_step_sampler_config=None if fixed is None else SimpleNamespace(**fixed),
        simulation_mode=None,
        teacher_forcing_frames_per_chunk=document.get("teacher_forcing_frames_per_chunk"),
        teacher_forcing_replay_policy=SimpleNamespace(**policy),
        vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
    )


def _sample(tmp_path: Path, name: str, **fields: Any):
    overrides = OmniSampleOverrides(
        name="ar",
        output_dir=tmp_path / "ar",
        prompt="A red cube rolls.",
        num_frames=93,
        negative_prompt="blurry",
        **fields,
    )
    return overrides.build_sample(model_config=_settings(name))


def _transfer_sample(tmp_path: Path, name: str, **fields: Any):
    """A request with one hint (a precomputed control file; the media stage is not run here)."""
    asset = tmp_path / "edge.mp4"
    asset.write_bytes(b"x")
    return _sample(tmp_path, name, edge={"control_path": str(asset)}, **fields)


def _control(total_frames: int = 93) -> TransferSampleInputs:
    return TransferSampleInputs(
        hints={TransferHintKey.EDGE: torch.zeros(3, total_frames, 8, 8, dtype=torch.uint8)},
        weights={TransferHintKey.EDGE: 1.0},
        input_frames=None,
        input_fps=0.0,
        output_fps=24.0,
        original_hw=(480, 832),
        aspect_ratio="16,9",
        height=480,
        width=832,
        total_frames=total_frames,
    )


def _student(name: str):
    student = recognise_causal_student(_document(name))
    assert student is not None
    return student


_SETUP = pin_ar_setup(
    use_torch_compile=True,
    use_cuda_graphs=True,
    compiled_region="language",
    diffusion_cache=False,
    cp_size=1,
    cfgp_size=1,
)


def test_a_causal_checkpoint_resolves_autoregressive_by_default_and_admits_a_text2video_request(tmp_path: Path) -> None:
    sample = _sample(tmp_path, "tf")
    assert sample.autoregressive is True  # omni_requests._build_interactive_data: defaults to video_temporal_causal
    request = admit_ar_request(sample, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED)
    assert isinstance(request, ARRequest) and request.mode == "text2video" and request.control is None
    assert request.total_frames == 93 and request.latent_frames == 24 and request.prefix_frame_count == 0
    assert request.student.frames_per_chunk == 2 and request.student.sampler_mode == "rf"
    assert request.fps == float(sample.fps) and request.seed == _SEED and request.num_steps == sample.num_steps
    assert request.guidance == float(sample.guidance) and request.shift == float(sample.shift)
    assert request.has_negative_prompt is True and request.cfg_active is (request.guidance != 1.0)
    assert request.setup is _SETUP and request.horizon_warning is None and request.action is None


def test_the_formatted_caption_and_negative_ride_the_request_and_decide_has_negative_prompt(tmp_path: Path) -> None:
    """A-7: the inferencer's formatted caption / negative (get_prompt_sample_data) travel on the request; the formatted negative
    decides ``has_negative_prompt`` as the batch's neg_<caption> key did ("" = the key was absent), the raw field otherwise."""
    sample = _sample(tmp_path, "tf")
    formatted = admit_ar_request(
        sample, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED,
        caption="a robot. This video is of 480x832 resolution.", negative_caption="",
    )  # fmt: skip
    assert formatted.caption == "a robot. This video is of 480x832 resolution." and formatted.negative_caption == ""
    assert formatted.has_negative_prompt is False and formatted.cfg_active is False
    with_negative = admit_ar_request(
        sample, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED,
        caption="a robot.", negative_caption="blurry. This video is of 480x832 resolution.",
    )  # fmt: skip
    assert with_negative.has_negative_prompt is True and with_negative.cfg_active is (with_negative.guidance != 1.0)
    plain = admit_ar_request(sample, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED)
    assert plain.caption is None and plain.negative_caption is None and plain.has_negative_prompt is True


def test_the_samples_own_seed_is_used_when_the_inferencer_passes_none(tmp_path: Path) -> None:
    sample = _sample(tmp_path, "tf", seed=11)
    request = admit_ar_request(sample, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4)
    assert request.seed == 11
    unseeded = _sample(tmp_path, "tf")
    assert unseeded.seed is None
    with pytest.raises(ValueError, match="no resolved seed"):
        admit_ar_request(unseeded, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4)


def test_a_transfer_request_carries_the_control_stage_and_the_horizon_notice(tmp_path: Path) -> None:
    sample = _transfer_sample(tmp_path, "sf_dmd", share_vision_temporal_positions=True)
    student = _student("sf_dmd")
    assert student.is_sf_dmd_transfer
    control = _control(total_frames=205)  # 52 latent frames: one past the trained framewise horizon
    request = admit_ar_request(
        sample, student=student, setup=_SETUP, temporal_compression_factor=4, control=control, seed=_SEED
    )
    assert request.mode == "video_transfer" and request.control is control
    assert request.total_frames == 205 and request.latent_frames == 52 and request.fps == 24.0
    assert request.original_hw == (480, 832) and request.share_vision_temporal_positions is True
    assert request.horizon_warning is not None and "52 latent frames" in request.horizon_warning
    assert request.student.distilled_num_steps == 4 and request.student.sampler_mode == "distilled"
    within = admit_ar_request(
        sample, student=student, setup=_SETUP, temporal_compression_factor=4, control=_control(201), seed=_SEED
    )
    assert within.horizon_warning is None and within.latent_frames == 51


def test_a_transfer_request_without_shared_temporal_positions_is_refused(tmp_path: Path) -> None:
    sample = _transfer_sample(tmp_path, "sf_dmd", share_vision_temporal_positions=False)
    assert not sample.share_vision_temporal_positions
    with pytest.raises(ValueError, match="share_vision_temporal_positions=true"):
        admit_ar_request(
            sample,
            student=_student("sf_dmd"),
            setup=_SETUP,
            temporal_compression_factor=4,
            control=_control(),
            seed=_SEED,
        )


def test_a_transfer_request_runs_the_pyav_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import av

    sample = _transfer_sample(tmp_path, "sf_dmd", share_vision_temporal_positions=True)
    monkeypatch.setattr(av, "__version__", "16.0.0")
    with pytest.raises(RuntimeError, match="found PyAV 16.0.0"):
        admit_ar_request(
            sample,
            student=_student("sf_dmd"),
            setup=_SETUP,
            temporal_compression_factor=4,
            control=_control(),
            seed=_SEED,
        )
    # a request without a control stage never consults the decoder major
    admit_ar_request(
        _sample(tmp_path, "tf"), student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED
    )


def test_an_image2video_request_counts_its_conditioned_prefix(tmp_path: Path) -> None:
    import PIL.Image

    image = tmp_path / "first.png"
    PIL.Image.new("RGB", (16, 16)).save(image)
    sample = _sample(tmp_path, "tf", vision_path=str(image))
    request = admit_ar_request(sample, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED)
    assert request.mode == "image2video"
    assert request.condition_frame_indexes_vision == (0,) and request.prefix_frame_count == 1


def test_a_non_autoregressive_sample_is_refused_and_the_modes_follow_the_original(tmp_path: Path) -> None:
    sample = _sample(tmp_path, "tf", autoregressive=False)
    with pytest.raises(ValueError, match="autoregressive=true"):
        admit_ar_request(sample, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED)
    assert ar_mode_for(_sample(tmp_path, "tf"), has_control=True) == "video_transfer"
    assert ar_mode_for(_sample(tmp_path, "tf"), has_control=False) == "text2video"


# --- availability gate and field set ------------------------------------------------------------------------------------------


def test_the_driver_is_discovered_not_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ar_driver_available() is (importlib.util.find_spec(ar_requests.AR_DRIVER_MODULE) is not None)
    monkeypatch.setattr(ar_requests.importlib.util, "find_spec", lambda name: None)
    assert ar_driver_available() is False
    monkeypatch.setattr(ar_requests.importlib.util, "find_spec", lambda name: object())
    assert ar_driver_available() is True


def test_the_admitted_interactive_fields_are_the_seven_request_level_ones() -> None:
    # action_condition joined with T4b (legacy inference.py:4129-4130 selects the forward_dynamics loop for it);
    # kv_cache_frustum_path with the single-view frustum retrieval (legacy args.py:2949-2952);
    # sigma_diffusion_forcing with the override before the single-view loop (legacy inference.py:4411-4417)
    assert AR_REQUEST_FIELDS == {
        "autoregressive",
        "ar_use_text_cache",
        "joint_generation",
        "save_latents",
        "action_condition",
        "kv_cache_frustum_path",
        "sigma_diffusion_forcing",
    }
    for field in AR_REQUEST_FIELDS:
        assert field in OmniSampleOverrides.model_fields


# --- T4b: the action modes ------------------------------------------------------------------------------------------------------


def _action_inputs(num_frames: int = 93):
    from cosmos_framework.inference.preprocessing.action import ActionSampleInputs

    rows = (
        num_frames - 1
    )  # action_rows = output_frames - 1 (the Bimanual contract; tcf rows per generated latent frame)
    return ActionSampleInputs(
        batch={"action": [[torch.zeros(rows, 64)]], "domain_id": [torch.tensor(7)]},
        input_video_key="video",
        height=480,
        width=832,
        num_frames=num_frames,
        prompt_data={},
    )


def _forward_dynamics_sample(tmp_path: Path, **fields: Any):
    """A Bimanual-shaped request: forward_dynamics + action_condition + action_path on the Stage-1 TF student (action_gen)."""
    import PIL.Image

    image = tmp_path / "frame0.png"
    PIL.Image.new("RGB", (16, 16)).save(image)
    actions = tmp_path / "actions.json"
    actions.write_text(
        json.dumps(
            {"action_space": "normalized_unified_v1", "action": [[0.0] * 59] * 92, "domain_names": ["agibotworld"]}
        )
    )
    settings = _settings("tf")
    settings.action_gen = True
    request: dict[str, Any] = {
        "name": "ar",
        "output_dir": tmp_path / "ar",
        "prompt": "Pick up the cube.",
        "num_frames": 93,
        "model_mode": "forward_dynamics",
        "vision_path": str(image),
        "action_path": str(actions),
        "domain_name": "agibotworld",
        "action_condition": True,
    }
    request.update(fields)  # a test may override action_condition
    return OmniSampleOverrides(**request).build_sample(model_config=settings)


def test_the_mode_rule_is_the_originals_action_condition_selects_forward_dynamics(tmp_path: Path) -> None:
    """legacy inference.py:4129-4134: action_condition=True -> forward_dynamics whatever the model_mode; else the mode's own
    loop; the loop literal text2video_action_conditioned is never produced from a file request."""
    assert ar_mode_for(_sample(tmp_path, "tf", action_condition=True), has_control=False) == "forward_dynamics"
    assert ar_mode_for(_forward_dynamics_sample(tmp_path), has_control=False) == "forward_dynamics"
    assert (
        ar_mode_for(_forward_dynamics_sample(tmp_path, action_condition=False), has_control=False) == "forward_dynamics"
    )
    assert ar_mode_for(_sample(tmp_path, "tf", action_condition=True), has_control=True) == "video_transfer"
    assert "text2video_action_conditioned" not in {
        ar_mode_for(_sample(tmp_path, "tf", action_condition=flag), has_control=False) for flag in (False, True)
    }


def test_a_forward_dynamics_request_carries_the_action_arm_inputs(tmp_path: Path) -> None:
    sample = _forward_dynamics_sample(tmp_path)
    assert sample.autoregressive is True and sample.action_condition is True
    inputs = _action_inputs()
    request = admit_ar_request(
        sample, student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED, action=inputs
    )
    assert request.mode == "forward_dynamics" and request.action is inputs  # the driver's adapter reads [action.batch]
    assert request.total_frames == 93 and request.latent_frames == 24 and request.action.num_frames == 93
    assert request.control is None and request.conditioning_image is None


def test_action_condition_without_an_action_arm_is_refused(tmp_path: Path) -> None:
    # action_condition on a text2video request: the original fails later in the loop (CM:2407-2410); refused at admission
    with pytest.raises(ValueError) as excinfo:
        admit_ar_request(
            _sample(tmp_path, "tf", action_condition=True),
            student=_student("tf"),
            setup=_SETUP,
            temporal_compression_factor=4,
            seed=_SEED,
        )
    assert str(excinfo.value) == ar_requests.AR_ACTION_CONDITION_REQUIRES_ACTION_MODE


def _frustum_file(tmp_path: Path, **fields: Any) -> Path:
    """The documented calibration (docs/frustum_kv_retrieval.md) plus one pose source."""
    geometry = {"image_size": [640, 360], "fps": 30, "horizontal_fov_degrees": 90.0, "near": 0.1, "far": 10.0}
    geometry.update(fields)
    path = tmp_path / "frustum.json"
    path.write_text(json.dumps(geometry))
    return path


@pytest.mark.parametrize("source", ["agibot_unified_v1_chunk16", "bimanual_unified_v1_chunk16"])
def test_bimanual_guide_frustum_is_admitted_by_cli(tmp_path: Path, source: str) -> None:
    guide = Path(__file__).resolve().parents[3] / "docs/inference_bimanual.md"
    section = guide.read_text().split("## Optional frustum history retrieval", 1)[1]
    geometry = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    assert geometry["pose_source"] == "agibot_unified_v1_chunk16"
    geometry["pose_source"] = source
    sample = _forward_dynamics_sample(tmp_path, kv_cache_frustum_path=str(_frustum_file(tmp_path, **geometry)))
    request = admit_ar_request(
        sample, action=_action_inputs(), student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED
    )
    assert request.frustum_geometry is not None
    poses = request.frustum_geometry["c2w"]
    assert poses.shape == (93, 4, 4)
    torch.testing.assert_close(poses[0], torch.eye(4, dtype=poses.dtype))


def test_frustum_geometry_errors_are_the_loaders_own(tmp_path: Path) -> None:
    """legacy action.py:214-244: without a camera-trajectory batch (preprocessing/camera_trajectory) pose_source=camera_batch
    reports its missing input."""
    admit = dict(student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED)
    for fields, message in (
        (
            {"pose_source": "camera_batch"},
            "pose_source=camera_batch requires camera-trajectory or camera-navigation inputs",
        ),
        ({"pose_source": "agibot_unified_v1_chunk16", "c2w": []}, "Specify explicit c2w or pose_source, not both"),
        (
            {"pose_source": "lidar"},
            "Unsupported frustum pose_source; expected agibot_unified_v1_chunk16, "
            "bimanual_unified_v1_chunk16 or camera_batch",
        ),
    ):
        sample = _forward_dynamics_sample(tmp_path, kv_cache_frustum_path=str(_frustum_file(tmp_path, **fields)))
        with pytest.raises(ValueError) as excinfo:
            admit_ar_request(sample, action=_action_inputs(), **admit)
        assert str(excinfo.value) == message


def _supplied_batch(geometry: dict[str, Any] | None = None, *, frames: int = 61) -> dict[str, Any]:
    """A finalized camera-navigation dataset batch (batching._finalize_data_batch): one clip, its action rows, the caption and,
    when the benchmark caller attached them, the RGB-aligned poses (cosmos-benchmarks eval_model.py:_prepare_samples)."""
    batch: dict[str, Any] = {
        "video": [torch.zeros(3, frames, 16, 16, dtype=torch.uint8)],
        "ai_caption": ["Move forward."],
        "action": [[torch.zeros(frames - 1, 64)]],
        "domain_id": torch.tensor([7]),
    }
    if geometry is not None:
        batch["_camera_geometry"] = [geometry]
    return batch


def _camera_batch_frustum_file(tmp_path: Path) -> Path:
    path = tmp_path / "camera_batch.json"
    path.write_text(
        json.dumps(
            {
                "pose_source": "camera_batch",
                "image_size": [640, 360],
                "horizontal_fov_degrees": 90.0,
                "near": 0.1,
                "far": 10.0,
            }
        )
    )
    return path


def test_a_supplied_batch_takes_the_raw_batch_loop_only_where_the_request_prep_has_no_receiver(tmp_path: Path) -> None:
    """legacy inference.py:4335-4434: generate_batch ran an autoregressive sample's supplied batch through the loop and popped
    ``_camera_geometry`` only under kv_cache_frustum_path. The route keeps its request loop for the supplied caption / clip
    of text2video and image2video; a forward_dynamics batch and a batch carrying the frustum poses go to the loop as supplied."""
    geometry = {"c2w": torch.eye(4).repeat(61, 1, 1), "fps": 30.0}
    frustum = str(_camera_batch_frustum_file(tmp_path))

    data = _supplied_batch(geometry)
    assert supplied_ar_batch(_sample(tmp_path, "tf"), data, input_video_key="video") is None
    assert data["_camera_geometry"] == [geometry]  # no frustum field: the key is not read

    data = _supplied_batch(geometry)
    supplied = supplied_ar_batch(_forward_dynamics_sample(tmp_path), data, input_video_key="video")
    assert supplied is not None and supplied.batch is data and supplied.num_frames == 61
    assert supplied.camera_geometry is None and data["_camera_geometry"] == [geometry]

    data = _supplied_batch(geometry)
    supplied = supplied_ar_batch(
        _forward_dynamics_sample(tmp_path, kv_cache_frustum_path=frustum), data, input_video_key="video"
    )
    assert supplied is not None and supplied.batch is data and supplied.camera_geometry is geometry
    assert "_camera_geometry" not in data  # kept out of model packing

    data = _supplied_batch()  # the field without poses in the batch: the loader reports its own missing input
    supplied = supplied_ar_batch(
        _forward_dynamics_sample(tmp_path, kv_cache_frustum_path=frustum), data, input_video_key="video"
    )
    assert supplied is not None and supplied.camera_geometry is None

    # action_condition selects the forward_dynamics loop whatever the model_mode (legacy inference.py:4338-4339)
    data = _supplied_batch()
    supplied = supplied_ar_batch(_sample(tmp_path, "tf", action_condition=True), data, input_video_key="video")
    assert supplied is not None and supplied.batch is data

    import PIL.Image

    image = tmp_path / "first.png"
    PIL.Image.new("RGB", (16, 16)).save(image)
    image2video = _sample(tmp_path, "tf", vision_path=str(image), kv_cache_frustum_path=frustum)
    data = _supplied_batch(geometry)
    supplied = supplied_ar_batch(image2video, data, input_video_key="video")
    assert supplied is not None and supplied.camera_geometry is geometry and "_camera_geometry" not in data
    assert supplied_ar_batch(image2video, _supplied_batch(), input_video_key="video") is None

    data = _supplied_batch(frames=17)
    data["video"] = [data["video"][0].float().unsqueeze(0)]  # a preprocessed batch: [1,C,T,H,W]
    supplied = supplied_ar_batch(_forward_dynamics_sample(tmp_path), data, input_video_key="video")
    assert supplied is not None and supplied.num_frames == 17

    bidirectional = _forward_dynamics_sample(tmp_path, kv_cache_frustum_path=frustum).model_copy(
        update={"autoregressive": False}
    )
    data = _supplied_batch(geometry)
    assert supplied_ar_batch(bidirectional, data, input_video_key="video") is None and "_camera_geometry" in data


def test_a_supplied_forward_dynamics_batch_is_admitted_with_its_own_clip_and_camera_poses(tmp_path: Path) -> None:
    """The supplied batch rides the action arm's slot: the horizon is the batch's clip (legacy runs the batch's frames, no
    request cap) and pose_source=camera_batch reads the poses the caller attached (legacy inference.py:4385-4394)."""
    admit = dict(student=_student("tf"), setup=_SETUP, temporal_compression_factor=4, seed=_SEED)
    geometry = {"c2w": torch.eye(4).repeat(61, 1, 1), "fps": 30.0}
    sample = _forward_dynamics_sample(tmp_path, kv_cache_frustum_path=str(_camera_batch_frustum_file(tmp_path)))
    supplied = supplied_ar_batch(sample, _supplied_batch(geometry), input_video_key="video")
    request = admit_ar_request(sample, action=supplied, **admit)
    assert request.mode == "forward_dynamics" and request.action is supplied
    assert request.total_frames == 61 and request.latent_frames == 16  # the clip, not the request's 93 frames
    assert request.frustum_geometry["c2w"] is geometry["c2w"] and request.frustum_geometry["fps"] == 30.0
    assert request.frustum_geometry["horizontal_fov_degrees"] == 90.0

    # the sample test_action_condition_without_an_action_arm_is_refused refuses is admitted with a supplied batch
    sample = _sample(tmp_path, "tf", action_condition=True)
    supplied = supplied_ar_batch(sample, _supplied_batch(), input_video_key="video")
    request = admit_ar_request(sample, action=supplied, **admit)
    assert request.mode == "forward_dynamics" and request.total_frames == 61 and request.frustum_geometry is None


def test_frustum_geometry_is_refused_outside_the_single_view_image2video_and_forward_dynamics_dispatch(
    tmp_path: Path,
) -> None:
    """Legacy hands the geometry to the single-view loop only (inference.py:4540-4592); its Transfer and multiview
    dispatches never read it, so those requests are refused with the loop's own text before the file is opened."""
    import PIL.Image

    image = tmp_path / "first.png"
    PIL.Image.new("RGB", (16, 16)).save(image)
    unread = tmp_path / "never-read.json"
    unread.write_text("not a JSON document")
    admit = dict(setup=_SETUP, temporal_compression_factor=4, seed=_SEED)
    transfer = _transfer_sample(
        tmp_path, "tf", share_vision_temporal_positions=True, vision_path=str(image), kv_cache_frustum_path=str(unread)
    )
    multiview_root = json.loads((_FIXTURES / "causal-student.mv_tf.config.json").read_text())
    multiview_student = ar_requests.recognise_causal_student(_document("mv_tf"), root_config=multiview_root)
    for sample, student, arm in (
        (transfer, _student("tf"), {"control": _control(total_frames=93)}),
        (transfer, multiview_student, {"multiview": SimpleNamespace()}),
    ):
        with pytest.raises(ValueError) as excinfo:
            admit_ar_request(sample, student=student, **arm, **admit)
        assert str(excinfo.value) == ar_requests.AR_FRUSTUM_SINGLE_VIEW_ONLY
    assert ar_requests.AR_FRUSTUM_SINGLE_VIEW_ONLY == (
        "Frustum retrieval supports single-view image2video/forward_dynamics only"
    )


@pytest.mark.parametrize(("name", "kind"), [("mv_tf", "TF"), ("mv_sfdmd", "SF_DMD")])
def test_the_sim_auto_students_are_recognised_with_their_multiview_facet(name: str, kind: str) -> None:
    """T4c: the stage rule is unchanged (production auto Stage 1 = TF, Stage 3 = self-forcing + fixed sampler); the facet rides on."""
    root = json.loads((_FIXTURES / f"causal-student.{name}.config.json").read_text())  # per_view_captions is a ROOT key
    student = ar_requests.recognise_causal_student(_document(name), root_config=root)
    assert student is not None and student.kind == kind
    assert student.frames_per_chunk == 3 and student.is_sf_dmd_transfer is False
    assert student.multiview is not None
    assert (
        student.multiview.kv_implementation == "multiview_maskless_kv" and student.multiview.num_view_embeddings == 12
    )
    assert student.multiview.per_view_captions is True and student.multiview.base_fps == 30.0
    if kind == "SF_DMD":
        assert student.sampler_mode == "distilled" and student.t_list == _T_LIST


@pytest.mark.parametrize("name", ["tf", "tf_dcm", "sf_dmd"])
def test_single_view_students_carry_no_multiview_facet(name: str) -> None:
    student = ar_requests.recognise_causal_student(_document(name))
    assert student is not None and student.multiview is None
