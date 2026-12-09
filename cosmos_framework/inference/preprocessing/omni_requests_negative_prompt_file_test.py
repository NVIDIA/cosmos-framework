# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Transfer request specs on NVIDIA/cosmos-framework main (the transfer skill's ``framework-specs/*.json`` and the
cookbook specs) name their negative caption with ``negative_prompt_file``. The framework request schema accepts
it with the public lookup order: launch folder, spec folder, then a bare filename under ``defaults/``."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import cosmos_framework.inference.preprocessing.omni_requests as omni_requests
import cosmos_framework.inference.preprocessing.requests as requests
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _record_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    warnings: list[str] = []

    def record_warning(message: str, *_args: object, **_kwargs: object) -> None:
        warnings.append(message)

    monkeypatch.setattr(omni_requests.log, "warning", record_warning)
    return warnings


def _bidirectional_transfer_model_config() -> SimpleNamespace:
    return SimpleNamespace(
        action_gen=False,
        sound_gen=False,
        resolution="480",
        tokenizer=SimpleNamespace(temporal_compression_factor=4),
        video_temporal_causal=False,
        vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
        fixed_step_sampler_config=None,
    )


def _depth_sample(tmp_path: Path, **fields: object) -> OmniSampleOverrides:
    control = tmp_path / "depth.mp4"
    control.touch()
    return OmniSampleOverrides(depth={"control_path": str(control)}, autoregressive=False, **fields)


def _built_in_transfer_sample(tmp_path: Path, **fields: object) -> OmniSampleOverrides:
    return _depth_sample(
        tmp_path,
        name="depth",
        prompt="A car drives on a sunny road.",
        model_mode="video2video",
        output_dir=tmp_path / "output",
        resolution="480",
        aspect_ratio="16,9",
        **fields,
    )


def test_unused_negative_prompt_file_is_not_opened(tmp_path: Path) -> None:
    negative = tmp_path / "negative.json"
    negative.write_text("not json: never opened")
    sample = _depth_sample(tmp_path, negative_prompt="grainy", negative_prompt_file=str(negative))
    sample._build_transfer_data(SimpleNamespace(), sample.sample_meta, user_fields=frozenset({"depth"}))

    assert sample.negative_prompt == "grainy"


def test_missing_negative_prompt_file_fails_only_its_sample(tmp_path: Path) -> None:
    # Parsing accepts the spec, so one bad path does not abort the whole file; building the sample raises.
    sample = _depth_sample(tmp_path, negative_prompt_file="missing_negative.json")
    with pytest.raises(ValueError, match="negative_prompt_file not found: missing_negative.json"):
        sample._build_transfer_data(SimpleNamespace(), sample.sample_meta, user_fields=frozenset({"depth"}))


def test_missing_negative_prompt_file_warns_when_another_caption_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings = _record_warnings(monkeypatch)
    sample = _depth_sample(tmp_path, negative_prompt="grainy", negative_prompt_file="missing_negative.json")
    sample._build_transfer_data(SimpleNamespace(), sample.sample_meta, user_fields=frozenset({"depth"}))

    assert sample.negative_prompt == "grainy"
    assert any("negative_prompt_file not found: missing_negative.json" in w and "not used" in w for w in warnings)


def test_negative_prompt_file_resolves_relative_to_the_spec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The transfer skill layout: framework-specs/<control>.json points at ../assets/negative_prompt.json.
    (tmp_path / "assets").mkdir()
    negative = tmp_path / "assets" / "negative_prompt.json"
    negative.write_text(json.dumps({"caption": "blurry"}))
    specs = tmp_path / "framework-specs"
    specs.mkdir()
    (specs / "depth.mp4").touch()
    spec = specs / "depth.json"
    spec.write_text(
        json.dumps({"depth": {"control_path": "depth.mp4"}, "negative_prompt_file": "../assets/negative_prompt.json"})
    )
    monkeypatch.chdir(tmp_path.parent)
    (sample,) = requests._from_file(OmniSampleOverrides, spec, {})

    assert Path(sample.negative_prompt_file).resolve() == negative.resolve()
    sample._build_transfer_data(SimpleNamespace(), sample.sample_meta, user_fields=frozenset({"depth"}))
    assert json.loads(sample.negative_prompt) == {"caption": "blurry"}


def test_negative_prompt_file_resolves_from_the_launch_folder_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = tmp_path / "launch"
    launch.mkdir()
    (launch / "neg.json").write_text(json.dumps({"caption": "launch"}))
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "neg.json").write_text(json.dumps({"caption": "spec"}))
    (specs / "depth.mp4").touch()
    spec = specs / "sample.json"
    spec.write_text(json.dumps({"depth": {"control_path": "depth.mp4"}, "negative_prompt_file": "neg.json"}))
    monkeypatch.chdir(launch)
    (sample,) = requests._from_file(OmniSampleOverrides, spec, {})

    assert Path(sample.negative_prompt_file).resolve() == (launch / "neg.json").resolve()
    assert requests.current_launch_dir() == launch  # the launch folder is only pinned while a spec is loaded


def test_bare_defaults_name_loads_through_the_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no neg_prompts.json in the current folder, so defaults/ must supply it
    sample = _depth_sample(tmp_path, negative_prompt_file="neg_prompts.json")
    assert sample.negative_prompt_file == "neg_prompts.json"
    sample._build_transfer_data(SimpleNamespace(), sample.sample_meta, user_fields=frozenset({"depth"}))

    defaults_text = (omni_requests.PACKAGE_DIR / "defaults" / "neg_prompts.json").read_text()
    assert sample.negative_prompt == json.dumps(json.loads(defaults_text))


def test_longer_path_does_not_fall_back_to_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    sample = _depth_sample(tmp_path, negative_prompt_file="typo_folder/neg_prompts.json")
    with pytest.raises(ValueError, match="negative_prompt_file not found"):
        sample._build_transfer_data(SimpleNamespace(), sample.sample_meta, user_fields=frozenset({"depth"}))


def test_sample_negative_prompt_file_wins_over_built_in_default_caption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings = _record_warnings(monkeypatch)
    negative = tmp_path / "negative.json"
    negative.write_text(json.dumps({"caption": "blurry, low quality"}))

    sample = _built_in_transfer_sample(tmp_path, negative_prompt_file=str(negative)).build_sample(
        model_config=_bidirectional_transfer_model_config()
    )

    assert json.loads(sample.negative_prompt) == {"caption": "blurry, low quality"}
    assert not any("negative_prompt" in w for w in warnings)
    # The cached preset itself is left untouched for the next sample.
    assert omni_requests._load_modality_defaults("video2video")["negative_prompt"] is not None


def test_built_in_default_caption_is_used_when_the_sample_sets_no_caption(tmp_path: Path) -> None:
    sample = _built_in_transfer_sample(tmp_path).build_sample(model_config=_bidirectional_transfer_model_config())

    assert sample.negative_prompt == omni_requests._load_modality_defaults("video2video")["negative_prompt"]


def test_sample_negative_prompt_wins_over_its_file_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings = _record_warnings(monkeypatch)
    negative = tmp_path / "negative.json"
    negative.write_text(json.dumps({"caption": "blurry"}))

    sample = _built_in_transfer_sample(
        tmp_path, negative_prompt="grainy", negative_prompt_file=str(negative)
    ).build_sample(model_config=_bidirectional_transfer_model_config())

    assert sample.negative_prompt == "grainy"
    assert any("both 'negative_prompt' and 'negative_prompt_file' are set" in w for w in warnings)


def test_missing_sample_negative_prompt_file_fails_its_sample_with_built_in_defaults(tmp_path: Path) -> None:
    sample = _built_in_transfer_sample(tmp_path, negative_prompt_file=str(tmp_path / "missing.json"))

    with pytest.raises(ValueError, match="negative_prompt_file not found"):
        sample.build_sample(model_config=_bidirectional_transfer_model_config())


def test_defaults_file_relative_negative_prompt_file_resolves_beside_it(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    (recipe / "neg.json").write_text(json.dumps({"caption": "recipe"}))
    defaults_file = recipe / "sample_args.json"
    built_in = json.loads((omni_requests.PACKAGE_DIR / "defaults/video2video/sample_args.json").read_text())
    defaults_file.write_text(json.dumps({**built_in, "negative_prompt_file": "neg.json"}))

    sample = _built_in_transfer_sample(tmp_path, defaults_file=defaults_file).build_sample(
        model_config=_bidirectional_transfer_model_config()
    )

    assert json.loads(sample.negative_prompt) == {"caption": "recipe"}
