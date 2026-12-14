# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Loader tests for the free-form ``[custom]`` escape-hatch section of the SFT TOML."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import tomllib
from pydantic import ValidationError

from cosmos_framework.configs.toml_config.sft_config import JobConfig, SFTExperimentConfig
from cosmos_framework.configs.toml_config.toml_config_helper import build_hydra_overrides

# Representative payload: scalars, a nested sub-table, and an array-of-tables.
_CUSTOM_PAYLOAD = {
    "scalar_int": 5,
    "scalar_str": "hello",
    "flag": True,
    "ratio": 0.3,
    "sampling": {"bug_ratio": 0.3, "nested": {"deep": 1}},
    "items": [
        {"path": "/data/a", "weight": 1.0},
        {"path": "/data/b", "weight": 2.0},
    ],
}

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.level(0)
@pytest.mark.gpus(0)
def test_wandb_defaults_are_opt_in() -> None:
    from cosmos_framework.configs.base.config import JobConfig as RuntimeJobConfig

    assert RuntimeJobConfig().wandb_mode == "disabled"
    assert JobConfig(task="vfm", experiment="vision_sft_nano").wandb_mode == "disabled"
    for mode in ("online", "offline"):
        assert RuntimeJobConfig(wandb_mode=mode).wandb_mode == mode
        assert JobConfig(task="vfm", experiment="vision_sft_nano", wandb_mode=mode).wandb_mode == mode


@pytest.mark.level(0)
@pytest.mark.gpus(0)
@pytest.mark.parametrize(
    "recipe", sorted((_REPO_ROOT / "examples/toml/sft_config").glob("*.toml")), ids=lambda p: p.name
)
def test_shipped_sft_recipes_disable_wandb(recipe: Path) -> None:
    with recipe.open("rb") as stream:
        job = JobConfig.model_validate(tomllib.load(stream)["job"])
    assert job.wandb_mode == "disabled"


@pytest.mark.level(0)
@pytest.mark.gpus(0)
@pytest.mark.parametrize(
    "launcher", ["launch_sft_llava_ov_mapstyle_dataloader.sh", "launch_sft_vision_nano_cosmosdataloader.sh"]
)
def test_launchers_preserve_toml_wandb_choice(launcher: str) -> None:
    # Capture the wrapper's overrides without sourcing the common launcher or starting training.
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source() { printf "%s\\n" "${TAIL_OVERRIDES[@]}"; }; builtin source "$1"',
            "_",
            str(_REPO_ROOT / "examples" / launcher),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not any(arg.startswith("job.wandb_mode=") for arg in result.stdout.splitlines())


# --------------------------------------------------------------------------- #
# 1. pydantic schema validation                                               #
# --------------------------------------------------------------------------- #
class TestSchemaValidation:
    def test_custom_section_validates_arbitrary_nested_content(self) -> None:
        """Arbitrary nested [custom] content passes through untouched."""
        raw = {
            "job": {"task": "vfm", "experiment": "vision_sft_nano"},
            "custom": _CUSTOM_PAYLOAD,
        }
        cfg = SFTExperimentConfig.model_validate(raw)
        # The framework stores it verbatim — no coercion, no inner validation.
        assert cfg.custom == _CUSTOM_PAYLOAD

    def test_no_custom_section_defaults_empty(self) -> None:
        cfg = SFTExperimentConfig.model_validate({"job": {"task": "vfm", "experiment": "vision_sft_nano"}})
        assert cfg.custom == {}

    def test_unknown_top_level_key_raises(self) -> None:
        """Any unknown top-level section that is NOT `custom` still raises."""
        with pytest.raises(ValidationError):
            SFTExperimentConfig.model_validate(
                {
                    "job": {"task": "vfm", "experiment": "vision_sft_nano"},
                    "bogus_section": {"x": 1},
                }
            )

    def test_unknown_key_inside_optimizer_raises(self) -> None:
        """A typo inside a KNOWN section is still a hard error (extra='forbid')."""
        with pytest.raises(ValidationError):
            SFTExperimentConfig.model_validate(
                {
                    "job": {"task": "vfm", "experiment": "vision_sft_nano"},
                    "optimizer": {"lr": 1.0e-4, "not_a_real_key": 1},
                }
            )

    def test_custom_does_not_loosen_sibling_validation(self) -> None:
        """Presence of [custom] must not relax extra='forbid' elsewhere."""
        with pytest.raises(ValidationError):
            SFTExperimentConfig.model_validate(
                {
                    "job": {"task": "vfm", "experiment": "vision_sft_nano"},
                    "custom": _CUSTOM_PAYLOAD,
                    "trainer": {"max_iter": 10, "typo_here": True},
                }
            )

    def test_native_epoch_schedule_fields_validate(self) -> None:
        cfg = SFTExperimentConfig.model_validate(
            {
                "job": {"task": "vlm", "experiment": "cosmos_video_conversation"},
                "trainer": {
                    "num_epochs": 2,
                    "steps_per_epoch": 108,
                    "validation_freq_in_epoch": 1,
                },
                "checkpoint": {
                    "save_freq_in_epoch": 2,
                    "dcp_async_mode_enabled": False,
                },
            }
        )

        assert cfg.trainer.num_epochs == 2
        assert cfg.trainer.steps_per_epoch == 108
        assert cfg.trainer.validation_freq_in_epoch == 1
        assert cfg.checkpoint.save_freq_in_epoch == 2
        assert cfg.checkpoint.dcp_async_mode_enabled is False

        overrides = build_hydra_overrides(
            {
                "job": {"task": "vlm", "experiment": "cosmos_video_conversation"},
                "checkpoint": {"dcp_async_mode_enabled": False},
            }
        )
        assert "checkpoint.dcp_async_mode_enabled=false" in overrides

    def test_vlm_peft_fields_are_explicit_and_validated(self) -> None:
        cfg = SFTExperimentConfig.model_validate(
            {
                "job": {"task": "vlm", "experiment": "cosmos_video_conversation"},
                "model": {
                    "lora_enabled": True,
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "lora_dropout": 0.05,
                    "lora_target_modules": "q_proj,v_proj",
                    "lora_bias": "none",
                    "lora_use_rslora": True,
                    "lora_modules_to_save": "lm_head",
                    "lora_precision": "bfloat16",
                    "qwen3_vl_patch_embed": "linear",
                },
            }
        )
        assert cfg.model.lora_enabled is True
        assert cfg.model.lora_rank == 8
        assert cfg.model.lora_use_rslora is True

    def test_vlm_peft_fields_reach_policy_overrides(self) -> None:
        overrides = build_hydra_overrides(
            {
                "job": {"task": "vlm", "experiment": "cosmos_video_conversation"},
                "model": {
                    "lora_enabled": True,
                    "lora_rank": 8,
                    "lora_dropout": 0.05,
                    "lora_bias": "lora_only",
                    "qwen3_vl_patch_embed": "auto",
                },
            }
        )
        assert "model.config.policy.lora_enabled=true" in overrides
        assert "model.config.policy.lora_rank=8" in overrides
        assert "model.config.policy.lora_dropout=0.05" in overrides
        assert "model.config.policy.lora_bias=lora_only" in overrides
        assert "model.config.policy.qwen3_vl_patch_embed=auto" in overrides


# --------------------------------------------------------------------------- #
# 2. build_hydra_overrides must NOT emit [custom] as per-leaf overrides        #
# --------------------------------------------------------------------------- #
class TestBuildHydraOverrides:
    def test_custom_not_emitted_as_overrides(self) -> None:
        raw = {
            "job": {"task": "vfm", "experiment": "vision_sft_nano"},
            "optimizer": {"lr": 1.0e-5},
            "custom": _CUSTOM_PAYLOAD,
        }
        overrides = build_hydra_overrides(raw)
        # Nothing under custom (verbatim or remapped) should appear.
        assert all("custom" not in o for o in overrides), overrides

    def test_other_keys_still_emitted(self) -> None:
        raw = {
            "job": {"task": "vfm", "experiment": "vision_sft_nano"},
            "optimizer": {"lr": 1.0e-5},
            "custom": {"a": 1},
        }
        overrides = build_hydra_overrides(raw)
        assert "experiment=vision_sft_nano" in overrides
        assert any(o.startswith("optimizer.lr=") for o in overrides), overrides


# --------------------------------------------------------------------------- #
# 3. end-to-end load_experiment_from_toml on the shipped vision_sft_nano recipe #
# --------------------------------------------------------------------------- #
_BASE_TOML = """\
[job]
task         = "vfm"
experiment   = "vision_sft_nano"
project      = "cosmos3"
group        = "sft"
name         = "sft_config_custom_test"
wandb_mode   = "disabled"

[model.tokenizer]
vae_path = "${oc.env:WAN_VAE_PATH}"

[checkpoint]
load_path = "${oc.env:BASE_CHECKPOINT_PATH}"
"""

_CUSTOM_TOML_BLOCK = """\

[custom]
scalar_int = 5
scalar_str = "hello"
flag       = true
ratio      = 0.3

[custom.sampling]
bug_ratio = 0.3

[custom.sampling.nested]
deep = 1

[[custom.items]]
path   = "/data/a"
weight = 1.0

[[custom.items]]
path   = "/data/b"
weight = 2.0
"""


def _load_or_skip(toml_path: Path):
    """Run the real loader, skipping if the training stack can't be imported."""
    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml

    try:
        return load_experiment_from_toml(str(toml_path))
    except ImportError as exc:  # pragma: no cover — env-dependent
        pytest.skip(f"training stack not importable here: {exc!r}")


@pytest.fixture
def _dummy_recipe_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # vision_sft_nano interpolates these env vars into path strings at resolve time.
    monkeypatch.setenv("DATASET_PATH", "/tmp/dummy_dataset")
    monkeypatch.setenv("WAN_VAE_PATH", "/tmp/dummy_vae.pth")
    monkeypatch.setenv("BASE_CHECKPOINT_PATH", "/tmp/dummy_ckpt")


class TestEndToEndLoader:
    def test_load_with_custom_section(self, tmp_path: Path, _dummy_recipe_env: None) -> None:
        toml_path = tmp_path / "with_custom.toml"
        toml_path.write_text(_BASE_TOML + _CUSTOM_TOML_BLOCK)

        config = _load_or_skip(toml_path)

        expected = {
            "scalar_int": 5,
            "scalar_str": "hello",
            "flag": True,
            "ratio": 0.3,
            "sampling": {"bug_ratio": 0.3, "nested": {"deep": 1}},
            "items": [
                {"path": "/data/a", "weight": 1.0},
                {"path": "/data/b", "weight": 2.0},
            ],
        }
        # Injected verbatim as a plain dict after Hydra resolution, so a project
        # can run MyProjectConfig.model_validate(config.custom) directly.
        assert config.custom == expected

    def test_load_without_custom_section_defaults_empty(self, tmp_path: Path, _dummy_recipe_env: None) -> None:
        toml_path = tmp_path / "no_custom.toml"
        toml_path.write_text(_BASE_TOML)

        config = _load_or_skip(toml_path)

        assert config.custom == {}

    def test_validation_seed_reaches_the_trainer_config(self, tmp_path: Path, _dummy_recipe_env: None) -> None:
        toml_path = tmp_path / "validation_seed.toml"
        toml_path.write_text(_BASE_TOML + "\n[trainer]\nvalidation_seed = 2026\n")
        assert _load_or_skip(toml_path).trainer.validation_seed == 2026

        toml_path.write_text(_BASE_TOML)
        assert _load_or_skip(toml_path).trainer.validation_seed is None


# --------------------------------------------------------------------------- #
# 4. Every shipped example TOML validates + builds overrides                   #
# --------------------------------------------------------------------------- #
_EXAMPLE_TOML_DIR = Path(__file__).parents[3] / "examples" / "toml" / "sft_config"
_EXAMPLE_TOMLS = sorted(_EXAMPLE_TOML_DIR.glob("*.toml"))


class TestExampleTomlConfigs:
    """Every TOML shipped under ``examples/toml/sft_config/`` must both validate
    against ``SFTExperimentConfig`` (``extra="forbid"`` rejects any block the
    schema does not register) and produce a Hydra override list. Catches, e.g., a
    recipe TOML carrying a ``[model.*]`` / ``[dataloader_train.*]`` sub-block the
    schema never modelled, which would raise ``ValidationError`` at load time.
    """

    def test_examples_dir_is_nonempty(self) -> None:
        assert _EXAMPLE_TOMLS, f"no example TOMLs found under {_EXAMPLE_TOML_DIR}"

    @pytest.mark.parametrize("toml_path", _EXAMPLE_TOMLS, ids=lambda p: p.name)
    def test_example_toml_validates_and_builds_overrides(self, toml_path: Path) -> None:
        import tomllib

        raw = tomllib.loads(toml_path.read_text())

        # 1. Schema validation — extra="forbid" flags un-registered TOML blocks.
        try:
            SFTExperimentConfig.model_validate(raw)
        except ValidationError as exc:  # pragma: no cover - failure detail
            pytest.fail(f"{toml_path.name} failed schema validation:\n{exc}")

        # 2. Override construction — every leaf must route through PATH_REMAPS.
        overrides = build_hydra_overrides(raw)
        assert overrides[0] == "--"
        assert any(o.startswith("experiment=") for o in overrides), overrides
