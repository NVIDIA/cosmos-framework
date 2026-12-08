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

"""CPU checks for the shared MoT pipeline's preserved training boundary.

Load selected source methods to avoid CUDA model imports. These checks cover the
scope boundary, not full model or VAE parity.
"""

from __future__ import annotations

import ast
import hashlib
import logging
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import attrs
import pytest
import torch
from omegaconf import OmegaConf, read_write

from cosmos_framework.configs.base.defaults.multiview_attention import (
    CrossViewAttentionMaskConfig,
    upgrade_saved_multiview_attention,
)
from cosmos_framework.configs.core.ownership import copy_owned_config
from cosmos_framework.contracts.inference import (
    InferencePipelineConstruction,
    LoadedPipelineComponents,
)
from cosmos_framework.data.sequence_packing.common.modality import add_special_tokens

MOT_DIR = Path(__file__).parent
pytestmark = [pytest.mark.L0, pytest.mark.CPU]


_PUBLISHED_FIXED_STEP_SCHEDULE: dict[str, Any] = {
    "sample_type": "sde",
    "t_list": [1.0, 0.9375, 0.8333333333333334, 0.625],
}
_FIXED_STEP_ARCHITECTURE: dict[str, Any] = {
    "model_type": "qwen3_vl_text",
    "latent_patch_size": 2,
    "unified_3d_mrope_reset_spatial_ids": False,
    "unified_3d_mrope_temporal_modality_margin": 0,
    "enable_fps_modulation": True,
    "base_fps": 24,
    "latent_channel": 16,
    "max_action_dim": 64,
    "video_temporal_causal": False,
}
# The published Super 4Step snapshots repeat the schedule in Euler scheduler metadata.
_FIXED_STEP_SCHEDULER: dict[str, Any] = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "fixed_step_sampler_config": dict(_PUBLISHED_FIXED_STEP_SCHEDULE),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "use_dynamic_shifting": False,
}


def _published_fixed_step_model(schedule: dict[str, Any] | None = None) -> dict[str, Any]:
    config = {"_type": "fixed_step_sampler_config", **(schedule or _PUBLISHED_FIXED_STEP_SCHEDULE)}
    return {
        "model_type": "cosmos3_omni",
        "text_config": {"model_type": "qwen3_vl_text"},
        "model": {"config": {"fixed_step_sampler_config": config}},
    }


def test_hf_pipeline_config_carries_published_fixed_step_schedule() -> None:
    from cosmos_framework.inference.config.hf import pipeline_config_from_hf

    published = _published_fixed_step_model()
    config = pipeline_config_from_hf(published, dict(_FIXED_STEP_ARCHITECTURE), None, dict(_FIXED_STEP_SCHEDULER))
    assert config.fixed_step_sampler_config is not None
    assert config.fixed_step_sampler_config.t_list == _PUBLISHED_FIXED_STEP_SCHEDULE["t_list"]
    assert config.fixed_step_sampler_config.sample_type == "sde"
    assert config.rectified_flow_inference_config.num_train_timesteps == 1000
    assert config.rectified_flow_inference_config.scheduler_type == "unipc"
    # The published mapping is read, never modified.
    assert published["model"]["config"]["fixed_step_sampler_config"]["_type"] == "fixed_step_sampler_config"


# The published Super 4Step transformer/config.json (diffusers 0.39 export): no model_type,
# max_action_dim, video_temporal_causal or dtype; those live in config.json -> model.config.
_LEAN_4STEP_TRANSFORMER: dict[str, Any] = {
    "_class_name": "Cosmos3OmniTransformer",
    "action_dim": 32,
    "action_gen": False,
    "base_fps": 24,
    "enable_fps_modulation": True,
    "latent_channel": 48,
    "latent_patch_size": 2,
    "sound_dim": 64,
    "sound_gen": True,
    "sound_latent_fps": 25,
    "timestep_scale": 0.001,
    "unified_3d_mrope_reset_spatial_ids": True,
    "unified_3d_mrope_temporal_modality_margin": 15000,
}


def test_hf_pipeline_config_fills_lean_layout_keys_from_the_published_model_config() -> None:
    from cosmos_framework.inference.config.hf import pipeline_config_from_hf

    published = _published_fixed_step_model()
    published["model"]["config"].update({"max_action_dim": 32, "video_temporal_causal": False})
    config = pipeline_config_from_hf(published, dict(_LEAN_4STEP_TRANSFORMER), None, dict(_FIXED_STEP_SCHEDULER))
    assert config.max_action_dim == 32
    assert config.video_temporal_causal is False
    assert config.fixed_step_sampler_config is not None
    assert config.fixed_step_sampler_config.t_list == _PUBLISHED_FIXED_STEP_SCHEDULE["t_list"]
    # transformer/config.json stays authoritative when it declares the key itself.
    explicit = {**_LEAN_4STEP_TRANSFORMER, "max_action_dim": 64, "action_dim": 64, "video_temporal_causal": True}
    config = pipeline_config_from_hf(published, explicit, None, dict(_FIXED_STEP_SCHEDULER))
    assert config.max_action_dim == 64 and config.video_temporal_causal is True
    # A filled value is still checked against the transformer's own action_dim by the normalizer.
    disagreeing = _published_fixed_step_model()
    disagreeing["model"]["config"].update({"max_action_dim": 64, "video_temporal_causal": False})
    with pytest.raises(ValueError, match="action_dim and max_action_dim disagree"):
        pipeline_config_from_hf(disagreeing, dict(_LEAN_4STEP_TRANSFORMER), None, dict(_FIXED_STEP_SCHEDULER))
    # Without the published values the lean layout still fails loudly instead of guessing.
    bare = _published_fixed_step_model()
    with pytest.raises(KeyError, match="max_action_dim"):
        pipeline_config_from_hf(bare, dict(_LEAN_4STEP_TRANSFORMER), None, dict(_FIXED_STEP_SCHEDULER))


def test_hf_pipeline_config_rejects_inconsistent_fixed_step_metadata() -> None:
    from cosmos_framework.inference.config.hf import pipeline_config_from_hf

    unipc = {"_class_name": "UniPCMultistepScheduler", "prediction_type": "flow_prediction"}
    with pytest.raises(ValueError, match="FlowMatchEulerDiscreteScheduler"):
        pipeline_config_from_hf(_published_fixed_step_model(), dict(_FIXED_STEP_ARCHITECTURE), None, unipc)
    disagreeing = {**_FIXED_STEP_SCHEDULER, "fixed_step_sampler_config": {"sample_type": "sde", "t_list": [1.0, 0.5]}}
    with pytest.raises(ValueError, match="disagree"):
        pipeline_config_from_hf(_published_fixed_step_model(), dict(_FIXED_STEP_ARCHITECTURE), None, disagreeing)
    with pytest.raises(ValueError, match="non-empty t_list"):
        pipeline_config_from_hf(
            _published_fixed_step_model({"sample_type": "sde", "t_list": []}), dict(_FIXED_STEP_ARCHITECTURE)
        )


@pytest.mark.parametrize("settings", [{}, {"fixed_step_sampler_config": None}])
def test_hf_pipeline_config_preserves_standard_unipc_metadata(settings: dict[str, Any]) -> None:
    from cosmos_framework.inference.config.hf import pipeline_config_from_hf

    published = {
        "model_type": "cosmos3_omni",
        "text_config": {"model_type": "qwen3_vl_text"},
        "model": {"config": settings},
    }
    architecture = {
        "model_type": "qwen3_vl_text",
        "latent_patch_size": 2,
        "unified_3d_mrope_reset_spatial_ids": False,
        "unified_3d_mrope_temporal_modality_margin": 0,
        "enable_fps_modulation": True,
        "base_fps": 24,
        "latent_channel": 16,
        "max_action_dim": 64,
        "video_temporal_causal": False,
    }
    config = pipeline_config_from_hf(published, architecture)
    assert config.fixed_step_sampler_config is None
    assert config.parallelism.enable_inference_mode is True
    assert config.diffusion_expert_config.patch_spatial == 2
    assert config.state_ch == 16


def _source_class(
    path: Path,
    name: str,
    methods: set[str],
    expected_symbol_sha256: dict[str, str] | None = None,
) -> type:
    source = path.read_text()
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    if expected_symbol_sha256 is not None:
        source_lines = source.splitlines()
        for method_name, expected_sha256 in expected_symbol_sha256.items():
            method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
            anchored_source = "\n".join(source_lines[method.lineno - 1 : method.end_lineno]) + "\n"
            assert hashlib.sha256(anchored_source.encode()).hexdigest() == expected_sha256
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    scope: dict[str, Any] = {
        "torch": torch,
        "PipelineBase": torch.nn.Module,
        "ImaginaireModel": object,
        "log": logging.getLogger(__name__),
        "copy_owned_config": copy_owned_config,
        "upgrade_saved_multiview_attention": upgrade_saved_multiview_attention,
        "OmegaConf": OmegaConf,
        "read_write": read_write,
        "nullcontext": nullcontext,
        "InferencePipelineConstruction": InferencePipelineConstruction,
        "LoadedPipelineComponents": LoadedPipelineComponents,
        "add_special_tokens": add_special_tokens,
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[]
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope[name]


INFERENCE_STATE_ATTRS = frozenset({"sampler", "fixed_step_sampler", "vlm_processor"})


def _is_self_attr(node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attr
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def _l02_binding_nodes(tree: ast.Module) -> set[int]:
    """Return the ids of the two ``self.vlm_processor`` uses that RF-024C L02 keeps.

    L02 restores the source binding in ``MoTPipeline.set_up_tokenizers``: the annotated assignment
    ``self.vlm_processor: Any = ...`` and the read ``vlm_tokenizer = self.vlm_processor.tokenizer``.
    Only the first such statement of each kind, as a direct statement of that one method, is admitted;
    repeats and nested scopes are not.
    """
    allowed: set[int] = set()
    pipeline = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MoTPipeline"]
    if len(pipeline) != 1:
        return allowed
    setup = [n for n in pipeline[0].body if isinstance(n, ast.FunctionDef) and n.name == "set_up_tokenizers"]
    if len(setup) != 1:
        return allowed
    binding = read = None
    for stmt in setup[0].body:
        if binding is None and isinstance(stmt, ast.AnnAssign) and _is_self_attr(stmt.target, "vlm_processor"):
            binding = stmt.target
        elif (
            read is None
            and isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "vlm_tokenizer"
            and isinstance(stmt.value, ast.Attribute)
            and stmt.value.attr == "tokenizer"
            and _is_self_attr(stmt.value.value, "vlm_processor")
        ):
            read = stmt.value.value
    return {id(node) for node in (binding, read) if node is not None}


def _inference_state_uses(tree: ast.Module, *, allow_l02_binding: bool) -> list[str]:
    """List the uses of inference-only state (sampler, fixed-step sampler, VLM processor) in ``tree``.

    RF-024C L02 keeps the source binding ``self.vlm_processor`` in ``MoTPipeline.set_up_tokenizers``.
    Its inference readers (``generate_reasoner_text``, called by ``upsample_captions``) are excluded by
    name, so outside those two admitted statements training code may not touch the processor.
    """
    allowed = _l02_binding_nodes(tree) if allow_l02_binding else set()
    uses = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in INFERENCE_STATE_ATTRS and id(node) not in allowed:
            uses.append(f"{node.lineno}: .{node.attr}")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"getattr", "hasattr", "setattr", "delattr"}
        ):
            names = [
                arg.value for arg in node.args if isinstance(arg, ast.Constant) and arg.value in INFERENCE_STATE_ATTRS
            ]
            uses.extend(f"{node.lineno}: {node.func.id}(..., {name!r})" for name in names)
    return uses


_L02_SETUP = """
class MoTPipeline:
    def set_up_tokenizers(self):
        self.vlm_processor: Any = lazy_instantiate(self.vlm_config.tokenizer)
        vlm_tokenizer = self.vlm_processor.tokenizer
"""


def test_inference_state_scope_admits_only_the_l02_binding() -> None:
    assert _inference_state_uses(ast.parse(_L02_SETUP), allow_l02_binding=True) == []


@pytest.mark.parametrize(
    "source, allow_l02_binding",
    [
        pytest.param(_L02_SETUP, False, id="binding-outside-pipeline"),
        pytest.param(
            _L02_SETUP + "        prompt = self.vlm_processor.apply_chat_template([])\n",
            True,
            id="third-use-in-setup",
        ),
        pytest.param(
            _L02_SETUP + "        self.vlm_processor: Any = replacement_processor\n",
            True,
            id="second-binding",
        ),
        pytest.param(
            _L02_SETUP + "        another_tokenizer = self.vlm_processor.tokenizer\n",
            True,
            id="second-tokenizer-read",
        ),
        pytest.param(
            _L02_SETUP.replace("vlm_tokenizer = self", "text_tokenizer = self"),
            True,
            id="tokenizer-read-other-target",
        ),
        pytest.param(
            _L02_SETUP + "\n        def reader():\n            return self.vlm_processor\n",
            True,
            id="nested-function",
        ),
        pytest.param(
            _L02_SETUP + "\n        class Reader:\n            processor = self.vlm_processor\n",
            True,
            id="nested-class",
        ),
        pytest.param(
            _L02_SETUP + "\n    def training_step(self, batch):\n        return self.vlm_processor\n",
            True,
            id="other-method",
        ),
        pytest.param(
            _L02_SETUP + "\n\nclass Other:\n    def set_up_tokenizers(self):\n        return self.vlm_processor\n",
            True,
            id="other-class-same-name",
        ),
        pytest.param(
            _L02_SETUP + "\n    def training_step(self, batch):\n        return getattr(self, 'vlm_processor')\n",
            True,
            id="getattr-literal",
        ),
        pytest.param("def build(model):\n    return hasattr(model, 'sampler')\n", False, id="hasattr-sampler"),
        pytest.param("def build(model):\n    return model.vlm_processor\n", False, id="executor-reader"),
    ],
)
def test_inference_state_scope_rejects_other_uses(source: str, allow_l02_binding: bool) -> None:
    assert _inference_state_uses(ast.parse(source), allow_l02_binding=allow_l02_binding) != []


def test_shared_modules_admit_only_the_explicit_inference_surface() -> None:
    explicit_surface = {
        "pipeline.py": {
            "_apply_inference_caption_plan",
            "_get_explicit_single_view_metadata",
            "_get_inference_text_tokens",
            "_get_velocity",
            "_release_inference_raw_vision",
            "_update_inference_pack_template",
            "detokenize_text",
            "from_inference_components",
            "tokenize_text",
        },
        "executor.py": {
            "_action_inference_vision_lengths",
            # Main c4af892f9cc (T..Tprime): independent-action schedule helpers owned by generate_samples_from_batch.
            "_action_inference_schedule",
            # Radar's own sampling shift (rectified_flow_inference_config.shift_radar), owned by
            # generate_samples_from_batch like the action schedule above.
            "_radar_inference_component_lengths",
            "_radar_inference_schedule",
            "_broadcast_seed",
            "_can_reuse_inference_pack_templates",
            "_can_reuse_inference_text_kv",
            "_duplicate_gen_data_clean",
            "_make_inference_text_kv_cache",
            "_prepare_inference_data",
            "_run_classifier_free_guidance",
            "generate_samples_from_batch",
            "inference_mode",
        },
    }
    forbidden_names = {
        "generate_samples_from_batch",
        "generate_reasoner_text",
        "upsample_captions",
        "_run_classifier_free_guidance",
        "_get_velocity",
        "_broadcast_seed",
        "set_up_scheduler_and_sampler",
        "tokenize_text",
        "detokenize_text",
        "_get_explicit_single_view_metadata",
        "_duplicate_gen_data_clean",
        "_slice_gen_data_clean",
    }
    for path in (MOT_DIR / "pipeline.py", MOT_DIR / "executor.py"):
        tree = ast.parse(path.read_text())
        methods = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        assert explicit_surface[path.name] <= methods
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if node.name not in explicit_surface[path.name]:
                    assert node.name not in forbidden_names
                    assert "inference" not in node.name and "upsampl" not in node.name
                elif path.name == "executor.py" and node.name == "inference_mode":
                    assert [value.id for value in node.decorator_list if isinstance(value, ast.Name)] == ["property"]
                elif path.name == "pipeline.py" and node.name == "from_inference_components":
                    assert any(
                        isinstance(value, ast.Name) and value.id == "classmethod" for value in node.decorator_list
                    )
            if isinstance(node, ast.ImportFrom):
                assert not any(
                    part in (node.module or "") for part in (".samplers", "inference_text_kv_memory", ".upsampler")
                )
        state_uses = _inference_state_uses(tree, allow_l02_binding=path.name == "pipeline.py")
        if path.name == "executor.py":
            executor = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MoTPipelineExecutor")
            admitted_state_uses: list[tuple[int, str]] = []
            for method_name, expected_attrs in {
                "__init__": ("sampler", "fixed_step_sampler"),
                "generate_latents": ("sampler",),
                "generate_samples_from_batch": ("sampler", "sampler"),
                "_prepare_inference_data": (),
            }.items():
                method = next(n for n in executor.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
                actual = sorted(
                    (n.lineno, n.attr)
                    for n in ast.walk(method)
                    if isinstance(n, ast.Attribute)
                    and n.attr in {"sampler", "fixed_step_sampler"}
                    and _is_self_attr(n, n.attr)
                    and isinstance(n.ctx, ast.Load)
                )
                assert tuple(attr for _, attr in actual) == expected_attrs
                admitted_state_uses.extend(actual)
            assert sorted(state_uses, key=lambda value: int(value.split(":", 1)[0])) == [
                f"{line}: .{attr}" for line, attr in sorted(admitted_state_uses)
            ]
        else:
            assert state_uses == []
        # The registered constructor owns the timestep embedding scale now.
        inference_fields = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "rectified_flow_inference_config"
        ]
        if path.name == "executor.py":
            executor = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MoTPipelineExecutor")
            actual_inference_fields = {
                method.name: len(
                    [
                        node
                        for node in ast.walk(method)
                        if isinstance(node, ast.Attribute) and node.attr == "rectified_flow_inference_config"
                    ]
                )
                for method in executor.body
                if isinstance(method, ast.FunctionDef)
                and any(
                    isinstance(node, ast.Attribute) and node.attr == "rectified_flow_inference_config"
                    for node in ast.walk(method)
                )
            }
            assert actual_inference_fields == {
                "fixed_step_sampler": 1,
                # scheduler_type, the radar sampling shift (shift_radar) and the EDM num_train_timesteps.
                "generate_samples_from_batch": 3,
                # The UniPC settings, including the opt-in plateau noise schedule (plateau_schedule).
                "sampler": 6,
            }
            assert len(inference_fields) == sum(actual_inference_fields.values())
        else:
            assert inference_fields == []
    network_path = MOT_DIR.parents[2] / "model/mot/network.py"
    network_tree = ast.parse(network_path.read_text())
    constructor = next(
        node for node in ast.walk(network_tree) if isinstance(node, ast.FunctionDef) and node.name == "from_config"
    )
    inference_fields = [
        node
        for node in ast.walk(constructor)
        if isinstance(node, ast.Attribute) and node.attr == "rectified_flow_inference_config"
    ]
    assert len(inference_fields) == 1
    assert any(
        isinstance(node, ast.Attribute) and node.value is inference_fields[0] and node.attr == "num_train_timesteps"
        for node in ast.walk(constructor)
    )


def test_pipeline_construction_has_no_sampler_stage() -> None:
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__"})
    events: list[str] = []

    def stage(name: str) -> Any:
        def record(self: torch.nn.Module) -> None:
            events.append(name)

        return record

    stages = ["set_precision", "set_up_data_key", "set_up_tokenizers", "set_up_parallelism", "set_up_model"]
    for name in stages:
        setattr(cls, name, stage(name))
    config = SimpleNamespace(
        parallelism=SimpleNamespace(enable_inference_mode=False),
        ema=SimpleNamespace(enabled=True),
        action_gen=True,
        sound_gen=True,
        sound_tokenizer={"_target_": "unused.SoundTokenizer"},
        sound_dim=64,
        lbl=SimpleNamespace(method="local", coeff_und=None, coeff_gen=None),
        attention_io_layout="sequence_sharded",
        lidar_state_ch=None,
    )
    pipeline = cls(config, config)
    assert pipeline.config is not config
    assert pipeline.config.parallelism is not config.parallelism
    assert pipeline.config == config
    assert events == stages
    assert not hasattr(pipeline, "sampler")
    events.clear()
    config.parallelism.enable_inference_mode = True
    with pytest.raises(ValueError, match="pipeline and executor ema.enabled=False"):
        cls(config, config)
    assert events == []


@pytest.mark.parametrize("adopt_existing", [False, True])
def test_loaded_components_use_normal_constructor_and_preserve_identity(adopt_existing: bool) -> None:
    # RF-032-3 follow-up (VTC-009): the inference construction also runs the original constructor's step 1
    # set_up_data_key (config-only: the three data-key attributes), so that method joins the pinned surface.
    cls = _source_class(
        MOT_DIR / "pipeline.py",
        "MoTPipeline",
        {"__init__", "from_inference_components", "_set_up_loaded_components", "set_up_data_key"},
    )
    network = torch.nn.Linear(2, 2)
    parameters = list(network.parameters())
    weights = [parameter.detach().clone() for parameter in parameters]
    codec = torch.nn.Identity()
    codec.latent_ch = 2
    tokenizer = SimpleNamespace(
        special_tokens_map={"additional_special_tokens": ["<|vision_start|>", "<|vision_end|>"]},
        convert_tokens_to_ids=lambda token: {"<|vision_start|>": 1, "<|vision_end|>": 2}[token],
        eos_token_id=3,
    )
    snapshot = object()
    config = OmegaConf.create(
        {
            "parallelism": {"enable_inference_mode": True},
            "ema": {"enabled": False},
            "state_ch": 2,
            "precision": "float32",
            "latent_downsample_factor": 8,
            "temporal_compression_factor_vision": 4,
            "video_temporal_causal": False,
            "vlm_config": {"use_system_prompt": False},
            "input_video_key": "video",
            "input_image_key": "images",
            "input_caption_key": "ai_caption",
        }
    )
    constructed: list[torch.nn.Module] = []
    events: list[str] = []
    initialize = cls.__init__

    def record_init(self: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
        constructed.append(self)
        events.append("constructor")
        initialize(self, *args, **kwargs)

    cls.__init__ = record_init

    def load(resolved_config: Any) -> LoadedPipelineComponents:
        # Resource loading happens after normal base/config initialization.
        assert len(constructed) == 1
        assert constructed[0]._modules == {}
        assert constructed[0].config is not config
        assert resolved_config is constructed[0].config
        assert OmegaConf.is_config(constructed[0].config)
        events.append("load")
        return LoadedPipelineComponents(network, codec, tokenizer, snapshot)

    pipeline = (
        cls.from_inference_components(network, codec, tokenizer, snapshot, config=config)
        if adopt_existing
        else cls(InferencePipelineConstruction(config, load))
    )
    assert constructed == [pipeline]
    assert events == (["constructor"] if adopt_existing else ["constructor", "load"])
    assert pipeline.net is network
    assert pipeline.tokenizer_vision_gen is codec
    assert pipeline.vlm_tokenizer is tokenizer
    assert pipeline.snapshot is snapshot
    assert pipeline.config == config
    pipeline.config.vlm_config.use_system_prompt = True
    assert not config.vlm_config.use_system_prompt
    assert not pipeline.training
    assert not hasattr(pipeline, "net_ema")
    for before, parameter, weight in zip(parameters, network.parameters(), weights, strict=True):
        assert parameter is before
        assert not parameter.requires_grad
        torch.testing.assert_close(parameter, weight, rtol=0, atol=0)


def test_loaded_components_reject_training_ema_before_loading() -> None:
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__"})
    config = OmegaConf.create({"parallelism": {"enable_inference_mode": True}, "ema": {"enabled": True}})

    def unexpected_load(resolved_config: Any) -> LoadedPipelineComponents:
        raise AssertionError("Invalid config must fail before loading components.")

    with pytest.raises(ValueError, match="ema.enabled=False"):
        cls(InferencePipelineConstruction(config, unexpected_load))
    assert config.ema.enabled


@pytest.mark.parametrize("field", ["ema.enabled", "action_gen", "sound_gen"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("readonly", [False, True])
def test_executor_flags_control_pipeline_before_resource_setup(field: str, enabled: bool, readonly: bool) -> None:
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__"})
    model = OmegaConf.create(
        {
            "parallelism": {"enable_inference_mode": False},
            "lbl": {"method": "local", "coeff_und": None, "coeff_gen": None},
            "attention_io_layout": "sequence_sharded",
            "lidar_state_ch": None,
            "ema": {"enabled": True, "rate": 0.1},
            "action_gen": True,
            "sound_gen": True,
            "sound_tokenizer": {"_target_": "unused.SoundTokenizer"},
            "sound_dim": 64,
        }
    )
    training = OmegaConf.create(
        {
            "ema": {"enabled": True, "rate": 0.4},
            "action_gen": True,
            "sound_gen": True,
            "lbl": {"method": "local", "coeff_und": None, "coeff_gen": None},
            "attention_io_layout": "sequence_sharded",
            "lidar_state_ch": None,
        }
    )
    OmegaConf.update(model, field, not enabled)
    OmegaConf.update(training, field, enabled)
    OmegaConf.set_readonly(model, readonly)
    observed: list[bool] = []

    def setup(self: torch.nn.Module) -> None:
        observed.append(OmegaConf.select(self.config, field))

    stages = ["set_precision", "set_up_data_key", "set_up_tokenizers", "set_up_parallelism", "set_up_model"]
    for name in stages:
        setattr(cls, name, setup)
    pipeline = cls(model, training)
    assert observed == [enabled] * len(stages)
    assert OmegaConf.select(pipeline.config, field) is enabled
    assert OmegaConf.select(model, field) is not enabled
    assert pipeline.config.ema is not model.ema and pipeline.config.ema is not training.ema
    assert pipeline.config.ema.rate == 0.1  # Only enablement is projected; training parameters stay independent.
    assert OmegaConf.is_readonly(pipeline.config) is readonly
    OmegaConf.update(training, field, not enabled)
    assert OmegaConf.select(pipeline.config, field) is enabled


@pytest.mark.parametrize("missing", [(), ("sound_tokenizer",), ("sound_dim",), ("sound_tokenizer", "sound_dim")])
@pytest.mark.parametrize("enabled", [False, True])
def test_sound_dependencies_are_checked_before_any_setup(missing: tuple[str, ...], enabled: bool) -> None:
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__"})
    model = OmegaConf.create(
        {
            "parallelism": {"enable_inference_mode": False},
            "lbl": {"method": "local", "coeff_und": None, "coeff_gen": None},
            "attention_io_layout": "sequence_sharded",
            "lidar_state_ch": None,
            "ema": {"enabled": False},
            "action_gen": False,
            "sound_gen": not enabled,
            "sound_tokenizer": {"_target_": "must.not.be.instantiated.SoundTokenizer"},
            "sound_dim": 64,
        }
    )
    executor = OmegaConf.create(
        {
            "ema": {"enabled": False},
            "action_gen": False,
            "sound_gen": enabled,
            "lbl": {"method": "local", "coeff_und": None, "coeff_gen": None},
            "attention_io_layout": "sequence_sharded",
            "lidar_state_ch": None,
        }
    )
    for name in missing:
        model[name] = None
    OmegaConf.set_readonly(model, True)
    stages: list[str] = []

    def setup(self: torch.nn.Module) -> None:
        stages.append("setup")

    for name in ["set_precision", "set_up_data_key", "set_up_tokenizers", "set_up_parallelism", "set_up_model"]:
        setattr(cls, name, setup)
    if enabled and missing:
        with pytest.raises(ValueError, match="executor.config.sound_gen=True requires") as error:
            cls(model, executor)
        for name in missing:
            assert f"model.config.{name}" in str(error.value)
        assert stages == []
    else:
        pipeline = cls(model, executor)
        assert pipeline.config.sound_gen is enabled
        assert stages == ["setup"] * 5
    assert model.sound_gen is not enabled


@pytest.mark.parametrize(
    "field,model_value,executor_value",
    [
        ("attention_io_layout", "sequence_sharded", "replicated"),
        ("attention_io_layout", "replicated", "sequence_sharded"),
        ("lidar_state_ch", None, 128),
        ("lidar_state_ch", 128, None),
        ("lidar_state_ch", 128, 64),
    ],
)
def test_capability_mismatch_is_rejected_before_setup(field: str, model_value: Any, executor_value: Any) -> None:
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__"})
    model = OmegaConf.create(
        {
            "parallelism": {"enable_inference_mode": False},
            "ema": {"enabled": False},
            "action_gen": False,
            "sound_gen": False,
            "lbl": {"method": "local", "coeff_und": None, "coeff_gen": None},
            "attention_io_layout": "sequence_sharded",
            "lidar_state_ch": None,
        }
    )
    executor = OmegaConf.create(model)
    model[field] = model_value
    executor[field] = executor_value
    OmegaConf.set_readonly(model, True)

    def unexpected_setup(self: torch.nn.Module) -> None:
        pytest.fail("Capability mismatch reached resource setup")

    for name in ["set_precision", "set_up_data_key", "set_up_tokenizers", "set_up_parallelism", "set_up_model"]:
        setattr(cls, name, unexpected_setup)
    with pytest.raises(ValueError, match=f"executor.config.{field}=.*must match model.config.{field}="):
        cls(model, executor)


def test_pipeline_uses_an_independent_effective_lbl_snapshot() -> None:
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__"})
    model = OmegaConf.create(
        {
            "parallelism": {"enable_inference_mode": False},
            "ema": {"enabled": False},
            "action_gen": False,
            "sound_gen": False,
            "lbl": {"method": "local", "coeff_und": None, "coeff_gen": None},
            "attention_io_layout": "sequence_sharded",
            "lidar_state_ch": None,
        }
    )
    executor = OmegaConf.create(model)
    executor.lbl.method = "sample"
    executor.lbl.coeff_und = 0.01
    OmegaConf.set_readonly(model, True)
    observed: list[tuple[str, float]] = []

    def setup(self: torch.nn.Module) -> None:
        observed.append((self.config.lbl.method, self.config.lbl.coeff_und))

    for name in ["set_precision", "set_up_data_key", "set_up_tokenizers", "set_up_parallelism", "set_up_model"]:
        setattr(cls, name, setup)
    pipeline = cls(model, executor)
    assert observed == [("sample", 0.01)] * 5
    assert pipeline.config.lbl is not executor.lbl and pipeline.config.lbl is not model.lbl
    assert model.lbl.method == "local" and model.lbl.coeff_und is None
    executor.lbl.coeff_und = 0.02
    assert pipeline.config.lbl.coeff_und == 0.01


# MoTPipeline.__init__ brings a saved multiview attention config to the current schema with the shared helper before
# any setup step reads it (main T, OmniMoTModel.__init__; RF-056 P5, the RF-024 owner's Q-77 answer, item 3).
_SETUP_STAGES = ["set_precision", "set_up_data_key", "set_up_tokenizers", "set_up_parallelism", "set_up_model"]


def _saved_before_temporal_window_configs(**mask_overrides: Any) -> dict[str, Any]:
    """``model.config.multiview_attention`` as a checkpoint exported it before the temporal-window configs."""
    mask = {
        "attention_scope": "all_views",
        "control_attends_sensor": False,
        "control_to_control_window": None,
        "control_to_sensor_window": None,
        "decomposed_temporal_window_includes_first_frame": False,
        "decomposed_temporal_window_seconds": None,
        "lidar_attends_captions": True,
        "radar_attends_captions": True,
        "sensor_to_control_window": None,
        "sensor_to_sensor_window": None,
    }
    return {"backend": "auto", "deduplicate_cross_view": False, "mask": mask | mask_overrides}


def _upgraded(saved: dict[str, Any]) -> dict[str, Any]:
    """The shared helper's result for ``saved``, applied to a private copy."""
    config = OmegaConf.create(saved)
    upgrade_saved_multiview_attention(config)
    return OmegaConf.to_container(config)


def _training_configs(multiview_attention: dict[str, Any]) -> tuple[Any, Any]:
    flags = {
        "ema": {"enabled": False},
        "action_gen": False,
        "sound_gen": False,
        "lbl": {"method": "local", "coeff_und": None, "coeff_gen": None},
        "attention_io_layout": "sequence_sharded",
        "lidar_state_ch": None,
    }
    model = OmegaConf.create(
        {"parallelism": {"enable_inference_mode": False}, **flags, "multiview_attention": multiview_attention}
    )
    return model, OmegaConf.create(flags)


def _multiview_attention_seen_by_setup(model: Any, executor: Any) -> tuple[torch.nn.Module, list[dict[str, Any]]]:
    """Construct a training pipeline whose setup steps record the multiview attention config they read."""
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__"})
    seen: list[dict[str, Any]] = []

    def setup(self: torch.nn.Module) -> None:
        seen.append(OmegaConf.to_container(self.config.multiview_attention))

    for name in _SETUP_STAGES:
        setattr(cls, name, setup)
    return cls(model, executor), seen


@pytest.mark.parametrize(("saved_window", "bounds"), [(None, None), (0.4, [-0.4, 0.0]), ([-0.2, 0.2], [-0.2, 0.2])])
def test_training_construction_upgrades_a_saved_multiview_attention_config_before_setup(
    saved_window: Any, bounds: Any
) -> None:
    saved = _saved_before_temporal_window_configs(decomposed_temporal_window_seconds=saved_window)
    model, executor = _training_configs(saved)
    pipeline, seen = _multiview_attention_seen_by_setup(model, executor)
    expected = _upgraded(saved)
    assert "deduplicate_cross_view" not in expected
    assert expected["mask"]["cross_view"] == OmegaConf.to_container(
        OmegaConf.create(attrs.asdict(CrossViewAttentionMaskConfig(temporal_window_bounds=bounds)))
    )
    assert "decomposed_temporal_window_seconds" not in expected["mask"]
    # Every setup step, the network build and packing included, reads the upgraded config.
    assert seen == [expected] * len(_SETUP_STAGES)
    assert OmegaConf.to_container(pipeline.config.multiview_attention) == expected
    # The pipeline upgrades its own config snapshot; the caller's config is not modified.
    assert OmegaConf.to_container(model.multiview_attention) == saved


def test_training_construction_leaves_an_upgraded_multiview_attention_config_unchanged() -> None:
    saved = _saved_before_temporal_window_configs(decomposed_temporal_window_seconds=0.4)
    first, _ = _multiview_attention_seen_by_setup(*_training_configs(saved))
    upgraded = OmegaConf.to_container(first.config.multiview_attention)
    assert upgraded == _upgraded(saved)
    # A checkpoint saved from the upgraded config restores to the same config: the upgrade is idempotent.
    second, seen = _multiview_attention_seen_by_setup(*_training_configs(upgraded))
    assert seen == [upgraded] * len(_SETUP_STAGES)
    assert OmegaConf.to_container(second.config.multiview_attention) == upgraded


@pytest.mark.parametrize(
    ("mask_overrides", "message"),
    [
        ({"sensor_to_control_window": [-2, 0]}, "same-view temporal windows"),
        ({"decomposed_temporal_window_seconds": -1}, "non-negative"),
    ],
)
def test_training_construction_rejects_a_saved_multiview_attention_config_that_cannot_be_upgraded(
    mask_overrides: dict[str, Any], message: str
) -> None:
    saved = _saved_before_temporal_window_configs(**mask_overrides)
    model, executor = _training_configs(saved)
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__"})

    def unexpected_setup(self: torch.nn.Module) -> None:
        pytest.fail("A saved config that cannot be upgraded reached resource setup")

    for name in _SETUP_STAGES:
        setattr(cls, name, unexpected_setup)
    with pytest.raises(ValueError, match=message):
        cls(model, executor)
    assert OmegaConf.to_container(model.multiview_attention) == saved


def test_inference_construction_upgrades_the_saved_multiview_attention_config_before_loading() -> None:
    saved = _saved_before_temporal_window_configs(decomposed_temporal_window_seconds=0.4)
    config = OmegaConf.create(
        {"parallelism": {"enable_inference_mode": True}, "ema": {"enabled": False}, "multiview_attention": saved}
    )
    cls = _source_class(MOT_DIR / "pipeline.py", "MoTPipeline", {"__init__", "_set_up_loaded_components"})
    seen: list[dict[str, Any]] = []

    class _Loaded(Exception):
        pass

    def load(resolved_config: Any) -> LoadedPipelineComponents:
        seen.append(OmegaConf.to_container(resolved_config.multiview_attention))
        raise _Loaded

    with pytest.raises(_Loaded):
        cls(InferencePipelineConstruction(config, load))
    # Training and inference construction share the one upgrade, before the components are loaded.
    assert seen == [_upgraded(saved)]
    assert OmegaConf.to_container(config.multiview_attention) == saved
