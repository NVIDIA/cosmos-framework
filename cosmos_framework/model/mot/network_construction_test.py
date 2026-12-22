# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace
from typing import Any

import attrs
import pytest
import torch
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.multiview_attention import (
    CrossViewAttentionMaskConfig,
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
)
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import (
    build_sequence_plans_from_data_batch,
    pack_input_sequence,
)
from cosmos_framework.data.sequence_packing.common.sequence import SequencePlan
from cosmos_framework.model.attention.flex import torch_backend as flex_attention_module
from cosmos_framework.model.common.load_balancing_stats import LBLConfig
from cosmos_framework.model.mot.action_stream_projector import (
    ActionStreamProjectorConfig,
    SharedSlotActionLinear,
)
from cosmos_framework.model.mot.attention import multiview_attention as multiview_attention_module
from cosmos_framework.model.mot.network import (
    Cosmos3VFMNetwork,
    Cosmos3VFMNetworkConfig,
    _is_default_multiview_attention,
)
from cosmos_framework.model.mot.sequence_pack import from_all_seq, get_all_seq
from cosmos_framework.runtime.manifests.mot import build_cosmos3_vfm_network, build_model
from cosmos_framework.runtime.manifests.mot_hf import published_flex_backend


class _TinyLanguageModel(torch.nn.Module):
    instances_created: int = 0

    def __init__(self, config: SimpleNamespace, lbl_config: LBLConfig | None = None) -> None:
        super().__init__()
        type(self).instances_created += 1
        self.config = config
        self.lbl_config = lbl_config
        self.proj = torch.nn.Linear(7, config.hidden_size)  # [hidden_size,7]


class _DenseLanguageModel(torch.nn.Module):
    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.config = config


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("flash_available,expected", [(False, "flex_triton"), (True, "flex_flash")])
def test_published_flex_auto_routes_to_flex_for_maskless_capable_geometry(
    monkeypatch: pytest.MonkeyPatch, flash_available: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        flex_attention_module, "flash_backend_unavailable_reason", lambda _device: None if flash_available else "no FA4"
    )
    attention = MultiviewAttentionConfig()
    attention.mask.attention_scope = "same_view"
    attention.backend = published_flex_backend("auto")
    geometry = flex_attention_module._get_triton_flex_backend()
    monkeypatch.setattr(multiview_attention_module, "resolve_flex_backend", lambda *_args: geometry)
    device = torch.device("cpu")
    assert multiview_attention_module.resolve_multiview_backend(device, attention.backend, config=attention) == (
        expected,
        geometry,
    )
    # The same geometry under current-schema auto keeps the intentional maskless-first policy.
    assert multiview_attention_module.resolve_multiview_backend(device, "auto", config=attention) == ("maskless", None)


_STRING_TARGET = f"{_TinyLanguageModel.__module__}.{_TinyLanguageModel.__qualname__}"


def _text_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=3,
        num_hidden_layers=1,
    )


def _model_target(target: object) -> dict[str, object]:
    return {"_target_": target, "config": _text_config()}


def _high_level_config(
    target: object,
    *,
    lbl: LBLConfig | None = None,
    tokenizer_temporal_factor: int = 12,
) -> SimpleNamespace:
    return SimpleNamespace(
        vlm_config=SimpleNamespace(model_instance=_model_target(target)),
        lbl=lbl or LBLConfig(),
        rectified_flow_inference_config=SimpleNamespace(num_train_timesteps=40),
        diffusion_expert_config=SimpleNamespace(
            patch_spatial=3,
            lidar_patch_spatial_hw=4,
            radar_patch_spatial_hw=(2, 4),
            num_view_embeddings=3,
            max_vae_latent_side_after_patchify=11,
            enable_fps_modulation=True,
            enable_vision_modality_embeddings=False,
            enable_media_modality_embedding=True,
            enable_action_modality_embedding=False,
            enable_sound_modality_embedding=False,
            base_fps=17,
            timestep_range=8.0,
        ),
        # A stale value of the field main removed in a835c1bc4a7: build_net no longer passes it to the network config.
        timestep_embedding_chunk_size=64,
        latent_downsample_factor=5,
        state_ch=4,
        lidar_state_ch=2,
        radar_state_ch=6,
        state_t=7,
        vision_gen=True,
        action_gen=True,
        sound_gen=True,
        joint_attn_implementation="three_way",
        multiview_attention=MultiviewAttentionConfig(),
        max_action_dim=9,
        num_embodiment_domains=3,
        action_io_projector_type="domain_aware",
        tokenizer=SimpleNamespace(temporal_compression_factor=tokenizer_temporal_factor),
        natten_parameter_list=None,
        video_temporal_causal=True,
        sound_dim=5,
        sound_latent_fps=31,
        enable_input_bias=False,
        compile=SimpleNamespace(use_cuda_graphs=True),
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_requires_a_model_instance() -> None:
    config = _high_level_config(_TinyLanguageModel)
    config.vlm_config.model_instance = None

    with pytest.raises(AssertionError, match="Model instance should be specified"):
        Cosmos3VFMNetwork.from_config(config)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "target",
    [
        _TinyLanguageModel,
        _STRING_TARGET,
    ],
)
def test_from_config_instantiates_callable_and_string_targets_once(target: object) -> None:
    _TinyLanguageModel.instances_created = 0
    config = _high_level_config(target)
    configured_target = config.vlm_config.model_instance

    network = Cosmos3VFMNetwork.from_config(config)

    assert _TinyLanguageModel.instances_created == 1
    assert config.vlm_config.model_instance is configured_target
    assert isinstance(network.language_model, _TinyLanguageModel)
    assert network.language_model is not configured_target


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_forwards_the_same_sample_lbl_config() -> None:
    lbl_config = LBLConfig(method="sample", coeff_und=0.125, coeff_gen=0.25)
    config = _high_level_config(_TinyLanguageModel, lbl=lbl_config)

    network = Cosmos3VFMNetwork.from_config(config)

    assert network.language_model.lbl_config is lbl_config


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_does_not_forward_disabled_lbl_config() -> None:
    lbl_config = LBLConfig(method="local", coeff_und=0.125, coeff_gen=0.25)
    config = _high_level_config(_TinyLanguageModel, lbl=lbl_config)

    network = Cosmos3VFMNetwork.from_config(config)

    assert network.language_model.lbl_config is None


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_rejects_sample_lbl_for_a_dense_target() -> None:
    config = _high_level_config(_DenseLanguageModel, lbl=LBLConfig(method="sample", coeff_und=0.125))

    with pytest.raises(AssertionError, match="lbl.method='sample' requires an MoE model; got _DenseLanguageModel"):
        Cosmos3VFMNetwork.from_config(config)


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_derives_every_network_config_field() -> None:
    config = _high_level_config(_TinyLanguageModel)

    network = Cosmos3VFMNetwork.from_config(config)

    actual = network.config
    expected: dict[str, Any] = {
        "vlm_config": network.language_model.config,
        "latent_patch_size": 3,
        "lidar_patch_spatial_hw": (4, 4),
        "radar_patch_spatial_hw": (2, 4),
        "num_view_embeddings": 3,
        "latent_downsample_factor": 5,
        "latent_channel_size": 4,
        "lidar_latent_channel_size": 2,
        "radar_latent_channel_size": 6,
        "max_latent_h": 11,
        "max_latent_w": 11,
        "max_latent_t": 7,
        "enable_fps_modulation": True,
        "enable_vision_modality_embeddings": False,
        "enable_media_modality_embedding": True,
        "enable_action_modality_embedding": False,
        "enable_sound_modality_embedding": False,
        "base_fps": 17,
        "vision_gen": True,
        "action_gen": True,
        "sound_gen": True,
        "joint_attn_implementation": "three_way",
        "multiview_attention_config": config.multiview_attention,
        "timestep_scale": 0.2,
        "timestep_range": 8.0,
        "action_dim": 9,
        "num_embodiment_domains": 3,
        "action_io_projector_type": "domain_aware",
        "action_stream_projector": None,
        "temporal_compression_factor_vision": 4,
        "natten_parameter_list": None,
        "video_temporal_causal": True,
        "sound_dim": 5,
        "sound_latent_fps": 31,
        "enable_input_bias": False,
    }
    assert {name: getattr(actual, name) for name in expected} == expected
    assert actual._attn_implementation_internal == "eager"
    assert network.pad_for_cuda_graphs is False


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_builds_the_shared_slot_action_projectors() -> None:
    """``shared_slot_linear``: one bias-free weight per direction over the streams' 10 slots, under the other projectors'
    keys, the stream table held as a plain mapping on the network config, and a ``max_action_dim`` other than the widest
    stream refused."""
    config = _high_level_config(_TinyLanguageModel)
    config.action_io_projector_type = "shared_slot_linear"
    config.action_stream_projector = ActionStreamProjectorConfig(type_id_aliases={2: "camera_pose"})

    network = Cosmos3VFMNetwork.from_config(config)

    assert isinstance(network.action2llm, SharedSlotActionLinear) and network.action2llm.to_hidden
    assert isinstance(network.llm2action, SharedSlotActionLinear) and not network.llm2action.to_hidden
    assert network.config.action_stream_projector == attrs.asdict(config.action_stream_projector)
    hidden = network.hidden_size
    shapes = {key: tuple(value.shape) for key, value in network.state_dict().items() if "action" in key.split(".")[0]}
    assert shapes == {"action2llm.weight": (hidden, 10), "llm2action.weight": (10, hidden)}
    config.max_action_dim = 10
    with pytest.raises(ValueError, match="widest action stream"):
        Cosmos3VFMNetwork.from_config(config)


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_keeps_the_approved_non_default_temporal_exception() -> None:
    config = _high_level_config(_TinyLanguageModel, tokenizer_temporal_factor=12)

    network = Cosmos3VFMNetwork.from_config(config)

    assert config.tokenizer.temporal_compression_factor == 12
    assert network.config.temporal_compression_factor_vision == 4


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_respects_the_callers_device_context() -> None:
    cpu_network = Cosmos3VFMNetwork.from_config(_high_level_config(_TinyLanguageModel))
    with torch.device("meta"):
        meta_network = Cosmos3VFMNetwork.from_config(_high_level_config(_TinyLanguageModel))

    assert {parameter.device.type for parameter in cpu_network.parameters()} == {"cpu"}
    assert {parameter.device.type for parameter in meta_network.parameters()} == {"meta"}


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_preserves_construction_state_and_rng_order() -> None:
    config = _high_level_config(_TinyLanguageModel)
    torch.manual_seed(20260914)
    network = Cosmos3VFMNetwork.from_config(config)
    actual_rng = torch.get_rng_state().clone()  # [rng_state]

    torch.manual_seed(20260914)
    language_model = _TinyLanguageModel(config=_text_config())
    expected_config = Cosmos3VFMNetworkConfig(
        vlm_config=language_model.config,
        latent_patch_size=3,
        lidar_patch_spatial_hw=4,
        radar_patch_spatial_hw=(2, 4),
        num_view_embeddings=3,
        latent_downsample_factor=5,
        latent_channel_size=4,
        lidar_latent_channel_size=2,
        radar_latent_channel_size=6,
        max_latent_h=11,
        max_latent_w=11,
        max_latent_t=7,
        enable_fps_modulation=True,
        enable_vision_modality_embeddings=False,
        enable_media_modality_embedding=True,
        enable_action_modality_embedding=False,
        enable_sound_modality_embedding=False,
        base_fps=17,
        vision_gen=True,
        action_gen=True,
        sound_gen=True,
        joint_attn_implementation="three_way",
        multiview_attention_config=MultiviewAttentionConfig(),
        timestep_scale=0.2,
        timestep_range=8.0,
        action_dim=9,
        num_embodiment_domains=3,
        action_io_projector_type="domain_aware",
        natten_parameter_list=None,
        video_temporal_causal=True,
        sound_dim=5,
        sound_latent_fps=31,
        enable_input_bias=False,
    )
    expected_config._attn_implementation_internal = "eager"
    expected = Cosmos3VFMNetwork(language_model=language_model, config=expected_config)
    expected_rng = torch.get_rng_state().clone()  # [rng_state]

    assert list(network.state_dict()) == list(expected.state_dict())
    for name, parameter in network.state_dict().items():
        torch.testing.assert_close(parameter, expected.state_dict()[name], rtol=0, atol=0)
    assert torch.equal(actual_rng, expected_rng)


# --------------------------------------------------------------------------------------------------
# RF-024 construction closure: the T constructor inputs reach the one canonical network.


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("saved", [False, True])
def test_from_config_keeps_non_default_multiview_settings_on_an_independent_snapshot(saved: bool) -> None:
    attention = MultiviewAttentionConfig(backend="maskless")
    config = _high_level_config(_TinyLanguageModel)
    config.multiview_attention = OmegaConf.create(attrs.asdict(attention)) if saved else attention
    if saved:
        OmegaConf.set_readonly(config.multiview_attention, True)
    network = Cosmos3VFMNetwork.from_config(config)
    held = network.config.multiview_attention_config
    assert held is not config.multiview_attention
    assert held.backend == "maskless"
    held.backend = "auto"
    assert config.multiview_attention.backend == "maskless"
    if saved:
        assert OmegaConf.is_readonly(config.multiview_attention)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("saved", [False, True])
def test_from_config_upgrades_old_multiview_fields_without_writing_the_recipe(saved: bool) -> None:
    config = _high_level_config(_TinyLanguageModel)
    node = OmegaConf.create({"backend": "auto"})
    OmegaConf.set_readonly(node, saved)
    before = OmegaConf.to_container(node)
    config.multiview_attention = node
    network = Cosmos3VFMNetwork.from_config(config)
    assert network.config.multiview_attention_config.mask.attention_scope == "all_views"
    assert OmegaConf.to_container(node) == before
    assert OmegaConf.is_readonly(node) is saved


def _frozen_saved_form(saved: dict[str, Any], how: str) -> tuple[Any, Any]:
    """(the caller's config, its multiview_attention node) for a saved form frozen ``how``: the node read-only, or
    its parent read-only or in struct mode, as a frozen or Hydra-composed training config holds it. The node itself
    can also carry an explicit struct flag, which must stay on the caller but not block the private upgrade."""
    if how in {"readonly", "struct"}:
        node = OmegaConf.create(saved)
        (OmegaConf.set_readonly if how == "readonly" else OmegaConf.set_struct)(node, True)
        return node, node
    root = OmegaConf.create({"multiview_attention": saved})
    (OmegaConf.set_readonly if how == "readonly-parent" else OmegaConf.set_struct)(root, True)
    return root, root.multiview_attention


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("how", ["readonly", "readonly-parent", "struct-parent", "struct"])
@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        pytest.param(
            lambda: attrs.asdict(MultiviewAttentionConfig()), MultiviewAttentionConfig(), id="current-default"
        ),
        pytest.param(
            lambda: attrs.asdict(MultiviewAttentionConfig(backend="maskless")),
            MultiviewAttentionConfig(backend="maskless"),
            id="current-non-default",
        ),
        pytest.param(lambda: {"backend": "auto"}, MultiviewAttentionConfig(), id="before-later-fields"),
        pytest.param(
            lambda: {
                "backend": "auto",
                "deduplicate_cross_view": True,
                "mask": {"attention_scope": "all_views", "decomposed_temporal_window_seconds": None},
            },
            MultiviewAttentionConfig(),
            id="legacy-mask-keys",
        ),
        pytest.param(
            lambda: {"backend": "maskless", "mask": {"decomposed_temporal_window_seconds": 0.4}},
            MultiviewAttentionConfig(
                backend="maskless",
                mask=MultiviewAttentionMaskConfig(
                    cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=(-0.4, 0.0))
                ),
            ),
            id="legacy-window",
        ),
    ],
)
def test_from_config_builds_a_frozen_saved_multiview_form_without_changing_it(
    saved: Any, expected: MultiviewAttentionConfig, how: str
) -> None:
    """tracked change notes 78804827/78807705: a frozen saved form, current or older, builds and the caller is unchanged."""
    root, node = _frozen_saved_form(saved(), how)
    before = OmegaConf.to_container(root)
    flags = (OmegaConf.is_readonly(node), OmegaConf.is_struct(node))
    config = _high_level_config(_TinyLanguageModel)
    config.multiview_attention = node

    network = Cosmos3VFMNetwork.from_config(config)

    held = network.config.multiview_attention_config
    assert held is not node
    assert OmegaConf.to_container(held) == OmegaConf.to_container(OmegaConf.create(attrs.asdict(expected)))
    assert (OmegaConf.is_readonly(node), OmegaConf.is_struct(node)) == flags
    assert OmegaConf.to_container(root) == before
    assert _is_default_multiview_attention(node) is (expected == MultiviewAttentionConfig())


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_upgrades_a_saved_mask_with_its_own_struct_flag() -> None:
    node = OmegaConf.create({"backend": "maskless", "mask": {"decomposed_temporal_window_seconds": 0.4}})
    OmegaConf.set_struct(node.mask, True)
    before = OmegaConf.to_container(node)
    config = _high_level_config(_TinyLanguageModel)
    config.multiview_attention = node

    network = Cosmos3VFMNetwork.from_config(config)

    assert list(network.config.multiview_attention_config.mask.cross_view.temporal_window_bounds) == [-0.4, 0.0]
    assert network.config.multiview_attention_config.backend == "maskless"
    assert OmegaConf.to_container(node) == before
    assert OmegaConf.is_struct(node.mask)


class _ForwardLanguageModel(torch.nn.Module):
    """A CPU stand-in for the MoT trunk, whose attention has no CPU backend.

    The network's own text, vision and timestep encoding, packing and decoding run unchanged around it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=4, num_hidden_layers=1
        )
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(64, 16)
        self.mix = torch.nn.Linear(16, 16)

    def forward(self, input_pack: dict, **_: Any) -> tuple[dict, dict]:
        sequence, _, _ = get_all_seq(input_pack)  # [N_padded,16]
        return from_all_seq(torch.tanh(self.mix(sequence)), input_pack), {}


_SPECIAL_TOKENS = {"eos_token_id": 3, "start_of_generation": 4, "end_of_generation": 5}


def _image_pack() -> Any:
    torch.manual_seed(20260914)
    images = [torch.randn(3, 1, 32, 32)]  # list[[C,T,H,W]]
    plans = build_sequence_plans_from_data_batch({"images": images}, input_video_key="video", input_image_key="images")
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=True,
        raw_state_vision=torch.stack(images),  # [B,C,T,H,W]
        x0_tokens_vision=[torch.randn(1, 4, 1, 4, 4)],  # list[[1,C,T,H,W]]
    )
    return pack_input_sequence(
        sequence_plans=plans,
        input_text_indexes=[[1, 2]],
        gen_data_clean=clean,
        input_timesteps=torch.tensor([0.5]),  # [B]
        special_tokens=_SPECIAL_TOKENS,
        latent_patch_size=2,
        video_temporal_causal=False,
        lidar_temporal_compression_factor=1,
    )


def _two_timestep_video_pack() -> Any:
    """Two video samples at different timesteps, so the noised tokens take the per-token embedding path."""
    torch.manual_seed(20260914)
    plans = [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0]) for _ in range(2)]
    clean = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=[torch.randn(1, 4, 3, 4, 4), torch.randn(1, 4, 2, 4, 4)],  # list[[1,C,T,H,W]]
    )
    return pack_input_sequence(
        sequence_plans=plans,
        input_text_indexes=[[1, 2], [6, 7]],
        gen_data_clean=clean,
        input_timesteps=torch.tensor([0.5, 0.25]),  # [B]
        special_tokens=_SPECIAL_TOKENS,
        latent_patch_size=2,
        video_temporal_causal=False,
        lidar_temporal_compression_factor=1,
    )


def _forward(make_pack: Any, **config_kwargs: Any) -> tuple[Cosmos3VFMNetwork, dict, list[int]]:
    torch.manual_seed(20260912)
    language_model = _ForwardLanguageModel()
    config = Cosmos3VFMNetworkConfig(
        vlm_config=language_model.config,
        latent_downsample_factor=8,
        latent_channel_size=4,
        latent_patch_size=2,
        max_latent_h=8,
        max_latent_w=8,
        max_latent_t=3,
        vision_gen=True,
        joint_attn_implementation="two_way",
        timestep_scale=0.001,
        **config_kwargs,
    )
    network = build_cosmos3_vfm_network(language_model=language_model, config=config)
    output, embedder_rows = _forward_network(network, make_pack)
    return network, output, embedder_rows


def _forward_network(network: Cosmos3VFMNetwork, make_pack: Any) -> tuple[dict, list[int]]:
    """One no-grad forward on the CPU stand-in trunk; also the row count of each timestep-embedder call."""
    network.parallel_dims = None
    network.pad_for_cuda_graphs = False
    network.eval()
    embedder_rows: list[int] = []
    network.time_embedder.register_forward_hook(lambda _module, args, _output: embedder_rows.append(args[0].shape[0]))
    with torch.no_grad():
        output = network(make_pack(), memory=None)
    return output, embedder_rows


def _assert_bitwise_equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            _assert_bitwise_equal(actual_item, expected_item)
    elif isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key, value in expected.items():
            _assert_bitwise_equal(actual[key], value)
    else:
        assert actual == expected


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("make_pack", [_image_pack, _two_timestep_video_pack], ids=["image", "two-timestep-video"])
def test_the_network_stores_timestep_range_but_never_reads_it(make_pack: Any) -> None:
    """The network stores timestep_range and never reads it (T's build_net passes 1000.0 in the V2P4 recipe).

    from_config passes it as T does (tracked change note 77926591, test_from_config_derives_every_network_config_field). Its
    numeric effect arrives through timestep_scale, which from_config computes from it. With the same
    seed and timestep_scale, a network configured with 1.0 and one with 1000.0 hold the same parameters and give the
    same forward, bit for bit.
    """
    default, default_output, default_rows = _forward(make_pack, timestep_range=1.0)
    recipe, recipe_output, recipe_rows = _forward(make_pack, timestep_range=1000.0)

    assert (default.config.timestep_range, recipe.config.timestep_range) == (1.0, 1000.0)
    assert default_rows and default_rows == recipe_rows
    _assert_bitwise_equal(recipe.state_dict(), default.state_dict())
    _assert_bitwise_equal(recipe_output, default_output)


# --------------------------------------------------------------------------------------------------
# tracked change note 77926591 (Area A): from_config passes timestep_range exactly as main's OmniMoTModel.build_net does at
# T (f29a23915ed, omni_mot_model.py:596-598). RF-056 sync round 4 (a835c1bc4a7): build_net no longer passes
# timestep_embedding_chunk_size, and the network config no longer accepts it.


def _forward_high_level_config() -> SimpleNamespace:
    """A high-level config whose network forwards on the CPU stand-in trunk and the two-timestep video pack."""
    config = _high_level_config(_ForwardLanguageModel, tokenizer_temporal_factor=4)
    config.vlm_config.model_instance = {"_target_": _ForwardLanguageModel}
    config.rectified_flow_inference_config.num_train_timesteps = 1000
    expert = config.diffusion_expert_config
    expert.patch_spatial = 2
    expert.max_vae_latent_side_after_patchify = 8
    expert.enable_fps_modulation = False
    expert.enable_media_modality_embedding = False
    expert.timestep_range = 1.0
    # The inputs the RF-024 guard admits only at their defaults; T's build_net reads them directly.
    expert.lidar_patch_spatial_hw = None
    expert.num_view_embeddings = 0
    expert.radar_patch_spatial_hw = None
    config.radar_state_ch = None
    config.multiview_attention = None
    config.latent_downsample_factor = 8
    config.state_ch = 4
    config.lidar_state_ch = None
    config.state_t = 3
    config.action_gen = False
    config.sound_gen = False
    config.joint_attn_implementation = "two_way"
    config.video_temporal_causal = False
    return config


def _t_build_net_network(config: SimpleNamespace) -> Cosmos3VFMNetwork:
    """The network main's OmniMoTModel.build_net builds at T from the same config (f29a23915ed, omni_mot_model.py:569-616).

    RF-056 sync round 4: without timestep_embedding_chunk_size, which build_net stopped passing in a835c1bc4a7.

    The language model is instantiated first, as build_net does, so the construction RNG order is the same. T's
    ``Cosmos3VFMNetwork(...)`` is built through build_cosmos3_vfm_network, which adds only the shadow's local sequence
    bindings (as runtime.manifests.mot.build_model adds them to from_config's network).
    """
    language_model = _ForwardLanguageModel()
    expert = config.diffusion_expert_config
    num_train_timesteps = config.rectified_flow_inference_config.num_train_timesteps
    network_config = Cosmos3VFMNetworkConfig(
        vlm_config=language_model.config,
        latent_patch_size=expert.patch_spatial,
        lidar_patch_spatial_hw=expert.lidar_patch_spatial_hw,
        num_view_embeddings=expert.num_view_embeddings,
        latent_downsample_factor=config.latent_downsample_factor,
        latent_channel_size=config.state_ch,
        lidar_latent_channel_size=config.lidar_state_ch,
        radar_latent_channel_size=config.radar_state_ch,
        radar_patch_spatial_hw=expert.radar_patch_spatial_hw,
        max_latent_h=expert.max_vae_latent_side_after_patchify,
        max_latent_w=expert.max_vae_latent_side_after_patchify,
        max_latent_t=config.state_t,
        enable_fps_modulation=expert.enable_fps_modulation,
        enable_vision_modality_embeddings=expert.enable_vision_modality_embeddings,
        enable_media_modality_embedding=expert.enable_media_modality_embedding,
        enable_action_modality_embedding=expert.enable_action_modality_embedding,
        enable_sound_modality_embedding=expert.enable_sound_modality_embedding,
        base_fps=expert.base_fps,
        vision_gen=config.vision_gen,
        action_gen=config.action_gen,
        sound_gen=config.sound_gen,
        joint_attn_implementation=config.joint_attn_implementation,
        multiview_attention_config=config.multiview_attention,
        timestep_scale=1.0 / float(num_train_timesteps) * expert.timestep_range,
        timestep_range=expert.timestep_range,
        action_dim=config.max_action_dim,
        num_embodiment_domains=config.num_embodiment_domains,
        action_io_projector_type=config.action_io_projector_type,
        # T: the vision tokenizer's factor; no tokenizer here, so config.tokenizer's (4, as from_config's default).
        temporal_compression_factor_vision=config.tokenizer.temporal_compression_factor,
        natten_parameter_list=config.natten_parameter_list,
        video_temporal_causal=config.video_temporal_causal,
        sound_dim=config.sound_dim,
        sound_latent_fps=config.sound_latent_fps,
        enable_input_bias=config.enable_input_bias,
    )
    network_config._attn_implementation_internal = "eager"
    network = build_cosmos3_vfm_network(language_model=language_model, config=network_config)
    network.pad_for_cuda_graphs = config.compile.use_cuda_graphs
    return network


@pytest.mark.L0
@pytest.mark.CPU
def test_from_config_builds_the_network_as_build_net_does() -> None:
    """The training path's build_model and main's build_net (a835c1bc4a7), given the same config, build the same network.

    Equal parameters, the same timestep embedding (one call over the pack's 12 noised rows) and a bit-identical forward.
    """
    torch.manual_seed(20260912)
    shadow = build_model(_forward_high_level_config())
    torch.manual_seed(20260912)
    reference = _t_build_net_network(_forward_high_level_config())

    assert shadow.config.timestep_range == reference.config.timestep_range == 1.0
    _assert_bitwise_equal(shadow.state_dict(), reference.state_dict())
    shadow_output, shadow_rows = _forward_network(shadow, _two_timestep_video_pack)
    reference_output, reference_rows = _forward_network(reference, _two_timestep_video_pack)

    assert reference_rows == [12]
    assert shadow_rows == reference_rows
    _assert_bitwise_equal(shadow_output, reference_output)
