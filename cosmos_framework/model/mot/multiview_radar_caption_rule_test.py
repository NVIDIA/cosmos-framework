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

"""The per-sample radar caption rule (``SequencePlan.radar_attends_captions``) through the multiview mask.

A pack mixes a sample whose plan sets ``radar_attends_captions=False`` (the Ultra v1p9 ``mv_radar_2cam`` task) with
an ordinary camera + radar sample. The packer carries the rule per radar item, the mask items mark only the task's
radar ``no_captions``, and the ``flex_cudnn`` interval mask the network builds (Ultra's multiview backend) drops
exactly the task's radar -> caption pairs. Without an override every radar item follows the model's
``mask.radar_attends_captions``, as before.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from cosmos_framework.contracts.representation import PackedSequencePort
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing.common.sequence import (
    ModalityData,
    PackedSequence,
    SequencePlan,
)
from cosmos_framework.data.sequence_packing.generator.packers import pack_input_sequence
from cosmos_framework.model.attention.flex import torch_backend
from cosmos_framework.model.mot.attention.mot_attention import SplitInfo
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    get_causal_seq,
    get_full_only_seq,
)
from cosmos_framework.runtime.manifests.mot import build_packed_sequence

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SPECIAL_TOKENS: dict[str, int] = {"eos_token_id": 151645, "start_of_generation": 151652, "end_of_generation": 151653}
# Per sample: one camera item [1,C,T,H,W] and one radar item [1,C_radar,T_radar,H,W].
CAMERA_SHAPE: tuple[int, ...] = (1, 16, 3, 2, 2)
RADAR_SHAPE: tuple[int, ...] = (1, 128, 5, 2, 2)
CAMERA_TOKENS: int = 3 * 2 * 2
RADAR_TOKENS: int = 5 * 2 * 2


def _camera_radar_pack(rules: tuple[bool | None, bool | None]) -> PackedSequence:
    """Two camera + radar samples whose plans carry ``rules`` as their radar caption rule."""
    gen_data_clean = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        raw_state_vision=[torch.randn(3, 1, 1, 1) for _ in range(2)],  # items: [C,T,H,W]
        x0_tokens_vision=[torch.randn(*CAMERA_SHAPE) for _ in range(2)],  # items: [1,C,T,H,W]
        num_vision_items_per_sample=[1, 1],
        fps_vision=torch.tensor([30.0, 30.0], dtype=torch.float32),  # [B]
        raw_state_radar=[torch.randn(1, 1, 5, 2, 2) for _ in range(2)],  # items: [1,C,T,H,W]
        x0_tokens_radar=[torch.randn(*RADAR_SHAPE) for _ in range(2)],  # items: [1,C,T,H,W]
        num_radar_items_per_sample=[1, 1],
        fps_radar=torch.tensor([20.0, 20.0], dtype=torch.float32),  # [B]
    )
    sequence_plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            has_radar=True,
            condition_frame_indexes_vision=[],
            condition_frame_indexes_radar=[],
            vision_temporal_position_groups=[0],
            radar_attends_captions=rule,
        )
        for rule in rules
    ]
    return pack_input_sequence(
        sequence_plans=sequence_plans,
        input_text_indexes=[[4, 5], [6, 7, 8]],
        gen_data_clean=gen_data_clean,
        input_timesteps=torch.randn(2),  # [B]
        special_tokens=SPECIAL_TOKENS,
        include_end_of_generation_token=False,
        unified_3d_mrope_reset_spatial_ids=True,
        enable_fps_modulation=True,
        base_fps=24.0,
        temporal_compression_factor=4,
        radar_temporal_compression_factor=1,
    )


def _flex_cudnn_visibility(
    pack: PackedSequence, monkeypatch: pytest.MonkeyPatch, *, model_rule: bool, cape: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the network's multiview preparation on ``pack`` under ``flex_cudnn``; decode the mask it builds.

    The cuDNN plan itself needs the GPU, so its constructor is replaced by one recording the interval endpoints
    ``build_flex_cudnn_mask`` handed it: that tensor is the whole of the mask the kernel applies.

    Returns the ``[N_gen, N_und + N_gen]`` visibility, and the per-sample GEN and UND offsets.
    """
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot import network as cosmos3_vfm_network
    from cosmos_framework.model.mot import network_multiview_forward_test as harness

    assert pack.vision is not None and pack.radar is not None
    gen_indexes = torch.cat([pack.vision.sequence_indexes, pack.radar.sequence_indexes])  # [N_gen]
    input_pack, _, _ = build_packed_sequence(
        "two_way",
        packed_sequence=torch.zeros(pack.sequence_length, 0),  # [N_total,0]
        attn_modes=pack.attn_modes,
        split_lens=pack.split_lens,
        sample_lens=pack.sample_lens,
        packed_und_token_indexes=cast(torch.LongTensor, pack.text_indexes),
        packed_gen_token_indexes=cast(torch.LongTensor, gen_indexes),
        num_heads=1,
        head_dim=1,
        num_layers=1,
        text_caption_lens=pack.text_caption_lens,
    )
    recorded: dict[str, Any] = {}

    def record_plan(endpoints: torch.Tensor, *, kv_seq_len: int, **_: Any) -> str:
        recorded.update(endpoints=endpoints, kv_seq_len=kv_seq_len)
        return "plan"

    monkeypatch.setattr(cosmos3_vfm_network, "create_flex_cudnn_plan", record_plan)
    # Exercise model validation as well as mask preparation on CPU. Only cuDNN availability and plan creation need a GPU.
    monkeypatch.setattr(torch_backend, "flex_cudnn_unavailable_reason", lambda device: None)
    monkeypatch.setattr(harness, "HEAD_DIM", 128)
    monkeypatch.setattr(harness, "HIDDEN_SIZE", harness.NUM_HEADS * 128)
    network = harness._multiview_network(
        backend="flex_cudnn",
        geometry_position_encoding="rotary_cape" if cape else "baseline",
        temporal_window_seconds=(-0.4, 0.0),
        device=torch.device("cpu"),
    )
    network.config.multiview_attention_config.mask.radar_attends_captions = model_rule
    attention_meta = SimpleNamespace(multiview_maskless=None, flex_block_mask=None, flex_cudnn_plan=None)
    network._prepare_multiview_attention(
        # The real packed value supplies the runtime port; its existing metadata annotation is narrower.
        cast(PackedSequencePort, pack),
        cast(SequencePack, input_pack),
        cast(SplitInfo, attention_meta),
    )
    assert attention_meta.flex_cudnn_plan == "plan"
    if cape:
        assert attention_meta.rotary_cape_payload is not None

    endpoints = recorded["endpoints"]  # [1,F,Q]
    keys = torch.arange(recorded["kv_seq_len"])  # [K]
    rows = endpoints[0].transpose(0, 1)  # [Q,F]
    visible = keys[None, :] < rows[:, :1]  # [Q,K]
    for function in range(1, endpoints.shape[1], 2):
        visible |= (keys[None, :] >= rows[:, function : function + 1]) & (
            keys[None, :] < rows[:, function + 1 : function + 2]
        )  # [Q,K]
    _, gen_offsets = get_full_only_seq(input_pack)
    _, und_offsets = get_causal_seq(input_pack)
    return visible, gen_offsets, und_offsets


def _rows(gen_offsets: torch.Tensor, sample: int, *, radar: bool) -> slice:
    """GEN query rows of ``sample``'s camera or radar item: the camera item, then the radar one."""
    start = int(gen_offsets[sample]) + (CAMERA_TOKENS if radar else 0)
    return slice(start, start + (RADAR_TOKENS if radar else CAMERA_TOKENS))


def test_the_task_sample_radar_reads_no_caption_while_the_other_sample_radar_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the task sample's radar -> caption pairs leave the flex_cudnn mask; cameras keep theirs."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    mixed = _camera_radar_pack((False, None))
    reference = _camera_radar_pack((None, None))
    assert mixed.radar is not None and mixed.vision is not None
    # The packer carries the rule per radar item; the cameras carry none.
    assert mixed.radar.attends_captions == [False, None]
    assert mixed.vision.attends_captions == [None, None]
    # Under Ultra's model-wide rule (radar reads the captions) only the task's radar item is cut off.
    items = _multiview_sensor_mask_items(cast(PackedSequencePort, mixed), radar_attends_captions=True)
    assert [[item.caption_access for item in sample] for sample in items] == [
        ["camera", "no_captions"],
        ["camera", "all_captions"],
    ]

    visible, gen_offsets, und_offsets = _flex_cudnn_visibility(mixed, monkeypatch, model_rule=True)
    baseline, baseline_gen_offsets, baseline_und_offsets = _flex_cudnn_visibility(
        reference, monkeypatch, model_rule=True
    )
    assert torch.equal(gen_offsets, baseline_gen_offsets) and torch.equal(und_offsets, baseline_und_offsets)
    num_und = int(und_offsets[-1])
    und = [slice(int(und_offsets[sample]), int(und_offsets[sample + 1])) for sample in range(2)]

    # Task sample: its radar reads none of its text; its camera reads all of it.
    assert not visible[_rows(gen_offsets, 0, radar=True), und[0]].any()
    assert visible[_rows(gen_offsets, 0, radar=False), und[0]].all()
    # Ordinary sample: radar and camera both read their text.
    assert visible[_rows(gen_offsets, 1, radar=True), und[1]].all()
    assert visible[_rows(gen_offsets, 1, radar=False), und[1]].all()
    # The reference pack's task-sample radar read its text, and that block is the one difference anywhere.
    assert baseline[_rows(gen_offsets, 0, radar=True), und[0]].all()
    removed = baseline & ~visible  # [Q,K]
    expected = torch.zeros_like(removed)  # [Q,K]
    expected[_rows(gen_offsets, 0, radar=True), und[0]] = True  # [N_radar,N_caption]
    assert torch.equal(removed, expected)
    assert not (visible & ~baseline).any()
    # GEN <-> GEN visibility is untouched: the rule is about the captions alone.
    assert torch.equal(visible[:, num_und:], baseline[:, num_und:])


@pytest.mark.parametrize("model_rule", [True, False])
def test_without_an_override_every_radar_item_follows_the_model_rule(
    model_rule: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset (the default everywhere but the v1p9 task) is the model-wide ``mask.radar_attends_captions``."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    # The default plan leaves the rule unset.
    assert SequencePlan(has_text=True).radar_attends_captions is None
    pack = _camera_radar_pack((None, None))
    assert pack.radar is not None
    assert pack.radar.attends_captions == [None, None]
    radar_access = "all_captions" if model_rule else "no_captions"
    items = _multiview_sensor_mask_items(cast(PackedSequencePort, pack), radar_attends_captions=model_rule)
    assert [[item.caption_access for item in sample] for sample in items] == [["camera", radar_access]] * 2

    visible, gen_offsets, und_offsets = _flex_cudnn_visibility(pack, monkeypatch, model_rule=model_rule)
    for sample in range(2):
        und = slice(int(und_offsets[sample]), int(und_offsets[sample + 1]))
        radar_to_text = visible[_rows(gen_offsets, sample, radar=True), und]  # [T_radar*H*W, N_und_sample]
        assert bool(radar_to_text.all()) is model_rule and bool(radar_to_text.any()) is model_rule
        assert visible[_rows(gen_offsets, sample, radar=False), und].all()


def test_an_explicit_override_wins_over_the_model_rule() -> None:
    """True on a sample keeps its radar reading the captions under a model that cuts radar off."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    items = _multiview_sensor_mask_items(
        cast(PackedSequencePort, _camera_radar_pack((True, None))), radar_attends_captions=False
    )
    assert [[item.caption_access for item in sample] for sample in items] == [
        ["camera", "all_captions"],
        ["camera", "no_captions"],
    ]


def test_hand_built_radar_data_reads_as_the_model_rule_and_a_misaligned_list_is_refused() -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _item_attends_captions

    radar = ModalityData(
        tokens=[torch.zeros(1), torch.zeros(1)],  # list[[1]]
        token_shapes=[(5, 1, 1), (5, 1, 1)],
        condition_mask=[torch.zeros(5), torch.zeros(5)],  # list[[T]]
        seconds_per_frame=[0.05, 0.05],
    )
    assert radar.attends_captions == []
    assert _item_attends_captions(radar, 1, default=True) is True
    assert _item_attends_captions(radar, 1, default=False) is False
    radar.attends_captions = [False]
    with pytest.raises(ValueError, match="one per item"):
        _item_attends_captions(radar, 0, default=True)


def test_front_radar_cape_uses_its_sensor_pose_without_changing_the_attention_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = _camera_radar_pack((False, None))
    poses = torch.eye(4).repeat(2, 1, 1)  # [V+has_radar,4,4]
    poses[:, 0, 3] = torch.tensor([0.5, 2.0])  # [V+has_radar]
    pack.rotary_cape_poses_per_sample = [poses, poses.clone()]  # items: [V+has_radar,4,4]
    plain, _, _ = _flex_cudnn_visibility(pack, monkeypatch, model_rule=True)
    cape, _, _ = _flex_cudnn_visibility(pack, monkeypatch, model_rule=True, cape=True)
    torch.testing.assert_close(cape, plain)
