# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

import math
from types import MethodType, SimpleNamespace

import pytest
import torch

from cosmos_framework.data.generator.conditioning.rotary_cape import prepare_rotary_cape_poses
from cosmos_framework.model.attention.rotary_cape import (
    _rotary_cape_transform,
    rotary_cape_payload,
    translation_rope_inv_freq,
)
from cosmos_framework.model.mot.attention.av_rotary_cape import apply_av_cape, build_av_cape_payload
from cosmos_framework.model.mot.attention.multiview_mask import SensorMaskItem


def _poses(device: torch.device) -> torch.Tensor:  # returns [4,4,4]
    poses = torch.eye(4, device=device).repeat(4, 1, 1)  # [4,4,4]
    poses[:, 0, 3] = torch.tensor([0.0, 1.2, -0.7, 0.3], device=device)  # [4]
    poses[1, :3, :3] = poses.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # [3,3]
    return poses


def _items() -> list[SensorMaskItem]:
    return [
        SensorMaskItem(
            token_shape=(views * 2, 1, spatial),
            condition_mask=torch.zeros(views * 2, dtype=torch.bool),  # [V*T]
            num_views=views,
            view_offset=offset,
            is_control=control,
            seconds_per_frame=0.133 if views == 3 else 0.1,
            caption_access="camera" if views == 3 else "all_captions",
        )
        for views, spatial, offset in [(3, 2, 0), (1, 1, 3)]
        for control in [True, False]
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_rig_subsampling_order_and_lidar_dropout() -> None:
    matrices = _poses(torch.device("cpu"))  # [4,4,4]
    rig = {
        "camera_to_rig": {"front": matrices[0].tolist(), "side": matrices[1].tolist()},
        "lidar_to_rig": matrices[3].tolist(),
    }
    records = [
        {"camera_keys": ["side", "front"], "rig_geometry": rig},
        {"camera_keys": ["front"], "provenance": {"cameras": [{"rig_geometry": rig}]}},
    ]
    poses = prepare_rotary_cape_poses(records, vision_counts=[2, 1], num_views=[2, 2, 1], lidar_counts=[2, 0])
    torch.testing.assert_close(poses[0], matrices[[1, 0, 3]])
    torch.testing.assert_close(poses[1], matrices[:1])
    with pytest.warns(RuntimeWarning, match="original mRoPE"):
        unposed = prepare_rotary_cape_poses([None], vision_counts=[1], num_views=[1], lidar_counts=[0])
    torch.testing.assert_close(unposed[0], torch.eye(4)[None])
    with pytest.raises(ValueError, match="requires camera_geometry records"):
        prepare_rotary_cape_poses(None, vision_counts=[1], num_views=[1], lidar_counts=[0])
    with pytest.raises(ValueError, match="view order/count"):
        prepare_rotary_cape_poses(records[:1], vision_counts=[2], num_views=[2, 1], lidar_counts=[2])
    rig["lidar_to_rig"][3][3] = 0
    with pytest.raises(ValueError):
        prepare_rotary_cape_poses(records[:1], vision_counts=[1], num_views=[2], lidar_counts=[1])


@pytest.mark.L0
@pytest.mark.CPU
def test_payload_assigns_captions_controls_targets_and_padding() -> None:
    poses = _poses(torch.device("cpu"))  # [4,4,4]
    und, gen = build_av_cape_payload(
        [poses], [_items()], [[2, 3, 1]], [[0, 1, 2]], und_len=7, gen_len=29, device=poses.device
    )  # [7,57], [29,57]
    expected = rotary_cape_payload(poses, translation_rope_inv_freq(8, 10, 1000, poses.device))  # [4,57]
    torch.testing.assert_close(und[:6], expected[:3].repeat_interleave(torch.tensor([2, 3, 1]), dim=0))
    torch.testing.assert_close(gen[:12], expected[:3].repeat_interleave(4, dim=0))
    torch.testing.assert_close(gen[:12], gen[12:24])
    torch.testing.assert_close(gen[24:28], expected[3:].expand(4, -1))
    x = torch.randn(1, 2, 128)  # [1,H,D]
    torch.testing.assert_close(_rotary_cape_transform(x, gen[-1:], 31, 55), x)
    shared, _ = build_av_cape_payload([poses], [_items()], [[6]], [[-1]], und_len=6, gen_len=28, device=poses.device)
    torch.testing.assert_close(shared, und[-1:].expand(6, -1))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("item_count,second_has_lidar", [(1, True), (2, True), (2, False)])
def test_mixed_camera_counts_bind_lidar_to_its_sample_pose(item_count: int, second_has_lidar: bool) -> None:
    from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
    from cosmos_framework.data.sequence_packing import SequencePlan, pack_input_sequence
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    matrices = _poses(torch.device("cpu"))  # [4,4,4]
    keys = [["side", "front"], ["front", "side", "rear"]]
    lidar_counts = [item_count, item_count if second_has_lidar else 0]
    records = []
    for sample_keys, lidar_x in zip(keys, (3.0, 7.0), strict=True):
        lidar_pose = matrices[3].clone()  # [4,4]
        lidar_pose[0, 3] = lidar_x
        records.append(
            {
                "camera_keys": sample_keys,
                "rig_geometry": {
                    "camera_to_rig": {key: matrices[i].tolist() for i, key in enumerate(("front", "side", "rear"))},
                    "lidar_to_rig": lidar_pose.tolist(),
                },
            }
        )
    view_counts = [len(sample_keys) for sample_keys in keys for _ in range(item_count)]
    poses = prepare_rotary_cape_poses(
        records, vision_counts=[item_count] * 2, num_views=view_counts, lidar_counts=lidar_counts
    )  # list[[V + has_lidar,4,4]]
    data = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 2, views * 2, 1, 2) for views in view_counts],  # each [1,C,V*T,H,W]
        x0_tokens_lidar=[torch.zeros(1, 2, 2, 1, 1) for _ in range(sum(lidar_counts))],  # each [1,C,T,H,W]
        fps_vision=torch.tensor([30.0, 30.0]),  # [B]
        fps_lidar=torch.tensor([10.0, 10.0]),  # [B]
        num_vision_items_per_sample=[item_count] * 2,
        num_views_per_vision_item=view_counts,
        num_lidar_items_per_sample=lidar_counts,
        rotary_cape_poses_per_sample=poses,
    )
    plans = [
        SequencePlan(has_text=True, has_vision=True, has_lidar=bool(lc), text_view_ids=list(range(len(sample_keys))))
        for sample_keys, lc in zip(keys, lidar_counts, strict=True)
    ]
    packed = pack_input_sequence(
        plans,
        [[10 + i] for i in range(5)],
        data,
        torch.tensor([0.5, 0.5]),  # [B]
        special_tokens={"eos_token_id": 2, "start_of_generation": 3, "end_of_generation": 4},
        lidar_temporal_compression_factor=1,
    )
    items = _multiview_sensor_mask_items(packed)
    # The native mask keeps LiDAR at the batch-wide offset, even for the two-camera sample.
    assert items[0][-1].view_offset == 3
    expected_chunks = []
    inv_freq = translation_rope_inv_freq(8, 10, 1000, matrices.device)  # [8]
    for sample_poses, sample_keys, lc in zip(poses, keys, lidar_counts, strict=True):
        expected = rotary_cape_payload(sample_poses, inv_freq)  # [V + has_lidar,57]
        expected_chunks.extend(
            [expected[: len(sample_keys)].repeat_interleave(4, dim=0)] * item_count
        )  # each [V*T*H*W,57]
        expected_chunks.extend([expected[-1:].expand(2, -1)] * lc)  # each [T,57]
    expected_gen = torch.cat(expected_chunks)  # [GEN,57]
    _, actual_gen = build_av_cape_payload(
        poses,
        items,
        packed.text_caption_lens,
        packed.text_caption_view_ids,
        und_len=sum(map(sum, packed.text_caption_lens)),
        gen_len=len(expected_gen),
        device=matrices.device,
    )  # [UND,57], [GEN,57]
    torch.testing.assert_close(actual_gen, expected_gen)


@pytest.mark.L0
@pytest.mark.CPU
def test_rotary_cape_matches_explicit_phases_and_rotations() -> None:
    torch.manual_seed(12)
    poses = _poses(torch.device("cpu"))  # [4,4,4]
    x = torch.randn(4, 2, 128, requires_grad=True)  # [N,H,D]
    frequencies = translation_rope_inv_freq(8, 10, 1000, poses.device)  # [8]
    payload = rotary_cape_payload(poses, frequencies)  # [N,57]
    actual = _rotary_cape_transform(x, payload, 31, 55)  # [N,H,D]
    expected = x.clone()  # [N,H,D]
    for n in range(4):
        for freq in range(24):
            angle = poses[n, freq % 3, 3] * frequencies[freq // 3]  # []
            a, b = x[n, :, 31 + freq], x[n, :, 95 + freq]  # [H], [H]
            expected[n, :, 31 + freq] = a * angle.cos() - b * angle.sin()  # [H]
            expected[n, :, 95 + freq] = b * angle.cos() + a * angle.sin()  # [H]
        for half in (0, 64):
            for start in range(55, 64, 3):
                expected[n, :, half + start : half + start + 3] = (
                    x[n, :, half + start : half + start + 3] @ poses[n, :3, :3].T
                )  # [H,3]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.square().sum(-1), x.square().sum(-1))
    probe = torch.randn_like(x)  # [N,H,D]
    actual_grad = torch.autograd.grad((actual * probe).sum(), x, retain_graph=True)[0]  # [N,H,D]
    expected_grad = torch.autograd.grad((expected * probe).sum(), x)[0]  # [N,H,D]
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.L0
@pytest.mark.CPU
def test_native_packing_and_control_cfg_preserve_geometry() -> None:
    from cosmos_framework.configs.base.defaults.multiview_attention import (
        MultiviewAttentionConfig,
        MultiviewAttentionMaskConfig,
    )
    from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
    from cosmos_framework.data.sequence_packing import SequencePlan, pack_input_sequence
    from cosmos_framework.inference.pipelines.transfer import _build_no_control_inference_state
    from cosmos_framework.model.mot.attention.mot_attention import SplitInfo
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork
    from cosmos_framework.runtime.manifests.mot import sequence_pack_from_packed_sequence

    poses = [_poses(torch.device("cpu"))]  # list[[4,4,4]]
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.randn(1, 2, 6, 1, 2) for _ in range(2)],  # each [1,C,V*T,H,W]
        x0_tokens_lidar=[torch.randn(1, 2, 2, 1, 1) for _ in range(2)],  # each [1,C,T,H,W]
        fps_vision=torch.tensor([30.0]),
        fps_lidar=torch.tensor([10.0]),  # each [B]
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[3, 3],
        num_lidar_items_per_sample=[2],
        rotary_cape_poses_per_sample=poses,
    )
    plans = [SequencePlan(has_text=True, has_vision=True, has_lidar=True, text_view_ids=[0, 1, 2])]
    kwargs = dict(
        special_tokens={"eos_token_id": 2, "start_of_generation": 3, "end_of_generation": 4},
        lidar_temporal_compression_factor=1,
    )
    packed = pack_input_sequence(plans, [[10], [11, 12], [13]], data, torch.tensor([0.5]), **kwargs)
    assert packed.rotary_cape_poses_per_sample is poses
    assert packed.text_caption_view_ids == [[0, 1, 2]]
    layout = sequence_pack_from_packed_sequence(
        torch.empty(packed.sequence_length, 0),  # [N,0]
        packed.attn_modes,
        packed.split_lens,
        packed.sample_lens,
        packed.text_indexes,
        torch.cat([packed.vision.sequence_indexes, packed.lidar.sequence_indexes]),  # [GEN]
        text_caption_lens=packed.text_caption_lens,
    )
    attention = MultiviewAttentionConfig(
        backend="maskless",
        geometry_position_encoding="rotary_cape",
        mask=MultiviewAttentionMaskConfig(attention_scope="decomposed"),
    )
    network = SimpleNamespace(
        multiview_backend="maskless",
        natten_parameter_list=[],
        config=SimpleNamespace(multiview_attention_config=attention),
    )
    network._multiview_sensor_mask_items = MethodType(Cosmos3VFMNetwork._multiview_sensor_mask_items, network)
    meta = SplitInfo(packed.split_lens, packed.attn_modes, packed.sample_lens, packed.sequence_length)
    Cosmos3VFMNetwork._prepare_multiview_attention(network, packed, layout, meta)
    assert meta.multiview_maskless is not None and meta.rotary_cape_payload is not None
    torch.testing.assert_close(meta.rotary_cape_payload[1][:12], meta.rotary_cape_payload[1][12:24])
    state = _build_no_control_inference_state(plans, data)
    assert state is not None
    _, no_control, _ = state
    assert no_control.rotary_cape_poses_per_sample is poses
    assert len(no_control.x0_tokens_vision) == len(no_control.x0_tokens_lidar) == 1
    # Packing a second CFG branch must not modify the sample's shared extrinsics.
    torch.testing.assert_close(poses[0], _poses(torch.device("cpu")))


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA attention kernels")
def test_gpu_dispatch_backward_and_compile() -> None:
    from cosmos_framework.model.mot.attention.mot_attention import SplitInfo, dispatch_attention
    from cosmos_framework.model.mot.attention.multiview_attention_test_utils import (
        _batch,
        _pairwise_reference,
    )
    from cosmos_framework.model.mot.sequence_pack import get_gen_seq, get_und_seq

    device = torch.device("cuda")
    tensors, packs, plan = _batch(device, torch.bfloat16, 128, cross_window=(-0.4, 0.0))
    poses = _poses(device)  # [4,4,4]
    payload = build_av_cape_payload(
        [poses],
        [_items()],
        [[2, 3, 1]],
        [[0, 1, 2]],
        und_len=len(get_und_seq(packs[0])),
        gen_len=len(get_gen_seq(packs[0])),
        device=device,
    )
    meta = SplitInfo([6, 28], ["causal", "full"], [34], 34)
    meta.multiview_maskless, meta.rotary_cape_payload = plan, payload
    actual, _ = dispatch_attention(*packs, meta)
    transformed = [apply_av_cape(p, payload) if i < 2 else p for i, p in enumerate(packs)]
    expected = _pairwise_reference(transformed, cross_window=(-0.4, 0.0))  # [28,H,D]
    actual_gen = get_gen_seq(actual)[:28].reshape_as(expected)  # [28,H,D]
    torch.testing.assert_close(actual_gen, expected, atol=0.025, rtol=0.025)
    probe = torch.randn_like(expected) / math.sqrt(expected.numel())  # [28,H,D]
    grads = torch.autograd.grad((actual_gen * probe).sum(), tensors, retain_graph=True)
    reference_grads = torch.autograd.grad((expected * probe).sum(), tensors)
    for grad, reference in zip(grads, reference_grads, strict=True):
        torch.testing.assert_close(grad, reference, atol=0.003, rtol=0.05)
    compiled = torch.compile(_rotary_cape_transform, fullgraph=True)
    q = torch.randn(28, 2, 128, device=device, dtype=torch.bfloat16, requires_grad=True)  # [N,H,D]
    eager = _rotary_cape_transform(q, payload[1][:28], 31, 55)  # [N,H,D]
    result = compiled(q, payload[1][:28], 31, 55)  # [N,H,D]
    torch.testing.assert_close(result, eager)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), q)[0], torch.autograd.grad(eager.sum(), q)[0])


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("missing", ["sample", "camera", "lidar"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_missing_pose_disables_cape_for_only_that_sample(missing: str, dtype: torch.dtype) -> None:
    matrices = _poses(torch.device("cpu"))  # [4,4,4]
    rig = {
        "camera_to_rig": {str(i): matrix.tolist() for i, matrix in enumerate(matrices[:3])},
        "lidar_to_rig": matrices[3].tolist(),
    }
    good = {"camera_keys": ["0", "1", "2"], "rig_geometry": rig}
    bad = {"camera_keys": good["camera_keys"], "rig_geometry": dict(rig)}
    if missing == "camera":
        bad["rig_geometry"]["camera_to_rig"] = {"0": matrices[0].tolist()}
    elif missing == "lidar":
        del bad["rig_geometry"]["lidar_to_rig"]
    with pytest.warns(RuntimeWarning, match="original mRoPE"):
        poses = prepare_rotary_cape_poses(
            [None if missing == "sample" else bad, good],
            vision_counts=[2, 2],
            num_views=[3, 3, 3, 3],
            lidar_counts=[2, 2],
        )  # list[[4,4,4]]
    und, gen = build_av_cape_payload(
        poses,
        [_items(), _items()],
        [[2, 3, 1]] * 2,
        [[0, 1, 2]] * 2,
        und_len=12,
        gen_len=56,
        device=matrices.device,
    )  # [12,57], [56,57]
    # Q/K entering this function already have ordinary mRoPE. Every token of the
    # unposed sample must be unchanged, including controls, LiDAR and captions.
    payload = torch.cat([und[:6], gen[:28]])  # [34,57]
    q = torch.randn(34, 2, 128, dtype=dtype, requires_grad=True)  # [N,H,D]
    out = _rotary_cape_transform(q, payload, 31, 55)  # [N,H,D]
    torch.testing.assert_close(out, q, atol=0, rtol=0)
    grad = torch.autograd.grad(out.sum(), q)[0]  # [N,H,D]
    torch.testing.assert_close(grad, torch.ones_like(q), atol=0, rtol=0)
    expected_und, expected_gen = build_av_cape_payload(
        [matrices],
        [_items()],
        [[2, 3, 1]],
        [[0, 1, 2]],
        und_len=6,
        gen_len=28,
        device=matrices.device,
    )  # [6,57], [28,57]
    torch.testing.assert_close(und[6:], expected_und, atol=0, rtol=0)
    torch.testing.assert_close(gen[28:], expected_gen, atol=0, rtol=0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("has_lidar", [False, True])
def test_front_radar_payload_uses_its_own_pose_after_the_optional_lidar(has_lidar: bool) -> None:
    poses = _poses(torch.device("cpu"))[: 3 if has_lidar else 2]  # [V+has_lidar+has_radar,4,4]
    sensors = [
        SensorMaskItem(
            token_shape=(1, 2, 3),
            condition_mask=torch.zeros(1, dtype=torch.bool),  # [T]
            num_views=1,
            view_offset=offset,
            is_control=control,
            seconds_per_frame=0.05,
            caption_access="camera" if offset == 0 else "all_captions",
            is_radar=radar,
        )
        # Mask IDs follow the batch-wide camera maximum (5), independently of this sample's one camera.
        for offset, radar in [(0, False), *([(5, False)] if has_lidar else []), (6, True)]
        for control in (True, False)
    ]
    und, gen = build_av_cape_payload(
        [poses], [sensors], [[2]], [[0]], und_len=2, gen_len=12 * len(poses), device=poses.device
    )  # [UND,57], [GEN,57]
    expected = rotary_cape_payload(poses, translation_rope_inv_freq(8, 10, 1000, poses.device))  # [N_sensor,57]
    torch.testing.assert_close(und, expected[:1].expand(2, -1))
    torch.testing.assert_close(gen, expected.repeat_interleave(12, dim=0))
    # Every polar-grid cell shares the radar extrinsics; CaPE does not convert bins to XYZ.
    torch.testing.assert_close(gen[-12:], expected[-1:].expand(12, -1))


@pytest.mark.L0
@pytest.mark.CPU
def test_multiple_radar_cape_rows_follow_item_order_not_global_embedding_slot() -> None:
    poses = torch.eye(4).repeat(5, 1, 1)  # [2 cameras+3 radars,4,4]
    poses[:, 0, 3] = torch.arange(5, dtype=torch.float32)  # [5]
    sensors = [
        SensorMaskItem(
            token_shape=(2, 1, 1),
            condition_mask=torch.zeros(2, dtype=torch.bool),
            num_views=2,
            view_offset=0,
            is_control=False,
            seconds_per_frame=0.1,
            caption_access="camera",
        )
    ]  # condition: [2]
    sensors += [
        SensorMaskItem(
            token_shape=(1, 1, 1),
            condition_mask=torch.zeros(1, dtype=torch.bool),
            num_views=1,
            view_offset=2 + slot,
            is_control=control,
            seconds_per_frame=0.05,
            is_radar=True,
            caption_access="no_captions",
        )
        for slot in (6, 0, 3)
        for control in (True, False)
    ]  # condition: [1]
    _, gen = build_av_cape_payload(
        [poses], [sensors], [[1, 1]], [[0, 1]], und_len=2, gen_len=8, device=poses.device
    )  # [8,57]
    expected = rotary_cape_payload(poses, translation_rope_inv_freq(8, 10, 1000, poses.device))  # [5,57]
    torch.testing.assert_close(gen[:2], expected[:2])
    torch.testing.assert_close(gen[2:], expected[2:].repeat_interleave(2, dim=0))
