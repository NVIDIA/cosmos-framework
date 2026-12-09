# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Complete stateless original raw-batch sampling and noise regressions."""

from datetime import timedelta
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, Callable, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.sampling.velocity_postprocess import VelocityPostprocess
from cosmos_framework.runtime.device import arch_invariant_rand
from cosmos_framework.trainer.pipelines.mot.executor import (
    MoTPipelineExecutor,
    _any_dp_shard_rank_needs_guidance_path,
)
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline


@pytest.mark.L0
@pytest.mark.CPU
def test_group_eligibility_is_unchanged_without_process_group() -> None:
    from cosmos_framework.trainer.pipelines.mot.executor import _all_group_ranks_allow

    assert _all_group_ranks_allow(True, None, None) is True
    assert _all_group_ranks_allow(False, None, None) is False


@pytest.mark.L0
@pytest.mark.CPU
def test_any_process_group_rank_can_veto_eligibility(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.trainer.pipelines.mot.executor import _all_group_ranks_allow

    expected_group = MagicMock(spec=torch.distributed.ProcessGroup)

    def peer_vetoes(eligible: torch.Tensor, *, op: Any, group: Any) -> None:
        assert op == torch.distributed.ReduceOp.MIN
        assert group is expected_group
        eligible.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", peer_vetoes)

    assert _all_group_ranks_allow(True, expected_group, "cpu") is False


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("local_needs_guidance", [False, True])
@pytest.mark.parametrize("peer_needs_guidance", [False, True])
def test_any_dp_shard_rank_can_require_guidance_path(
    monkeypatch: pytest.MonkeyPatch, local_needs_guidance: bool, peer_needs_guidance: bool
) -> None:
    expected_group = MagicMock(spec=torch.distributed.ProcessGroup)

    def gather_schedules(
        gathered: list[torch.Tensor], schedule: torch.Tensor, *, group: Any
    ) -> None:  # gathered: list[[2]], schedule: [2]
        assert group is expected_group
        assert schedule.tolist() == [int(local_needs_guidance), 0]
        gathered[0].copy_(schedule)  # [2]
        gathered[1].copy_(schedule)  # [2]
        # The peer can need text CFG without an extra control forward.
        gathered[1][0] = int(peer_needs_guidance)  # []

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "all_gather", gather_schedules)

    assert _any_dp_shard_rank_needs_guidance_path(local_needs_guidance, expected_group, "cpu") is (
        local_needs_guidance or peer_needs_guidance
    )


def _run_guidance_schedule_rank(rank: int, rendezvous: str, extra_forwards: tuple[int, int]) -> None:
    """Check real shard collectives before standing in for the model's weight gathers."""
    torch.distributed.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=15)
    )
    try:
        forward_calls = 0

        def run_step() -> None:
            nonlocal forward_calls
            needs_guidance = _any_dp_shard_rank_needs_guidance_path(
                rank == 1 or extra_forwards[rank] > 0,
                torch.distributed.group.WORLD,
                "cpu",
                num_postprocess_forwards=extra_forwards[rank],
            )
            assert needs_guidance
            for _ in range(2 + extra_forwards[rank]):
                gathered = [torch.zeros(1) for _ in range(2)]  # list[[1]]
                rank_tensor = torch.tensor([float(rank)])  # [1]
                torch.distributed.all_gather(gathered, rank_tensor)  # list[[1]]
                forward_calls += 1

        if extra_forwards[0] != extra_forwards[1]:
            with pytest.raises(ValueError, match="different control-guidance branch schedules") as exc_info:
                run_step()
            assert str(list(extra_forwards)) in str(exc_info.value)
            assert forward_calls == 0
        else:
            run_step()
            assert forward_calls == 2 + extra_forwards[rank]
        # Both ranks must finish the check, including when both raise an error.
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="CPU distributed test requires Gloo")
@pytest.mark.parametrize("extra_forwards", [(0, 0), (1, 1), (0, 1)])
def test_control_guidance_schedule_checked_before_forward(tmp_path: Path, extra_forwards: tuple[int, int]) -> None:
    """Matching schedules run normally; mismatches fail on every rank before any forward."""
    torch.multiprocessing.spawn(
        _run_guidance_schedule_rank,
        args=(f"file://{tmp_path / 'rendezvous'}", extra_forwards),
        nprocs=2,
        join=True,
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("guidance", [1.0, 2.0])
@pytest.mark.parametrize("mode", ["sequential", "batched", "transfer"])
@pytest.mark.parametrize("padding_steps", [0, 2])
@pytest.mark.parametrize("vision_layout", ["single", "transfer"])
@pytest.mark.parametrize("condition_frames", [[0], [0, 1, 2]])
def test_sampler_registers_executed_branches_and_explicit_steps(
    guidance: float,
    mode: str,
    padding_steps: int,
    vision_layout: str,
    condition_frames: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real sampler orchestration through text/control interval boundaries."""
    latent = torch.zeros(1, 1, 3, 1, 1)  # [1,C,T,H,W]
    vision = [latent] if vision_layout == "single" else [latent + view for view in range(3)]
    noise = [torch.cat([view.flatten() for view in vision])]  # list[[D]]
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=vision,
        num_vision_items_per_sample=None if vision_layout == "single" else [3],
    )
    plans = [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=condition_frames,
        )
    ]
    cond_tokens, uncond_tokens = [[1]], [[0]]
    actual_pathways: list[str] = []
    cache = MagicMock()
    precision = MagicMock()
    timesteps = (0.9, 0.75, 0.5, 0.25, 0.1, 0.5)
    parallel_dims = None
    if padding_steps:
        # A peer needs text CFG throughout and has more sampler steps than this rank.
        shard_mesh = MagicMock()
        shard_mesh.size.return_value = 2
        parallel_dims = SimpleNamespace(cp_enabled=False, cfgp_enabled=False, dp_shard_mesh=shard_mesh)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

        def align_with_peer(value: torch.Tensor, **kwargs: Any) -> None:  # value: [1]
            del kwargs
            if value.dtype == torch.int32 and value.item() == len(timesteps):
                value.fill_(len(timesteps) + padding_steps)  # [1]

        def gather_schedules(
            gathered: list[torch.Tensor], schedule: torch.Tensor, **kwargs: Any
        ) -> None:  # gathered: list[[2]], schedule: [2]
            del kwargs
            gathered[0].copy_(schedule)  # [2]
            gathered[1].copy_(schedule)  # [2]
            gathered[1][0] = 1  # [] — the peer always needs text guidance.

        monkeypatch.setattr(torch.distributed, "all_reduce", align_with_peer)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
        monkeypatch.setattr(torch.distributed, "all_gather", gather_schedules)

    def get_velocity(**kwargs: Any) -> list[torch.Tensor]:  # returns list[[D]]
        tokens = kwargs["text_tokens"]
        actual_pathways.append("batched_cfg" if len(tokens) == 2 else "cond" if tokens == cond_tokens else "uncond")
        return [torch.full_like(noise[0], 10.0 if token == [1] else 2.0) for token in tokens]  # list[[D]]

    def cfg_branches(timestep: torch.Tensor) -> tuple[str, ...]:  # timestep: [B,1]
        return ("cond_no_control",) if 0.2 < timestep[0].item() < 0.6 else ()

    def apply_control(
        velocity: list[torch.Tensor],  # list[[D]]
        noise_x: list[torch.Tensor],  # list[[D]]
        timestep: torch.Tensor,  # [B,1]
        text_scale: float,
    ) -> list[torch.Tensor]:  # list[[D]]
        del noise_x
        if cfg_branches(timestep):
            actual_pathways.append("cond_no_control")
            return [value + 3.0 / text_scale for value in velocity]  # list[[D]]
        return velocity

    def sample(
        velocity_fn: Callable[[list[torch.Tensor], torch.Tensor], list[torch.Tensor]],
        initial_noise: list[torch.Tensor],  # list[[D]]
        *,
        step_callback: Callable[[int, int], None] | None = None,
        **kwargs: Any,
    ) -> list[torch.Tensor]:  # list[[D]]
        step_count = kwargs["num_steps"]
        for step, value in enumerate(timesteps[:step_count]):
            actual_pathways.clear()
            registered_steps = cache.begin_step.call_count
            if step_callback is not None:
                step_callback(step, step_count)
            prediction = velocity_fn(initial_noise, torch.tensor([[value]]))  # list[[D]]
            text_active = guidance != 1.0 and 0.4 < value < 0.8
            control_active = mode == "transfer" and 0.2 < value < 0.6
            expected = ["cond"]
            if control_active:
                expected.append("cond_no_control")
            if text_active or padding_steps:
                expected.append("uncond")
            if mode == "batched" and (text_active or padding_steps):
                expected = ["batched_cfg"]
            assert actual_pathways == expected
            if step_callback is not None:
                cache.begin_step.assert_called_with(step, tuple(expected))
                assert cache.begin_step.call_count == registered_steps + 1
            else:
                # Padding still runs the aligned branches, but never registers cache steps.
                assert cache.begin_step.call_count == registered_steps
            expected_velocity = (18.0 if text_active else 10.0) + (3.0 if control_active else 0.0)
            torch.testing.assert_close(prediction[0], torch.full_like(noise[0], expected_velocity))
        return initial_noise

    model = cast(
        Any,
        SimpleNamespace(
            parallel_dims=parallel_dims,
            tensor_kwargs={"device": "cpu"},
            config=SimpleNamespace(
                rectified_flow_inference_config=SimpleNamespace(scheduler_type="unipc"),
                rectified_flow_training_config=SimpleNamespace(independent_action_schedule=False),
                sound_gen=False,
            ),
            net=SimpleNamespace(_mixed_precision_runtime=precision),
            _diffusion_cache=cache,
            _maybe_apply_prompt_upsampling=MagicMock(side_effect=lambda batch, **kwargs: batch),
            _prepare_inference_data=MagicMock(
                return_value=(plans, clean, cond_tokens, uncond_tokens, noise, None, None, False)
            ),
            _duplicate_gen_data_clean=MagicMock(return_value=clean),
            _can_reuse_inference_pack_templates=MagicMock(return_value=False),
            _can_reuse_inference_text_kv=MagicMock(return_value=False),
            _get_velocity=get_velocity,
        ),
    )
    model.pipeline = model
    monkeypatch.setattr(
        "cosmos_framework.trainer.pipelines.mot.executor._maybe_apply_prompt_upsampling",
        lambda pipeline, *args, **kwargs: pipeline._maybe_apply_prompt_upsampling(*args, **kwargs),
    )
    model._run_classifier_free_guidance = MethodType(MoTPipelineExecutor._run_classifier_free_guidance, model)
    model._action_inference_schedule = MethodType(MoTPipelineExecutor._action_inference_schedule, model)
    hook = VelocityPostprocess(apply=apply_control, cfg_branches=cfg_branches)
    result = MoTPipelineExecutor.generate_samples_from_batch(
        model,
        {},
        sampler=sample,
        seed=[0],
        num_steps=len(timesteps),
        guidance=guidance,
        guidance_interval=[0.4, 0.8],
        use_batched_cfg=mode == "batched",
        velocity_postprocess_builder=(lambda **kwargs: hook) if mode == "transfer" else None,
    )
    expected_vision = vision if vision_layout == "single" else vision[-1:]
    if vision_layout != "single" and len(condition_frames) == 3:
        expected_vision = []
    assert len(result["vision"]) == len(expected_vision)
    for actual, expected in zip(result["vision"], expected_vision, strict=True):
        torch.testing.assert_close(actual, expected)
    assert cache.begin_step.call_count == len(timesteps)
    assert [call.args for call in precision.set_step.call_args_list] == [
        (step, len(timesteps)) for step in range(len(timesteps))
    ]
    precision.reset.assert_called_once()
    assert precision.set_base_precision.call_count == int(padding_steps > 0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("cp_enabled", "cfgp_enabled", "dp_shard_enabled", "expected"),
    [
        (False, False, False, True),
        (False, True, False, True),
        (True, False, False, False),
        (False, False, True, True),
        (False, True, True, True),
    ],
)
def test_text_kv_reuse_parallelism_eligibility(
    cp_enabled: bool,
    cfgp_enabled: bool,
    dp_shard_enabled: bool,
    expected: bool,
) -> None:
    from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

    model = SimpleNamespace(
        parallel_dims=SimpleNamespace(
            cp_enabled=cp_enabled,
            cfgp_enabled=cfgp_enabled,
            dp_shard_enabled=dp_shard_enabled,
        ),
        config=SimpleNamespace(
            joint_attn_implementation="two_way",
            video_temporal_causal=False,
            sound_gen=False,
        ),
    )
    model.pipeline = model
    generation_data = SimpleNamespace(batch_size=1, num_vision_items_per_sample=None)

    assert (
        MoTPipelineExecutor._can_reuse_inference_text_kv(
            model,
            [SimpleNamespace(has_sound=False)],
            generation_data,
            reuse_pack_templates=True,
            has_velocity_postprocess=False,
        )
        is expected
    )


def _inference_noise_fixture(
    seeds: list[int],
    vision_counts: list[int] | None,
    lidar_counts: list[int],
    prefix: int = 0,
    has_negative_prompt: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Exercise actual inference noising; replace only encoding, text and packing."""
    counts = vision_counts if vision_counts is not None else [1] * len(seeds)
    shapes = {"vision": (4, 12, 8, 8), "lidar": (8, 9, 4, 8)}
    items: dict[str, list[torch.Tensor]] = {"vision": [], "lidar": []}
    masks: dict[str, list[torch.Tensor]] = {"vision": [], "lidar": []}
    for modality, modality_counts in (("vision", counts), ("lidar", lidar_counts)):
        for count in modality_counts:
            for item_idx in range(count):
                items[modality].append(torch.full(shapes[modality], 2.5 + item_idx))  # [C,T,H,W]
                mask = torch.zeros(shapes[modality][1], 1, 1)  # [T,1,1]
                mask[: prefix if item_idx == count - 1 else mask.shape[0]] = 1.0  # [T_condition,1,1]
                masks[modality].append(mask)
    clean = GenerationDataClean(
        batch_size=len(seeds),
        is_image_batch=False,
        x0_tokens_vision=items["vision"],
        x0_tokens_lidar=items["lidar"] or None,
        num_vision_items_per_sample=vision_counts,
        num_lidar_items_per_sample=lidar_counts,
        num_views_per_vision_item=[1] * sum(counts),
    )
    plans = [
        SequencePlan(has_text=True, has_vision=nv > 0, has_lidar=nl > 0)
        for nv, nl in zip(counts, lidar_counts, strict=True)
    ]
    packed = SimpleNamespace(
        vision=SimpleNamespace(condition_mask=masks["vision"]) if items["vision"] else None,
        lidar=SimpleNamespace(condition_mask=masks["lidar"]) if items["lidar"] else None,
    )
    model = cast(
        Any,
        SimpleNamespace(
            input_video_key="video",
            input_image_key="images",
            input_caption_key="ai_caption",
            config=SimpleNamespace(action_gen=False, sound_gen=False),
            tensor_kwargs_fp32={"dtype": torch.float32, "device": "cpu"},
            get_data_and_condition=MagicMock(return_value=clean),
            _release_inference_raw_vision=MagicMock(),
            _apply_inference_caption_plan=MagicMock(),
            _get_inference_text_tokens=MagicMock(return_value=([[1]] * len(seeds), [[2]] * len(seeds))),
            pack_input_sequence=MagicMock(return_value=packed),
            _derive_include_end_of_generation_token=MagicMock(return_value=False),
        ),
    )
    model.pipeline = model
    model.prepare_sampling_batch = MethodType(MoTPipeline.prepare_sampling_batch, model)
    (
        _sequence_plans,
        _gen_data_clean,
        _cond_text_tokens,
        _uncond_text_tokens,
        initial_noise,  # list of [N_sample]
        condition_reference,  # list of [N_sample]
        condition_mask,  # list of [N_sample]
        _has_noisy_actions,
    ) = MoTPipelineExecutor._prepare_inference_data(
        model,
        {"sequence_plan": plans, "ai_caption": ["street"] * len(seeds)},
        seeds,
        has_negative_prompt=has_negative_prompt,
    )
    return initial_noise, condition_reference, condition_mask


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("prefix", [0, 1])
def test_joint_lidar_inference_noise_is_independent_and_preserves_rgb_and_conditions(prefix: int) -> None:
    noise, references, masks = _inference_noise_fixture([0, 42], [2, 2], [2, 2], prefix)
    nr, nl = 4 * 12 * 8 * 8, 8 * 9 * 4 * 8
    assert not torch.equal(noise[0][-nl:], noise[1][-nl:])
    for seed, state, reference, mask in zip([0, 42], noise, references, masks, strict=True):
        rgb = state[nr : 2 * nr]  # [N_rgb]
        lidar = state[2 * nr + nl :]  # [N_lidar]
        expected_rgb = arch_invariant_rand((4, 12, 8, 8), torch.float32, "cpu", seed).flatten()  # [N_rgb]
        rgb_mask = mask[nr : 2 * nr]  # [N_rgb]
        assert torch.equal(rgb[rgb_mask == 0], expected_rgb[rgb_mask == 0])
        both_generated = (rgb_mask[:nl] == 0) & (mask[2 * nr + nl :] == 0)  # [N_lidar]
        paired = torch.stack((rgb[:nl][both_generated], lidar[both_generated]))  # [2,N_generated]
        assert not torch.equal(paired[0], paired[1])
        assert abs(torch.corrcoef(paired)[0, 1].item()) < 0.1
        assert torch.equal(state[mask == 1], reference[mask == 1])


@pytest.mark.L0
@pytest.mark.CPU
def test_joint_lidar_inference_noise_is_repeatable_across_batching_and_cfg() -> None:
    noise, references, masks = _inference_noise_fixture([17, 42, 9], [2, 0, 1], [2, 2, 0], prefix=1)
    # Process-global RNG consumption and CFG text preparation must not change sampler state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12345)
        np_state = np.random.get_state()
        try:
            np.random.seed(54321)
            for idx, (seed, nv, nl) in enumerate(zip([17, 42, 9], [2, 0, 1], [2, 2, 0], strict=True)):
                alone, alone_references, alone_masks = _inference_noise_fixture(
                    [seed], [nv], [nl], prefix=1, has_negative_prompt=True
                )
                assert torch.equal(noise[idx], alone[0])
                assert torch.equal(references[idx], alone_references[0])
                assert torch.equal(masks[idx], alone_masks[0])
        finally:
            np.random.set_state(np_state)
    reordered, _, _ = _inference_noise_fixture([9, 17, 42], [1, 2, 0], [0, 2, 2], prefix=1)
    assert all(torch.equal(left, right) for left, right in zip(reordered, [noise[2], noise[0], noise[1]], strict=True))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("vision_counts,lidar_counts", [(None, [0]), ([2], [0]), ([0], [2])])
def test_single_modality_inference_noise_keeps_legacy_seed(
    vision_counts: list[int] | None, lidar_counts: list[int]
) -> None:
    noise, _, masks = _inference_noise_fixture([2**32 - 1], vision_counts, lidar_counts)
    shape = (8, 9, 4, 8) if lidar_counts[0] else (4, 12, 8, 8)
    expected = arch_invariant_rand(shape, torch.float32, "cpu", 2**32 - 1).flatten()  # [N_target]
    target = noise[0][-expected.numel() :]  # [N_target]
    assert torch.equal(target, expected)
    assert torch.count_nonzero(masks[0][-expected.numel() :]) == 0
