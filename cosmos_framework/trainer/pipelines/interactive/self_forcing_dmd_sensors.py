# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Self-forcing on packed Auto V2 sensor items, including timed surround radar."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist

from cosmos_framework.contracts.representation import PackedSequencePort
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.model.mot.causal.network import build_interactive_multiview_mask_items
from cosmos_framework.trainer.pipelines.interactive.multiview_ar import (
    _build_replay_branch,
    _conditioned_target,
)

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.interactive.self_forcing_dmd_joint import (
        JointRollout,
        JointSelfForcingDMDExecutor,
    )

Item = tuple[str, int]
Values = dict[Item, torch.Tensor]
Metrics = dict[str, torch.Tensor]
Closure = Callable[[], tuple[Metrics, torch.Tensor]]


@dataclass
class DenoiseFrame:
    step: int
    sigma: float
    noise: Values  # [1,C,T_chunk,H,W] per item, detached


def _sensor_steps(
    pack: PackedSequence, data: GenerationDataClean, frames_per_chunk: int
) -> tuple[dict[Item, torch.Tensor], list[int]]:
    """Match the causal Flex clock, preserving camera-major order and measured radar times."""
    samples = build_interactive_multiview_mask_items(cast(PackedSequencePort, pack))
    if len(samples) != 1 or not samples[0] or frames_per_chunk < 1:
        raise ValueError("Sensor self-forcing needs one multiview sample and a positive chunk size.")
    items = samples[0]
    period = items[0].seconds_per_frame * frames_per_chunk
    keys = [(m, i) for m in ("vision", "lidar", "radar") for i in range(len(getattr(data, f"x0_tokens_{m}") or []))]
    steps: dict[Item, torch.Tensor] = {}
    for key, item in zip(keys, items, strict=True):
        m, i = key
        value = getattr(data, f"x0_tokens_{m}")[i]
        if value.ndim != 5 or value.shape[0] != 1 or value.shape[2] != item.condition_mask.numel():
            raise ValueError(f"Sensor time axis mismatch for {key} with shape {value.shape}")
        if item.is_control:
            continue
        # A sensor supplied as a condition can have no generated frames. Preserve the
        # entire item in the pack to keep physical camera IDs and radar slots intact.
        times = item.frame_timestamps
        if times is None:
            times = torch.arange(item.token_shape[0] // item.num_views, dtype=torch.float32) * item.seconds_per_frame
        clock = torch.ceil(times.float() / period - 1e-5).long().repeat(item.num_views)
        active = ~item.condition_mask.flatten().bool().to(clock.device)
        steps[key] = torch.where(active, clock, torch.iinfo(torch.long).max).to(value.device)
    # CP peers share a sample but FSDP replicas can have different active streams.
    # Every replica executes the same ordered forwards and backward closures, even
    # for a chunk with no local targets. Never replace a replica's conditioning.
    if not steps:
        raise ValueError("Missing sensor targets")
    all_steps = torch.cat(list(steps.values()))
    active_steps = all_steps[all_steps != torch.iinfo(torch.long).max]
    if not active_steps.numel():
        raise ValueError("At least one sensor frame must be generated")
    bounds = torch.stack((-active_steps.min(), active_steps.max()))
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX)
    first, last = bounds.tolist()
    return steps, list(range(-first, last + 1))


class SensorReplay:
    """Use full two-pass causal replay for V2 geometry, with only generated past in clean memory."""

    def __init__(
        self,
        executor: JointSelfForcingDMDExecutor,
        rollout: JointRollout,
        plans: list[SequencePlan],
        text: list[list[int]],
    ) -> None:
        self.host = executor
        self.rollout = rollout
        self.plans = plans
        self.text = text
        self.modalities = executor._joint_modalities(rollout.data)
        self.steps, self.clock = _sensor_steps(
            rollout.packed, rollout.data, executor.pipeline.config.teacher_forcing_frames_per_chunk
        )
        self.generated: Values = {}
        for m in self.modalities:
            values = getattr(rollout.data, f"x0_tokens_{m}")
            masks = getattr(rollout.packed, m).condition_mask
            clean = [
                _conditioned_target(x.detach(), mask).to(**executor.tensor_kwargs_fp32)
                for x, mask in zip(values, masks, strict=True)
            ]
            setattr(rollout.data, f"x0_tokens_{m}", clean)
            getattr(rollout.packed, m).tokens = clean
            for i, value in enumerate(clean):
                if (m, i) in self.steps:
                    self.generated[m, i] = value
        self.indexes = {step: {k: torch.where(s == step)[0] for k, s in self.steps.items()} for step in self.clock}
        self.frames: list[DenoiseFrame] = []

    def _history(self, step: int) -> GenerationDataClean:
        """Reconstruct the detached clean pass for rollout or backward, excluding current and future targets."""
        result = replace(self.rollout.data)
        for m in self.modalities:
            values = list(getattr(result, f"x0_tokens_{m}"))
            for i, x in enumerate(values):
                if (m, i) in self.steps:
                    times = self.steps[m, i]
                    discard = (times >= step) & (times != torch.iinfo(torch.long).max)
                    values[i] = x.masked_fill(discard.view(1, 1, -1, 1, 1), 0.0)
            setattr(result, f"x0_tokens_{m}", values)
        return result

    def _forward(
        self, clean: GenerationDataClean, pack: PackedSequence, memory: Any, frame: DenoiseFrame
    ) -> dict[str, Any]:
        pipeline = self.host.pipeline
        inputs = {m: list(getattr(clean, f"x0_tokens_{m}")) for m in self.modalities}
        for (m, i), x in frame.noise.items():
            inputs[m][i] = inputs[m][i].index_copy(2, self.indexes[frame.step][m, i], x)
        pipeline._update_inference_pack_template(
            packed_sequence=pack,
            noise_x_vision=inputs["vision"],
            noise_x_lidar=inputs.get("lidar"),
            noise_x_radar=inputs.get("radar"),
            noise_x_action=None,
            noise_x_sound=None,
            timestep=torch.full(
                (1, 1), frame.sigma * pipeline.config.rectified_flow_inference_config.num_train_timesteps
            ),
        )
        return pipeline.denoise(net=pipeline.net, data_batch_packed=pack, memory=memory)

    def _noise(self, step: int) -> Values:
        noise = {k: torch.randn_like(self.generated[k].index_select(2, idx)) for k, idx in self.indexes[step].items()}
        self.host._broadcast_joint_noise({str(k): x for k, x in noise.items()})
        return noise

    def _endpoints(self, frame: DenoiseFrame, output: dict[str, Any]) -> Values:
        return {
            (m, i): x - frame.sigma * output[f"preds_{m}"][i].index_select(2, self.indexes[frame.step][m, i]).float()
            for (m, i), x in frame.noise.items()
        }

    @torch.no_grad()
    def generate(self, iteration: int, student: bool) -> None:
        config = self.host.pipeline.config
        if config.fixed_step_sampler_config.sample_type not in ("sde", "ode"):
            raise ValueError("Expected SDE or ODE self-forcing")
        # The V2 recipe uses one exit depth across the common sensor clock.
        counts = self.host._self_forcing_step_counts_for_iteration(1, iteration)
        schedule = self.host._self_forcing_timestep_schedule_for_frame(0, 1, counts)
        if schedule[0] != 1.0 or schedule[-1] != 0.0 or any(a <= b for a, b in zip(schedule, schedule[1:])):
            raise ValueError("Invalid V2 denoising schedule")
        for step in self.clock:
            clean = self._history(step)
            pack, memory = _build_replay_branch(self.host.pipeline, self.plans, clean, self.text)
            noise = self._noise(step)
            for sigma, after in zip(schedule, schedule[1:]):
                frame = DenoiseFrame(step, sigma, noise)
                endpoint = self._endpoints(frame, self._forward(clean, pack, memory, frame))
                if after:
                    if config.fixed_step_sampler_config.sample_type == "ode":
                        noise = {k: y + (after / sigma) * (noise[k] - y) for k, y in endpoint.items()}
                    else:
                        fresh = self._noise(step)
                        noise = {k: (1 - after) * y + after * fresh[k] for k, y in endpoint.items()}
                else:
                    if student:
                        self.frames.append(frame)
                    for k, y in endpoint.items():
                        self.generated[k].index_copy_(2, self.indexes[step][k], y)
            del pack, memory
        if not torch.stack([torch.isfinite(x).all() for x in self.generated.values()]).all():
            raise FloatingPointError("Nonfinite V2 rollout")

    def _metrics(
        self, numerators: Values, output: dict[str, Any], phase: str, scoring_sigma: torch.Tensor | None
    ) -> tuple[Metrics, torch.Tensor]:
        """Normalize by generated elements across all items of each stream, including all radar heads."""
        student = phase == "generator"
        scale = self.host.pipeline.config.loss_scale_sid if student else self.host.pipeline.config.loss_scale_fake_score
        total = torch.zeros((), **self.host.tensor_kwargs_fp32)
        metrics: Metrics = {}
        for modality in self.host.pipeline.config.joint_sensor_modalities:
            keys = [k for k in self.steps if k[0] == modality]
            # A fully conditioned stream still has target keys, but the decoder
            # can put its only FSDP projection dependency on a skipped control.
            loss = 0.0 * self.host._sum_optional_preds(output, f"preds_{modality}", total)
            if keys:
                count = torch.zeros_like(total)
                for key in keys:
                    x = self.generated[key]
                    count += (
                        (self.steps[key] != torch.iinfo(torch.long).max).sum() * x.shape[1] * x.shape[3] * x.shape[4]
                    )
                loss = loss + torch.stack([numerators[k] for k in keys]).sum() / count.clamp(min=1)
            total = total + scale * self.host._joint_sensor_weight(modality) * loss
            metrics[f"joint_{phase}_loss_{modality}"] = loss.detach()
            metrics[f"flow_matching_loss_{modality}_per_instance"] = loss.detach().reshape(1)
        metrics["vsd_loss" if student else "loss_fake_score"] = total.detach()
        metrics[f"total_{phase}_loss"] = metrics[f"dmd_loss_{phase}"] = metrics["dmd_loss"] = total.detach()
        if scoring_sigma is not None:
            metrics["sigma"] = scoring_sigma.detach()
            if student:
                metrics["teacher_guidance"] = total.new_tensor(self.host.pipeline.config.teacher_guidance)
        return metrics, total

    def critic(self, resolutions: list[str]) -> tuple[Metrics, torch.Tensor]:
        with torch.no_grad():
            noised, time, sigma = self.host._joint_scoring_inputs(self.rollout, resolutions)
        output = self.host._joint_score(self.rollout, noised, time, self.plans, self.text, "fake_score")
        numerators: Values = {}
        for (m, i), steps in self.steps.items():
            error = output[f"preds_{m}"][i].float() - getattr(noised, f"vt_target_{m}")[i].float()
            valid = (steps != torch.iinfo(torch.long).max).view(1, 1, -1, 1, 1)
            numerators[m, i] = (error.square() * valid).sum()
        return self._metrics(numerators, output, "critic", sigma)

    @torch.no_grad()
    def targets(self, negative: list[list[int]] | None, resolutions: list[str]) -> tuple[Values, torch.Tensor]:
        guidance = self.host.pipeline.config.teacher_guidance
        if guidance > 1 and negative is None:
            raise ValueError("Sensor teacher guidance needs the CP owner's negative captions")
        noised, time, sigma = self.host._joint_scoring_inputs(self.rollout, resolutions)
        score = self.host._joint_score
        fake = score(self.rollout, noised, time, self.plans, self.text, "fake_score")
        teacher = score(self.rollout, noised, time, self.plans, self.text, "teacher")
        uncond = (
            score(self.rollout, noised, time, self.plans, negative, "teacher")
            if negative is not None and guidance > 1
            else None
        )
        targets: Values = {}
        for (m, i), generated in self.generated.items():
            velocity = teacher[f"preds_{m}"][i].float()
            if uncond is not None:
                velocity = velocity + (guidance - 1) * (velocity - uncond[f"preds_{m}"][i].float())
            noisy = getattr(noised, f"xt_tokens_{m}")[i].float()
            clock = getattr(noised, f"sigmas_{m}")[i].to(noisy)
            ref = noisy - clock * velocity
            estimate = noisy - clock * fake[f"preds_{m}"][i].float()
            mask = (self.steps[m, i] != torch.iinfo(torch.long).max).reshape(-1, 1, 1)
            targets[m, i] = self.host._make_vsd_pseudo_target([generated], [ref], [estimate], [mask])[0]
        return targets, sigma

    def replay(self, frame: DenoiseFrame, targets: Values, sigma: torch.Tensor | None) -> tuple[Metrics, torch.Tensor]:
        with torch.no_grad():
            clean = self._history(frame.step)
            pack, memory = _build_replay_branch(self.host.pipeline, self.plans, clean, self.text)
        output = self._forward(clean, pack, memory, frame)
        numerators = {
            k: 0.5 * (y - targets[k].index_select(2, self.indexes[frame.step][k])).square().sum()
            for k, y in self._endpoints(frame, output).items()
        }
        return self._metrics(numerators, output, "generator", sigma)

    def closures(
        self, student: bool, resolutions: list[str], negative: list[list[int]] | None
    ) -> Iterator[tuple[str, Closure, bool]]:
        if not student:
            yield "joint_sf_dmd_critic", lambda: self.critic(resolutions), True
            return
        targets, sigma = self.targets(negative, resolutions)
        for index, frame in enumerate(self.frames):
            yield (
                f"joint_sf_dmd_chunk_{frame.step}",
                lambda frame=frame, index=index: self.replay(frame, targets, sigma if index == 0 else None),
                index == len(self.frames) - 1,
            )
