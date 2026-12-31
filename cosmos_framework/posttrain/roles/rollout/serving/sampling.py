# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A service's sampling temperatures and the sampling contract of agent training: one temperature, processed logprobs
and optional replay over the candidates selected during rollout.

A service resolves its two temperatures once, when it starts (``service_temperatures``): ``training`` sessions sample
at ``proxy.sampling.temperature`` (``DEFAULT_TEMPERATURE`` when unset), ``evaluation`` sessions at
``proxy.evaluation_sampling.temperature`` (the training one when unset). The proxy sets the session's temperature on
every request, whatever the client names. A training service's training temperature is the run's only temperature:
the training engines record vLLM's processed logprobs (``TRAINING_LOGPROBS_MODE``), which without
top-k/top-p/min-p or penalties are exactly ``log_softmax(logits / temperature)``, and the trainer scores at the same
temperature (``SamplingContract``). Imported by the proxy, episode admission and the run configuration alike, so it
depends on nothing heavier than the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

# vLLM rewrites temperatures in (0, 0.01) to 0.01 and treats smaller ones as greedy.
VLLM_MIN_TEMPERATURE = 0.01
TRAINING_LOGPROBS_MODE = "processed_logprobs"
SESSION_PURPOSES = ("training", "evaluation")
# The training temperature of a service whose proxy.sampling names none.
DEFAULT_TEMPERATURE = 1.0
# proxy.sampling of a service that names none; it names no temperature, so its sessions sample at DEFAULT_TEMPERATURE.
DEFAULT_SAMPLING = {"top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}


def _temperature(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return float(value)


def service_temperatures(
    sampling: Mapping[str, Any], evaluation_sampling: Mapping[str, Any] | None
) -> tuple[float, float]:
    """The temperatures a service's ``training`` and ``evaluation`` sessions sample at: ``proxy.sampling.temperature``
    (``DEFAULT_TEMPERATURE`` when unset) and ``proxy.evaluation_sampling.temperature`` (the training one when unset).
    Refuses one that is not a finite number >= 0 (0 is greedy; a training run refuses it, ``SamplingContract``)."""
    training = _temperature("proxy.sampling.temperature", sampling.get("temperature", DEFAULT_TEMPERATURE))
    if evaluation_sampling is None or "temperature" not in evaluation_sampling:
        return training, training
    return training, _temperature("proxy.evaluation_sampling.temperature", evaluation_sampling["temperature"])


def bounded_top_k(sampling: Any) -> bool:
    """A positive training top_k selects replay, including when top_p is one."""
    k = sampling.get("top_k") if isinstance(sampling, Mapping) else None
    return type(k) is int and k > 0


@dataclass(frozen=True)
class SamplingContract:
    """The sampling a trainable generation must have used, at the run's temperature."""

    temperature: float
    top_p: float = 1.0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0

    @classmethod
    def from_service(cls, sampling: Any) -> SamplingContract:
        """The contract of a training service's ``proxy.sampling`` (``DEFAULT_SAMPLING`` when unset), at its training
        temperature as the service resolves it; refuses a temperature training cannot use and sampling no trainable
        generation could satisfy."""
        if sampling is None:
            sampling = DEFAULT_SAMPLING
        if not isinstance(sampling, Mapping):
            raise ValueError(f"proxy.sampling must be an object, got {sampling!r}")
        temperature, _ = service_temperatures(sampling, None)
        if temperature < VLLM_MIN_TEMPERATURE:
            raise ValueError(
                f"proxy.sampling.temperature must be a finite number >= {VLLM_MIN_TEMPERATURE} "
                f"(training does not sample greedily), got {temperature!r}"
            )
        contract = cls(temperature=temperature)
        if problems := contract.violations({**sampling, "temperature": temperature}):
            raise ValueError(f"proxy.sampling {problems} off the training contract (no truncation or penalty)")
        return contract

    @classmethod
    def from_agent_proxy(cls, proxy: Mapping[str, Any]) -> SamplingContract:
        sampling = proxy.get("sampling")
        enabled = proxy.get("sampling_support_replay", False)
        if type(enabled) is not bool:
            raise ValueError("sampling_support_replay must be boolean")
        if not enabled and not bounded_top_k(sampling):
            return cls.from_service(sampling)
        if not isinstance(sampling, Mapping):
            raise ValueError("supply explicit training sampling for replay")
        k, p = sampling.get("top_k"), sampling.get("top_p", 1.0)
        if type(k) is not int or k < 1 or type(p) not in (float, int) or not (0 < p <= 1):
            raise ValueError("sampling support replay requires positive top_k and top_p in (0,1]")
        base = cls.from_service({**sampling, "top_k": -1, "top_p": 1.0})
        if proxy.get("sampler_top_k", 0) not in (0, k + 1):
            raise ValueError("sampler head width must be top_k + 1 for replay")
        return ReplaySamplingContract(temperature=base.temperature, top_k=k, top_p=p)

    def violations(self, params: Mapping[str, Any]) -> list[str]:
        """The effective sampling fields that differ from the contract; vLLM omits fields at their default."""
        return self._violations(params, top_k=-1)

    def _violations(self, params: Mapping[str, Any], *, top_k: int) -> list[str]:
        expected = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repetition_penalty": self.repetition_penalty,
        }
        defaults = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0}
        found = [
            f"{key}={params.get(key, defaults.get(key, 0.0))!r}"
            for key, value in expected.items()
            if params.get(key, defaults.get(key, 0.0)) != value
        ]
        # top_k 0 and -1 both disable the filter.
        actual_k = params.get("top_k", -1)
        if actual_k != top_k and not (actual_k in (0, -1) and top_k in (0, -1)):
            found.append(f"top_k={actual_k!r}")
        return found


@dataclass(frozen=True)
class ReplaySamplingContract(SamplingContract):
    top_k: int = -1

    def violations(self, params: Mapping[str, Any]) -> list[str]:
        return self._violations(params, top_k=self.top_k)


@dataclass(frozen=True)
class SingleTurnSamplingContract(SamplingContract):
    """Compare raw-logprob traces with the sampler settings owned by the single-turn recipe."""

    top_k: int = -1

    def violations(self, params: Mapping[str, Any]) -> list[str]:
        return self._violations(params, top_k=self.top_k)

    @classmethod
    def from_recipe(cls, sampling: Mapping[str, Any]) -> SingleTurnSamplingContract:
        return cls(
            temperature=sampling["temperature"],
            top_p=sampling.get("top_p", 1.0),
            top_k=sampling.get("top_k", -1),
            min_p=sampling.get("min_p", 0.0),
            presence_penalty=sampling.get("presence_penalty", 0.0),
            frequency_penalty=sampling.get("frequency_penalty", 0.0),
            repetition_penalty=sampling.get("repetition_penalty", 1.0),
        )


__all__ = [
    "DEFAULT_SAMPLING",
    "DEFAULT_TEMPERATURE",
    "SESSION_PURPOSES",
    "TRAINING_LOGPROBS_MODE",
    "VLLM_MIN_TEMPERATURE",
    "SamplingContract",
    "SingleTurnSamplingContract",
    "service_temperatures",
]
