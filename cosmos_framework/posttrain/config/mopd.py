# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""MOPD configuration: multi-teacher on-policy distillation (arXiv 2606.30406) over GRPO's lifecycle.

``rl.distillation`` is the single owner of the teachers, the routing rule and the objective. The
teachers live in a plain mapping so OmegaConf can carry and override them
(``rl.distillation.teachers.<id>.name_or_path=...``); ``__post_init__`` normalizes it into frozen
:class:`TeacherSpec` records, so every reader sees validated values and none re-parses the mapping.
What each teacher must produce (realized-token logprobs, or a top-K support) follows from the
objective, so a teacher entry has no signal or width field of its own.

Inherited GRPO surrogate fields are compatibility sentinels only and are pinned by
:data:`FIXED_FIELDS`: MOPD forms no ratio, no clip, no GRPO advantage and no reference KL.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, ClassVar

from cosmos_framework.posttrain.config.rl import GRPOConfig

BACKENDS = ("vllm", "fsdp")
DEPLOYMENTS = ("managed", "external")
ROUTING_MODES = ("fixed", "metadata")
# What a teacher scores. ``strict``: the student's token ids under the same chat template, media included.
# ``recorded_text_tokens``: the recorded token ids of text-only Harbor rows, as recorded and never re-rendered,
# so the teacher's chat template may differ from the student's (vocabulary and special tokens may not).
STRICT, RECORDED_TEXT_TOKENS = "strict", "recorded_text_tokens"
TEACHER_INPUTS = (STRICT, RECORDED_TEXT_TOKENS)
SAMPLED_TOKEN_PG = "sampled_token_pg"
CORRECTED_TOPK = "corrected_topk"
OBJECTIVES = (SAMPLED_TOKEN_PG, CORRECTED_TOPK)
STUDENT_LOGPROB_SOURCES = ("trainer", "rollout")
DEFAULT_ADVANTAGE_CLIP = 5.0
DEFAULT_TOP_K = 64
SINGLE_TURN, HARBOR = "single_turn", "harbor"
EXPERIENCE_KINDS = (SINGLE_TURN, HARBOR)

# Engine knobs a managed vLLM teacher may set; the rest of `TeacherConfig` is fixed by MOPD
# (shared-vocabulary input, untempered processed logprobs, the objective's support width).
VLLM_TEACHER_KEYS = (
    "tensor_parallel_size",
    "gpu_memory_utilization",
    "max_model_len",
    "dtype",
    "enforce_eager",
    "moe_backend",
    "limit_mm_per_prompt",
    "max_attempts",
    "retry_backoff_s",
)
# What an external server needs from the run: where it is and what it declares it serves. No local
# weights, tokenizer or engine settings; only the teacher's own retry policy applies.
EXTERNAL_TEACHER_KEYS = ("base_url", "served_model_name", "declared_revision", "credential_path")
EXTERNAL_VLLM_KEYS = ("max_attempts", "retry_backoff_s")
# Keys a teacher entry may carry per backend: an FSDP teacher is a frozen copy of the student's model
# configuration pointed at the teacher's checkpoint, so it names only that checkpoint.
_TEACHER_KEYS = {
    "vllm": ("name_or_path", "deployment", "vllm", *EXTERNAL_TEACHER_KEYS),
    "fsdp": ("name_or_path",),
}

FIXED_FIELDS: dict[str, Any] = {
    "epsilon_low": 0.2,
    "epsilon_high": 0.2,
    "grpo_surrogate": "clipped",
    "lower_bound_ratio": 3.0,
    "unbiased_advantage": False,
    "advantage_std_correction": 0,  # The reward reporter accepts singleton groups.
    "kl_beta": 0.0,
    "kl_coeff_clamp": None,
    "mu_iterations": 1,
    "mini_batch_per_replica": 0,
    "temperature": 1.0,
    "use_rollout_logprobs_for_loss": False,
    "importance_sampling_level": "token",
    "min_filter_prefix_tokens": None,
    "logprob_dtype": "float32",
    "loss_type": "seq-mean-token-mean",
    "min_informative_groups": 0,
    "min_informative_groups_frac": None,
    "dynamic_sampling_on_budget_exhausted": "raise",
    "mask_truncated_completions": False,
    "routing_replay": "off",
    "max_weight_staleness": 0,
    "weight_sync_overlap": False,
    "weight_sync_r2r_broadcast": False,
}


@dataclass(frozen=True)
class TeacherSpec:
    """One validated teacher: its id, its artifact, and its engine settings."""

    teacher_id: str
    name_or_path: str
    deployment: str
    vllm: tuple[tuple[str, Any], ...] = ()
    base_url: str = ""
    served_model_name: str = ""
    declared_revision: str = ""
    credential_path: str = ""


@dataclass
class RoutingConfig:
    """Which teacher scores an episode. Exactly one teacher per episode; no silent fallback.

    ``fixed`` sends every episode to ``teacher`` (which may stay empty when only one teacher is
    declared). ``metadata`` reads ``key`` from the episode's source row (single-turn: one of
    ``rl.data.metadata_columns``; Harbor: a scalar of the task's task.toml ``[metadata]``) and looks the
    value up in ``mapping``.
    """

    mode: str = "fixed"
    key: str = ""
    mapping: dict[str, str] = field(default_factory=dict)
    teacher: str = ""
    on_missing: str = "error"


@dataclass(frozen=True)
class ResolvedObjective:
    """The objective's effective settings; knobs of the other objective are ``None``."""

    name: str
    student_logprob_source: str | None = None
    advantage_clip: float | None = None
    top_k: int | None = None

    @property
    def payload(self) -> str:
        """What every teacher must return: ``sampled`` realized-token logprobs or a ``topk`` support."""
        return "sampled" if self.name == SAMPLED_TOKEN_PG else "topk"


@dataclass
class ObjectiveConfig:
    """The distillation objective and the knobs that belong to it.

    ``None`` means "this objective's default"; a knob that belongs to the other objective must stay
    ``None`` so a replaced objective block cannot leave a stale setting behind.
    """

    name: str = ""
    student_logprob_source: str | None = None
    advantage_clip: float | None = None
    top_k: int | None = None

    def resolved(self) -> ResolvedObjective:
        """The effective settings; raises on a knob that belongs to the other objective."""
        if self.name == SAMPLED_TOKEN_PG:
            if self.top_k is not None:
                raise ValueError("rl.distillation.objective.top_k belongs to corrected_topk; leave it unset")
            source = "trainer" if self.student_logprob_source is None else self.student_logprob_source
            if source not in STUDENT_LOGPROB_SOURCES:
                raise ValueError(
                    "rl.distillation.objective.student_logprob_source must be one of "
                    f"{STUDENT_LOGPROB_SOURCES}, got {source!r}"
                )
            clip = DEFAULT_ADVANTAGE_CLIP if self.advantage_clip is None else self.advantage_clip
            if isinstance(clip, bool) or not isinstance(clip, Real) or not math.isfinite(float(clip)) or clip <= 0:
                raise ValueError(f"rl.distillation.objective.advantage_clip must be a finite real > 0, got {clip!r}")
            return ResolvedObjective(self.name, student_logprob_source=source, advantage_clip=float(clip))
        if self.name == CORRECTED_TOPK:
            for knob in ("student_logprob_source", "advantage_clip"):
                if getattr(self, knob) is not None:
                    raise ValueError(f"rl.distillation.objective.{knob} belongs to sampled_token_pg; leave it unset")
            top_k = DEFAULT_TOP_K if self.top_k is None else self.top_k
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
                raise ValueError(f"rl.distillation.objective.top_k must be a positive integer, got {top_k!r}")
            return ResolvedObjective(self.name, top_k=top_k)
        raise ValueError(f"rl.distillation.objective.name must be one of {OBJECTIVES}, got {self.name!r}")


@dataclass
class DistillationConfig:
    """``rl.distillation``: the teacher backend, the teachers, the routing rule and the objective."""

    backend: str = "vllm"
    teachers: dict[str, Any] = field(default_factory=dict)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    teacher_input: str = STRICT

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"rl.distillation.backend must be one of {BACKENDS}, got {self.backend!r}")
        if self.teacher_input not in TEACHER_INPUTS:
            raise ValueError(
                f"rl.distillation.teacher_input must be one of {TEACHER_INPUTS}, got {self.teacher_input!r}"
            )
        self._specs = tuple(
            _teacher_spec(str(teacher_id), raw, self.backend) for teacher_id, raw in self.teachers.items()
        )

    @property
    def specs(self) -> tuple[TeacherSpec, ...]:
        """Validated teachers in declaration order, also the turn order for shared-device teachers."""
        return self._specs

    def validate(self, *, metadata_columns: tuple[str, ...]) -> None:
        """Cross-field checks that need a complete section; run before placement.

        Args:
            metadata_columns: The source-row columns the experience source projects, which bound
                what ``routing.key`` may read.
        """
        if not self._specs:
            raise ValueError("rl.distillation.teachers must declare at least one teacher")
        self.objective.resolved()
        routing = self.routing
        ids = [spec.teacher_id for spec in self._specs]
        if routing.on_missing != "error":
            raise ValueError(f"rl.distillation.routing.on_missing must be 'error', got {routing.on_missing!r}")
        if routing.mode == "fixed":
            if routing.key or routing.mapping:
                raise ValueError("rl.distillation.routing.mode='fixed' takes no key or mapping")
            target = routing.teacher or (ids[0] if len(ids) == 1 else "")
            if not target:
                raise ValueError("rl.distillation.routing.mode='fixed' with several teachers must name routing.teacher")
            if target not in ids:
                raise ValueError(f"rl.distillation.routing.teacher={target!r} is not a declared teacher {ids}")
            used = {target}
        elif routing.mode == "metadata":
            if routing.teacher:
                raise ValueError("rl.distillation.routing.mode='metadata' takes no routing.teacher")
            if not routing.key:
                raise ValueError("rl.distillation.routing.mode='metadata' requires routing.key")
            if routing.key not in metadata_columns:
                raise ValueError(
                    f"rl.distillation.routing.key={routing.key!r} is not a projected source column "
                    f"{list(metadata_columns)}: single-turn data projects rl.data.metadata_columns, a Harbor run "
                    "the [metadata] keys every training task's task.toml carries"
                )
            if not routing.mapping:
                raise ValueError("rl.distillation.routing.mode='metadata' requires a non-empty routing.mapping")
            unknown = sorted({str(value) for value in routing.mapping.values()} - set(ids))
            if unknown:
                raise ValueError(
                    f"rl.distillation.routing.mapping names undeclared teacher(s) {unknown}; declared {ids}"
                )
            used = {str(value) for value in routing.mapping.values()}
        else:
            raise ValueError(f"rl.distillation.routing.mode must be one of {ROUTING_MODES}, got {routing.mode!r}")
        unused = [teacher_id for teacher_id in ids if teacher_id not in used]
        if unused:
            raise ValueError(f"rl.distillation.teachers {unused} receive no episode under the routing rule")


def _teacher_spec(teacher_id: str, raw: Any, backend: str) -> TeacherSpec:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", teacher_id):
        # The id names the teacher's WorkerGroup and its metric keys.
        raise ValueError(f"rl.distillation.teachers key {teacher_id!r} must match [A-Za-z0-9_-]+")
    owner = f"rl.distillation.teachers.{teacher_id}"
    if not isinstance(raw, Mapping):
        raise TypeError(f"{owner} must be a mapping, got {type(raw).__name__}")
    allowed = _TEACHER_KEYS[backend]
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ValueError(f"{owner} has unknown key(s) {unknown} for backend {backend!r}; allowed {list(allowed)}")
    deployment = raw.get("deployment", "managed") if backend == "vllm" else ""
    if backend == "vllm" and deployment not in DEPLOYMENTS:
        raise ValueError(f"{owner}.deployment must be one of {DEPLOYMENTS}, got {deployment!r}")
    name_or_path = raw.get("name_or_path", "")
    if deployment != "external" and (not isinstance(name_or_path, str) or not name_or_path):
        raise ValueError(f"{owner}.name_or_path must be a non-empty string")
    if backend == "fsdp":
        return TeacherSpec(teacher_id=teacher_id, name_or_path=name_or_path, deployment="")
    vllm = raw.get("vllm") or {}
    if not isinstance(vllm, Mapping):
        raise TypeError(f"{owner}.vllm must be a mapping, got {type(vllm).__name__}")
    allowed_vllm = EXTERNAL_VLLM_KEYS if deployment == "external" else VLLM_TEACHER_KEYS
    unknown = sorted(str(key) for key in vllm if key not in allowed_vllm)
    if unknown:
        raise ValueError(
            f"{owner}.vllm has unknown key(s) {unknown} for a {deployment} teacher; allowed {list(allowed_vllm)}"
        )
    tp = vllm.get("tensor_parallel_size", 1)
    if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
        raise ValueError(f"{owner}.vllm.tensor_parallel_size must be a positive integer, got {tp!r}")
    limits = vllm.get("limit_mm_per_prompt")
    if limits is not None and (
        not isinstance(limits, Mapping)
        or not limits
        or any(
            not isinstance(key, str) or isinstance(n, bool) or not isinstance(n, int) or n < 1
            for key, n in limits.items()
        )
    ):
        raise ValueError(
            f"{owner}.vllm.limit_mm_per_prompt must map modality names to positive integers, got {limits!r}"
        )
    external = {key: raw.get(key, "") for key in EXTERNAL_TEACHER_KEYS}
    if deployment == "external":
        for key in ("base_url", "served_model_name", "declared_revision"):
            if not isinstance(external[key], str) or not external[key]:
                raise ValueError(f"{owner}.{key} must be a non-empty string for an external teacher")
        if not external["base_url"].startswith(("http://", "https://")):
            raise ValueError(f"{owner}.base_url must be an http(s) URL, got {external['base_url']!r}")
        if not isinstance(external["credential_path"], str):
            raise ValueError(f"{owner}.credential_path must be a file path string")
    else:
        given = sorted(key for key, value in external.items() if value)
        if given:
            raise ValueError(f"{owner} sets {given}, which only an external teacher takes")
    return TeacherSpec(
        teacher_id=teacher_id,
        name_or_path=name_or_path,
        deployment=str(deployment),
        vllm=tuple(sorted((str(key), value) for key, value in vllm.items())),
        **{key: str(value) for key, value in external.items()},
    )


@dataclass
class MOPDConfig(GRPOConfig):
    """``config.rl`` for MOPD: GRPO's data, rollout, optimizer and checkpoint lifecycle plus teachers.

    One rollout batch drives one optimizer step. Rewards are computed for metrics only; the loss is
    the distillation objective alone, reduced ``seq-mean-token-mean`` over the DP-global batch.
    """

    MIN_GROUP_SIZE: ClassVar[int] = 1

    group_size: int = 1
    loss_type: str = "seq-mean-token-mean"
    weight_sync_overlap: bool = False
    distillation: DistillationConfig = field(default_factory=DistillationConfig)

    def __post_init__(self) -> None:
        for name, expected in FIXED_FIELDS.items():
            if getattr(self, name) != expected:
                raise ValueError(
                    f"MOPD requires rl.{name}={expected!r}, got {getattr(self, name)!r}; "
                    "the inherited GRPO setting has no MOPD meaning"
                )
        if self.sequence_packing and self.train_order != "token_pack":
            raise ValueError("MOPD sequence_packing requires rl.train_order='token_pack'")
        # A pending FIFO batch would reach replay without the synchronous teacher turn.
        if self.resolved_max_weight_version_span:
            raise ValueError("MOPD requires rl.max_weight_version_span unset or 0")
        if self.data_pool.data_plane == "driver_planned":
            raise ValueError("MOPD does not support data_pool.data_plane='driver_planned'")
        if self.ref.build_ref or self.ref.update_every or self.ref.model_dir:
            raise ValueError("MOPD does not build a KL reference policy; leave rl.ref unset")
        super().__post_init__()


@dataclass
class ExperienceConfig:
    """Where MOPD episodes come from. It must agree with how the entry was launched: a recipe launch
    collects ``single_turn`` episodes, a Harbor run configuration (``run.json``) ``harbor`` ones."""

    kind: str = SINGLE_TURN

    def __post_init__(self) -> None:
        if self.kind not in EXPERIENCE_KINDS:
            raise ValueError(f"experience.kind must be one of {EXPERIENCE_KINDS}, got {self.kind!r}")


def validate_runtime(
    rl: GRPOConfig,
    rollout: Any,
    model_backend: str | None,
    model_config: Any,
    policy_model_id: str | None = None,
    metadata_columns: tuple[str, ...] | None = None,
    experience_kind: str = SINGLE_TURN,
) -> None:
    """CPU-only MOPD preflight across the rl, rollout and policy trees, before any placement.

    ``metadata_columns`` are what the experience source can route by: by default the single-turn
    data's projected columns, for Harbor the ``[metadata]`` keys every training task carries.
    """
    from cosmos_framework.posttrain.config.build import (
        _raise_temperature_errors,
        _validate_online_policy_identity,
        normalize_model_backend,
    )
    from cosmos_framework.posttrain.control.temperature import mopd_temperature_contract
    from cosmos_framework.posttrain.model.policy_projection import resolve_policy_projection

    if not isinstance(rl, MOPDConfig):
        raise TypeError(f"the MOPD entry requires rl: MOPDConfig, got {type(rl).__name__}")
    if rl.sequence_packing and experience_kind != HARBOR:
        raise ValueError("MOPD sequence_packing requires Harbor recorded episodes")
    columns = tuple(rl.data.metadata_columns) if metadata_columns is None else metadata_columns
    rl.distillation.validate(metadata_columns=columns)
    _validate_online_policy_identity(rl, rollout, model_backend, model_config, policy_model_id=policy_model_id)
    projection = resolve_policy_projection(getattr(model_config, "policy_projection_backend", None))
    if projection is not None:
        raise ValueError(f"MOPD requires full logits; use policy_projection_backend='dense', got {projection!r}")
    if (
        rl.distillation.backend == "fsdp"
        and model_backend is not None
        and normalize_model_backend(model_backend) == "native"
    ):
        # The native builder takes its structure from the student's spec and only re-points the weights.
        student_dir = str(policy_model_id or getattr(model_config, "name_or_path", "") or rollout.name_or_path)
        for spec in rl.distillation.specs:
            require_same_architecture(student_dir, spec.name_or_path)
    _raise_temperature_errors(mopd_temperature_contract(rl, rollout))


def vllm_teacher_config(spec: TeacherSpec, objective: ResolvedObjective) -> Any:
    """The OPD engine config of one managed vLLM teacher, scoring what ``objective`` consumes.

    Shared-vocabulary input on the student's exact token ids, untempered processed logprobs. A
    sampled-token objective retains engine capacity 1, but requests ``prompt_logprobs=0``:
    vLLM returns the realized token without a ranked candidate list.
    """
    from cosmos_framework.posttrain.config.rl import TeacherConfig

    return TeacherConfig(
        name_or_path=spec.name_or_path,
        **dict(spec.vllm),
        input_mode="shared_vocab_multimodal",
        signal_mode="topk",
        logprobs_mode="processed_logprobs",
        top_k=objective.top_k if objective.top_k is not None else 1,
        scoring_temperature=1.0,
    )


# Structural config.json fields a native teacher must share with the student's native spec.
ARCHITECTURE_KEYS = (
    "model_type",
    "architectures",
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "num_experts",
    "moe_intermediate_size",
    "num_experts_per_tok",
)


def require_same_architecture(student_dir: str, teacher_dir: str) -> None:
    """Refuse a teacher whose ``config.json`` differs from the student's in a structural field.

    The native builder builds the student's architecture and loads the teacher's weights into it,
    so a teacher of another shape would fail late or load partially. Nested ``text_config`` and
    ``vision_config`` are compared field by field too.
    """
    import json
    from pathlib import Path

    def structure(directory: str) -> dict[str, Any]:
        config = json.loads((Path(directory) / "config.json").read_text())
        flat = {key: config.get(key) for key in ARCHITECTURE_KEYS}
        for section in ("text_config", "vision_config"):
            nested = config.get(section) or {}
            flat.update({f"{section}.{key}": nested.get(key) for key in ARCHITECTURE_KEYS})
        return flat

    student, teacher = structure(student_dir), structure(teacher_dir)
    differing = sorted(key for key in student if student[key] != teacher[key])
    if differing:
        details = ", ".join(f"{key}: student={student[key]!r} teacher={teacher[key]!r}" for key in differing[:5])
        raise ValueError(f"teacher {teacher_dir} differs from the student's native architecture ({details})")
