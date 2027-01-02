# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Cosmos3 multi-teacher on-policy distillation (MOPD, arXiv 2606.30406): the one MOPD entry.

Like ``entrypoints/opd.py``, this entry reuses GRPO's experience cycle — draw, generate, reward,
replay, train, weight-sync — through ``grpo.loop`` and adds only what MOPD changes: one frozen
teacher WorkerGroup per ``rl.distillation.teachers`` entry, scheduled by the driver-side
:class:`~cosmos_framework.posttrain.control.loop.mopd.TeacherPool`, and the MOPD objective
(``algorithm/mopd``). Independent teachers score ready responses during rollout; the pool joins
signals to the reward shards before replay. Rewards are computed for metrics only.

    config.rl              MOPDConfig          — GRPO's lifecycle knobs, pinned surrogate fields
    config.rl.distillation DistillationConfig  — teachers, routing rule, objective
    config.experience      ExperienceConfig    — the episode source this launch serves

Topology (``grid.backend=ray``): one node-local TP group per rollout replica. Data and reward
shard along that replica axis. Each teacher has one logical replica. The teacher pool gathers the
reward shards and hands one scored batch to a single replay cell.

    python -m cosmos_framework.posttrain.entrypoints.mopd \\
        --config cosmos_framework/posttrain/configs/mopd_hf.py -- <student, data, teachers, routing>

``configs/mopd_hf.py`` holds the task-independent settings; a task supplies the rest as overrides or as a
recipe of its own that starts from it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.config.mopd import (
    RECORDED_TEXT_TOKENS,
    SINGLE_TURN,
    STRICT,
    MOPDConfig,
    validate_runtime,
)
from cosmos_framework.posttrain.control import capabilities_builtin
from cosmos_framework.posttrain.control.loop.mopd import TeacherPool
from cosmos_framework.posttrain.control.loop.offload import configured_offload_cycle
from cosmos_framework.posttrain.control.manifest import Edge, Manifest, Plane, RoleDecl
from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup
from cosmos_framework.posttrain.control.placement.gpu_pair import WeightRelationship
from cosmos_framework.posttrain.entrypoints import grpo
from cosmos_framework.posttrain.entrypoints.online_algorithm import OnlineAlgorithmHooks, OnlineTeacherStage
from cosmos_framework.posttrain.roles.env.prompt import prompt_source
from cosmos_framework.posttrain.utils.entry import cli
from cosmos_framework.posttrain.utils.entry import out_dir as _out_dir
from cosmos_framework.posttrain.utils.log import info0
from cosmos_framework.posttrain.utils.provenance import attempt_env

if TYPE_CHECKING:
    from cosmos_framework.posttrain.algorithm.reward import RewardProviderCatalog
    from cosmos_framework.posttrain.workers.worker_group import WorkerGroup

_TEACHER_PREFIX = "teacher_"
DISPATCH_PROFILE = "mopd"


def teacher_role(teacher_id: str) -> str:
    """The WorkerGroup name of one teacher."""
    return f"{_TEACHER_PREFIX}{teacher_id}"


def _teacher_ranks(spec: Any, backend: str, policy_ranks: int) -> int:
    """An FSDP teacher spans the policy's ranks; a managed vLLM teacher its TP width; an external one a CPU lane."""
    if backend == "fsdp":
        return policy_ranks
    if spec.deployment == "external":
        return 1
    return int(dict(spec.vllm).get("tensor_parallel_size", 1))


def teacher_wiring(rl: MOPDConfig, *, recorded: bool) -> tuple[tuple[RoleDecl, ...], tuple[Edge, ...]]:
    """Frozen teachers consume ready rows independently or take turns on the selected batch."""
    selected, sink = ("episodes", "policy") if recorded else ("rm", "replay")
    teachers = [teacher_role(spec.teacher_id) for spec in rl.distillation.specs]
    backend = rl.distillation.backend
    impl = f"mopd_recorded_teacher_{backend}" if recorded else f"mopd_teacher_{backend}"
    roles = tuple(RoleDecl(name, impl) for name in teachers)
    if backend == "fsdp":
        chain = [selected, *teachers, sink]
        return roles, tuple(Edge(src, dst) for src, dst in zip(chain, chain[1:]))
    ready = "episodes" if recorded else "rollout"
    join = RoleDecl("teacher", "mopd_recorded_join" if recorded else "mopd_score_join")
    return (*roles, join), (
        *(edge for name in teachers for edge in (Edge(ready, name), Edge(name, join.name))),
        Edge(selected, join.name),
        Edge(join.name, sink),
    )


def manifest(
    rl: MOPDConfig,
    catalog: RewardProviderCatalog,
    *,
    weight_relationship: WeightRelationship,
) -> Manifest:
    """One complete reward and teacher result enters replay. Frozen teachers have no weight edge."""
    source, ground_truth = prompt_source(rl)
    env_key = f"grpo_env_{source}"
    if source != "arithmetic" and ground_truth:
        env_key += "_with_answers"
    teachers, edges = teacher_wiring(rl, recorded=False)
    roles = [
        RoleDecl(name="data", impl_key=env_key),
        RoleDecl(name="rollout", impl_key="grpo_rollout_with_answers" if ground_truth else "grpo_rollout"),
        RoleDecl(
            name="rm", impl_key=capabilities_builtin.grpo_reward_capability_key(catalog.spec(str(rl.reward)).needs)
        ),
        *teachers,
        RoleDecl(name="replay", impl_key="opd_buffer"),
        RoleDecl(name="policy", impl_key="opd_trainer"),
    ]
    return Manifest(
        roles=tuple(roles),
        edges=(
            Edge("data", "rollout", Plane.DATA),
            Edge("rollout", "rm", Plane.DATA),
            *edges,
            Edge("replay", "policy", Plane.DATA),
            Edge("policy", "rollout", Plane.WEIGHT, relationship=weight_relationship, transport_capability="tensor"),
        ),
    )


def build_teacher(config: Any, teacher_id: str) -> Any:
    """Build one teacher inside its rendezvoused actor group: the engine wrapped by its routing rule.

    A vLLM teacher holds its own engine on its own cards. An FSDP teacher is built over the policy's
    ranks and parked on the host until its first turn: on the HF backend from the student's model
    configuration pointed at the teacher's checkpoint (whose own config sets the architecture), frozen in
    bf16; on the native backend by the family's reference or policy builder at the teacher's weights, so the
    teacher must share the student's architecture (checked before placement).
    """
    import torch

    from cosmos_framework.configs.core import instantiate
    from cosmos_framework.posttrain.config.build import policy_data_packer_build_spec
    from cosmos_framework.posttrain.config.model import DataPackerConfig
    from cosmos_framework.posttrain.roles.teacher.pool import RoutedTeacher
    from cosmos_framework.posttrain.utils.dist import run_rank_converged

    rl = instantiate(config.rl)
    spec = {spec.teacher_id: spec for spec in rl.distillation.specs}[teacher_id]
    objective = rl.distillation.objective.resolved()
    data_packer_config = instantiate(getattr(config, "data_packer", DataPackerConfig()))
    lanes = int(dict(spec.vllm).get("tensor_parallel_size", 1)) if rl.distillation.backend == "vllm" else None
    text_only = rl.distillation.teacher_input == RECORDED_TEXT_TOKENS

    def prepare() -> Any:
        if lanes is not None and lanes > 1:
            if not torch.distributed.is_initialized():
                raise RuntimeError(f"teacher {teacher_id!r} per-replica rendezvous not run (TP={lanes})")
            world_size = int(torch.distributed.get_world_size())
            if world_size != lanes:
                raise RuntimeError(f"teacher {teacher_id!r} TP world size {world_size} != {lanes}")
        return policy_data_packer_build_spec(config, data_packer_config).build()

    student_packer = run_rank_converged(prepare, f"MOPD teacher {teacher_id!r} preparation")
    if rl.distillation.backend == "fsdp":
        from cosmos_framework.posttrain.config.build import (
            _resolve_hf_config_with_local_retry,
            build_native_policy,
            normalize_model_backend,
            require_shared_vocabulary,
            resolve_pdims,
        )
        from cosmos_framework.posttrain.entrypoints.grpo import pointed_at, reference_build_config
        from cosmos_framework.posttrain.model.hf import build_hf_model
        from cosmos_framework.posttrain.roles.teacher.fsdp import FSDPTeacher
        from cosmos_framework.posttrain.roles.trainer.ppo_runtime import model_dp_coordinate

        def same_vocabulary() -> None:
            teacher_model_config = _resolve_hf_config_with_local_retry(spec.name_or_path, trust_remote_code=None)
            require_shared_vocabulary(
                student_packer, spec.name_or_path, teacher_model_config, same_template=not text_only
            )

        run_rank_converged(same_vocabulary, f"MOPD teacher {teacher_id!r} shared-vocabulary check")
        pdims = resolve_pdims()
        if normalize_model_backend(str(getattr(config, "model_backend", "hf"))) == "native":
            # The student's native spec, copied and re-pointed at the teacher (preflight checked the shape).
            teacher_config = reference_build_config(config, spec.name_or_path)
            model, _ = build_native_policy(teacher_config, pdims)
        else:
            model = build_hf_model(pointed_at(instantiate(config.model_hf), spec.name_or_path), pdims)
        dp_rank, dp_world = model_dp_coordinate(pdims)
        body = FSDPTeacher(
            model,
            student_packer,
            payload=objective.payload,
            top_k=objective.top_k,
            dp_rank=dp_rank,
            dp_world=dp_world,
            text_only=text_only,
        )
        info0(f"MOPD teacher {teacher_id!r} built on {dp_world} lanes, parked {body.offload():.0f} MiB on the host")
    elif spec.deployment == "external":
        from cosmos_framework.posttrain.roles.teacher import VLLMTeacher
        from cosmos_framework.posttrain.roles.teacher.remote import RemoteVLLMEngine

        engine = RemoteVLLMEngine(
            spec.base_url, spec.served_model_name, spec.declared_revision, credential_path=spec.credential_path
        )
        engine.probe(top_k=objective.top_k or 1, max_model_len=int(instantiate(config.rollout).max_model_len))
        retry = dict(spec.vllm)
        body = VLLMTeacher(
            engine,
            packer=student_packer,
            top_k=objective.top_k or 1,
            max_attempts=int(retry.get("max_attempts", 2)),
            retry_backoff_s=float(retry.get("retry_backoff_s", 0.0)),
            emit_topk=objective.payload == "topk",
            emit_sampled=objective.payload == "sampled",
            text_only=text_only,
        )
        info0(f"MOPD teacher {teacher_id!r} answered by {spec.base_url}: {engine.probe_record}")
    else:
        from cosmos_framework.posttrain.config.build import build_vllm_teacher
        from cosmos_framework.posttrain.config.mopd import vllm_teacher_config

        body = build_vllm_teacher(
            vllm_teacher_config(spec, objective),
            student_packer,
            data_packer_config,
            emit_topk=objective.payload == "topk",
            emit_sampled=objective.payload == "sampled",
            text_only=text_only,
        )
    return RoutedTeacher(
        body,
        teacher_id,
        TeacherRouter.from_config(rl.distillation),
        payload=objective.payload,
        top_k=objective.top_k,
    )


def objective_identity(rl: MOPDConfig, packer: Any) -> dict[str, Any]:
    """The exact-resume identity binding objective, routing and teacher weights, on either experience source.

    Each local teacher's artifact is bound by content (``utils/artifact_identity.py``), as GRPO binds a
    KL reference directory: a resume that names other teacher weights trains a different objective and
    is refused. An external teacher is bound by its declared name and revision and its server probes;
    weights replaced behind an unchanged declaration are not observable. Under
    ``teacher_input='recorded_text_tokens'``, where the chat templates may differ, the mode and the student's and
    each local teacher's template are bound too; the default mode leaves the identity as before it existed.
    Computed once on rank 0.
    """
    from cosmos_framework.posttrain.roles.teacher.remote import RemoteVLLMEngine
    from cosmos_framework.posttrain.utils.artifact_identity import model_artifact_identity
    from cosmos_framework.posttrain.utils.dist import broadcast_from_rank0
    from cosmos_framework.posttrain.utils.identity import canonical_json_sha256

    objective = rl.distillation.objective.resolved()
    text_only = rl.distillation.teacher_input == RECORDED_TEXT_TOKENS

    def template(tokenizer: Any) -> str:
        return canonical_json_sha256(getattr(tokenizer, "chat_template", None), context="MOPD chat template")

    def teacher_identity(spec: Any) -> dict[str, Any]:
        if spec.deployment == "external":
            # Declared identity plus what the server's probes show; weights behind it are not observable.
            engine = RemoteVLLMEngine(
                spec.base_url, spec.served_model_name, spec.declared_revision, credential_path=spec.credential_path
            )
            engine.probe(top_k=objective.top_k or 1, max_model_len=1)
            engine.shared_vocab_bound(packer.tokenizer)
            probe = {key: value for key, value in engine.probe_record.items() if key != "max_model_len"}
            return {"id": spec.teacher_id, "deployment": "external", "probe": probe}
        identity = {
            "id": spec.teacher_id,
            "deployment": spec.deployment,
            "dtype": dict(spec.vllm).get("dtype", "bfloat16"),
            "artifact": model_artifact_identity(spec.name_or_path),
        }
        if text_only:
            from transformers import AutoTokenizer

            identity["chat_template_sha256"] = template(AutoTokenizer.from_pretrained(spec.name_or_path))
        return identity

    teachers = broadcast_from_rank0(
        lambda: [teacher_identity(spec) for spec in rl.distillation.specs],
        context="MOPD teacher identities",
    )
    identity = {
        "algorithm": "mopd",
        "objective": {key: value for key, value in vars(objective).items() if value is not None},
        "loss_type": rl.loss_type,
        "temperature": {"policy": float(rl.temperature), "teacher": 1.0},
        "backend": rl.distillation.backend,
        "routing": TeacherRouter.from_config(rl.distillation).identity(),
        "teachers": teachers,
    }
    if text_only:
        identity["teacher_input"] = {
            "mode": RECORDED_TEXT_TOKENS,
            "student_chat_template_sha256": template(packer.tokenizer),
        }
    return identity


def build_objective(rl: MOPDConfig, model_cfg: Any, packer: Any) -> Any:
    """Bind single-turn prompt rendering even when held-out validation is disabled.

    Recorded episodes already carry token IDs and use a separate objective identity.
    """
    from cosmos_framework.posttrain.algorithm.mopd.objectives import make_mopd_objective
    from cosmos_framework.posttrain.roles.rollout.validation import rollout_packer_semantics_identity
    from cosmos_framework.posttrain.utils.dist import rank_identical, run_rank_converged
    from cosmos_framework.posttrain.utils.identity import canonical_json_sha256

    context = "MOPD single-turn packer"
    digest = run_rank_converged(
        lambda: canonical_json_sha256(rollout_packer_semantics_identity(packer), context=context), context
    )
    identity = objective_identity(rl, packer)
    identity["packer_semantics_sha256"] = rank_identical(digest, context)
    return make_mopd_objective(
        packer,
        rl.distillation.objective.resolved(),
        temperature=float(rl.temperature),
        identity=identity,
    )


def _teacher_setup(config_path: str, opts: list[str], teacher_id: str) -> Callable[[], dict[str, Any]]:
    """Only the recipe path, its pinned overrides and a teacher ID cross the actor boundary."""

    def setup() -> dict[str, Any]:
        from cosmos_framework.configs.base.config import load_config

        config = load_config(config_path, ["--", *opts])
        return {teacher_role(teacher_id): build_teacher(config, teacher_id)}

    return setup


def attach_teachers(
    rl: MOPDConfig,
    config_path: str,
    opts: list[str],
    wgs: dict[str, WorkerGroup],
    device_groups: list[DeviceGroup],
    *,
    dispatch_profile: str = DISPATCH_PROFILE,
    storage_env: dict[str, str] | None = None,
) -> TeacherPool:
    """Extend the online runner's student topology; teacher WGs never participate in weight sync."""
    from cosmos_framework.posttrain.roles import roles

    policy = wgs["policy"]
    backend = rl.distillation.backend
    shared = backend == "fsdp"
    actors: list[ActorGroup] = []
    teachers = []
    for spec in rl.distillation.specs:
        name = teacher_role(spec.teacher_id)
        group = roles.teacher(
            name,
            replicas=1,
            ranks=_teacher_ranks(spec, backend, policy.ranks),
            model_parallelism=policy.model_parallelism if shared else None,
            dispatch_profile=dispatch_profile,
        )
        wgs[name] = group
        teachers.append((spec.teacher_id, group))
        actor = ActorGroup(
            (group,),
            _teacher_setup(config_path, opts, spec.teacher_id),
            name,
            env_vars={**attempt_env(), **(storage_env or {})} or None,
        )
        if shared:
            actors.append(actor)
        else:
            # A managed teacher owns its TP pool; an external one only speaks HTTP.
            device_groups.append(DeviceGroup((actor,), "cpu" if spec.deployment == "external" else "gpu", name))
    if shared:
        # Preflight requires the student and rollout to share exactly one colocated GPU pool.
        ((slot, student),) = ((i, g) for i, g in enumerate(device_groups) if g.device == "gpu")
        device_groups[slot] = replace(student, actor_groups=(*student.actor_groups, *actors))
    return TeacherPool(
        teachers, partitioned=shared, shared_devices=shared, router=TeacherRouter.from_config(rl.distillation)
    )


def _validate_single_turn(config: Any, rl: MOPDConfig) -> None:
    """Keep recipe and recorded-episode launches distinct before allocating a serving group."""
    from cosmos_framework.configs.core import instantiate

    if config.algorithm != "mopd" or not isinstance(rl, MOPDConfig):
        raise ValueError("the MOPD entry requires a MOPD recipe")
    if config.grid.backend != "ray":
        raise ValueError("MOPD requires grid.backend='ray'")
    experience = instantiate(config.experience)
    if experience.kind != SINGLE_TURN:
        raise ValueError(
            f"a recipe launch serves experience.kind={SINGLE_TURN!r}, got {experience.kind!r}"
        )
    if rl.distillation.teacher_input == RECORDED_TEXT_TOKENS:
        raise ValueError(
            f"rl.distillation.teacher_input={RECORDED_TEXT_TOKENS!r} scores recorded Harbor rows; a single-turn "
            f"recipe takes {STRICT!r}"
        )
    if rl.distillation.backend == "fsdp" and not configured_offload_cycle(config, rl):
        raise ValueError(
            "rl.distillation.backend='fsdp' places the teachers on the student's cards and needs the per-step "
            "hand-off: grid.gpu_placement='colocated' with rl.colocated_offload=true"
        )


# The shared reward report needs group mean and spread even for one answer. The MOPD loss
# reads the teacher signal, never the group-relative advantage stamped alongside those metrics.
_HOOKS = OnlineAlgorithmHooks(
    grpo._build_reward_annotators, validate_runtime, validate_run_config=_validate_single_turn
)
_TEACHERS = OnlineTeacherStage(manifest, attach_teachers, DISPATCH_PROFILE)


def run(config: Any, config_path: str, opts: list[str], out_dir: str) -> None:
    """Use the same serving, publication, resume and shutdown path as synchronous GRPO."""
    grpo._run_online(
        config,
        config_path,
        opts,
        out_dir,
        build_objective_fn=build_objective,
        algorithm_hooks=_HOOKS,
        setup_workers=grpo.make_setup,
        teachers=_TEACHERS,
    )


def _validate_and_exit(config: Any) -> None:
    grpo._validate_online_and_exit(config, _HOOKS, grpo_entry=False, teachers=_TEACHERS)


def main() -> None:

    from cosmos_framework.configs.base.config import load_config

    config_path, opts, validate = cli(
        "Cosmos3 multi-teacher on-policy distillation (vLLM rollout + per-teacher engines)",
        default_config="cosmos_framework/posttrain/configs/mopd_hf.py",
    )
    config = load_config(config_path, ["--", *opts])
    if validate:
        _validate_and_exit(config)
    run(config, config_path, opts, _out_dir(config))


if __name__ == "__main__":
    main()
