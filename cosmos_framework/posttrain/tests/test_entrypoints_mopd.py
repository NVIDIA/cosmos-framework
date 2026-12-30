# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L0 @CPU: the MOPD entry (`entrypoints/mopd.py`): preflight, placement and exact resume.

The preflight runs on the task-independent recipe (``configs/mopd_hf.py``) through ``load_config`` with a run's
overrides against a two-row prompt file, so the reward catalog, the prompt-source check and the manifest bind
check are the production ones.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from cosmos_framework.configs.base.config import load_config
from cosmos_framework.configs.core import instantiate
from cosmos_framework.posttrain.config import grpo_serving
from cosmos_framework.posttrain.control import placement
from cosmos_framework.posttrain.entrypoints import grpo, mopd
from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_RECIPE = "cosmos_framework/posttrain/configs/mopd_hf.py"


def _config(tmp_path: Path, *overrides: str) -> Any:
    """The generic recipe with an HF student and two teachers routed by ``domain``."""
    data = tmp_path / "train.jsonl"
    rows = [{"prompt": [{"role": "user", "content": "1+1"}], "label": "2", "domain": domain} for domain in ("l", "r")]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    run = (
        f"model_hf.name_or_path={tmp_path}/student",
        f"rollout.name_or_path={tmp_path}/student",
        "grid.backend=ray",
        "grid.gpu_placement=colocated",
        "+grid.shapes.policy=[1,16]",
        "+grid.shapes.rollout=[2,8]",
        "rollout.tensor_parallel_size=8",
        "rl.group_size=1",
        "rl.batch_per_replica=16",
        f"rl.data.path={data}",
        "rl.data.prompt_column=prompt",
        "rl.data.response_column=label",
        "rl.data.metadata_columns=[domain]",
        f"+rl.distillation.teachers.left.name_or_path={tmp_path}/teacher-left",
        f"+rl.distillation.teachers.right.name_or_path={tmp_path}/teacher-right",
        "rl.distillation.routing.mode=metadata",
        "rl.distillation.routing.key=domain",
        "+rl.distillation.routing.mapping.l=left",
        "+rl.distillation.routing.mapping.r=right",
    )
    return load_config(_RECIPE, ["--", *run, *overrides])


def test_preflight_binds_the_teacher_chain_and_reports_config_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grpo_serving, "validate_served_grpo", Mock())

    def validate(*overrides: str, code: int) -> str:
        with pytest.raises(SystemExit) as exited:
            mopd._validate_and_exit(_config(tmp_path, *overrides))
        output = capsys.readouterr().out
        assert exited.value.code == code, output
        return output

    output = validate("rollout.temperature=0.7", code=0)  # trainer scores: sampling is free
    edges = json.loads(output.splitlines()[0])["manifest"]["edges"]
    assert {(e["src"], e["dst"]) for e in edges if e["src"] in {"rm", "teacher_left", "teacher_right"}} == {
        ("rm", "teacher_left"),
        ("teacher_left", "teacher_right"),
        ("teacher_right", "replay"),
    }
    for option, reason in (
        ("rl.distillation.routing.key=task", "not a projected source column"),
        ("rl.distillation.objective.top_k=8", "top_k belongs to corrected_topk"),
        ("rl.distillation.objective.student_logprob_source=rollout", "requires rollout.temperature=1.0"),
        ("rl.colocated_offload=false", "needs the per-step hand-off"),
        ("model_hf.policy_projection_backend=tiled", "MOPD requires full logits"),
    ):
        assert reason in validate("rollout.temperature=0.7", option, code=1)


@pytest.mark.parametrize("backend,shards", [("fsdp", False), ("vllm", True)])
def test_serving_and_teacher_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, shards: bool
) -> None:
    """Stop at the real binding boundary: neither proxies nor teachers require a cluster here."""
    template = tmp_path / "template.json"
    template.write_text(json.dumps({"runtime": {"nodes_per_replica": 2}}))
    opts = [
        f"rollout.service_config={template}",
        f"rl.weight_sync_tp_shards={str(shards).lower()}",
        f"rl.distillation.backend={backend}",
    ]
    if backend == "vllm":
        opts.extend(
            [
                "+rl.distillation.teachers.left.vllm.tensor_parallel_size=2",
                f"~rl.distillation.teachers.right.name_or_path={tmp_path}/teacher-right",
                "+rl.distillation.teachers.right.deployment=external",
                "+rl.distillation.teachers.right.base_url=http://right.example",
                "+rl.distillation.teachers.right.served_model_name=right",
                "+rl.distillation.teachers.right.declared_revision=right-v1",
            ]
        )
    (tmp_path / "student").mkdir()
    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    monkeypatch.setattr(grpo_serving, "validate_served_grpo", Mock())
    # Provenance scans the checkout and stamps process-global state unrelated to placement.
    monkeypatch.setattr(grpo, "dump_resolved", Mock())

    class BindingReached(Exception):
        pass

    bind = Mock(side_effect=BindingReached)
    monkeypatch.setattr(placement, "bind_device_groups", bind)
    with agent_run_dir() as root:
        from cosmos_framework.posttrain.utils import entry

        monkeypatch.setattr(entry, "out_dir", lambda cfg: str(root / cfg.job.path / str(cfg.rl.run_ts)))
        with pytest.raises(BindingReached):
            mopd.run(_config(tmp_path, *opts), _RECIPE, opts, str(root))
        (service,) = root.rglob("service.json")
        runtime = json.loads(service.read_text())["runtime"]
        assert (runtime["replicas"], runtime["tensor_parallel_size"], runtime["nodes_per_replica"]) == (2, 8, 2)

    groups: list[placement.DeviceGroup] = bind.call_args.args[0]
    rollout = groups[0].actor_groups[0]
    assert not rollout.node_local_replicas and rollout.nodes_per_replica == 2
    # Multi-node vLLM puts Unix sockets under the launcher's short per-node TMPDIR.
    assert "TMPDIR" not in (rollout.env_vars or {})
    assert bind.call_args.kwargs["weight_sync_backend"] == "ipc"
    assert bind.call_args.kwargs["weight_sync_tp_shards"] is shards
    shared = backend == "fsdp"
    assert placement.placement_gpu_count(groups) == (16 if shared else 18)
    shapes = {
        wg.name: (wg.replicas, wg.ranks) for group in groups for actor in group.actor_groups for wg in actor.members
    }
    assert shapes == {
        "rollout": (2, 8),
        "policy": (1, 16),
        "data": (2, 1),
        "rm": (2, 1),
        "replay": (1, 1),
        "teacher_left": (1, 16 if shared else 2),
        "teacher_right": (1, 16 if shared else 1),
    }
    assert [(g.name, g.device) for g in groups[1:]] == (
        [] if shared else [("teacher_left", "gpu"), ("teacher_right", "cpu")]
    )


def test_exact_resume_binds_prompt_rendering_routing_and_teacher_weights(tmp_path: Path) -> None:
    """Changing the generation prefix must invalidate exact resume even with validation disabled."""
    import torch

    from cosmos_framework.posttrain.config.build import policy_data_packer_build_spec
    from cosmos_framework.posttrain.roles.trainer.factory import causal_trainer_type
    from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer
    from cosmos_framework.posttrain.schema import ObsBundle
    from cosmos_framework.posttrain.tests.helpers.agent_grpo import ToyPolicy
    from cosmos_framework.posttrain.tests.helpers.sft_packer import CHAT_TEMPLATE, local_processor, local_tokenizer

    student = tmp_path / "student"
    template = CHAT_TEMPLATE + "{% if add_generation_prompt and enable_thinking %}<think>{% endif %}"
    local_processor(local_tokenizer(), chat_template=template).save_pretrained(student)
    (student / "config.json").write_text(json.dumps({"model_type": "qwen3_vl", "vision_config": {}}))
    obs = ObsBundle(id="p", representations={"prompt": "1+1"})

    def build(thinking: bool, *overrides: str) -> tuple[CausalPolicyTrainer, str]:
        config = _config(
            tmp_path, f"+data_packer.chat_template_kwargs.enable_thinking={str(thinking).lower()}", *overrides
        )
        rl = instantiate(config.rl)
        assert not rl.validation.enabled
        packer = policy_data_packer_build_spec(config, instantiate(config.data_packer)).build()
        objective = mopd.build_objective(rl, None, packer)
        policy = ToyPolicy()
        trainer = causal_trainer_type(rl.trainer_backend)(
            policy, objective, torch.optim.SGD(policy.parameters(), lr=0.1)
        )
        return trainer, packer.get_rollout_input(obs)["prompt"]

    with torch.random.fork_rng(devices=[]):
        for name in ("left", "right"):
            teacher = tmp_path / f"teacher-{name}"
            teacher.mkdir()
            torch.save(ToyPolicy().state_dict(), teacher / "model.pt")
        checkpoint = str(tmp_path / "checkpoints" / "iter_000001")
        original, prompt = build(False)
        original.save(checkpoint)
        same, restored = build(False)
        assert restored == prompt
        same.load(checkpoint)
        changed, rendered = build(True)
        assert rendered != prompt
        with pytest.raises(RuntimeError, match="objective exact-resume identity differs.*packer"):
            changed.load(checkpoint)
        rerouted, _ = build(False, "rl.distillation.routing.mapping.l=right", "rl.distillation.routing.mapping.r=left")
        with pytest.raises(RuntimeError, match="objective exact-resume identity differs.*routing"):
            rerouted.load(checkpoint)
        # New weights at the same path must not pass an exact resume.
        replacement = ToyPolicy()
        replacement.head.weight.detach().zero_()
        torch.save(replacement.state_dict(), tmp_path / "teacher-left" / "model.pt")
        reweighted, _ = build(False)
        with pytest.raises(RuntimeError, match="objective exact-resume identity differs.*teachers"):
            reweighted.load(checkpoint)


def test_single_turn_rejects_async_proxy_before_start(tmp_path: Path) -> None:
    template = tmp_path / "service.json"
    template.write_text(json.dumps({"proxy": {"weight_update_mode": "retract"}}))
    cfg = _config(tmp_path, f"rollout.service_config={template}")
    with pytest.raises(ValueError, match="weight_update_mode='retract'"):
        grpo_serving.validate_served_grpo(cfg, instantiate(cfg.rollout), instantiate(cfg.rl))
