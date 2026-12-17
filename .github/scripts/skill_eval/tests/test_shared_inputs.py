# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Dependency-aware planning and durable reuse decisions. All repositories and catalogs are local fixtures."""

import json

import pytest
import run_matrix as rm
from test_run_matrix import DASH, FIXED_NOW, SKILL, FakeDashboard, catalog_run, git, run_info, write_eval_config


def commit(root):
    git(root, "add", "-A")
    git(root, "commit", "-qm", "fixture")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "SKILL_DEPENDENCIES", {"common": {SKILL: ("trt-*",)}, "run.sh": {SKILL: ("native",)}})
    git(tmp_path, "init", "-q")
    write_eval_config(tmp_path, SKILL, ["native", "trt-small", "trt-large"])
    skills = tmp_path / rm.SKILLS_DIR
    (skills / "common").mkdir()
    (skills / "common" / "install.sh").write_text("a")
    (skills / "run.sh").write_text("a")
    base = commit(tmp_path)
    (skills / "common" / "install.sh").write_text("b")
    info = run_info(base_sha=base, head_sha=commit(tmp_path))
    config = rm.Config(["cursor"], "v2", DASH, tmp_path / "unused", tmp_path, cursor_model="new")
    return tmp_path, config, info


def result(sha, case, group, *, image="v2", model="new"):
    run = catalog_run(case, sha, case, "cursor", "PASS", "2026-10-18T08:00:00Z")
    run["group_id"] = group
    run["env"] = {"image": image}
    run["backends"] = [{"backend": "cursor", "model": model}]
    return run


def test_shared_change_scopes_cases_and_checks_unchanged_consumers(repo):
    root, config, info = repo
    old_group = f"ci-pr128-{info.base_sha[:7]}"
    old = [result(info.base_sha, case, old_group) for case in ("trt-small", "native")]
    for run in old:
        run["skill"]["content_sha256"] = rm.skill_content_sha256(root / rm.skill_dir(SKILL))
    deps = rm.Deps(urlopen=FakeDashboard({SKILL: old}))
    planned, plans, cells, hits = rm.prepare_matrix(config, info, root, None, deps, rm.TriggerOptions())
    assert [(c.skill, c.case) for c in cells] == [(SKILL, "trt-small"), (SKILL, "trt-large")]
    assert not hits and all(c.is_job for c in cells)
    assert planned.group_for(SKILL) == info.default_group
    assert plans[0].skipped_reason  # common/ has no eval.config of its own
    version = planned.version_for(SKILL)
    assert version.dependency_shas[f"{rm.SKILLS_DIR}/common"] == git(root, "rev-parse", f"HEAD:{rm.SKILLS_DIR}/common")
    assert not version.matches(old[0], "trt-small")

    # An explicit full skill plan must still invalidate stale cells and keep unaffected scores.
    config.skills = [SKILL]
    planned, plans, cells, hits = rm.prepare_matrix(config, info, root, None, deps, rm.TriggerOptions())
    assert hits == 1 and cells[0].case == "native" and cells[0].run_id == "native"
    saved = rm.plan_to_dict(planned, plans, cells, config.backends, FIXED_NOW, rm.TriggerOptions())
    restored = rm.plan_from_dict(json.loads(json.dumps(saved)))[0]
    assert restored == planned
    assert not rm.find_run_result(old, restored, "trt-small", "cursor", started_at=FIXED_NOW)
    unknown = {**old[0], "skill": {**old[0]["skill"], "commit_sha": "0" * 40}}
    assert not restored.version_for(SKILL).matches(unknown, "trt-small")


def test_diff_union_scope_and_exact_recheck(repo):
    root, config, info = repo
    paths = [f"{rm.SKILLS_DIR}/common/install.sh", f"{rm.SKILLS_DIR}/run.sh"]
    assert rm.targets_in_paths(paths)[SKILL] == {"native", "trt-*"}
    assert "*" in rm.targets_in_paths([*paths, f"{rm.skill_dir(SKILL)}/SKILL.md"])[SKILL]
    assert not rm.targets_in_paths(["README.md", f"{rm.SKILLS_DIR}/run.sh.bak"])
    dash = FakeDashboard()
    opts = rm.parse_trigger_args(f"force cells={SKILL}/cursor/trt-large")
    cells = rm.prepare_matrix(config, info, root, None, rm.Deps(urlopen=dash), opts)[2]
    assert [c.case for c in cells if c.is_job] == ["trt-large"]
    opts.cells.append("cursor/no-such-case")
    with pytest.raises(rm.OrchestrationError, match="matches no planned"):
        rm.prepare_matrix(config, info, root, None, rm.Deps(urlopen=dash), opts)


def test_case_definition_or_missing_helper_prevents_reuse_but_unrelated_commit_does_not(repo):
    root, _, info = repo
    old = result(info.head_sha, "trt-large", info.default_group)
    plan = rm.load_skill_plan(root, SKILL)

    def matches():
        head = run_info(head_sha=commit(root))
        return rm.resolve_skill_version(root, head, plan, [old]).matches(old, "trt-large")

    (root / "README.md").write_text("unrelated")
    assert matches()
    helper = root / rm.SKILLS_DIR / "common" / "install.sh"
    helper.unlink()
    assert not matches()
    helper.write_text("b")
    path = rm.eval_config_path(root, SKILL)
    path.write_text(path.read_text().replace('"prompt": "x"', '"prompt": "changed"'))
    assert not matches()


@pytest.mark.parametrize("env", [{"model": "old"}, {"image": "v1"}])
def test_changed_environment_cannot_reenter_through_anchoring_or_refresh(repo, env):
    root, config, info = repo
    stale = result(info.head_sha, "trt-large", info.default_group, **env)
    valid = result(info.head_sha, "trt-small", info.default_group)
    catalogs = {SKILL: [stale, valid]}
    opts = rm.parse_trigger_args("cells=cursor/trt-small")
    deps = rm.Deps(urlopen=FakeDashboard(catalogs))
    planned, _, cells, hits = rm.prepare_matrix(config, info, root, None, deps, opts)
    assert hits == 1 and cells[0].run_id == "trt-small"
    assert planned.group_for(SKILL) != info.default_group
    assert cells[1].state == rm.CellState.SKIPPED
    assert rm.refresh_from_catalog(cells, planned, catalogs) == 0
    assert not rm.find_run_result(catalogs[SKILL], planned, "trt-large", "cursor", started_at=FIXED_NOW)


@pytest.mark.parametrize("relative", ["SKILL.md", "eval/eval.config", "scripts/setup.py", "assets", "eval"])
def test_linked_candidate_files_and_directories_stop_before_catalog(repo, relative):
    root, config, info = repo
    path = root / rm.skill_dir(SKILL) / relative
    path.parent.mkdir(exist_ok=True)
    if path.is_dir():
        path.rename(root / "other")
    else:
        path.unlink(missing_ok=True)
    path.symlink_to(root / "other")
    dash = FakeDashboard()
    with pytest.raises(rm.OrchestrationError, match="symlink"):
        rm.prepare_matrix(config, info, root, None, rm.Deps(urlopen=dash), rm.TriggerOptions())
    assert not dash.urls


def test_root_link_fails_even_for_direct_plan_load(tmp_path):
    outside, root = tmp_path / "other", tmp_path / "checkout"
    write_eval_config(outside, SKILL, ["linked"])
    skills = root / rm.SKILLS_DIR
    skills.parent.mkdir(parents=True)
    skills.symlink_to(outside / rm.SKILLS_DIR)
    with pytest.raises(rm.OrchestrationError, match="symlink"):
        rm.validate_skill_sources(root)
    with pytest.raises(rm.OrchestrationError, match="symlink"):
        rm.load_skill_plan(root, SKILL)


@pytest.mark.parametrize("relative", ["SKILL.md", "eval/eval.config"])
def test_oversized_definition_rejected_before_read(repo, relative):
    root, _, _ = repo
    with (root / rm.skill_dir(SKILL) / relative).open("wb") as fh:
        fh.truncate(rm.MAX_DEFINITION_BYTES + 1)
    with pytest.raises(rm.OrchestrationError, match="4 MiB"):
        rm.validate_skill_sources(root)


@pytest.mark.parametrize("ids", [["../bad"], ["unsafe\n::debug::text"], ["a" * 201], [42], ["same", "same"], []])
def test_unsafe_ids_never_reach_logs_or_catalog(tmp_path, capsys, ids):
    write_eval_config(tmp_path, SKILL, ids)
    with pytest.raises(rm.OrchestrationError):
        rm.load_skill_plan(tmp_path, SKILL)
    with pytest.raises(rm.OrchestrationError):
        rm.targets_in_paths([f"{rm.SKILLS_DIR}/unsafe\n::debug::text/SKILL.md"])
    assert not capsys.readouterr().out
