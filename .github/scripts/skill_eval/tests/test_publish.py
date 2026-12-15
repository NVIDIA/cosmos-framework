# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Cross the real matrix -> artifact -> trusted publisher boundary without credentials or GPU access."""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import Mock

import publish
import pytest
import run_matrix as m


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    info = m.RunInfo(
        "owner/example", "https://github.com", 7, "f" * 40, "add-skill", "22", "1", "https://results.example.org"
    )
    case = m.Cell("example", "cursor", "demo")
    plan = m.plan_to_dict(
        info, [m.SkillPlan(case.skill, [case.case])], [case], [case.backend], m.utc_now(), m.TriggerOptions()
    )
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    for k, v in dict(
        GITHUB_REPOSITORY=info.repo,
        GITHUB_SERVER_URL=info.server_url,
        PR_NUMBER="7",
        HEAD_SHA=info.head_sha,
        GITHUB_RUN_ID="22",
        GITHUB_RUN_ATTEMPT="1",
        COSMOS_SKILL_EVAL_DASHBOARD=info.dashboard,
        PLAN_SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
        PLAN_ATTEMPT="1",
    ).items():
        monkeypatch.setenv(k, v)
    api = Mock()
    api.get_pull.return_value = {"state": "open", "head": {"repo": {"full_name": info.repo}, "sha": info.head_sha}}
    api.list_issue_comments.return_value = []
    case.status, case.first_attempt, case.state, case.run_id = "PASS", "FAIL", m.CellState.DONE, "demo-run"
    case.url = info.dashboard + "/runs/demo-run/"
    result = m.write_cell_result(tmp_path / ("cell-" + case.name), info, case)
    return api, path, result


def post(bundle, final=True):
    api, path, _ = bundle
    info, data = publish.read_plan(path, os.environ)
    publish.publish(api, info, data, path.parent if final else None)


def test_retry_and_bot_ownership(bundle, monkeypatch):
    api, _, _ = bundle
    post(bundle, False)
    body = api.create_issue_comment.call_args.args[1]
    assert "⏳" in body
    bot = {"user": {"login": "github-actions[bot]", "type": "Bot"}, "body": body, "id": 7}
    api.list_issue_comments.return_value = [dict(bot, id=9, user={"login": "attacker", "type": "User"}), bot]
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    post(bundle)
    cid, final = api.update_issue_comment.call_args.args
    assert cid == 7 and "[🟡](https://results.example.org/runs/demo-run/)" in final
    bot["body"] = final
    post(bundle)
    post(bundle, False)
    assert api.create_issue_comment.call_count == api.update_issue_comment.call_count == 1


def test_denied_then_retry(bundle):
    api, _, _ = bundle
    api.create_issue_comment.side_effect = m.GitHubApiError(403, "denied")
    with pytest.raises(m.GitHubApiError):
        post(bundle, False)
    api.create_issue_comment.side_effect = None
    post(bundle)
    assert "🟡" in api.create_issue_comment.call_args.args[1]


def test_newer_run_and_forged_marker(bundle):
    api, _, _ = bundle
    post(bundle)
    body = api.create_issue_comment.call_args.args[1]
    api.list_issue_comments.return_value = [{"id": 44, "user": {"type": "User", "login": "contributor"}, "body": body}]
    post(bundle)
    assert api.create_issue_comment.call_count == 2
    api.list_issue_comments.return_value = [
        {"id": 45, "user": {"type": "Bot", "login": "github-actions[bot]"}, "body": body.replace("run:22|", "run:23|")}
    ]
    post(bundle)
    api.update_issue_comment.assert_not_called()
    assert api.create_issue_comment.call_count == 2


@pytest.mark.parametrize(
    "key",
    [
        "HEAD_SHA",
        "PR_NUMBER",
        "GITHUB_RUN_ID",
        "PLAN_ATTEMPT",
        "GITHUB_REPOSITORY",
        "GITHUB_SERVER_URL",
        "COSMOS_SKILL_EVAL_DASHBOARD",
        "PLAN_SHA256",
    ],
)
def test_plan_identity(bundle, monkeypatch, key):
    monkeypatch.setenv(key, "mismatch")
    with pytest.raises(ValueError):
        post(bundle)
    assert not bundle[0].mock_calls


@pytest.mark.parametrize(
    "key",
    [
        "repo",
        "pr_number",
        "run_id",
        "run_attempt",
        "head_sha",
        "skill",
        "backend",
        "case",
        "label",
        "schema",
        "url",
        "status",
        "state",
        "dashboard_run_id",
    ],
)
def test_result_identity(bundle, key):
    api, _, path = bundle
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **{key: "https://other.invalid/) @untrusted"})))
    with pytest.raises(ValueError):
        post(bundle)
    api.create_issue_comment.assert_not_called()


def test_missing_or_oversized(bundle):
    api, _, path = bundle
    path.write_bytes(b" " * 32769)
    with pytest.raises(ValueError):
        post(bundle)
    api.create_issue_comment.assert_not_called()
    path.unlink()
    with pytest.raises(ValueError, match="without result"):
        post(bundle)
    assert "⚠️" in api.create_issue_comment.call_args.args[1]


def test_stale_head_and_foreign_repo(bundle):
    api, _, _ = bundle
    head = api.get_pull.return_value["head"]
    for key, replacement in (("sha", "1" * 40), ("repo", {"full_name": "fork/example"})):
        old = head[key]
        head[key] = replacement
        with pytest.raises(m.OrchestrationError):
            post(bundle)
        head[key] = old
    api.create_issue_comment.assert_not_called()


def test_no_workflow_tokens_in_launcher(bundle):
    _, path, _ = bundle
    info, _ = publish.read_plan(path, os.environ)
    keys = ["GH_TOKEN", "GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN", "GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_PATH"]
    result = m.build_launcher_env(dict.fromkeys(keys, "discard"), info, {}, Path("event"))
    assert all(key not in result for key in keys)


def test_first_attempt_is_per_arm():
    report = {
        "cases": [
            {
                "case_id": "demo",
                "backends": [
                    {"backend": "cursor", "execution": {"first_attempt": "FAIL"}},
                    {"backend": "claude", "first_attempt": "PASS"},
                ],
            }
        ]
    }
    assert m.first_attempt(report, "demo", "cursor") == "FAIL"
    assert m.first_attempt(report, "demo", "claude") == "PASS"
    assert m.first_attempt(report, "another", "cursor") is None


def test_backend_failure_boundaries(bundle):
    api, path, _ = bundle
    info, _ = publish.read_plan(path, os.environ)

    def job(at, result="failure", backend="cursor"):
        return dict(name=f"cell: skill/{backend}/case{at}", conclusion=result, run_attempt=1, completed_at=str(at))

    api.list_run_jobs.return_value = [job(2), job(1), job(3, "success", "codex")]
    with pytest.raises(m.OrchestrationError, match="infrastructure"):
        m.check_backend_health(api, info, "cursor", "1")
    m.check_backend_health(api, info, "codex", "1")
    m.check_backend_health(api, info, "cursor", "2")
    api.list_run_jobs.return_value.append(job(4, "success"))
    m.check_backend_health(api, info, "cursor", "1")


def test_read_only_matrix_emits_artifacts_without_comment(tmp_path, monkeypatch, capsys):
    import test_run_matrix as fixture

    checkout = tmp_path / "candidate"
    checkout.mkdir()
    fixture.write_eval_config(checkout, fixture.SKILL, ["hello"])
    config = fixture.write_config(tmp_path, tmp_path / "launcher")
    github = fixture.FakeGitHub()
    github.pr["head"]["repo"] = {"full_name": fixture.REPO}
    github.pr["state"] = "open"
    env = fixture.plan_env(tmp_path, GITHUB_SERVER_URL="https://github.com")
    deps = fixture.make_deps(env, github, fixture.FakeDashboard({}))
    plan = tmp_path / "plan.json"
    common = ["--checkout", str(checkout), "--config", str(config), "--defer-publish"]
    monkeypatch.setattr(m, "git_head", lambda checkout: "0" * 40)
    assert m.main(["plan", *common, "--plan-out", str(plan)], deps) != 0
    monkeypatch.setattr(m, "git_head", lambda checkout: fixture.SHA)
    assert m.main(["plan", *common, "--plan-out", str(plan)], deps) == 0
    results = tmp_path / "results"
    args = [
        "cell",
        *common,
        "--plan",
        str(plan),
        "--skill",
        fixture.SKILL,
        "--case",
        "hello",
        "--backend",
        "cursor",
        "--fake-launcher",
        "--results-dir",
        str(results),
    ]
    assert m.main(args, deps) == 0
    (result,) = results.glob("*.json")
    assert json.loads(result.read_bytes())["head_sha"] == fixture.SHA
    assert all(method == "GET" for method, _, _ in github.calls)

    # A launcher failure is useful on the runner, but private text in its output cannot reach an artifact.
    def bad_launcher(cell, output_dir, log_path, *args):
        log_path.write_text(f"{m.KEY_PROVENANCE_PREFIX} DO-NOT-LOG\nDO-NOT-LOG\n")
        return 1

    monkeypatch.setattr(m, "fake_launch", bad_launcher)
    assert m.main(args, deps) == 1
    assert "DO-NOT-LOG" not in result.read_text()
    assert json.loads(result.read_bytes())["state"] == "error"
    assert "DO-NOT-LOG" not in "".join(capsys.readouterr())

    # During a long wait the contributor might have force-pushed.
    def stale(*args):
        github.pr["head"]["sha"] = "9" * 40
        return True

    result.unlink()
    monkeypatch.setattr(m, "wait_for_docker", stale)
    assert m.main(args, deps) != 0
    assert not result.exists()
    assert "updated since the gate" in "".join(capsys.readouterr())


def test_untrusted_published_json(bundle):
    _, plan, _ = bundle
    info, _ = publish.read_plan(plan, os.environ)
    cell = m.Cell("skill", "case", "cursor", m.CellState.DONE, "PASS", "https://other.invalid/result")
    cell.run_id, cell.created_at, cell.reason = "run-id", "injected", "injected"
    m.public_result(info, cell)
    assert cell.state == m.CellState.ERROR
    assert not any((cell.url, cell.created_at, cell.run_id, cell.status))
    assert "injected" not in cell.reason


def test_model_probe_is_host_owned_and_receives_no_tokens(monkeypatch):
    config = m.Config(
        ["cursor"], "test-image", "https://example.org", Path("/unused"), Path("/unused"), cursor_model="pin"
    )
    run = Mock()
    monkeypatch.setattr(m.subprocess, "run", run)
    m.probe_route(config, "cursor", {})
    run.assert_not_called()
    key = "COSMOS_SKILL_EVAL_ROUTE_PROBE"
    with pytest.raises(m.OrchestrationError):
        m.probe_route(config, "cursor", {key: "candidate/route"})
    probe = str(Path("/usr/bin/true").resolve())
    m.probe_route(config, "cursor", {key: probe, "GH_TOKEN": "private"})
    assert run.call_args.args[0] == [probe, "cursor", "pin", "test-image"]
    assert set(run.call_args.kwargs["env"]) == {"PATH"}
    run.side_effect = m.subprocess.TimeoutExpired("probe", 45)
    with pytest.raises(m.OrchestrationError, match="route unavailable"):
        m.probe_route(config, "cursor", {key: probe})
