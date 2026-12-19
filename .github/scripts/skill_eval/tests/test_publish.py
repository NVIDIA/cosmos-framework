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
    case = m.Cell("example", "demo", "cursor")
    plan = m.plan_to_dict(
        info, [m.SkillPlan(case.skill, [case.case])], [case], [case.backend], m.utc_now(), m.TriggerOptions()
    )
    m.public_plan(plan)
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
    api.list_run_jobs.return_value = [{"name": m.cell_job_name(case), "run_attempt": 1}]
    case.status, case.first_attempt, case.state, case.run_id = "PASS", "FAIL", m.CellState.DONE, "demo-run"
    case.url = info.dashboard + "/runs/demo-run/"
    m.public_result(info, case)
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
    assert cid == 7 and "🟡 `demo-run`" in final
    bot["body"] = final
    post(bundle)
    post(bundle, False)
    assert api.create_issue_comment.call_count == api.update_issue_comment.call_count == 1


def test_failed_gpu_retry_supersedes_previous_pass(bundle, monkeypatch):
    api, _, artifact = bundle
    post(bundle)
    original = api.create_issue_comment.call_args.args[1]
    assert "1 PASS" in original
    bot = {"user": {"login": "github-actions[bot]", "type": "Bot"}, "body": original, "id": 12}
    api.list_issue_comments.return_value = [bot]
    # Preflight failed before the GPU runner could replace the original artifact.
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    first = api.list_run_jobs.return_value[0]
    api.list_run_jobs.return_value.insert(0, dict(first, run_attempt=2, conclusion="failure"))
    with pytest.raises(ValueError, match="without result"):
        post(bundle)
    api.list_run_jobs.assert_called_once_with("22", all_attempts=True)
    assert json.loads(artifact.read_text())["job_attempt"] == "1"
    _, body = api.update_issue_comment.call_args.args
    assert "1 missing" in body and "1 PASS" not in body and "demo-run" not in body


def test_report_only_retry_after_gpu_retry(bundle, monkeypatch):
    api, _, artifact = bundle
    data = json.loads(artifact.read_text())
    data["job_attempt"] = "2"
    artifact.write_text(json.dumps(data))
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "3")
    # GitHub duplicates unchanged jobs under the new attempt, retaining their original execution times.
    fresh = dict(
        api.list_run_jobs.return_value[0],
        run_attempt=2,
        created_at="2026-01-01T01:00:00Z",
        completed_at="2026-01-01T01:05:00Z",
    )
    copy = dict(fresh, run_attempt=3, created_at="2026-01-01T01:06:00Z")
    api.list_run_jobs.return_value.extend([copy, fresh, dict(fresh, name="cell: example/codex/demo", run_attempt=3)])
    post(bundle)
    assert "1 PASS" in api.create_issue_comment.call_args.args[1]


def test_unknown_gpu_attempt_is_missing(bundle, monkeypatch):
    api, _, _ = bundle
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    api.list_run_jobs.return_value = []
    with pytest.raises(ValueError, match="without result"):
        post(bundle)
    assert "1 missing" in api.create_issue_comment.call_args.args[1]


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
    env = fixture.plan_env(tmp_path, GITHUB_SERVER_URL="https://github.com", GITHUB_RUN_ATTEMPT="1")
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
    env["GITHUB_RUN_ATTEMPT"] = "2"
    assert m.main(args, deps) == 0
    (result,) = results.glob("*.json")
    payload = json.loads(result.read_bytes())
    assert payload["head_sha"] == fixture.SHA
    assert payload["run_attempt"] == "1" and payload["job_attempt"] == "2"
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


@pytest.mark.parametrize("first_finisher", ["older", "newer"])
@pytest.mark.parametrize("announce", [True, False])
def test_overlap_reconciles_each_cell_in_either_order(bundle, first_finisher, announce, monkeypatch):
    from dataclasses import replace

    api, path, _ = bundle
    base, _ = publish.read_plan(path, os.environ)
    comments = api.list_issue_comments.return_value

    def create(_number, body, **_):
        comments.append({"user": {"login": "github-actions[bot]", "type": "Bot"}, "body": body, "id": 1})

    api.create_issue_comment.side_effect = create
    api.update_issue_comment.side_effect = lambda _id, body: comments[0].update(body=body)

    def run(who, final):
        older = who == "older"
        info = replace(base, run_id="21" if older else "22", group_override=who)
        monkeypatch.setenv("GITHUB_RUN_ID", info.run_id)
        hello, python = [m.Cell("example", case, "cursor") for case in ("hello", "python")]
        chosen, cached = (hello, python) if older else (python, hello)
        cached.state, cached.status = m.CellState.CACHED, "PASS"
        cached.run_id, cached.created_at = "old-pass", "2026-01-01T00:00:00Z"
        plan = m.plan_to_dict(info, [], [hello, python], ["cursor"], m.utc_now(), m.TriggerOptions())
        m.public_plan(plan)
        if final:
            chosen.state, chosen.status = m.CellState.DONE, "FAIL" if older else "PASS"
            chosen.run_id = "new-hello" if older else "new-python"
            m.write_cell_result(path.parent / ("cell-" + chosen.name), info, chosen)
        publish.publish(api, info, plan, path.parent if final else None)

    if announce:
        run("older", False)
    run("newer", False)
    if announce:
        assert "2 queued" in comments[0]["body"]
    run(first_finisher, True)
    run("older" if first_finisher == "newer" else "newer", True)
    body = comments[0]["body"]
    assert len(comments) == 1 and m.parse_owner(body)[0] == "22"
    assert "1 FAIL" in body and "1 PASS" in body and "old-pass" not in body
    assert "group `newer`" in body and "group `older`" not in body
    assert "🔴 `new-hello`" in body and "✅ `new-python`" in body


@pytest.mark.parametrize("mode", ["default", "rerun-failed"])
@pytest.mark.parametrize("reverse", [False, True])
def test_third_plan_keeps_newer_failure_despite_late_pass(bundle, mode, reverse):
    import test_run_matrix as fixture

    _, path, _ = bundle
    info, _ = publish.read_plan(path, os.environ)
    cell = m.Cell("example", "smoke-hello", "codex")
    # Run 22 finishes before 21. Both selected this cell on the same PR.
    late = fixture.catalog_run("late-pass", info.head_sha, cell.case, cell.backend, "PASS", "2026-01-01T01:08:00Z")
    fail = fixture.catalog_run("new-fail", info.head_sha, cell.case, cell.backend, "FAIL", "2026-01-01T01:05:00Z")
    late["source"] = {"github": fixture.github_run(info, run_id="21", run_attempt="3")}
    fail["source"] = {"github": fixture.github_run(info, run_id="22", run_attempt="2")}
    runs = [late, fail] if reverse else [fail, late]
    info = m.replace(info, run_id="23")
    options = m.TriggerOptions(mode=mode)
    m.apply_cache([cell], info, None, catalogs={cell.skill: runs}, options=options)
    assert cell.is_job == (mode == "rerun-failed")
    plan = m.plan_to_dict(info, [], [cell], [cell.backend], m.utc_now(), options)
    m.public_plan(plan)
    # The bot already recorded the newer workflow's FAIL in the live comment.
    failure = publish.Row(1, 22, 2, "FAIL", "🔴", "new-fail", info.default_group)
    assert not publish.newer(failure._replace(producer=21, attempt=3, status="PASS"), failure)
    body, _ = publish.render(info, plan, None, [], prior={cell.label: failure})
    row = publish.read_rows(body, info)[cell.label]
    if mode == "rerun-failed":
        assert (row.status, row.producer) == ("queued", 23)
    else:
        assert (row.status, row.report, row.producer, row.attempt) == ("FAIL", "new-fail", 22, 2)
        # Even a fresh comment must carry the original producer through the plan.
        fresh, _ = publish.render(info, plan, None, [])
        assert publish.read_rows(fresh, info)[cell.label] == row


@pytest.mark.parametrize("metadata", ["missing-attempt", "undated-actions", "missing-pr", "zero-pr"])
@pytest.mark.parametrize(("older", "newer"), [("PASS", "FAIL"), ("FAIL", "PASS")])
@pytest.mark.parametrize("reverse", [False, True])
def test_incomplete_catalog_metadata_agrees_with_live_comment_and_rerun_failed(bundle, metadata, older, newer, reverse):
    import test_run_matrix as fixture

    _, path, _ = bundle
    info, _ = publish.read_plan(path, os.environ)
    info = m.replace(info, run_id="23")
    first = fixture.catalog_run("first", info.head_sha, "demo", "cursor", older, "2026-01-01T01:05:00Z")
    last = fixture.catalog_run("last", info.head_sha, "demo", "cursor", newer, "2026-01-01T01:08:00Z")
    first["source"] = {"github": fixture.github_run(info, run_id="22", run_attempt="1")}
    last["source"] = {"github": fixture.github_run(info, run_id="22", run_attempt="2")}
    if metadata == "missing-attempt":
        del last["source"]["github"]["run_attempt"]
    elif metadata == "undated-actions":
        # An undated cached report must yield to a dated manual result.
        del first["created_at"]
        del last["source"]
    else:
        # A higher workflow ID without a matching PR is only evidence of equivalent content.
        last["source"]["github"]["run_id"] = "21"
        if metadata == "missing-pr":
            del first["source"]["github"]["pr_number"]
        else:
            first["source"]["github"]["pr_number"] = 0

    def render(runs, prior=None, mode="default"):
        cell = m.Cell("example", "demo", "cursor")
        options = m.TriggerOptions(mode=mode)
        m.apply_cache([cell], info, None, catalogs={cell.skill: runs}, options=options)
        plan = m.plan_to_dict(info, [], [cell], [cell.backend], m.utc_now(), options)
        m.public_plan(plan)
        body, _ = publish.render(info, plan, None, [], prior=prior)
        return cell, publish.read_rows(body, info)

    # Simulate a comment that already contains the first result when the catalog catches up.
    first_cell, prior = render([first])
    assert first_cell.status == older
    runs = [last, first] if reverse else [first, last]
    cell, current = render(runs, prior)
    row = current[cell.label]
    assert (cell.status, row.status, row.report) == (newer, newer, "last")
    # A late publisher with a stale catalog must not undo that update.
    _, stale = render([first], current)
    assert stale == current
    retry, rows = render(runs, prior, "rerun-failed")
    assert retry.is_job == (newer == "FAIL")
    assert rows[retry.label].status == ("queued" if retry.is_job else "PASS")


def test_partial_catalog_cannot_replace_newer_live_failure(bundle):
    import test_run_matrix as fixture

    _, path, _ = bundle
    info, _ = publish.read_plan(path, os.environ)
    info = m.replace(info, run_id="23")
    cell = m.Cell("example", "smoke-hello", "codex")
    late = fixture.catalog_run("late-pass", info.head_sha, cell.case, cell.backend, "PASS", "2026-01-01T01:08:00Z")
    late["source"] = {"github": fixture.github_run(info, run_id="21")}  # Different workflows can still be ordered.
    m.apply_cache([cell], info, None, catalogs={cell.skill: [late]})
    plan = m.plan_to_dict(info, [], [cell], [cell.backend], m.utc_now(), m.TriggerOptions())
    m.public_plan(plan)
    failure = publish.Row(1, 22, 1, "FAIL", "🔴", "new-fail", info.default_group)
    body, _ = publish.render(info, plan, None, [], prior={cell.label: failure})
    assert publish.read_rows(body, info)[cell.label] == failure


def test_unknown_attempt_respects_undated_preflight_failure_and_known_attempt_on_ties():
    retry = publish.Row(0, 22, 2, "missing", "⚠️", None, "group")
    cached = publish.Row(100, 22, 0, "PASS", "✅", "old-pass", "group")
    assert not publish.newer(cached, retry)
    assert publish.newer(retry, cached)
    known = publish.Row(100, 22, 1, "FAIL", "🔴", "known", "group")
    assert not publish.newer(cached, known)
    assert publish.newer(known, cached)
    assert publish.newer(cached._replace(started=101), known)
    assert not publish.newer(known, cached._replace(started=101))


def test_changed_configuration_or_newer_selection_wins(bundle):
    from dataclasses import replace

    _, path, _ = bundle
    info, plan = publish.read_plan(path, os.environ)
    body, _ = publish.render(info, plan, path.parent, [])
    assert not publish.read_rows(body, replace(info, cursor_model="different"))
    assert not publish.read_rows(body, replace(info, image="new-image"))
    assert not publish.read_rows(body, replace(info, head_sha="0" * 40))
    prior = publish.read_rows(body, info)
    old = prior["example/cursor/demo"]
    assert not publish.newer(old._replace(producer=15, status="FAIL"), old)
    assert publish.newer(old._replace(producer=25, status="queued"), old)
    assert publish.newer(old._replace(producer=0, report="newer", started=old.started + 1), old)


@pytest.mark.parametrize("override", [None, "https://private-reports.invalid"])
def test_dashboard_stays_off_public_surfaces(bundle, monkeypatch, capsys, override):
    import test_run_matrix as fixture

    api, path, artifact = bundle
    if override:
        monkeypatch.setenv("COSMOS_SKILL_EVAL_PUBLIC_DASHBOARD", override)
    info, _ = publish.read_plan(path, os.environ)
    info = m.replace(info, dashboard="https://private-reports.invalid")
    cached = m.Cell("example", "demo", "cursor")
    catalog = fixture.catalog_run("cached-result", info.head_sha, "demo", "cursor", "PASS", "2026-01-01T00:00:00Z")
    plans = [m.SkillPlan("example", ["demo"])]
    for options in (m.TriggerOptions(), m.TriggerOptions(cells=["cursor/other"])):
        m.apply_cache([cached], info, None, options=options, catalogs={"example": [catalog]})
        m.print_plan(plans, [cached], info)
        plan = m.plan_to_dict(info, plans, [cached], ["cursor"], m.utc_now(), options)
        m.public_plan(plan)
        assert cached.run_id == "cached-result"
        assert "private-reports.invalid" not in json.dumps(plan)
    post(bundle, False)
    post(bundle)
    for call in api.create_issue_comment.call_args_list:
        body = call.args[1]
        assert "group `ci-pr7-fffffff`" in body and "/actions/runs/22" in body
        assert "results.example.org" not in body and "private-reports.invalid" not in body
        assert "private-reports.invalid" not in str(publish.read_rows(body, info))
    assert "results.example.org" not in path.read_text() + artifact.read_text()
    assert "private-reports.invalid" not in "".join(capsys.readouterr())


@pytest.mark.parametrize("update", [True, False])
def test_prepublication_check_covers_both_writes(bundle, monkeypatch, update):
    api, _, _ = bundle
    if update:
        post(bundle, False)
        body = api.create_issue_comment.call_args.args[1]
        api.list_issue_comments.return_value = [
            {"user": {"login": "github-actions[bot]", "type": "Bot"}, "body": body, "id": 7}
        ]
    render = publish.render

    def unsafe(*args, **kwargs):
        text, missing = render(*args, **kwargs)
        return text + "\n[report](https://private-reports.invalid/runs/demo-run/)", missing

    monkeypatch.setattr(publish, "render", unsafe)
    post(bundle)
    body = (api.update_issue_comment if update else api.create_issue_comment).call_args.args[1]
    assert "private-reports.invalid" not in body and "/actions/runs/22" in body


def test_full_sized_matrix_keeps_last_row_and_bot_state(bundle):
    _, path, _ = bundle
    info, plan = publish.read_plan(path, os.environ)
    plan["backends"] = ["cursor", "codex", "opencode", "claude"]
    plan["cells"] = [
        dict(
            plan["cells"][0],
            case=f"example-{n}",
            backend=backend,
            state="cached",
            status="PASS",
            dashboard_run_id=hashlib.sha256(f"{n}/{backend}".encode()).hexdigest(),
        )
        for n in range(64)
        for backend in plan["backends"]
    ]
    body, missing = publish.render(info, plan, None, [])
    assert not missing and len(body.encode()) <= m.MAX_BODY_CHARS
    assert "256 PASS" in body and "example-63" in body
    assert len(publish.read_rows(body, info)) == 256


def test_mixed_valid_and_invalid_definitions_do_not_silently_drop_a_skill(tmp_path):
    import test_run_matrix as fixture

    fixture.write_eval_config(tmp_path, "good", ["hello"])
    fixture.write_eval_config(tmp_path, "broken", ["world"])
    m.eval_config_path(tmp_path, "broken").write_text('{"evals": [')
    with pytest.raises(m.OrchestrationError, match="broken/.*invalid JSON"):
        m.load_skill_plans(tmp_path, ["good", "broken"], smoke=False)


def test_gpu_pagination_reads_every_attempt():
    def transport(method, url, headers, data, timeout):
        assert "filter=all" in url
        page = 2 if "page=2&" in url else 1
        payload = {"total_count": 101, "jobs": [{"run_attempt": page}] * (100 if page == 1 else 1)}
        return 200, {}, json.dumps(payload).encode()

    api = m.GitHubApi("https://github.com", "owner/project", "unused", transport=transport)
    jobs = api.list_run_jobs("22", all_attempts=True)
    assert len(jobs) == 101 and jobs[-1]["run_attempt"] == 2


@pytest.mark.parametrize("retry_first", [False, True])
@pytest.mark.parametrize("job_start", [None, "2026-01-01T01:10:00Z"])
def test_retry_preflight_failure_also_invalidates_overlapping_cache(bundle, monkeypatch, retry_first, job_start):
    api, path, _ = bundle
    info, plan = publish.read_plan(path, os.environ)
    plan["started_at"] = "2026-01-01T01:00:00Z"
    first = api.list_run_jobs.return_value[0]
    api.list_run_jobs.return_value.append(dict(first, run_attempt=2, started_at=job_start, conclusion="failure"))
    attempts = publish.latest_job_attempts(api, info)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    cached = dict(
        plan["cells"][0], state="cached", status="PASS", dashboard_run_id="demo-run", created_at="2026-01-01T01:05:00Z"
    )
    prior = {}
    for retry in (retry_first, not retry_first):
        if retry:
            body, missing = publish.render(info, plan, path.parent, [], attempts, prior=prior)
            assert missing == 1
        else:
            body, _ = publish.render(
                m.replace(info, run_id="23"), dict(plan, cells=[cached]), path.parent, [], prior=prior
            )
        prior = publish.read_rows(body, info)
    assert "1 missing" in body and "1 PASS" not in body and "demo-run" not in body


@pytest.mark.parametrize("field", ["run_id", "group_id", "model"])
def test_drop_catalog_entry_containing_dashboard_host_before_logging(field, capsys):
    import test_run_matrix as fixture

    host = "private-reports.invalid"
    valid = fixture.catalog_run("good-id", fixture.SHA, "hello", "codex", "PASS", "2026-01-01T01:00:00Z")
    other = dict(valid, run_id="other-id")
    if field == "model":
        other["backends"] = [{"backend": "codex", "model": f"https://{host}/model"}]
    else:
        other[field] = host
    dashboard = fixture.FakeDashboard({"example": [valid, other]})
    assert m.fetch_catalog("https://" + host, "example", dashboard) == [valid]
    assert host not in "".join(capsys.readouterr())
