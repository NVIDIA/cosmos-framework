# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Hosted publisher for the distributed workflow. No candidate checkout or dashboard network access."""

import argparse
import base64
import hashlib
import json
import os
import re
import zlib
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import run_matrix as matrix


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,199}", value), "Unsafe identifier")
    return value


def read_plan(path, env):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 4 * 1024**2, "Invalid plan file")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == env["PLAN_SHA256"], "Plan digest mismatch")
    plan = json.loads(raw)
    info, _, _, backends, _, _ = matrix.plan_from_dict(plan)
    require(
        info.repo == env["GITHUB_REPOSITORY"]
        and info.server_url == env["GITHUB_SERVER_URL"]
        and not info.dashboard
        and info.run_id.isdigit()
        and str(info.pr_number) == env["PR_NUMBER"]
        and info.head_sha == env["HEAD_SHA"]
        and info.run_id == env["GITHUB_RUN_ID"]
        and info.run_attempt == env["PLAN_ATTEMPT"]
        and 0 < int(info.run_attempt) <= int(env["GITHUB_RUN_ATTEMPT"]),
        "Plan does not belong to this repository, PR, head, run and plan attempt",
    )
    require(backends and len(set(backends)) == len(backends) <= 12, "Invalid backend list")
    for backend in backends:
        identifier(backend)
    require(len(plan["cells"]) <= 4096, "Unexpected matrix size")
    return info, plan


def outcome(record):
    """Only report IDs and normalized verdicts cross the runner boundary."""
    status = record["status"]
    require(status in matrix.KNOWN_STATUSES, "Invalid cell verdict")
    run = identifier(record["dashboard_run_id"])
    require(not record.get("url"), "Unexpected report URL")
    mark = {"FAIL": "🔴", "ERROR": "💥", "NO-REPORT": "⚠️", "PARTIAL": "🟠"}.get(status)
    if status == "PASS":
        mark = {"PASS": "🟢", "FAIL": "🟡", None: "✅"}[record.get("first_attempt")]
    return status, mark, run


class JobAttempt(NamedTuple):
    number: int
    started: int | None


def latest_job_attempts(api, info):
    """A report retry can reuse a cell only until that particular GPU job runs again."""
    attempts = {}
    for job in api.list_run_jobs(info.run_id, all_attempts=True):
        name = job.get("name", "")
        if not name.startswith(matrix.JOB_NAME_PREFIX):
            continue
        attempt = job.get("run_attempt")
        require(type(attempt) is int and attempt > 0, "Missing GPU job attempt")
        # Partial retries copy unchanged jobs with a new run_attempt and the original timestamps.
        # Such a record was created *after* its work completed. Keep the actual producer instead.
        if job.get("completed_at") and (job.get("created_at") or "") > job["completed_at"]:
            continue
        if attempt >= int(info.run_attempt):
            label = name.removeprefix(matrix.JOB_NAME_PREFIX)
            if label not in attempts or attempt > attempts[label].number:
                started = matrix.parse_created_at(job.get("started_at") or job.get("created_at"))
                attempts[label] = JobAttempt(attempt, int(started.timestamp()) if started else None)
    return attempts


def result(info, cell, directory, attempts=None):
    if cell["state"] in ("cached", "exhausted"):
        return outcome(cell)
    if cell["state"] == "skipped":
        return "skipped", "—", None
    require(cell["state"] == "queued", "Unexpected initial cell state")
    if directory is None:
        return "queued", "⏳", None
    key = tuple(cell[k] for k in ("skill", "backend", "case"))
    name = "-".join(key)
    path = directory / ("cell-" + name) / (name + ".json")
    if not path.exists():
        return "missing", "⚠️", None
    require(
        path.is_file() and not path.is_symlink() and not path.parent.is_symlink() and path.stat().st_size <= 32 * 1024,
        "Invalid cell result file",
    )
    r = json.loads(path.read_bytes())
    # A failed preflight cannot overwrite an earlier artifact. Never credit that older verdict.
    expected = JobAttempt(int(info.run_attempt), None) if attempts is None else attempts.get("/".join(key))
    if expected is None or r.get("job_attempt") != str(expected.number):
        return "missing", "⚠️", None
    require(
        r["schema"] == matrix.RESULT_SCHEMA
        and r["label"] == "/".join(key)
        and tuple(r[k] for k in ("skill", "backend", "case")) == key
        and r["repo"] == info.repo
        and r["pr_number"] == info.pr_number
        and r["head_sha"] == info.head_sha
        and r["run_id"] == info.run_id
        and r["run_attempt"] == info.run_attempt,
        "Cell result does not belong to this plan",
    )
    if r["state"] == "error":
        return "error", "💥", None
    require(r["state"] == "done", "Invalid cell state")
    return outcome(r)


class Row(NamedTuple):
    # Selected jobs own the cell from announcement through completion, even if a
    # different run reuses an older catalog entry in the meantime.
    started: int
    producer: int
    attempt: int
    status: str
    mark: str
    report: str | None
    group: str


def newer(new, old):
    if old is None or old.status == "skipped":
        return True
    if new.status == "skipped":
        return False
    if matrix.comparable_producers((new.producer, new.attempt), (old.producer, old.attempt)):
        # An older workflow finishing last can update its own cells, never a newer selection.
        return (new.producer, new.attempt, new.status != "queued") >= (
            old.producer,
            old.attempt,
            old.status != "queued",
        )
    # Protect an undated retry with no report. An undated cached report can yield to a dated one.
    if new.producer and not new.started and not new.report:
        return True
    if old.producer and not old.started and not old.report:
        return False
    if new.report and new.report == old.report:
        return (new.producer, new.attempt) > (old.producer, old.attempt)
    return (new.started, new.producer, new.attempt) > (old.started, old.producer, old.attempt)


def environment(info):
    # The comment marker already binds the repository, PR and exact head (including shared inputs).
    key = [info.head_sha, info.image, info.codex_model, info.cursor_model]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def read_rows(body, info):
    """Read only the bot's normalized state for this head and evaluator. Never reuse comment text."""
    match = re.search(r"^<!-- eval-rows-v1:([A-Za-z0-9+/=]+) -->$", body, re.MULTILINE)
    if not match:
        return {}
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(match[1], validate=True), 2 * 1024**2)
    require(decoder.eof and not decoder.unused_data, "Invalid comment state")
    key, rows = json.loads(raw)
    if key != environment(info):
        return {}
    return {label: Row(*row) for label, row in rows.items()}


def row_marker(info, rows):
    # Keep hundreds of report IDs within GitHub's comment limit without truncating a table.
    data = json.dumps([environment(info), rows], separators=(",", ":")).encode()
    return "<!-- eval-rows-v1:" + base64.b64encode(zlib.compress(data)).decode() + " -->"


def render(info, plan, directory, previous, attempts=None, *, prior=None, owner=None):
    rows = {}
    names = set()
    missing = 0
    for cell in plan["cells"]:
        name = tuple(identifier(cell[k]) for k in ("skill", "backend", "case"))
        require(name[1] in plan["backends"] and "-".join(name) not in names, "Invalid or duplicate cell")
        names.add("-".join(name))
        label = "/".join(name)
        status, mark, run = result(info, cell, directory, attempts)
        missing += status == "missing"
        selected = cell["state"] == "queued"
        date = matrix.parse_created_at(plan["started_at"] if selected else cell.get("created_at"))
        started = int(date.timestamp()) if date else 0
        producer, attempt = int(info.run_id), int(info.run_attempt)
        if not selected:
            producer, attempt = matrix.workflow_producer(cell.get("source_run_id"), cell.get("source_run_attempt"))
        elif attempts is not None:
            job = attempts.get(label)
            if job is None or job.number > attempt:
                # A preflight failure can leave an older PASS in both the artifact store and
                # a concurrent plan's cache. Order the retry by its own job, not the plan.
                started = (job.started or 0) if job else 0
                attempt = job.number if job else int(os.environ["GITHUB_RUN_ATTEMPT"])
        group = identifier(info.group_for(name[0]))
        row = Row(started, producer, attempt, status, mark, run, group)
        old = (prior or {}).get(label)
        rows[label] = row if newer(row, old) else old._replace(group=group)
    if owner:
        # The newest run keeps its heading and selection. Late completions can fill its rows.
        rows = {key: rows.get(key, value)._replace(group=value.group) for key, value in prior.items()}
        info = replace(info, run_id=owner[0], run_attempt=owner[2])
    groups = {}
    group_ids = {}
    counts = Counter()
    for label, row in rows.items():
        skill, backend, case = (identifier(part) for part in label.split("/"))
        require(backend in plan["backends"], "Unknown backend")
        require(row.status in (*matrix.KNOWN_STATUSES, "skipped", "queued", "missing", "error"), "Invalid status")
        require(row.mark in ("—", "⏳", "⚠️", "💥", "🟢", "🟡", "✅", "🔴", "🟠"), "Invalid marker")
        group_ids[skill] = identifier(row.group)
        counts[row.status] += 1
        text = row.mark + (f" `{identifier(row.report)}`" if row.report else "")
        groups.setdefault(skill, {}).setdefault(case, {})[backend] = text
    phase = "Plan" if directory is None and not owner else "Results"
    lines = [
        info.marker,
        info.owner_line,
        f"### Skill eval · {phase} · [`{info.sha7}`]({info.commit_url})",
        f"[Workflow and live progress]({info.run_url})",
        "",
        " · ".join(f"{n} {status}" for status, n in sorted(counts.items())) or "No runnable cases.",
        "",
        "🟢 First attempt · 🟡 After correction · ✅ Pass without attempt data · 🔴 Fail · 🟠 Partial · ⚠️ No report · 💥 Error · — Outside selection",
        "",
        "Use the group and report IDs in the evaluation dashboard if you have access.",
    ]
    omitted = [identifier(p["name"]) for p in plan["plans"] if p.get("skipped_reason")]
    if omitted:
        lines += ["", "Not evaluated (skill or eval.config absent) · " + ", ".join(f"`{s}`" for s in omitted)]
    if previous:
        lines.extend(
            [
                "",
                "Previous runs · "
                + " · ".join(f"[{n}]({info.server_url}/{info.repo}/actions/runs/{n})" for n in previous[:10]),
            ]
        )
    overview = []
    tables = []
    for skill, cases in groups.items():
        heading = f"`{skill}` · group `{group_ids[skill]}`"
        overview.append("- " + heading)
        tables.extend(
            [
                "",
                "#### " + heading,
                "",
                "| Case | " + " | ".join(plan["backends"]) + " |",
                "|---|" + ":---:|" * len(plan["backends"]),
            ]
        )
        for case, cells in cases.items():
            tables.append(f"| `{case}` | " + " | ".join(cells.get(b, "—") for b in plan["backends"]) + " |")
    marker = row_marker(info, rows)
    body = "\n".join(lines + tables + [marker])
    if len(body.encode()) > matrix.MAX_BODY_CHARS:
        body = "\n".join(lines + ["", "See the workflow artifacts for individual report IDs."] + overview + [marker])
    require(len(body.encode()) <= matrix.MAX_BODY_CHARS, "Comment exceeds GitHub size limit")
    return body, missing


def public_comment(info, body):
    """Last check on rendered output. Only this repository's Actions and commit URLs are public."""
    allowed = (
        re.escape(f"{info.server_url}/{info.repo}/") + r"(?:actions/runs/\d+(?:/attempts/\d+)?|commit/[a-f0-9]{40})"
    )
    stripped = re.sub(allowed + r"(?=\))", "", body)
    if "://" in stripped or "](//" in stripped or re.search(r"\.(?:internal|local|corp|nvidia\.com)\b", stripped, re.I):
        return "\n".join([info.marker, info.owner_line, "### Skill eval", f"[Workflow and results]({info.run_url})"])
    return body


def publish(api, info, plan, results):
    # Both hosted writers share one concurrency group. Never trust a marker pasted by a contributor.
    comments = [
        c
        for c in api.list_issue_comments(info.pr_number)
        if c.get("user", {}).get("login") == "github-actions[bot]"
        and c["user"].get("type") == "Bot"
        and info.is_pr_marker(c.get("body"))
    ]
    current = [c for c in comments if c["body"].splitlines()[0] == info.marker]
    require(len(current) <= 1, "Multiple bot comments for the same head")
    previous = set()
    prior = {}
    newer_owner = None
    for comment in comments:
        owner = matrix.parse_owner(comment["body"])
        if not owner or not owner[0].isdigit() or not owner[2].isdigit():
            continue
        if comment in current:
            prior = read_rows(comment["body"], info)
            if (int(owner[0]), int(owner[2])) > (int(info.run_id), int(info.run_attempt)):
                if results is None or not prior:
                    return
                newer_owner = owner
            if (
                owner[0] == info.run_id
                and owner[2] == info.run_attempt
                and results is None
                and "### Skill eval · Results" in comment["body"]
            ):
                return
        if owner[0] != info.run_id:
            previous.add(int(owner[0]))
        previous.update(
            int(n)
            for n in re.findall(
                r"\[(\d+)\]\(https://github\.com/" + re.escape(info.repo) + r"/actions/runs/\1\)", comment["body"]
            )
        )
    attempts = None
    if results is not None and os.environ["GITHUB_RUN_ATTEMPT"] != info.run_attempt:
        attempts = latest_job_attempts(api, info)
    if newer_owner:
        previous.discard(int(newer_owner[0]))
        previous.add(int(info.run_id))
    body, missing = render(
        info, plan, results, sorted(previous, reverse=True), attempts, prior=prior, owner=newer_owner
    )
    if newer_owner and read_rows(body, info) == prior and not missing:
        return
    matrix.check_current_pull(api, info, os.environ)
    body = public_comment(info, body)
    if current:
        if current[0]["body"] != body:
            api.update_issue_comment(current[0]["id"], body)
    else:
        # A lost response may hide a successful POST. A job retry always re-lists before creating.
        api.create_issue_comment(info.pr_number, body, retries=1)
    if missing:
        raise ValueError(f"{missing} selected jobs without result artifacts. Inspect the corresponding jobs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    info, plan = read_plan(args.plan, os.environ)
    api = matrix.GitHubApi(os.environ["GITHUB_SERVER_URL"], os.environ["GITHUB_REPOSITORY"], os.environ["GH_TOKEN"])
    publish(api, info, plan, args.results)


if __name__ == "__main__":
    main()
