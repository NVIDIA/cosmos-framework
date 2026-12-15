# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Hosted publisher for the distributed workflow. No candidate checkout or dashboard network access."""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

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
        and info.dashboard == env["COSMOS_SKILL_EVAL_DASHBOARD"].rstrip("/")
        and re.fullmatch(r"https?://[\w.:-]+(?:/[\w.-]+)*", info.dashboard)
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


def outcome(info, record):
    """Only publish normalized verdicts and exact links to the configured dashboard. Never echo launcher output."""
    status = record["status"]
    require(status in matrix.KNOWN_STATUSES, "Invalid cell verdict")
    run = identifier(record["dashboard_run_id"])
    url = f"{info.dashboard}/runs/{run}/"
    require(record.get("url") in (url, url[:-1]), "Unexpected report URL")
    mark = {"FAIL": "🔴", "ERROR": "💥", "NO-REPORT": "⚠️", "PARTIAL": "🟠"}.get(status)
    if status == "PASS":
        mark = {"PASS": "🟢", "FAIL": "🟡", None: "✅"}[record.get("first_attempt")]
    return status, f"[{mark}]({url})"


def result(info, cell, directory):
    if cell["state"] in ("cached", "exhausted"):
        return outcome(info, cell)
    if cell["state"] == "skipped":
        return "skipped", "—"
    require(cell["state"] == "queued", "Unexpected initial cell state")
    if directory is None:
        return "queued", "⏳"
    key = tuple(cell[k] for k in ("skill", "backend", "case"))
    name = "-".join(key)
    path = directory / ("cell-" + name) / (name + ".json")
    if not path.exists():
        return "missing", "⚠️"
    require(
        path.is_file() and not path.is_symlink() and not path.parent.is_symlink() and path.stat().st_size <= 32 * 1024,
        "Invalid cell result file",
    )
    r = json.loads(path.read_bytes())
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
        return "error", "💥"
    require(r["state"] == "done", "Invalid cell state")
    return outcome(info, r)


def render(info, plan, directory, previous):
    groups = {}
    names = set()
    counts = Counter()
    for cell in plan["cells"]:
        skill, backend, case = (identifier(cell[k]) for k in ("skill", "backend", "case"))
        name = (skill, backend, case)
        require(backend in plan["backends"] and "-".join(name) not in names, "Invalid or duplicate cell")
        names.add("-".join(name))
        status, text = result(info, cell, directory)
        counts[status] += 1
        groups.setdefault(skill, {}).setdefault(case, {})[backend] = text
    phase = "Plan" if directory is None else "Results"
    lines = [
        info.marker,
        info.owner_line,
        f"### Skill eval · {phase} · [`{info.sha7}`]({info.commit_url})",
        f"[Workflow and live progress]({info.run_url})",
        "",
        " · ".join(f"{n} {status}" for status, n in sorted(counts.items())) or "No runnable cases.",
        "",
        "🟢 First attempt · 🟡 After correction · ✅ Pass without attempt data · 🔴 Fail · 🟠 Partial · ⚠️ No report · 💥 Error · — Outside selection",
    ]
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
        identifier(info.group_for(skill))
        heading = f"[`{skill}`]({info.group_url(skill)})"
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
        for case, row in cases.items():
            tables.append(f"| `{case}` | " + " | ".join(row.get(b, "—") for b in plan["backends"]) + " |")
    body = "\n".join(lines + tables)
    if len(body.encode()) > matrix.MAX_BODY_CHARS:
        body = "\n".join(lines + ["", "Full tables are available in the linked groups."] + overview)
    require(len(body.encode()) <= matrix.MAX_BODY_CHARS, "Comment exceeds GitHub size limit")
    return body, counts["missing"]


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
    for comment in comments:
        owner = matrix.parse_owner(comment["body"])
        if not owner or not owner[0].isdigit():
            continue
        if comment in current:
            if int(owner[0]) > int(info.run_id):
                print("Superseded run, leaving newer results alone")
                return
            if owner[0] == info.run_id and results is None and "### Skill eval · Results" in comment["body"]:
                return
        if owner[0] != info.run_id:
            previous.add(int(owner[0]))
        previous.update(
            int(n)
            for n in re.findall(
                r"\[(\d+)\]\(https://github\.com/" + re.escape(info.repo) + r"/actions/runs/\1\)", comment["body"]
            )
        )
    body, missing = render(info, plan, results, sorted(previous, reverse=True))
    matrix.check_current_pull(api, info, os.environ)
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
