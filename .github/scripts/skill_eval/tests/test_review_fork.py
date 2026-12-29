# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Static fork review using in-memory GitHub responses only."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import review_fork as rf

REPO = "NVIDIA/example"
HEAD = "a" * 40
UNTRUSTED = "::error::fork-controlled text"
CASE = {"id": "example", "prompt": UNTRUSTED, "expected_outcome": UNTRUSTED}
RAW = json.dumps({"gpus": 4, "evals": [CASE, dict(CASE, id="cpu", gpus=0)]}).encode()
BLOB = hashlib.sha1(f"blob {len(RAW)}\0".encode() + RAW, usedforsecurity=False).hexdigest()


@pytest.fixture
def github(tmp_path, monkeypatch):
    summary = tmp_path / "summary"
    for key, value in {
        "GITHUB_REPOSITORY": REPO,
        "PR_NUMBER": "17",
        "HEAD_SHA": HEAD,
        "GITHUB_STEP_SUMMARY": str(summary),
        "GH_TOKEN": "fixture",
    }.items():
        monkeypatch.setenv(key, value)
    pr = {
        "number": 17,
        "state": "open",
        "head": {"repo": {"fork": True, "id": 2}, "sha": HEAD},
        "base": {"repo": {"full_name": REPO, "id": 1}, "sha": "b" * 40},
        "changed_files": 1,
    }
    files = [{"filename": ".agents/skills/demo/eval/eval.config", "status": "modified", "sha": BLOB}]
    api = MagicMock()
    monkeypatch.setattr(rf, "get", api)
    return api, pr, files, summary


@pytest.mark.parametrize("skills_dir", [".agents/skills", "skills"])
def test_paginated_review_only_reads_config_blobs(github, skills_dir, capsys):
    api, pr, files, summary = github
    root = f"{skills_dir}/{UNTRUSTED}"
    files[0].update(filename=root + "/eval/eval.config", raw_url="https://example.invalid/untrusted")
    files.append({"filename": root + "/SKILL.md", "status": "modified"})
    files.append({"filename": root + "old/eval/eval.config", "status": "removed"})
    files.extend({"filename": str(i), "status": "added"} for i in range(98))
    pr["changed_files"] = 101
    api.side_effect = [pr, files[:100], RAW, files[100:], pr]
    rf.main(["--skills-dir", skills_dir])
    result = summary.read_text()
    assert "| 101 | 1 | 1 | 2 | 1 | 4 |" in result
    assert "same-repository PR" in result and HEAD in result and UNTRUSTED not in result
    assert capsys.readouterr() == ("", "")
    assert [call.args[1] for call in api.call_args_list] == [
        "pulls/17",
        "pulls/17/files?per_page=100&page=1",
        f"git/blobs/{BLOB}",
        "pulls/17/files?per_page=100&page=2",
        "pulls/17",
    ]


@pytest.mark.parametrize("bad", ["closed", "same", "deleted", "stale", "moved", "incomplete", "truncated", "bad-blob"])
def test_fail_closed(github, bad):
    api, pr, files, summary = github
    if bad == "closed":
        pr["state"] = "closed"
    if bad == "same":
        pr["head"]["repo"]["id"] = 1
    if bad == "deleted":
        pr["head"]["repo"] = None
    if bad == "stale":
        pr["head"]["sha"] = "e" * 40
    if bad == "incomplete":
        pr["changed_files"] = 2
    if bad == "truncated":
        pr["changed_files"] = 3001
    final = dict(pr, base=dict(pr["base"], sha="f" * 40)) if bad == "moved" else pr
    api.side_effect = [pr, files, UNTRUSTED.encode() if bad == "bad-blob" else RAW, final]
    with pytest.raises(SystemExit) as failure:
        rf.main([])
    assert UNTRUSTED not in str(failure.value)
    assert not summary.exists()


@pytest.mark.parametrize("cases", [[], [CASE, CASE], [dict(CASE, gpus=True)], [dict(CASE, id="../bad")], [{}]])
def test_invalid_cases(github, cases):
    api, pr, files, _ = github
    raw = json.dumps({"evals": cases}).encode()
    files[0]["sha"] = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    api.side_effect = [pr, files, raw]
    with pytest.raises(SystemExit):
        rf.main([])


@pytest.mark.parametrize("prefix", [b'{"gpus":1,"gpus":4,', b'{"other":NaN,'])
def test_ambiguous_json_fails(github, prefix):
    api, pr, files, _ = github
    raw = prefix + RAW[1:]
    files[0]["sha"] = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    api.side_effect = [pr, files, raw, pr]
    with pytest.raises(SystemExit):
        rf.main([])


def test_grouped_configs_are_counted(github):
    api, pr, files, summary = github
    files[0]["filename"] = ".agents/skills/inference/serve/eval/eval.config"
    files.append(dict(files[0], filename=".agents/skills/optimizations/demo/eval/eval.config"))
    pr["changed_files"] = len(files)
    api.side_effect = [pr, files, RAW, RAW, pr]
    rf.main([])
    assert "| 2 | 2 | 0 | 4 | 2 | 4 |" in summary.read_text()


def test_malformed_grouped_config_fails_review(github):
    api, pr, files, _ = github
    files[0]["filename"] = ".agents/skills/optimizations/demo/eval/eval.config"
    raw = b'{"evals": []}'
    files[0]["sha"] = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    api.side_effect = [pr, files, raw, pr]
    with pytest.raises(SystemExit):
        rf.main([])


def test_standalone_and_reserved_group_roots(github, tmp_path):
    import run_matrix as rm

    assert rf.SKILL_GROUPS == rm.SKILL_GROUPS
    standalone = tmp_path / "review_fork.py"
    shutil.copy2(rf.__file__, standalone)
    assert subprocess.run([sys.executable, "-I", str(standalone), "--help"], capture_output=True).returncode == 0
    api, pr, files, summary = github
    for bad in (
        ".agents/skills/inference/eval/eval.config",
        ".agents/skills/optimizations/SKILL.md",
        *(f".agents/skills/{g}/{n}/eval/eval.config" for g in rf.SKILL_GROUPS for n in ("eval", *rf.SKILL_GROUPS)),
    ):
        api.reset_mock()
        files[0]["filename"] = bad
        api.side_effect = [pr, files, RAW, pr]
        with pytest.raises(SystemExit):
            rf.main([])
        assert api.call_count == 2
    for argv, batch, replies, expected in (
        (
            [],
            [
                {"filename": ".agents/skills/optimizations/README.md", "status": "modified"},
                {"filename": ".agents/skills/inference/optimizations/README.md", "status": "removed"},
                {"filename": ".agents/skills/inference/eval/eval.config", "status": "removed"},
            ],
            [pr],
            "| 3 | 0 | 1 | 0 | 0 | 0 |",
        ),
        (
            [],
            [
                {
                    "filename": ".agents/skills/inference/serve/eval/eval.config",
                    "previous_filename": ".agents/skills/inference/eval/eval.config",
                    "status": "renamed",
                    "sha": BLOB,
                }
            ],
            [RAW, pr],
            "| 1 | 1 | 1 | 2 | 1 | 4 |",
        ),
        (
            [],
            [{"filename": ".agents/skills/eval/eval/eval.config", "status": "modified", "sha": BLOB}],
            [RAW, pr],
            "| 1 | 1 | 0 | 2 | 1 | 4 |",
        ),
        (
            ["--skills-dir", "skills"],
            [{"filename": "skills/inference/eval/eval.config", "status": "modified", "sha": BLOB}],
            [RAW, pr],
            "| 1 | 1 | 0 | 2 | 1 | 4 |",
        ),
    ):
        summary.unlink(missing_ok=True)
        pr["changed_files"] = len(batch)
        api.side_effect = [pr, batch, *replies]
        rf.main(argv)
        assert expected in summary.read_text()


def test_no_config_changes_make_no_blob_requests(github):
    api, pr, files, summary = github
    files[0]["filename"] = UNTRUSTED
    api.side_effect = [pr, files, pr]
    rf.main([])
    assert "| 1 | 0 | 0 | 0 | 0 | 0 |" in summary.read_text()
    assert api.call_count == 3


@pytest.mark.parametrize("status", [200, 302, 404])
def test_bounded_response_and_no_redirect(monkeypatch, status):
    monkeypatch.setenv("GH_TOKEN", "fixture")
    transport = MagicMock()
    monkeypatch.setattr(rf.http.client, "HTTPSConnection", transport)
    response = transport.return_value.getresponse.return_value
    response.status = status
    response.read.return_value = b"x" * (rf.MAX_CONFIG + 1)
    with pytest.raises(ValueError):
        rf.get(REPO, f"git/blobs/{BLOB}", blob=True)
    transport.assert_called_once_with("api.github.com", timeout=10)
    transport.return_value.request.assert_called_once()
    if status == 200:
        response.read.assert_called_once_with(rf.MAX_CONFIG + 1)
    else:
        response.read.assert_not_called()
