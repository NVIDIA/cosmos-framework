# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run the folding code shipped in the streaming patch."""

import logging
from pathlib import Path
import textwrap
from types import SimpleNamespace

import pytest


PATCH = Path(__file__).resolve().parents[1] / "patches/vllm/streaming-cosmos3.patch"


def _added_block(prefix):
    lines = PATCH.read_text().splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("+" + prefix)
    )
    result = []
    for line in lines[start:]:
        if not line.startswith("+") or (result and line.startswith("+    def ")):
            break
        result.append(line[1:])
    return "\n".join(result)


@pytest.fixture
def scheduler():
    namespace = {"Request": SimpleNamespace}
    source = (
        "class Scheduler:\n"
        + _added_block("    def _fold_keep_end(")
        + "\n"
        + _added_block("    def _fold_kept_output(")
    )
    exec(compile(source, str(PATCH), "exec"), namespace)
    instance = namespace["Scheduler"]()
    instance.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(hash_block_size=2)
    )
    return instance


def _session(retention, rejected=False):
    session = SimpleNamespace(
        streaming_retention=retention,
        fold_drop_uncomputed_tail=rejected,
        num_computed_tokens=3,
        num_prompt_tokens=2,
        prompt_token_ids=[100, 101],
        _all_token_ids=[100, 101, 10, 151645],
        _output_token_ids=[10, 151645],
        block_hashes=["prefix", "stale-tail"],
    )

    def update_block_hashes():
        session.hashed_tokens = tuple(session._all_token_ids)

    session.update_block_hashes = update_block_hashes
    return session


@pytest.mark.parametrize(
    "retention,rejected,expected",
    [
        (object(), False, [100, 101, 10]),
        (object(), True, [100, 101, 10]),
        (None, False, [100, 101, 10]),
        (None, True, [100, 101, 10]),
    ],
)
def test_fold_discards_tail_beyond_computed_boundary(
    scheduler, retention, rejected, expected
):
    session = _session(retention, rejected)

    scheduler._fold_kept_output(session)

    assert session.prompt_token_ids == expected
    assert session._all_token_ids == expected
    assert session.num_prompt_tokens == len(expected)
    assert session.num_computed_tokens == 3
    assert session._output_token_ids == []
    assert session.fold_drop_uncomputed_tail is False
    assert session.block_hashes == ["prefix"]
    assert session.hashed_tokens == tuple(expected)


def test_fold_resets_rejected_tail_guard_and_keeps_computed_boundary(scheduler):
    session = _session(object(), rejected=True)

    assert scheduler._fold_keep_end(session) == 3
    assert session.fold_drop_uncomputed_tail is False
    assert scheduler._fold_keep_end(session) == 3


def test_fold_preserves_computed_turn_end(scheduler):
    session = _session(object())
    session.num_computed_tokens = 4

    scheduler._fold_kept_output(session)

    assert session.prompt_token_ids == [100, 101, 10, 151645]
    assert session._all_token_ids == session.prompt_token_ids
    assert session.num_computed_tokens == 4


def test_grammar_rejection_marks_tail_before_folding(scheduler):
    body = _added_block("                if request.resumable:")
    source = (
        "def reject(request, req_id, new_token_ids):\n"
        + textwrap.indent(textwrap.dedent(body), "    ")
    )
    namespace = {
        "logger": logging.getLogger(__name__),
        "RequestStatus": SimpleNamespace(
            FINISHED_STOPPED="stopped", FINISHED_ERROR="error"
        ),
    }
    exec(compile(source, str(PATCH), "exec"), namespace)
    session = _session(object())
    session.resumable = True

    namespace["reject"](session, "session", [151645])
    assert session.status == "stopped"
    assert session.fold_drop_uncomputed_tail is True
    assert session.resumable is True
    scheduler._fold_kept_output(session)
    assert session.prompt_token_ids == [100, 101, 10]
    assert session.fold_drop_uncomputed_tail is False
