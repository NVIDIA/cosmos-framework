# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from cosmos_framework.contracts.offline_kd import DROPPED_NEXT, TEACHER_FLOAT_KEYS
from cosmos_framework.datasets.reasoner import pack_plan_dataloader, pack_plan_teacher
from cosmos_framework.datasets.reasoner.pack_plan_teacher import (
    RANK_OUTSIDE,
    ROW_FILES,
    build_pack_plan_kd_dataloader,
    teacher_identity,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

EOD, W = 9, 6
LAYOUT = np.dtype(
    [("doc", "<u4"), ("cache_doc", "<u4"), ("prefix", "<u2"), ("k", "<u2"), ("len", "<u2"), ("flags", "<u2"),
     ("tok", "<i8"), ("tc_unit", "<u4"), ("tc_row", "<u4")]
)  # fmt: skip
WEIGHTS = 0.97 ** np.arange(64)
LP = np.log(0.9 * WEIGHTS / WEIGHTS.sum())  # a row's top-64 log-probs: descending, last above the draws' log-prob


def _u24(a: np.ndarray) -> bytes:
    a = a.astype("<u4")
    return np.stack([a & 0xFF, (a >> 8) & 0xFF, (a >> 16) & 0xFF], axis=-1).astype(np.uint8).tobytes()


def _write_unit(unit: Path, next_tokens: list[int], meta: dict) -> None:
    """One valid 2.2 row per next token: that token first in the top 64 (rank 0), mass 0.9 + tail 0.1."""
    unit.mkdir(parents=True)
    n = len(next_tokens)
    ids = np.stack([[y] + [i for i in range(100, 164) if i != y][:63] for y in next_tokens])
    files = {
        "top64_id.bin": _u24(ids),
        "top64_logp.bin": np.tile(LP, (n, 1)).astype("<f2").tobytes(),
        "off64_tail_logp.bin": np.full(n, np.log(0.1), "<f2").tobytes(),
        "next_token_id_and_rank.bin": (np.asarray(next_tokens, "<u4") << 8).tobytes(),
        "next_token_logp.bin": np.full(n, LP[0], "<f2").tobytes(),
        "off64_sample_id.bin": _u24(np.tile([170, 171, 172, 173], (n, 1))),
        "off64_sample_logp.bin": np.full((n, 4), np.log(0.1 / 50), "<f2").tobytes(),
    }
    for name, raw in files.items():
        assert len(raw) == n * ROW_FILES[name]
        (unit / name).write_bytes(raw)
    kinds = {"top64_id.bin": ("u24", 64), "off64_sample_id.bin": ("u24", 4), "next_token_id_and_rank.bin": ("u32", 1)}
    widths = {"top64_logp.bin": 64, "off64_sample_logp.bin": 4}
    row_files = {name: dict(zip(("kind", "width"), kinds.get(name, ("f16", widths.get(name, 1))))) for name in files}
    (unit / "meta.json").write_text(json.dumps(meta | {"row_files": row_files}))


@pytest.fixture
def plan(tmp_path: Path) -> Path:
    # Row 0: a whole document [5, 7, EOD] (rows for positions 0-1; its EOD has none), then a cut document [8, 6, 4 | 3].
    corpus = tmp_path / "corpus"
    Path(f"{corpus}.idx").write_bytes(struct.pack("<9sQBQQ", b"MMIDIDX\0\0", 1, 4, 1, 1))
    np.asarray([5, 7, EOD, 8, 6, 4, 3], dtype="<i4").tofile(f"{corpus}.bin")
    root = tmp_path / "teacher"
    meta = {"format": "dpl.teacher_cache/2.2", "k": 64, "m": 4, "temperature": 1.0, "window": W + 1,
            "window_context": 0, "eod_id": EOD, "vocab_limit": 200, "alignment": "identity"}  # fmt: skip
    _write_unit(root / "u0", [7, EOD, 6, 4, 3], meta)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "format": "dpl.pack_plan_32k/1",
                "params": {"W": W, "n_rows": 1, "rows_per_shard": 1},
                "shards": [{"name": "part0", "row_lo": 0}],
                "teacher": {"roots": [str(root)]},
            }
        )
    )
    (tmp_path / "prefixes.json").write_text(json.dumps([{"path": str(corpus)}]))
    (tmp_path / "teacher_units.json").write_text(json.dumps({"roots": [str(root)], "units": ["u0"]}))
    blocks = [(0, 0, 0, 0, 3, 1, 0, 0, 0), (1, 1, 0, 0, 3, 0, 3, 0, 2)]
    np.save(tmp_path / "part0.nblocks.npy", np.asarray([2], dtype="<u2"))
    np.save(tmp_path / "part0.blocks.npy", np.asarray(blocks, dtype=LAYOUT))
    return tmp_path


def _loader(plan: Path, **kwargs: object) -> pack_plan_dataloader._PackPlanDataLoader:
    return build_pack_plan_kd_dataloader(str(plan), pad_id=0, offline_kd=True, **kwargs)  # type: ignore[arg-type]


def test_teacher_rows_sit_on_their_labels_and_leave_the_ce_batch_unchanged(plan: Path) -> None:
    (batch,) = list(_loader(plan, io_threads=2))
    assert all(batch[key].dtype == torch.int32 for key in TEACHER_FLOAT_KEYS)  # FP32 bit views (offline_kd forward)
    batch |= {key: batch[key].view(torch.float32) for key in TEACHER_FLOAT_KEYS}
    (forked,) = list(_loader(plan, io_threads=2, num_workers=2))  # read in a DataLoader worker
    assert all(torch.equal(forked[k].view(v.dtype), v) for k, v in batch.items() if isinstance(v, torch.Tensor))
    (ce_batch,) = list(pack_plan_dataloader.build_pack_plan_dataloader(str(plan), pad_id=0))
    for key, value in ce_batch.items():  # KD only adds keys.
        assert torch.equal(batch[key], value) if isinstance(value, torch.Tensor) else batch[key] == value
    labels = batch["next_token_labels"][0]  # [5, 7, EOD, 8, 6, 4] -> targets [7, EOD, -, 6, 4, 3]
    has = batch["teacher_has"][0]
    assert has.tolist() == [True, True, False, True, True, True]
    assert torch.equal(batch["teacher_next_token"][0][has], labels[has])
    assert batch["teacher_topk_ids"][0, has, 0].tolist() == labels[has].tolist()
    # Renormalised in FP32: the 64 exact probabilities and the tail sum to one.
    mass = torch.logsumexp(torch.cat([batch["teacher_topk_logp"][0], batch["teacher_tail_logp"][0, :, None]], -1), -1)
    torch.testing.assert_close(mass[has], torch.zeros(5), atol=1e-6, rtol=0)
    assert batch["teacher_sample_ids"][0, has].tolist() == [[170, 171, 172, 173]] * 5
    assert batch["teacher_topk_ids"].shape == (1, W, 64) and batch["teacher_sample_logp"].shape == (1, W, 4)
    (folded,) = list(_loader(plan, top_k=16))  # columns past top_k join the tail (Megatron build_teacher)
    folded |= {key: folded[key].view(torch.float32) for key in TEACHER_FLOAT_KEYS}
    mass = torch.logsumexp(torch.cat([folded["teacher_topk_logp"][0], folded["teacher_tail_logp"][0, :, None]], -1), -1)
    torch.testing.assert_close(mass[has], torch.zeros(5), atol=1e-6, rtol=0)
    torch.testing.assert_close(folded["teacher_topk_logp"][0, has], batch["teacher_topk_logp"][0, has, :16])


def test_midpass_resume_preserves_teacher_batch_and_cpu_rng(plan: Path) -> None:
    # Put each existing block in its own row so the resumed row has distinct teacher targets.
    manifest_path = plan / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["params"].update(n_rows=2, rows_per_shard=2)
    manifest_path.write_text(json.dumps(manifest))
    np.save(plan / "part0.nblocks.npy", np.asarray([1, 1], dtype="<u2"))

    with torch.random.fork_rng(devices=[]):
        continuous = iter(_loader(plan))
        assert next(continuous)["__key__"] == "0"
        saved_rng = torch.get_rng_state()  # [rng_state_bytes]
        expected = next(continuous)
        continuous_rng = torch.get_rng_state()  # [rng_state_bytes]

        resumed = _loader(plan)
        torch.set_rng_state(saved_rng)
        resumed.set_start_iteration(1)
        (actual,) = resumed
        assert actual["__key__"] == expected["__key__"] == "1"
        assert actual["teacher_next_token"][0].tolist() == [6, 4, 3, -1, -1, -1]
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert torch.equal(actual[key], value) if isinstance(value, torch.Tensor) else actual[key] == value, key
        assert torch.equal(torch.get_rng_state(), continuous_rng)


def test_a_row_off_its_label_or_failing_the_content_rules_stops_the_run(plan: Path) -> None:
    unit = plan / "teacher" / "u0"
    raw = bytearray((unit / "next_token_id_and_rank.bin").read_bytes())
    raw[4:8] = (np.asarray([8], "<u4") << 8).tobytes()  # row 1 records 8 where the label is EOD
    (unit / "next_token_id_and_rank.bin").write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="recorded next token is not the"):
        list(_loader(plan))
    (batch,) = list(_loader(plan, max_token_mismatch=-1))  # no limit: the row is dropped
    assert batch["teacher_next_token"][0, 1] == DROPPED_NEXT and not batch["teacher_has"][0, 1]
    raw[4:8] = ((np.asarray([8], "<u4") << 8) | RANK_OUTSIDE).tobytes()  # a row valid in itself, off its label
    (unit / "next_token_id_and_rank.bin").write_bytes(bytes(raw))
    next_lp = np.frombuffer((unit / "next_token_logp.bin").read_bytes(), "<f2").copy()
    (unit / "next_token_logp.bin").write_bytes(
        np.where(np.arange(5) == 1, np.log(0.1 / 50), next_lp).astype("<f2").tobytes()
    )
    (batch,) = list(_loader(plan, verify_tokens=False))  # kept with its recorded token; the loss's on-label check stops
    assert batch["teacher_next_token"][0, 1] == 8 and batch["teacher_has"][0, 1]
    (unit / "next_token_id_and_rank.bin").write_bytes(
        bytes(raw[:4]) + (np.asarray([EOD], "<u4") << 8).tobytes() + raw[8:]
    )
    (unit / "next_token_logp.bin").write_bytes(next_lp.tobytes())  # row 1 valid and on its label again
    lp = np.frombuffer((unit / "top64_logp.bin").read_bytes(), "<f2").copy()
    lp[64 * 2 + 5] = 0.0  # row 2's log-probs are no longer descending
    (unit / "top64_logp.bin").write_bytes(lp.tobytes())
    with pytest.raises(RuntimeError, match="content check"):
        list(_loader(plan))


def test_a_teacher_read_error_stays_on_top_without_add_note(
    plan: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review of tracked change (Rohit): Python 3.10 has no ``BaseException.add_note``; the original error must still surface."""

    class Python310Error(RuntimeError):
        def __getattribute__(self, name: str) -> object:
            if name == "add_note":
                raise AttributeError(name)
            return super().__getattribute__(name)

    def fail(*args: object) -> None:
        raise Python310Error("teacher rows fail the content check")

    dataset = _loader(plan).dataset
    monkeypatch.setattr(dataset, "_teacher", fail)
    with pytest.raises(Python310Error, match="content check"):
        dataset[0]
    assert "while reading the teacher rows of plan row 0" in capsys.readouterr().err


def test_the_teacher_settings_are_checked_at_start(plan: Path) -> None:
    meta_path = plan / "teacher" / "u0" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps(meta | {"temperature": 2.0}))
    with pytest.raises(RuntimeError, match="temperature 2.0 != 1.0"):
        _loader(plan)
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="not a root the plan was built on"):
        _loader(plan, teacher_root=str(plan))
    with pytest.raises(ValueError, match="offline_kd=True"):
        build_pack_plan_kd_dataloader(str(plan), pad_id=0, offline_kd=False)
    assert pack_plan_teacher.PackPlanTeacherDataset(_loader(plan).dataset.base).eod_id == EOD


def test_a_block_without_teacher_rows_leaves_its_positions_uncovered(plan: Path) -> None:
    blocks = np.load(plan / "part0.blocks.npy")
    blocks[1]["tc_unit"] = pack_plan_teacher.NO_TEACHER
    np.save(plan / "part0.blocks.npy", blocks)
    (batch,) = list(_loader(plan))
    # The loss stops on these loss positions (coverage below 1, offline_kd.check_teacher_batch).
    assert batch["teacher_has"][0].tolist() == [True, True, False, False, False, False]
    assert batch["teacher_next_token"][0, 3:].tolist() == [-1, -1, -1]


def test_cp_peers_share_their_rows_and_dp_ranks_split_the_plan(plan: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (single,) = list(_loader(plan))
    manifest = json.loads((plan / "manifest.json").read_text())
    manifest["params"]["n_rows"] = 4  # four rows (the test shard four times) for WORLD 4 = DP 2 x CP 2
    manifest["shards"] = [{"name": "part0", "row_lo": row} for row in range(4)]
    (plan / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("WORLD_SIZE", "4")
    for rank in range(4):
        monkeypatch.setenv("RANK", str(rank))
        batches = list(_loader(plan, context_parallel_size=2))
        assert [batch["__key__"] for batch in batches] == (["0", "2"] if rank < 2 else ["1", "3"])
        for batch in batches:  # each CP peer reads the full row; the model slices the tokens and the teacher rows
            assert batch["context_parallel_size"] == 2
            assert all(
                torch.equal(batch[k], v) for k, v in single.items() if isinstance(v, torch.Tensor) and k != "__key__"
            )


@pytest.mark.parametrize(
    ("name", "change", "match"),
    [
        ("teacher/u0/meta.json", {"format": "dpl.teacher_cache/2.1"}, "format 'dpl.teacher_cache/2.1' != "),
        ("teacher/u0/meta.json", {"k": 32}, "k 32 / m 4 != 64 / 4"),
        ("teacher/u0/meta.json", {"m": 8}, "k 64 / m 8 != 64 / 4"),
        ("teacher/u0/meta.json", {"window": W}, f"window {W} / context 0 != {W + 1} / 0"),
        ("teacher/u0/meta.json", {"window_context": 2}, f"window {W + 1} / context 2 != "),
        ("teacher/u0/meta.json", {"eod_id": 0}, f"eod_id 0 != the corpus EOD {EOD}"),
        ("teacher/u0/meta.json", {"alignment": "shifted"}, "alignment 'shifted' != 'identity'"),
        ("teacher/u0/meta.json", {"vocab_limit": None}, "no vocab_limit"),
        ("teacher/u0/meta.json", {"row_files": {"top64_logp.bin": {"width": 32}}}, "top64_logp.bin .* 128 bytes"),
        ("manifest.json", {"teacher": {"roots": []}}, "name teacher_root"),
        ("teacher_units.json", {"units": []}, "no teacher units"),
    ],
)
def test_a_teacher_that_does_not_fit_the_run_stops_it_at_start(plan: Path, name: str, change: dict, match: str) -> None:
    data = json.loads((plan / name).read_text())
    for key, value in change.items():  # a dict updates the entries it names; None drops the key
        data[key] = data[key] | value if isinstance(value, dict) else value
    (plan / name).write_text(json.dumps({k: v for k, v in data.items() if v is not None}))
    with pytest.raises((RuntimeError, ValueError), match=match):
        _loader(plan)


def test_a_corpus_without_one_eod_stops_the_run_at_start(plan: Path) -> None:
    blocks = np.load(plan / "part0.blocks.npy")
    blocks[1]["flags"] = 1  # the cut document now "ends" on token 4
    np.save(plan / "part0.blocks.npy", blocks)
    with pytest.raises(ValueError, match=rf"end with \[4, {EOD}\] \(one EOD expected\)"):
        _loader(plan)


@pytest.mark.parametrize(
    ("rule", "key", "at", "value"),
    [
        ("id_range", "sid", (0, 0), 250),  # a draw at or past vocab_limit 200
        ("id_repeat", "ids", (0, 63), 161),  # the top 64 name 161 twice
        ("rank", "next", 0, 100 << 8),  # rank 0 but top-64 id 0 is 7
        ("logp_order", "lp", (0, 5), LP[4] + 0.01),  # not descending
        ("mass", "tail", 0, np.log(0.5)),  # top 64 + tail = 1.4
        ("next_logp", "next_lp", 0, 0.0),  # not the top-64 log-prob at its rank
        ("draws", "sid", (0, 0), 100),  # a draw inside the top 64
    ],
)
def test_each_content_rule_names_the_row_that_breaks_it(rule: str, key: str, at: object, value: float) -> None:
    row = {"ids": np.asarray([[7, *range(100, 163)]]), "lp": LP[None], "tail": np.log([0.1]),
           "next": np.asarray([7 << 8], np.uint32), "next_lp": LP[:1], "sid": np.asarray([[170, 171, 172, 173]]),
           "slp": np.full((1, 4), np.log(0.1 / 50))}  # fmt: skip
    assert not any(bad.any() for bad in pack_plan_teacher.failing_rows(row, vocab_limit=200).values())
    row[key] = row[key].copy()
    row[key][at] = value
    assert [r for r, bad in pack_plan_teacher.failing_rows(row, vocab_limit=200).items() if bad.any()] == [rule]


def test_the_teacher_identity_follows_the_recorded_digests_not_the_path(plan: Path) -> None:
    """Review of tracked change (Rohit): two declared teachers of one plan must be told apart at a resume; a moved copy not."""
    assert teacher_identity(str(plan)) is None  # the unit records no digests: nothing to compare
    meta_path = plan / "teacher" / "u0" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["files"] = {name: {"sha256": f"{index:064x}"} for index, name in enumerate(ROW_FILES)}
    meta_path.write_text(json.dumps(meta))
    identity = teacher_identity(str(plan))
    roots = {name: plan / name for name in ("moved", "other")}
    for name, root in roots.items():
        (root / "u0").mkdir(parents=True)
        files = meta["files"] | ({"top64_logp.bin": {"sha256": "f" * 64}} if name == "other" else {})
        (root / "u0" / "meta.json").write_text(json.dumps(meta | {"files": files}))
    listed = {"roots": [str(plan / "teacher"), *map(str, roots.values())], "units": ["u0"]}
    (plan / "teacher_units.json").write_text(json.dumps(listed))
    assert identity is not None and teacher_identity(str(plan), str(roots["moved"])) == identity
    assert teacher_identity(str(plan), str(roots["other"])) not in (None, identity)
    with pytest.raises(ValueError, match="not a root the plan was built on"):
        teacher_identity(str(plan), str(plan / "elsewhere"))
