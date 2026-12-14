# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Build a browsable HTML report over the iSafetyBench held-out split.

**No media is copied, embedded or redistributed.** The worker-safety report
ships 125 short MP4 previews next to its per-clip table; this one deliberately
does not, because iSafetyBench is CC BY-NC-SA over clips the dataset authors
extracted from YouTube under their own fair-use claim — they do not own the
footage and cannot license it onward.

Instead every row links out twice:

* to the clip's path in the authors' own Hugging Face repo, and
* to the original YouTube video, which the filename encodes
  (``hazard/<youtube_id>_trim_7.mp4``).

So the report is fully checkable against the source material while hosting none
of it. The cost is that you cannot eyeball a clip inline; that is the right
trade for data we have no right to republish.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from .dataset import source_id
from .taxonomy import CHANCE_ACCURACY, CLASSES

HF_DATASET = "raiyaanabdullah/isafety-bench"
HF_REVISION = "8336f1c57076d598677effa1da9870b300790804"
PROJECT_PAGE = "https://isafetybench.github.io/"
PAPER = "https://arxiv.org/abs/2508.00399"

RUNS = [
    ("zero-shot", "metrics_zeroshot"),
    ("SFT", "metrics_sft"),
    ("SFT + balanced", "metrics_sft_balanced"),
    ("LoRA", "metrics_lora"),
    ("LoRA + balanced", "metrics_lora_balanced"),
]
PRIMARY_RUN = "SFT + balanced"
BASELINE_RUN = "zero-shot"

METRICS = [
    ("accuracy", "Accuracy", True),
    ("balanced_accuracy", "Balanced accuracy", True),
    ("hazard_recall", "Hazard recall", True),
    ("hazard_precision", "Hazard precision", True),
    ("hazard_f1", "Hazard F1", True),
    ("false_negatives", "Missed hazards", False),
    ("false_positives", "False alarms", False),
    ("json_parse_rate", "JSON parse rate", True),
    ("truncation_rate", "Truncation rate", False),
    ("seconds_per_clip", "Seconds / clip", False),
]

_CSS = """
:root{--ok:#1c8038;--bad:#b02020;--ink:#1a1a1a;--muted:#666;--line:#e2e2e2;--bg:#fafafa;}
*{box-sizing:border-box}
body{font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:var(--ink);
     margin:0;padding:32px;background:var(--bg)}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:19px;margin:34px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--line)}
.sub{color:var(--muted);margin:0 0 4px}
table{border-collapse:collapse;margin:12px 0;background:#fff;font-size:14px;width:100%}
th,td{border:1px solid var(--line);padding:6px 10px;text-align:right}
th:first-child,td:first-child{text-align:left}
thead th{background:#f0f0f0;position:sticky;top:0}
td.best{background:#e8f6ec;font-weight:600}
.badge{display:inline-block;padding:2px 8px;border-radius:11px;font-size:12px;font-weight:600;color:#fff}
.badge.hazard{background:var(--bad)}.badge.normal{background:var(--ok)}.badge.none{background:#888}
.mark{font-weight:700}.mark.y{color:var(--ok)}.mark.n{color:var(--bad)}
.licence{background:#fdeaea;border-left:5px solid var(--bad);padding:14px 18px;margin:18px 0;
         border-radius:0 6px 6px 0}
.licence b{color:#8d1a1a}
.note{background:#fff8e1;border-left:4px solid #e6a700;padding:11px 14px;margin:16px 0;
      border-radius:0 6px 6px 0;font-size:14px}
.controls{margin:14px 0;padding:12px;background:#fff;border:1px solid var(--line);border-radius:8px}
.controls button{font:inherit;font-size:13px;margin:3px 6px 3px 0;padding:6px 13px;cursor:pointer;
                 border:1px solid #bbb;border-radius:15px;background:#fff}
.controls button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
code{font-family:ui-monospace,Menlo,monospace;font-size:11.5px;color:#444}
a{color:#1a5fb4}
tr.miss td:first-child{border-left:4px solid var(--bad)}
tr.hit td:first-child{border-left:4px solid var(--ok)}
footer{margin-top:40px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:13px}
"""

_JS = """
const buttons=document.querySelectorAll('.controls button');
buttons.forEach(b=>b.onclick=()=>{
  buttons.forEach(x=>x.classList.remove('on'));b.classList.add('on');
  const f=b.dataset.filter;let shown=0;
  document.querySelectorAll('tbody tr[data-tags]').forEach(tr=>{
    const show=f==='all'||tr.dataset.tags.split(' ').includes(f);
    tr.style.display=show?'':'none';if(show)shown++;
  });
  document.getElementById('count').textContent=shown;
});
"""


def _load(results_dir: Path) -> list[tuple[str, dict]]:
    out = []
    for label, stem in RUNS:
        path = results_dir / f"{stem}.json"
        if path.exists():
            out.append((label, json.loads(path.read_text())))
    return out


def _badge(class_id, by_label):
    if class_id is None:
        return '<span class="badge none">no answer</span>'
    label = by_label[int(class_id)]
    return f'<span class="badge {label}">{label}</span>'


def _metrics_table(runs) -> str:
    out = ["<table><thead><tr><th>Metric</th>"]
    out += [f"<th>{html.escape(l)}</th>" for l, _ in runs]
    out.append("</tr></thead><tbody>")
    for key, label, higher in METRICS:
        values = [m.get(key) for _, m in runs]
        numeric = [v for v in values if isinstance(v, (int, float))]
        best = (max(numeric) if higher else min(numeric)) if numeric else None
        out.append(f"<tr><td>{label}</td>")
        for v in values:
            if v is None:
                out.append("<td>&mdash;</td>")
            else:
                css = " class='best'" if v == best and len(numeric) > 1 else ""
                out.append(f"<td{css}>{v:.3f}</td>" if isinstance(v, float) else f"<td{css}>{v}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def build(results_dir: str | Path, out_path: str | Path, *, clips: list | None = None,
          hardware: str = "1x NVIDIA RTX PRO 6000 Blackwell Server Edition (97.9 GB)") -> Path:
    """Write the report. Returns the HTML path. Copies no media."""
    results_dir = Path(results_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runs = _load(results_dir)
    if not runs:
        raise FileNotFoundError(f"no metrics_*.json in {results_dir}")
    by_label = {c.class_id: c.label for c in CLASSES}

    per_clip: dict[str, dict[str, dict]] = {}
    for label, metrics in runs:
        for row in metrics.get("rows", []):
            per_clip.setdefault(row["clip_id"], {})[label] = row

    # clip_id -> relative path inside the authors' repo, for the outbound link.
    repo_path = {}
    if clips:
        for clip in clips:
            repo_path[clip.clip_id] = f"{clip.label}/{Path(clip.path).name}"

    labels = [l for l, _ in runs]
    primary = PRIMARY_RUN if PRIMARY_RUN in labels else labels[-1]
    baseline = BASELINE_RUN if BASELINE_RUN in labels else labels[0]

    p: list[str] = []
    a = p.append
    a("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    a("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    a("<title>iSafetyBench — Cosmos3-Edge Reasoner report</title>")
    a(f"<style>{_CSS}</style></head><body>")

    a("<h1>Industrial Hazard Detection — Cosmos3-Edge Reasoner</h1>")
    a(f"<p class='sub'>Binary hazard vs normal on {len(per_clip)} held-out clips "
      f"from 44 source videos. Identical prompt in every run.</p>")
    a(f"<p class='sub'>{html.escape(hardware)}</p>")

    a("<div class='licence'><b>No data is redistributed by this report.</b> "
      f"iSafetyBench is CC BY-NC-SA 4.0 over clips its authors extracted from YouTube under their "
      f"own fair-use claim — they do not own the footage and cannot license it onward. Every row "
      f"below links to the clip in the "
      f"<a href='https://huggingface.co/datasets/{HF_DATASET}/tree/{HF_REVISION}'>authors' own repository</a> "
      f"and to the original YouTube video. Nothing is hosted here. "
      f"Dataset: <a href='{PROJECT_PAGE}'>project page</a> &middot; "
      f"<a href='{PAPER}'>paper</a>.</div>")

    a(f"<div class='note'><b>Chance is {CHANCE_ACCURACY:.2f}.</b> "
      "This is a binary hazard-versus-normal task.</div>")

    a("<h2>Results</h2>")
    a(_metrics_table(runs))

    a("<h2>Per-clip predictions</h2>")
    a(f"<p class='sub'>Verdict colour compares <b>{html.escape(primary)}</b> against "
      f"<b>{html.escape(baseline)}</b>. Source links open the authors' file and the original video.</p>")
    a("<div class='controls'>")
    for key, text in [("all", "All"), ("hit", f"{primary} correct"), ("miss", f"{primary} wrong"),
                      ("fixed", "Fixed by post-training"), ("regressed", "Regressed"),
                      ("fn", "Missed hazard (false negative)"), ("fp", "False alarm"),
                      ("hazard", "Hazard ground truth"), ("normal", "Normal ground truth")]:
        on = " class='on'" if key == "all" else ""
        a(f"<button data-filter='{key}'{on}>{html.escape(text)}</button>")
    a(f"</div><p class='sub'>Showing <span id='count'>{len(per_clip)}</span> clips.</p>")

    a("<table><thead><tr><th>Clip</th><th>Source</th><th>Truth</th>")
    a("".join(f"<th>{html.escape(l)}</th>" for l in labels))
    a("</tr></thead><tbody>")

    for clip_id in sorted(per_clip, key=lambda c: (per_clip[c][labels[0]]["ground_truth"], c)):
        rows = per_clip[clip_id]
        gt = rows[labels[0]]["ground_truth"]
        gt_label = by_label[gt]
        prim = rows.get(primary, {})
        base = rows.get(baseline, {})
        ok = bool(prim.get("correct"))
        pred = prim.get("prediction")

        tags = [gt_label, "hit" if ok else "miss"]
        if ok and base.get("correct") is False:
            tags.append("fixed")
        if base.get("correct") and not ok:
            tags.append("regressed")
        if gt == 1 and pred == 0:
            tags.append("fn")
        if gt == 0 and pred == 1:
            tags.append("fp")

        # The YouTube id is the filename prefix; recover it for the outbound link.
        yt = source_id(Path(repo_path.get(clip_id, clip_id)))
        rel = repo_path.get(clip_id)
        file_link = (f"<a href='https://huggingface.co/datasets/{HF_DATASET}/blob/{HF_REVISION}/"
                     f"{rel}'>file</a>" if rel else "&mdash;")
        yt_link = f"<a href='https://www.youtube.com/watch?v={html.escape(yt)}'>{html.escape(yt)}</a>"

        a(f"<tr class='{'hit' if ok else 'miss'}' data-tags='{' '.join(tags)}'>")
        a(f"<td><code>{html.escape(clip_id)}</code></td>")
        a(f"<td>{yt_link} &middot; {file_link}</td>")
        a(f"<td>{_badge(gt, by_label)}</td>")
        for label in labels:
            row = rows.get(label)
            if row is None:
                a("<td>&mdash;</td>"); continue
            correct = bool(row.get("correct"))
            mark = f"<span class='mark {'y' if correct else 'n'}'>{'✓' if correct else '✗'}</span>"
            a(f"<td>{_badge(row.get('prediction'), by_label)} {mark}</td>")
        a("</tr>")
    a("</tbody></table>")

    a(f"<footer>Dataset: <a href='https://huggingface.co/datasets/{HF_DATASET}'>iSafetyBench</a> "
      f"(CC BY-NC-SA 4.0), revision <code>{HF_REVISION[:12]}</code> &mdash; "
      f"<a href='{PAPER}'>Abdullah et al., arXiv:2508.00399</a>. "
      "No clips are copied or hosted by this report; all media links point at the authors' "
      "repository and the original videos.</footer>")
    a(f"<script>{_JS}</script></body></html>")

    out_path.write_text("\n".join(p))
    return out_path


def write_predictions_table(results_dir: str | Path, out_csv: str | Path,
                            clips: list | None = None) -> Path:
    """Per-clip predictions as CSV. Carries source ids, not media."""
    import csv

    results_dir = Path(results_dir)
    runs = _load(results_dir)
    by_label = {c.class_id: c.label for c in CLASSES}
    repo_path = {c.clip_id: f"{c.label}/{Path(c.path).name}" for c in (clips or [])}

    per_clip: dict[str, dict[str, dict]] = {}
    for label, metrics in runs:
        for row in metrics.get("rows", []):
            per_clip.setdefault(row["clip_id"], {})[label] = row

    labels = [l for l, _ in runs]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        header = ["clip_id", "dataset_path", "youtube_id", "truth"]
        for label in labels:
            slug = label.replace(" ", "_").replace("+", "plus")
            header += [f"{slug}_pred", f"{slug}_correct"]
        writer.writerow(header)
        for clip_id in sorted(per_clip, key=lambda c: (per_clip[c][labels[0]]["ground_truth"], c)):
            rows = per_clip[clip_id]
            gt = rows[labels[0]]["ground_truth"]
            rel = repo_path.get(clip_id, "")
            record = [clip_id, rel, source_id(Path(rel or clip_id)), by_label[gt]]
            for label in labels:
                row = rows.get(label, {})
                pred = row.get("prediction")
                record += ["" if pred is None else by_label[int(pred)],
                           "" if row.get("correct") is None else int(bool(row["correct"]))]
            writer.writerow(record)
    return out_csv
