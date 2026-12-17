# Running the skill eval: GitHub CI, local runs, and reading the dashboard

The worked example in § 4 comes from `cosmos3-inference-generate-media`
(PRs #324 and #327, October 2026). The evaluator is `cosmos-skill-eval`.
The image and dashboard entries in `.github/skill-eval.yml` are placeholders.
CI uses the Actions variable `COSMOS_SKILL_EVAL_IMAGE` and the masked
repository secret `COSMOS_SKILL_EVAL_DASHBOARD`.

## 1. The GitHub CI runner

### What runs, and where

- **Which skills** — the PR diff selects skills with an `eval/eval.config` at
  the PR head. A change to a shared input can select affected cases in other skills.
- **Cells**: `cases × backends` = every `evals[].id` of the eval.config × `claude, codex, cursor, opencode`
  (`.github/skill-eval.yml` `backends:`). One cell is one GitHub Actions job; GitHub queues the cells over all
  idle runners. 11 cases × 4 backends ≈ 2 h on three nodes.
- **Hardware supply** (self-hosted runners labelled `cosmos-skill-eval, h100`; one cell at a time per node):

  | runner            | GPU                | host RAM | notes                                                                   |
  | ----------------- | ------------------ | -------- | ----------------------------------------------------------------------- |
  | runner A          | 1× H100 PCIe 80 GB | 125 GiB  | the smallest host-RAM class: offload routes that pin > 120 GiB die here |
  | runner B          | 1× H100 SXM 80 GB  | 251 GiB  | SXM in a VM (NVLink disabled by the driver config)                      |
  | runner C          | 4× H100 NVL 94 GB  | 1 TB     | also handles multi-GPU cases                                            |

  Single-GPU cells can land on any runner. Make hardware-dependent choices
  inside the command. Multi-GPU cases use the designated runner. The Cursor
  backend uses `cursor/cursor-grok-4.6-high` in `.github/skill-eval.yml`.
- **Task container**: the evaluator image itself (Ubuntu 22.04, python 3.10 + a 3.12 venv first on PATH, docker
  CLI, no CUDA toolkit, no ffmpeg); the agent runs as root; `docker: true` cases get the host docker socket
  (read-only mount) so they can run container-served backends. Everything else (framework wheels, venvs,
  checkpoints) is installed by the agent inside the cell, which is exactly what the skill must document.

### Triggers

Skill eval is opt-in. The GitHub-hosted `gate` job checks the actor's repository
role before any self-hosted work. Every route requires `write`, `maintain` or
`admin`. Organisation membership, read or triage access alone is insufficient,
even if GitHub lets the actor apply labels. Confirm owner approval and the PR
head first. If you lack access, ask a maintainer.

- **Apply one trigger label.** `run-skill-eval` runs the touched skills,
  `run-skill-eval-smoke` selects the CPU canary only, `run-skill-eval-failed`
  selects non-PASS cells and `run-skill-eval-force` runs all cells afresh.
  The workflow removes trigger labels so they can be reapplied. The `Skill`
  category label does not trigger evaluation.
- **Comment on the PR.** Start the first line with `/run-skill-eval [args]`.
  The workflow on `main` handles comments. GitHub's owner, member or collaborator
  association is a preliminary filter before the role check.
- **Dispatch manually.** In Actions → skill-eval → Run workflow, select the
  default branch (`main`) and supply the PR number, scope (`full` or `smoke`)
  and optional arguments. For example, with `PR_NUMBER` set to the PR number,
  run `gh workflow run skill-eval.yml --ref main -f pr_number="$PR_NUMBER" -f scope=full -f args='rerun-failed'`.

**Forks.** An authorized `/run-skill-eval` comment starts only a GitHub-hosted
static review. The `fork-review` job reads changed `eval/eval.config` files as
data and reports case and GPU counts in the Actions summary. No fork code runs.
Labels and dispatches cannot evaluate fork PRs. For a GPU run, a maintainer
must review the complete diff at the exact fork head SHA, including scripts and
dependencies, cherry-pick only approved changes onto a branch in this repository,
verify the result and open a new PR. Request `/run-skill-eval` there. Review any
new head again before running it. Never execute raw fork code locally or on a
self-hosted runner.

For same-repository PRs, comment and dispatch arguments have the same meaning.

| what you want                                                                                                                                                                                                                                       | `/run-skill-eval` args                         |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| default run: the touched skills, no canary; cells with a reusable result are reused                                                                                                                                                                 | (none)                                         |
| force: every selected cell runs, nothing is reused (after a skill change you want fully re-measured)                                                                                                                                                | `force`                                        |
| rerun-failed: only cells whose newest result is not PASS run; PASS cells are reused                                                                                                                                                                 | `rerun-failed`                                 |
| smoke-only: the CPU-only canary `cosmos3-ci-smoke` alone (pipeline check, minutes) — combine with `force`, otherwise cached canary cells are reused and nothing runs                                                                                | `smoke-only force` (alias `smoke`)             |
| with-smoke: the canary first, then the skills (the canary never runs unless asked for)                                                                                                                                                              | `with-smoke`                                   |
| cells: only the matching cells, shell globs over `<backend>/<case>` or `<skill>/<backend>/<case>` (case-sensitive); the rest keep their newest published result (shown and counted as reused), or read "not selected" when the version has none yet | `cells=codex/*,cursor/<case>` (alias `rerun=`) |
| group: file the runs under this dashboard group                                                                                                                                                                                                     | `group=<id>`                                   |

Combine arguments to target a fresh run, e.g. `/run-skill-eval force cells=opencode/*`.
Check the plan for unrecognized arguments. Only one `plan` runs at a time per PR.
See the [CI orchestrator](../../../../.github/scripts/skill_eval/README.md#what-triggers-it)
and [workflow](../../../../.github/workflows/skill-eval.yml).

### What you get back

- **Same-repository PRs** — `announce` posts the initial plan. At completion,
  `report` publishes the final results. The bot maintains one comment per head
  commit. Follow the **GitHub Actions** link for live job progress. Evaluations
  can continue even if the initial comment fails.
- **Reading the matrix** — 🟢 first-attempt pass, 🟡 passed after correction,
  ✅ passed without attempt data, 🔴 failed, 🟠 partial, ⚠️ no report, 💥 error,
  ⏳ queued and `—` outside the selection. The ID beside a verdict is its
  dashboard report ID. Large matrices show group IDs and keep individual
  report IDs in the workflow artifacts.
- **Dashboard groups** default to `ci-pr<N>-<sha7>` for a skill version.
  Check the group for results across runs. Shared input changes can affect
  version matching. A recorded change in evaluator image or configured agent
  model can also prevent reuse.
- **Cache rule** — the newest eligible result is reused for PASS or FAIL
  (`rerun-failed`: PASS only; `force`: never). NO-REPORT and ERROR cells always run again, at most three
  times for report-less failures ("three strikes"): after the third such result `rerun-failed` leaves the cell alone;
  a `force` run or an explicit `cells=<backend>/<case>` selection runs it again (`force cells=…` re-measures just that cell).
- **Statuses**: as defined in SKILL.md § "How the evaluator judges your skill". `💥 ERROR` with
  `failure_class: model_api` and "Budget has been exceeded" means the inference-hub key is out of budget —
  nothing about the skill.

### Cost and credentials

Claude, Codex, OpenCode and the judge run through the NVIDIA inference hub; the key is passed into the cell as
the repository secret `COSMOS_SKILL_EVAL_NVIDIA_API_KEY` (never baked into the image). A full 11 × 4 matrix
costs roughly $100–130 including judging; Cursor is billed to the Cursor account. Check the key's remaining
budget before a campaign (the inference gateway's key-info endpoint, with the key; see the evaluator runbook).

## 2. Running locally

Export `COSMOS_SKILL_EVAL_IMAGE` with the approved evaluator image tag or digest
from the runner operator. The public YAML contains a placeholder. Set `SKILL_NAME`
to the skill directory name and `CASE_ID` to an eval ID. Run from a reviewed
repository root with Docker, an NVIDIA GPU, the launcher and its env file.
The example publishes results by default. Use `--no-publish` for a private run.

```bash
(
  set -eu
  case "${COSMOS_SKILL_EVAL_IMAGE:-}" in
    ""|*set-COSMOS_SKILL_EVAL_IMAGE*)
      echo "Export COSMOS_SKILL_EVAL_IMAGE with the approved evaluator image." >&2
      exit 2 ;;
  esac
  : "${SKILL_NAME:?Set SKILL_NAME}" "${CASE_ID:?Set CASE_ID}"
  ~/cosmos-skill-eval-src/scripts/cosmos-skill-eval \
    --env-file ~/cosmos-skill-eval.env --image "$COSMOS_SKILL_EVAL_IMAGE" \
    --skill-src "$(pwd -P)" --output-dir "$HOME/run-claude-$SKILL_NAME-$CASE_ID" \
    eval "/workspace/skill-source/.agents/skills/$SKILL_NAME" --backend claude --case "$CASE_ID"
)
```

- `--env-file`: `NVIDIA_API_KEY` (inference hub), `HF_TOKEN`, `NGC_API_KEY`, `CURSOR_API_KEY` as the cases
  need them (`credentials:` in eval.config lists what is forwarded to the agent). Without `NVIDIA_API_KEY`
  the container exits 2 before any task container starts (a cursor-only `--no-judge` run is the one exception);
  the launcher prints one provenance line — `from host environment`, `from --env-file <path>`, `from -e option`
  or `NOT PROVIDED` — never the value.
- `--backend` takes one or several (`claude,codex,cursor,opencode`); `--case <id>` one case; `--no-publish`
  keeps the run off the dashboard; `--arms execution` skips the opt-in lift arms.
- `COSMOS_EVAL_GROUP_ID=<group>` in the host environment files the run under a dashboard group (use the PR's
  `ci-pr<N>-<sha7>` group to put a manual re-run next to the CI cells; CI reuses it when the skill content
  matches).
- The container **publishes by itself**: it uploads `report.json`, `report.html`, every artifact and media file
  to S3, refreshes the dashboard and prints the links last. Image `v20261030` and older print two lines:
  `[cosmos-eval] published: <dashboard>/runs/<run_id>/` and
  `[cosmos-eval] s3: s3://…/runs/<run_id>/`. Image `v20261031` and newer (evaluator 0.3.2) print four:
  `[cosmos-eval] group: <site>/skills/<skill>/groups/<group>/`, then
  `[cosmos-eval] compare: <site>/skills/<skill>/compare?b=group%3A<group>  (pick A: a baseline group:<id>, branch:<name> or run:<id>)`,
  then `published:` and `s3:` as before; `<group>` is `COSMOS_EVAL_GROUP_ID` when set, else the run id (a
  one-run group). Open `group:` for this run's matrix; open `compare:`, which has B preselected, and pick A
  (`group:<id>`, `branch:<name>` or `run:<run_id>`) — or write the URL yourself (§ 3). The same values are in
  `published.json` beside `report.json` (`url`, `group_url`, `compare_url`, `s3_prefix`) for scripts.
- Never run two cells on the same GPU at once: every task container gets "GPU 0".

## 3. Reading the results

Use the GitHub Actions link to follow jobs. The Actions run number and dashboard
report ID are different. For detailed results, authorized reviewers can use
their organization's evaluation dashboard over the required network or VPN.
Obtain its address privately from a maintainer. Append `/runs/<run_id>/` for
the report ID beside a verdict or `/skills/<skill>/groups/<group>/` for the
group ID in the heading. Keep the address, report URLs and private transcripts
out of public PRs, logs and attachments. Share IDs and a public-safe summary.

- **Run page** `/runs/<run_id>/`: one tab per case × backend with the agent's `eval_report.md` (verdict,
  "First attempt: SUCCEEDED | FAILED", self-corrections), the transcript, the judge's assertion audit and
  correction ownership, the LV1/LV2 fix suggestions (file:line edits proposed into the skill), media and the
  verifier output; a Static box closes the kpi row of each cell tab (the run's static score — one score per run,
  not per cell). The fix suggestions and the corrections are the to-do list for the next skill revision.
- **Skill page** `/skills/<skill>/` (branch selector, `?branch=<name>` or `all`): the newest result per cell
  for a branch, the groups, the pass rate of the last runs and, right after "Pass rate", a "Static" tile with
  the version's static score (green ≥ 90, amber 70–89, red below 70; it links to the run report's section 4).
- **Group page** `/skills/<skill>/groups/<group>/`: the case × backend matrix of one skill version with
  `status`, `first_attempt` (1st ✓ / ✗), overall score, and the same "Static" tile for that skill version;
  `?asof=` views a group as it was after an earlier CI run.
- **Compare view** `/skills/<skill>/compare?a=<ref>&b=<ref>`: each ref is `group:<id>[@<ISO asof>]`,
  `branch:<name>` or `run:<run_id>` (colons may be URL-encoded as `%3A`, slashes as `%2F`). The API requires
  both A and B; the page with only B (what the launcher prints) or with neither shows pickers ("Choose both A
  and B to compare"). It shows per-cell deltas (improved / regressed / changed / same), first-attempt deltas,
  "Static · A" and "Static · B" tiles next to the Passed tiles (the delta on B, e.g. "−5 vs A")
  and "Copy as Markdown" (= `/api/skills/<skill>/compare?a=…&b=…&format=md`) for a PR description. Examples:
  `compare?a=group:ci-pr324-b50b766&b=group:ci-pr327-b7ad087` (the baseline group vs the final run of the fix
  PR) and `compare?a=branch:skills/generate-media-migration-and-eval-public&b=branch:skills/generate-media-fixes-public`
  (the newest result per cell on each branch).
- **API** for scripts: `/api/skills/<skill>/groups/<group>` (`cells[case][backend]`: `status`, `first_attempt`,
  `status_reason`, `run_id`), `/runs/<run_id>/files/report.json`,
  `/runs/<run_id>/files/cases/<case>/<backend>/{transcript.md,eval_report.md}`.

## 4. The loop that gets every cell to first-attempt PASS

The loop runs as a **separate PR stacked on the skill's PR** (base = the skill PR's branch), so the measured skill
and the eval-derived fixes are reviewed apart and the fixes PR merges into the skill PR's branch first. Every
iteration is proposed to the skill owner — which cells, which fix, which rerun, whether a full run is worth its
budget — and runs after their confirmation; nothing is pushed to the skill PR until the loop is done.

1. **Baseline**: run the full matrix on the skill PR (`/run-skill-eval`, or the dispatch) and open every cell that
   is not PASS with `first_attempt` PASS. The baseline group is the "before" of every later compare.
2. **Diagnose**: per cell read `eval_report.md` ("First attempt: FAILED — <root cause>", "Self-correction applied"),
   the judge's corrections with their ownership (only `skill`, and `framework` when the skill documents that
   command, need a skill change) and the LV1 suggestions (`file:line` edits into the skill). Group them by root
   cause. An `ERROR` whose reason is the model gateway, a budget cap, a runner or an agent service (for example
   Cursor's `[resource_exhausted]`) is not a skill finding: the cell retries such transient failures once by itself
   (0.3.3); if it still shows, rerun that cell — `rerun-failed`, or `force cells=<backend>/<case>` once it has three
   report-less results in a row.
3. **Fix** the skill in the fixes PR, never `eval/eval.config`: one commit per root cause, every addition marked as a
   skill note (or a declared in-block deviation when it lands inside notebook-verbatim text) and recorded in the
   skill's migration record.
4. **Re-measure only what changed**: locally with the launcher on the runner class that exposed the failure (host
   RAM, GPU size, cold cache; `COSMOS_EVAL_GROUP_ID=<group>` files it next to the CI cells, § 2), or in CI with a
   dispatch that carries `force cells=<backend>/<case>` (§ 1). Repeat 2–4 until every affected cell is
   first-attempt PASS.
5. **Proof**: a forced full run on the fixes PR head (`force`), about two hours and the full matrix's inference
   budget — a decision for the owner; the alternative they may choose is the compare view's newest result per cell
   (`compare?a=branch:<skill PR branch>&b=branch:<fixes PR branch>`, § 3).
6. **Describe**: the fix table (ID, problem, fix, where as `file:lines` permalinks at the head, evidence = the
   affected cells' report IDs before the fix, result = report IDs in the proof run). Include both group IDs
   and state whether `eval/eval.config` changed.

Worked example (PRs #324 → #327, October 2026): baseline group `ci-pr324-b50b766` 42/44 PASS, 14/44 first-attempt;
the fixes were developed in five iterations of per-cell reruns (a failing cell is re-run alone after each fix, the
full matrix only once the last cell passes), then proven with a full run on the fixes PR's head (group
`ci-pr327-b7ad087`): 44/44 PASS, 44/44 first-attempt; the branch compare view shows the newest result per cell.
