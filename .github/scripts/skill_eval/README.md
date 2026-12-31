# Skill-eval CI orchestrator

The [skill-eval workflow](../../workflows/skill-eval.yml) evaluates an open PR at a specific head commit.
A **cell** runs one evaluation case with one backend. Follow the jobs in Actions for live progress.
A GitHub-hosted publisher posts the plan and final results to one bot comment per head.

[`run_matrix.py`](run_matrix.py) uses Python 3.10+ and the standard library.
[`.github/skill-eval.yml`](../../skill-eval.yml) controls backend selection, model routes and runner labels.

## What triggers it

Runs are opt-in. Use the workflow on the default branch.

| Trigger                                         | Same-repository PR                                                     | Fork PR                   |
| ----------------------------------------------- | ---------------------------------------------------------------------- | ------------------------- |
| New PR comment beginning with `/run-skill-eval` | Parse arguments from the first line                                    | Hosted static review only |
| Apply a trigger label                           | `pull_request_target` uses the base workflow and checks the event head | Skipped                   |
| Manual dispatch with `pr_number`                | Choose `full` or `smoke` and optional `args`                           | Refused                   |

The GitHub-hosted `gate` job checks permissions without checking out any code. A commenter must be
a repository owner, member or collaborator. For all triggers the gate queries the collaborator API
and requires `write`, `maintain` or `admin`. When the retry actor differs, the gate also checks
that actor. It resolves the current open PR, rejects a missing head repository or stale label event,
and records the PR number, head SHA, head ref and base SHA. Reactions to comments are best effort.

### Fork review

An authorized maintainer can comment `/run-skill-eval` on a fork PR. The hosted `fork-review` job
checks out only the trusted control revision. [`review_fork.py`](review_fork.py) uses read-only
GitHub API calls to list changed files and inspect changed `eval/eval.config` blobs as JSON.
It checks the blob identities and rechecks the open fork, head and base after reading the file list.
The Actions job summary shows counts and handoff steps. An incomplete file list, malformed config
or changed head fails the review. Limits are 3,000 changed files, 32 configs and 256 KiB per config.

This path never checks out or runs fork code, acquires a self-hosted runner or receives evaluation
credentials. A successful review covers only the checked definitions. It gives no execution approval.
Review the entire diff at the recorded SHA, including scripts and dependencies. Transplant only approved
changes into a branch in this repository, verify the resulting diff and request evaluation on a new
same-repository PR. Review any subsequent changes again. Approval to run ordinary PR checks does
not grant access to the evaluation pool.

## Trigger arguments

Use space-separated tokens in a comment or dispatch `args`. The four labels map to the first four modes.

| Argument                    | Label                   | Effect                                                                                                                                 |
| --------------------------- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| None                        | `run-skill-eval`        | Changed skills, with [cache reuse](#re-running-cache-semantics)                                                                        |
| `smoke-only` or `smoke`     | `run-skill-eval-smoke`  | Canary only, also available as dispatch scope `smoke`                                                                                  |
| `rerun-failed`              | `run-skill-eval-failed` | Reuse eligible PASS results                                                                                                            |
| `force`                     | `run-skill-eval-force`  | Run selected cells even when scored                                                                                                    |
| `with-smoke`                |                         | Include the canary before skill jobs                                                                                                   |
| `cells=<pattern>,<pattern>` |                         | Scope the selection to matching cells. Aliases are `rerun=<patterns>` and `rerun <patterns>`                                           |
| `group=<id>`                |                         | Override the dashboard group for every skill. Use 1–100 letters, digits, dots, underscores or hyphens, starting with a letter or digit |

Patterns match `<backend>/<case>` or `<skill>/<backend>/<case>` using case-sensitive shell globs.
`*` can cross slashes. Every pattern must match a planned cell. An empty list or a pattern missing
a slash stops planning. Check the plan log for warnings about unknown arguments. A misspelled token
can be ignored, leaving default selection in effect.

- `/run-skill-eval cells=opencode/*` runs the matching cells that still need a result.
- `/run-skill-eval smoke-only force cells=cosmos3-ci-smoke/codex/smoke-hello` exercises one canary cell even if cached.
- `/run-skill-eval rerun-failed` retries unresolved and failed cells subject to the reportless limit below.

## Which skills run

The planner compares `BASE_SHA...HEAD_SHA` via GitHub, including both sides of renames.
If the API fails or reaches its 300-file limit, the full-history candidate checkout supports
`git diff --name-only --no-renames -z <base>...HEAD`. If neither source works, planning fails.
Changed files select the skill that contains them. Skills can live directly under `.agents/skills/`
or one level deeper in `inference/` or `optimizations/`. Those two group directories are reserved
under `.agents/skills/` (no root `SKILL.md` or `eval/`, and no grouped skill named `eval`,
`inference` or `optimizations`). The planner rejects duplicate skill names and lists the
conflicting paths. Fork reviews check configurations in all three locations. Edits to group indexes
alone select no skills. The planner reads `eval/eval.config` at the PR head and combines the case IDs
in file order with the configured backends. Check the plan log for deleted skills or missing configs. Each matrix can have up to 256 jobs.

Trusted adapters can declare shared inputs in `SKILL_DEPENDENCIES`. The planner unions the affected
case patterns across all changed inputs. Ordinary edits within a skill select its full set of cases.
An explicit `skills: [a, b]` in the control config bypasses automatic skill detection.

The [canary](cosmos3-ci-smoke/) lives alongside the driver. Its two file-writing cases each request
**one GPU** in [eval.config](cosmos3-ci-smoke/eval/eval.config). With four backends a fresh smoke
plan has eight cells. A full run includes the canary only on request unless `smoke: true` or
`smoke: false` overrides that choice. Smoke-only scope skips skill detection.

## What it does

1. **Plan.** On a self-hosted runner, `plan` checks out the default-branch workflow revision in
   `control` and the approved head in `candidate`. It invokes `run_matrix.py plan --defer-publish`
   with the control config, verifies the checkout and current PR, resolves dashboard groups and reuse,
   and emits the two job matrices. It uploads `cosmos-plan.json` as `cosmos-plan` and passes its SHA-256
   and plan attempt as job outputs. Planning is serialized per PR.
2. **Announce.** A hosted `announce` job uses [`publish.py`](publish.py) to post the plan.
   Evaluation can proceed even if the comment API is unavailable.
3. **Run cells.** Each job checks the plan digest, acquires the [runner lock](#runners) and runs
   `run_matrix.py cell --defer-publish` from `control` against `candidate`. The driver checks the
   checkout and the live PR head again before launch. Each job attempts to upload its result as
   `cell-<skill>-<backend>-<case>` with 30-day retention. A failed canary job blocks the skill
   matrix. A skipped canary permits it. Cells within a matrix run with `fail-fast: false`.
4. **Report.** After successful planning, the hosted `report` job collects the plan and separate
   cell artifacts even when jobs fail. It publishes the final table. The Actions link in the comment
   shows job-level detail. The hosted publisher needs no dashboard network access.
5. **Labels.** After an authorized label trigger, the hosted cleanup job removes the four trigger
   labels so a maintainer can apply them again.

### Publication checks

The two hosted writers share a per-PR concurrency group. They use a trusted checkout with
`pull-requests: write` and read access to contents and Actions. They never check out the candidate.
The planner and execution jobs have read-only GitHub permissions. The gate may react to comments
and the label job may remove trigger labels.

The publisher verifies the plan digest, GitHub server, repository, PR, head, run and plan
attempt. It checks each artifact against the exact cell and the attempt of the job that produced
it. On a retry it inspects the paginated job history. A report-only retry can reuse existing
artifacts. A rerun that fails before writing a new result leaves a missing result and fails
the report job. Each GPU job starts with a fresh results directory.

The publisher rechecks the open PR and updates only the matching `github-actions[bot]`
comment for this head. It rejects duplicate bot comments. The only links are to GitHub commits
and Actions runs. The group ID identifies a skill version and the report ID beside a verdict
identifies an individual evaluation. Large matrices fall back to group IDs and the workflow
artifacts. The publisher checks the rendered text immediately before each write. Both hosted
writers work without a dashboard endpoint. Only the planner and GPU steps receive the masked
endpoint, and they omit it from cache logs, outputs and uploaded artifacts.

A malformed evaluation definition stops planning. A removed skill or absent definition appears
under **Not evaluated**.

### Secrets

Only the same-repository **Run the cell** step receives the inference key. Configure the Actions
secret `COSMOS_SKILL_EVAL_NVIDIA_API_KEY`. The fallback is the older `NVIDIA_API_KEY` secret.
The step exports `NVIDIA_API_KEY` and fails before launch if both are empty. Use the repository
secret settings or `gh secret set COSMOS_SKILL_EVAL_NVIDIA_API_KEY --repo <owner>/<repo>` with
the interactive prompt. Keep values out of commands, logs, artifacts and source files.

The launcher forwards the key via Docker's `-e NVIDIA_API_KEY`, which takes precedence over the
runner's optional `~/cosmos-skill-eval.env`. Raw launcher diagnostics stay on the runner. The driver strips
GitHub job tokens and Actions command-file paths from the launcher environment. Checkout steps
disable credential persistence. The control checkout protects the orchestration code and publisher.
**Same-repository evaluation still executes candidate instructions** on the GPU infrastructure with
access to evaluator services. Review the candidate and its required capabilities before requesting it.

## Statuses

| Mark | Interpretation                                                 |
| ---- | -------------------------------------------------------------- |
| 🟢   | PASS with a first-attempt pass recorded by the evaluator       |
| 🟡   | PASS after correction                                          |
| ✅   | PASS without first-attempt data                                |
| 🔴   | FAIL verdict                                                   |
| 🟠   | PARTIAL result                                                 |
| ⚠️   | NO-REPORT when linked, or a missing artifact when unlinked     |
| 💥   | Published ERROR when linked, or a launcher error when unlinked |
| ⏳   | Scheduled in the plan                                          |
| —    | Outside selection with no compatible result to display         |

In the hosted workflow, `ERROR` and `NO-REPORT` fail a cell job even if the evaluator published a
report. A scored `FAIL` or `PARTIAL` can still have a successful Actions job. A failed canary
job blocks the skill matrix. The first-attempt mark reflects the evaluator's rubric, which can
allow agent setup corrections. Use the report ID to look up the verdict and supporting evidence.

Before each launch the driver checks the latest two completed jobs for that backend in the current
run attempt, counting successes, failures and timeouts. If both failed or timed out it blocks the
launch. Jobs already running can finish. Other backends continue within the active matrix. If the
job history API is unavailable, the driver logs a warning and relies on runner preflight. This check
is separate from the [per-cell retry limit](#re-running-cache-semantics) across runs.

A missing artifact can indicate a preflight failure, skipped job or upload failure. Inspect the
Actions job first. The final publisher flags missing selected outcomes and fails the report job.

## Runners

Keep one runner process per node. The planner uses `self-hosted` and `cosmos-skill-eval`.
Cells also require `h100`. The configured `multi_gpu_runner_label` is `cursor-serial`, the
additional label on the four-GPU runner. `serial_backends: []` leaves all backends free to
use any compatible runner. Set `serial_backends: [cursor]` to require the `serial_runner_label`
for Cursor again. Inspect runner registration, labels and availability with
`gh api repos/<owner>/<repo>/actions/runners --jq '.runners[] | [.name, .status, .busy, [.labels[].name]]'`.
Use the evaluator repository's `onboard-runner.sh` when provisioning a new leased node.

[`runner_preflight.py`](runner_preflight.py) wraps the cell command. The case's `gpus` overrides
the skill default, including an explicit zero. An absent count defaults to zero. The wrapper
holds an advisory file lock through execution, checks free task space and looks for running
controllers using the same image name. For a GPU cell it checks the device count and requires
every visible GPU to be idle and within the memory limit. Docker receives a device count and
could otherwise assign a busy device. CPU-only cases still share the workspace lock.

Set these optional values in the **runner environment**. Use the same lock path for all
participating workers sharing a host. The lock coordinates wrappers that use it. Other
workloads can still acquire resources after the check.

| Variable                           | Default or effect                                                                                                                        |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `COSMOS_SKILL_EVAL_LOCK_FILE`      | Absolute path, default `~/.cosmos-skill-eval-<hostname>.lock`. Keep it outside checkouts and separate from the launcher's workspace lock |
| `COSMOS_SKILL_EVAL_WAIT_SECONDS`   | Retry busy resources for 300 seconds when wrapping a command, zero for a standalone check                                                |
| `COSMOS_SKILL_EVAL_MIN_FREE_GIB`   | 10 GiB on the marked task filesystem or the checkout filesystem. Raise this for uncached models and images                               |
| `COSMOS_SKILL_EVAL_MAX_USED_MIB`   | 512 MiB per visible GPU                                                                                                                  |
| `COSMOS_SKILL_EVAL_LEASE_END`      | Optional ISO 8601 timestamp with timezone. Require at least three hours remaining when set                                               |
| `COSMOS_SKILL_EVAL_REQUIRED_PORTS` | Optional comma-separated TCP ports for deployments requiring fixed host ports                                                            |

Runner preflight limits requested credential names to `HF_TOKEN` and `GITHUB_TOKEN`.
Cosmos also permits `NGC_API_KEY`. Provision only scoped data credentials on the host.
This check does not sandbox setup scripts or Docker.

For per-host route checks, operators can set `COSMOS_SKILL_EVAL_ROUTE_PROBE` to
an absolute executable path owned by root, with protected parents and no symlinks.
The controller passes the backend, model override (empty for the image default)
and image as positional arguments. It supplies only a standard `PATH` and
discards output. Use a host service with its own credentials to verify a minimal
generation and judge call. A nonzero exit or 45-second timeout stops launch.
With the variable unset, request a canary to exercise the live routes before a
large run. Test the deployed evaluator image on each runner class first.

## Runner health (why the Docker gate exists)

A Docker socket ownership change once caused 31 consecutive launcher failures
([Actions run](https://github.com/NVIDIA/cosmos-framework/actions/runs/39215832922)).
Keep socket mounts read-only where supported. The Docker API remains a privileged interface
even through a read-only mount.

The wrapper defers a Docker socket permission error to the driver's existing health check.
`docker_check` runs `docker info`. On failure `docker_repair` runs the configured command
(`sudo -n chgrp docker /run/docker.sock`) and repeats the check. A cell waits up to
`docker_wait_minutes` (default 30), polling once per minute. A launcher socket failure gets
one retry after the health check. The prior log survives as `*.log.prev`. Both launcher attempts share a
three-hour budget. The Actions job allows 240 minutes including setup, waits and uploads.
Immediately before each attempt the controller checks the PR head and backend again.

## Skill versions and dashboard groups

The plan snapshots the skill version, group and evaluation environment. A skill version includes
the directory's `content_sha256`, its Git `tree_sha` and `equivalent_commits`. The content hash
covers regular files in POSIX relative-path order, including `eval/eval.config`. It skips
`__pycache__`, `.DS_Store` and `*.pyc`. For each file the hash input is the relative path,
a NUL byte, the hexadecimal SHA-256 of the file bytes and a newline. Use the evaluator's
`cosmos_eval.metadata.skill_content_sha256` to check the corresponding manifest field.

For a self-contained skill, matching content or an equivalent Git tree can establish the version.
For declared shared inputs the planner also records Git object IDs in `dependency_shas`.
A matching skill directory alone cannot establish compatibility. `compatible_cases` identifies
individual cases whose dependencies stayed unchanged. This allows reuse for unaffected cases even
when other cases need to run again.

Each skill heading includes its group ID. A `group=` override
takes precedence. Otherwise the planner selects the most recent fully compatible group for this
PR. An incompatible image, model or version in a group disqualifies that group. The default
Framework group is `ci-pr<N>-<sha7>`. When that name is already occupied by an incompatible
group, the planner adds the run ID and attempt. Published reports remain available individually.

## Re-running (cache semantics)

The planner reads `<dashboard>/api/catalog?skill=<skill>` and checks the newest matching result
for each case and backend. The planner and publisher compare workflow IDs only when the
server, repository and PR number match the current PR. A late result from an older workflow
cannot hide a newer failure from `rerun-failed`. Within a workflow, known attempts keep their
numeric order. Reports missing an attempt are inserted by `created_at`. Manual results and
records without a confirmed PR can still be reused by content and date.

A dated report takes precedence over an undated cached report when workflow metadata cannot
settle the order. A retry that failed before producing a report remains visible even when
its start time is missing.

GPU retries must use the planned image. Start a new run if the evaluator image changes.
Each retry reports the executing job's attempt while retaining the plan attempt for validation.
A known change to the evaluator image or configured
Codex or Cursor model prevents reuse. Missing legacy environment fields cannot establish which
image or model was used. Inspect those reports before using them as a baseline.

- Default mode reuses `PASS` and `FAIL` verdicts. A yellow PASS counts as scored.
- `rerun-failed` reuses only `PASS`. `force` bypasses reuse for selected cells.
- `PARTIAL`, `NO-REPORT` and `ERROR` are ineligible for normal reuse. A newer reportless result
  supersedes an older PASS. Legacy failures with a reportless verdict are also excluded.
- After three consecutive reportless results in the same environment the planner retains the last
  result and stops automatic retries. Inspect the failure before using an explicit `cells=`
  selection or `force` to retry.
- For cells outside a selector the plan can display a compatible earlier result. A dash indicates
  that no result was carried forward. A dashboard outage can cause cache misses and extra jobs.
- Overlapping runs reconcile each cell before publication. The bot comment stores a compact
  record of job ownership, freshness, verdicts and IDs for the same head, image and models.
  A new selection replaces the old verdict while it runs. An older workflow can still fill its
  own rows when it finishes late. A newer selection of the same cell wins. An older cache
  snapshot cannot turn a newer failure into a pass. The latest workflow keeps the heading.

## Config

Keep [the configuration](../../skill-eval.yml) flat. It accepts scalar values, inline lists and
`#` comments. The four configured backends are `claude`, `codex`, `cursor` and `opencode`.
The Codex route is `openai/openai/gpt-6-astra`. Cursor uses `cursor/cursor-grok-4.6-high`.
The driver passes `COSMOS_EVAL_CODEX_MODEL` or `COSMOS_EVAL_CURSOR_MODEL` to that backend.

Configure the Actions variable `COSMOS_SKILL_EVAL_IMAGE` and the repository secret
`COSMOS_SKILL_EVAL_DASHBOARD`. They override the committed placeholders. Export the same variables for local use.
Confirm the image and model routes deployed on each runner. The evaluator needs per-case GPU
support (0.3.5 or later) and a launcher that forwards the inference key from its environment.

The configured launcher is `~/cosmos-skill-eval-src/scripts/cosmos-skill-eval`. It receives
`--image`, `--skill-src`, `--output-dir`, `--github-env` and the selected backend and case.
The checkout is mounted at `/workspace/skill-source`. The driver passes the group ID and content
hash in `COSMOS_EVAL_GROUP_ID` and `COSMOS_EVAL_SKILL_CONTENT_SHA`. It writes a synthetic PR event
to `<workdir>/event-<sha7>.json` for provenance. Under `~/ci-skill-eval/<sha7>/` look for
`<skill>-<backend>-<case>.log` and the output directory of the same stem. Inside it, the skill's
`published.json` supplies the dashboard link and `report.json` supplies the first-attempt mark.

## Resuming

- **Comment publication failed.** If the plan and result artifacts are intact and the PR head
  is unchanged, retry just the `report` job. This reuses the saved plan attempt and does not
  launch cells. A failed announcement alone needs no retry if the final comment was published.
- **Missing result or runner error.** Inspect the corresponding Actions job and runner log.
  Resolve the cause first. Allow time for the dashboard catalog to refresh, then use a targeted
  trigger. Check the plan for reused cells, especially after a partial run.
- **Head changed.** Review the new head and submit a new trigger. A stale run cannot publish
  to the new head.
- **Repeated service or capacity failures.** Check the lease, models, Docker, free GPUs and disk.
  Try one selected case after recovery before requesting a broader run.

## Local checks

The default `run` mode processes the matrix sequentially. `--dry-run` in that mode prints the
plan without starting the launcher. `--no-github` uses local Git history and prints would-be
comments. Dashboard reads can still occur. Ensure `BASE_SHA` and a merge base are available.
The direct `plan`, `cell` and `report` modes retain the legacy GitHub comment and ledger path
for existing callers. Direct `report --no-github` prints the plan state without reconciling
the downloaded artifacts. The hosted workflow uses `--defer-publish` for `plan` and `cell`,
then calls `publish.py` separately. In legacy cell mode, any published status can exit
successfully. Check the recorded verdict when interpreting the result.

Run these examples from the repository root with the deployment variables configured.

```bash
driver=.github/scripts/skill_eval/run_matrix.py
config=.github/skill-eval.yml
export HEAD_SHA=$(git rev-parse HEAD)
export BASE_SHA=$(git merge-base HEAD origin/main)

# Preview changed skills, with or without the canary.
python3 "$driver" --config "$config" --checkout . --dry-run --no-github
python3 "$driver" --config "$config" --checkout . --dry-run --no-github --trigger-args with-smoke

# Exercise the plan and one cell using the fake launcher.
tmp=$(mktemp -d)
python3 "$driver" plan --config "$config" --checkout . --no-github --plan-out "$tmp/plan.json" \
  --trigger-args 'smoke-only force cells=codex/smoke-hello'
python3 "$driver" cell --config "$config" --checkout . --no-github --plan "$tmp/plan.json" \
  --skill cosmos3-ci-smoke --backend codex --case smoke-hello --fake-launcher --results-dir "$tmp/results"

# Run the full sequential CLI with a stub launcher.
python3 "$driver" --config "$config" --checkout . --fake-launcher --no-github
```

The [orchestrator tests](../../workflows/skill-eval-tests.yml) use pytest and local fixtures.
Run them independently of the Framework training environment.

```bash
uvx --with pytest python -m pytest .github/scripts/skill_eval/tests -q
uvx ruff check .github/scripts/skill_eval
uvx ruff format --check .github/scripts/skill_eval
```
