# Resume decision CPU check

On resume, FailureGen skips a run only when its directory holds the completion marker and a video that still decodes. [`make_fixture.py`](make_fixture.py) builds three disposable run directories that exercise this decision without a model, a GPU, or the inference bundle. Each directory has a `.complete` marker and no claim.

| Directory   | `synth.mp4`                           | Decision |
| ----------- | ------------------------------------- | -------- |
| `valid`     | 17 frames, 960 × 960, 5 FPS           | `done`   |
| `empty`     | zero bytes                            | `take`   |
| `truncated` | the first 64 bytes of the valid video | `take`   |

## Run the check

Install the [application package](../../failuregen/pyproject.toml) with its base dependencies first. They include PyAV, which both the fixture and the decision use. Run from `assets/failuregen/`:

```bash
uv sync
uv run python ../smoke/resume/make_fixture.py /tmp/failuregen-resume
uv run python - <<'PY'
from pathlib import Path

from failuregen.runner import decide

root = Path("/tmp/failuregen-resume")
for name in ("valid", "empty", "truncated"):
    print(f"{name}={decide(root / name, claim_timeout_s=900)}")
PY
```

Without uv, `python -m pip install .` in the same directory installs the same base dependencies; drop the `uv run` prefixes.

Expected output:

```text
valid=done
empty=take
truncated=take
```

[`decide`](../../failuregen/src/failuregen/runner.py) is the function the runner calls for each run of a manifest: `done` keeps the output, and `take` claims the run for rendering by creating `.claim` in it. The marker and the video stay in place.

Call `decide` once per directory and keep what it returns; to save the decisions, redirect the output of that one run to a file. A second call on `empty` or `truncated` finds the claim the first call left and returns `claimed` until that claim is 900 seconds old. The fixture also refuses to write into an existing directory. To repeat the check, build a new fixture at another path and set `root` to it.
