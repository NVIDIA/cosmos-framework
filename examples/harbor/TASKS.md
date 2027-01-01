# Two-turn Harbor tasks

A policy chooses which record to look up, observes that single record and then submits one letter. The training task routes a parcel to a bin. The independent evaluation task selects a microscope filter. Both use the fixed alphabet A and B for both decisions. A key and its code can differ. The available choices reveal nothing about the correct response.

Each task has a static default case. A nonnegative seed generates a new target and two codes using a split-specific random stream. The adapter creates a complete trial input under the log directory before any decision. A seed controls the task only. Keep it fixed across policy samples in one group and vary the policy sampling independently. The cases are deliberately small. Different seeds can generate the same case. Keep evaluation traces out of training and report any measured results as engineering checks.

## Run an interactive check

Use Linux, Python 3.12 and the unmodified PyPI package harbor==0.24.0 with its dependencies. The adapter uses the SDK Task and Verifier directly in an existing isolated CPU environment. No network access, model, shell tool or image build is required during a trial.

From this directory on a compute worker, use a fresh private directory for each trial.

~~~bash
root=$(mktemp -d /tmp/harbor-example.XXXXXXXX)
python3 adapter.py --split train --seed 7 --workspace "$root/work" --logs "$root/logs"
~~~

Enter exactly one lookup command. After observing its result, enter one submission. The command-line program marks these runs as controlled. It never saves a training trajectory.

| Turn | Permitted text       | Equivalent structured call       | Observation                                                |
| ---- | -------------------- | -------------------------------- | ---------------------------------------------------------- |
| 1    | lookup A or lookup B | step("lookup", {"key": letter})  | Selected key, its actual code and the second choice prompt |
| 2    | submit A or submit B | step("submit", {"code": letter}) | Submission recorded.                                       |

## Connect a policy

Construct HarborSession(split, workspace, logs, seed=None) from adapter.py. Use separate absolute paths under an application-owned private directory. Missing directories are created. Existing directories must be empty. The caller chooses the split, paths and seed before the model runs.

- Send only session.instruction and the available actions to the model. Keep the filesystem, session internals and grade inaccessible to it.
- session.choices() returns ["A", "B"] at both decisions and [] after the submission. Pass the model's actual choice to session.choose(letter). Its return value is the next observation string.
- Alternatively, use session.tools and session.step(name, arguments), or session.apply(command). Both action methods return a dictionary with observation and done. Extra arguments, path strings, repeated lookups, missing lookups, invalid letters and commands after submission raise ValueError.
- Once session.done is true, await session.verify() exactly once. A synchronous caller can use asyncio.run(session.verify()). A completed trial scores 1 only when both the requested key and its correct code are recorded. A valid wrong decision scores 0. Missing decisions, stale results, malformed files and verifier exceptions are failures. Never convert these failures into a scored zero.

The restricted transport uses only the SDK's fixed verifier requests. It reads the instance's records.json and creates lookup.txt and submit.txt exclusively. Harbor discovers tests/test.sh by name. The adapter checks the script digest and runs it as Python without evaluating a shell command, changing users or altering permissions. The verifier checks actual files against the separate original reference. Harbor reads verifier/reward.txt and parses the grade. The adapter enforces the order of operations. An unrestricted shell with access to grading files would invalidate that guarantee.

Use one trusted controller per private directory. This adapter limits a model that can only emit the defined actions. It provides neither OS isolation against hostile local processes nor a full Harbor Job, model server, trajectory recorder or trainer. The caller must supply process isolation and retain the policy decisions, observations, sampling contract and actual trainer receipts for any training claim.
