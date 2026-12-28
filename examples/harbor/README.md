# Train on a two-turn Harbor task

Run a synchronous text-only example on one Linux worker. A Qwen3 policy chooses a record, sees only that record and submits a code. The Harbor SDK reads the task and runs its verifier. The public Posttrain session records the sampled actions and their probabilities. One complete mixed-reward group drives one recorded GRPO update. The learner publishes its weights to an independent inference copy and starts a new task. A separate SFT step consumes one successful training episode from the same group, starting again from the original base.

These small [tasks](TASKS.md) were written for this example. The example measures whether the components work together. It cannot demonstrate learning progress or performance on a benchmark.

## Set up a separate environment

Use Python 3.12 on Linux, a local copy of this checkout and a fresh virtual environment. Run the commands from the repository root. The text packer in this workflow needs Transformers 5. Keep the root project's Transformers 4 environment separate. No model service, API key, Docker socket, or repository installation is needed.

```bash
venv=$(mktemp -d)
python3.12 -m venv "$venv"
source "$venv/bin/activate"
python -m pip install -r examples/harbor/requirements.txt
python -m pip check
python -m pytest -c /dev/null --noconftest -p no:cacheprovider -q examples/harbor
```

The explicit pytest command collects the example's tests independently of the root project's test naming and optional packages.

## Prepare local weights

The reference model is [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) at revision `c1899de289a04d12100db370d81485cdf75e47ca`. Use a local snapshot you are entitled to use. The training command reads local safetensors and tokenizer files and disables remote model code. With access to Hugging Face, download the snapshot once.

```bash
export MODEL="$PWD/../qwen3-06b-harbor"
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir "$MODEL" --include config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json merges.txt vocab.json
echo "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  $MODEL/model.safetensors" | sha256sum -c -
```

## Run and inspect

Use a private temporary directory on a local disk. Do not reuse an output path. Keep both the model and the task files immutable.

```bash
umask 077
work=$(mktemp -d)
export HF_HUB_OFFLINE=1 HARBOR_TELEMETRY=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
python -m examples.harbor.train --model "$MODEL" --out "$work/train" \
  --device cpu --seed 1089 --group-size 4 --max-draws 2
python -m json.tool "$work/train/report.json"
```

On Linux Arm64 the PyPI Torch 2.10 wheel in the CPU setup does not provide CUDA. For a GPU, start with a separate Python 3.12 environment with a compatible CUDA-enabled Torch build. Install the other dependencies with `python -m pip install -r examples/harbor/runtime.txt`, check `python -m pip check` and verify `torch.cuda.is_available()` before running the tests. On an allocated CUDA worker, use `--device cuda` with a fresh output path. Sampling uses a seeded CPU generator for both devices. Floating point differences across kernels can change probabilities and decisions. The policy runs in fp32 and keeps two model copies. Only the final RMSNorm scale learns. Checkpoints store that tensor and the AdamW state. Retain the original frozen model to reproduce the run.

- Each attempt has two one-token decisions, A or B, in the original vocabulary. The behavior and recorded GRPO policies use exactly that action support. Both paths use the same explicit ChatML template without a reasoning prefix. Only the actions receive GRPO loss. The learner recomputes each decision on its original prompt prefix for both the pre-update check and the gradient step. This keeps the forward shapes aligned with rollout. The example verifies each action's log probability before updating, with absolute tolerance 0.001.
- A draw uses a single task instance and one policy version. The action generator advances across attempts. A completed wrong decision yields zero. An invalid action, timeout, verifier error, missing score or incomplete trace aborts the run. A uniform group stays on disk and can never update the model. The next draw uses the next task seed. Exhausting the draw budget fails the run.
- The learner accumulates one group and steps once. The report records gradients, parameter changes, checkpoints and replica digests. A near-zero average GRPO loss at the original policy is expected for centered advantages. Check the parameter change and step count.
- The post-update request uses the independent evaluation task and version 1. Evaluation cannot enter the training group or the SFT dataset. It witnesses publication only. To exercise distinct lookup rows and distinct training and evaluation tables, use seed 1143 and group size 8.
- Each positive training attempt retains an independent SFT snapshot. The first positive supplies one JSONL row. SFT uses full-vocabulary prediction with supervision on the two original actions and the two end markers. The example checks the exact action positions against the associated RL segment.
- Use `draw-*/verdicts.json` to follow a group to its attempt manifests, result records, task inputs, raw verifier files and sealed trajectories. The controller checks digests against its own in-memory receipts. This is a direct producer-to-trainer example for a trusted local directory. Do not use it to attest arbitrary historical inputs.

## Scope

The example uses the stock Harbor Task and Verifier with a restricted local transport. The model cannot execute commands. A trusted interpreter runs the bundled verifier against private trial files. Use a separate sandbox for arbitrary code, agents or task suites. The reference does not implement a distributed server, remote weight transfer, a full Harbor Job, retry recovery, or a general agent launcher. No default Posttrain algorithm or deployment configuration changes.
