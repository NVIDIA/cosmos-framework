# Evaluation

For tokenizer reconstruction, point-cloud generation, temporal consistency and
object metrics, see [LiDAR evaluation](./lidar_evaluation.md).

`cosmos_framework.scripts.eval` scores a checkpoint against ground truth. It has two paths, and
`--dataset.model-mode` picks one:

| `--dataset.model-mode`                                           | What runs                                                                                                                         | Per-sample metrics                                                    |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `joint` (default), `forward_dynamics`, `inverse_dynamics`, `wam` | Loads samples from a training dataset config, generates each one with the model, then scores it against the sample's ground truth | `forward_dynamics`: PSNR. `inverse_dynamics`: action MSE. `wam`: both |
| `vision`                                                         | Scores videos you have already generated against a directory of ground-truth videos. It loads no model and needs no GPU.          | PSNR                                                                  |

`joint` runs all three action modes, one after the other.

## Action evaluation

The dataset comes from the `config.yaml` that training saved in the run directory. Evaluate a
checkpoint that has been exported to Hugging Face safetensors (see
[Training → Export checkpoint](./training.md#export-checkpoint-to-hugging-face-safetensors)):

```shell
torchrun --nproc-per-node=8 -m cosmos_framework.scripts.eval \
  -o outputs/eval \
  --checkpoint-path $RUN_DIR/model \
  --dataset.config-file $RUN_DIR/config.yaml \
  --dataset.model-mode forward_dynamics \
  --dataset.num-samples 16
```

Common dataset arguments:

- `--dataset.model-mode`: the mode to evaluate (see the table above).
- `--dataset.num-samples N`: evaluate at most `N` samples per mode. By default the `N` samples are
  a deterministic pseudo-random subset of the candidates (stable for the same dataset label and
  seed), not the first `N`.
- `--dataset.sample-selection-strategy {deterministic_random,first}`: how `--dataset.num-samples`
  picks its subset. Use `first` for the leading samples.
- `--dataset.sample-selection-seed S`: seed for `deterministic_random` (default 42).
- `--dataset.dataset NAME`: choose one dataloader or dataset by name when the config defines
  several. If you leave it out, the first one is used.
- `--dataset.dataset-split {val,train,full}`: the split to load. The default is `val`. With
  `val` or `full`, training-only caption dropout is turned off.
- `--dataset.sample-stride K`: evaluate every `K`-th sample.
- `--dataset.dataset-kwargs` / `--dataset.transform-kwargs`: override fields of the inner dataset
  config or the outer dataset config (for example its transform) before instantiation. Nested
  dictionaries are merged, and `resolution` is only written when the dataset config declares it.
- `--no-compute-metrics`: generate the samples and skip scoring.

The usual setup arguments, such as `--checkpoint-path`, parallelism and sampling overrides, work
the same way as in [Inference](./inference.md).

For video metrics, the ground-truth clip is taken from the batch before generation starts. Its
reflection padding is removed and it is cropped to the tokenizer's spatial alignment, so it has
the same height and width as the generated `vision.mp4`. For action metrics, the generated action
is compared with the raw ground-truth action (`action_raw`). If the batch has a channel mask
(`action_valid_mask`), only the valid channels count.

Outputs, under `-o`:

- `<dataset>/<mode>/<index>/`: the generated outputs and that sample's `metrics.json`.
- `metrics_aggregate.json`: `{mode: {metric: {mean, count}}}`, collected from every
  `metrics.json` under the output directory.
- `benchmark.json`: timings, written only with `--benchmark`.

## Scoring pre-generated videos

To score videos produced by [`cosmos_framework.scripts.inference`](./inference.md), point the
script at the predictions and at a directory of ground-truth videos:

```shell
python -m cosmos_framework.scripts.eval \
  -o outputs/eval_vision \
  --checkpoint-path "" \
  --dataset.model-mode vision \
  --predictions-dir outputs/inference \
  --gt-dir /path/to/gt_videos
```

No model is loaded in this mode. The CLI still requires `--checkpoint-path`, so pass an empty
string. Use a fresh evaluation directory for each run.

For example, if a native Sim-Bimanual or Sim-Transfer run writes
`outputs/inference/selected/sample/vision.mp4`, the command above pairs it with
`/path/to/gt_videos/sample.mp4` and writes `outputs/eval_vision/selected/sample/metrics.json`.
Leave the inference directory intact, including `sample_args.json`. The evaluator uses that
file to distinguish numeric sample names from output indices.

- `--predictions-glob` (default `**/vision.mp4`) selects the prediction files under
  `--predictions-dir`. If a rerun leaves both single and numbered videos for the same
  sample, select one layout explicitly. For example, use
  `--predictions-glob 'selected/sample/vision.mp4'` for the single output or
  `--predictions-glob 'selected/sample/*/vision.mp4'` for the numbered outputs.
- The scorer excludes videos marked `skip` or `error` in `sample_outputs.json`.
  A sample-level failure also excludes numbered videos without a success receipt.
  If a selected numbered output reports success but the sample reports failure,
  the scorer cannot tell which run came last. It stops before writing scores.
  Rerun inference in a fresh directory. Standalone videos without receipts remain eligible.
- Both `<group>/<key>/vision.mp4` and `<group>/<key>/<output_index>/vision.mp4` use
  `<gt-dir>/<key><gt-extension>` (default extension `.mp4`). Each numbered output gets its own
  score against the same target. For other file names, the key is the file stem. Predictions
  with no matching ground truth are logged and skipped.
- If the frame counts differ, both clips are trimmed to the shorter one. Generation produces
  `4k+1` frames, while the ground truth keeps its original length. A difference in height or
  width skips that clip.
- Metrics are grouped by the path between `--predictions-dir` and the sample directory.
  If two predictions would write the same `metrics.json`, such as `group/sample.png` and
  `group/sample/vision.png`, scoring stops before writing either result. Narrow
  `--predictions-glob` or score each selection in a separate run.
  Predictions at the top level are grouped under `default`. Each `metrics.json` is written to the
  same relative location under `-o`. The vision summary in `metrics_aggregate.json` uses only
  scores written by this run. Older per-sample files can still be present in a reused directory.

### From a Nano training run to a video score

After [exporting the checkpoint](./training.md#export-checkpoint-to-hugging-face-safetensors),
keep `RUN_DIR` set to the same training run. Set `REQUEST` to a single
[video request](./inference.md#quick-start) with `name` set to `i2v/sample`
and `num_outputs` set to `1`. Set `GT_DIR` to the directory containing the
matching `sample.mp4`. Keep the default [guardrails](./inference.md#guardrails) enabled.
Use the same resolution and time interval for both clips.

Run the following commands from the repository root with four GPUs.
Each invocation of `mktemp` creates a clean directory for one comparison.

```bash
WORK_DIR=$(mktemp -d "$RUN_DIR/eval.XXXXXXXX")
torchrun --standalone --nproc-per-node=4 -m cosmos_framework.scripts.inference \
  --parallelism-preset=throughput --checkpoint-path "$RUN_DIR/model" \
  -i "$REQUEST" -o "$WORK_DIR/predictions" --seed=0 --prompt-upsampling=False
python -m cosmos_framework.scripts.eval \
  --checkpoint-path "" --dataset.model-mode vision \
  --predictions-dir "$WORK_DIR/predictions" --gt-dir "$GT_DIR" -o "$WORK_DIR/scores"
```

Check `$WORK_DIR/scores/metrics_aggregate.json`. For this single request,
`i2v.psnr.count` should be 1 and `i2v.psnr.mean` should be finite.
