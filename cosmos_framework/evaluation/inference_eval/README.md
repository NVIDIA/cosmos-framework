# Dataset-driven inference and evaluation over the standalone route

Legacy `packages/cosmos3/cosmos3/scripts/eval.py` + `eval_utils.py` (retirement map 4b) over the dataset request source of
`inference/preprocessing/dataset_requests.py` (map 4a; legacy `dataset.py` / `dataset_samples.py` / `sample_selection.py`).

- `run.py` — the entry. `dataset.model_mode` `joint` / `forward_dynamics` / `inverse_dynamics` / `wam`: the dataset of a training
  recipe (Hydra `config_file` + `experiment`, or a serialized YAML) is iterated as `(sample, data_batch)` pairs, each pair runs through
  the Inferencer's prepared-batch entry (`generate_prepared_batch`, the original's direct batch entry) and is scored against the
  batch's ground truth (`metrics.json` per sample, `metrics_aggregate.json`). `vision`: score pre-generated videos against a GT
  directory, CPU only.
- `metrics_glue.py` — GT extraction (`extract_gt_video`, `extract_gt_action`), per-clip PSNR / action MSE, `aggregate_metrics`.

```bash
torchrun --standalone --nproc-per-node=1 -m cosmos_framework.evaluation.inference_eval.run \
    --checkpoint-path <local training checkpoint> --config-file <recipe .py> --experiment <name> \
    --output-dir outputs/eval --dataset.dataset <name> --dataset.dataset-split val --dataset.num-samples 8
```

Not carried from legacy (the route reads local data only): the GCS/S3 download arms of `dataset.py` (`gcs_path_map`,
`gcs_root_override`, `cache_dir`, `gcs_credentials`) and `scripts/dataset_utils.py`'s s5cmd / lz4 staging. Stage the dataset
locally and point `--dataset.root-override` at it.
