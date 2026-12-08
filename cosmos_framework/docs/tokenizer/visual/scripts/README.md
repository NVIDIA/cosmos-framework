# Tokenizer Scripts

Tokenizer scripts are grouped by workflow so the root package stays small and
the command purpose is clear from the path.

## Layout

- `launch/`: job submission, local training launchers, and training-entrypoint compatibility scripts.
- `eval/`: offline evaluation helpers, result comparison, metric sweeps, and VLM-eval utilities.
- `data/`: dataset access checks, recipe ingestion, dataset counting, data prep, and model download helpers.
- `debug/`: diagnostics, runtime benchmarks, architecture inspection, W&B sync helpers, and visualization tools.

## Entry Point Rule

Scripts should stay thin: parse CLI arguments, resolve environment-specific
paths, and call reusable tokenizer modules. Shared behavior used by more than
one script should move into a normal Python module or a small category-local
helper instead of being duplicated across entry points.

Prefer module invocation for Python scripts when possible:

```bash
python -m cosmos_framework.tools.tokenizer.visual.compare_recon_eval_results --help
```

