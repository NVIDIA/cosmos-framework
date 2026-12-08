# YAM CPU smoke inputs

These three files are unmodified copies from the pinned [NVIDIA YAM inference release](https://huggingface.co/nvidia/failure-gen-yam-bimanual-inference/tree/97c2dd19d639232c38d25a9c129a17b83239c770). The two state archives are the recorded donor and host for the pickup-miss example. The normalizer holds the training quantiles. The fixture has no checkpoint weights or rendered videos.

Recorded telemetry and prepared actions: NVIDIA Corporation, *YAM Bimanual FailureGen*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [data license](../../failuregen/docs/LICENSE-DATA.md) and [release notices](../../failuregen/docs/THIRD_PARTY_NOTICES.md). Files retain the source layout and checksums from [SHA256SUMS.json](https://huggingface.co/nvidia/failure-gen-yam-bimanual-inference/blob/97c2dd19d639232c38d25a9c129a17b83239c770/SHA256SUMS.json).

| Source path                                       |  Bytes | SHA-256                                                            |
| ------------------------------------------------- | -----: | ------------------------------------------------------------------ |
| `example_data/prepared/states/episode_000040.npz` |  8,459 | `49612b6059d110ee8c08cf7a29ebd7628c4fb59773d6c47bc79700e86291f926` |
| `example_data/prepared/states/episode_000043.npz` | 12,991 | `50a48b35f78a2571227ae3bc4aeb361c25b98422b531f17b434a1b386603f113` |
| `example_data/prepared/action_stats.json`         |  2,814 | `de58a02f9d8db6bcd17d9c36a6a3638499832666084c61b3141daba72ecb9387` |

## Prepare the pickup-miss action window on CPU

Use the pickup-miss family in the recipe’s [showcase configuration](../../failuregen/configs/showcase.json). The corresponding [showcase implementation](../../failuregen/src/failuregen/showcase.py) takes 16 rows from each episode’s `actions_raw` array, starting at the configured donor and host timestamps on the 5 Hz grid. Call the same `failuregen.yam_training.failure_test.transplant` and `failuregen.yam_training.contract.normalize` functions as that routine, using the family’s arm selection and the supplied `action_stats.json`. For a CPU environment, install the [application package](../../failuregen/pyproject.toml) with its base dependencies: run `uv sync` in `assets/failuregen/` and start Python with `uv run python` from that directory, or run `python -m pip install .` there and use plain `python`. This fixture covers the action-preparation portion of step 5 only.
