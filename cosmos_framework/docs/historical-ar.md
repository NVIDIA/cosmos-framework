# Historical autoregressive combinations

These paths preserve the historical implementation; none is proposed for retirement.
The comparison source is `projects/cosmos3/cosmos3/scripts/inference_simulation.py`
and `projects/cosmos3/cosmos3/models/utils/multiview_ar.py` on main `8ac109fdb64`.
The old package entry is `packages/cosmos3/cosmos3/inference.py`, which dispatches
multiview causal students to that simulation entry. Existing old callers stay unchanged.
New callers use `python -m cosmos_framework.inference` and its
`multiview` request; there is no runtime import of the old implementation.

| Historical combination                                 | Old entry and trigger                                                                                                                                                                                                                                                | Applicable checkpoint                                                                                                                                                                                                                                                      | Framework route                                                                                                                                                                                                                                                                                                                      |
| ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Causal multiview, nonsegmented captions, merged prompt | `inference_simulation.generate_sample`: a causal multiview student, `rolling_prompt_policy != segmented`, root `per_view_captions=false`. Caption files produce successive samples with decoded-tail feedback; a request-only prompt produces a single causal sample | Multiview TF / SF-DMD student trained for merged text, with the requested Transfer control modality and camera layout; `mv_tf` / `mv_sfdmd` config fixtures describe the causal families, not proof of merged-text training                                                | `preprocessing/multiview_ar_requests` admits the layout; `ar_dispatch` sends caption plans to `pipelines/interactive/ar_multiview_chunking`, preserving the formatted merged prompt and per-chunk seed; `ar_video.request_prep_kwargs` passes formatted text to the executor. Without a caption plan the normal causal iterator runs |
| Joint RGB + LiDAR, rolling KV, no segmented prompt     | `generate_sample` → `multiview_ar.sample_joint_transfer_ar` → rolling joint collector: `rolling_kv_cache_chunks` set, `rolling_prompt_policy != segmented`, one caption chunk                                                                                        | Joint camera/LiDAR causal fixed-step student trained for rolling KV and the actual sensor clocks, with a LiDAR tokenizer. The Sim-Auto fixture describes the rolling architecture; removing its segmented flag alone does not establish a compatible historical checkpoint | `ar_multiview_joint.sample_joint_ar` → existing `ar_multiview_rolling.sample_rolling_joint_transfer_ar`; `trainer/pipelines/interactive/ar_inputs` records the plain caption receipt without creating a segmented prompt schedule                                                                                                    |
| Joint RGB + LiDAR, non-rolling AR                      | `generate_sample` → non-rolling tail of `multiview_ar.sample_joint_transfer_ar`: `rolling_kv_cache_chunks=None`, one caption chunk. Optional `joint_ar_use_persistent_kv=true` selects clean persistent history                                                      | Joint causal multiview TF or fixed-step student trained for aligned camera/LiDAR controls, with a LiDAR tokenizer; checkpoint attention and control-visibility policy must support the chosen replay implementation                                                        | `ar_multiview_joint` → `InteractiveARGenerationOps.sample_nonrolling_joint_ar` → `trainer/pipelines/interactive/joint_ar_generation`; shared packing/cache helpers remain in `trainer/pipelines/interactive/multiview_ar`, and denoising remains on the pipeline                                                                     |

All joint routes require one RGB control/target pair and one LiDAR control/target
pair, causal control visibility, eager inference and serial CFG branches.
They retain legacy's one-caption-chunk restriction. For non-rolling generation,
both sensors advance on the real sensor clock, including LiDAR-only tail chunks;
conditioned prefixes remain clean and future target latents are zeroed before replay.
Noise seeds use `seed + chunk.step`; fixed-step schedule lookup uses the RGB frame index.
Persistent joint KV requires maskless attention, no bounded cache window and a zero
attention sink. Plain rolling KV uses its existing separate cache, so the persistent
joint flag remains incompatible with rolling inference. Segmented prompting still
requires rolling KV.

CPU tests exercise admission and retained errors, formatted merged captions and
decoded-tail feedback, plain caption receipts, executor dispatch, and real UniPC
integration against an analytic ODE for both sensor streams, multiple channels,
chunk sizes and prefix/persistent replay. These are structural and numerical
regressions with analytic models, not checkpoint parity results. Eight UniPC cases
also passed on a GB200, covering both replay modes, chunk sizes and sensor chunks;
these are analytic GPU cases, not the caller-provided AR batch acceptance.

No genuine checkpoint trained for each of these three historical combinations has
been identified and validated in this change. Remaining acceptance needs are:

- A merged-prompt causal multiview checkpoint and matching camera/control sample.
- A joint rolling checkpoint trained without segmented prompting and its sensor data.
- A non-rolling joint checkpoint, sensor tokenizer assets and an aligned RGB/LiDAR sample;
  test prefix replay and, where supported, persistent KV separately.

The public/config-fixture names above identify architecture requirements only.
Do not relabel a config-flipped segmented model as trained compatibility evidence.
The separately requested caller-provided AR batch GPU run also needs the caller's
actual batch and matching checkpoint.
