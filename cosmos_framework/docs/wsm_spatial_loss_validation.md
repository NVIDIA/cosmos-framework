# Native WSM spatial loss: H100 validation

Measured November 19, 2026. See [feature behavior](wsm_spatial_loss.md).

## Cached-loader qualification for the CPU optimization

The complete feature suite passed **58 tests with no skips** in the H100
container (job 398515), including real codec preservation, loss/gradients,
executor transport, and recipe wiring. Six additional real-media cases matched
the optimized CPU masks against the unchanged CUDA path. A disposable merge with
main `b102813fd78` passed **52 tests** across both YAML assembly suites, Urban
conversion, and weighted/control recipes, retaining the 40-link assertions.

To expose preparation costs independently of GCS, the recorded inputs from the
earlier four-node workload were cached before augmentation and copied to
node-local storage. The native decoder, captions, camera/frame selection,
augmentation, collation and prewarming still run; decoded videos and masks are
not reused. Measured-phase Python IP connections are forbidden. The runs use
prewarm concurrency 2, two view-decode workers, one DataLoader worker per stream,
and prefetch 1. No model, VAE encoding, forward or backward runs in this test.

The one-rank pilot 398505 compared all arms sequentially on the same node:

| Pilot measurement                    | Weighting disabled | Current implementation | Optimized implementation |
| ------------------------------------ | -----------------: | ---------------------: | -----------------------: |
| Loader initialization                |             63.76s |                130.82s |                   84.58s |
| Total through two samples per stream |             99.11s |                247.54s |                  142.49s |

The first concurrent four-node comparison used 32 ranks per arm and four samples
per stream (two recorded clips repeated with fresh decode/augmentation), 256
formatted samples per arm. Its completed first phases were 398802 disabled,
398801 current, and 398800 optimized:

| Four-node measurement, slowest rank   | Weighting disabled | Current implementation | Optimized implementation |
| ------------------------------------- | -----------------: | ---------------------: | -----------------------: |
| Loader initialization                 |             83.42s |                341.47s |                  128.34s |
| Total through four samples per stream |            245.13s |                896.37s |                  400.25s |

All 256 full mask/text/LiDAR fingerprints matched between current and optimized;
shared fields matched disabled weighting too. RGB/control video fingerprints
sample spatial pixels in every frame, while masks/text/LiDAR are hashed fully.
Camera/frame selections and sequence plans also match. Every rank initialized
and processed the complete workload faster with the optimized implementation.

The added initialization cost in that comparison fell from 258.04s to 44.92s.
This is measured cached-loader overhead, not a measurement replacing the old
GCS-plus-model initialization figures. The first phases used different node
allocations; each allocation is also rotating through all three arms to qualify
node/order effects. Those rotations were still running when this result was
recorded. The same-node pilot and isolated calculation measurements independently
support the improvement; do not claim a completed crossover study yet.

Scripts, source hashes, safety-test receipts and the exact 256-sample comparison
are in `diagnostics/cosmos3_auto/mask_loader_qualification_20261120/` in the primary
worktree. Its `first_phase_analysis.json` preserves per-rank timings and
`concurrent_jobs.json` identifies the three allocations. The full performance
outputs and cached input provenance are under
`/path/to/data internal repository-cache/cosmos3_mask_loader_qualification_20261120/`.

## Further CPU calculation sweep (November 19, evening)

Compared with `f8f09f88dcb`, the classifier now caches its existing scalar color
predicates alongside the palette group in a byte lookup table. This removes the
three-channel int32 image copy and repeated full-frame channel reductions.
Off/unknown-face morphology runs only when candidates exist and only over their
bounding rectangle plus the exact dilation/support halo. The divisible spatial
pool reduces height before width; bitwise OR associativity preserves its result.
No palette thresholds, housing rules, native pixels, loss weights, temporal
pooling, model conditioning, decoder behavior, or data selection changed.

Job **398120** measured CPU mask computation in `cosmos-framework_v11.2.6_efa.sqsh`
on one H100 node, with Torch/OpenCV CPU threads fixed to one. Each case uses 64
native TorchCodec frames spread across a locally cached video and three
alternating-order paired repeats. Downloads and decoding are outside every timed
region. Values are medians for classification plus spatial projection.

| Media / target               | Before |  After | Speedup |
| ---------------------------- | -----: | -----: | ------: |
| GCS 1080x1920 / 480x832      | 3.158s | 0.758s |   4.17× |
| GCS 1080x1920 / 720x1280     | 3.527s | 0.754s |   4.68× |
| GCS 1084x1924 / 480x832      | 3.457s | 1.013s |   3.41× |
| GCS 1084x1924 / 720x1280     | 3.505s | 1.020s |   3.44× |
| PDX 4.1 1084x1924 / 480x832  | 3.503s | 1.013s |   3.46× |
| PDX 4.1 1084x1924 / 720x1280 | 3.505s | 1.004s |   3.49× |

All decoded-frame labels and all projected masks were bitwise identical in every
repeat; input frame hashes were unchanged. Twenty-seven focused tests pass,
including all 16,777,216 RGB values for the default cached predicates, changed
tolerance/margin/background policies, outermost housing support, image edges,
planar/interleaved inputs, and the existing projection/temporal tests. Targeted
Ruff and Pyrefly pass. This is not a full training-numerics or remote-CI claim.

The original classifier accounted for roughly 3.06–3.25s of the 64-frame workload;
it now takes 0.72–0.97s. Warm per-frame traced temporary allocations fell from
96.9–97.5 MiB to 22.9–30.8 MiB. The new cached flags table costs an additional 16 MiB
per policy per worker; it is not included in those temporary-allocation figures.
One observed cold classification including LUT construction was 0.354s before
and 0.313s after; that single observation is not a startup-speed estimate.

This isolates an actual calculation improvement from GCS throughput. It does
not establish full-window loader throughput, NVL72 throughput, or that mask work
can never become a bottleneck. The separate native decode remains, as described
below. The ongoing accuracy campaign's frozen source was not updated with these
changes. Artifacts, source copies/hashes, local prototypes, frame selections and
raw timings are in `diagnostics/cosmos3_auto/mask_sweep_20261119/` in the primary
worktree; `qualified.json` is the completed compute-node result.

The CPU-layout optimization in `8a4b932da94` creates the classifier's existing
per-frame integer copy in contiguous channel order. It preserves native pixels,
class rules, projection, and model conditioning. No full-video copy is added.

## Correctness

- 56 focused tests and two recipe tests passed in the H100 container, including
  codec/GPU coverage and new interleaved-layout tests.
- Masks were bitwise identical to the preserved implementation on three real WSM
  clips, at both 480p and 720p, including fractional resize/crop geometry.
- Targeted Ruff formatting/lint and Pyrefly passed for the changed Python files.
  This is not a claim that the full repository CI was run.
- Native-mask computation on 16 decoded frames improved by 1.85–3.56 times across
  those clip/resolution pairs. This is a CPU microbenchmark, not a training-speed ratio.

## Concurrent off/on training

Each arm used four H100 nodes, CP32/FSDP32, released EMA initialization, fresh
training state, eager execution, CPU activation offload, and matching inputs.
The benchmark pinned weights `[0.25, 1, 4, 4, 1, 4]` in group order; this is
benchmark provenance, not a prescription for the recipe's defaults.

| Measurement                                                        |      Off |       On |
| ------------------------------------------------------------------ | -------: | -------: |
| Short-window sample extraction                                     |   4.48 s |  53.86 s |
| Short-window refill wait, worst rank                               |  0.162 s |  0.175 s |
| Short-window second CP window, average per update including refill |  3.103 s |  3.294 s |
| Full-window last eight updates, mean slowest-rank step             | 25.470 s | 26.176 s |
| Full-window loader initialization to first step                    |    413 s |  1,265 s |

Short-window jobs **386028/386029** passed 64 updates: seven cameras, 480x832,
61 RGB frames at 30 FPS, and 21 LiDAR sweeps. Both CP windows matched across all
32 ranks. Before the optimization, equivalent weighted extraction took about
114 seconds. Prefetching hid the optimized preparation at the measured refill.

Full-window jobs **386483/386484** passed 12 updates: the base mixed resolutions,
rig sampling, 30-FPS full caption windows, and LiDAR. Loaded RGB windows ranged
from 249 to 397 frames. Consumed-window metadata matched across all 32 ranks;
losses remained finite. The observed warmed-step overhead was 2.77%, but startup
was about 14 minutes longer with masks. This test stays within one CP window and
**does not establish sustained full-window refill throughput**.

Separate nodes and a short paired run limit the precision of these percentages.
CPU preparation is per sample, not a delay added to every update. Initial
prewarming, exposed loader waits, GPU preparation, and ordinary compute must be
reported separately. These runs do not establish model quality or long-run stability.

## Container compatibility

The image used was `cosmos-framework_v11.2.6_efa.sqsh`, with Torch2.9 and
TorchCodec0.10.0a0+0b261b9. Its fused CPU resize can corrupt memory when the input
width is not divisible by32 but the output width is. The captured 1720-wide
video resized to832 reproduced the failure with spatial weighting disabled.
[Upstream TorchCodec PR1295](https://github.com/meta-pytorch/torchcodec/pull/1295)
adds an input-width check before choosing the swscale fast path.

Both full-window arms used an external, version-pinned job-local overlay that
selects filtergraph for that case, preserving requested resize/crop geometry.
It decoded the captured failure repeatedly and allowed both full-window jobs to
finish. Some affected resized pixels differ from the unsafe old route; native
pixels and unaffected routes were verified unchanged. This overlay and the
existing NATTEN compatibility overlay are environment measures, **not changes
included in the spatial-loss feature**. Use a corrected compatible decoder build
rather than applying this copied overlay to arbitrary versions.

Keep the two decode passes for now: on three tested WSM clips the alternative
single native decode plus torchvision resize was 10–14% slower and changed
conditioning pixels, while producing equal masks. The extra native read uses
already-downloaded encoded bytes; it is not another cloud download.

## Reproduction artifacts

The internal artifact root is
`/path/to/data internal repository-cache/cosmos3_latent_loss_layout_optimization_20261119/`.
It contains source hashes, test reports, `equivalence.json`, and `refill/` and
`full/` with launch scripts, resolved configs, per-rank events/logs, analysis
scripts, results, and completion markers. `torchcodec_compat/` holds the pinned
overlay, original source, upstream patch, hashes, and instructions. The original
crashing input is retained under `decoder_case/`.

## Exact cropped projection optimization (November 19)

The CPU projection now packs the six class-presence planes into a uint8 bitset
and OR-reduces each latent cell's exact native source footprint. For the cropped
path this is the union of the existing adaptive resize bins followed by the
existing center crop and latent max pool. Integer floor/ceil endpoints preserve
fractional-bin overlap, including upsampling. The direct divisible uncropped
path and GPU implementation are unchanged. Classification, conditioning pixels,
loss-policy values, temporal pooling, and loss normalization are unchanged.

Twenty focused tests passed, including exhaustive single-pixel footprint checks,
80 sparse random geometries, realistic 1084x1924 crop boundaries, and existing
classification/layout/temporal tests. Targeted Ruff and Pyrefly passed.

Job **388121** compared the post-layout implementation at `a8858732c50` with the
new projection on one H100 node (8 CPU allocation, Torch CPU threads fixed to 1),
using the same container as above. Times below include classification and mask
projection of the same 16 decoded frames; decoding and downloading are excluded.
Each value is the median of three alternating-order paired repeats.

| Media geometry / target                        |  Before |   After |
| ---------------------------------------------- | ------: | ------: |
| GCS 1080x1920 / 480x832 (crop)                 | 1.758 s | 0.776 s |
| GCS 1080x1920 / 720x1280 (unchanged fast path) | 0.799 s | 0.800 s |
| GCS 1084x1924 / 480x832 (crop)                 | 1.843 s | 0.761 s |
| GCS 1084x1924 / 720x1280 (crop)                | 2.435 s | 0.767 s |
| PDX 1084x1924 / 480x832 (crop)                 | 1.854 s | 0.787 s |
| PDX 1084x1924 / 720x1280 (crop)                | 2.467 s | 0.806 s |

All masks were bitwise identical in all repeats. Cropped mask computation was
2.26–3.17 times faster than the already layout-optimized implementation. These
are CPU mask measurements, not startup or sustained training throughput results.
Artifacts and media hashes are under
`diagnostics/cosmos3_auto/latent_projection_20261120/` in the primary worktree.

## Loader concurrency follow-up

Loader-only jobs tested view-decode workers 1→2, prewarm concurrency 1→2,
DataLoader workers per stream 1→2, projection alone, and all four combined.
Each used one rank with 16 allocated CPUs, the original full-window 480p/720p
streams, and the same corrected decoder. No model forward/backward was run.
The combined case completed all eight requested samples successfully.

On the same first 480p clip, frame selection (251 frames), and seven cameras,
extraction took 233.51 seconds in the control, 122.40 seconds with two view
decoders, and 99.35 seconds with projection alone. Full native-mask hashes,
frame/view metadata, and sampled RGB hashes matched. These timings exclude
preceding cloud reads. They support the computation improvements, not a
prediction of whole-training iteration speed.

All cases initialized successfully. Observed startup was 13.25 minutes for the
control and 5.45 minutes combined, but this is **not a matched speedup**:
worker count changes shard ordering, and later caption/window choices differed
even between serial arms with fixed worker seeds. A minimal Torch/WebDataset
seed probe did not reproduce an inherent parallel-prewarm defect; the full
pipeline's earlier RNG consumption remains unidentified. Host sharing and GCS
waits also affect these observations. Do not claim whole-loader bitwise parity
or extrapolate these timings to NVL72.

The base view-decode default remains 2; only earlier diagnostic jobs overrode
it to 1. Prewarm concurrency and DataLoader worker defaults remain 1. Higher
values are opt-in tuning settings, not changes bundled into this loss feature.
Full settings, job IDs, completion markers and analysis are in the internal
artifact root's `concurrency/` directory. A future controlled training benchmark
should replay fixed clip/frame/view selections and cover multiple CP refills.

## Matched 96-update training comparison

Job388698 ran independent four-node H100 baseline/optimized arms; job388987
ran the four-node uniform-loss control. All three completed96 updates on all32
ranks with finite losses and no runtime failure. Both weighted arms used the
frozen policy `[0.25,1,4,4,1,4]`, irrespective of later default edits.

| Arm                                 | Loader initialization to first step entry | Mean steady train step |
| ----------------------------------- | ----------------------------------------: | ---------------------: |
| Previous weighted implementation    |                                    23m43s |                 26.76s |
| Optimized weighted implementation   |                                     8m04s |                 26.87s |
| Uniform loss, optimized concurrency |                                     3m02s |                 27.01s |

The steady mean excludes steps0,32,64 containing initial/refill GPU preparation.
The weighted optimization reduced measured startup by66%; steady training time
was effectively unchanged. The uniform control started later, so its startup
comparison has additional storage/cache variability. A roughly0.5% steady-step
difference does not establish a speed benefit from weighting.

The two observed refills show no additional exposed delay from weighting:

| Measurement (seconds, worst rank) | Update 33 uniform | Update 33 weighted | Update 65 uniform | Update 65 weighted |
| --------------------------------- | ----------------: | -----------------: | ----------------: | -----------------: |
| Fetch and CP wait                 |              2.47 |               2.50 |              2.80 |               2.80 |
| GPU input preparation             |             66.47 |              66.25 |             79.68 |              79.41 |

Updates 33–64, including their first update's GPU preparation, took 696.00 s
uniform versus 691.59 s weighted; updates 65–96 took 1361.51 s versus 1355.75 s.
Those window boundaries exclude the preceding fetch. GPU preparation is present
without weighting too; do not attribute its 66–80 s pauses to native mask work,
or sum maxima from different ranks as one critical path. This bounded result
covers two refills at CP32 on H100, not long-run or NVL72 tail latency.

All128 recorded extraction and formatted-input fingerprints matched between
weighted arms, as did96 consumed-window fingerprints. The uniform comparison
also matched after excluding intentionally absent mask fields. Masks and text
were fully hashed; RGB fingerprints sampled pixels and are not a full-video
bitwise-equivalence claim.

**The strict training-loss agreement gate did not fully pass.** Of96 updates,
two (zero-based59 and68) exceeded `rtol=1e-3,atol=1e-5`. The maximum relative
difference was0.137694%, absolute0.000634760. The64 failing rank-step records
are32 replicas of these two updates, not64 independent disagreements.
No tolerance was relaxed. The source of this small reproducibility gap has not
been isolated; do not label it proven harmless rounding or complete training
equivalence. Direct paired mask-projection exactness remains independently
validated. Final evidence: internal artifact root `fixed_replay_96/FINAL.json`
and `UNIFORM_FINAL.json`, with configs, input plan, logs and launch hashes.

Subsequently the user selected unknown-light4 and generic-sign4 defaults for a
future accuracy study. Before publication, 37 CPU tests covering classification,
layout/projection, spatial loss/gradients, and recipe wiring passed with the new
defaults. Targeted Ruff/format and affected-file Pyrefly also passed. These
96-update GPU measurements did not use the new unknown-light multiplier;
those measurements did not establish perceptual accuracy improvement. The later
accuracy screen below tests the updated policy separately.

## Matched 500-update camera-only accuracy screen (November 20)

The frozen feature revision was `420263637de`. Both arms started from the original
released EMA with fresh optimizer/schedule state and trained 500 updates on eight
H100 nodes each (CP8, FSDP32, replicate 2, global batch 8, no accumulation).
The workload was fixed six cameras (standard seven minus rear tele), 720p,
101 frames at 30 FPS with 30 FPS conditioning, camera-only RGB + WSM 4.0.1.
Structured GCS captions and inherited 50/50 T2V/I2V conditioning were retained;
there was no light/sign priority sampling. Warmup was 40 updates, with the inherited
5e-5 peak and 20k decay horizon. The only intended arm differences were spatial
policy and run identity.

The weighted policy was background 0.25, other foreground 1, and **all signs and
lights 4**, including generic signs and unknown lights, with existing per-frame
normalization. The uniform arm disabled weighting. The consumed-input audit
confirmed 4,000 matched unique clips per arm, 3,765 sessions, and no overlap with
any of the eight excluded validation sessions. It checked clip identities,
frame/pixel fingerprints, captions and conditioning draws; this is not a claim
of hashing every training RGB pixel.

Evaluation used 16 existing MADS clips from three excluded sessions. All models
generated T2V-WSM, seed 2026, 35 UniPC steps, guidance 1.5, shift 10, six views,
720p/101 frames/30 FPS. The initializer used EMA; trained models used REG500.
AG 1.48.2 scored the first 100
frames at its fixed 10 Hz timeline: 34 instants, RDS indices 0,3,...,99.
All 64 case/model evaluations passed six single-camera checks and the multi-view
check, with matching input/annotation hashes, checker settings, frame axes and
eligible sign/light GT counts.

Cells are **precision / recall / F1 (%)**, pooling camera-track counts:

| Category       |       Initializer EMA |        Uniform REG500 |       Weighted REG500 |    Real RGB reference |
| -------------- | --------------------: | --------------------: | --------------------: | --------------------: |
| Traffic signs  | 67.57 / 37.04 / 47.85 | 84.55 / 34.44 / 48.95 | 88.10 / 41.11 / 56.06 | 84.50 / 40.37 / 54.64 |
| Traffic lights | 66.04 / 38.25 / 48.44 | 92.65 / 34.43 / 50.20 | 84.54 / 44.81 / 58.57 | 80.39 / 44.81 / 57.54 |

All arms have 270 eligible sign and 183 light camera-tracks. A finite,
importance-qualified track-mean score >= 0.5 counts as detected; otherwise it is
missed. AG hallucination tracks count as false positives. Unscored observations
remain missing. These are camera-tracks, not unique physical objects.

Weighted minus uniform: sign recall **+6.67 pp**, sign F1 **+7.11 pp**;
light recall **+10.38 pp**, light F1 **+8.37 pp**, with light precision **-8.11 pp**.
Signs changed from 93 detected / 177 missed / 17 hallucinated to 111 / 159 / 15;
lights changed from 63 / 120 / 5 to 82 / 101 / 15.

This is a positive short-screen signal, not an across-category win. Cyclist F1
fell from 60% to 40%: both arms detected 3 of 5 eligible tracks, but hallucinations
increased from 2 to 7. Vehicle F1 changed -0.41 pp; pedestrian +0.70 pp, lane line
+0.66 pp, road boundary +0.82 pp. The 16-clip/three-session set has informed prior
decisions and is not a pristine final benchmark. Targeted-KPI-v2 generalization
and the full native variable-camera/resolution/LiDAR workload were not tested
by this accuracy screen. Real RGB is calibration, not a strict upper bound.

Light-state accuracy is **N/A**: the original MADS archives provide
`3d_traffic_lights_lightnet_status`, while this pinned AG reader consumes
`3d_traffic_lights_status`. Its returned GT states are unknown despite known
states existing in the source. Annotation files were not renamed/remapped during
the comparison. No color-state improvement is claimed.

Observed post-warmup update means, including refills/callbacks/regular saves,
were 22.44 s uniform and 22.46 s weighted. Ordinary means were 19.86 / 19.79 s;
refill means 39.04 / 39.44 s. The final train-end save is outside those step
measurements. These are this H100 workload's timings, not NVL72 estimates.

Both runs completed an eight-update save/restore preflight and verified final
DCP saves. A separate study adapter handled cold Adam load slots for never-used
LiDAR projections; the native H100 FusedAdam next-update restore test passed
exactly. That adapter and the study's deterministic WDS cursor are not bundled
into this loss-feature MR. The accuracy screen does not resolve the strict
96-update training-loss reproducibility limitation documented above.

Internal artifacts: `/path/to/data internal repository-cache/cosmos3_wsm_accuracy500_20261120/`.
`evaluation/comparison_kpis.json` contains pooled and per-case counts, request IDs,
matching-protocol evidence and the complete consumed-input audit. Generated
videos and original AG artifacts are retained under `evaluation/`.
