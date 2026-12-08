# Reasoner: Qwen3-VL media sizing (`qwen_media_policy`)

`data_setting.qwen_media_policy` decides how the reasoner dataloader sizes the images and videos of a Qwen3-VL row.

| Policy             | How media are sized                                                                                                                   | Use it for                                                                                          |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `budget` (default) | Per-sample budgets (`qwen_max_image_token_length`, `qwen_max_video_token_length`, `qwen_target_fps`), shared by every item of the row | Existing recipes; their offline-pack catalogs keep validating                                       |
| `per_item`         | Every image and video on its own, by the processor config saved in the model dir, as a vLLM server loading that model shows it        | Training that should see media as the served model does: long videos, many images, distilled traces |

## What `per_item` does

- **Images** are left to the HF processor, which applies `preprocessor_config.json` to each image: `size.shortest_edge`
  and `size.longest_edge` are its minimum and maximum pixels.
- **Videos** are decoded in `BytesToMedia` by `video_preprocessor_config.json`:
  - frames at `fps` over the whole video, within `min_frames` and `max_frames`;
  - `size.longest_edge` is the pixel budget of all frames together, shared evenly by them, and `size.shortest_edge`
    the floor per frame pair;
  - frames shrink while decoding, so a long video never sits in memory at full size;
  - a video is accepted at any native frame rate.
- **Overrides, training only:** `qwen_video_fps`, `qwen_video_total_tokens`, `qwen_video_max_frames`,
  `qwen_video_min_frames` and `qwen_video_min_pair_tokens` each replace one config value; `None` follows the config.
  Images have no override: change the model dir's `preprocessor_config.json` instead.
- **Length:** media are never shrunk to fit. `max_tokens` with `qwen_drop_over_max_length` is the one length rule:
  `true` drops an over-length row, `false` keeps its first `max_tokens` tokens when no media token lies past the cut.
- **No longer used:** the budget settings `qwen_max_image_token_length`, `qwen_max_video_token_length` and
  `qwen_target_fps`.
- **Rejected at construction:**
  - `qwen_adaptive_video_token_budget` and `qwen_max_video_frames`;
  - `qwen_video_temporal_mode=framewise`;
  - a `video_timestamp_mode` other than `qwen_index` (`legacy_fps`, `source_pts`);
  - audio (`model.config.sound_und`).
- **Dropped rows:**
  - an item that asks for its own view with a qwen-vl-utils key (`min_pixels`, `max_pixels`, `resized_height`,
    `resized_width`, `fps`, `nframes`, `min_frames`, `max_frames`, `total_pixels`, `video_start` or `video_end`);
  - media in an assistant or system turn, which the chat template renders without media.

## Presets

Every Qwen3-VL checkpoint ships the stock config. Two K3 presets are in
[`data/reasoner/processors/qwen3vl_presets`](../data/reasoner/processors/qwen3vl_presets):

- [`k3_nocap_4fps`](../data/reasoner/processors/qwen3vl_presets/k3_nocap_4fps): **suggested for long-context training**;
- [`k3_mirror`](../data/reasoner/processors/qwen3vl_presets/k3_mirror): Kimi K3's own view, for distilling K3 traces.

They differ from stock only in these values. The rest of each preset file is the stock Qwen3-VL processor config,
which is the same for the 8B and 30B-A3B checkpoints.

| Setting                               | Stock                                     | K3 no-cap 4 fps                         | K3-mirror                               |
| ------------------------------------- | ----------------------------------------- | --------------------------------------- | --------------------------------------- |
| Pixels per image                      | 65,536 to 16,777,216: 64 to 16,384 tokens | 1,024 to 12,845,056: 1 to 12,544 tokens | 1,024 to 12,845,056: 1 to 12,544 tokens |
| Video frames                          | 2 fps, 4 to 768 frames                    | 4 fps, 2 frames and up, no cap          | 8 fps, 2 frames and up, no cap          |
| Pixels per video, all frames together | 25,165,824: 12,288 tokens                 | 128,450,560: 62,720 tokens              | 128,450,560: 62,720 tokens              |
| Floor per frame pair                  | 1 token                                   | 1 token                                 | 1 token                                 |

The suggestion is for long-context training: K3 no-cap 4 fps keeps sampling long videos at 4 fps, with no frame cap.

Both K3 presets were tested in the October 2026 high-resolution ablation: Qwen3-VL-30B-A3B on the Agentic SFT SOP,
100k replay plus a 10k add-on focused on long media, against a control trained in `budget` mode. All three models were
served with the stock processor files, not with a preset as in [step 4](#4-export-and-serve). Means over the SOP's 33
VL benchmarks (mostly images and short clips), with the difference from the control:

| Setting ([step 5](#5-evaluate)) | Budget-mode control | K3 no-cap 4 fps | K3-mirror     |
| ------------------------------- | ------------------- | --------------- | ------------- |
| Main                            | 63.71               | 63.82 (+0.11)   | 63.54 (−0.17) |
| E3, 32 benchmarks               | 59.66               | 59.69 (+0.03)   | 59.58 (−0.08) |
| E3 + `<think>` ban              | 59.60               | 59.14 (−0.46)   | 59.28 (−0.32) |

- **Level with the control** under Main and E3, within 0.17 points. With `<think>` banned both K3 presets scored lower,
  because the ban also removes uninvited reasoning that helps (step 5).
- **E3** leaves out OCRBench_v2 for every model: K3-mirror's E3 run of it failed three times. Over all 33, the control
  scored 59.64 and K3 no-cap 4 fps 59.65.
- **Single benchmarks** moved more. Under Main, AETCBench rose 9.4 (K3 no-cap 4 fps) and 9.0 points (K3-mirror) over
  the control, and LingoQA fell 8.8 and 11.8.
- **Uninvited reasoning:** checkpoints trained with K3's 62,720-token video budget often reason uninvited when
  thinking is off. This was measured for both presets, and for K3-mirror's earlier version with a 768-frame cap.
  Evaluate them as in [step 5](#5-evaluate).

K3-mirror mirrors Kimi K3's media view, for distilling K3 traces:

- small images are not upscaled;
- an image keeps up to 12.8 MP;
- a video gets 8 fps and K3's 655,360 × 14² pixels, with no frame cap and no upscaling of small frames, as K3.

What each preset shows. These are computed with the real Qwen3-VL processor and the per_item code:

| Item              | Stock                                | K3 no-cap 4 fps                       | K3-mirror                             |
| ----------------- | ------------------------------------ | ------------------------------------- | ------------------------------------- |
| 200×200 image     | upscaled to 256×256: 64 tokens       | 192×192: 36 tokens                    | 192×192: 36 tokens                    |
| 3000×2048 photo   | 3008×2048: 6,016 tokens              | 3008×2048: 6,016 tokens               | 3008×2048: 6,016 tokens               |
| 6000×4000 photo   | 4992×3328: 16,224 tokens             | 4384×2912: 12,467 tokens              | 4384×2912: 12,467 tokens              |
| 720p video, 8 s   | 16 frames at 1280×704: 7,040 tokens  | 32 frames at 1280×704: 14,080 tokens  | 64 frames at 1280×704: 28,160 tokens  |
| 720p video, 60 s  | 120 frames at 608×320: 11,400 tokens | 240 frames at 960×544: 61,200 tokens  | 480 frames at 672×384: 60,480 tokens  |
| 720p video, 2 min | 240 frames at 416×224: 10,920 tokens | 480 frames at 672×384: 60,480 tokens  | 960 frames at 480×256: 57,600 tokens  |
| 720p video, 1 h   | 768 frames at 224×128: 10,752 tokens | 14,400 frames at 96×64: 43,200 tokens | 28,800 frames at 64×32: 28,800 tokens |

K3 no-cap 4 fps keeps half of K3-mirror's frames:

- **Short videos** that fit the budget at native size cost half the tokens (8 s: 14,080 instead of 28,160).
- **From about 45 s to 5 min**, frames get about twice the pixels for about the same tokens. A 60-s 720p video gets 240
  frames at 960×544 instead of 480 at 672×384.
- **Past about 10 min**, 4 fps costs 12–50% more tokens (1 h: 43,200 instead of 28,800).

The cost on a real SFT mix was measured in October 2026. The mix is a 100k-conversation replay for Qwen3-VL-30B-A3B,
packed at 262,144 tokens. Its 71,108 text rows hold the same 630.6M tokens in every column.

The K3-mirror column used the preset's earlier 768-frame cap. Without the cap, videos over 96 s get more, smaller
frames within the same 62,720-token budget: most cost less, and a few lengths up to 6% more.

|                                 | `budget`: 8,192 image / 8,192 video tokens, 4 fps | `per_item`, stock | `per_item`, K3 no-cap 4 fps | `per_item`, K3-mirror |
| ------------------------------- | ------------------------------------------------- | ----------------- | --------------------------- | --------------------- |
| Tokens of the 25,868 image rows | 61.4M                                             | 63.9M             | 63.1M                       | 63.1M                 |
| Tokens of the 3,024 video rows  | 20.2M                                             | 22.0M             | 77.6M                       | 96.8M                 |
| All tokens                      | 712.2M                                            | 716.5M            | 771.4M                      | 790.6M                |
| Packs                           | 2,816                                             | 2,752             | 2,944                       | 3,072                 |

## Use a preset

### 1. Stage the model dir

The reasoner loads the processor from the backbone's model dir (`model.config.policy.backbone.model_name`).
The preset's two files therefore go into a copy of that dir. Symlink every other file, and never copy the preset into
the base dir itself. The commands use K3 no-cap 4 fps. For K3-mirror, set `PRESET` to `.../k3_mirror` and name
`VIEW` (and `META` in step 4) after it. From the repo root:

```bash
BASE=/abs/path/to/Qwen3-VL-30B-A3B-Instruct                  # local HF model dir
VIEW=/abs/path/to/Qwen3-VL-30B-A3B-Instruct-k3nocap4fps
PRESET=cosmos_framework/data/reasoner/processors/qwen3vl_presets/k3_nocap_4fps
mkdir "$VIEW"
for f in "$BASE"/*; do
  case "${f##*/}" in
    preprocessor_config.json|video_preprocessor_config.json) ;;
    *) ln -s "$f" "$VIEW/" ;;
  esac
done
cp "$PRESET"/*.json "$VIEW/"
```

Check the view the dataloader will use:

```bash
PYTHONPATH=. python -c "
import sys
from cosmos_framework.data.reasoner.processors.qwen3vl_processor import Qwen3VLProcessor
from cosmos_framework.datasets.generator.reasoner.media_presentation import processor_media_defaults
p = Qwen3VLProcessor(sys.argv[1])
print(dict(p.processor.image_processor.size), processor_media_defaults(p))
" "$VIEW"
```

For K3 no-cap 4 fps it prints `{'shortest_edge': 1024, 'longest_edge': 12845056}` and `{'video_fps': 4.0,
'video_total_tokens': 62720, 'video_max_frames': 1000000, 'video_min_frames': 2, 'video_min_pair_tokens': 1}`.
K3-mirror prints the same with `'video_fps': 8.0`.

### 2. Train

```
model.config.policy.backbone.model_name=$VIEW
data_setting.qwen_media_policy=per_item
data_setting.keep_raw_media=false
```

`keep_raw_media=false` drops the debug-only raw media, which would duplicate every decoded frame in the batch; the loss
never reads them.

For agentic trajectories such as K3 traces, also set:

```
data_setting.qwen_drop_over_max_length=true
data_setting.qwen_drop_without_training_target=true
data_setting.text_media_shuffle_ratio=0
data_setting.custom_system_prompt=null
data_setting.max_tokens=131072
```

- An over-length trajectory is dropped whole, since its answer sits at the end.
- A truncated row with no supervised token left is dropped.
- Media and text keep their order, and no system prompt is added.

The policy is run-wide. Every dataset of the run is shown by the same config, and its rows over `max_tokens` are
dropped or truncated, never resized.

### 3. Pack offline

See [offline packing](reasoner_offline_packing.md).

- **Catalogs:** `per_item` changes the tokens of every media row, so it needs newly measured catalogs.
- **Shared sources:** a catalog measured in `budget` mode, such as a shared replay's, does not validate under
  `per_item`. Pack every source of the run under `per_item` with the same model dir.
- **K3 traces:** also set `data_setting.offline_pack_text_media_shuffle_ratio=0`.

### 4. Export and serve

A vLLM server loads `preprocessor_config.json` and `video_preprocessor_config.json` from the Hugging Face export. To
serve the model as it was trained, the export must carry the preset.

`convert_checkpoint.py --model <dir>` copies every file of a local `<dir>` into the export before it writes the
converted weights, `*.safetensors` included. So give it a metadata-only dir, and keep `Qwen/Qwen3-VL` and `A3B` in
its path: the converter renames the weights and fuses the MoE experts into the Hugging Face layout only when `--model`
contains both (or `A22B`). Without them, the export keeps the training checkpoint's weight names and unfused experts,
which Hugging Face and vLLM do not recognize.

```bash
META=/abs/path/to/Qwen/Qwen3-VL-30B-A3B-Instruct-k3nocap4fps-metadata   # keep Qwen/Qwen3-VL and A3B in the path
mkdir -p "$(dirname "$META")"
mkdir "$META"
for f in "$BASE"/*; do
  case "${f##*/}" in
    *.safetensors|*.safetensors.index.json|preprocessor_config.json|video_preprocessor_config.json) ;;
    *) [ -f "$f" ] && cp -L "$f" "$META/" ;;
  esac
done
cp "$PRESET"/*.json "$META/"
python -m cosmos_framework.tools.reasoner.convert_checkpoint \
  --checkpoint_path <run>/checkpoints/iter_<N>/model --model "$META" --output_dir <export dir> \
  --remove_model_prefix --dtype bfloat16 --tokenizer_credential "" --tokenizer_bucket ""
```

The server applies the export's pixel bounds to every request. `deploy_endpoint.py` hands vLLM every frame
(`video_backend: opencv, num_frames: -1, fps: -1`), so vLLM's Qwen3-VL processor also applies the saved `fps`,
`min_frames` and `max_frames`; add no loader `fps` there. A plain `vllm serve` uses vLLM's own Qwen3-VL loader, which
ignores the saved frame rule: pass the preset's rate, `--media-io-kwargs '{"video": {"fps": 4}}'` for K3 no-cap 4 fps
or `8` for K3-mirror. Its hard 768-frame cap still applies, to videos over 192 s at 4 fps and over 96 s at 8 fps.

### 5. Evaluate

Report the default setting for every checkpoint. For a checkpoint trained with a K3 preset, or any per-video budget
above stock's 12,288 tokens, add the suggested one. Both run the same benchmarks, the SOP's 33. Use the same setting
for every model you compare.

| Setting       | Role                                                                               | Thinking | Decoding                              | Max output tokens   |
| ------------- | ---------------------------------------------------------------------------------- | -------- | ------------------------------------- | ------------------- |
| Main          | Default: the Agentic SFT SOP's required Instruct evaluation (its 33 VL benchmarks) | off      | greedy (temperature 0)                | 8,192               |
| E3            | Suggested when training used a video budget above stock's, as both K3 presets do   | off      | temperature 1.0, top_p 0.95, top_k 20 | 131,072             |
| `<think>` ban | Option, on top of Main or E3                                                       | off      | as the base setting                   | as the base setting |

Why: these checkpoints often open `<think>` on their own with thinking off, and greedy replies then loop until the
limit.
The evidence comes from the October 2026 high-resolution ablation (setup and scores under [Presets](#presets)).

- **How often:**
  - **MMSIVideoBench**, outside the SOP's 33: every arm trained with a per-video budget of 24,576 tokens or more
    opened `<think>` on 54–61% of prompts under greedy decoding. These include K3 no-cap 4 fps and K3-mirror with its
    earlier 768-frame cap. Stock and the budget-mode control did so on none.
  - **LingoQA**, in the SOP's 33: under Main, both K3 presets opened `<think>` on 6% of prompts, and 60 of those 62
    replies never finished. The control did so on none.
- **E3** samples instead of decoding greedily. On the four arms with K3's 62,720-token budget, it cut the
  MMSIVideoBench prompts that open `<think>` to 12–17%. Replies that still loop run to the 131,072-token limit, so E3
  is slow.
- **Sampling also lowers models that don't reason uninvited.** On the SOP's 33, E3 scored the control 4.1 points below
  Main, and up to 11.7 on a single benchmark; the K3 presets scored 4.0–4.2 below. Compare E3 scores only with E3
  scores.
- **The `<think>` ban** (`logit_bias` of −100 on token 151667, `<think>` in the Qwen3-VL tokenizer) removes the
  uninvited reasoning entirely.
  - **Models that never open `<think>`:** for the control under E3, it moved the mean over the 33 by 0.05 points and
    no benchmark by more than 1.0.
  - **Side effects:** it also removes uninvited reasoning that helps some benchmarks. Under E3 it lowered the K3
    presets' means by 0.50 and 0.28 points: AETCBench fell 11.5 and 10.9 points, VANTAGE_EventVerification 6.5 and
    2.2.
  - **Reporting:** use it as an extra setting, not instead of Main.

The BenchService `params`, with `model_class=CosmosReason2` and profile `cr`:

Main (default):

```json
{"enable_thinking": false, "temperature": 0, "max_tokens": 8192, "timeout": 300, "repetition_guard": "local",
 "retry": 10, "stream": true}
```

E3 (suggested):

```json
{"enable_thinking": false, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 131072, "timeout": 300,
 "repetition_guard": "local", "retry": 10, "stream": true, "seed": 1}
```

`<think>` ban (option), added to either:

```json
"extra_body": {"logit_bias": {"151667": -100}}
```

- **`presence_penalty`:** the SOP's `null` is the unset default. Leave it out: BenchService rejects an explicit null.
- **Seed:** use the same seed for every compared model. A single sampled run is noisier than a greedy one, about 1.3
  points on MMSIVideoBench's 1,106 questions.
- **Context:** E3's endpoint must hold the input plus 131,072 output tokens. Serve it with `--max_model_len 262144`;
  `deploy_endpoint.py` defaults to 65,536.
- **Timeout:** replies stream, so `timeout` doesn't cap a 131,072-token reply.
- **Direct requests:** in a request to a vLLM server, put the same `logit_bias` in the request body.

## Limits

- **No media-only limit:** with `max_tokens=262144`, a row's media may fill the whole context.
- **Clip timelines:** a clip stored as its own file is shown on its own timeline, so its timestamps start at 0 s.
- **Unreferenced videos:** videos that no turn references are still decoded, as in `budget` mode.
