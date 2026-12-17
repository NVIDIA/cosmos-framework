# SFT data preparation (producers)

The three standalone CLIs that produce the SFT JSONL the framework's SFT loaders read
(`datasets/generator/local_datasets/sft_dataset.py`, `transfer_sft_dataset.py`), moved verbatim from
`packages/cosmos3/cosmos3/scripts/` (retirement row 7; only import lines, module paths and the prompt-template path changed):

| module                     | input                                                                                                | output                                                                                                                              |
| -------------------------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `caption_from_video.py`    | videos (a request JSONL with `vision_path`, a file or a directory) + an OpenAI-compatible VLM server | one `<name>/caption.txt` + `sample_args.json` per video (prompt template `defaults/video_captioner.txt`)                            |
| `captions_to_sft_jsonl.py` | the caption directories + the videos directory (ffprobe for fps / duration / size)                   | SFT JSONL: `{uuid, duration, width, height, vision_path, t2w_windows:[{start_frame, end_frame, temporal_interval, <caption_key>}]}` |
| `curator_to_sft_jsonl.py`  | cosmos-curator splitting outputs (`metas_jsonl`)                                                     | SFT JSONL with `nb_frames` / `framerate` and the optional `control_type` / `control_path` fields the Transfer loader reads          |

Run from the repository root:

```bash
python -m cosmos_framework.tools.data.sft.caption_from_video --video /data/videos -o /data/captions --server http://localhost:8000/v1
python -m cosmos_framework.tools.data.sft.captions_to_sft_jsonl --captions-dir /data/captions --videos-dir /data/videos -o /data/sft.jsonl
python -m cosmos_framework.tools.data.sft.curator_to_sft_jsonl --help
```

`sft_jsonl_contract_test.py` round-trips one row of each producer through the loaders' metadata reader
(`sft_dataset._load_sft_metadata_from_s3` on a local path + `_flatten_metadata_by_window`), so the producer schema and the
consumer schema cannot drift apart silently.
