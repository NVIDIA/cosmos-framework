# Inputs for a small paired comparison

[prompts.jsonl](prompts.jsonl) contains six original smoke questions: four text (copying, arithmetic, structured output and explanation), one image and one video. They are not a benchmark or a training set. Do not report a quality or speed claim from this sample.

The two media files are unchanged copies of the [OSS Reasoner examples](../../../../../nim/examples/assets/README.md) at Framework revision `301a6246d3fe9399a5caa7671017ef3ee5d3cc94`. Keep the original provenance and license terms. The local Git attributes mirror the example folder so the evaluator receives real media, not pointers.

SHA256:

```text
78864c2fb4c7b6811b7cbff797483aa44c927d4f0d6e1101c441d209e480cbdf  prompts.jsonl
886e6cfa8a0d6c4d96459cfe79b51c56aff4d63e1c523f8366f1771ea9c2788d  robot_153.jpg
c4b959df36224815494e8d4d5c63d4a50b843c2feaeb43665c7696aa0ea5c972  video_caption.mp4
```

## Replace the workload

Use UTF-8 JSON Lines, one object per request. Give each request a unique string `id`, a `modality` of `text`, `image` or `video`, and a nonempty `prompt`. For media, supply `media` relative to and contained under the JSONL's directory. Use a supported image or video extension. The client sends the bytes as a data URI. Keep each shard small: the client prepares all payloads in memory before timing.

An optional nonempty `expected` string enables checking. `check` selects `contains` (default, case-insensitive), `exact` (case-sensitive), `number` (look for that standalone number), or `json` (compare the parsed answer to the JSON encoded in `expected`, including list order). These are smoke signals only. Inspect the reasoning behind the arithmetic answer and review both captions against the actual media for hallucinations and temporal order. Never count an unchecked caption as a pass.

For a real evaluation, substitute held-out, authorized examples with workload-specific labels. Keep the same request order and media across arms. Only send data to an approved endpoint; the raw run files contain answers and may contain sensitive metadata.
