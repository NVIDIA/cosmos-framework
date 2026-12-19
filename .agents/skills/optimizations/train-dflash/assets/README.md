# Smoke conversations

`train-smoke.jsonl` contains four original synthetic English text conversations written for this skill. Each line is a complete user/assistant pair with a multi-token answer. There are no media references, downloaded examples, real requests or target-model completions. No additional dataset access is needed.

Distributed with the skill under [OpenMDW-1.1](../../../../../LICENSE). SHA256: `34a03908e32ea965f26c4ce6d507e658af9fd3369c8166ade50506e625891a21`.

Use only to exercise VLM formatting, answer masking, optimizer updates, save/resume and export. It does not test visual decoding, teach a useful draft distribution or measure acceptance. For real training, replace the rows with [target-generated examples](../references/data-and-tuning.md) and keep a separate evaluation split.
